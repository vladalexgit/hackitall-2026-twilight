from __future__ import annotations

import copy
import math
import threading
import time
from dataclasses import dataclass, replace

from .models import (
    PRODUCT_CATEGORY,
    QUALITY_TIER,
    AuctionEvent,
    AuctionSettings,
    ContractState,
    GameStateResponse,
    SSEEvent,
    StoreDetailResponse,
    Supplier,
    TeamInfo,
    java_round,
)


@dataclass
class StoreInfo:
    id: int
    name: str = ""
    shelf_capacity: int = 0
    shelf_known: bool = False
    rating: float = 3.0
    owner: str = ""
    zone_ids: tuple[int, ...] = ()
    inventory_qty: int = 0
    used_shelf_space: int = 0
    our_set_price: int = 0
    public_price: int = 0
    total_revenue: int = 0
    recent_revenue: int = 0
    previous_revenue: int = 0


@dataclass(frozen=True)
class ZoneInfo:
    id: int
    name: str
    population: int
    store_ids: tuple[int, ...]


@dataclass(frozen=True)
class ClosedAuctionRecord:
    round_id: int
    store_id: int
    store_name: str
    shelf_capacity: int
    final_high_bid: int
    leader_name: str
    win_outcome: str | None
    closed_at: float


@dataclass(frozen=True)
class StoreTickExpectation:
    from_tick: int
    start_rating: float
    start_inventory: int
    incoming_deliveries: int
    shelf_capacity: int
    active_price: int
    zone_other_ratings: dict[int, float]
    zone_populations: dict[int, int]


@dataclass(frozen=True)
class StoreObservation:
    tick: int
    stock_before_shop: int
    actual_sold: int
    stock_capped: bool
    active_price: int
    rating_before: float
    rating_after: float


@dataclass(frozen=True)
class SSETransition:
    tick_arrived: bool = False
    all_tick_frames_ready: bool = False
    auction_opened_or_mod: bool = False
    auction_closed: bool = False
    phase_now_finished: bool = False
    game_reset_detected: bool = False


@dataclass(frozen=True)
class WorldSnapshot:
    team_name: str
    balance: int
    score: int
    revenue: int
    phase: str
    tick: int
    observed_tick_ms: int
    game_name: str
    map_id: int | None
    participating_teams: int
    initial_rating: float
    auction_settings: AuctionSettings
    has_auction_settings: bool
    zones: dict[int, ZoneInfo]
    zone_id_by_name: dict[str, int]
    stores: dict[int, StoreInfo]
    suppliers: tuple[Supplier, ...]
    min_supplier_price: int
    avg_supplier_price: float
    total_supply_cap: int
    open_auctions: dict[int, AuctionEvent]
    closed_auctions: dict[int, ClosedAuctionRecord]
    contracts: tuple[ContractState, ...]
    submitted_contract_count: int
    confirmed_max_duration_ticks: int
    inferred_cancel_penalty_pct: int | None
    observed_elastic_demand_mult: float | None
    zone_rival_price_ema: dict[int, float]
    last_observations: dict[int, StoreObservation]

    def my_owned_stores(self) -> list[StoreInfo]:
        owned = [st for st in self.stores.values() if st.owner == self.team_name and self.team_name != ""]
        owned.sort(key=lambda x: x.id)
        return owned

    def resolve_auction_store_id(self, a: AuctionEvent) -> int:
        candidates = [st for st in self.stores.values() if st.name == a.store_name]
        if len(candidates) == 1:
            return candidates[0].id
        if len(candidates) > 1:
            want_zones = sorted(a.zone_names)
            for st in candidates:
                if st.shelf_known and st.shelf_capacity != a.shelf_capacity:
                    continue
                got_zones = sorted(
                    self.zones[zid].name for zid in st.zone_ids if zid in self.zones
                )
                if got_zones == want_zones:
                    return st.id
            return candidates[0].id
        return 0


class WorldState:
    """Thread-safe world model shared between SSE ingestion and strategy execution."""

    def __init__(self, team_name: str = "", initial_balance: int = 0) -> None:
        self._lock = threading.RLock()
        self.team_name = team_name
        self.display_name = team_name
        self.balance = initial_balance
        self.score = initial_balance
        self.revenue = 0

        self.phase = ""
        self.tick = 0
        self.last_tick_wall: float | None = None
        self.observed_tick_ms = 0
        self.game_name = ""
        self.map_id: int | None = None
        self.participating_teams = 0
        self.initial_rating = 3.0
        self.auction_settings = AuctionSettings()
        self.has_auction_settings = False

        self.zones: dict[int, ZoneInfo] = {}
        self.zone_id_by_name: dict[str, int] = {}
        self.stores: dict[int, StoreInfo] = {}
        self.suppliers: list[Supplier] = []
        self.min_supplier_price = 0
        self.avg_supplier_price = 0.0
        self.total_supply_cap = 0

        self.open_auctions: dict[int, AuctionEvent] = {}
        self.closed_auctions: dict[int, ClosedAuctionRecord] = {}

        self.contracts: dict[int, ContractState] = {}
        self.terminal_contract_ids: set[int] = set()
        self.submitted_contract_count = 0

        self.frame_tick = 0
        self.got_zone_stats = False
        self.got_market = False
        self.got_contracts = False

        self.confirmed_max_duration_ticks = 0
        self.inferred_cancel_penalty_pct: int | None = None
        self.observed_elastic_demand_mult: float | None = None
        self.zone_rival_price_ema: dict[int, float] = {}
        self.pending_expectations: dict[int, StoreTickExpectation] = {}
        self.last_observations: dict[int, StoreObservation] = {}

    def reset_for_new_game(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self.tick = 0
        self.last_tick_wall = None
        self.open_auctions.clear()
        self.closed_auctions.clear()
        self.contracts.clear()
        self.terminal_contract_ids.clear()
        self.submitted_contract_count = 0
        self.confirmed_max_duration_ticks = 0
        self.inferred_cancel_penalty_pct = None
        self.observed_elastic_demand_mult = None
        self.zone_rival_price_ema.clear()
        self.pending_expectations.clear()
        self.last_observations.clear()
        self.frame_tick = 0
        self.got_zone_stats = False
        self.got_market = False
        self.got_contracts = False
        for st in self.stores.values():
            st.our_set_price = 0
            st.public_price = 0
            st.inventory_qty = 0
            st.used_shelf_space = 0
            st.owner = ""

    def apply_team_info(self, info: TeamInfo) -> None:
        with self._lock:
            if info.team_name:
                self.team_name = info.team_name
            self.display_name = info.display_name
            self.balance = info.balance

    def adjust_balance_optimistic(self, delta: int) -> None:
        with self._lock:
            self.balance = max(0, self.balance + delta)

    def set_balance_exact(self, bal: int) -> None:
        with self._lock:
            self.balance = max(0, bal)

    def apply_game_state(self, gs: GameStateResponse) -> bool:
        """Merge GET /game/state and return True if the map or game changed."""
        with self._lock:
            map_changed = False
            new_game_name = gs.game_name or ""

            if self.phase in ("PLAYING", "FINISHED", "AUCTION") and gs.phase == "LOBBY":
                self._reset_locked()
                map_changed = True

            if gs.map_id != self.map_id or (new_game_name and new_game_name != self.game_name):
                if self.game_name and new_game_name and new_game_name != self.game_name:
                    self._reset_locked()
                map_changed = True
                self.map_id = gs.map_id

            if new_game_name:
                self.game_name = new_game_name

            self.phase = gs.phase
            if gs.tick > self.tick or gs.phase in ("LOBBY", "AUCTION"):
                self.tick = gs.tick
            self.auction_settings = gs.auction_settings
            self.has_auction_settings = True

            if gs.team_display_names:
                comp_count = sum(1 for name in gs.team_display_names if name != "Spectator")
                if comp_count > 0:
                    self.participating_teams = comp_count

            store_zones: dict[int, list[int]] = {}
            new_zones: dict[int, ZoneInfo] = {}
            new_zone_by_name: dict[str, int] = {}
            for z in gs.zones:
                sids = tuple(sorted(z.store_ids))
                new_zones[z.id] = ZoneInfo(id=z.id, name=z.name, population=z.population, store_ids=sids)
                new_zone_by_name[z.name] = z.id
                for sid in sids:
                    store_zones.setdefault(sid, []).append(z.id)

            if new_zones:
                if len(new_zones) != len(self.zones):
                    map_changed = True
                self.zones = new_zones
                self.zone_id_by_name = new_zone_by_name

            seen_store_ids: set[int] = set()
            for st in gs.stores:
                seen_store_ids.add(st.id)
                existing = self.stores.get(st.id)
                if existing is None:
                    existing = StoreInfo(id=st.id)
                    self.stores[st.id] = existing
                    map_changed = True

                existing.name = st.name
                existing.rating = st.rating
                if (gs.phase == "LOBBY" or (gs.phase == "AUCTION" and st.owner is None)) and st.rating > 0:
                    self.initial_rating = st.rating
                existing.owner = st.owner or ""
                existing.zone_ids = tuple(sorted(store_zones.get(st.id, ())))

                if st.pricing:
                    for p in st.pricing:
                        if p.product_category == PRODUCT_CATEGORY and p.quality_tier == QUALITY_TIER:
                            existing.public_price = p.price
                            if existing.owner == self.team_name and p.price > 0:
                                existing.our_set_price = p.price

                if st.financials is not None:
                    if st.financials.total_revenue is not None:
                        existing.total_revenue = st.financials.total_revenue
                    if st.financials.recent_revenue is not None:
                        existing.recent_revenue = st.financials.recent_revenue
                    if st.financials.previous_revenue is not None:
                        existing.previous_revenue = st.financials.previous_revenue

            if seen_store_ids:
                for sid in list(self.stores.keys()):
                    if sid not in seen_store_ids:
                        del self.stores[sid]
                        map_changed = True

            return map_changed

    def apply_store_detail(self, detail: StoreDetailResponse) -> None:
        with self._lock:
            st = self.stores.get(detail.id)
            if st is None:
                st = StoreInfo(id=detail.id)
                self.stores[detail.id] = st
            st.name = detail.name
            st.rating = detail.rating
            if detail.shelf_capacity > 0:
                st.shelf_capacity = detail.shelf_capacity
                st.shelf_known = True
            st.owner = detail.owner or ""
            if detail.inventory is not None:
                total = sum(item.quantity for item in detail.inventory)
                st.inventory_qty = total
                st.used_shelf_space = total
            if detail.pricing:
                for p in detail.pricing:
                    if p.product_category == PRODUCT_CATEGORY and p.quality_tier == QUALITY_TIER:
                        st.public_price = p.price
                        if st.owner == self.team_name and p.price > 0:
                            st.our_set_price = p.price

    def apply_suppliers(self, suppliers: list[Supplier]) -> None:
        with self._lock:
            copied = [copy.copy(s) for s in suppliers]
            copied.sort(key=lambda s: (s.price_per_unit, -s.remaining_capacity))
            self.suppliers = copied
            if not copied:
                return
            self.min_supplier_price = min(s.price_per_unit for s in copied)
            self.avg_supplier_price = sum(s.price_per_unit for s in copied) / len(copied)
            self.total_supply_cap = sum(s.capacity_per_tick for s in copied)

    def record_set_price(self, store_id: int, price: int) -> None:
        with self._lock:
            st = self.stores.get(store_id)
            if st is not None:
                st.our_set_price = price
                st.public_price = price

    def record_submitted_contract(self) -> None:
        with self._lock:
            self.submitted_contract_count += 1

    def mark_contract_cancelled_local(self, contract_id: int) -> None:
        with self._lock:
            self.terminal_contract_ids.add(contract_id)
            self.contracts.pop(contract_id, None)

    def set_confirmed_max_duration(self, max_dur: int) -> None:
        if max_dur > 0:
            with self._lock:
                self.confirmed_max_duration_ticks = max_dur

    def update_auction_high_bid_hint(self, round_id: int, high_bid: int) -> None:
        with self._lock:
            a = self.open_auctions.get(round_id)
            if a is not None and high_bid > a.current_high_bid:
                new_leader = "" if a.current_leader == self.team_name else a.current_leader
                self.open_auctions[round_id] = replace(
                    a, current_high_bid=high_bid, current_leader=new_leader
                )

    def record_pre_tick_expectations(self) -> None:
        with self._lock:
            active_deliv: dict[int, int] = {}
            for c in self.contracts.values():
                if c.status == "ACTIVE":
                    active_deliv[c.store_id] = active_deliv.get(c.store_id, 0) + c.quantity_per_tick

            for sid, st in self.stores.items():
                if st.owner != self.team_name or not self.team_name:
                    continue
                other_ratings: dict[int, float] = {}
                zone_pops: dict[int, int] = {}
                for zid in st.zone_ids:
                    z = self.zones.get(zid)
                    if z is None:
                        continue
                    zone_pops[zid] = z.population
                    sum_other = 0.0
                    for osid in z.store_ids:
                        if osid == sid:
                            continue
                        other_st = self.stores.get(osid)
                        if other_st is not None and other_st.owner:
                            sum_other += other_st.rating
                    other_ratings[zid] = sum_other

                self.pending_expectations[sid] = StoreTickExpectation(
                    from_tick=self.tick,
                    start_rating=st.rating,
                    start_inventory=st.inventory_qty,
                    incoming_deliveries=active_deliv.get(sid, 0),
                    shelf_capacity=st.shelf_capacity,
                    active_price=st.our_set_price,
                    zone_other_ratings=other_ratings,
                    zone_populations=zone_pops,
                )

    def apply_sse(
        self,
        ev: SSEEvent,
        *,
        rating_delta_scale: float,
        fulfillment_target: float,
        reward_scale: float,
        penalty_scale: float,
        min_rating: float,
        max_rating: float,
        demand_per_cust: float,
        elasticity_k: float,
    ) -> SSETransition:
        with self._lock:
            tick_arrived = False
            all_ready = False
            auction_open_mod = False
            auction_closed = False
            finished = False
            reset_detected = False

            if ev.tick is not None:
                t = ev.tick
                now = time.monotonic()
                if self.tick > 0 and t.tick == 0 and t.phase == "LOBBY":
                    self._reset_locked()
                    reset_detected = True

                if t.tick == self.tick + 1 and self.last_tick_wall is not None:
                    dt_ms = int((now - self.last_tick_wall) * 1000)
                    if 200 <= dt_ms <= 120_000:
                        if self.observed_tick_ms == 0:
                            self.observed_tick_ms = dt_ms
                        else:
                            self.observed_tick_ms = (3 * self.observed_tick_ms + dt_ms) // 4

                if t.tick > self.tick:
                    self.last_tick_wall = now
                    self.frame_tick = t.tick
                    self.got_zone_stats = False
                    self.got_market = False
                    self.got_contracts = False
                    tick_arrived = True

                self.tick = t.tick
                self.phase = t.phase
                for entry in t.leaderboard:
                    if entry.team_name == self.team_name:
                        self.balance = entry.balance
                        self.score = entry.score
                        self.revenue = entry.total_revenue
                        break
                if t.phase == "FINISHED":
                    finished = True

            elif ev.zone_stats is not None:
                for zs in ev.zone_stats.zones:
                    sids: list[int] = []
                    for ss in zs.stores:
                        sids.append(ss.store_id)
                        st = self.stores.get(ss.store_id)
                        if st is None:
                            st = StoreInfo(id=ss.store_id)
                            self.stores[ss.store_id] = st
                        st.name = ss.store_name
                        st.rating = ss.rating
                        st.owner = ss.owner_team
                        if zs.zone_id not in st.zone_ids:
                            st.zone_ids = tuple(sorted((*st.zone_ids, zs.zone_id)))
                    sids.sort()
                    self.zones[zs.zone_id] = ZoneInfo(
                        id=zs.zone_id,
                        name=zs.zone_name,
                        population=zs.population,
                        store_ids=tuple(sids),
                    )
                    self.zone_id_by_name[zs.zone_name] = zs.zone_id
                if self.frame_tick > 0:
                    self.got_zone_stats = True

            elif ev.market is not None:
                for ms in ev.market.stores:
                    st = self.stores.get(ms.store_id)
                    if st is None:
                        st = StoreInfo(id=ms.store_id)
                        self.stores[ms.store_id] = st
                    st.name = ms.store_name
                    st.rating = ms.rating
                    st.owner = self.team_name
                    if ms.shelf_capacity > 0:
                        st.shelf_capacity = ms.shelf_capacity
                        st.shelf_known = True
                    total_qty = sum(inv.quantity for inv in ms.inventory)
                    st.inventory_qty = total_qty
                    st.used_shelf_space = ms.used_shelf_space

                    exp = self.pending_expectations.get(ms.store_id)
                    if exp is not None and self.tick == exp.from_tick + 1 and self.tick >= 1:
                        self._infer_from_tick_outcome_locked(
                            store_id=ms.store_id,
                            exp=exp,
                            end_inventory=total_qty,
                            end_rating=ms.rating,
                            rating_delta_scale=rating_delta_scale,
                            fulfillment_target=fulfillment_target,
                            reward_scale=reward_scale,
                            penalty_scale=penalty_scale,
                            min_rating=min_rating,
                            max_rating=max_rating,
                            demand_per_cust=demand_per_cust,
                            elasticity_k=elasticity_k,
                        )
                        del self.pending_expectations[ms.store_id]
                if self.frame_tick > 0:
                    self.got_market = True

            elif ev.contracts is not None:
                for cid in ev.contracts.expired:
                    self.terminal_contract_ids.add(cid)
                    self.contracts.pop(cid, None)
                for cid in ev.contracts.cancelled:
                    self.terminal_contract_ids.add(cid)
                    self.contracts.pop(cid, None)

                next_contracts: dict[int, ContractState] = {}
                for c in ev.contracts.contracts:
                    if c.contract_id in self.terminal_contract_ids:
                        continue
                    if c.status in ("ACTIVE", "QUEUED"):
                        next_contracts[c.contract_id] = c
                self.contracts = next_contracts
                self._try_infer_cancel_penalty_locked()
                if self.frame_tick > 0:
                    self.got_contracts = True

            elif ev.auction is not None:
                a = ev.auction
                store_id = self._resolve_store_id_for_auction_locked(a)
                if store_id > 0 and a.shelf_capacity > 0:
                    st = self.stores.get(store_id)
                    if st is not None:
                        st.shelf_capacity = a.shelf_capacity
                        st.shelf_known = True
                if a.status == "CLOSED":
                    self.open_auctions.pop(a.round_id, None)
                    self.closed_auctions[a.round_id] = ClosedAuctionRecord(
                        round_id=a.round_id,
                        store_id=store_id,
                        store_name=a.store_name,
                        shelf_capacity=a.shelf_capacity,
                        final_high_bid=a.current_high_bid,
                        leader_name=a.current_leader,
                        win_outcome=a.win_outcome,
                        closed_at=time.time(),
                    )
                    auction_closed = True
                else:
                    self.phase = "AUCTION"
                    self.open_auctions[a.round_id] = a
                    auction_open_mod = True

            if self.frame_tick > 0 and self.got_zone_stats and self.got_market and self.got_contracts:
                all_ready = True
                self.frame_tick = 0

            return SSETransition(
                tick_arrived=tick_arrived,
                all_tick_frames_ready=all_ready,
                auction_opened_or_mod=auction_open_mod,
                auction_closed=auction_closed,
                phase_now_finished=finished,
                game_reset_detected=reset_detected,
            )

    def _resolve_store_id_for_auction_locked(self, a: AuctionEvent) -> int:
        candidates = [st for st in self.stores.values() if st.name == a.store_name]
        if len(candidates) == 1:
            return candidates[0].id
        if len(candidates) > 1:
            want_zones = sorted(a.zone_names)
            for st in candidates:
                if st.shelf_known and st.shelf_capacity != a.shelf_capacity:
                    continue
                got_zones = sorted(self.zones[zid].name for zid in st.zone_ids if zid in self.zones)
                if got_zones == want_zones:
                    return st.id
            return candidates[0].id
        return 0

    def _infer_from_tick_outcome_locked(
        self,
        *,
        store_id: int,
        exp: StoreTickExpectation,
        end_inventory: int,
        end_rating: float,
        rating_delta_scale: float,
        fulfillment_target: float,
        reward_scale: float,
        penalty_scale: float,
        min_rating: float,
        max_rating: float,
        demand_per_cust: float,
        elasticity_k: float,
    ) -> None:
        shelf_cap = exp.shelf_capacity if exp.shelf_capacity > 0 else (end_inventory + exp.incoming_deliveries)
        stock_before = exp.start_inventory + exp.incoming_deliveries
        if shelf_cap > 0 and stock_before > shelf_cap:
            stock_before = shelf_cap
        actual_sold = max(0, stock_before - end_inventory)
        stock_capped = stock_before == 0 or actual_sold >= stock_before

        self.last_observations[store_id] = StoreObservation(
            tick=self.tick,
            stock_before_shop=stock_before,
            actual_sold=actual_sold,
            stock_capped=stock_capped,
            active_price=exp.active_price,
            rating_before=exp.start_rating,
            rating_after=end_rating,
        )

        if self.avg_supplier_price <= 0 or elasticity_k <= 0 or demand_per_cust <= 0:
            return

        res_price = elasticity_k * self.avg_supplier_price
        fraction = 1.0 if exp.active_price <= 0 else max(0.0, 1.0 - exp.active_price / res_price)

        total_willing = 0
        competing_zones: list[int] = []
        for zid, pop in exp.zone_populations.items():
            other_r = exp.zone_other_ratings.get(zid, 0.0)
            total_r = exp.start_rating + other_r
            if total_r <= 0:
                continue
            cust = java_round(pop * exp.start_rating / total_r)
            pool = java_round(cust * demand_per_cust)
            willing = java_round(pool * fraction)
            total_willing += willing
            if other_r > 0:
                competing_zones.append(zid)

        if not stock_capped and exp.active_price > 0 and 0.15 < fraction < 0.85 and total_willing > 5:
            ratio = actual_sold / total_willing
            if 0.4 < ratio < 2.5:
                implied = demand_per_cust * ratio
                if self.observed_elastic_demand_mult is None:
                    self.observed_elastic_demand_mult = 0.75 * demand_per_cust + 0.25 * implied
                else:
                    self.observed_elastic_demand_mult = 0.80 * self.observed_elastic_demand_mult + 0.20 * implied

        if actual_sold <= 0 or exp.active_price <= 0 or rating_delta_scale <= 0 or not competing_zones:
            return
        if end_rating <= min_rating + 1e-6 or end_rating >= max_rating - 1e-6:
            return

        demanded = actual_sold if (not stock_capped and actual_sold > 0) else total_willing
        fulfill_delta = 0.0
        if demanded > 0:
            fulfilled = actual_sold / demanded
            if fulfilled >= fulfillment_target:
                fulfill_delta = (fulfilled - fulfillment_target) * reward_scale
            else:
                fulfill_delta = -(fulfillment_target - fulfilled) * penalty_scale

        observed_delta = end_rating - exp.start_rating
        price_delta = observed_delta - fulfill_delta
        denom = 1.0 - price_delta / rating_delta_scale
        if denom <= 0.25 or denom >= 4.0:
            return
        inferred_zone_avg = exp.active_price / denom
        if inferred_zone_avg < 1.0 or inferred_zone_avg > res_price * 1.5:
            return

        # Solve for rival price in each competing zone using the sales-weighted zoneAvg equation:
        # zoneAvg = (myUnits * ourPrice + rivalUnits(p_r) * p_r) / (myUnits + rivalUnits(p_r))
        my_units_per_zone = actual_sold / len(competing_zones)
        max_pr = max(1, math.ceil(res_price) - 1)
        for zid in competing_zones:
            other_r = exp.zone_other_ratings[zid]
            pop = exp.zone_populations[zid]
            rival_cust = pop * other_r / (exp.start_rating + other_r)
            rival_pool = rival_cust * demand_per_cust

            rival_est = inferred_zone_avg
            if rival_pool > 1.0 and my_units_per_zone > 0:
                best_diff = float("inf")
                for pr in range(1, max_pr + 1):
                    r_frac = max(0.0, 1.0 - pr / res_price)
                    r_units = rival_pool * r_frac
                    if r_units <= 0.5:
                        continue
                    pred_avg = (my_units_per_zone * exp.active_price + r_units * pr) / (my_units_per_zone + r_units)
                    diff = abs(pred_avg - inferred_zone_avg)
                    if diff < best_diff:
                        best_diff = diff
                        rival_est = float(pr)

            prev = self.zone_rival_price_ema.get(zid)
            if prev is not None:
                self.zone_rival_price_ema[zid] = 0.55 * prev + 0.45 * rival_est
            else:
                self.zone_rival_price_ema[zid] = rival_est

    def _try_infer_cancel_penalty_locked(self) -> None:
        if (
            self.inferred_cancel_penalty_pct is not None
            or self.min_supplier_price <= 0
            or not self.contracts
            or self.tick < 1
        ):
            return
        inv_units = sum(st.inventory_qty for st in self.stores.values() if st.owner == self.team_name)
        inv_value = inv_units * self.min_supplier_price
        contract_score_val = self.score - self.balance - inv_value
        if contract_score_val <= 0:
            return
        total_rem_cost = 0
        for c in self.contracts.values():
            if c.start_tick is None and self.tick >= c.end_tick:
                continue
            rem_ticks = c.duration_ticks
            if c.start_tick is not None:
                rem_ticks = max(0, c.duration_ticks - (self.tick - c.start_tick))
            total_rem_cost += c.offered_price * c.quantity_per_tick * rem_ticks
        if total_rem_cost < 500:
            return
        pct = java_round(100.0 * (1.0 - contract_score_val / total_rem_cost))
        if 0 <= pct <= 100:
            self.inferred_cancel_penalty_pct = pct

    def snapshot(self) -> WorldSnapshot:
        with self._lock:
            stores_copy = {k: copy.copy(v) for k, v in self.stores.items()}
            suppliers_copy = tuple(copy.copy(s) for s in self.suppliers)
            contracts_sorted = tuple(sorted(self.contracts.values(), key=lambda c: c.contract_id))
            return WorldSnapshot(
                team_name=self.team_name,
                balance=self.balance,
                score=self.score,
                revenue=self.revenue,
                phase=self.phase,
                tick=self.tick,
                observed_tick_ms=self.observed_tick_ms,
                game_name=self.game_name,
                map_id=self.map_id,
                participating_teams=self.participating_teams,
                initial_rating=self.initial_rating,
                auction_settings=self.auction_settings,
                has_auction_settings=self.has_auction_settings,
                zones=dict(self.zones),
                zone_id_by_name=dict(self.zone_id_by_name),
                stores=stores_copy,
                suppliers=suppliers_copy,
                min_supplier_price=self.min_supplier_price,
                avg_supplier_price=self.avg_supplier_price,
                total_supply_cap=self.total_supply_cap,
                open_auctions=dict(self.open_auctions),
                closed_auctions=dict(self.closed_auctions),
                contracts=contracts_sorted,
                submitted_contract_count=self.submitted_contract_count,
                confirmed_max_duration_ticks=self.confirmed_max_duration_ticks,
                inferred_cancel_penalty_pct=self.inferred_cancel_penalty_pct,
                observed_elastic_demand_mult=self.observed_elastic_demand_mult,
                zone_rival_price_ema=dict(self.zone_rival_price_ema),
                last_observations=dict(self.last_observations),
            )
