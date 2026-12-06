from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .config import BotConfig
from .models import java_round
from .state import WorldSnapshot


@dataclass(frozen=True)
class StoreValuation:
    store_id: int
    store_name: str
    shelf_capacity: int
    zones_served: int
    expected_units_per_tick: float
    expected_optimal_price: int
    expected_profit_tick: float
    lifetime_profit: int
    working_capital_needed: int


@dataclass(frozen=True)
class BidAction:
    round_id: int
    store_id: int
    store_name: str
    amount: int
    max_willing_bid: int
    lifetime_value: int
    reason: str


def evaluate_all_stores(cfg: BotConfig, snap: WorldSnapshot) -> dict[int, StoreValuation]:
    """
    Compute expected lifetime operating profit for every store in the map, accounting for
    multi-zone hubs, shelf caps, global drill capacity, self-cannibalization, and closed rounds.
    """
    out: dict[int, StoreValuation] = {}
    if not snap.stores:
        return out

    total_stores = len(snap.stores)
    max_per_team = snap.auction_settings.max_stores_per_team if snap.auction_settings.max_stores_per_team > 0 else 2
    num_teams = snap.participating_teams if snap.participating_teams > 0 else 8

    closed_unowned: set[int] = set()
    closed_any: set[int] = set()
    for rec in snap.closed_auctions.values():
        if rec.store_id > 0:
            closed_any.add(rec.store_id)
            if rec.win_outcome in ("NO_BIDS", "NO_WINNER"):
                st_check = snap.stores.get(rec.store_id)
                if st_check is not None and not st_check.owner:
                    closed_unowned.add(rec.store_id)

    already_owned_total = sum(1 for st in snap.stores.values() if st.owner)
    rem_slots_global = max(1, num_teams * max_per_team - already_owned_total)
    unauctioned_count = total_stores - len(closed_any)
    own_prob = 1.0
    if unauctioned_count > 0 and rem_slots_global < unauctioned_count:
        own_prob = max(0.35, rem_slots_global / unauctioned_count)

    base_wholesale = float(snap.min_supplier_price) if snap.min_supplier_price > 0 else 19.0
    if snap.avg_supplier_price > 0:
        base_wholesale = 0.55 * base_wholesale + 0.45 * snap.avg_supplier_price

    max_dur = cfg.effective_max_contract_duration(snap)
    overhead_mult = 1.15
    if max_dur >= 3:
        pen = cfg.effective_cancel_penalty_pct(snap) / 100.0
        cancel_mult = (1.0 - pen) + (max_dur * pen) / (max_dur - 2)
        expire_mult = max_dur / (max_dur - 1)
        overhead_mult = min(cancel_mult, expire_mult)
    effective_unit_cost = base_wholesale * overhead_mult

    res_price = cfg.reservation_price(snap)
    demand_per_cust = cfg.effective_demand_per_customer(snap)
    opt_price = java_round(0.48 * res_price + 0.50 * effective_unit_cost)
    opt_price = max(opt_price, math.ceil(effective_unit_cost) + 3)
    if opt_price >= res_price - 1:
        opt_price = math.floor(res_price) - 2
    opt_price = max(1, opt_price)

    willing_frac = max(0.0, 1.0 - opt_price / res_price)

    expected_owned_map_total = max(1.0, already_owned_total + unauctioned_count * own_prob)
    avg_supply_per_store = (
        math.ceil(1.35 * snap.total_supply_cap / expected_owned_map_total)
        if snap.total_supply_cap > 0
        else 10**9
    )

    playing_ticks = cfg.effective_playing_ticks(snap)
    selling_ticks = max(1, playing_ticks - 1)  # Tick 1 has 0 deliveries

    for st in snap.stores.values():
        shelf_cap = st.shelf_capacity if st.shelf_capacity > 0 else 350
        expected_customers = 0.0

        for zid in st.zone_ids:
            z = snap.zones.get(zid)
            if z is None or z.population <= 0:
                continue
            expected_rivals = 0.0
            for other_id in z.store_ids:
                if other_id == st.id or other_id in closed_unowned:
                    continue
                other_st = snap.stores.get(other_id)
                if other_st is None:
                    continue
                if other_st.owner:
                    if other_st.owner == snap.team_name and snap.team_name:
                        expected_rivals += 1.65  # Penalize self-cannibalizing our own store in same zone
                    else:
                        expected_rivals += 1.0
                elif other_id not in closed_any:
                    expected_rivals += own_prob

            my_weight = 1.08
            share = my_weight / (my_weight + expected_rivals)
            expected_customers += z.population * share

        max_pool = expected_customers * demand_per_cust
        expected_units = min(
            max_pool * willing_frac,
            shelf_cap * 0.92,
            float(avg_supply_per_store),
        )

        margin_per_unit = max(0.0, opt_price - effective_unit_cost)
        profit_per_tick = expected_units * margin_per_unit
        lifetime_profit = java_round(profit_per_tick * selling_ticks)

        wc_dur = max_dur if max_dur >= 2 else 5
        working_cap = max(4000, math.ceil(expected_units * base_wholesale * wc_dur * 1.25))

        out[st.id] = StoreValuation(
            store_id=st.id,
            store_name=st.name,
            shelf_capacity=shelf_cap,
            zones_served=len(st.zone_ids),
            expected_units_per_tick=expected_units,
            expected_optimal_price=opt_price,
            expected_profit_tick=profit_per_tick,
            lifetime_profit=lifetime_profit,
            working_capital_needed=working_cap,
        )

    return out


def decide_auction_bid(
    cfg: BotConfig,
    snap: WorldSnapshot,
    now_epoch_ms: int | None = None,
) -> BidAction | None:
    """
    Decide the bid for the one open round of a SEQUENTIAL auction (stores are offered one at a time),
    enforcing the store-slot opportunity cost, working-capital floors and the anti-DNQ boost.
    Returns None when we should not (or cannot) bid right now.
    """
    open_rounds = [a for a in snap.open_auctions.values() if a.status == "OPEN"]
    if snap.phase != "AUCTION" or not open_rounds:
        return None
    # Sequential: exactly one round is open. If a stale frame leaves two, the newest round is the live one.
    a = max(open_rounds, key=lambda r: r.round_id)

    settings = snap.auction_settings
    max_stores = settings.max_stores_per_team if settings.max_stores_per_team > 0 else 2
    min_bid = max(1, settings.min_bid)
    max_bid = settings.max_bid if settings.max_bid > 0 else 1_000_000
    cooldown_ms = settings.bid_cooldown_ms if settings.bid_cooldown_ms > 0 else 500

    confirmed_owned = snap.my_owned_stores()
    owned_count = len(confirmed_owned)
    if owned_count >= max_stores:
        return None
    if a.current_leader == snap.team_name and snap.team_name:
        return None  # we already lead the only open round; the leader cannot raise its own bid

    vals = evaluate_all_stores(cfg, snap)
    owned_working_cap = sum(
        vals[st.id].working_capital_needed if st.id in vals else 6000
        for st in confirmed_owned
    )
    slots_left_to_commit = max_stores - owned_count

    sid = snap.resolve_auction_store_id(a)
    closed_store_ids = {rec.store_id for rec in snap.closed_auctions.values() if rec.store_id > 0}

    future_valuations = sorted(
        (
            v.lifetime_profit
            for fid, v in vals.items()
            if fid not in closed_store_ids and fid != sid
        ),
        reverse=True,
    )
    future_pending_count = len(future_valuations)
    total_remaining_rounds = 1 + future_pending_count  # this round plus everything still to come

    observed_ratios: list[float] = []
    for rec in snap.closed_auctions.values():
        v = vals.get(rec.store_id)
        if v is not None and v.lifetime_profit > 0:
            if rec.win_outcome == "NO_BIDS":
                observed_ratios.append(0.0)
            elif rec.final_high_bid > 0:
                observed_ratios.append(rec.final_high_bid / v.lifetime_profit)
    observed_ratios.sort()

    num_teams = snap.participating_teams if snap.participating_teams > 0 else 8
    contest_ratio = (num_teams * max_stores) / max(1, len(snap.stores))

    expected_mkt_frac = 0.42
    if contest_ratio < 0.85:
        expected_mkt_frac = 0.18
    elif contest_ratio > 1.25:
        expected_mkt_frac = 0.58

    if len(observed_ratios) >= 2:
        median_ratio = observed_ratios[len(observed_ratios) // 2]
        expected_mkt_frac = 0.50 * expected_mkt_frac + 0.50 * min(0.85, median_ratio)

    future_option_surplus = 0
    if future_pending_count > 0:
        rival_skim = java_round(contest_ratio * 1.5)
        idx = max(0, min(slots_left_to_commit + rival_skim, future_pending_count - 1))
        ref_future_val = future_valuations[idx]
        est_surplus = java_round(ref_future_val * (1.0 - expected_mkt_frac))
        if est_surplus > 0:
            future_option_surplus = est_surplus

    now_ms = int(time.time() * 1000) if now_epoch_ms is None else now_epoch_ms
    active_window_ms = max(2400, 4 * cooldown_ms + 450)

    ms_left = a.ends_at_epoch_ms - now_ms
    # Avoid firing inside the final 160ms hazard zone where ROUND_EXPIRED wastes our 500ms cooldown.
    if a.ends_at_epoch_ms > 0 and ms_left < 160:
        return None
    if a.ends_at_epoch_ms > 0 and ms_left > active_window_ms:
        return None

    val = vals.get(sid)
    if val is None:
        cap_guess = a.shelf_capacity if a.shelf_capacity > 0 else 350
        zones_count = max(1, len(a.zone_names))
        life = int(zones_count * 850.0 * max(1, cfg.effective_playing_ticks(snap) - 1))
        val = StoreValuation(
            store_id=sid,
            store_name=a.store_name,
            shelf_capacity=cap_guess,
            zones_served=zones_count,
            expected_units_per_tick=50.0,
            expected_optimal_price=40,
            expected_profit_tick=zones_count * 850.0,
            lifetime_profit=life,
            working_capital_needed=7000,
        )

    min_reserve = owned_working_cap + val.working_capital_needed
    if settings.starting_balance > 0:
        min_reserve = max(min_reserve, settings.starting_balance // 9)
    spendable = snap.balance - min_reserve
    if spendable < min_bid:
        return None

    profit_retention_frac = 0.70 if owned_count >= 1 else 0.76
    willingness = java_round(val.lifetime_profit * profit_retention_frac)

    # Store-slot opportunity-cost gate: skip mediocre early single-zone stores even at cheap bids
    # when un-auctioned multi-zone hubs remain!
    if future_pending_count >= slots_left_to_commit and future_option_surplus > 0:
        patience = 0.92 * future_pending_count / (future_pending_count + 3)
        option_cap = val.lifetime_profit - java_round(future_option_surplus * patience)
        if option_cap < willingness:
            willingness = option_cap

    # Anti-DNQ safeguard: tournament rankings place unclassified >> DNQ regardless of score!
    reason = "value_bid"
    if owned_count == 0:
        if total_remaining_rounds <= 2:
            if spendable > willingness:
                willingness = spendable
                reason = "anti_dnq_emergency"
        elif total_remaining_rounds <= 5:
            boosted = java_round(val.lifetime_profit * 1.05)
            if boosted > willingness:
                willingness = boosted
                reason = "anti_dnq_boost"

    slot_budget_cap = spendable
    if slots_left_to_commit >= 2 and future_pending_count >= 2 and val.zones_served < 2 and reason == "value_bid":
        slot_budget_cap = int(spendable * 0.65)

    ceiling = min(willingness, slot_budget_cap, max_bid)
    min_required = max(min_bid, a.current_high_bid + 1)
    if ceiling < min_required:
        return None

    steps_left = (ms_left - 180) // max(cooldown_ms, 250) if a.ends_at_epoch_ms > 0 else 3

    if a.current_high_bid == 0:
        bid_amt = max(min_bid, min(50, ceiling))
    elif steps_left <= 1:
        gap = ceiling - a.current_high_bid
        jump = max(1, java_round(gap * 0.65))
        max_sensible = max(a.current_high_bid + 2500, int(val.lifetime_profit * 0.28))
        if a.current_high_bid + jump > max_sensible and reason != "anti_dnq_emergency":
            jump = max(1, max_sensible - a.current_high_bid)
        bid_amt = min(ceiling, a.current_high_bid + jump)
    else:
        step = min(500, max(25, a.current_high_bid // 35))
        bid_amt = min(ceiling, a.current_high_bid + step)

    bid_amt = max(min_required, bid_amt)
    if bid_amt > ceiling:
        return None

    return BidAction(
        round_id=a.round_id,
        store_id=sid,
        store_name=a.store_name,
        amount=int(bid_amt),
        max_willing_bid=int(ceiling),
        lifetime_value=int(val.lifetime_profit),
        reason=reason,
    )
