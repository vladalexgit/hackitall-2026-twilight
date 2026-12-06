from __future__ import annotations

import math
from dataclasses import dataclass

from .config import BotConfig
from .models import java_round
from .state import StoreInfo, WorldSnapshot


@dataclass(frozen=True)
class PriceDecision:
    store_id: int
    store_name: str
    target_price: int
    current_price: int
    expected_next_stock: int
    predicted_sales: int
    predicted_demand: int
    shield_active: bool


def plan_store_prices(cfg: BotConfig, snap: WorldSnapshot) -> list[PriceDecision]:
    """Compute optimal retail prices (or Stockout Shield when upcoming stock is 0) for owned stores."""
    my_stores = snap.my_owned_stores()
    if not my_stores:
        return []

    active_next: dict[int, int] = {}
    expected_tick_plus2: dict[int, int] = {}
    next_tick = snap.tick + 1

    for c in snap.contracts:
        if c.status == "ACTIVE":
            if next_tick <= c.end_tick:
                active_next[c.store_id] = active_next.get(c.store_id, 0) + c.quantity_per_tick
            if next_tick + 1 <= c.end_tick:
                expected_tick_plus2[c.store_id] = expected_tick_plus2.get(c.store_id, 0) + c.quantity_per_tick
        elif c.status == "QUEUED":
            if next_tick < c.end_tick and next_tick + 1 <= c.end_tick:
                expected_tick_plus2[c.store_id] = expected_tick_plus2.get(c.store_id, 0) + c.quantity_per_tick

    decisions: list[PriceDecision] = []
    for st in my_stores:
        shelf_cap = st.shelf_capacity if st.shelf_capacity > 0 else 350
        exp_stock = min(shelf_cap, st.inventory_qty + active_next.get(st.id, 0))

        if snap.phase == "AUCTION" or exp_stock <= 0:
            shield = cfg.stockout_shield_price(snap)
            decisions.append(
                PriceDecision(
                    store_id=st.id,
                    store_name=st.name,
                    target_price=shield,
                    current_price=st.our_set_price,
                    expected_next_stock=0,
                    predicted_sales=0,
                    predicted_demand=0,
                    shield_active=True,
                )
            )
            continue

        opt_price, pred_sales, pred_demand = optimize_store_price_for_stock(
            cfg, snap, st, exp_stock, expected_tick_plus2.get(st.id, 0)
        )
        decisions.append(
            PriceDecision(
                store_id=st.id,
                store_name=st.name,
                target_price=opt_price,
                current_price=st.our_set_price,
                expected_next_stock=exp_stock,
                predicted_sales=pred_sales,
                predicted_demand=pred_demand,
                shield_active=False,
            )
        )

    return decisions


def estimate_steady_state_optimal_sales(
    cfg: BotConfig,
    snap: WorldSnapshot,
    st: StoreInfo,
) -> tuple[int, int]:
    """Return unconstrained steady-state (optimal_price, expected_units_sold_per_tick)."""
    shelf_cap = st.shelf_capacity if st.shelf_capacity > 0 else 350
    opt_p, sold, _ = optimize_store_price_for_stock(cfg, snap, st, shelf_cap, 0)
    return opt_p, sold


def optimize_store_price_for_stock(
    cfg: BotConfig,
    snap: WorldSnapshot,
    st: StoreInfo,
    available_stock: int,
    incoming_tick_plus2: int,
) -> tuple[int, int, int]:
    """
    Evaluate every candidate integer price using exact SimulationEngine customer rounding,
    largest-remainder multi-zone stock allocation, fulfillment delta, rival price comparison,
    Step-2 overflow prevention, and end-game shelf liquidation.
    """
    res_price = cfg.reservation_price(snap)
    demand_per_cust = cfg.effective_demand_per_customer(snap)
    shelf_cap = st.shelf_capacity if st.shelf_capacity > 0 else max(available_stock, 350)

    min_cost = float(snap.min_supplier_price) if snap.min_supplier_price > 0 else 18.0
    rep_cost = estimate_marginal_unit_cost(cfg, snap)

    playing_ticks = cfg.effective_playing_ticks(snap)
    ticks_remaining = max(1, playing_ticks - snap.tick)
    future_ticks_after = ticks_remaining - 1

    unit_opp_cost = rep_cost
    if ticks_remaining == 1:
        unit_opp_cost = min_cost
    elif ticks_remaining == 2:
        unit_opp_cost = 0.45 * rep_cost + 0.55 * min_cost
    elif ticks_remaining == 3:
        unit_opp_cost = 0.75 * rep_cost + 0.25 * min_cost

    # Zone contexts sorted by ascending zone ID (matches SimulationEngine tie-breaking).
    sorted_zone_ids = sorted(st.zone_ids)
    default_rival_price = 0.46 * res_price + 0.54 * rep_cost

    zones_ctx: list[tuple[int, bool, int, float, float]] = []
    # tuple: (pool, has_rivals, rival_pool, rival_price, d_cust_d_rating)

    for zid in sorted_zone_ids:
        z = snap.zones.get(zid)
        if z is None or z.population <= 0:
            continue
        total_rating = 0.0
        rival_rating_sum = 0.0
        vis_price_weighted = 0.0
        vis_weight = 0.0
        rival_store_count = 0

        for sid in z.store_ids:
            other = snap.stores.get(sid)
            if other is None or not other.owner:
                continue
            r = other.rating if other.rating > 0 else snap.initial_rating
            total_rating += r
            if sid != st.id and other.owner != snap.team_name:
                rival_rating_sum += r
                rival_store_count += 1
                if other.public_price > 0:
                    vis_price_weighted += r * other.public_price
                    vis_weight += r

        my_rating = st.rating if st.rating > 0 else snap.initial_rating
        if total_rating <= 0:
            total_rating = my_rating

        customers = java_round(z.population * my_rating / total_rating)
        pool = java_round(customers * demand_per_cust)

        rival_cust = max(0, z.population - customers) if total_rating > my_rating else 0
        rival_pool = java_round(rival_cust * demand_per_cust)

        if vis_weight > 0:
            r_price = vis_price_weighted / vis_weight
        elif zid in snap.zone_rival_price_ema and snap.zone_rival_price_ema[zid] > 0:
            r_price = snap.zone_rival_price_ema[zid]
        else:
            r_price = default_rival_price

        d_cust = (
            z.population * rival_rating_sum / (total_rating * total_rating)
            if rival_rating_sum > 0 and total_rating > 0
            else 0.0
        )
        has_rivals = rival_store_count > 0 or (total_rating > my_rating + 1e-6)
        zones_ctx.append((pool, has_rivals, rival_pool, r_price, d_cust))

    total_d_cust = sum(zc[4] for zc in zones_ctx)
    total_pool = sum(zc[0] for zc in zones_ctx)

    ref_price = 0.50 * (res_price + rep_cost)
    ref_willing_frac = max(0.15, 1.0 - ref_price / res_price)
    ref_margin = max(2.0, ref_price - rep_cost)
    horizon = min(float(future_ticks_after), 32.0)

    cap_headroom = 1.0
    est_steady_demand = total_pool * ref_willing_frac
    if est_steady_demand > shelf_cap * 0.85:
        cap_headroom = max(0.10, (shelf_cap - est_steady_demand * 0.5) / shelf_cap)
    rating_shadow_value = total_d_cust * demand_per_cust * ref_willing_frac * ref_margin * horizon * cap_headroom

    min_search_price = max(1, math.floor(min_cost * 0.85))
    max_search_price = min(1_000_000, max(min_search_price, math.ceil(res_price) - 1))

    best_score = float("-inf")
    best_price = max(min_search_price, java_round(ref_price))
    best_sold = 0
    best_demanded = 0

    for p in range(min_search_price, max_search_price + 1):
        frac = max(0.0, 1.0 - p / res_price)
        demands = [java_round(zc[0] * frac) for zc in zones_ctx]
        total_dem = sum(demands)
        if total_dem == 0:
            continue

        allocated = simulate_allocate_stock(available_stock, demands)
        total_sold = sum(allocated)

        immediate_profit = total_sold * (p - unit_opp_cost)

        rem_after_shop = available_stock - total_sold
        overflow_next = (rem_after_shop + incoming_tick_plus2) - shelf_cap
        overflow_penalty = overflow_next * rep_cost if overflow_next > 0 else 0.0

        rating_value = 0.0
        if future_ticks_after > 0 and rating_shadow_value > 0:
            fulfill_delta = simulate_fulfillment_delta(cfg, total_dem, total_sold)
            price_delta = 0.0
            if total_sold > 0:
                for my_qty, zc in zip(allocated, zones_ctx):
                    if my_qty <= 0 or not zc[1]:
                        continue
                    riv_frac = max(0.0, 1.0 - zc[3] / res_price)
                    riv_qty = java_round(zc[2] * riv_frac)
                    if riv_qty <= 0:
                        continue
                    zone_avg = (my_qty * p + riv_qty * zc[3]) / (my_qty + riv_qty)
                    if zone_avg > 0:
                        diff = (zone_avg - p) / zone_avg
                        price_delta += (my_qty / total_sold) * diff * cfg.rating_delta_scale

            clamped_next = min(cfg.max_rating, max(cfg.min_rating, st.rating + fulfill_delta + price_delta))
            rating_value = rating_shadow_value * (clamped_next - st.rating)

        total_objective = immediate_profit - overflow_penalty + rating_value
        if total_objective >= best_score - 1e-9:
            best_score = total_objective
            best_price = p
            best_sold = total_sold
            best_demanded = total_dem

    return best_price, best_sold, best_demanded


def estimate_marginal_unit_cost(cfg: BotConfig, snap: WorldSnapshot) -> float:
    base = float(snap.min_supplier_price) if snap.min_supplier_price > 0 else 19.0
    found_open = False
    for sup in snap.suppliers:
        if sup.remaining_capacity >= 15:
            base = float(sup.price_per_unit)
            found_open = True
            break
    if not found_open and snap.avg_supplier_price > 0:
        base = snap.avg_supplier_price + 2.0

    max_dur = cfg.effective_max_contract_duration(snap)
    overhead = 1.15
    if max_dur >= 3:
        pen = cfg.effective_cancel_penalty_pct(snap) / 100.0
        cancel_mult = (1.0 - pen) + (max_dur * pen) / (max_dur - 2)
        expire_mult = max_dur / (max_dur - 1)
        overhead = min(cancel_mult, expire_mult)
    elif max_dur == 2:
        overhead = 2.0
    return base * overhead


def simulate_allocate_stock(stock: int, demand: list[int]) -> list[int]:
    """Mirror SimulationEngine.allocateStock (Java) bit-for-bit."""
    n = len(demand)
    allocated = [0] * n
    total_demand = sum(demand)
    if total_demand == 0 or stock <= 0:
        return allocated

    available = min(stock, total_demand)
    leftover = available
    remainders = [0] * n
    for i, q in enumerate(demand):
        num = available * q
        alloc = num // total_demand
        allocated[i] = alloc
        leftover -= alloc
        remainders[i] = num % total_demand

    indices = sorted(range(n), key=lambda idx: (-remainders[idx], idx))
    for k in range(leftover):
        allocated[indices[k]] += 1
    return allocated


def simulate_fulfillment_delta(cfg: BotConfig, demanded: int, sold: int) -> float:
    if demanded <= 0:
        return 0.0
    fulfilled = sold / demanded
    if fulfilled >= cfg.fulfillment_target:
        return (fulfilled - cfg.fulfillment_target) * cfg.fulfillment_reward_scale
    return -(cfg.fulfillment_target - fulfilled) * cfg.stockout_penalty_scale
