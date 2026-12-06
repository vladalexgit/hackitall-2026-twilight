from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from .config import BotConfig, calculate_contract_refund
from .models import ContractRequest, ContractState, java_round
from .pricing import (
    estimate_marginal_unit_cost,
    estimate_steady_state_optimal_sales,
    optimize_store_price_for_stock,
)
from .state import StoreInfo, WorldSnapshot


@dataclass(frozen=True)
class CancelDecision:
    contract_id: int
    store_id: int
    supplier_id: int
    expected_refund: int
    reason: str


@dataclass
class OrderDecision:
    request: ContractRequest
    supplier_name: str
    store_name: str
    upfront_cost: int
    reason: str


def will_arbitrage_cancel_at_end_minus_one(
    cfg: BotConfig,
    snap: WorldSnapshot,
    c: ContractState,
) -> bool:
    if c.duration_ticks < 4:
        return False
    playing_ticks = cfg.effective_playing_ticks(snap)
    if c.end_tick > playing_ticks:
        return False
    pen = cfg.effective_cancel_penalty_pct(snap) / 100.0
    marginal_mult = 2.0 * (1.0 - pen)
    cancel_avg_mult = (1.0 - pen) + (c.duration_ticks * pen) / (c.duration_ticks - 2)
    return marginal_mult > cancel_avg_mult * 1.04


def plan_contract_cancellations(cfg: BotConfig, snap: WorldSnapshot) -> list[CancelDecision]:
    """Identify doomed QUEUED contracts, Step-2 shelf-overflow risks, and EndTick-1 refund arbitrage."""
    if snap.phase != "PLAYING" or not snap.contracts:
        return []

    t = snap.tick
    pen_pct = cfg.effective_cancel_penalty_pct(snap)
    playing_ticks = cfg.effective_playing_ticks(snap)
    rep_cost = estimate_marginal_unit_cost(cfg, snap)

    supplier_by_id = {sup.id: sup for sup in snap.suppliers}
    total_open_supply_cap = sum(sup.remaining_capacity for sup in snap.suppliers)

    contracts = sorted(snap.contracts, key=lambda c: (c.offered_price, c.contract_id))

    store_opt_price: dict[int, int] = {}
    store_steady_sales: dict[int, int] = {}
    for st in snap.my_owned_stores():
        p, sales = estimate_steady_state_optimal_sales(cfg, snap, st)
        store_opt_price[st.id] = p
        store_steady_sales[st.id] = sales

    kept_active_next_tick: dict[int, int] = {}
    total_active_for_store: dict[int, int] = {}
    for c in contracts:
        if c.status == "ACTIVE" and t + 1 <= c.end_tick:
            total_active_for_store[c.store_id] = total_active_for_store.get(c.store_id, 0) + c.quantity_per_tick

    cancels: list[CancelDecision] = []

    for c in contracts:
        refund = calculate_contract_refund(c, t, pen_pct)
        if refund <= 0:
            continue

        if c.status == "QUEUED":
            if t >= c.end_tick - 1:
                cancels.append(
                    CancelDecision(
                        contract_id=c.contract_id,
                        store_id=c.store_id,
                        supplier_id=c.supplier_id,
                        expected_refund=refund,
                        reason="queued_about_to_expire_zero_refund",
                    )
                )
                continue

            if c.duration_ticks >= 3 and t >= c.end_tick - 2:
                cancels.append(
                    CancelDecision(
                        contract_id=c.contract_id,
                        store_id=c.store_id,
                        supplier_id=c.supplier_id,
                        expected_refund=refund,
                        reason="queued_too_late_for_profitable_activation",
                    )
                )
                continue

            if t + 2 > playing_ticks and c.end_tick <= playing_ticks:
                cancels.append(
                    CancelDecision(
                        contract_id=c.contract_id,
                        store_id=c.store_id,
                        supplier_id=c.supplier_id,
                        expected_refund=refund,
                        reason="queued_expires_at_game_end",
                    )
                )
                continue

            submitted_tick = c.end_tick - c.duration_ticks
            if t - submitted_tick >= 2:
                sup = supplier_by_id.get(c.supplier_id)
                if (
                    sup is not None
                    and sup.remaining_capacity < c.quantity_per_tick
                    and total_open_supply_cap >= c.quantity_per_tick
                ):
                    cancels.append(
                        CancelDecision(
                            contract_id=c.contract_id,
                            store_id=c.store_id,
                            supplier_id=c.supplier_id,
                            expected_refund=refund,
                            reason="queued_reroute_to_open_supplier",
                        )
                    )
                    continue

        elif c.status == "ACTIVE":
            st = snap.stores.get(c.store_id)
            if st is None:
                continue
            shelf_cap = st.shelf_capacity if st.shelf_capacity > 0 else 350
            avail_shelf = max(0, shelf_cap - (st.inventory_qty + kept_active_next_tick.get(c.store_id, 0)))
            deliverable = min(c.quantity_per_tick, avail_shelf)

            if deliverable * 10 < c.quantity_per_tick * 3:
                cancels.append(
                    CancelDecision(
                        contract_id=c.contract_id,
                        store_id=c.store_id,
                        supplier_id=c.supplier_id,
                        expected_refund=refund,
                        reason="prevent_step2_shelf_overflow",
                    )
                )
                continue

            if t == c.end_tick - 1:
                marginal_unit_cost = refund / max(1, deliverable)
                opt_p = float(store_opt_price.get(c.store_id, 0))
                if opt_p <= 0:
                    opt_p = cfg.reservation_price(snap) * 0.55
                steady = store_steady_sales.get(c.store_id, 0)
                other_active = total_active_for_store.get(c.store_id, 0) - c.quantity_per_tick

                if t + 1 >= playing_ticks:
                    stock_without_this = st.inventory_qty + kept_active_next_tick.get(c.store_id, 0)
                    if stock_without_this >= int(steady * 0.85) or marginal_unit_cost >= opt_p - 1.0:
                        cancels.append(
                            CancelDecision(
                                contract_id=c.contract_id,
                                store_id=c.store_id,
                                supplier_id=c.supplier_id,
                                expected_refund=refund,
                                reason="final_tick_expiry_arbitrage",
                            )
                        )
                        continue
                elif snap.submitted_contract_count < 4500 and marginal_unit_cost > rep_cost * 1.04:
                    has_coverage = (st.inventory_qty + other_active) >= int(steady * 0.55)
                    unprofitable_anyway = marginal_unit_cost >= opt_p - 2.0
                    sup = supplier_by_id.get(c.supplier_id)
                    sup_rem = sup.remaining_capacity if sup is not None else 0
                    supplier_safe = (sup_rem + c.quantity_per_tick >= c.quantity_per_tick) and (
                        total_open_supply_cap >= c.quantity_per_tick // 2 or has_coverage
                    )
                    if unprofitable_anyway or (has_coverage and supplier_safe):
                        cancels.append(
                            CancelDecision(
                                contract_id=c.contract_id,
                                store_id=c.store_id,
                                supplier_id=c.supplier_id,
                                expected_refund=refund,
                                reason="end_tick_minus_one_refund_arbitrage",
                            )
                        )
                        continue

            kept_active_next_tick[c.store_id] = kept_active_next_tick.get(c.store_id, 0) + c.quantity_per_tick

    return cancels


def plan_new_contracts(
    cfg: BotConfig,
    snap: WorldSnapshot,
    cancelled_ids: set[int] | None = None,
) -> list[OrderDecision]:
    """
    Simulate forward inventory pipelines per owned store and allocate new supplier contracts
    across the cheapest open drills while respecting cash, duration, shelf, and contract caps.
    """
    if snap.phase != "PLAYING":
        return []
    my_stores = snap.my_owned_stores()
    if not my_stores or not snap.suppliers:
        return []

    cancelled = cancelled_ids or set()
    t = snap.tick
    playing_ticks = cfg.effective_playing_ticks(snap)
    if t + 2 > playing_ticks:
        return []

    max_dur = cfg.effective_max_contract_duration(snap)
    if max_dur < 2:
        return []  # durationTicks == 1 never activates!
    if snap.submitted_contract_count >= 4850:
        return []

    # Optimal late-game non-expiring duration: EndTick == playingTicks + 1!
    dur = max_dur
    optimal_endgame_dur = playing_ticks - t + 1
    if 2 <= optimal_endgame_dur < dur:
        dur = optimal_endgame_dur

    live_contracts = [
        c for c in snap.contracts if c.contract_id not in cancelled and c.status in ("ACTIVE", "QUEUED")
    ]
    live_count = len(live_contracts)
    if live_count >= 245:
        return []

    suppliers = [copy.copy(s) for s in snap.suppliers]
    freed_by_supplier: dict[int, int] = {}
    for c in snap.contracts:
        if c.contract_id in cancelled and c.status == "ACTIVE" and c.start_tick is not None:
            freed_by_supplier[c.supplier_id] = freed_by_supplier.get(c.supplier_id, 0) + c.quantity_per_tick
    for sup in suppliers:
        freed = freed_by_supplier.get(sup.id, 0)
        if freed > 0:
            sup.used_capacity = max(0, sup.used_capacity - freed)

    pen_pct = cfg.effective_cancel_penalty_pct(snap)
    working_balance = snap.balance + sum(
        calculate_contract_refund(c, t, pen_pct)
        for c in snap.contracts
        if c.contract_id in cancelled
    )

    window_start = t + 2
    last_planned_tick = t + dur
    if dur >= 4 and last_planned_tick <= playing_ticks:
        pen = pen_pct / 100.0
        if 2.0 * (1.0 - pen) > ((1.0 - pen) + (dur * pen) / (dur - 2)) * 1.04:
            last_planned_tick = t + dur - 1
    window_end = max(window_start, min(playing_ticks, last_planned_tick))
    horizon_ticks = window_end - window_start + 1

    needs: list[tuple[StoreInfo, int, int, int]] = []  # (store, opt_price, steady_sales, needed_qty)

    for st in my_stores:
        shelf_cap = st.shelf_capacity if st.shelf_capacity > 0 else 350
        opt_price, steady_sales = estimate_steady_state_optimal_sales(cfg, snap, st)
        if steady_sales <= 0:
            continue

        deliv_t1 = 0
        deliv_t2 = 0
        existing_window_total = 0

        for c in live_contracts:
            if c.store_id != st.id:
                continue
            eff_last_tick = (
                c.end_tick - 1 if will_arbitrage_cancel_at_end_minus_one(cfg, snap, c) else c.end_tick
            )
            if c.status == "ACTIVE":
                if t + 1 <= eff_last_tick:
                    deliv_t1 += c.quantity_per_tick
                if t + 2 <= eff_last_tick:
                    deliv_t2 += c.quantity_per_tick
                for tau in range(window_start, window_end + 1):
                    if tau <= eff_last_tick:
                        existing_window_total += c.quantity_per_tick
            elif c.status == "QUEUED" and t + 1 < c.end_tick:
                if t + 2 <= eff_last_tick:
                    deliv_t2 += c.quantity_per_tick
                for tau in range(window_start, window_end + 1):
                    if t + 2 <= tau <= eff_last_tick:
                        existing_window_total += c.quantity_per_tick

        stock_at_t1_shop = min(shelf_cap, st.inventory_qty + deliv_t1)
        _, pred_sold_t1, _ = optimize_store_price_for_stock(cfg, snap, st, stock_at_t1_shop, deliv_t2)
        inv_after_t1 = max(0, stock_at_t1_shop - pred_sold_t1)

        target_end_buffer = min(java_round(0.32 * steady_sales), max(0, shelf_cap - steady_sales - 4))
        if window_end >= playing_ticks:
            target_end_buffer = 0
        elif window_end >= playing_ticks - 2:
            target_end_buffer //= 2

        total_desired = horizon_ticks * steady_sales + target_end_buffer - inv_after_t1 - existing_window_total
        if total_desired <= 0:
            continue
        needed_per_tick = math.ceil(total_desired / horizon_ticks)

        max_safe = min(shelf_cap - inv_after_t1 - deliv_t2, int(shelf_cap * 0.92) - deliv_t2)
        if max_safe <= 0:
            continue
        needed_per_tick = min(needed_per_tick, max_safe)

        min_order = max(3, steady_sales // 7)
        if needed_per_tick < min_order and (inv_after_t1 + existing_window_total) > steady_sales:
            continue

        min_unit_cost = float(snap.min_supplier_price)
        if dur > horizon_ticks:
            pen = pen_pct / 100.0
            min_unit_cost *= (1.0 - pen) + (dur * pen) / horizon_ticks
        if opt_price - min_unit_cost < 2.0:
            continue

        needs.append((st, opt_price, steady_sales, needed_per_tick))

    if not needs:
        return []

    needs.sort(key=lambda item: (item[1], item[3]), reverse=True)
    orders: list[OrderDecision] = []

    for st, opt_price, _steady, needed_qty in needs:
        rem_qty = needed_qty
        while rem_qty > 0 and live_count < 245 and working_balance > 0:
            best_idx = -1
            best_offer = 0
            best_chunk = 0
            best_score = float("inf")

            for i, sup in enumerate(suppliers):
                if sup.capacity_per_tick <= 0:
                    continue
                free_cap = sup.remaining_capacity
                uncontested_cap = free_cap
                if sup.queued_quantity is not None and sup.queued_quantity > 0:
                    uncontested_cap = max(0, free_cap - sup.queued_quantity)

                utilization = sup.used_capacity / sup.capacity_per_tick

                if uncontested_cap >= 4:
                    chunk = min(rem_qty, uncontested_cap)
                    offer = sup.price_per_unit
                    if utilization > 0.45 or (sup.queued_quantity is not None and sup.queued_quantity > 0):
                        offer = sup.price_per_unit + 1
                    if utilization > 0.80:
                        offer = sup.price_per_unit + 2
                elif free_cap >= 4:
                    chunk = min(rem_qty, free_cap)
                    offer = sup.price_per_unit + 3
                else:
                    chunk = min(rem_qty, max(1, sup.capacity_per_tick // 4))
                    offer = sup.price_per_unit + 4

                eff_mult = 1.15
                if dur > horizon_ticks:
                    pen = pen_pct / 100.0
                    eff_mult = (1.0 - pen) + (dur * pen) / horizon_ticks
                if offer * eff_mult >= opt_price - 2.5:
                    continue

                cost_per_unit_contract = max(1, offer * dur)
                max_affordable = working_balance // cost_per_unit_contract
                if max_affordable < 2:
                    continue
                chunk = min(chunk, int(max_affordable))
                if chunk <= 0:
                    continue

                virtual_cost = float(offer)
                if free_cap < 4:
                    virtual_cost += 100.0
                elif uncontested_cap < 4:
                    virtual_cost += 6.0

                if virtual_cost < best_score:
                    best_score = virtual_cost
                    best_idx = i
                    best_offer = offer
                    best_chunk = chunk

            if best_idx < 0 or best_chunk <= 0:
                break

            sup = suppliers[best_idx]
            upfront = best_offer * best_chunk * dur
            if upfront <= 0 or upfront > working_balance:
                break

            orders.append(
                OrderDecision(
                    request=ContractRequest(
                        supplier_id=sup.id,
                        store_id=st.id,
                        quantity_per_tick=int(best_chunk),
                        offered_price=int(best_offer),
                        duration_ticks=int(dur),
                    ),
                    supplier_name=sup.name,
                    store_name=st.name,
                    upfront_cost=int(upfront),
                    reason="pipeline_replenish",
                )
            )

            working_balance -= upfront
            rem_qty -= best_chunk
            live_count += 1
            sup.used_capacity = min(sup.capacity_per_tick, sup.used_capacity + best_chunk)

            if best_score >= 100.0:
                break

    return orders
