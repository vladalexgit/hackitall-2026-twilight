from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import ContractState, java_round

if TYPE_CHECKING:
    from .state import WorldSnapshot


@dataclass(frozen=True)
class BotConfig:
    """
    Tunable game & strategy parameters.
    Defaults match GameProperties.java in game-server; parameters not exposed in GET /game/state
    can be overridden via CLI flags AND are auto-calibrated at runtime from server feedback.
    """

    display_name: str = ""
    playing_ticks: int = 0  # 0 = auto-infer from server maxDurationTicks / max_duration_fraction
    expected_auction_ticks: int = 50
    tick_interval_ms: int = 2000

    max_duration_fraction: float = 0.1
    cancel_penalty_percent: int = 20

    demand_per_customer: float = 1.5
    demand_elasticity_k: float = 3.0
    fulfillment_target: float = 0.8
    fulfillment_reward_scale: float = 0.02
    stockout_penalty_scale: float = 0.05
    rating_delta_scale: float = 0.05
    min_rating: float = 0.5
    max_rating: float = 5.0

    keep_alive: bool = False

    def effective_playing_ticks(self, snap: WorldSnapshot) -> int:
        if self.playing_ticks > 0:
            return max(self.playing_ticks, snap.tick + 5 if snap.tick > self.playing_ticks else self.playing_ticks)
        if snap.confirmed_max_duration_ticks > 0 and self.max_duration_fraction > 0:
            inferred = max(
                snap.confirmed_max_duration_ticks,
                java_round(snap.confirmed_max_duration_ticks / self.max_duration_fraction),
            )
            return snap.tick + 2 if snap.tick >= inferred else inferred
        est = self.expected_auction_ticks if self.expected_auction_ticks > 0 else 50
        return snap.tick + 10 if snap.tick >= est else est

    def effective_max_contract_duration(self, snap: WorldSnapshot) -> int:
        if snap.confirmed_max_duration_ticks > 0:
            return snap.confirmed_max_duration_ticks
        ticks = self.effective_playing_ticks(snap)
        frac_cap = math.floor(ticks * self.max_duration_fraction)
        return max(1, min(ticks, frac_cap))

    def effective_cancel_penalty_pct(self, snap: WorldSnapshot) -> int:
        if snap.inferred_cancel_penalty_pct is not None:
            return snap.inferred_cancel_penalty_pct
        return self.cancel_penalty_percent

    def effective_demand_per_customer(self, snap: WorldSnapshot) -> float:
        if snap.observed_elastic_demand_mult is not None and snap.observed_elastic_demand_mult > 0:
            return snap.observed_elastic_demand_mult
        return self.demand_per_customer

    def reservation_price(self, snap: WorldSnapshot) -> float:
        avg_cost = snap.avg_supplier_price if snap.avg_supplier_price > 0 else 22.0
        return self.demand_elasticity_k * avg_cost

    def stockout_shield_price(self, snap: WorldSnapshot) -> int:
        """
        Return an integer retail price strictly above ReservationPrice so willingDemand == 0
        whenever upcoming shelf stock is 0 (avoiding the -0.04 stockout rating penalty).
        """
        res = self.reservation_price(snap)
        shield = math.ceil(res * 4.0) + 100
        return min(1_000_000, max(1000, shield))


def calculate_contract_refund(
    contract: ContractState,
    current_tick: int,
    penalty_percent: int,
) -> int:
    """Mirror ContractRefundCalculator.java bit-for-bit (including floor rounding on penalty)."""
    if contract.start_tick is None and current_tick >= contract.end_tick:
        return 0
    cost_per_tick = contract.offered_price * contract.quantity_per_tick
    original_cost = cost_per_tick * contract.duration_ticks
    rem_ticks = contract.duration_ticks
    if contract.start_tick is not None:
        elapsed = current_tick - contract.start_tick
        rem_ticks = max(0, contract.duration_ticks - elapsed)
    remaining_cost = cost_per_tick * rem_ticks
    pen = int(penalty_percent)
    penalty = (remaining_cost // 100) * pen + ((remaining_cost % 100) * pen) // 100
    refund = remaining_cost - penalty
    return max(0, min(original_cost, refund))
