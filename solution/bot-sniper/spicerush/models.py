from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

PRODUCT_CATEGORY = "PRODUCE"
QUALITY_TIER = "STANDARD"


def java_round(x: float) -> int:
    """Match Java's Math.round(double) = floor(x + 0.5) instead of Python's banker's rounding."""
    return math.floor(x + 0.5)


def strict_int(value: int, field_name: str) -> int:
    """Ensure write-request numeric fields serialize as strict JSON integers (never bool/float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be a strict int, got {type(value).__name__}: {value!r}")
    return value


# --- SSE Event Models ---


@dataclass(frozen=True)
class LeaderboardEntry:
    team_name: str
    score: int
    balance: int
    total_revenue: int
    classification_status: str | None = None
    dsq_reason: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LeaderboardEntry:
        return cls(
            team_name=str(d.get("teamName", "")),
            score=int(d.get("score", 0)),
            balance=int(d.get("balance", 0)),
            total_revenue=int(d.get("totalRevenue", 0)),
            classification_status=d.get("classificationStatus"),
            dsq_reason=d.get("dsqReason"),
        )


@dataclass(frozen=True)
class TickEvent:
    tick: int
    phase: str
    leaderboard: tuple[LeaderboardEntry, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TickEvent:
        lb = tuple(LeaderboardEntry.from_dict(x) for x in (d.get("leaderboard") or ()))
        return cls(
            tick=int(d.get("tick", 0)),
            phase=str(d.get("phase", "")),
            leaderboard=lb,
        )


@dataclass(frozen=True)
class AuctionEvent:
    round_id: int
    store_name: str
    shelf_capacity: int
    current_high_bid: int
    current_leader: str
    ends_at_epoch_ms: int
    restricted: bool
    status: str  # "OPEN" or "CLOSED"
    zone_names: tuple[str, ...] = ()
    win_outcome: str | None = None  # "HIGH_BIDDER", "FALLBACK", "NO_BIDS", "NO_WINNER"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AuctionEvent:
        return cls(
            round_id=int(d.get("roundId", 0)),
            store_name=str(d.get("storeName", "")),
            shelf_capacity=int(d.get("shelfCapacity", 0)),
            current_high_bid=int(d.get("currentHighBid", 0)),
            current_leader=str(d.get("currentLeader") or ""),
            ends_at_epoch_ms=int(d.get("endsAtEpochMs", 0)),
            restricted=bool(d.get("restricted", False)),
            status=str(d.get("status", "")),
            zone_names=tuple(str(z) for z in (d.get("zoneNames") or ())),
            win_outcome=d.get("winOutcome"),
        )


@dataclass(frozen=True)
class InventoryItem:
    product_category: str
    quality_tier: str
    quantity: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InventoryItem:
        return cls(
            product_category=str(d.get("productCategory", "")),
            quality_tier=str(d.get("qualityTier", "")),
            quantity=int(d.get("quantity", 0)),
        )


@dataclass(frozen=True)
class MarketStore:
    store_id: int
    store_name: str
    rating: float
    shelf_capacity: int
    used_shelf_space: int
    inventory: tuple[InventoryItem, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MarketStore:
        inv = tuple(InventoryItem.from_dict(x) for x in (d.get("inventory") or ()))
        return cls(
            store_id=int(d.get("storeId", 0)),
            store_name=str(d.get("storeName", "")),
            rating=float(d.get("rating", 0.0)),
            shelf_capacity=int(d.get("shelfCapacity", 0)),
            used_shelf_space=int(d.get("usedShelfSpace", 0)),
            inventory=inv,
        )


@dataclass(frozen=True)
class MarketEvent:
    stores: tuple[MarketStore, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MarketEvent:
        return cls(stores=tuple(MarketStore.from_dict(x) for x in (d.get("stores") or ())))


@dataclass(frozen=True)
class ContractState:
    contract_id: int
    supplier_id: int
    supplier_name: str
    store_id: int
    quantity_per_tick: int
    offered_price: int
    duration_ticks: int
    start_tick: int | None
    end_tick: int
    status: str  # "QUEUED", "ACTIVE", "CANCELLED", "EXPIRED"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ContractState:
        st_raw = d.get("startTick")
        return cls(
            contract_id=int(d.get("contractId", 0)),
            supplier_id=int(d.get("supplierId", 0)),
            supplier_name=str(d.get("supplierName", "")),
            store_id=int(d.get("storeId", 0)),
            quantity_per_tick=int(d.get("quantityPerTick", 0)),
            offered_price=int(d.get("offeredPrice", 0)),
            duration_ticks=int(d.get("durationTicks", 0)),
            start_tick=int(st_raw) if st_raw is not None else None,
            end_tick=int(d.get("endTick", 0)),
            status=str(d.get("status", "")),
        )


@dataclass(frozen=True)
class ContractsEvent:
    contracts: tuple[ContractState, ...] = ()
    expired: tuple[int, ...] = ()
    cancelled: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ContractsEvent:
        return cls(
            contracts=tuple(ContractState.from_dict(x) for x in (d.get("contracts") or ())),
            expired=tuple(int(x) for x in (d.get("expired") or ())),
            cancelled=tuple(int(x) for x in (d.get("cancelled") or ())),
        )


@dataclass(frozen=True)
class StoreStat:
    store_id: int
    store_name: str
    rating: float
    owner_team: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StoreStat:
        return cls(
            store_id=int(d.get("storeId", 0)),
            store_name=str(d.get("storeName", "")),
            rating=float(d.get("rating", 0.0)),
            owner_team=str(d.get("ownerTeam") or ""),
        )


@dataclass(frozen=True)
class ZoneStat:
    zone_id: int
    zone_name: str
    population: int
    stores: tuple[StoreStat, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ZoneStat:
        return cls(
            zone_id=int(d.get("zoneId", 0)),
            zone_name=str(d.get("zoneName", "")),
            population=int(d.get("population", 0)),
            stores=tuple(StoreStat.from_dict(x) for x in (d.get("stores") or ())),
        )


@dataclass(frozen=True)
class ZoneStatsEvent:
    zones: tuple[ZoneStat, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ZoneStatsEvent:
        return cls(zones=tuple(ZoneStat.from_dict(x) for x in (d.get("zones") or ())))


@dataclass(frozen=True)
class SSEEvent:
    tick: TickEvent | None = None
    auction: AuctionEvent | None = None
    market: MarketEvent | None = None
    contracts: ContractsEvent | None = None
    zone_stats: ZoneStatsEvent | None = None
    heartbeat: bool = False
    connected: bool = False


# --- REST Response & Request Models ---


@dataclass(frozen=True)
class TeamInfo:
    team_name: str
    display_name: str
    balance: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TeamInfo:
        tname = str(d.get("teamName", ""))
        return cls(
            team_name=tname,
            display_name=str(d.get("displayName") or tname),
            balance=int(d.get("balance", 0)),
        )


@dataclass(frozen=True)
class AuctionSettings:
    starting_balance: int = 100_000
    round_duration_seconds: int = 10
    poll_interval_ms: int = 250
    bid_cooldown_ms: int = 500
    max_stores_per_team: int = 2
    min_bid: int = 1
    max_bid: int = 1_000_000

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> AuctionSettings:
        if not d:
            return cls()
        return cls(
            starting_balance=int(d.get("startingBalance", 100_000)),
            round_duration_seconds=int(d.get("roundDurationSeconds", 10)),
            poll_interval_ms=int(d.get("pollIntervalMs", 250)),
            bid_cooldown_ms=int(d.get("bidCooldownMs", 500)),
            max_stores_per_team=int(d.get("maxStoresPerTeam", 2)),
            min_bid=int(d.get("minBid", 1)),
            max_bid=int(d.get("maxBid", 1_000_000)),
        )


@dataclass(frozen=True)
class StorePriceSlot:
    product_category: str
    quality_tier: str
    price: int

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StorePriceSlot:
        return cls(
            product_category=str(d.get("productCategory", "")),
            quality_tier=str(d.get("qualityTier", "")),
            price=int(d.get("price", 0)),
        )


@dataclass(frozen=True)
class StoreFinancials:
    tick: int = 0
    window_ticks: int | None = None
    total_revenue: int | None = None
    recent_revenue: int | None = None
    previous_revenue: int | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> StoreFinancials | None:
        if not d:
            return None
        return cls(
            tick=int(d.get("tick", 0)),
            window_ticks=int(d["windowTicks"]) if d.get("windowTicks") is not None else None,
            total_revenue=int(d["totalRevenue"]) if d.get("totalRevenue") is not None else None,
            recent_revenue=int(d["recentRevenue"]) if d.get("recentRevenue") is not None else None,
            previous_revenue=int(d["previousRevenue"]) if d.get("previousRevenue") is not None else None,
        )


@dataclass(frozen=True)
class StateStore:
    id: int
    name: str
    rating: float
    owner: str | None = None
    pricing: tuple[StorePriceSlot, ...] | None = None
    financials: StoreFinancials | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StateStore:
        raw_pricing = d.get("pricing")
        pricing = tuple(StorePriceSlot.from_dict(p) for p in raw_pricing) if raw_pricing is not None else None
        return cls(
            id=int(d.get("id", 0)),
            name=str(d.get("name", "")),
            rating=float(d.get("rating", 0.0)),
            owner=str(d["owner"]) if d.get("owner") else None,
            pricing=pricing,
            financials=StoreFinancials.from_dict(d.get("financials")),
        )


@dataclass(frozen=True)
class StateZone:
    id: int
    name: str
    population: int
    store_ids: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StateZone:
        return cls(
            id=int(d.get("id", 0)),
            name=str(d.get("name", "")),
            population=int(d.get("population", 0)),
            store_ids=tuple(int(x) for x in (d.get("storeIds") or ())),
        )


@dataclass(frozen=True)
class GameStateResponse:
    phase: str
    game_name: str | None
    map_id: int | None
    tick: int
    auction_settings: AuctionSettings
    team_display_names: dict[str, str] = field(default_factory=dict)
    store_revenue_visible: bool = False
    store_revenue_summary_visible: bool = False
    supplier_assoc_visible: bool = False
    stores: tuple[StateStore, ...] = ()
    zones: tuple[StateZone, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GameStateResponse:
        raw_tdn = d.get("teamDisplayNames") or {}
        tdn = {str(k): str(v or k) for k, v in raw_tdn.items()}
        return cls(
            phase=str(d.get("phase", "")),
            game_name=str(d["gameName"]) if d.get("gameName") else None,
            map_id=int(d["mapId"]) if d.get("mapId") is not None else None,
            tick=int(d.get("tick", 0)),
            auction_settings=AuctionSettings.from_dict(d.get("auctionSettings")),
            team_display_names=tdn,
            store_revenue_visible=bool(d.get("storeRevenueVisible", False)),
            store_revenue_summary_visible=bool(d.get("storeRevenueSummaryVisible", False)),
            supplier_assoc_visible=bool(d.get("supplierAssociationsVisible", False)),
            stores=tuple(StateStore.from_dict(x) for x in (d.get("stores") or ())),
            zones=tuple(StateZone.from_dict(x) for x in (d.get("zones") or ())),
        )


@dataclass(frozen=True)
class StoreDetailResponse:
    id: int
    name: str
    rating: float
    shelf_capacity: int
    owner: str | None = None
    inventory: tuple[InventoryItem, ...] | None = None
    pricing: tuple[StorePriceSlot, ...] | None = None
    financials: StoreFinancials | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StoreDetailResponse:
        raw_inv = d.get("inventory")
        inv = tuple(InventoryItem.from_dict(x) for x in raw_inv) if raw_inv is not None else None
        raw_pricing = d.get("pricing")
        pricing = tuple(StorePriceSlot.from_dict(x) for x in raw_pricing) if raw_pricing is not None else None
        return cls(
            id=int(d.get("id", 0)),
            name=str(d.get("name", "")),
            rating=float(d.get("rating", 0.0)),
            shelf_capacity=int(d.get("shelfCapacity", 0)),
            owner=str(d["owner"]) if d.get("owner") else None,
            inventory=inv,
            pricing=pricing,
            financials=StoreFinancials.from_dict(d.get("financials")),
        )


@dataclass
class Supplier:
    id: int
    name: str
    product_category: str
    quality_tier: str
    price_per_unit: int
    capacity_per_tick: int
    used_capacity: int
    active_teams: tuple[str, ...] | None = None
    queued_quantity: int | None = None

    @property
    def remaining_capacity(self) -> int:
        return max(0, self.capacity_per_tick - self.used_capacity)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Supplier:
        raw_teams = d.get("activeTeams")
        raw_queued = d.get("queuedQuantity")
        return cls(
            id=int(d.get("id", 0)),
            name=str(d.get("name", "")),
            product_category=str(d.get("productCategory", "")),
            quality_tier=str(d.get("qualityTier", "")),
            price_per_unit=int(d.get("pricePerUnit", 0)),
            capacity_per_tick=int(d.get("capacityPerTick", 0)),
            used_capacity=int(d.get("usedCapacity", 0)),
            active_teams=tuple(str(t) for t in raw_teams) if raw_teams is not None else None,
            queued_quantity=int(raw_queued) if raw_queued is not None else None,
        )


@dataclass
class ContractRequest:
    supplier_id: int
    store_id: int
    quantity_per_tick: int
    offered_price: int
    duration_ticks: int

    def to_payload(self) -> dict[str, int]:
        return {
            "supplierId": strict_int(self.supplier_id, "supplierId"),
            "storeId": strict_int(self.store_id, "storeId"),
            "quantityPerTick": strict_int(self.quantity_per_tick, "quantityPerTick"),
            "offeredPrice": strict_int(self.offered_price, "offeredPrice"),
            "durationTicks": strict_int(self.duration_ticks, "durationTicks"),
        }
