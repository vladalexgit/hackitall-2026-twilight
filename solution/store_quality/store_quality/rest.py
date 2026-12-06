"""Build a `StoreQualityModel` from the server's plain JSON (any bot, any language's JSON -> dicts).

Inputs are exactly what the REST API returns:
    game_state   GET /game/state      (zones[].storeIds/population, stores[].owner, auctionSettings)
    shelves      {storeId: shelfCapacity}   from GET /stores/{id}  (missing -> 350)
    suppliers    GET /suppliers       (pricePerUnit, capacityPerTick)
    leaderboard  GET /leaderboard     (teamName, balance)
    me           your teamName
Optional: `closed_unowned` store ids whose auction ended with NO_BIDS / NO_WINNER, and `current_store_id`,
the store whose round is open now (SEQUENTIAL auction: only one round is open at a time).
"""
from __future__ import annotations

import json
import urllib.request
from typing import Iterable, Mapping

from .model import (
    Econ, Market, Rival, StoreQualityModel, StoreSpec, ZoneSpec, effective_unit_cost,
)


def model_from_rest(
    game_state: Mapping,
    shelves: Mapping[int, int],
    suppliers: list,
    leaderboard: list,
    me: str,
    my_cash: float,
    playing_ticks: int = 50,
    closed_unowned: Iterable[int] = (),
    current_store_id: int | None = None,
    demand_per_customer: float = 1.5,
    elasticity_k: float = 3.0,
    cancel_penalty_pct: float = 20.0,
    max_duration_fraction: float = 0.1,
    market: Market | None = None,
) -> StoreQualityModel:
    zones = [ZoneSpec(int(z["id"]), int(z.get("population", 0)), tuple(int(i) for i in z.get("storeIds") or ()))
             for z in game_state.get("zones") or ()]
    zone_of: dict[int, list[int]] = {}
    for z in zones:
        for sid in z.store_ids:
            zone_of.setdefault(sid, []).append(z.id)
    closed = {int(i) for i in closed_unowned}
    stores = []
    for s in game_state.get("stores") or ():
        sid = int(s["id"])
        owner = s.get("owner") or None
        stores.append(StoreSpec(sid, str(s.get("name", sid)), int(shelves.get(sid, 350)),
                                tuple(zone_of.get(sid, ())), owner, sid in closed and not owner))
    a = game_state.get("auctionSettings") or {}
    mk = market or Market(
        slots_per_team=int(a.get("maxStoresPerTeam", 2) or 2), min_bid=int(a.get("minBid", 1) or 1),
        max_bid=int(a.get("maxBid", 1_000_000) or 1_000_000), start_cash=float(a.get("startingBalance", 100_000)))
    prices = [int(x["pricePerUnit"]) for x in suppliers if int(x.get("pricePerUnit", 0)) > 0] or [19]
    avg = sum(prices) / len(prices)
    base = 0.55 * min(prices) + 0.45 * avg
    dur = max(1, int(playing_ticks * max_duration_fraction))
    caps = sum(int(x.get("capacityPerTick", 0)) for x in suppliers)
    unowned_open = sum(1 for s in stores if not s.owner and not s.closed)
    n_eventual = max(1, sum(1 for s in stores if s.owner) + unowned_open)
    econ = Econ(
        reservation=elasticity_k * avg, unit_cost=effective_unit_cost(base, dur, cancel_penalty_pct),
        selling_ticks=max(1, playing_ticks - 1), demand_per_customer=demand_per_customer,
        supply_per_store=1.35 * caps / n_eventual if caps > 0 else float("inf"))
    counts: dict[str, int] = {}
    for s in stores:
        if s.owner:
            counts[s.owner] = counts.get(s.owner, 0) + 1
    rivals = [Rival(str(e["teamName"]), float(e.get("balance", 0)), counts.get(str(e["teamName"]), 0))
              for e in leaderboard if e.get("teamName") != me and e.get("teamName") != "Spectator"]
    return StoreQualityModel(zones, stores, econ, mk, me, my_cash, rivals, current_store_id)


def fetch(server: str, api_key: str, path: str):
    req = urllib.request.Request(server.rstrip("/") + path, headers={"X-Api-Key": api_key, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)
