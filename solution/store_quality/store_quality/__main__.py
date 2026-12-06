#!/usr/bin/env python3
"""Rank every store by expected quality, price to win and our max bid.

    python3 -m store_quality --demo
    python3 -m store_quality --server http://localhost:8080 --api-key KEY [--ticks 50]

Run from the directory that contains the `store_quality/` package (solution/store_quality/).
"""
from __future__ import annotations

import argparse

from .model import Econ, Market, Rival, StoreQualityModel, StoreSpec, ZoneSpec


def demo():
    zones = [ZoneSpec(1, 900, (1, 2, 3)), ZoneSpec(2, 600, (3, 4)), ZoneSpec(3, 300, (5, 6)), ZoneSpec(4, 1200, (7,))]
    stores = [
        StoreSpec(1, "Big shelf, crowded zone", 900, (1,)), StoreSpec(2, "Small shelf, crowded zone", 150, (1,)),
        StoreSpec(3, "Intersection hub", 700, (1, 2)), StoreSpec(4, "Mid zone, one rival", 400, (2,), "RivalA"),
        StoreSpec(5, "Small tribe, rival next door", 400, (3,), "RivalB"), StoreSpec(6, "Small tribe", 400, (3,)),
        StoreSpec(7, "Big lonely tribe, tiny shelf", 120, (4,)),
    ]
    econ = Econ(reservation=66.0, unit_cost=24.0, selling_ticks=49)
    rivals = [Rival("RivalA", 90_000, 1), Rival("RivalB", 85_000, 1)] + [Rival(f"R{i}", 100_000, 0) for i in range(4)]
    return StoreQualityModel(zones, stores, econ, Market(), "me", 100_000, rivals)


def live(a):
    from .rest import fetch, model_from_rest
    me = fetch(a.server, a.api_key, "/teams/me")
    gs = fetch(a.server, a.api_key, "/game/state")
    shelves = {int(s["id"]): int(fetch(a.server, a.api_key, f"/stores/{s['id']}").get("shelfCapacity", 350))
               for s in gs.get("stores") or ()}
    return model_from_rest(
        gs, shelves, fetch(a.server, a.api_key, "/suppliers"), fetch(a.server, a.api_key, "/leaderboard"),
        me["teamName"], float(me["balance"]), playing_ticks=a.ticks)


def main():
    ap = argparse.ArgumentParser(prog="python3 -m store_quality", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--ticks", type=int, default=50)
    a = ap.parse_args()
    if not a.demo and not a.api_key:
        ap.error("--api-key is required unless --demo")
    model = demo() if a.demo else live(a)
    res = sorted(model.assess_all().values(), key=lambda x: -x.surplus)
    print(f"{'store':<30}{'Q alone':>10}{'Q extra':>10}{'zones':>6}{'pop':>6}{'rivals':>7}{'bind':>7}"
          f"{'cv':>6}{'P(rival)':>9}{'win@':>8}{'surplus':>10}{'MAX BID':>9}")
    for x in res:
        print(f"{x.name[:29]:<30}{x.standalone_q:>10,.0f}{x.marginal_q:>10,.0f}{x.zones:>6}{x.population:>6}"
              f"{x.expected_rivals:>7.1f}{x.binding:>7}{x.cv:>6.2f}{x.p_rival_owns:>9.2f}{x.win_price:>8,.0f}"
              f"{x.surplus:>10,.0f}{x.max_bid:>9,}  {'; '.join(x.notes)}")


if __name__ == "__main__":
    main()
