#!/usr/bin/env python3
"""Simple sparring opponents with fixed personalities (for local stress tests only).

    --mode allin    bids 45% of the starting cash the moment a round opens; price 30
    --mode dumper   bids 20k early; floods its shelf and sells at 12
    --mode steady   answers bids in +500 steps up to 35k; price 40
    --mode sniper   bids late (0.3 s before the deadline) up to 60k; price 36
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spice.api import Api, SseStream  # noqa: E402

MODES = {
    "allin": dict(open_bid=0.45, limit=0.45, step=0, late=False, price=30, fill=0.35),
    "dumper": dict(open_bid=0.20, limit=0.30, step=1000, late=False, price=12, fill=1.0),
    "steady": dict(open_bid=0.05, limit=0.35, step=500, late=False, price=40, fill=0.25),
    "sniper": dict(open_bid=0.0, limit=0.60, step=0, late=True, price=36, fill=0.3),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--mode", default="steady", choices=sorted(MODES))
    a = ap.parse_args()
    m = MODES[a.mode]
    api = Api(a.server, a.api_key)
    me = api.get("/teams/me").data["teamName"]
    q = queue.Queue()
    SseStream(api, q).start()
    start = 100000
    cap = 2
    rounds = {}
    last_bid = 0.0
    owned = {}
    phase = None
    tick = -1
    dur = 5
    priced = set()
    shelf = {}

    def state():
        nonlocal start, cap, phase
        r = api.get("/game/state")
        if not r.ok:
            return None
        s = r.data
        start = s["auctionSettings"]["startingBalance"]
        cap = s["auctionSettings"]["maxStoresPerTeam"]
        phase = s["phase"]
        owned.clear()
        for st in s["stores"]:
            if st.get("owner") == me:
                owned[st["id"]] = st
        return s

    def bid(rid, amount):
        nonlocal last_bid
        if time.monotonic() - last_bid < 0.55:
            return False
        last_bid = time.monotonic()
        return api.post("/auction/bid", {"roundId": rid, "amount": int(amount)}, retries=0).ok

    state()
    while True:
        try:
            name, d = q.get(timeout=0.05)
        except queue.Empty:
            name, d = None, None
        now = time.monotonic()
        if name == "auction":
            rid = d["roundId"]
            if d["status"] == "CLOSED":
                rounds.pop(rid, None)
                state()
                continue
            r = rounds.setdefault(rid, {"seen": now, "bids": 0})
            r.update(high=d["currentHighBid"], leader=d["currentLeader"], ends=d["endsAtEpochMs"] / 1000.0)
        if name == "tick":
            phase = d["phase"]
            if d["tick"] != tick:
                tick = d["tick"]
                if phase == "PLAYING":
                    trade(api, me, m, owned, priced, shelf, tick, state)
            if phase == "FINISHED":
                priced.clear()
        # auction actions
        for rid, r in list(rounds.items()):
            if len(owned) >= cap or r.get("leader") == me or "high" not in r:
                continue
            limit = int(start * m["limit"])
            left = r["ends"] - time.time()
            if m["late"]:
                if left < 0.30 and r["bids"] == 0:
                    amt = min(limit, int(r["high"] * 1.5) + 1000)
                    if amt > r["high"]:
                        r["bids"] += 1
                        bid(rid, amt)
                continue
            if r["bids"] == 0:
                amt = max(int(start * m["open_bid"]), r["high"] + 1)
            elif m["step"]:
                amt = r["high"] + m["step"]
            else:
                continue
            if amt <= limit and amt > r["high"]:
                if bid(rid, amt):
                    r["bids"] += 1
                    r["leader"] = me
        if name is None and phase in (None, "LOBBY", "FINISHED") and int(now) % 3 == 0:
            state()
            time.sleep(0.2)


def trade(api, me, m, owned, priced, shelf, tick, state):
    if not owned or tick % 2 == 0 and tick > 1:
        if not owned:
            state()
        if not owned:
            return
    sup = api.get("/suppliers").data or []
    sup = sorted(sup, key=lambda s: s["pricePerUnit"])
    for sid in list(owned):
        if sid not in priced:
            api.put("/stores/%d/pricing" % sid, {"productCategory": "PRODUCE", "qualityTier": "STANDARD",
                                                 "price": m["price"]})
            priced.add(sid)
        if sid not in shelf:
            r = api.get("/stores/%d" % sid)
            shelf[sid] = r.data.get("shelfCapacity", 300) if r.ok else 300
        if tick % 4 == 0:
            qty = max(5, int(shelf[sid] * m["fill"]))
            for s in sup:
                if s["capacityPerTick"] - s["usedCapacity"] >= qty:
                    for d in (5, 4, 3):
                        r = api.post("/contracts", {"supplierId": s["id"], "storeId": sid, "quantityPerTick": qty,
                                                    "offeredPrice": s["pricePerUnit"], "durationTicks": d})
                        if r.ok or "duration" not in (r.error or ""):
                            break
                    break


if __name__ == "__main__":
    main()
