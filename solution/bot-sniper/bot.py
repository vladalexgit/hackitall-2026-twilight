#!/usr/bin/env python3
"""Last-Second Sniper - sparring opponent (local stress tests only, not for competition).

Silent until the last 0.3 s of a round, then one bid of 1.5x the high bid + 1000 (cap 60% of cash). Price 36, orders ~30% of the shelf.

    python3 bot.py --server http://localhost:8080 --api-key KEY
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spicerush.client import APIError, GameClient, parse_max_duration_limit  # noqa: E402
from spicerush.models import AuctionEvent, ContractRequest  # noqa: E402
from spicerush.sse import start_sse_stream  # noqa: E402


@dataclass(frozen=True)
class Persona:
    open_bid: float      # fraction of starting cash bid when a round opens (0 = wait)
    limit: float         # never bid above this fraction of starting cash
    step: int            # raise by this much when outbid (0 = never raise)
    snipe: bool          # wait for the last moments of the round
    price: int           # fixed retail price; 0 = wholesale * markup
    markup: float        # used when price == 0
    fill: float          # fraction of shelf ordered per contract


PERSONAS = {
    "all-in": Persona(open_bid=0.45, limit=0.45, step=0, snipe=False, price=30, markup=0, fill=0.35),
    "sniper": Persona(open_bid=0.0, limit=0.60, step=0, snipe=True, price=36, markup=0, fill=0.30),
    "deep-discounter": Persona(open_bid=0.05, limit=0.35, step=500, snipe=False, price=0, markup=1.12, fill=1.0),
}
SNIPE_WINDOW_S = 0.30


class Sparring:
    def __init__(self, client: GameClient, persona: Persona) -> None:
        self.c = client
        self.p = persona
        self.me = client.get_me().team_name
        self.stop = threading.Event()
        self.rounds: dict[int, dict] = {}
        self.owned: dict[int, int] = {}      # store id -> shelf capacity
        self.priced: set[int] = set()
        self.start_cash, self.cap, self.cooldown = 100_000, 2, 500
        self.phase, self.tick = "LOBBY", -1

    def sync(self) -> None:
        try:
            gs = self.c.get_game_state()
        except APIError:
            return
        a = gs.auction_settings
        self.start_cash, self.cap, self.cooldown = a.starting_balance, a.max_stores_per_team, a.bid_cooldown_ms
        self.phase = gs.phase
        for st in gs.stores:
            if st.owner == self.me and st.id not in self.owned:
                try:
                    self.owned[st.id] = self.c.get_store_detail(st.id).shelf_capacity
                except APIError:
                    self.owned[st.id] = 300

    def on_auction(self, a: AuctionEvent) -> None:
        if a.status != "OPEN":
            self.rounds.pop(a.round_id, None)
            self.sync()
            return
        r = self.rounds.setdefault(a.round_id, {"bids": 0})
        r.update(high=a.current_high_bid, leader=a.current_leader, ends=a.ends_at_epoch_ms / 1000.0)

    def auction_actions(self) -> None:
        if len(self.owned) >= self.cap or not self.c.can_bid_now():
            return
        limit = int(self.start_cash * self.p.limit)
        for rid, r in self.rounds.items():
            if r.get("leader") == self.me or "high" not in r:
                continue
            left = r["ends"] - time.time()
            if self.p.snipe:
                if r["bids"] > 0 or not (0.02 < left < SNIPE_WINDOW_S):
                    continue
                amt = min(limit, int(r["high"] * 1.5) + 1000)
            elif r["bids"] == 0:
                amt = max(int(self.start_cash * self.p.open_bid), r["high"] + 1)
            elif self.p.step:
                amt = r["high"] + self.p.step
            else:
                continue
            if r["high"] < amt <= limit:
                r["bids"] += 1
                try:
                    self.c.place_bid(rid, amt, self.cooldown)
                    r["leader"] = self.me
                except APIError:
                    pass
                return  # one bid per pass: the cooldown is shared across rounds

    def trade(self) -> None:
        if not self.owned:
            self.sync()
            return
        try:
            sup = sorted(self.c.get_suppliers(), key=lambda s: s.price_per_unit)
        except APIError:
            return
        if not sup:
            return
        for sid, shelf in self.owned.items():
            if sid not in self.priced:
                price = self.p.price or max(sup[0].price_per_unit + 1, int(sup[0].price_per_unit * self.p.markup))
                try:
                    self.c.set_pricing(sid, price)
                    self.priced.add(sid)
                except APIError:
                    pass
            if self.tick % 4 != 0:
                continue
            qty = max(5, int(shelf * self.p.fill))
            # Order what the cash allows: after an expensive auction the full order can cost
            # more than is left, and a rejected order would leave the outpost empty for good.
            try:
                cash = self.c.get_me().balance
            except APIError:
                return
            for s in sup:
                free = s.capacity_per_tick - s.used_capacity
                dur = 5
                afford = int(0.8 * cash / len(self.owned) // (s.price_per_unit * dur))
                qty = min(qty, free, afford)
                if qty < 1:
                    continue
                while dur >= 2:
                    try:
                        self.c.submit_contract(ContractRequest(s.id, sid, qty, s.price_per_unit, dur))
                        break
                    except APIError as err:
                        lim = parse_max_duration_limit(err)
                        if lim is None or lim >= dur:
                            break
                        dur = lim
                break

    def run(self) -> None:
        events, _ = start_sse_stream(self.c, self.stop)
        self.sync()
        while not self.stop.is_set():
            try:
                ev = events.get(timeout=0.05)
            except queue.Empty:
                ev = None
            if ev is not None:
                if ev.auction:
                    self.on_auction(ev.auction)
                if ev.tick:
                    self.phase = ev.tick.phase
                    if ev.tick.tick != self.tick:
                        self.tick = ev.tick.tick
                        if self.phase == "PLAYING":
                            self.trade()
                    if self.phase == "FINISHED":
                        self.owned.clear()
                        self.priced.clear()
                        self.rounds.clear()
            if self.phase == "AUCTION":
                self.auction_actions()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--api-key", required=True)
    a = ap.parse_args()
    client = GameClient(a.server, a.api_key)
    bot = Sparring(client, PERSONAS["sniper"])
    try:
        bot.run()
    except KeyboardInterrupt:
        pass
    finally:
        bot.stop.set()
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
