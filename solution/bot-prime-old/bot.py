#!/usr/bin/env python3
"""Spice Rush bot "prime": our rule bot's trading with a patient, last-moment auction.

    python bot.py --server http://HOST:8080 --api-key KEY [--ticks 500]

Written after the three games of 5 Dec (see ../game-logs), where our bots traded
as well as anyone but lost the auction. What it does differently from ../bot:

  what to buy  - An outpost earns 15 to 50 times its auction price, so the slots
                 are what is scarce. For every outpost it compares "buy this one
                 at price b, then the best I can still afford" with "skip it and
                 buy the best set I can afford later", using a price forecast
                 for the outposts still to come. The most it will pay is the b
                 at which the two are equal. So it does not fill a slot with a
                 leftover while better outposts remain, it pays up for an
                 outpost that sits in two tribes, and it spends what is left on
                 the second slot when choices run out.
  price forecast - outpost value x money still in the room, scaled by what rivals
                 actually paid in this game so far (prices fall as rivals fill
                 up; unsold outposts pull the forecast down).
  how to bid   - one bid per round, timed to arrive a fraction of a second before
                 the deadline so that rivals cannot answer it. The amount is a
                 step above the current high bid or the forecast price,
                 whichever is higher, never the full limit unless it must win.
  safety       - with no outpost and few rounds left it falls back to ../bot's
                 must-win rules (earlier bids, everything spendable).

Trading (pricing, supply, cancellation trick) is ../bot unchanged.
"""

import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bot"))

import bot as base                      # noqa: E402
from bot import Bot, clamp              # noqa: E402

PRIME = {
    "future_trust": 0.90,       # an outpost we plan to buy later counts for this share of its value
    "future_discount": 0.70,    # later outposts are forecast to sell at this multiple of today's price level
    "heat_prior": 0.8,          # price paid / fair price assumed before any round has closed
    "life_factor": 0.9,         # share of the estimated lifetime profit that we count on
    "worth_cap": 0.5,           # never pay more than this share of an outpost's lifetime profit
    "snipe_margin": 0.12,       # seconds before the deadline at which the bid should arrive
    "snipe_jump": 0.10,         # bid this much above the current high bid ...
    "snipe_pad": 300,           # ... plus this many coins
    "market_anchor": 0.4,       # bid at least this multiple of the forecast price (if within the limit)
    "prime_shade": 0.80,        # for an outpost we plan around: bid at least this share of the limit
    "rival_share": 0.8,         # share of its cash that a rich rival is assumed to put on one of the best outposts
    "top_span": 4,              # ... falling to half that for the outpost this many places down the ranking
    "premium_decay": 5,         # drop one level of the queue premium after this many ticks without a queued contract (0 = never)
}
base.PARAMS.update(PRIME)       # so that --set and --params accept them


class Prime(Bot):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_margin = 0.0          # grows if a bid ever arrives after the deadline; kept across games
        self.shot = {}

    def reset(self):
        super().reset()
        self.shot = {}                   # roundId -> True once our single bid went out
        self.forecast = {}               # store id -> (limit, forecast price, prime?)
        self.limits = {}                 # roundId -> bid_limit result, computed once per round
        self.early = {}                  # roundId -> early must-win bid already placed
        self.calm_since = 0              # tick since which none of our contracts has been queued

    # ------------------------------------------------------------ valuation

    def heat_level(self):
        """What rivals pay, as a multiple of our fair price: median of recent rounds, prior first."""
        seen = self.heat[-6:]
        prior = self.p["heat_prior"]
        if len(seen) < 3:
            seen = seen + [prior] * (3 - len(seen))
        ranked = sorted(seen)
        return clamp(ranked[len(ranked) // 2], 0.1, 2.5)

    @staticmethod
    def best_set(items, slots, cash):
        """Largest total surplus from at most `slots` of `items` [(surplus, price)] within `cash`."""
        items = sorted((i for i in items if i[1] <= cash and i[0] > 0), reverse=True)[:14]
        if slots <= 0 or not items:
            return 0.0
        best = items[0][0]
        if slots == 1:
            return best
        for i, (s1, p1) in enumerate(items):
            total, left, used = s1, cash - p1, 1
            for s2, p2 in items[i + 1:]:
                if used >= slots:
                    break
                if p2 <= left:
                    total, left, used = total + s2, left - p2, used + 1
            best = max(best, total)
        return best

    def bid_limit(self, store):
        view = self.auction_view()
        if view["my_slots"] <= 0 or store["id"] not in view["values"]:
            return 0, 0
        value, units = view["values"][store["id"]]
        rounds_left = len(view["remaining"])
        slots = view["my_slots"]
        per_outpost = units * self.cheapest() * self.p["reserve_ticks"]
        reserve = min(0.4 * self.cash, per_outpost * (view["owned"] + 1))
        spendable = max(0.0, self.cash - reserve)

        # Must-win, exactly as ../bot: no outpost yet and the auction is running out.
        if view["owned"] == 0 and (rounds_left <= 1 or rounds_left < view["empty_teams"]):
            return int(min(view["enough"], max(0.0, self.cash - min(reserve, 0.1 * self.cash)))), 2
        if view["owned"] == 0 and (rounds_left <= self.p["panic_rounds"] or rounds_left <= view["empty_teams"]):
            return int(min(view["enough"], spendable)), 1

        # Fair price of every outpost still to come: its share of the value on offer, applied to
        # the money that can still be spent; then scaled by what rivals have really been paying.
        ranked = sorted((v for v, _ in view["values"].values()), reverse=True)
        wanted = ranked[:max(1, min(len(ranked), view["rival_slots"] + slots))]
        money = spendable + 0.9 * view["rival_money"]
        per_value = money / max(1e-9, sum(wanted))
        heat = self.heat_level()
        horizon = self.cli_ticks or self.p["assumed_ticks"]
        life = self.p["life_factor"] * horizon
        ceiling = view["enough"]                      # nobody can outbid one coin above the richest rival
        for sid, (v, _) in view["values"].items():
            self.fair_seen[sid] = v * per_value
        # The best outposts go to the richest rivals still able to buy, whatever the rest sells
        # for: the n-th best one costs about what the n-th richest of them will put on a slot.
        rich = []
        for t in self.active_teams(view["counts"]):
            free_slots = view["cap"] - view["counts"].get(t, 0)
            if t != self.team and free_slots > 0 and t in self.balances:
                rich.append(self.balances[t])
                if free_slots > 1:
                    rich.append(0.4 * self.balances[t])
        rich.sort(reverse=True)

        def contested(rank):
            if rank >= len(rich):
                return 0.0
            return self.p["rival_share"] * rich[rank] / (1 + rank / self.p["top_span"])

        order = sorted(view["values"], key=lambda sid: -view["values"][sid][0])
        future, rank = [], 0
        for sid in order:
            v = view["values"][sid][0]
            if sid == store["id"]:
                continue
            price = min(ceiling, max(v * per_value * heat * self.p["future_discount"], contested(rank)))
            future.append((v * life - price, price))
            rank += 1
        mine = value * life
        market = min(ceiling, max(value * per_value * heat, contested(order.index(store["id"]))))

        trust = self.p["future_trust"]
        wait = trust * self.best_set(future, slots, spendable)
        cap = min(spendable, self.p["worth_cap"] * mine, ceiling)
        limit, steps = 0, 48
        for i in range(steps, -1, -1):
            b = cap * i / steps
            if mine - b + trust * self.best_set(future, slots - 1, spendable - b) >= wait:
                limit = b
                break
        # An outpost we plan around: among the best we could still get for our free slots.
        better = sum(1 for v in ranked if v > value)
        prime = better < slots or rounds_left <= slots + 1
        self.forecast[store["id"]] = (int(limit), int(market), prime)
        squeeze = view["owned"] == 0 and rounds_left <= view["empty_teams"] + self.p["panic_rounds"]
        if squeeze:                                   # nearly out of rounds with nothing: pay what it takes
            limit = max(limit, cap)
        return int(limit), (1 if squeeze else 0)

    # --------------------------------------------------------------- bidding

    def _deadline_left(self, ev):
        """Seconds until a bid sent now would arrive `snipe_margin` before the round's deadline."""
        return (ev.get("endsAtEpochMs", 0) / 1000 - self.server_now() - self.rtt
                - self.p["snipe_margin"] - self.extra_margin)

    def poll(self):
        # No REST refresh in the last moments of a round: the bid must not wait behind it.
        if self.phase == "AUCTION" and time.time() >= self.next_poll:
            for ev in self.rounds.values():
                if ev.get("status") == "OPEN" and -0.3 < self._deadline_left(ev) < 0.45:
                    return
        super().poll()

    def shot_amount(self, store, high, limit):
        """The single bid for this round: above the high bid and the forecast price, within the limit."""
        floor = max(self.settings.get("minBid", 1), high + max(1, math.ceil(high * 0.03)))
        _, market, prime = self.forecast.get(store["id"], (limit, 0, False))
        amount = max(floor, high * (1 + self.p["snipe_jump"]) + self.p["snipe_pad"] if high else 0,
                     self.p["market_anchor"] * min(market, limit))
        if prime:
            amount = max(amount, self.p["prime_shade"] * limit)
        return int(min(amount, limit, self.settings.get("maxBid", 1000000))), market, prime

    def auction_step(self):
        for rid, ev in list(self.rounds.items()):
            if ev.get("status") != "OPEN" or self.shot.get(rid):
                continue
            store = self.by_name.get(ev.get("storeName"))
            if store is None:
                continue
            left = self._deadline_left(ev)
            # Still worth sending while it would arrive at least 30 ms before the deadline.
            if left > 1.6 or left < 0.03 - self.p["snipe_margin"] - self.extra_margin:
                continue
            if rid not in self.limits:          # ownership and cash cannot change during a round
                self.limits = {rid: self.bid_limit(store)}
            limit, must = self.limits[rid]
            high = ev.get("currentHighBid") or 0
            if ev.get("currentLeader") == self.team:
                continue
            if must and left > 0.03:
                # Must-win: one early bid as insurance against a late bid that fails to arrive.
                # Last chance of all (2): the whole limit. Otherwise half of it, and the late bid follows.
                cooldown = self.settings.get("bidCooldownMs", 500) / 1000 + 0.05
                if rid in self.early or left > 1.2 or left < cooldown + 0.1:
                    continue
                amount = limit if must == 2 else max(int(limit * 0.5), high + max(1, math.ceil(high * 0.03)))
                if high < amount <= limit:
                    self.early[rid] = amount
                    self.last_bid = time.time()
                    _, err = self.call(self.client.bid, rid, int(amount))
                    if err is None:
                        ev["currentHighBid"], ev["currentLeader"] = int(amount), self.team
                    self.log(f"early must-win bid {int(amount)} on {store['name']} (limit {limit})"
                             f"{'' if err is None else ' rejected: ' + err.message}")
                continue
            if left > 0.03:
                continue
            floor = max(self.settings.get("minBid", 1), high + max(1, math.ceil(high * 0.03)))
            if limit < floor:
                self.shot[rid] = True
                self.record("pass", store=store["name"], limit=limit, high=high)
                continue
            amount, market, prime = self.shot_amount(store, high, limit)
            if must:                            # outbid, or the early bid failed: go well above the high bid
                amount = int(min(limit, max(amount, high * 1.25 + 1000, 0.8 * limit)))
            self.shot[rid] = True
            self.last_bid = time.time()
            _, err = self.call(self.client.bid, rid, amount)
            if err is None:
                self.led[rid] = amount
                ev["currentHighBid"], ev["currentLeader"] = amount, self.team
                self.log(f"bid {amount} on {store['name']} (limit {limit}, market {market}, high was {high}"
                         f"{', prime' if prime else ''})")
            else:
                self.log(f"bid {amount} on {store['name']} rejected: {err.message}")
                text = f"{getattr(err, 'code', '')} {err.message}".upper()
                if "EXPIRED" in text or "NO_OPEN_ROUND" in text or "NO OPEN" in text:
                    self.extra_margin = min(0.6, self.extra_margin + 0.08)     # we were late: leave more room
                    self.log(f"bid arrived late; margin now {self.p['snipe_margin'] + self.extra_margin:.2f}s")
                self.next_poll = 0.0
            self.record("bid", store=store["name"], amount=amount, limit=limit, market=market, high=high,
                        prime=prime, ok=err is None, heat=round(self.heat_level(), 2))

    # --------------------------------------------------------------- trading

    def trade_step(self):
        # ../bot raises what it offers drills each time it gives up on a queued contract, and only
        # lowers it when a queued contract starts. After one early queue it kept paying about
        # 2 coins per unit above list price for the whole game (game 3 of 5 Dec: 22.4 against
        # 20.5, some 240k). An offer above list price only matters at a full drill, so let it
        # fade once nothing of ours is queued.
        queued = any(c.get("status") == "QUEUED" for c in self.contracts.values())
        if queued or self.premium_level <= 0:
            self.calm_since = self.tick
        elif self.p["premium_decay"] and self.tick - self.calm_since >= self.p["premium_decay"]:
            self.premium_level -= 1
            self.calm_since = self.tick
        super().trade_step()

    def on_auction(self, ev):
        rid = ev.get("roundId")
        old = self.rounds.get(rid)
        super().on_auction(ev)
        store = self.by_name.get(ev.get("storeName"))
        if store is None:
            return
        if ev.get("status") == "OPEN" and old is None and self.team and self.balances:
            self.bid_limit(store)               # records the fair price of everything still on offer
        if ev.get("status") == "CLOSED" and (old is None or old.get("status") != "CLOSED"):
            if not ev.get("currentHighBid") and self.fair_seen.get(store["id"], 0) > 0:
                self.heat.append(0.0)           # nobody wanted it at any price
            self.record("round", store=store["name"], paid=ev.get("currentHighBid") or 0,
                        winner=ev.get("currentLeader"), fair=round(self.fair_seen.get(store["id"], 0)),
                        heat=round(self.heat_level(), 2))


def main():
    base.Bot = Prime                    # ../bot's main() builds whatever base.Bot names
    base.main()


if __name__ == "__main__":
    main()
