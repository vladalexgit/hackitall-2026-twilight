#!/usr/bin/env python3
"""Spice Rush bot "prime": our rule bot's trading with a patient, last-moment auction.

    python bot.py --server http://HOST:8080 --api-key KEY [--ticks 500] [--friends "House A,House B"]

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
  friends      - houses named with --friends are not outbid once they lead a round,
                 and their cash is not counted as a threat to the outpost on sale.
  safety       - with no outpost and few rounds left it falls back to ../bot's
                 must-win rules (earlier bids, everything spendable).

Trading (pricing, supply, cancellation trick) is ../bot unchanged.
"""

import math
import os
import random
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
    "cheap_first": 1,           # 1 = buy from the cheapest drill with room first (see Prime.buy); 0 = ../bot's spreading
    "room_share": 0.9,          # take at most this share of a drill's free capacity per tick
    "contest_share": 0.25,      # a drill with less than this share of its capacity free counts as contested
    "cheap_bump": 1,            # offer this much above list price at a contested drill that is clearly cheaper than the next
    "chunk_units": 12,          # at a contested drill, split the order into contracts of about this many units ...
    "max_chunks": 5,            # ... but at most this many per drill, outpost and tick
    "dear_ratio": 1.12,         # a drill dearer than this multiple of the cheapest one is a stopgap ...
    "dear_length": 12,          # ... so contracts there last at most this many ticks
    "bid_jitter": 137,          # add 1 to this many coins at random to every bid, against ties
    "stretch_reserve": 0.1,     # for an outpost worth far more than our cash: keep only this share of cash for supply
    "stretch_worth": 20,        # ... "far more" = lifetime profit above this multiple of the bid
    "late_rounds": 12,          # with this few rounds left, bid a larger share of the limit ...
    "late_share": 0.6,          # ... from this share, rising to prime_shade at the very end
    "jam_ticks": 10,            # after one of our contracts sat in a drill's queue, buy elsewhere for this many ticks
    "rush_share": 1.5,          # in the first ticks take at most this many "fair shares" (capacity / houses) per drill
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
        self.jam = {}                    # drill id -> tick until which we stay away from it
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
        # Friendly houses (--friends) count for the outposts still to come, which they will buy
        # like anyone else, but not for the one on sale now: we do not need to beat them to it.
        rich, strangers = [], []
        for t in self.active_teams(view["counts"]):
            free_slots = view["cap"] - view["counts"].get(t, 0)
            if t != self.team and free_slots > 0 and t in self.balances:
                purses = [self.balances[t]] + ([0.4 * self.balances[t]] if free_slots > 1 else [])
                rich += purses
                if not self.is_friend(t):
                    strangers += purses
        rich.sort(reverse=True)
        strangers.sort(reverse=True)

        def contested(rank, purses=rich):
            if rank >= len(purses):
                return 0.0
            return self.p["rival_share"] * purses[rank] / (1 + rank / self.p["top_span"])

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
        market = min(ceiling, max(value * per_value * heat, contested(order.index(store["id"]), strangers)))

        trust = self.p["future_trust"]
        wait = trust * self.best_set(future, slots, spendable)
        cap = min(spendable, self.p["worth_cap"] * mine, ceiling)
        limit, steps = 0, 48
        for i in range(steps, -1, -1):
            b = cap * i / steps
            if mine - b + trust * self.best_set(future, slots - 1, spendable - b) >= wait:
                limit = b
                break
        # Cash, not the comparison, set the limit, and the outpost is worth many times that: the
        # supply reserve is not worth losing it over. (6 Dec, Andrei's server: the best outpost of
        # the map went for 15.5k; we had 20.8k, kept 6.3k back and stopped at 14.6k.) Sales refill
        # the cash within a few ticks.
        if limit >= 0.97 * spendable and mine >= self.p["stretch_worth"] * max(1.0, self.cash):
            stretch = self.cash - min(reserve, self.p["stretch_reserve"] * self.cash)
            limit = max(limit, min(stretch, self.p["worth_cap"] * mine, ceiling))
        self.rounds_slots = (rounds_left, slots)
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
        # Near the end there is little left to wait for, and a bid of 40% of the limit loses to
        # anyone who adds a few hundred coins (6 Dec: six rounds lost by 0.4k to 1.6k with a limit
        # of 18k). Bid a larger share of the limit as the rounds run out.
        rounds_left, slots = getattr(self, "rounds_slots", (99, 1))
        late = self.p["late_rounds"]
        if rounds_left <= late:
            done = clamp((late - rounds_left) / max(1.0, late - slots - 1), 0.0, 1.0)
            share = self.p["late_share"] + (self.p["prime_shade"] - self.p["late_share"]) * done
            amount = max(amount, share * limit)
        # A tie loses to the earlier bid, and other houses may arrive at the same number
        # (a round amount, or the same formula): add a few coins at random.
        amount += random.randint(1, int(self.p["bid_jitter"])) if self.p["bid_jitter"] >= 1 else 0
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
            if self.is_friend(ev.get("currentLeader")) and not must:
                # A friendly house leads. Outbidding it would only move the outpost between us at a
                # higher price, so leave it, unless we have nothing and are running out of rounds.
                if left <= 0.03:
                    self.shot[rid] = True
                    self.record("pass", store=store["name"], limit=limit, high=high, friend=ev.get("currentLeader"))
                continue
            if must and left > 0.03:
                # Must-win: one early bid as insurance against a late bid that fails to arrive.
                # Last chance of all (2): the whole limit. Otherwise half of it, and the late bid follows.
                cooldown = self.settings.get("bidCooldownMs", 500) / 1000 + 0.05
                if rid in self.early or left > 1.2 or left < cooldown + 0.1:
                    continue
                amount = limit if must == 2 else max(int(limit * 0.5), high + max(1, math.ceil(high * 0.03)))
                if must != 2 and self.p["bid_jitter"] >= 1:     # two houses with the same cash tie otherwise
                    amount = min(limit, amount + random.randint(1, int(self.p["bid_jitter"])))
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
        # A contract that sits in a queue means the drill is oversubscribed by houses that offer
        # more or came first, and giving up on it costs 20% of its price. On 6 Dec (03:00 game)
        # every house ordered from the one 18-coin drill at tick 0: we queued and cancelled 117
        # contracts in 40 ticks and starved with 26k in hand, while the 19 and 20 coin drills
        # had room. So remember a drill that queued us and buy elsewhere for a while.
        for c in self.contracts.values():
            if c.get("status") == "QUEUED" and c.get("supplierId") is not None:
                self.jam[c["supplierId"]] = self.tick + int(self.p["jam_ticks"])
        queued = any(c.get("status") == "QUEUED" for c in self.contracts.values())
        if queued or self.premium_level <= 0:
            self.calm_since = self.tick
        elif self.p["premium_decay"] and self.tick - self.calm_since >= self.p["premium_decay"]:
            self.premium_level -= 1
            self.calm_since = self.tick
        # The cancellation trick has to reach the server before the next tick. ../bot sends the
        # cancels after pricing every outpost, and about one in six arrived too late in the
        # test games. Send them first; ../bot then finds nothing left to cancel.
        if self.p["cancel_trick"]:
            for cid, c in list(self.contracts.items()):
                if c.get("status") == "ACTIVE" and self.last_delivery(c) == self.tick < c.get("endTick", 0):
                    _, err = self.call(self.client.cancel_contract, cid)
                    if err is None:
                        self.record("cancel", why="last delivery", contract=cid)
                    else:
                        self.record("cancel_failed", contract=cid, error=err.message)
                    self.contracts.pop(cid, None)     # either way it is over: do not try again below
        super().trade_step()

    def buy(self, plan, budget, ticks_left, free, tight):
        """Sign contracts for up to plan["need"] units per tick, cheapest drill first.

        The server puts every new contract in the drill's queue and, each tick, starts the queued
        ones in order of offer, each only if the whole of it fits in the free capacity. ../bot
        avoids nearly full drills and spreads its orders at random over the cheaper ones, which in
        the game of 5 Dec, 21:29 sent three quarters of our supply to the 23 and 24 coin drills
        while the 18 and 20 coin ones had room every tick (other houses paid 19 a unit, we 22.7).
        Here: take what fits at the cheapest drill, then the next. Where room is short the order is
        split into small contracts, so that some start even if rivals take part of the room, and
        offers one coin more, which puts it ahead of everyone offering list price. Contracts at a
        clearly dearer drill are kept short, so the need comes back soon and is tried at the cheap
        drills again.
        """
        if not self.p["cheap_first"]:
            return super().buy(plan, budget, ticks_left, free, tight)
        store, quantity = plan["store"], int(math.ceil(plan["need"]))
        longest = min(self.max_duration, ticks_left)
        if longest < 2:
            return
        by_price = sorted(self.suppliers, key=lambda s: s["pricePerUnit"])
        cheapest = by_price[0]["pricePerUnit"] if by_price else 0
        spent, stop = 0, False
        for i, supplier in enumerate(by_price):
            if stop or quantity < 1 or budget - spent < 1:
                break
            price = supplier["pricePerUnit"]
            room = int(free.get(supplier["id"], 0) * self.p["room_share"])
            if self.jam.get(supplier["id"], -1) > self.tick:
                continue                # it queued us a moment ago
            if self.tick <= 2:
                # The opening rush: every house sees the whole drill free and orders from the
                # cheapest. Take about our share of it and the rest from the next drills.
                houses = max(4, len(self.active_teams()))
                room = min(room, int(self.p["rush_share"] * supplier["capacityPerTick"] / houses))
            if room < 1:
                continue
            take = min(quantity, room)
            contested = free.get(supplier["id"], 0) < self.p["contest_share"] * supplier["capacityPerTick"] \
                or self.tick <= 1
            dearer = next((x["pricePerUnit"] for x in by_price[i + 1:] if x["pricePerUnit"] > price), None)
            bump = int(self.p["cheap_bump"]) if contested and dearer is not None and dearer - price >= 2 else 0
            chunks = int(clamp(take // max(1, int(self.p["chunk_units"])), 1, self.p["max_chunks"])) if contested else 1
            length = longest if price <= cheapest * self.p["dear_ratio"] else min(longest, int(self.p["dear_length"]))
            # Short of cash, the length decides how many units we get: a contract of N ticks is
            # paid N times up front. sign() picks the best length for one contract, but it sees one
            # chunk at a time and gives each a long contract, so the first chunks used up the cash.
            # (6 Dec, after 88k for an outpost: 68 units a tick on 6-tick contracts where 3-tick
            # ones would have brought 140; it took 60 ticks to reach full supply and the rating
            # fell from 3.0 to 2.2.) So cap the length at what pays for everything needed here.
            afford = int((budget - spent) // max(1, take * (price + bump)))
            if afford < length:
                length = int(clamp(afford, min(3, length), length))
            size = int(math.ceil(take / chunks))
            while take >= 1 and budget - spent >= 1:
                units = min(size, take)
                got, cost = self.sign(plan, supplier, units, price + bump, budget - spent, length)
                spent += cost
                free[supplier["id"]] = free.get(supplier["id"], 0) - got
                quantity -= got
                take -= got
                plan["committed"] += got
                if got < units:
                    stop = True     # the rest was not worth buying here, so not at a dearer drill either
                    break
        waiting = any(c.get("status") == "QUEUED" and c.get("storeId") == store["id"]
                      for c in list(self.contracts.values()) + self.pending)
        if quantity >= 1 and spent == 0 and not waiting and sum(free.values()) < 1 and by_price:
            # Every drill is full: queue at the cheapest one above its list price, as ../bot does.
            supplier = by_price[0]
            offer = supplier["pricePerUnit"] + max(1, round(0.08 * supplier["pricePerUnit"]))
            self.sign(plan, supplier, min(quantity, supplier["capacityPerTick"]), offer,
                      min(budget, 0.3 * self.cash), longest)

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
