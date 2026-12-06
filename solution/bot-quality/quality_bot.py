"""Bot whose AUCTION uses the store-quality model; pricing and supply are inherited unchanged from ../bot/bot.py.

    auction  - `store_quality` values the outpost (tribes, neighbours, intersections, shelf), predicts who will
               own the rest from the rivals' cash, estimates the price needed to win, and gives our maximum bid
               from our own remaining cash.  Bids go in late, in two shots; a bid equal to the richest rival's
               cash + 1 (which nobody can top) is used when it is affordable.
    trading  - Bot.trade_step etc.: not touched.

When the model cannot be built (tribe links unknown) or we are in must-win territory (no outpost and few rounds
left) the parent's proven rules are used.
"""
from __future__ import annotations

import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.dirname(HERE)
for sub in ("bot", "store_quality"):          # the trading bot and the shared model
    path = os.path.join(SOLUTION, sub)
    if path not in sys.path:
        sys.path.insert(0, path)

import bot as base  # noqa: E402  (solution/bot/bot.py)
from store_quality import (  # noqa: E402
    Econ, Market, Rival, StoreQualityModel, StoreSpec, ZoneSpec, effective_unit_cost, learn_rho,
)

QUALITY_PARAMS = {
    "q_theta": 0.6,            # pay at most this share of the modelled value
    "q_gamma": 0.85,           # confidence that waiting yields a comparable outpost
    "q_rho": 1.0,              # price level vs the fair (cash-share) price (re-learned from closed rounds)
    "q_risk": 0.25,            # risk aversion on the value of an outpost
    "q_reserve": 0.5,          # share of the next outpost's expected price kept back while 2 slots are free
    "q_cap": 1.3,              # never bid more than this multiple of the expected winning price
    "q_final_raise": 2.2,      # last shot: this multiple of the visible price (capped at the limit)
    "q_working_share": 0.06,   # share of starting cash kept per outpost for its first contracts
}


class QualityBot(base.Bot):
    def __init__(self, client, params, *args, **kwargs):
        merged = dict(QUALITY_PARAMS, **(params or {}))
        super().__init__(client, merged, *args, **kwargs)
        self.q_cache_key = None
        self.q_cache = None
        self.q_seen = {}          # store id -> the model's fair price when we last assessed it
        self.q_obs = []           # (price paid, fair price) of closed rounds, for learn_rho

    # ------------------------------------------------------------------ model
    def q_model(self, store):
        """Build the StoreQualityModel from the bot's live state (None if the map links are unknown)."""
        if not store.get("zones") or self.team is None:
            return None
        names = sorted(self.zones)
        zid = {n: i + 1 for i, n in enumerate(names)}
        members: dict[int, list[int]] = {z: [] for z in zid.values()}
        specs = []
        for s in self.stores.values():
            zl = tuple(zid[z] for z in (s.get("zones") or ()) if z in zid)
            for z in zl:
                members[z].append(s["id"])
            closed = self.auctioned(s) and not s["owner"]
            specs.append(StoreSpec(s["id"], s["name"], int(s.get("shelf") or 350), zl, s["owner"] or None, closed))
        zones = [ZoneSpec(zid[n], int(self.zones[n]), tuple(members[zid[n]])) for n in names]
        if not self.suppliers:
            return None
        prices = [x["pricePerUnit"] for x in self.suppliers]
        avg = sum(prices) / len(prices)
        base_cost = 0.55 * min(prices) + 0.45 * avg
        total = self.total_ticks or self.cli_ticks or self.p["assumed_ticks"]
        dur = self.max_duration or max(1, int(total * self.p["contract_fraction"]))
        caps = sum(x.get("capacityPerTick", 0) for x in self.suppliers)
        eventual = max(1, sum(1 for s in specs if s.owner) + sum(1 for s in specs if not s.owner and not s.closed))
        econ = Econ(
            reservation=self.reservation(), unit_cost=effective_unit_cost(base_cost, dur, 20.0),
            selling_ticks=max(1, total - 1), demand_per_customer=self.dpc(),
            supply_per_store=1.35 * caps / eventual if caps > 0 else math.inf)
        st = self.settings
        start = float(st.get("startingBalance", 100_000) or 100_000)
        market = Market(
            slots_per_team=int(st.get("maxStoresPerTeam", 2) or 2), min_bid=int(st.get("minBid", 1) or 1),
            max_bid=int(st.get("maxBid", 1_000_000) or 1_000_000), start_cash=start,
            working_capital=self.p["q_working_share"] * start, theta=self.p["q_theta"], gamma=self.p["q_gamma"],
            rho=learn_rho(self.q_obs, self.p["q_rho"]), risk_aversion=self.p["q_risk"],
            price_cap_mult=self.p["q_cap"], second_reserve=self.p["q_reserve"])
        counts: dict[str, int] = {}
        for s in self.stores.values():
            if s["owner"]:
                counts[s["owner"]] = counts.get(s["owner"], 0) + 1
        rivals = [Rival(t, float(max(0, self.balances.get(t, 0))), counts.get(t, 0))
                  for t in self.active_teams(counts) if t != self.team]
        return StoreQualityModel(zones, specs, econ, market, self.team, float(self.cash), rivals, store["id"])

    def bid_limit(self, store):
        """(most we would pay, urgency) - same contract as Bot.bid_limit."""
        view = self.auction_view()
        if view["my_slots"] <= 0 or store["id"] not in view["values"]:
            return 0, 0
        rounds_left = len(view["remaining"])
        # No outpost and the auction is running out: the parent's must-win rules (all-in, richest-rival cap).
        if view["owned"] == 0 and (rounds_left <= self.p["panic_rounds"] or rounds_left <= view["empty_teams"]):
            return super().bid_limit(store)
        key = (store["id"], int(self.cash), rounds_left, tuple(sorted(view["counts"].items())),
               tuple(sorted((t, int(b)) for t, b in self.balances.items())))
        if key != self.q_cache_key:
            try:
                model = self.q_model(store)
                result = model.assess_all().get(store["id"]) if model else None
            except Exception as exc:                 # never lose an auction to a modelling bug
                self.log(f"quality model failed ({exc!r}); using the parent's rule")
                result = None
            self.q_cache_key, self.q_cache = key, result
        a = self.q_cache
        if a is None:
            return super().bid_limit(store)
        self.q_seen[store["id"]] = a.fair_price
        return int(min(a.max_bid, view["enough"])), 0

    # ------------------------------------------------------------------ bidding
    def q_amount(self, high, limit, floor, left, must, enough):
        """The bid for this shot."""
        if must == 2:
            return limit
        if must == 1 and left <= self.p["last_bid_at"]:
            return limit
        if left > self.p["last_bid_at"]:                       # early shot: stay cheap, do not show our hand
            return max(floor, int(limit * self.p["open_fraction"]))
        if enough <= limit:                                    # nobody can top the richest rival's cash + 1
            return max(floor, int(enough))
        raised = math.ceil(high * self.p["q_final_raise"]) if high else int(limit * 0.5)
        return max(floor, min(limit, raised))

    def auction_step(self):
        now = self.server_now()
        for rid, ev in self.rounds.items():
            if ev.get("status") != "OPEN":
                continue
            store = self.by_name.get(ev.get("storeName"))
            if store is None:
                continue
            left = ev.get("endsAtEpochMs", 0) / 1000 - now - self.rtt - self.p["deadline_safety"]
            if left <= 0 or left > self.p["first_bid_at"]:
                continue
            high = ev.get("currentHighBid") or 0
            if ev.get("currentLeader") == self.team or self.led.get(rid, -1) >= high > 0:
                continue
            cooldown = self.settings.get("bidCooldownMs", 500) / 1000 + 0.03
            if time.time() - self.last_bid < cooldown:
                continue
            limit, must = self.bid_limit(store)
            floor = max(self.settings.get("minBid", 1), high + max(1, math.ceil(high * 0.03)))
            if high < limit < floor:
                floor = limit
            if limit < floor:
                continue
            enough = self.auction_view()["enough"]
            amount = self.q_amount(high, limit, floor, left, must, enough)
            amount = min(amount, limit, self.settings.get("maxBid", 1_000_000))
            self.last_bid = time.time()
            _, err = self.call(self.client.bid, rid, amount)
            if err is None:
                self.led[rid] = amount
                ev["currentHighBid"], ev["currentLeader"] = amount, self.team
                self.log(f"bid {amount} on {store['name']} (limit {limit}{', must win' if must else ''})")
            elif err.status == 429:
                self.last_bid = time.time() + 0.2
            else:
                self.log(f"bid {amount} on {store['name']} rejected: {err.message}")
                self.next_poll = 0.0

    def on_auction(self, ev):
        old = self.rounds.get(ev.get("roundId"))
        super().on_auction(ev)
        if ev.get("status") == "CLOSED" and (old is None or old.get("status") != "CLOSED"):
            store = self.by_name.get(ev.get("storeName"))
            q = self.q_seen.get(store["id"]) if store is not None else None
            if q and ev.get("currentHighBid") and ev.get("winOutcome") in (None, "HIGH_BIDDER"):
                self.q_obs.append((float(ev["currentHighBid"]), float(q)))

    def reset(self):
        super().reset()
        self.q_cache_key = self.q_cache = None
        self.q_seen = {}
        self.q_obs = []
