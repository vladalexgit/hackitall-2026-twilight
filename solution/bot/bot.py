#!/usr/bin/env python3
"""Spice Rush bot.

    python bot.py --server http://HOST:8080 --api-key KEY [--ticks 500]

Reads everything about the game at runtime (map, drills, auction settings) and
plays all phases: identifies in the lobby, bids in the sequential auction,
then prices its outposts and keeps them supplied. It keeps running across
games, so it can be left connected for several rounds.

How it plays, in short (details at each function):
  auction  - values every outpost by expected profit per tick, estimates a
             fair price from the money still in the room, and bids late in
             each round; it becomes more aggressive as rounds run out and
             goes all-in rather than end with no outpost.
  pricing  - profit-maximising price, raised when stock is short so that every
             willing customer is always served (rating never drops for
             stockouts; with an empty shelf the price is set so high that
             nobody wants to buy, which the server does not penalise).
  supply   - contracts sized to expected demand from the cheapest drill with
             free capacity, as long as cash allows (long contracts waste less),
             renewed one tick before they end.
"""

import argparse
import json
import math
import os
import queue
import random
import re
import sys
import time

import rollout
from api import ApiError, EventStream, GameClient

PARAMS = {
    # ---- economy assumptions (server defaults; demand scale is learned) ----
    "elasticity_k": 3.0,            # reservation price = k x average drill price
    "demand_per_customer": 1.5,     # starting guess, corrected from observed sales
    "contract_fraction": 0.1,       # max contract length / game length, to guess game length
    # ---- auction ----
    "aggression": 0.859,             # bid up to this multiple of the estimated fair price
    "pickiness": 0.874,               # early on, pay much less for outposts worth under this x a typical remaining one
    "open_fraction": 0.25,          # first bid: at least this share of our limit
    "first_bid_at": 1.4,            # seconds before the deadline for the first bid
    "last_bid_at": 0.75,            # seconds before the deadline for the final bid
    "deadline_safety": 0.15,        # seconds kept clear of the deadline, on top of measured latency
    "slot_bidding": 0,              # 1 = spend the cash on the best two outposts it can buy (see bid_limit)
    "slot_choices": 4,              # ... counting as "best" this many of the remaining outposts per free slot
    "assumed_ticks": 500,           # game length assumed when neither --ticks nor SPICERUSH_TICKS is given
    "value_share": 0.374,             # pay at most this share of an outpost's expected lifetime profit
    "reserve_ticks": 1.206,             # cash kept back per outpost: this many ticks of supply
    "panic_rounds": 3,              # with no outpost and this few rounds left: bid everything spendable
    "heat_following": 0.0,          # 0 = ignore what rivals pay; 1 = raise our limit to just above the going rate
    "cancel_trick": 1,              # 1 = cancel each contract before its last delivery (see Bot.last_delivery)
    "rollout_auction": 0,           # 1 = value outposts by Monte Carlo play-outs of the auction (rollout.py)
    "rollout_samples": 24,          # play-outs per price tried
    "rollout_noise": 0.35,          # spread of rivals' willingness to pay in the play-outs
    # ---- trading ----
    "price_bias": 0.866,            # 1.0 = profit-maximising price; lower = cheaper (starting point)
    "adaptive_pricing": 1,          # 1 = steer the discount from rating changes; 0 = keep price_bias fixed
    "discount_floor": 0.39,          # never discount below this
    "discount_step": 0.047,          # change per tick
    "rating_goal": 0.0047,          # rating gained per tick from price that we aim for
    "rating_ceiling": 5.0,
    "endgame_fraction": 0.075,       # last share of the game: stop trading rating for margin
    "supply_margin": 1.017,          # order this multiple of expected demand
    "buffer_ticks": 0.372,            # stock to hold, in ticks of expected demand
    "max_cash_share": 0.9,          # share of cash that one tick's new contracts may use
    "drill_headroom": 0.06,         # do not buy from a drill with less than this share of capacity free
    "usable_capacity": 0.663,         # share of all drill capacity the market can use without fighting over it
    "crowd_factor": 6,              # assume this many times our own order arrives at a drill at once
    "scarcity_premium": 1,          # extra offered per unit when drills are tight
    "queue_patience": 3,            # cancel a contract still queued after at most this many ticks
    "min_order_share": 0.05,        # no top-up contract smaller than this share of an outpost's demand
    "learn_reservation": 1,         # 1 = measure the reservation price from our own sales; 0 = trust elasticity_k
    "rating_scale": 0.05,           # rating change per tick for a price 100% below the tribe's average
    "endgame_plan": 1,              # 1 = raise the price gradually as ticks run out; 0 = switch at endgame_fraction
    "endgame_weight": 0.7,          # with endgame_plan: how much future customers count (higher = discount longer)
    "price_tracking": 0,            # 1 = aim straight at the estimated tribe average price; 0 = fixed steps
}


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Bot:
    keep_surplus = False             # opponents.py: a house that buys more than it can sell

    def __init__(self, client, params, total_ticks=None, name=None, log_dir=None, quiet=False):
        self.client = client
        self.p = dict(PARAMS, **(params or {}))
        self.cli_ticks = total_ticks
        self.display_name = name
        self.quiet = quiet
        self.events = queue.Queue()
        self.team = None
        self.log_file = None
        self.log_dir = log_dir
        self.rtt = 0.05
        self.offset_lb = None        # lower bound of (server clock - local clock)
        self.phase = None
        self.exit_when_finished = False
        self.seen_live = False
        self.policy = None           # learned pricing policy (policy.Policy); None = the discount rule
        self.friends = set()         # names of friendly houses, lower case (--friends); see is_friend
        self.reset()

    def set_friends(self, names):
        """Houses we do not bid against once they lead a round. Our own name in the list is ignored."""
        if isinstance(names, str):
            names = names.split(",")
        self.friends = {n.strip().casefold() for n in names or [] if n.strip()}

    def is_friend(self, team):
        return bool(team) and team != self.team and team.casefold() in self.friends

    # ------------------------------------------------------------------ state

    def reset(self):
        """Forget everything about the previous game."""
        self.tick = 0
        self.game_key = None
        self.settings = {}
        self.zones = {}              # name -> population
        self.stores = {}             # id -> {id, name, zones, shelf, owner, rating}
        self.by_name = {}
        self.suppliers = []
        self.cash = 0
        self.balances = {}           # team -> cash
        self.rounds = {}             # roundId -> last auction event
        self.last_bid = 0.0
        self.led = {}                # roundId -> amount we bid and still believe leads
        self.market = {}             # store id -> market entry
        self.prev_inventory = {}
        self.contracts = {}          # id -> contract
        self.prev_contracts = {}
        self.pending = []            # contracts signed since the last contracts event
        self.zone_stats = {}         # zone name -> [(store id, rating, owner)]
        self.prices = {}             # store id -> price we last set
        self.predicted = {}          # store id -> (tick, willing demand predicted)
        self.demand_scale = 1.0
        self.bias = {}               # store id -> current discount level
        self.last_rating = {}
        self.price_effect = {}       # store id -> smoothed rating change per tick due to price
        self.quote = {}              # store id -> (price charged, unit cost, profit-maximising price) last tick
        self.k = None                # reservation price / average drill price, once measured from sales
        self.fit = [0.0] * 6         # running sums for that measurement
        self.fair_seen = {}          # store id -> fair price we estimated while its round was open
        self.heat = []               # price paid / our fair estimate, for rounds won so far
        self.rollout = {}            # auction play-outs: learned price level, expectations per outpost
        self.rollout_cache = {}
        self.present = None          # connected houses seen in LOBBY, or None if LOBBY was not observed
        self.bidders = set()         # houses seen leading a round in AUCTION
        self.shelves_queried = set() # store ids already queried via GET /stores/{id}
        self.map_logged = False
        self.max_duration = None
        self.total_ticks = self.cli_ticks
        self.last_duration = {}
        self.game_end = 10 ** 9
        self.queued_since = {}
        self.premium_level = 0
        self.act_at = None           # when to run the trading step for the latest tick
        self.acted_tick = -1
        self.started_trading = False
        self.next_poll = 0.0
        self.next_slow_poll = 0.0
        self.geometry_loaded = False

    def log(self, text):
        if not self.quiet:
            print(f"{time.strftime('%H:%M:%S')} [{self.team or '?'}] {text}", flush=True)

    def record(self, kind, **data):
        if not self.log_dir:
            return
        if self.log_file is None:
            os.makedirs(self.log_dir, exist_ok=True)
            safe = re.sub(r"\W+", "_", self.team or "bot")
            self.log_file = open(os.path.join(self.log_dir, f"{safe}-{int(time.time())}.jsonl"), "a")
        data.update(kind=kind, tick=self.tick, t=round(time.time(), 3))
        self.log_file.write(json.dumps(data) + "\n")
        self.log_file.flush()

    # ----------------------------------------------------------------- server

    def call(self, fn, *args, what=None):
        """One API call. Returns (result, None) or (None, ApiError); never raises."""
        started = time.time()
        try:
            result = fn(*args)
            err = None
        except ApiError as e:
            result, err = None, e
            if what and e.status not in (429,):
                self.log(f"{what} failed: {e}")
        done = time.time()
        self.rtt = 0.8 * self.rtt + 0.2 * (done - started)
        stamp = getattr(self.client, "last_date", None)
        if stamp is not None:
            # Date is the server clock rounded down to a second, so (Date - now)
            # never exceeds the true offset; the largest seen is the best estimate.
            bound = stamp - done
            if self.offset_lb is None or bound > self.offset_lb:
                self.offset_lb = bound
        return result, err

    def server_now(self):
        return time.time() + (self.offset_lb or 0.0)

    def _round_imminent(self):
        if self.phase != "AUCTION":
            return False
        now = self.server_now()
        window = self.p["first_bid_at"] + 1.0
        for ev in self.rounds.values():
            if ev.get("status") == "OPEN":
                left = ev.get("endsAtEpochMs", 0) / 1000 - now - self.rtt - self.p["deadline_safety"]
                if 0 < left <= window:
                    return True
        return False

    def load_world(self, state):
        """Refresh outposts, tribes and settings from GET /game/state."""
        self.settings = state.get("auctionSettings") or self.settings
        if "lobbyTeams" in state and state["lobbyTeams"] is not None:
            self.present = {t["name"] for t in state["lobbyTeams"] if t.get("connected")}
            if self.team:
                self.present.add(self.team)
        raw_zones = state.get("zones")
        if raw_zones is not None:
            self.zones = {z["name"]: z.get("population", 0) for z in raw_zones}
        raw_stores = state.get("stores")
        if raw_stores is not None:
            valid_ids = {s["id"] for s in raw_stores}
            for sid in list(self.stores):
                if sid not in valid_ids:
                    old = self.stores.pop(sid)
                    if self.by_name.get(old["name"]) is old:
                        self.by_name.pop(old["name"], None)
            for s in raw_stores:
                entry = self.stores.setdefault(s["id"], {"id": s["id"], "name": s["name"], "zones": None, "shelf": None})
                entry["name"] = s["name"]
                entry["owner"] = s.get("owner") or None
                entry["rating"] = s.get("rating", 3.0)
                self.by_name[s["name"]] = entry
        # Newer servers list each tribe's outposts here, so the links are known before the auction.
        links = {}
        for z in raw_zones or []:
            for sid in z.get("storeIds") or []:
                links.setdefault(sid, []).append(z["name"])
        for sid, zones in links.items():
            if sid in self.stores:
                self.stores[sid]["zones"] = zones
        if not self.geometry_loaded and self.stores and self.client is not None:
            self.geometry_loaded = True
            geo, _ = self.call(self.client.map_geometry)
            for g in (geo or {}).get("stores") or []:
                entry = self.by_name.get(g.get("name"))
                if entry:
                    zones = [z for z in g.get("zones") or [] if z in self.zones]
                    entry["zones"] = entry["zones"] or zones
                    entry["shelf"] = g.get("shelfCapacity") or entry["shelf"]
        # Maps uploaded without geometry (and the built-in Default map) omit shelfCapacity from
        # /game/map; read GET /stores/{id} for any outpost still missing its shelf size.
        if self.stores and self.client is not None and not self._round_imminent():
            for s in self.stores.values():
                if s["shelf"] is None and s["id"] not in self.shelves_queried:
                    self.shelves_queried.add(s["id"])
                    detail, _ = self.call(self.client.store, s["id"])
                    if detail and detail.get("shelfCapacity"):
                        s["shelf"] = detail["shelfCapacity"]
                    if self._round_imminent():
                        break
        if self.stores and not self.map_logged and all(
            s["shelf"] is not None or s["id"] in self.shelves_queried for s in self.stores.values()
        ):
            self.map_logged = True
            known = sum(1 for s in self.stores.values() if s["zones"])
            shelves = sum(1 for s in self.stores.values() if s["shelf"])
            self.log(f"map: {len(self.stores)} outposts, {len(self.zones)} tribes, "
                     f"tribe links known for {known}, shelves known for {shelves}")

    def refresh_suppliers(self):
        data, _ = self.call(self.client.suppliers)
        if data:
            self.suppliers = [s for s in data if s.get("productCategory", "PRODUCE") == "PRODUCE"]

    def my_stores(self):
        return [s for s in self.stores.values() if s["owner"] == self.team]

    # ---------------------------------------------------------------- economy

    def reservation(self):
        prices = [s["pricePerUnit"] for s in self.suppliers]
        k = self.p["elasticity_k"]
        if self.k and abs(self.k / k - 1) > 0.04:      # a measured value replaces the assumed one only if clearly different
            k = self.k
        return k * sum(prices) / len(prices) if prices else 60.0

    def closed_price(self):
        """A price nobody pays, for an empty shelf, even if the reservation price is well above our estimate."""
        return int(math.ceil(3 * self.reservation())) + 1

    def cheapest(self):
        return min((s["pricePerUnit"] for s in self.suppliers), default=20)

    def dpc(self):
        return self.p["demand_per_customer"] * self.demand_scale

    def best_price(self, max_demand, shelf, cost):
        """Price maximising (price - cost) x units sold, where at most `shelf` units can be sold."""
        r = self.reservation()
        if max_demand <= 0:
            return int(math.ceil((r + cost) / 2)), 0.0, 0.0
        price = (r + cost) / 2
        if shelf and max_demand * (1 - price / r) > shelf:
            price = r * (1 - shelf / max_demand)
        sold = max_demand * max(0.0, 1 - price / r)
        return price, sold, (price - cost) * sold

    def expected_customers(self, store, sold_fraction):
        """Customers an outpost would get if owned, with all ratings equal (auction-time estimate)."""
        zones = store["zones"]
        if not zones:
            return None
        total = 0.0
        for z in zones:
            rivals = 0.0
            unknown = 0
            for other in self.stores.values():
                if other["id"] == store["id"]:
                    continue
                if other["zones"] is None:
                    unknown += 1
                elif z in other["zones"]:
                    if other["owner"]:
                        rivals += 1
                    elif not self.auctioned(other):
                        rivals += sold_fraction
            # Outposts whose tribes we do not know yet: assume they are spread evenly.
            rivals += unknown * 1.2 / max(1, len(self.zones)) * sold_fraction
            total += self.zones.get(z, 0) / (1 + rivals)
        return total

    def value(self, store, sold_fraction):
        """Expected profit per tick of owning this outpost, and the units per tick it would sell."""
        customers = self.expected_customers(store, sold_fraction)
        if customers is None:
            return None, None
        cost = self.cheapest() * 1.1
        _, sold, profit = self.best_price(customers * self.dpc(), store["shelf"], cost)
        return profit, sold

    # ---------------------------------------------------------------- auction

    def auctioned(self, store):
        return any(r.get("storeName") == store["name"] and r.get("status") == "CLOSED" for r in self.rounds.values())

    def note_balances(self, rows, phase):
        """Record every house's cash from a leaderboard.

        Once the game runs, the leaderboard lists exactly the houses playing, so it replaces
        what we knew. Merging kept the lobby's roster alive: houses that were listed there but
        not picked for the game (or renamed) stayed on with a balance of 0, were taken for
        houses that had spent money and still owned nothing, and made us believe we were
        running out of rounds (game on Andrei's server, 6 Dec: 79k paid for a 38k outpost).
        """
        rows = [r for r in rows or [] if r.get("teamName")]
        if not rows:
            return
        fresh = {r["teamName"]: r.get("balance", 0) for r in rows}
        if phase in ("AUCTION", "PLAYING", "FINISHED"):
            self.balances = fresh
            self.bidders &= set(fresh)
            if self.present is not None:
                self.present &= set(fresh)
        else:
            self.balances.update(fresh)

    def active_teams(self, owned=None):
        """Houses taking part in this game, excluding roster no-shows when LOBBY was observed."""
        if owned is None:
            owned = {}
            for s in self.stores.values():
                if s["owner"]:
                    owned[s["owner"]] = owned.get(s["owner"], 0) + 1
        me = {self.team} if self.team else set()
        all_teams = set(self.balances) | set(owned) | self.bidders | me
        if self.present is None:
            return all_teams
        start_cash = self.settings.get("startingBalance")
        spent = {t for t, b in self.balances.items() if start_cash is not None and 0 < b < start_cash}
        active = (self.present | set(owned) | self.bidders | spent | me) & all_teams
        return active or all_teams

    def auction_view(self):
        """Numbers the bidding rule needs: who can still buy, what is left, what it is worth."""
        cap = self.settings.get("maxStoresPerTeam", 2)
        owned = {}
        for s in self.stores.values():
            if s["owner"]:
                owned[s["owner"]] = owned.get(s["owner"], 0) + 1
        all_teams = set(self.balances) | set(owned) | self.bidders | ({self.team} if self.team else set())
        teams = self.active_teams(owned)
        remaining = [s for s in self.stores.values() if not s["owner"] and not self.auctioned(s)]
        rival_slots = sum(max(0, cap - owned.get(t, 0)) for t in teams if t != self.team)
        my_slots = max(0, cap - owned.get(self.team, 0))
        sold_fraction = clamp((rival_slots + my_slots) / max(1, len(remaining)), 0.0, 1.0)
        values = {}
        for s in remaining:
            values[s["id"]] = self.value(s, sold_fraction)
        known = [v for v, _ in values.values() if v is not None]
        typical = sum(known) / len(known) if known else 1.0
        typical_units = [u for _, u in values.values() if u is not None]
        units = sum(typical_units) / len(typical_units) if typical_units else 50.0
        for sid, (v, u) in list(values.items()):
            if v is None:
                values[sid] = (typical, units)
        empty_teams = sum(1 for t in teams if owned.get(t, 0) == 0)
        rival_money = sum(max(0, self.balances.get(t, 0)) for t in teams
                          if t != self.team and owned.get(t, 0) < cap)
        # Nobody can bid more than their cash, so one above the richest rival still able to bid always wins.
        # Use the full roster here so a house connecting late in AUCTION cannot surprise us.
        richest = [self.balances[t] for t in all_teams if t != self.team and owned.get(t, 0) < cap and t in self.balances]
        known = sum(1 for t in all_teams if t != self.team and owned.get(t, 0) < cap)
        enough = max(richest) + 1 if richest and len(richest) == known else float("inf")
        return {"cap": cap, "counts": owned, "owned": owned.get(self.team, 0), "my_slots": my_slots,
                "rival_slots": rival_slots, "enough": enough,
                "remaining": remaining, "values": values, "empty_teams": empty_teams, "rival_money": rival_money}

    def bid_limit(self, store):
        """The most we would pay for this outpost now, and how urgent it is.

        Urgency 0: bid up gradually. 1: we need this one, so the final bid is the full
        limit. 2: last chance to own anything, so bid the limit straight away.
        """
        view = self.auction_view()
        if view["my_slots"] <= 0 or store["id"] not in view["values"]:
            return 0, 0
        value, units = view["values"][store["id"]]
        rounds_left = len(view["remaining"])
        slots = view["my_slots"]
        # Cash kept for the first contracts of every outpost we would then own.
        per_outpost = units * self.cheapest() * self.p["reserve_ticks"]
        reserve = min(0.4 * self.cash, per_outpost * (view["owned"] + 1))
        spendable = max(0.0, self.cash - reserve)

        # Must-win: no outpost yet, and either the auction is nearly over or there are
        # not enough outposts left for every house that still has none.
        if view["owned"] == 0 and (rounds_left <= 1 or rounds_left < view["empty_teams"]):
            return int(min(view["enough"], max(0.0, self.cash - min(reserve, 0.1 * self.cash)))), 2   # last chance: all-in
        if view["owned"] == 0 and (rounds_left <= self.p["panic_rounds"] or rounds_left <= view["empty_teams"]):
            return int(min(view["enough"], spendable)), 1

        # Getting squeezed with no outpost yet: still cap by what the outpost is worth,
        # but stop saving half our budget for a second outpost and bid our full limit on the final bid.
        squeeze = view["owned"] == 0 and rounds_left <= view["empty_teams"] + self.p["panic_rounds"]

        if self.p["slot_bidding"]:
            # An outpost earns many times its auction price and a house may own only a few, so the
            # slots are what is scarce, not the cash: money left after the auction earns nothing.
            # Go for the most valuable outposts the cash can buy. An outpost counts as a target
            # if it is among the best few still to come (fewer are left = less choosy); for a
            # target, bid the cash for its slot, split by value with the partner we would expect
            # for the other slot. Anything else is left to others until choices run out.
            ranked = sorted((v for v, _ in view["values"].values()), reverse=True)
            keep = int(clamp(self.p["slot_choices"] * slots, 1, len(ranked)))
            if value < ranked[keep - 1]:
                return 0, 0
            if slots >= 2 and rounds_left > 1:
                partner = ranked[min(len(ranked) - 1, keep // 2)]
                share = clamp(value / (value + partner), 0.35, 0.65)
            else:
                share = 1.0
            return int(min(view["enough"], spendable * share)), (1 if squeeze else 0)

        if self.p["rollout_auction"]:
            key = (store["id"], int(self.cash), rounds_left, len(self.balances))
            if key not in self.rollout_cache:
                self.rollout_cache = {key: rollout.limit(self, store)}
            played = self.rollout_cache[key]
            if played is not None:
                return int(min(view["enough"], played)), (1 if squeeze else 0)

        ranked = sorted((v for v, _ in view["values"].values()), reverse=True)
        wanted = ranked[:max(1, min(len(ranked), view["rival_slots"] + slots))]
        typical = sum(wanted) / len(wanted)
        # Fair price: this outpost's share of the value still on offer, applied to the
        # money that can still be spent on it.
        money = spendable + 0.9 * view["rival_money"]
        fair = value / max(1e-9, sum(wanted)) * money
        self.fair_seen[store["id"]] = fair
        share = 1.0 if squeeze else (clamp(value / (value + typical), 0.3, 0.7) if slots >= 2 and rounds_left > 1 else 1.0)
        keen = self.p["aggression"]
        if self.p["heat_following"] > 0 and len(self.heat) >= 2:
            # Rivals have been paying this multiple of our fair price: go just above it,
            # or we win nothing until the must-win rules kick in.
            recent = sorted(self.heat[-7:])
            going = recent[len(recent) // 2] * 1.05
            keen = clamp(keen + self.p["heat_following"] * (going - keen), keen, 3.0)
        limit = min(spendable * share, fair * keen)

        # Never pay more than a share of what the outpost should earn over the game.
        horizon = self.cli_ticks or self.p["assumed_ticks"]
        worth = self.p["value_share"] * value * horizon
        limit = min(limit, worth)
        slack = rounds_left / slots
        if slack <= 2 or squeeze:
            limit = min(spendable * share, worth)   # running out of rounds: pay what it takes (up to worth)
        else:
            # Better outposts are still to come: take a weak one only if it is cheap.
            threshold = clamp((slack - 2) / 10, 0.0, self.p["pickiness"]) * typical
            if value < threshold:
                limit *= 0.5 * (value / threshold) ** 2
        return int(min(view["enough"], limit)), (1 if squeeze else 0)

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
            if self.is_friend(ev.get("currentLeader")) and not must:
                continue                        # a friendly house leads: leave it to them unless we must win
            floor = max(self.settings.get("minBid", 1), high + max(1, math.ceil(high * 0.03)))
            if high < limit < floor:
                floor = limit
            if limit < floor:
                continue
            if must == 2 or (must == 1 and left <= self.p["last_bid_at"]):
                amount = limit
            elif left > self.p["last_bid_at"]:
                amount = max(floor, int(limit * self.p["open_fraction"]))
            else:
                amount = max(floor, int((high + limit) / 2)) if high else max(floor, int(limit * 0.5))
            amount = min(amount, limit, self.settings.get("maxBid", 1000000))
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
        rid = ev.get("roundId")
        old = self.rounds.get(rid)
        self.rounds[rid] = ev
        if ev.get("currentLeader"):
            self.bidders.add(ev["currentLeader"])
        store = self.by_name.get(ev.get("storeName"))
        if store is not None:
            store["shelf"] = ev.get("shelfCapacity") or store["shelf"]
            zones = [z for z in ev.get("zoneNames") or [] if z in self.zones]
            store["zones"] = zones or store["zones"]
        if ev.get("status") == "OPEN" and old is None:
            # A round has just opened, so the server clock is about (deadline - round length).
            duration = self.settings.get("roundDurationSeconds", 10)
            bound = ev.get("endsAtEpochMs", 0) / 1000 - duration - time.time()
            if self.offset_lb is None or bound > self.offset_lb:
                self.offset_lb = bound
            if self.p["rollout_auction"] and store is not None and self.team and self.balances:
                self.bid_limit(store)       # run the play-outs now, not in the last second of the round
        if ev.get("status") == "CLOSED" and (old is None or old.get("status") != "CLOSED"):
            self.next_poll = 0.0
            if self.p["rollout_auction"]:
                rollout.learn(self, ev)
                played = next(iter(self.rollout_cache.values()), None) if store is not None and any(
                    k[0] == store["id"] for k in self.rollout_cache) else None
                self.record("round", store=ev.get("storeName"), paid=ev.get("currentHighBid"), limit=played,
                            mine=ev.get("currentLeader") == self.team, level=round(self.rollout.get("level", 1.0), 2),
                            cash=self.cash)
            fair = self.fair_seen.get(store["id"], 0) if store is not None else 0
            if fair > 0 and ev.get("currentHighBid") and ev.get("winOutcome") in (None, "HIGH_BIDDER"):
                self.heat.append(ev["currentHighBid"] / fair)
            if store is not None and ev.get("currentLeader") == self.team and ev.get("winOutcome") in (None, "HIGH_BIDDER"):
                store["owner"] = self.team
                self.log(f"won {store['name']} for {ev.get('currentHighBid')}")
                self.record("won", store=store["name"], paid=ev.get("currentHighBid"))
                self.set_price(store, self.closed_price())

    # ---------------------------------------------------------------- trading

    def set_price(self, store, price):
        price = int(clamp(price, 1, 1000000))
        if self.prices.get(store["id"]) == price:
            return
        _, err = self.call(self.client.set_price, store["id"], price, what=f"price {price} at {store['name']}")
        if err is None:
            self.prices[store["id"]] = price

    def customers(self, store):
        """Customers this outpost gets from each of its tribes next tick."""
        result = []
        for z in store["zones"] or []:
            if z in self.zone_stats:
                entries = [e for e in self.zone_stats[z] if e[2]]
            else:   # before the first tick there are no zone statistics: use what the auction told us
                entries = [(o["id"], o.get("rating", 3.0), o["owner"]) for o in self.stores.values()
                           if o["owner"] and o["zones"] and z in o["zones"]]
            mine = next((e for e in entries if e[0] == store["id"]), None)
            if mine is None:
                entries = entries + [(store["id"], store.get("rating", 3.0), self.team)]
                mine = entries[-1]
            ratings = sum(e[1] for e in entries)
            if ratings > 0:
                result.append(round(self.zones.get(z, 0) * mine[1] / ratings))
        return result

    def max_demand(self, store):
        """Most units this outpost's customers would take next tick (at price 0)."""
        return sum(round(c * self.dpc()) for c in self.customers(store))

    def learn_reservation(self, price, per_customer):
        """Measure the reservation price instead of assuming the server default.

        With stock left over, units sold per customer = demand per customer x (1 - price / R):
        a straight line in our price. Our price moves from tick to tick, so a running
        least-squares fit gives both numbers; R is where the line reaches zero. Used only
        when the prices seen are spread enough and the line fits well.
        """
        f = self.fit
        for i, v in enumerate((1.0, price, price * price, per_customer, price * per_customer,
                               per_customer * per_customer)):
            f[i] = 0.98 * f[i] + v
        n = f[0]
        if n < 12 or not self.suppliers:
            return
        mp, my = f[1] / n, f[3] / n
        vp, cov, vy = f[2] / n - mp * mp, f[4] / n - mp * my, f[5] / n - my * my
        if vp < (0.015 * mp) ** 2 or cov >= 0 or vy <= 0 or cov * cov < 0.9 * vp * vy:
            return
        slope = cov / vp
        average = sum(s["pricePerUnit"] for s in self.suppliers) / len(self.suppliers)
        k = clamp(-(my - slope * mp) / slope / average, 1.5, 8.0)
        before = self.k or self.p["elasticity_k"]
        self.k = before + 0.25 * (k - before)
        if abs(self.k / self.p["elasticity_k"] - 1) > 0.04 and abs(before / self.p["elasticity_k"] - 1) <= 0.04:
            self.log(f"reservation price looks like {self.k:.2f} x the average drill price, "
                     f"not {self.p['elasticity_k']:g}")

    def learn_demand(self, store, inventory):
        """Compare last tick's sales with what we predicted, to correct the demand scale."""
        sid = store["id"]
        before = self.prev_inventory.get(sid)
        shelf = store["shelf"] or 0
        if before is None or sid not in self.predicted or self.predicted[sid][0] != self.tick:
            return None
        arriving = sum(c["quantityPerTick"] for c in self.prev_contracts.values()
                       if c.get("storeId") == sid and c.get("status") == "ACTIVE" and c.get("endTick", 0) >= self.tick)
        delivered = min(arriving, max(0, shelf - before))
        sold = before + delivered - inventory
        predicted = self.predicted[sid][1]
        if predicted >= 8 and sold >= 0:
            ratio = sold / predicted
            # With stock left over, sales equal true demand. Sold out: true demand is at least that.
            if inventory > 0 or ratio > 1:
                self.demand_scale = clamp(self.demand_scale * (1 + 0.5 * (clamp(ratio, 0.5, 2.0) - 1)), 0.4, 3.0)
            _, _, price, customers = self.predicted[sid]
            if self.p["learn_reservation"] and inventory > 0 and customers >= 20:
                self.learn_reservation(price, sold / customers)
        return sold

    def discount(self, store, rating, sold, was_willing, scarce):
        """How far below the profit-maximising price to sell (1.0 = not at all).

        Rating decides the share of a tribe's customers, and it moves up when we are
        cheaper than the tribe's average price and down when dearer. Rivals' prices are
        hidden, but our own rating change shows which side of the average we are on:
        take away the part explained by how well we served demand, and the rest is the
        price effect. Steer the discount so that the price effect stays positive until
        the rating is at its ceiling, then give back only as much as keeps it there.
        """
        sid = store["id"]
        if not self.p["adaptive_pricing"]:
            return self.p["price_bias"]
        level = self.bias.get(sid, self.p["price_bias"])
        before = self.last_rating.get(sid)
        self.last_rating[sid] = rating
        rivals = any(e[2] and e[0] != sid for z in store["zones"] or [] for e in self.zone_stats.get(z, []))
        if not rivals and self.zone_stats:
            self.bias[sid] = 1.0        # alone with its tribes: price has no effect on rating
            return 1.0
        if scarce:
            # The drills are filling up: a lower price only creates demand nobody can supply,
            # and a fight for capacity. Hold the price, or raise it if they are nearly full.
            step = self.p["discount_step"] if scarce == 2 else 0.0
            self.bias[sid] = level = clamp(level + step, self.p["discount_floor"], 1.0)
            return level
        if rating is None or before is None or sold is None or was_willing < 5:
            return level
        step = self.p["discount_step"]
        if rating >= self.p["rating_ceiling"] - 0.02:
            level += step / 2           # at the ceiling: see how much price it can bear
        elif rating > 0.55:
            served = min(1.0, sold / was_willing) - 0.8
            effect = (rating - before) - served * (0.02 if served >= 0 else 0.05)
            smooth = self.price_effect[sid] = 0.5 * self.price_effect.get(sid, effect) + 0.5 * effect
            charged, cost, ideal = self.quote.get(sid, (0, 0, 0))
            if self.p["price_tracking"] and ideal > cost and charged > 0:
                # The price effect is rating_scale x (average - ours) / average, so it gives the
                # tribe's average price as a number. Aim at the price that earns the rating goal.
                scale = self.p["rating_scale"]
                average = charged / clamp(1 - smooth / scale, 0.5, 2.0)
                aim = (average * (1 - self.p["rating_goal"] / scale) - cost) / (ideal - cost)
                level += clamp(aim - level, -2 * step, 2 * step)
            else:
                level += -step if smooth < self.p["rating_goal"] else step / 2
        self.bias[sid] = level = clamp(level, self.p["discount_floor"], 1.0)
        return level

    def endgame_level(self, store, ideal, demand, ticks_left, rating):
        """The lowest discount level still worth it with this many ticks left.

        A lower price costs margin now and buys rating, which is customers on every
        later tick. One step of price is worth, in later profit, about
        profit x (1 - our share) x rating_scale x ticks left / (rating x average price);
        set against the margin given up, that puts the best price below the
        profit-maximising one by an amount that shrinks to nothing at the last tick.
        """
        r = self.reservation()
        everyone = max(1.0, sum(self.zones.get(z, 0) for z in store["zones"] or []) * self.dpc())
        share = min(1.0, demand / everyone)
        gain = (r - ideal) * (1 - share) * self.p["rating_scale"] * max(0, ticks_left - 1) * self.p["endgame_weight"]
        return clamp(1 - gain / (2 * max(0.5, rating or 3.0) * ideal), 0.0, 1.0)

    def learned_discount(self, store, rating, sold, was_willing, spare, left, inventory, shelf, demand):
        """The discount level chosen by the learned policy, from what this outpost can observe."""
        sid = store["id"]
        level = self.bias.get(sid, self.p["price_bias"])
        before = self.last_rating.get(sid)
        if rating is None:
            rating = before if before is not None else 3.0
        self.last_rating[sid] = rating
        change = rating - before if before is not None else 0.0
        served = min(1.0, sold / was_willing) if sold is not None and was_willing >= 5 else 0.8
        effect = change - (served - 0.8) * (0.02 if served >= 0.8 else 0.05)
        smooth = self.price_effect[sid] = 0.5 * self.price_effect.get(sid, effect) + 0.5 * effect
        zones = store["zones"] or []
        rivals = len({e[0] for z in zones for e in self.zone_stats.get(z, []) if e[2] and e[0] != sid})
        everyone = max(1.0, sum(self.zones.values()) * self.dpc())
        mine = max(1.0, sum(self.zones.get(z, 0) for z in zones) * self.dpc())
        capacity = sum(s["capacityPerTick"] for s in self.suppliers)
        x = [level, rating / 5, clamp(change * 20, -2, 2), clamp(smooth * 20, -2, 2), served, spare, left,
             min(rivals, 8) / 8, min(1.0, demand / mine), min(1.0, inventory / shelf) if shelf else 0.0,
             min(2.0, demand / shelf) / 2 if shelf else 0.0, 0.0 if rivals else 1.0, min(2.0, capacity / everyone) / 2]
        self.bias[sid] = level = self.policy.new_level(level, x, sid)
        return level

    def learn_limits(self):
        """Find the longest contract allowed by asking for an absurd one (rejected without charge)."""
        if self.max_duration is not None or not self.suppliers or not self.my_stores():
            return
        _, err = self.call(self.client.sign_contract, self.suppliers[0]["id"], self.my_stores()[0]["id"], 1,
                           self.suppliers[0]["pricePerUnit"], 1000000)
        numbers = re.findall(r"\d+", err.message) if err is not None and err.status == 400 else []
        if numbers:
            self.max_duration = int(numbers[-1])
            self.total_ticks = self.game_length(self.max_duration)
            self.log(f"longest contract {self.max_duration} ticks; planning for a {self.total_ticks}-tick game")
        elif err is not None and err.status == 409:
            return  # not trading yet
        else:
            self.max_duration = 5

    def game_length(self, longest):
        """The game length to plan for, given the longest contract the server accepts.

        The length we were told (--ticks, SPICERUSH_TICKS, or the assumed default) is a hint:
        the organizers may change it a little. The server does not publish the length, but the
        longest contract is a fixed share of it (rounded down), which pins it to a small range.
        Told value inside that range: use it. A little outside: the game was changed slightly,
        so move to the nearest length the server's limit allows. Far outside: the share is not
        what we assume, so the limit says nothing; keep what we were told.
        """
        share = self.p["contract_fraction"]
        low, high = math.ceil(longest / share), math.ceil((longest + 1) / share) - 1
        told = self.cli_ticks or int(self.p["assumed_ticks"])
        if low <= told <= high:
            return told
        nearest = low if told < low else high
        if abs(nearest - told) <= 0.15 * told:
            self.log(f"told {told} ticks, but the longest contract ({longest}) means {low}-{high}: planning for {nearest}")
            return max(longest + 1, nearest)
        if self.cli_ticks:
            self.log(f"told {told} ticks; the longest contract ({longest}) does not fit a {share:g} share: keeping {told}")
            return told
        return max(longest + 1, round(longest / share))

    def last_delivery(self, c):
        """The tick of the last delivery we will take from a contract.

        A contract of N ticks is paid for N times but delivers N-1 times, and the refund on
        cancelling counts the ticks left since it started. After its second-to-last delivery
        one delivery is left, yet two ticks count as unused: cancelling then returns 80% of
        two ticks for giving up one delivery. So every contract is cancelled one delivery
        early and that delivery is bought again inside the next contract, which is why the
        plan must treat the contract as ending a tick sooner. Not worth it near the end of
        the game, where the replacement would be a short, dear contract.
        """
        end = c.get("endTick", 0)
        if self.p["cancel_trick"] and c.get("durationTicks", 0) >= 4 and end + 4 <= self.game_end:
            return end - 1
        return end

    def trade_step(self):
        stores = self.my_stores()
        if not stores:
            return
        self.refresh_suppliers()
        me, _ = self.call(self.client.me)
        if me:
            self.cash = me.get("balance", self.cash)
        self.learn_limits()
        if not self.suppliers or self.max_duration is None:
            return
        tick = self.tick
        total = self.total_ticks or (tick + self.max_duration + 1)
        if tick >= total:
            total = tick + self.max_duration + 1      # the game ran longer than we guessed
        ticks_left = total - tick
        self.game_end = total
        r = self.reservation()
        endgame = ticks_left <= max(2, self.p["endgame_fraction"] * total)
        free = {s["id"]: max(0, s["capacityPerTick"] - s["usedCapacity"]) for s in self.suppliers}
        for c in list(self.contracts.values()) + self.pending:
            if c.get("status") == "QUEUED" and c.get("supplierId") in free:
                free[c["supplierId"]] = max(0, free[c["supplierId"]] - c["quantityPerTick"])
        # Drills nearly full: capacity that frees up goes to the highest offer, so offer a little more.
        capacity = sum(s["capacityPerTick"] for s in self.suppliers)
        tight = (capacity < 1.25 * sum(self.zones.values()) * self.dpc() / 3 and tick <= 1) or sum(free.values()) < 0.1 * capacity
        spare = sum(free.values()) / max(1, capacity)
        # If every house sold below this price, the drills could not supply the demand.
        market_floor = r * (1 - self.p["usable_capacity"] * capacity / max(1.0, sum(self.zones.values()) * self.dpc()))
        scarce = 2 if spare < 0.2 else 1 if spare < 0.3 else 0
        plans = []
        for store in stores:
            sid = store["id"]
            entry = self.market.get(sid) or {}
            shelf = store["shelf"] = entry.get("shelfCapacity") or store["shelf"] or 0
            inventory = entry.get("usedShelfSpace", 0)
            was_willing = self.predicted.get(sid, (None, 0))[1] if self.predicted.get(sid, (None,))[0] == tick else 0
            sold = self.learn_demand(store, inventory)
            demand = self.max_demand(store)
            if self.policy is not None:
                bias = self.learned_discount(store, entry.get("rating"), sold, was_willing, spare,
                                             ticks_left / max(1, total), inventory, shelf, demand)
            elif endgame and not self.p["endgame_plan"]:
                bias = 1.0
            else:
                bias = self.discount(store, entry.get("rating"), sold, was_willing, scarce)
            mine = [c for c in list(self.contracts.values()) + self.pending if c.get("storeId") == sid]
            duration = self.last_duration.get(sid, 4)
            if self.p["cancel_trick"] and duration >= 4:
                cost = self.cheapest() * (duration - 1.6) / (duration - 2)
            else:
                cost = self.cheapest() * duration / max(1, duration - 1)
            ideal, _, _ = self.best_price(demand, shelf, cost)
            if self.p["endgame_plan"] and self.policy is None and bias < 1.0 and ideal > cost:
                bias = max(bias, self.endgame_level(store, ideal, demand, ticks_left, entry.get("rating")))
            target = cost + (ideal - cost) * bias if ideal > cost else ideal
            target = max(target, market_floor)
            if shelf and demand * (1 - target / r) > shelf:
                target = r * (1 - shelf / demand)
            want = demand * max(0.0, 1 - target / r)

            # What reaches the shelf next tick is already fixed: price so that all of it
            # can be sold and nobody willing is turned away.
            arriving = sum(c["quantityPerTick"] for c in mine if c.get("status") == "ACTIVE" and self.last_delivery(c) > tick)
            available = min(shelf, inventory + arriving) if shelf else inventory + arriving
            if demand > 0:
                clearing = r * (1 - 0.97 * available / demand)
                price = max(target, clearing)
            else:
                price = target
            price = int(math.ceil(price)) if available < want or demand <= 0 else int(round(price))
            if available <= 0:
                price = self.closed_price()
            self.set_price(store, price)
            willing = demand * max(0.0, 1 - price / r)
            self.predicted[sid] = (tick + 1, willing, price, sum(self.customers(store)))
            self.quote[sid] = (price, cost, ideal)

            # Supply for the tick after next and beyond.
            committed = sum(c["quantityPerTick"] for c in mine if self.last_delivery(c) >= tick + 2)
            # Keep about a tick of demand in stock: it rides out a late delivery, and stock
            # still counts toward net worth at the cheapest drill price, so it costs little.
            buffer = max(0.0, min(self.p["buffer_ticks"] * want, (shelf or 2 * want) - want))
            leftover = max(0.0, available - willing)
            need = min(shelf or want, want * self.p["supply_margin"]) - committed + (buffer - leftover) / 3
            if ticks_left <= 3:
                need = min(need, want - committed)      # no stockpiling at the very end
            plans.append({"store": store, "need": need, "want": want, "target": target, "demand": demand,
                          "committed": committed})
            self.record("store", store=store["name"], rating=entry.get("rating"), inventory=inventory, sold=sold,
                        demand=demand, price=price, target=round(target, 1), want=round(want), committed=committed,
                        arriving=arriving, need=round(need), cash=self.cash, scale=round(self.demand_scale, 3),
                        bias=round(bias, 2), effect=round(self.price_effect.get(sid, 0), 4))
            # Far too much coming in: drop the smallest contract (80% of the rest is refunded).
            if shelf and not self.keep_surplus and inventory > 0.7 * shelf and committed > 1.4 * max(want, 1):
                active = [c for c in mine if c.get("status") == "ACTIVE" and c.get("contractId")]
                if active:
                    victim = min(active, key=lambda c: c["quantityPerTick"])
                    self.call(self.client.cancel_contract, victim["contractId"], what="cancel surplus contract")

        # Contracts stuck in a queue: give up after a while and retry with a higher offer.
        for cid, c in list(self.contracts.items()):
            if c.get("status") == "QUEUED":
                since = self.queued_since.setdefault(cid, tick)
                # Waiting loses deliveries; cancelling loses 20%. So wait at most ~15% of its length.
                patience = clamp(round(0.15 * c.get("durationTicks", 10)), 1, self.p["queue_patience"])
                if tick - since >= patience:
                    _, err = self.call(self.client.cancel_contract, cid, what="cancel queued contract")
                    if err is None:
                        self.record("cancel", why="queued", contract=cid)
                        self.premium_level += 1
                        self.contracts.pop(cid, None)
            elif cid in self.queued_since:
                self.queued_since.pop(cid)
                self.premium_level = max(0, self.premium_level - 1)

        # Contracts that have made their second-to-last delivery: cancel (see last_delivery).
        for cid, c in list(self.contracts.items()):
            if c.get("status") == "ACTIVE" and self.last_delivery(c) == tick < c.get("endTick", 0):
                _, err = self.call(self.client.cancel_contract, cid, what="cancel before last delivery")
                if err is None:
                    self.record("cancel", why="last delivery", contract=cid)
                    self.contracts.pop(cid, None)
        self.prev_inventory = {sid: m.get("usedShelfSpace", 0) for sid, m in self.market.items()}
        self.prev_contracts = dict(self.contracts)

        buying = [x for x in plans if x["need"] >= max(2, self.p["min_order_share"] * x["want"])]
        budget = self.cash * self.p["max_cash_share"]
        weight = sum(x["need"] for x in buying)
        for plan in buying:
            self.buy(plan, budget * plan["need"] / weight, ticks_left, free, tight)

    def buy(self, plan, budget, ticks_left, free, tight):
        """Sign contracts for up to plan["need"] units per tick, within `budget`."""
        store, quantity = plan["store"], int(math.ceil(plan["need"]))
        longest = min(self.max_duration, ticks_left)
        if longest < 2:
            return
        premium = self.premium_level * max(1, round(0.08 * self.cheapest()))
        if tight:
            premium += int(self.p["scarcity_premium"])
        spent = 0
        def room(s):
            return free.get(s["id"], 0) - self.p["drill_headroom"] * s["capacityPerTick"]

        # Other houses see the same free capacity and go for the same cheap drill; whoever
        # arrives late is left in its queue. So leave a nearly full drill alone, and spread
        # at random over the cheapest drills that together can take everyone ordering now.
        if self.tick <= 1:
            crowd = sum(self.zones.values()) * self.dpc() / 3     # every house is stocking up
        else:
            crowd = self.p["crowd_factor"] * quantity
        by_price = [s for s in sorted(self.suppliers, key=lambda s: s["pricePerUnit"]) if room(s) >= 1]
        safe, total = [], 0.0
        for s in by_price:
            if total >= crowd:
                break
            safe.append(s)
            total += room(s)
        order = []
        while safe:
            pick = random.choices(safe, weights=[room(s) for s in safe])[0]
            safe.remove(pick)
            order.append(pick)
        order += [s for s in by_price if s not in order]
        for supplier in order:
            if quantity < 1 or budget - spent < 1:
                break
            headroom = room(supplier)
            take = int(min(quantity, headroom))
            if take < 1:
                continue
            got, cost = self.sign(plan, supplier, take, supplier["pricePerUnit"] + premium, budget - spent, longest)
            spent += cost
            free[supplier["id"]] -= got
            quantity -= got
            plan["committed"] += got
            if got < take:
                break       # the rest was not worth buying here, so not at a dearer drill either
        waiting = any(c.get("status") == "QUEUED" and c.get("storeId") == store["id"]
                      for c in list(self.contracts.values()) + self.pending)
        if quantity >= 1 and spent == 0 and not waiting and sum(free.values()) < 1:
            # Every drill is full. Queue at the cheapest one, offering more than its listed
            # price: when capacity frees up, the highest offer is served first.
            supplier = min(self.suppliers, key=lambda s: s["pricePerUnit"])
            offer = supplier["pricePerUnit"] + max(premium, max(1, round(0.08 * supplier["pricePerUnit"])))
            take = min(quantity, supplier["capacityPerTick"])
            self.sign(plan, supplier, take, offer, min(budget, 0.3 * self.cash), longest)

    def sign(self, plan, supplier, quantity, offer, budget, longest):
        """Sign one contract, choosing the units and length the budget is best spent on.

        A contract of N ticks is paid for N times but delivers N-1 times, so long
        contracts cost less per unit but tie up more cash. With little cash the
        choice is between few units for long and more units for short; each option
        is scored by the profit per tick it adds on top of what is already coming,
        selling at the price that clears the stock. Returns (units, cost).
        """
        store, r, demand = plan["store"], self.reservation(), max(1.0, plan["demand"])

        def revenue(units):
            price = max(plan["target"], r * (1 - units / demand))
            sold = min(units, demand * max(0.0, 1 - price / r))
            # Units beyond what sells go into stock, which still counts at the cheapest drill price.
            return sold * price + (units - sold) * self.cheapest() * 0.9

        base = plan["committed"]
        lengths = sorted({n for n in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, longest)
                          if 2 <= n <= longest})
        best = None
        for ticks in lengths:
            most = min(quantity, int(budget // (ticks * offer)))
            for units in sorted({max(1, most * k // 8) for k in range(1, 9)}) if most >= 1 else []:
                # New units are valued at the price they would sell at. (Counting the price
                # drop on the units already coming would stop short of the target on purpose
                # set below the profit-maximising price.)
                if self.p["cancel_trick"] and ticks >= 4 and self.tick + ticks + 4 <= self.game_end:
                    deliveries, paid = ticks - 2, ticks - 1.6
                else:
                    deliveries, paid = ticks - 1, ticks
                gain = deliveries * revenue(base + units) * units / (base + units) - paid * units * offer
                if gain > 0 and (best is None or gain / ticks > best[0]):
                    best = (gain / ticks, units, ticks)
        if best is None:
            return 0, 0
        _, units, ticks = best
        _, err = self.call(self.client.sign_contract, supplier["id"], store["id"], units, offer, ticks,
                           what=f"contract {units}/tick x{ticks} from {supplier['name']}")
        if err is not None:
            return 0, 0
        cost = units * offer * ticks
        self.cash -= cost
        self.last_duration[store["id"]] = ticks
        self.pending.append({"storeId": store["id"], "supplierId": supplier["id"], "quantityPerTick": units,
                             "status": "QUEUED", "endTick": self.tick + ticks, "durationTicks": ticks})
        self.record("contract", store=store["name"], units=units, offer=offer, ticks=ticks, cost=cost)
        self.log(f"tick {self.tick}: {store['name']} +{units}/tick at {offer} for {ticks} ticks ({cost})")
        return units, cost

    # ----------------------------------------------------------------- events

    def on_event(self, name, data):
        if name == "auction":
            self.on_auction(data)
        elif name == "tick":
            tick, phase = data.get("tick", 0), data.get("phase")
            self.note_balances(data.get("leaderboard"), phase)
            if phase == "PLAYING" and tick < self.tick:
                self.next_poll = 0.0          # a new game started under us
                return
            self.tick = tick
            if phase in ("PLAYING", "FINISHED") and phase != self.phase:
                self.set_phase(phase)
            if phase == "PLAYING":
                self.act_at = time.time() + 0.12
        elif name == "market":
            for s in data.get("stores") or []:
                self.market[s["storeId"]] = s
        elif name == "contracts":
            self.contracts = {c["contractId"]: c for c in data.get("contracts") or []}
            self.pending = []
        elif name == "zone-stats":
            stats = {}
            for z in data.get("zones") or []:
                stats[z.get("zoneName")] = [(s.get("storeId"), s.get("rating", 3.0), s.get("ownerTeam") or None)
                                            for s in z.get("stores") or []]
                self.zones[z.get("zoneName")] = z.get("population", self.zones.get(z.get("zoneName"), 0))
                for s in z.get("stores") or []:
                    store = self.stores.get(s.get("storeId"))
                    if store is not None:
                        store["rating"] = s.get("rating", 3.0)
                        store["owner"] = s.get("ownerTeam") or None
                        if not store["zones"] or z.get("zoneName") not in store["zones"]:
                            store["zones"] = (store["zones"] or []) + [z.get("zoneName")]
            self.zone_stats = stats

    def set_phase(self, phase):
        if phase == self.phase:
            return
        previous, self.phase = self.phase, phase
        self.next_poll = 0.0
        self.next_slow_poll = 0.0
        self.log(f"phase {previous} -> {phase}")
        if phase == "LOBBY" or (phase == "AUCTION" and previous in ("FINISHED", "PLAYING")):
            team, name = self.team, self.display_name
            self.reset()
            self.team, self.display_name = team, name
        if phase == "FINISHED":
            board, _ = self.call(self.client.leaderboard)
            rows = sorted(board or [], key=lambda x: -x.get("score", 0))
            place = next((i + 1 for i, x in enumerate(rows) if x.get("teamName") == self.team), None)
            mine = next((x for x in rows if x.get("teamName") == self.team), {})
            self.log(f"finished: score {mine.get('score')} place {place}/{len(rows)}")
            self.record("finished", score=mine.get("score"), place=place, teams=len(rows))

    def poll(self):
        """Periodic REST refresh: phase, ownership, balances. Events do the rest."""
        now = time.time()
        if now < self.next_poll:
            return
        interval = {"AUCTION": 0.4, "PLAYING": 3.0}.get(self.phase, 1.0)
        self.next_poll = now + interval
        if self.team is None or (self.phase in (None, "LOBBY") and now >= self.next_slow_poll):
            me, err = self.call(self.client.me)     # also marks the house as present in the lobby
            if me:
                self.team = me.get("teamName")
                self.cash = me.get("balance", 0)
                self.next_slow_poll = now + 5
            elif err is not None and err.status in (401,):
                raise SystemExit("the server rejected the API key")
        state, _ = self.call(self.client.game_state)
        if not state:
            return
        key = (state.get("gameName"), state.get("mapId"))
        phase, tick = state.get("phase"), state.get("tick", 0)
        new_game = self.game_key is not None and key != self.game_key
        rewound = tick < self.tick - 1 and phase != self.phase
        if self.phase is not None and (new_game or rewound):
            team, name = self.team, self.display_name
            self.reset()
            self.team, self.display_name = team, name
            if phase == "LOBBY" and phase == self.phase:
                me, _ = self.call(self.client.me)
                if me:
                    self.cash = me.get("balance", 0)
                if self.display_name:
                    self.call(self.client.set_display_name, self.display_name)
        self.game_key = key
        self.load_world(state)
        if phase != self.phase:
            self.set_phase(phase)
            self.game_key = key
            self.load_world(state)
            if phase == "LOBBY":
                me, _ = self.call(self.client.me)
                if me:
                    self.cash = me.get("balance", 0)
                if self.display_name:
                    self.call(self.client.set_display_name, self.display_name)
        if phase in ("AUCTION", "PLAYING"):
            self.tick = max(self.tick, tick)
        if phase == "AUCTION" or (phase == "PLAYING" and not self.started_trading):
            if not self.suppliers:
                self.refresh_suppliers()
            me, _ = self.call(self.client.me)
            if me:
                self.cash = me.get("balance", self.cash)
            if now >= self.next_slow_poll:
                self.next_slow_poll = now + 1.0
                board, _ = self.call(self.client.leaderboard)
                self.note_balances(board, phase)
        if phase == "PLAYING" and not self.started_trading:
            # Trading has just opened: sign the first contracts without waiting for a tick.
            self.started_trading = True
            self.trade_step()

    def run(self):
        stream = EventStream(self.client, lambda n, d: self.events.put((n, d)),
                             lambda text, ok: None if ok else self.log(text))
        stream.start()
        while True:
            try:
                name, data = self.events.get(timeout=0.03)
                self.on_event(name, data)
                while True:
                    name, data = self.events.get_nowait()
                    self.on_event(name, data)
            except queue.Empty:
                pass
            self.poll()
            if self.phase == "AUCTION":
                self.auction_step()
            elif self.phase == "PLAYING" and self.act_at and time.time() >= self.act_at and self.tick != self.acted_tick:
                self.act_at, self.acted_tick = None, self.tick
                self.started_trading = True
                started = time.time()
                self.trade_step()
                self.record("step", ms=round(1000 * (time.time() - started)))
            self.seen_live = self.seen_live or self.phase in ("LOBBY", "AUCTION", "PLAYING")
            if self.phase == "FINISHED" and self.exit_when_finished and self.seen_live:
                return


def main():
    ap = argparse.ArgumentParser(description="Spice Rush bot")
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--ticks", type=int, default=int(os.environ.get("SPICERUSH_TICKS") or 0) or None,
                    help="length of the game in ticks as announced (default: $SPICERUSH_TICKS, else 500 is assumed); "
                         "checked against the server's contract limit once trading starts")
    ap.add_argument("--name", help="display name to set in the lobby")
    ap.add_argument("--friends", default=os.environ.get("SPICERUSH_FRIENDS", ""), metavar="NAME,NAME",
                    help="house names of friendly bots, comma separated (default: $SPICERUSH_FRIENDS): never "
                         "outbid one that leads a round, unless this house has no outpost and is running out of rounds")
    ap.add_argument("--cancel-trick", choices=["on", "off"],
                    help="cancel each contract just before its last delivery, for the 80%% refund of a tick that "
                         "would deliver nothing (default: on; same as --set cancel_trick=1 or 0)")
    ap.add_argument("--log-dir", help="write one JSON line per outpost per tick here")
    ap.add_argument("--params", help="JSON file of strategy parameters (e.g. ../rl/tuned_params.json)")
    ap.add_argument("--policy", help="JSON file of a learned pricing policy (e.g. ../rl/pricing_policy.json)")
    ap.add_argument("--set", action="append", default=[], metavar="PARAM=VALUE", help="override a strategy parameter")
    ap.add_argument("--persona", help="play as one of the test opponents in opponents.py (not for the competition)")
    ap.add_argument("--seed", type=int, help="seed for the bot's random choices, for repeatable test games")
    ap.add_argument("--once", action="store_true", help="exit when the game finishes")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    params = {}
    if args.params:
        params = json.load(open(args.params))
        unknown = [k for k in params if k not in PARAMS]
        if unknown:
            sys.exit(f"unknown parameters in {args.params}: {', '.join(unknown)}")
    for item in args.set:
        key, _, value = item.partition("=")
        if key not in PARAMS:
            sys.exit(f"unknown parameter {key}; known: {', '.join(PARAMS)}")
        params[key] = float(value)
    if args.cancel_trick:
        params["cancel_trick"] = 1.0 if args.cancel_trick == "on" else 0.0
    if args.seed is not None:
        random.seed(args.seed)
    client = GameClient(args.server, args.api_key)
    if args.persona:
        from opponents import build
        bot = build(args.persona, client, params, args.ticks, args.name, args.log_dir, args.quiet)
    else:
        bot = Bot(client, params, args.ticks, args.name, args.log_dir, args.quiet)
    bot.exit_when_finished = args.once
    bot.set_friends(args.friends)
    if args.policy:
        from policy import Policy
        bot.policy = Policy.load(args.policy)
    try:
        bot.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
