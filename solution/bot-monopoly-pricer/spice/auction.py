"""Auction strategy of the Monopoly Pricer.

Principles (see README for the reasoning):
  * value every store from the map (population share x monopoly margin x game length),
    and pay a premium for the customers of a zone where no rival can sell: nobody can take
    them by pricing lower, so the monopoly price costs no rating there;
  * re-value the stores still to come after every round from who really bought what:
    a store that closed without an owner is no rival, a store a rival bought is a certain
    one, and a second store in a zone we already hold alone completes the monopoly;
  * track every rival's cash and store count, so we know the largest bid anyone can
    still place ("lock" price) and how scarce the remaining stores are;
  * learn the market price level from closed rounds and never pay more than
    (value - what we expect to gain by waiting for a later store);
  * bid late: the leader cannot raise its own bid and deadlines never extend, so the
    decisive bid goes in ~1.5 s before the deadline with two follow-up shots;
  * never finish without a store (DNQ ranks below every unclassified team).
"""
from __future__ import annotations

import logging
import math
import random
import re
import time

from .world import PRICE_MAX

log = logging.getLogger("spice.auction")


class Round:
    def __init__(self, rid, name):
        self.id = rid
        self.name = name
        self.store = None
        self.ends_ms = 0
        self.high = 0
        self.leader = None
        self.status = "OPEN"
        self.first_seen = time.monotonic()
        self.deadline = None       # local time
        self.shots = []            # local times of planned bids
        self.shot_idx = 0
        self.my_bids = 0
        self.my_last = 0
        self.gave_up = False
        self.refreshed = False
        self.limits = None
        self.limits_at = 0.0


class Auction:
    THETA = 0.6          # fraction of modelled store value we are willing to pay at most
    PREMIUM = 0.25       # extra worth of a customer in a zone no rival store sells to
    GAMMA = 0.85         # confidence in "a later store will be available at market price"
    FREE_CONF = 0.8      # confidence that a store nobody else can absorb will really be free

    def __init__(self, bot):
        self.bot = bot
        self.reset()

    def reset(self):
        self.rounds = {}
        self.closed_names = set()
        self.level = None           # market price for an average-value store
        self.level_samples = 0
        self.values = {}
        self.vmean = 1.0
        self.rival_balance = {}
        self.my_balance = None
        self.next_bid_at = 0.0      # cooldown gate (local time)
        self.won = set()            # store ids we believe we won
        self.last_refresh = 0.0
        self.active = False
        self.start_balance = None

    # ------------------------------------------------------------------ setup
    @property
    def settings(self):
        s = self.bot.world.settings or {}
        return {
            "cap": int(s.get("maxStoresPerTeam", 2)),
            "min": int(s.get("minBid", 1)),
            "max": int(s.get("maxBid", 1_000_000)),
            "cooldown": int(s.get("bidCooldownMs", 500)) / 1000.0,
            "dur": float(s.get("roundDurationSeconds", 10)),
            "start": int(s.get("startingBalance", 100000)),
        }

    def prepare(self):
        """Compute store values. Called when the auction starts (and after refreshes)."""
        w = self.bot.world
        if not w.stores:
            return
        st = self.settings
        n = max(1, w.team_count or 8)
        owned_fraction = min(1.0, n * st["cap"] / max(1, len(w.stores)))
        t_total = self.bot.assumed_ticks()
        dmax = max(3, min(40, int(t_total * w.p.contract_fraction)))
        cost = w.min_cost * w.unit_cost_factor(dmax)
        vals = {}
        for sid in w.stores:
            vals[sid] = self.monopoly_tick_profit(sid, owned_fraction, cost) * max(1.0, t_total - 3.0)
        self.values = vals
        pos = [v for v in vals.values() if v > 0]
        self.vmean = (sum(pos) / len(pos)) if pos else 1.0
        if self.start_balance is None:
            self.start_balance = st["start"]
        if self.level is None:
            self.level = min(0.5 * self.THETA * self.vmean, 0.30 * self.start_balance)
        self.active = True

    def rival_presence(self, store_id, owned_fraction):
        """How likely store_id ends up run by another house: 1 once a rival owns it, 0 when it is
        ours or its round closed without a winner, else the share of stores expected to be bought."""
        s = self.bot.world.stores.get(store_id)
        if s is None:
            return 0.0
        if s.owner is not None:
            return 0.0 if (s.owner == self.bot.team or store_id in self.won) else 1.0
        if store_id in self.won or s.name in self.closed_names:
            return 0.0
        return owned_fraction

    def monopoly_tick_profit(self, store_id, owned_fraction, cost):
        """Expected profit per tick of a store priced at the monopoly optimum (R + cost) / 2.

        Like World.store_tick_profit, with two differences. The other stores of each zone are
        counted from what the auction has shown so far (see rival_presence). And the customers
        of a zone are worth PREMIUM more in proportion to the chance that no rival store ends
        up selling there: in such a zone every customer is ours whatever our rating, and the
        server compares prices only where two or more stores sell."""
        w = self.bot.world
        st = w.stores[store_id]
        r = w.reservation
        pool = 0.0       # max demand per tick with equal ratings
        worth = 0.0      # the same, with the monopoly premium
        for zid in st.zones:
            z = w.zones[zid]
            sharing = 0.0    # other stores expected to split the zone's customers with this one
            alone = 1.0      # probability that none of them belongs to another house
            for x in z.store_ids:
                if x == store_id:
                    continue
                sx = w.stores.get(x)
                if sx is None:
                    continue
                mine = sx.owner == self.bot.team or x in self.won
                pr = self.rival_presence(x, owned_fraction)
                sharing += 1.0 if mine else pr
                alone *= 1.0 - pr
            zone_pool = z.population / (1.0 + sharing) * w.p.dpc
            pool += zone_pool
            worth += zone_pool * (1.0 + self.PREMIUM * alone)
        if pool <= 0 or r <= cost:
            return 0.0
        p_opt = (r + cost) / 2.0
        q = pool * (1 - p_opt / r)
        if st.shelf and q > st.shelf:
            q = float(st.shelf)
            p_opt = r * (1 - q / pool)
        return max(0.0, (p_opt - cost) * q) * (worth / pool)

    def rel(self, sid):
        return self.values.get(sid, self.vmean) / self.vmean if self.vmean > 0 else 1.0

    # ---------------------------------------------------------------- tracking
    def my_stores(self):
        me = self.bot.team
        owned = {s.id for s in self.bot.world.stores.values() if s.owner == me}
        return owned | self.won

    def refresh(self, force=False):
        """Refresh owners + balances (two cheap GETs)."""
        now = time.monotonic()
        if not force and now - self.last_refresh < 0.15:
            return
        self.last_refresh = now
        self.bot.refresh_state()
        res = self.bot.api.get("/leaderboard", timeout=2.5)
        if res.ok and isinstance(res.data, list):
            bal = {}
            for e in res.data:
                name = e.get("teamName")
                if name == self.bot.team:
                    self.my_balance = int(e.get("balance") or 0)
                elif name:
                    bal[name] = int(e.get("balance") or 0)
            self.rival_balance = bal
            self.bot.world.team_count = len(res.data)
        if self.my_balance is not None:
            self.bot.balance = self.my_balance

    def rivals(self):
        """[(team, balance, stores_owned)] for every rival."""
        counts = {}
        for s in self.bot.world.stores.values():
            if s.owner and s.owner != self.bot.team:
                counts[s.owner] = counts.get(s.owner, 0) + 1
        return [(t, b, counts.get(t, 0)) for t, b in self.rival_balance.items()]

    def future_stores(self):
        """Stores that have not been auctioned yet (excluding rounds open right now)."""
        open_names = {r.name for r in self.rounds.values() if r.status == "OPEN"}
        out = []
        for s in self.bot.world.stores.values():
            if s.owner is None and s.name not in self.closed_names and s.name not in open_names \
                    and s.id not in self.won:
                out.append(s)
        return out

    # ------------------------------------------------------------------ limits
    def compute_limits(self, rnd):
        """Return dict(W=max willingness, b=main bid, must=must-win flag) or None."""
        w = self.bot.world
        st = self.settings
        mine = self.my_stores()
        leading = [r for r in self.rounds.values()
                   if r.status == "OPEN" and r.leader == self.bot.team and r.id != rnd.id]
        need = st["cap"] - len(mine) - len(leading)
        if need <= 0:
            return None
        balance = self.my_balance if self.my_balance is not None else self.bot.balance
        if balance is None:
            balance = st["start"]
        balance -= sum(r.high for r in leading)
        sid = rnd.store.id if rnd.store else None
        v_i = self.values.get(sid, self.vmean)
        rel_i = v_i / self.vmean if self.vmean > 0 else 1.0
        future = self.future_stores()
        r_after = len(future)
        have_none = (len(mine) + len(leading)) == 0

        elig = [(b, c) for (_t, b, c) in self.rivals() if c < st["cap"] and b >= st["min"]]
        m1 = max((b for b, _c in elig), default=0)
        level = self.level or 0.0
        demand_slots = sum(st["cap"] - c for b, c in elig if b >= max(st["min"], 0.25 * level))

        def pred(s):
            if not elig:
                return float(st["min"])
            return max(float(st["min"]), min(level * self.rel(s.id), float(m1)))

        theta = self.THETA
        # Rivals can absorb at most `demand_slots` more stores. If more stores than that are
        # still to come, the surplus ones will find no rival bidder at all: assume rivals take
        # the most valuable ones and that the rest can be had for the minimum bid.
        ranked = sorted(future, key=lambda s: -self.values.get(s.id, self.vmean))
        surplus = []
        for idx, s in enumerate(ranked):
            v = theta * self.values.get(s.id, self.vmean)
            if idx < demand_slots:
                price = pred(s)
                surplus.append((v - price, price))
            else:
                price = float(st["min"])
                surplus.append((self.FREE_CONF * (v - price), price))
        # What waiting is worth. The stores rivals still want are contested: we cannot count on
        # getting the best of them at the market level (every patient bidder wants those same
        # stores), only on a typical one. Counting the best made the limit zero for nearly every
        # store, so the bot bought nothing until the DNQ protection paid ~80% of its cash for one.
        contested = sorted((g for g, _p in surplus[:demand_slots]), reverse=True)
        free = sorted((g for g, _p in surplus[demand_slots:]), reverse=True)
        kth = contested[len(contested) // 2] if contested else 0.0
        if len(free) >= need:
            kth = max(kth, free[need - 1])
        surplus.sort(reverse=True)
        kth = max(0.0, kth)
        avail = min(1.0, max(0.0, (r_after - need + 1) / float(need + 2)))
        w_value = theta * v_i - self.GAMMA * avail * kth

        # working capital we must keep to stock the stores after the auction
        wc_unit = self.working_capital(sid)
        wc_owned = sum(self.working_capital(x) for x in mine)
        spendable = balance - wc_owned - wc_unit
        min_reserve = min(wc_unit, max(60.0, 0.004 * self.start_balance))
        spend_all = balance - min_reserve

        w_budget = spendable
        if need >= 2 and r_after >= 1:
            others = [p for (_g, p) in surplus[:need - 1]]
            reserve2 = min(sum(others), spendable * (need - 1) / float(need))
            if have_none:
                denom = float(demand_slots + need)
                pressure = 0.0 if r_after >= denom else 1.0 - r_after / denom
                reserve2 *= (1.0 - pressure)
            w_budget = spendable - max(0.0, reserve2)

        W = min(w_budget, w_value)
        must = False
        if have_none:
            # DNQ protection: escalate towards "everything we have" as rounds run out
            if r_after == 0:
                esc, must = 1.0, True
            elif r_after <= 1:
                esc, must = 0.92, True
            elif r_after <= 2:
                esc = 0.8
            elif r_after <= 4:
                esc = 0.6
            elif r_after <= 7:
                esc = 0.4
            else:
                esc = 0.0
            # ... but only when rivals still need those remaining stores
            if esc > 0 and (demand_slots > r_after or r_after <= 1):
                W = max(W, spend_all * esc)
        # nobody can bid above the richest eligible rival's cash: bidding exactly that locks the round
        lock = max(st["min"], m1) if elig else st["min"]
        W = min(W, lock, st["max"], balance)
        W = int(math.floor(W))
        if W < st["min"]:
            return {"W": 0, "b": 0, "must": must, "lock": int(lock), "need": need, "r_after": r_after,
                    "v": v_i, "m1": m1, "level": level}
        if not elig:
            b = st["min"]
        else:
            b = min(W, max(st["min"], int(1.15 * level * rel_i) + 1))
            if must and r_after == 0:
                b = W
            if lock <= b:
                b = lock
        return {"W": W, "b": int(b), "must": must, "lock": int(lock), "need": need, "r_after": r_after,
                "v": v_i, "m1": m1, "level": level}

    def working_capital(self, sid):
        """Cash needed to stock a store for its first few ticks."""
        w = self.bot.world
        if sid is None or sid not in w.stores:
            return 0.03 * (self.start_balance or 100000)
        st = w.stores[sid]
        r = w.reservation
        c = w.min_cost * 1.15
        n = max(1, w.team_count or 8)
        frac = min(1.0, n * self.settings["cap"] / max(1, len(w.stores)))
        pool = 0.0
        for zid in st.zones:
            z = w.zones[zid]
            pool += z.population / (1.0 + max(0, len(z.store_ids) - 1) * frac) * w.p.dpc
        q = pool * max(0.0, 1 - ((r + c) / 2.0) / r) if r > 0 else 0.0
        if st.shelf:
            q = min(q, st.shelf)
        need = 3.3 * q * (w.min_cost + 1)
        # Never plan on less than 6% of the starting cash per store: the demand estimate above
        # is pessimistic when rivals leave their shelves empty, and a store that cannot afford
        # its first deliveries wastes the opening ticks.
        start = self.start_balance or 100000
        return max(100.0, 0.06 * start, min(need, 0.15 * start))

    # ------------------------------------------------------------------ events
    def on_event(self, ev):
        rid = ev.get("roundId")
        if rid is None:
            return
        name = ev.get("storeName")
        status = ev.get("status") or "OPEN"
        rnd = self.rounds.get(rid)
        is_new = rnd is None
        if is_new:
            rnd = Round(rid, name)
            rnd.store = self.bot.world.by_name.get(name)
            self.rounds[rid] = rnd
        prev_leader = rnd.leader
        rnd.ends_ms = int(ev.get("endsAtEpochMs") or rnd.ends_ms or 0)
        high = int(ev.get("currentHighBid") or 0)
        # never let a stale frame overwrite what the server already told us directly
        if high >= rnd.high or status == "CLOSED":
            rnd.high = high
            rnd.leader = ev.get("currentLeader")
        if rnd.store and ev.get("shelfCapacity"):
            rnd.store.shelf = int(ev["shelfCapacity"])
        if rnd.store and ev.get("zoneNames") and not rnd.store.zones:
            # the round itself names the store's zones (needed when /game/state does not)
            if self.bot.world.add_links(rnd.store.id, ev["zoneNames"]) and self.active:
                self.prepare()
        if status == "CLOSED":
            if rnd.status != "CLOSED":
                rnd.status = "CLOSED"
                self._on_closed(rnd, ev)
            return
        rnd.status = "OPEN"
        if is_new:
            self._on_open(rnd)
        elif prev_leader == self.bot.team and rnd.leader != self.bot.team:
            log.info("round %s (%s): outbid by %s at %d", rnd.id, rnd.name, rnd.leader, rnd.high)
            rnd.limits = None

    def _on_open(self, rnd):
        if not self.active:
            self.prepare()
        st = self.settings
        if rnd.store is None:
            self.bot.refresh_state(reload_world=True)
            rnd.store = self.bot.world.by_name.get(rnd.name)
            self.prepare()
        self.refresh(force=True)
        self.prepare()
        # deadline in local time: conservative combination of both estimates
        d1 = self.bot.clock.local_deadline(rnd.ends_ms) if rnd.ends_ms else None
        d2 = rnd.first_seen + st["dur"]
        if d1 is None:
            deadline = d2 - 0.30
        else:
            deadline = min(d1, d2)
        rnd.deadline = deadline
        margin = self.bot.cfg.snipe_margin + 2.0 * self.bot.api.rtt
        gap = st["cooldown"] + 0.08
        now = time.monotonic()
        shots = [deadline - margin - 2 * gap, deadline - margin - gap, deadline - margin]
        rnd.shots = [t for t in shots if t > now + 0.01]
        if not rnd.shots:
            rnd.shots = [now + 0.01]
        lim = self.compute_limits(rnd)
        rnd.limits, rnd.limits_at = lim, now
        if lim is None:
            log.info("round %s OPEN %s: store cap reached, not bidding", rnd.id, rnd.name)
            return
        log.info("round %s OPEN %s (value %.0f, rel %.2f) high=%d leader=%s | W=%d b=%d lock=%d need=%d "
                 "after=%d level=%.0f%s | %.1fs left",
                 rnd.id, rnd.name, lim.get("v", 0), self.rel(rnd.store.id) if rnd.store else 1.0,
                 rnd.high, rnd.leader, lim["W"], lim["b"], lim["lock"], lim["need"], lim["r_after"],
                 lim.get("level", 0), " MUST-WIN" if lim["must"] else "", deadline - now)
        # An uncontested or lockable round is settled immediately.
        if lim["W"] > 0 and (lim["must"] or lim["b"] >= lim["lock"]):
            rnd.shots.insert(0, now)

    def _on_closed(self, rnd, ev):
        self.closed_names.add(rnd.name)
        outcome = ev.get("winOutcome")
        me = self.bot.team
        rel = self.rel(rnd.store.id) if rnd.store else 1.0
        price = rnd.high
        if outcome in ("HIGH_BIDDER", "FALLBACK") and price > 0 and rel > 0:
            sample = (price if outcome == "HIGH_BIDDER" else 0.8 * price) / rel
            if self.level_samples == 0:
                self.level = 0.3 * (self.level or sample) + 0.7 * sample
            else:
                self.level = 0.5 * self.level + 0.5 * sample
            self.level_samples += 1
        elif outcome == "NO_BIDS" and self.level:
            self.level *= 0.7
        if rnd.leader == me and outcome == "HIGH_BIDDER":
            log.info("round %s CLOSED %s: WON for %d", rnd.id, rnd.name, price)
            if rnd.store:
                self.won.add(rnd.store.id)
                rnd.store.owner = me
                self.bot.on_store_won(rnd.store)
            if self.my_balance is not None:
                self.my_balance -= price
        else:
            log.info("round %s CLOSED %s: %s leader=%s price=%d (level now %.0f)",
                     rnd.id, rnd.name, outcome, rnd.leader, price, self.level or 0)
        self.bot.after_round_closed()

    # ------------------------------------------------------------------ timing
    def next_wakeup(self):
        t = None
        for r in self.rounds.values():
            if r.status != "OPEN" or r.gave_up:
                continue
            while r.shot_idx < len(r.shots) and r.deadline is not None and r.shots[r.shot_idx] > r.deadline:
                r.shot_idx += 1
            if r.shot_idx < len(r.shots):
                ts = max(r.shots[r.shot_idx], self.next_bid_at)
                t = ts if t is None else min(t, ts)
        return t

    def on_timer(self, now):
        due = [r for r in self.rounds.values()
               if r.status == "OPEN" and not r.gave_up and r.shot_idx < len(r.shots)
               and r.shots[r.shot_idx] <= now + 0.002]
        if not due or now < self.next_bid_at - 0.002:
            return
        # pick the most valuable actionable round (matters only for parallel batches)
        best, best_gain, best_amt = None, None, 0
        for r in due:
            amt = self._amount(r)
            if amt is None:
                continue
            gain = self.THETA * self.values.get(r.store.id if r.store else None, self.vmean) - amt
            if best is None or gain > best_gain:
                best, best_gain, best_amt = r, gain, amt
        for r in due:
            if r is not best:
                r.shot_idx += 1  # this shot window passed for the others (or nothing to do)
        if best is None:
            return
        best.shot_idx += 1
        self._bid(best, best_amt)

    def _amount(self, rnd):
        """Decide the bid for the current shot, or None to skip."""
        st = self.settings
        if rnd.leader == self.bot.team:
            return None
        shot = rnd.shot_idx
        # refresh rival cash/owners once per round shortly before the first real shot
        if not rnd.refreshed and rnd.deadline and time.monotonic() > rnd.deadline - 4.0:
            rnd.refreshed = True
            self.refresh(force=True)
            rnd.limits = None
        lim = rnd.limits
        if lim is None:
            lim = self.compute_limits(rnd)
            rnd.limits = lim
        if lim is None:
            rnd.gave_up = True
            return None
        if lim["W"] <= 0:
            return None
        inc = max(1, int(math.ceil(rnd.high * 0.004))) + random.randint(0, 2)
        floor_bid = max(st["min"], rnd.high + inc) if rnd.high > 0 else st["min"]
        if rnd.high + 1 > lim["W"]:
            if rnd.my_bids == 0 or shot >= len(rnd.shots) - 1:
                log.info("round %s (%s): price %d is above our limit %d - passing",
                         rnd.id, rnd.name, rnd.high, lim["W"])
            return None
        floor_bid = min(floor_bid, lim["W"])
        if floor_bid <= rnd.high:
            return None
        b, W = lim["b"], lim["W"]
        last = shot >= len(rnd.shots) - 1
        # Escalate relative to the competition actually revealed: a +1 bidder is beaten
        # cheaply, a hidden last-second sniper needs a real premium over the visible price.
        ref = max(b, rnd.high)
        if lim["must"]:
            target = W if (last or lim["r_after"] == 0) else max(b, int(b + 0.6 * (W - b)))
        elif rnd.my_bids == 0 and not last:
            target = b
        elif last:
            target = int(math.ceil(ref * 2.2)) if rnd.high > 0 else b
        else:
            target = int(math.ceil(ref * 1.4)) if rnd.high > 0 else b
        amount = max(floor_bid, target)
        amount = min(amount, W, lim["lock"]) if lim["lock"] >= floor_bid else min(amount, W)
        amount = max(amount, floor_bid)
        if amount > W or amount <= rnd.high:
            return None
        return int(amount)

    def _bid(self, rnd, amount):
        st = self.settings
        t0 = time.monotonic()
        res = self.bot.api.post("/auction/bid", {"roundId": rnd.id, "amount": int(amount)},
                                timeout=2.0, retries=0)
        self.next_bid_at = t0 + st["cooldown"] + 0.03
        rnd.my_bids += 1
        left = (rnd.deadline - t0) if rnd.deadline else 0
        if res.ok:
            rnd.my_last = amount
            rnd.high = amount
            rnd.leader = self.bot.team
            log.info("round %s (%s): bid %d accepted (%.2fs before deadline)", rnd.id, rnd.name, amount, left)
            return
        code, msg = res.code, res.error
        log.info("round %s (%s): bid %d rejected: %s %s %s", rnd.id, rnd.name, amount, res.status, code, msg)
        if res.status == 429:
            ra = None
            if isinstance(res.data, dict):
                ra = res.data.get("retryAfterMs")
            wait = (float(ra) / 1000.0) if ra else st["cooldown"]
            self.next_bid_at = time.monotonic() + wait + 0.02
            rnd.shot_idx = max(0, rnd.shot_idx - 1)  # the shot was not admitted: try again
            rnd.shots[rnd.shot_idx] = self.next_bid_at
            rnd.my_bids -= 1
            return
        if code == "BID_TOO_LOW":
            m = re.search(r"high bid of (\d+)", msg or "")
            if m:
                rnd.high = max(rnd.high, int(m.group(1)))
                if rnd.leader == self.bot.team:
                    rnd.leader = None
            # squeeze in one more attempt if the cooldown still fits before the deadline
            if rnd.deadline and self.next_bid_at < rnd.deadline - 0.12 and rnd.shot_idx >= len(rnd.shots):
                rnd.shots.append(self.next_bid_at)
        elif code == "ALREADY_LEADING":
            rnd.leader = self.bot.team
        elif code == "STORE_LIMIT_REACHED":
            rnd.gave_up = True
            self.refresh(force=True)
        elif code == "INSUFFICIENT_FUNDS":
            self.refresh(force=True)
            rnd.limits = None
            if rnd.deadline and self.next_bid_at < rnd.deadline - 0.12:
                rnd.shots.append(self.next_bid_at)
        elif code in ("ROUND_EXPIRED", "ROUND_CLOSED", "NO_OPEN_ROUND", "WRONG_ROUND", "WRONG_PHASE"):
            rnd.gave_up = True
        elif code == "GAME_RESET":
            rnd.gave_up = True
            self.bot.refresh_state(reload_world=True)

    def note_outbid(self, rnd):
        """Called when an event shows we lost the lead: in must-win mode answer at once."""
        lim = rnd.limits or self.compute_limits(rnd)
        rnd.limits = lim
        if not lim or lim["W"] <= rnd.high:
            return
        now = time.monotonic()
        if lim["must"] and rnd.deadline and now < rnd.deadline - 0.15:
            rnd.shots.insert(rnd.shot_idx, max(now, self.next_bid_at))
