"""PLAYING-phase logic of the Monopoly Pricer: supply contracts, pricing, online estimation.

Per tick (after the server broadcast for tick t):
  1. account for what was sold (inventory + deliveries - inventory) and learn demand params;
  2. infer the rivals' sales-weighted price from our own rating change (logged only);
  3. cancel contracts one tick before they end (refund of 2 ticks at 80% beats the last
     delivery) and rescue QUEUED contracts before they expire worthless;
  4. order supply for tick t+2 (contracts signed now activate at t+1, deliver from t+2);
  5. set the price for tick t+1 as a monopolist would: exact integer search maximising
         revenue + value of carried stock + (value of the fulfilment rating change),
     never letting willing demand exceed the stock on the shelf (no stock-out penalty).
     Rivals' prices play no part: the bot never discounts to win rating from them.
"""
from __future__ import annotations

import logging
import math
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .world import PRICE_MAX, jround

log = logging.getLogger("spice.trader")


class Contract:
    __slots__ = ("id", "supplier_id", "store_id", "qty", "price", "duration", "start", "end", "status",
                 "keep_last")

    def __init__(self, d):
        self.id = d["contractId"]
        self.supplier_id = d["supplierId"]
        self.store_id = d["storeId"]
        self.qty = int(d["quantityPerTick"])
        self.price = int(d["offeredPrice"])
        self.duration = int(d["durationTicks"])
        self.start = d.get("startTick")
        self.end = int(d["endTick"])
        self.status = d.get("status")
        self.keep_last = False

    @property
    def submitted(self):
        return self.end - self.duration


class StoreCtl:
    """Per-store controller state."""

    def __init__(self, sid):
        self.id = sid
        self.inv = 0
        self.rating = None
        self.price = None           # last price confirmed by the server
        self.pred = None            # prediction made at the previous decision
        self.po = None              # rivals' sales-weighted price estimate
        self.surplus_ticks = 0
        self.orders = 0             # contracts successfully signed for this store
        self.last_sold = None
        self.cost_ema = None        # average acquisition cost per unit


class Trader:
    BUFFER = 0.12          # extra stock (fraction of expected sales) targeted on the shelf
    QUEUE_PREMIUM = 2      # premium offered when we must queue at a full supplier
    RATING_DISCOUNT = 0.6  # confidence in the long-run value of a rating point

    def __init__(self, bot):
        self.bot = bot
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="io")
        self.reset()

    def reset(self):
        self.ctl = {}
        self.contracts = {}
        self.contracts_tick = -1
        self.market_tick = -1
        self.zone_tick = -1
        self.ratings = {}
        self.prev_ratings = {}
        self.owners = {}
        self.cash = None
        self.revenue = None
        self.prev_revenue = None
        self.last_decided = None
        self.pending = {}            # supplier_id -> qty signed this tick (not yet visible)
        self.avoid = {}              # supplier_id -> tick until which we avoid it
        self.sup_used = {}           # supplier_id -> usedCapacity at the previous decision
        self.sup_vol = {}            # supplier_id -> EMA of |change in usedCapacity| per tick
        self.obs = []                # demand observations (price, sold, customers, pools)
        self.dpc_checked = 0
        self.probe_done = False
        self.t_end_guess = None
        self.selling = {}            # rival store id -> bool (appears to be selling)
        self.has_queue_bid_for = set()
        self.has_queue_bid = False
        self.score = None
        self.rank = None

    # ------------------------------------------------------------------ events
    def my_store_ids(self):
        me = self.bot.team
        return sorted(s.id for s in self.bot.world.stores.values() if s.owner == me)

    def controller(self, sid):
        c = self.ctl.get(sid)
        if c is None:
            c = StoreCtl(sid)
            self.ctl[sid] = c
        return c

    def on_tick(self, ev):
        me = self.bot.team
        for i, e in enumerate(ev.get("leaderboard") or []):
            if e.get("teamName") == me:
                self.cash = int(e.get("balance") or 0)
                self.prev_revenue, self.revenue = self.revenue, int(e.get("totalRevenue") or 0)
                self.score = int(e.get("score") or 0)
                self.rank = i + 1
                self.bot.balance = self.cash

    def on_zone_stats(self, ev, tick):
        w = self.bot.world
        new = {}
        for z in ev.get("zones") or []:
            for s in z.get("stores") or []:
                sid = s.get("storeId")
                new[sid] = float(s.get("rating") or 0.0)
                st = w.stores.get(sid)
                if st is not None:
                    st.owner = s.get("ownerTeam")
                    st.rating = new[sid]
        if tick != self.zone_tick:
            self.prev_ratings = self.ratings
        self.ratings = new
        self.zone_tick = tick

    def on_market(self, ev, tick):
        w = self.bot.world
        for s in ev.get("stores") or []:
            sid = s.get("storeId")
            c = self.controller(sid)
            c.inv = int(s.get("usedShelfSpace") or 0)
            c.rating = float(s.get("rating") or 0.0)
            st = w.stores.get(sid)
            if st is not None:
                st.shelf = int(s.get("shelfCapacity") or st.shelf)
                st.rating = c.rating
                st.owner = self.bot.team
        self.market_tick = tick

    def on_contracts(self, ev, tick):
        live = {}
        for d in ev.get("contracts") or []:
            try:
                c = Contract(d)
            except (KeyError, TypeError, ValueError):
                continue
            old = self.contracts.get(c.id)
            if old is not None:
                c.keep_last = old.keep_last
            live[c.id] = c
        self.contracts = live
        self.contracts_tick = tick

    # ------------------------------------------------------------- parameters
    def horizon_end(self, t):
        """Best estimate of the final tick T (may be None)."""
        p = self.bot.world.p
        T = p.playing_ticks
        if T is None and p.max_duration:
            T = int(round(p.max_duration / p.contract_fraction)) if p.contract_fraction > 0 else None
        if T is None:
            T = self.bot.assumed_ticks()
        if t >= T and not p.playing_ticks_exact:
            # the game outlived our estimate: assume it ends "soon" and keep rolling
            T = t + 4
        return T

    def max_duration(self, t):
        p = self.bot.world.p
        if p.max_duration:
            return p.max_duration
        return max(1, int(self.bot.assumed_ticks() * p.contract_fraction))

    def probe_duration(self, sid):
        """Ask the server for the contract duration cap without spending anything:
        an over-long duration is rejected with a message naming the limit."""
        w = self.bot.world
        if self.probe_done or not w.suppliers:
            return
        sup = min(w.suppliers.values(), key=lambda s: s.price)
        res = self.bot.api.post("/contracts", {"supplierId": sup.id, "storeId": sid, "quantityPerTick": 1,
                                               "offeredPrice": sup.price, "durationTicks": 2_000_000_000},
                                timeout=3.0)
        m = re.search(r"limit of (\d+) ticks", res.error or "")
        if res.status == 400 and m:
            self.note_max_duration(int(m.group(1)))
        elif res.ok:
            log.error("duration probe unexpectedly accepted - cancelling everything queued")
        elif res.status in (0, 429):
            return
        self.probe_done = True

    def note_max_duration(self, n):
        p = self.bot.world.p
        if p.max_duration != n:
            p.max_duration = n
            self.probe_done = True
            if not p.playing_ticks_exact and p.contract_fraction > 0:
                est = int(round(n / p.contract_fraction))
                known = p.playing_ticks
                # keep an announced/learned T when it is consistent with the probed cap
                if known is None or int(known * p.contract_fraction) != n:
                    p.playing_ticks = est
            log.info("contract duration cap = %d ticks -> game length ~ %s ticks", n, p.playing_ticks)

    # ----------------------------------------------------------------- demand
    def rival_customers(self, sid):
        """Per zone of my store: customers going to rival stores that appear to be selling."""
        w = self.bot.world
        st = w.stores[sid]
        out = []
        for zid in st.zones:
            z = w.zones[zid]
            total = 0.0
            for x in z.store_ids:
                sx = w.stores.get(x)
                if sx is not None and (sx.owner is not None or x == sid):
                    total += sx.rating
            c = 0
            if total > 0:
                for x in z.store_ids:
                    sx = w.stores.get(x)
                    if x == sid or sx is None or sx.owner is None:
                        continue
                    if self.selling.get(x, True):
                        c += jround(z.population * sx.rating / total)
            out.append(c)
        return out

    def rating_gradient(self, sid, margin):
        """d(profit per tick)/d(rating) for my store."""
        w = self.bot.world
        st = w.stores[sid]
        g = 0.0
        for zid in st.zones:
            z = w.zones[zid]
            total = sum(w.stores[x].rating for x in z.store_ids
                        if x in w.stores and (w.stores[x].owner is not None or x == sid))
            if total <= 0:
                continue
            g += z.population * w.p.dpc * margin * (total - st.rating) / (total * total)
        return g

    def price_search(self, sid, stock, next_delivery, pools, rivals_c, po, lam, c_salv, p_floor,
                     unconstrained=False):
        """Integer price maximising profit + rating value. Returns (price, sold, willing_total)."""
        w = self.bot.world
        P = w.p
        st = w.stores[sid]
        R = w.reservation
        p_hi = int(math.ceil(R)) + 1
        p_lo = max(1, min(int(p_floor), p_hi))
        rating = st.rating
        qo = []
        for c in rivals_c:
            qo.append(P.dpc * c * max(0.0, 1.0 - (po or 0.0) / R) if (po is not None and R > 0) else 0.0)
        best = None
        for p in range(p_lo, p_hi + 1):
            will = w.willing(pools, p)
            wt = sum(will)
            if unconstrained:
                sold_z, sold = will, wt
                carry_value = -c_salv * sold
            else:
                sold = min(wt, stock)
                sold_z = will if sold == wt else w.allocate(stock, will)
                left = stock - sold
                overflow = max(0, left + next_delivery - st.shelf)
                carry_value = c_salv * (left - overflow)
            dr = w.fulfil_delta(wt, sold)
            if sold > 0 and po is not None:
                a = 0.0
                for i, sz in enumerate(sold_z):
                    if sz <= 0 or qo[i] <= 0:
                        continue
                    denom = qo[i] * po + p * sz
                    if denom > 0:
                        a += (sz / sold) * qo[i] * (po - p) / denom
                dr += P.rating_scale * a
            dr = min(P.max_rating, max(P.min_rating, rating + dr)) - rating
            j = p * sold + carry_value + lam * dr
            if best is None or j > best[0] + 1e-9 or (abs(j - best[0]) <= 1e-9 and p > best[1]):
                best = (j, p, sold, wt)
        return best[1], best[2], best[3]

    # --------------------------------------------------------------- learning
    def learn(self, t):
        """Compare the previous prediction with what happened during tick t."""
        w = self.bot.world
        P = w.p
        fresh = (self.market_tick == t)
        total_rev = 0
        reliable = fresh
        results = []
        for sid, c in self.ctl.items():
            pr = c.pred
            c.pred = None
            if pr is None or pr["tick"] != t - 1 or not fresh:
                reliable = False
                continue
            sold = pr["stock"] - c.inv
            if sold < 0 or sold > pr["stock"]:
                reliable = False
                continue
            c.last_sold = sold
            total_rev += sold * (pr["price"] if pr["price"] < PRICE_MAX else 0)
            results.append((sid, c, pr, sold))
        if self.revenue is not None and self.prev_revenue is not None and reliable:
            if self.revenue - self.prev_revenue != total_rev:
                reliable = False
                log.debug("t=%d revenue check failed: observed %d, predicted %d", t,
                          self.revenue - self.prev_revenue, total_rev)
        if not reliable:
            return
        for sid, c, pr, sold in results:
            # demand observation (only when stock did not limit sales)
            if pr["price"] < PRICE_MAX and pr["cust"] > 0:
                censored = sold >= pr["stock"] and pr["willing"] >= pr["stock"]
                self.obs.append({"p": pr["price"], "sold": sold, "cust": pr["cust"],
                                 "pred": pr["willing"], "censored": censored, "stock": pr["stock"]})
            # rivals' price from my own rating change
            prev_r, now_r = pr["rating"], c.rating
            if now_r is None or prev_r is None:
                continue
            clamped = now_r <= P.min_rating + 1e-9 or now_r >= P.max_rating - 1e-9
            if sold > 0 and not clamped and P.rating_scale > 0:
                will = pr["will_z"]
                sold_z = will if sold == sum(will) else w.allocate(pr["stock"], will)
                a_obs = ((now_r - prev_r) - w.fulfil_delta(sum(will), sold)) / P.rating_scale
                est = self.estimate_po(pr["price"], sold_z, pr["rivals_c"], a_obs)
                if est is not None:
                    c.po = est if c.po is None else 0.5 * c.po + 0.5 * est
        self.update_demand_params()

    def estimate_po(self, price, sold_z, rivals_c, a_obs):
        """Find the rivals' average price Po that reproduces my observed price adjustment."""
        w = self.bot.world
        P = w.p
        R = w.reservation
        sold = sum(sold_z)
        if sold <= 0 or not any(c > 0 for c in rivals_c):
            return None
        if abs(a_obs) < 1e-7:
            return float(price)
        best = None
        steps = int(R * 4)
        for i in range(1, steps):
            po = i * 0.25
            a = 0.0
            for sz, c in zip(sold_z, rivals_c):
                if sz <= 0 or c <= 0:
                    continue
                q = P.dpc * c * max(0.0, 1.0 - po / R)
                denom = q * po + price * sz
                if q > 0 and denom > 0:
                    a += (sz / sold) * q * (po - price) / denom
            err = abs(a - a_obs)
            key = (round(err, 4), abs(po - price))
            if best is None or key < best[0]:
                best = (key, po)
        return best[1] if best else None

    def update_demand_params(self):
        """Re-fit demandPerCustomer (and the reservation price when prices varied enough)."""
        w = self.bot.world
        P = w.p
        if self.bot.cfg.lock_params:
            return
        recent = self.obs[-40:]
        free = [o for o in recent if not o["censored"] and o["pred"] > 0]
        cens = [o for o in recent[-3:] if o["censored"]]
        if len(self.obs) == self.dpc_checked:
            return
        self.dpc_checked = len(self.obs)
        if len(free) >= 2:
            pred = sum(o["pred"] for o in free[-6:])
            sold = sum(o["sold"] for o in free[-6:])
            # the server rounds per zone: tolerate +-1 unit per observation and zone
            tol = max(3.0, 0.02 * pred)
            prices = sorted(set(o["p"] for o in free))
            if abs(sold - pred) > tol:
                if len(prices) >= 3 and prices[-1] - prices[0] >= 6 and len(free) >= 5:
                    xs = [o["p"] for o in free]
                    ys = [o["sold"] / o["cust"] for o in free]
                    n = len(xs)
                    mx, my = sum(xs) / n, sum(ys) / n
                    sxx = sum((x - mx) ** 2 for x in xs)
                    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                    if sxx > 0 and sxy < 0:
                        beta = -sxy / sxx
                        alpha = my + beta * mx
                        r_new = alpha / beta
                        k_new = r_new / w.wholesale_avg
                        if 1.2 <= k_new <= 12 and 0.2 <= alpha <= 20:
                            log.info("demand re-fit: dpc %.3f -> %.3f, k %.2f -> %.2f", P.dpc, alpha, P.k, k_new)
                            P.dpc, P.k = alpha, k_new
                            self.obs = self.obs[-3:]
                            return
                ratio = sold / float(pred)
                if 0.2 <= ratio <= 5:
                    log.info("demand re-fit: dpc %.3f -> %.3f (sold %d vs predicted %d)",
                             P.dpc, P.dpc * ratio, sold, pred)
                    P.dpc *= ratio
                    self.obs = []
        elif len(cens) >= 2 and not free:
            # every recent tick sold out although we expected slack: demand is higher than modelled
            log.info("demand looks higher than modelled: dpc %.3f -> %.3f", P.dpc, P.dpc * 1.15)
            P.dpc *= 1.15
            self.obs = []

    def update_selling_flags(self):
        """A rival whose rating fell by exactly the full stock-out penalty sold nothing."""
        P = self.bot.world.p
        full_penalty = -P.fulfil_target * P.stockout_penalty
        me = self.bot.team
        for sid, r in self.ratings.items():
            st = self.bot.world.stores.get(sid)
            if st is None or st.owner is None or st.owner == me:
                continue
            prev = self.prev_ratings.get(sid)
            if prev is None:
                continue
            d = r - prev
            at_floor = r <= P.min_rating + 1e-9
            if abs(d - full_penalty) < 1e-7 or d == 0.0 and not at_floor:
                self.selling[sid] = False
            elif not at_floor or d != 0.0:
                self.selling[sid] = True

    # ---------------------------------------------------------------- decision
    def decide(self, t):
        """Run all actions for the interval after tick t."""
        if self.last_decided is not None and t <= self.last_decided:
            return
        bot = self.bot
        w = bot.world
        P = w.p
        t0 = time.monotonic()
        stores = self.my_store_ids()
        self.last_decided = t
        if not stores:
            return
        fut_sup = self.pool.submit(bot.api.get, "/suppliers", timeout=2.5)
        if self.cash is None:
            bot.refresh_me()
            self.cash = bot.balance or 0
        if not self.probe_done:
            self.probe_duration(stores[0])
        self.update_selling_flags()
        self.learn(t)
        res = fut_sup.result()
        if res.ok:
            w.load_suppliers(res.data)
            for sp in w.suppliers.values():
                prev = self.sup_used.get(sp.id)
                if prev is not None:
                    self.sup_vol[sp.id] = 0.7 * self.sup_vol.get(sp.id, 0.0) + 0.3 * abs(sp.used - prev)
                self.sup_used[sp.id] = sp.used
        if not w.suppliers:
            log.warning("no supplier data yet")
            return
        self.pending = {}
        T = self.horizon_end(t)
        dmax = self.max_duration(t)
        R = w.reservation
        cmin = w.min_cost
        d_typ = max(3, min(dmax, bot.cfg.pref_duration, max(3, T + 1 - t)))
        c_unit = cmin * w.unit_cost_factor(d_typ)
        m_star = w.best_margin(c_unit)
        horizon = max(0, T - t - 2)

        plans = []
        cancels = []
        self.has_queue_bid_for = set()
        self.has_queue_bid = False
        for sid in stores:
            st = w.stores[sid]
            c = self.controller(sid)
            if c.rating is not None:
                st.rating = c.rating
            mine = [k for k in self.contracts.values() if k.store_id == sid]
            pools = w.pools(sid)
            rivals_c = self.rival_customers(sid)
            cust = sum(x[1] for x in pools)
            # Monopoly pricing: the price is chosen as if no rival sold in our zones, so the
            # price-comparison part of the rating is left out of the search (po=None). With
            # ample stock that gives the integer price nearest (R + cost) / 2; with less stock
            # the price rises until the shelf covers everyone willing to buy.
            po = None
            cost_i = max(c_unit, c.cost_ema) if c.cost_ema else c_unit
            lam = self.RATING_DISCOUNT * horizon * self.rating_gradient(sid, w.best_margin(cost_i))
            p_floor = int(math.floor(cost_i)) + 1
            # --- what the store would sell with ample stock (planning target)
            p_hat, q_hat, _ = self.price_search(sid, 0, 0, pools, rivals_c, po, lam, cost_i, p_floor,
                                                unconstrained=True)
            # --- contracts ending next tick: cancel now (refund 2 ticks at 80%) unless we need the goods
            keep = []
            for k in mine:
                if k.status == "QUEUED":
                    sup = w.suppliers.get(k.supplier_id)
                    stuck = sup is not None and k.submitted < t and sup.free < k.qty
                    if sup is not None and k.price >= sup.price + self.QUEUE_PREMIUM and k.end > t + 2:
                        stuck = False          # deliberate queue bid: keep our place in line
                        self.has_queue_bid_for.add(sid)
                    if k.end <= t + 2 or stuck:
                        cancels.append((k, "queued-stuck" if stuck else "queued-expiring"))
                        if stuck:
                            self.avoid[k.supplier_id] = t + 3
                        continue
                keep.append(k)
            active = [k for k in keep if k.status == "ACTIVE"]
            ending = [k for k in active if k.end - 1 == t]
            staying = [k for k in active if k.end - 1 > t]
            d1_stay = sum(k.qty for k in staying)
            stock_wo = c.inv + min(d1_stay, max(0, st.shelf - c.inv))
            for k in sorted(ending, key=lambda x: -x.qty):
                if T <= t:  # game over after this tick anyway
                    continue
                if stock_wo >= 0.9 * q_hat or t + 1 > T:
                    cancels.append((k, "pre-expiry"))
                else:
                    k.keep_last = True
                    d1_stay += k.qty
                    stock_wo = c.inv + min(d1_stay, max(0, st.shelf - c.inv))
            d1 = d1_stay
            delivered1 = min(d1, max(0, st.shelf - c.inv))
            stock1 = c.inv + delivered1
            # deliveries already secured for tick t+2
            d2 = 0
            for k in keep:
                if any(k is x[0] for x in cancels):
                    continue
                last_delivery = k.end if k.keep_last else k.end - 1
                if k.status == "ACTIVE" and last_delivery >= t + 2:
                    d2 += k.qty
                elif k.status == "QUEUED" and last_delivery >= t + 2:
                    sup = w.suppliers.get(k.supplier_id)
                    if sup is not None and sup.free >= k.qty:
                        d2 += k.qty
            plans.append({"sid": sid, "st": st, "c": c, "pools": pools, "rivals_c": rivals_c, "cust": cust,
                          "po": po, "lam": lam, "p_floor": p_floor, "p_hat": p_hat, "q_hat": q_hat,
                          "cost": cost_i,
                          "stock1": stock1, "d2": d2, "keep": keep})

        # ---- 1. cancellations (refunds arrive before we sign new contracts)
        self.run_cancels(cancels, t)

        # ---- 2. price for tick t+1 and the resulting stock position
        for pl in plans:
            salvage = pl["cost"] if (T - t) > 2 else float(cmin)
            st, c = pl["st"], pl["c"]
            if pl["stock1"] <= 0:
                price, sold1, will_t = PRICE_MAX, 0, 0
                will_z = [0] * len(pl["pools"])
            else:
                price, sold1, will_t = self.price_search(pl["sid"], pl["stock1"], pl["d2"], pl["pools"],
                                                         pl["rivals_c"], pl["po"], pl["lam"], salvage,
                                                         pl["p_floor"] if (T - t) > 1 else 1)
                # never fall below cost just to chase rating unless stock would be wasted
                will_z = w.willing(pl["pools"], price)
            pl["price"], pl["sold1"], pl["will_z"] = price, sold1, will_z
            pl["inv1"] = pl["stock1"] - sold1

        # ---- 3. supply for tick t+2
        orders = []
        if t + 2 <= T:
            for pl in plans:
                st, c = pl["st"], pl["c"]
                q_hat = pl["q_hat"]
                target = min(st.shelf, int(math.ceil(q_hat * (1.0 + self.BUFFER))) + 2)
                have = pl["inv1"] + min(pl["d2"], max(0, st.shelf - pl["inv1"]))
                need = target - have
                room = st.shelf - pl["inv1"] - pl["d2"]
                need = min(need, room)
                if need >= max(2, int(0.04 * q_hat)) and q_hat > 0:
                    orders.append((pl, int(need)))
                # persistent oversupply: trim the flow instead of discounting forever
                if pl["d2"] > 1.3 * q_hat + 5 and pl["inv1"] > 0.5 * q_hat:
                    c.surplus_ticks += 1
                else:
                    c.surplus_ticks = 0
                if c.surplus_ticks >= 3:
                    self.trim(pl, t)
                    c.surplus_ticks = 0
        self.place_orders(orders, t, T, dmax)

        # ---- 4. prices
        self.apply_prices(plans, t)

        # ---- 5. remember predictions for learning at t+1
        for pl in plans:
            c = pl["c"]
            c.pred = {"tick": t, "stock": pl["stock1"], "price": pl["price"], "willing": sum(pl["will_z"]),
                      "will_z": pl["will_z"], "cust": pl["cust"], "rating": pl["st"].rating,
                      "rivals_c": pl["rivals_c"]}
            if c.price != pl["price"]:
                c.pred = None  # the price did not reach the server: prediction is void
        if log.isEnabledFor(logging.INFO):
            parts = []
            for pl in plans:
                c = pl["c"]
                parts.append("%s[r=%.3f inv=%d sold=%s p=%s q^=%d p^=%d Po=%s]" % (
                    pl["st"].name.split()[0], pl["st"].rating, c.inv,
                    "-" if c.last_sold is None else c.last_sold,
                    "MAX" if pl["price"] >= PRICE_MAX else pl["price"], pl["q_hat"], pl["p_hat"],
                    "-" if c.po is None else "%.1f" % c.po))
            log.info("t=%d/%s cash=%s score=%s rank=%s live=%d %s (%.0fms)", t, T, self.cash, self.score,
                     self.rank, len(self.contracts), " ".join(parts), (time.monotonic() - t0) * 1000)

    # ----------------------------------------------------------------- actions
    def run_cancels(self, cancels, t):
        if not cancels:
            return
        w = self.bot.world

        def do(item):
            k, why = item
            return item, self.bot.api.delete("/contracts/%d" % k.id, timeout=2.5)

        for (k, why), res in self.pool.map(do, cancels):
            if res.ok:
                refund = w.refund(k.price, k.qty, k.duration, k.start, k.end, t)
                if self.cash is not None:
                    self.cash += refund
                self.contracts.pop(k.id, None)
                sup = w.suppliers.get(k.supplier_id)
                if sup is not None and k.status == "ACTIVE":
                    sup.used = max(0, sup.used - k.qty)
                log.debug("t=%d cancelled contract %d (%s) refund=%d", t, k.id, why, refund)
            elif res.status == 409:
                self.contracts.pop(k.id, None)
            else:
                log.warning("t=%d cancel of contract %d failed: %s %s", t, k.id, res.status, res.error)

    def trim(self, pl, t):
        """Cancel the cheapest-to-cancel contract that fits inside the oversupply."""
        excess = pl["d2"] - pl["q_hat"]
        cands = [k for k in pl["keep"] if k.status == "ACTIVE" and k.id in self.contracts and k.qty <= excess]
        if not cands:
            return
        w = self.bot.world
        k = min(cands, key=lambda x: (x.end - t) * x.qty * x.price)
        self.run_cancels([(k, "oversupply")], t)
        pl["d2"] -= k.qty

    def supplier_options(self, t, opening):
        """Suppliers sorted by effective price, with the capacity we can still count on."""
        w = self.bot.world
        my_queued = {}
        for k in self.contracts.values():
            if k.status == "QUEUED":
                my_queued[k.supplier_id] = my_queued.get(k.supplier_id, 0) + k.qty
        opts = []
        for s in w.suppliers.values():
            if self.avoid.get(s.id, -1) >= t:
                continue
            free = s.free - self.pending.get(s.id, 0) - my_queued.get(s.id, 0)
            if s.queued is not None:
                free -= max(0, int(s.queued) - my_queued.get(s.id, 0))
            if free <= 0:
                continue
            opts.append([s, free])
        return opts

    def allocate_supply(self, need, t, opening):
        """Split an order over the cheapest suppliers that have room right now.
        Returns [(supplier, offered_price, qty, tight)]. Prefers capacity that is free now;
        only when nothing is free does it queue (short, with a premium) at the biggest supplier."""
        out = []
        remaining = need
        min_chunk = max(2, int(0.1 * need))
        taken = {}
        opts = self.supplier_options(t, opening)
        if opening and len(opts) >= 2 and need >= 8:
            # Everybody signs in the same instant at game start. Spread the pilot order over
            # two suppliers and pay a small premium for queue priority: the contract is short,
            # so the premium is cheap while a missed activation costs whole ticks of sales.
            ranked = sorted(opts, key=lambda o: (o[0].price, -o[0].capacity))
            first = ranked[0]
            others = ranked[1:4]
            weights = [o[0].capacity for o in others]
            pick = random.choices(others, weights=weights, k=1)[0]
            half = need // 2
            for (sp, free), qty, prem in ((first, need - half, 2), (pick, half, 1)):
                qty = min(qty, free)
                if qty > 0:
                    out.append((sp, sp.price + prem, qty, True))
            return out
        for _ in range(4):
            if remaining <= 0:
                break
            best = None
            for sp, free in opts:
                free -= taken.get(sp.id, 0)
                take = min(remaining, free)
                if take <= 0 or (take < min_chunk and take < remaining):
                    continue
                # a nearly full or volatile supplier is contested: pay +1 for queue priority
                safety = max(0.10 * sp.capacity, 2.0 * self.sup_vol.get(sp.id, 0.0))
                tight = (free - take) < safety
                offered = sp.price + (1 if tight else 0)
                key = (offered, 1 if tight else 0, -take)
                if best is None or key < best[0]:
                    best = (key, sp, offered, take, tight)
            if best is None:
                break
            _k, sp, offered, take, tight = best
            out.append((sp, offered, take, tight))
            taken[sp.id] = taken.get(sp.id, 0) + take
            remaining -= take
        if remaining >= max(3, int(0.3 * need)) and not self.has_queue_bid:
            # nothing is free anywhere: stand in line where capacity turns over fastest
            w = self.bot.world
            cands = [sp for sp in w.suppliers.values() if sp.capacity >= remaining]
            if cands:
                sp = max(cands, key=lambda x: (x.capacity, -x.price))
                out.append((sp, sp.price + self.QUEUE_PREMIUM, remaining, True))
        return out

    def place_orders(self, orders, t, T, dmax):
        if not orders:
            return
        w = self.bot.world
        bot = self.bot
        opening = (t == 0)
        cash = self.cash or 0
        reqs = []
        for pl, need in orders:
            c = pl["c"]
            self.has_queue_bid = pl["sid"] in self.has_queue_bid_for
            for sup, offered, fit, tight in self.allocate_supply(need, t, opening):
                d = min(dmax, bot.cfg.pref_duration)
                if c.orders == 0 or len(self.obs) < 2:
                    d = min(d, 5)      # pilot contract while demand is unverified
                if tight:
                    d = min(d, 8)
                d = min(d, T + 1 - t)  # end exactly one tick after the last delivery we can use
                if d < 3:
                    break
                reqs.append({"pl": pl, "sup": sup, "price": offered, "qty": fit, "d": d})
                self.pending[sup.id] = self.pending.get(sup.id, 0) + fit
        if not reqs:
            if orders:
                log.warning("t=%d no supplier capacity available for %d units", t, sum(n for _p, n in orders))
            return
        # affordability: shorten durations first, then shrink quantities
        budget = cash - 5
        total = sum(r["price"] * r["qty"] * r["d"] for r in reqs)
        # long prepayments must not starve the next ticks' orders: beyond 6 ticks of
        # duration we commit at most 60% of the cash at hand
        soft = 0.6 * cash
        while total > soft and any(r["d"] > 6 for r in reqs):
            r = max(reqs, key=lambda x: x["d"])
            r["d"] = max(6, min(r["d"] - 1, int(r["d"] * 0.85)))
            total = sum(x["price"] * x["qty"] * x["d"] for x in reqs)
        if total > budget:
            per_tick = sum(r["price"] * r["qty"] for r in reqs)
            d_aff = int(budget // per_tick) if per_tick > 0 else 0
            if d_aff >= 3:
                for r in reqs:
                    r["d"] = max(3, min(r["d"], d_aff))
                total = sum(r["price"] * r["qty"] * r["d"] for r in reqs)
                # durations differ (end-game caps): trim the longest until it fits
                while total > budget and any(r["d"] > 3 for r in reqs):
                    r = max(reqs, key=lambda x: x["d"])
                    r["d"] -= 1
                    total = sum(x["price"] * x["qty"] * x["d"] for x in reqs)
            if d_aff < 3 or total > budget:
                for r in reqs:
                    r["d"] = 3
                per3 = sum(r["price"] * r["qty"] * 3 for r in reqs)
                scale = max(0.0, budget / float(per3)) if per3 > 0 else 0.0
                for r in reqs:
                    r["qty"] = int(r["qty"] * min(1.0, scale))
                reqs = [r for r in reqs if r["qty"] >= 1]
        if not reqs:
            log.warning("t=%d cannot afford any supply (cash %s)", t, cash)
            return

        def do(r):
            body = {"supplierId": r["sup"].id, "storeId": r["pl"]["sid"], "quantityPerTick": int(r["qty"]),
                    "offeredPrice": int(r["price"]), "durationTicks": int(r["d"])}
            res = bot.api.post("/contracts", body, timeout=3.0)
            if res.status == 400:
                m = re.search(r"limit of (\d+) ticks", res.error or "")
                if m:
                    lim = int(m.group(1))
                    self.note_max_duration(lim)
                    if lim >= 3:
                        r["d"] = min(r["d"], lim)
                        body["durationTicks"] = int(r["d"])
                        res = bot.api.post("/contracts", body, timeout=3.0)
            return r, res

        for r, res in self.pool.map(do, reqs):
            c = r["pl"]["c"]
            if res.ok:
                cost = r["price"] * r["qty"] * r["d"]
                self.cash = (self.cash or 0) - cost
                c.orders += 1
                unit = r["price"] * w.unit_cost_factor(r["d"])
                c.cost_ema = unit if c.cost_ema is None else 0.7 * c.cost_ema + 0.3 * unit
                r["pl"]["d2"] += r["qty"]
                log.debug("t=%d contract store=%s sup=%s qty=%d price=%d d=%d cost=%d", t, r["pl"]["st"].name,
                          r["sup"].name, r["qty"], r["price"], r["d"], cost)
            else:
                log.warning("t=%d contract rejected (%s qty=%d d=%d): %s %s", t, r["sup"].name, r["qty"], r["d"],
                            res.status, res.error)
                if res.status == 400 and "Insufficient balance" in (res.error or ""):
                    bot.refresh_me()
                    self.cash = bot.balance

    def apply_prices(self, plans, t):
        todo = [pl for pl in plans if pl["c"].price != pl["price"]]
        if not todo:
            return

        def do(pl):
            return pl, self.bot.set_price(pl["sid"], pl["price"])

        for pl, ok in self.pool.map(do, todo):
            if ok:
                pl["c"].price = pl["price"]
