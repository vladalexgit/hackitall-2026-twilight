"""World model and the exact economic formulas used by the game server.

Everything here mirrors SimulationEngine.java / ContractRefundCalculator.java so the
bot can predict demand, sales and rating changes to the unit.
"""
from __future__ import annotations

import math

PRICE_MAX = 1_000_000


def jround(x):
    """Java Math.round for non-negative doubles."""
    return int(math.floor(x + 0.5))


class Params:
    """Game settings. Only auction settings are published by the API; the rest are
    server defaults unless the organisers announce otherwise (override via CLI)."""

    def __init__(self):
        self.dpc = 1.5                 # demandPerCustomer
        self.k = 3.0                   # demandElasticityK
        self.fulfil_target = 0.8
        self.fulfil_reward = 0.02
        self.stockout_penalty = 0.05
        self.rating_scale = 0.05       # ratingDeltaScale
        self.min_rating = 0.5
        self.max_rating = 5.0
        self.cancel_penalty = 20       # percent
        self.contract_fraction = 0.1   # maxContractDurationFraction
        self.playing_ticks = None      # T (None = unknown)
        self.playing_ticks_exact = False
        self.max_duration = None       # probed from the server during PLAYING
        self.tick_seconds = 2.0


class Store:
    __slots__ = ("id", "name", "shelf", "rating", "owner", "zones")

    def __init__(self, sid, name):
        self.id = sid
        self.name = name
        self.shelf = 0
        self.rating = 3.0
        self.owner = None
        self.zones = []  # zone ids


class Zone:
    __slots__ = ("id", "name", "population", "store_ids")

    def __init__(self, zid, name, population, store_ids):
        self.id = zid
        self.name = name
        self.population = population
        self.store_ids = list(store_ids)


class Supplier:
    __slots__ = ("id", "name", "price", "capacity", "used", "queued")

    def __init__(self, sid, name, price, capacity, used=0, queued=None):
        self.id = sid
        self.name = name
        self.price = price
        self.capacity = capacity
        self.used = used
        self.queued = queued  # only when the organisers expose queued demand

    @property
    def free(self):
        return self.capacity - self.used


class World:
    def __init__(self, params):
        self.p = params
        self.stores = {}
        self.zones = {}
        self.suppliers = {}
        self.by_name = {}
        self.team_count = 0
        self.settings = {}
        self.links = {}          # store id -> zone ids, learned elsewhere when /game/state omits storeIds

    # -- loading -----------------------------------------------------------
    def load_state(self, state):
        """(Re)build stores/zones from GET /game/state. Returns True if the map changed."""
        ids_before = (sorted(self.stores), sorted(self.zones))
        new_stores = {}
        for s in state.get("stores") or []:
            st = self.stores.get(s["id"])
            if st is None or st.name != s.get("name"):
                st = Store(s["id"], s.get("name"))
            st.rating = float(s.get("rating") or 0.0)
            st.owner = s.get("owner")
            st.zones = []
            new_stores[st.id] = st
        new_zones = {}
        for z in state.get("zones") or []:
            zn = Zone(z["id"], z.get("name"), int(z.get("population") or 0), z.get("storeIds") or [])
            new_zones[zn.id] = zn
            for sid in zn.store_ids:
                if sid in new_stores:
                    new_stores[sid].zones.append(zn.id)
        # Older servers do not list storeIds per zone: use what the map geometry or the
        # auction events told us, otherwise every store would be valued at zero.
        for sid, zids in self.links.items():
            st = new_stores.get(sid)
            if st is None:
                continue
            for zid in zids:
                zn = new_zones.get(zid)
                if zn is not None and sid not in zn.store_ids:
                    zn.store_ids.append(sid)
                    st.zones.append(zid)
        for st in new_stores.values():
            st.zones.sort()
        self.stores, self.zones = new_stores, new_zones
        self.by_name = {s.name: s for s in new_stores.values()}
        self.settings = state.get("auctionSettings") or self.settings
        return ids_before != (sorted(self.stores), sorted(self.zones))

    def has_links(self):
        return any(st.zones for st in self.stores.values())

    def add_links(self, store_id, zone_names):
        """Record which zones a store serves (by zone name). Returns True if something was new."""
        by_name = {z.name: z for z in self.zones.values()}
        st = self.stores.get(store_id)
        changed = False
        for name in zone_names or []:
            z = by_name.get(name)
            if z is None or st is None:
                continue
            self.links.setdefault(store_id, set()).add(z.id)
            if store_id not in z.store_ids:
                z.store_ids.append(store_id)
                changed = True
            if z.id not in st.zones:
                st.zones.append(z.id)
                st.zones.sort()
                changed = True
        return changed

    def load_suppliers(self, rows):
        sup = {}
        for r in rows or []:
            if r.get("productCategory", "PRODUCE") != "PRODUCE":
                continue
            sup[r["id"]] = Supplier(r["id"], r.get("name"), int(r["pricePerUnit"]),
                                    int(r["capacityPerTick"]), int(r.get("usedCapacity") or 0),
                                    r.get("queuedQuantity"))
        if sup:
            self.suppliers = sup

    # -- derived constants ---------------------------------------------------
    @property
    def wholesale_avg(self):
        if not self.suppliers:
            return 21.0
        return sum(s.price for s in self.suppliers.values()) / len(self.suppliers)

    @property
    def min_cost(self):
        if not self.suppliers:
            return 18
        return min(s.price for s in self.suppliers.values())

    @property
    def reservation(self):
        return self.p.k * self.wholesale_avg

    # -- demand --------------------------------------------------------------
    def zone_customers(self, zone, store_id, ratings=None, owned=None):
        """Customers the server will send to store_id in this zone next tick."""
        total = 0.0
        mine = None
        for sid in zone.store_ids:
            st = self.stores.get(sid)
            if st is None:
                continue
            is_owned = (st.owner is not None) if owned is None else (sid in owned)
            if sid == store_id:
                is_owned = True
            if not is_owned:
                continue
            r = st.rating if ratings is None else ratings.get(sid, st.rating)
            total += r
            if sid == store_id:
                mine = r
        if mine is None or total <= 0:
            return 0
        return jround(zone.population * mine / total)

    def pools(self, store_id, ratings=None, owned=None):
        """Per-zone max demand pools [(zone_id, customers, pool)] for a store."""
        st = self.stores[store_id]
        out = []
        for zid in st.zones:
            z = self.zones[zid]
            c = self.zone_customers(z, store_id, ratings, owned)
            out.append((zid, c, jround(c * self.p.dpc)))
        return out

    def willing(self, pools, price):
        """Per-zone willing demand list for a price, exactly as the server rounds it."""
        r = self.reservation
        frac = 1.0 if r <= 0 else max(0.0, 1.0 - price / r)
        return [jround(pool * frac) for (_z, _c, pool) in pools]

    @staticmethod
    def allocate(stock, demand):
        """Server's proportional whole-unit stock split across zones."""
        total = sum(demand)
        out = [0] * len(demand)
        if total == 0 or stock <= 0:
            return out
        avail = min(stock, total)
        left = avail
        rem = []
        for i, d in enumerate(demand):
            num = avail * d
            out[i] = num // total
            left -= out[i]
            rem.append((-(num % total), i))
        rem.sort()
        for j in range(left):
            out[rem[j][1]] += 1
        return out

    def fulfil_delta(self, demanded, sold):
        if demanded <= 0:
            return 0.0
        f = sold / demanded
        if f >= self.p.fulfil_target:
            return (f - self.p.fulfil_target) * self.p.fulfil_reward
        return -(self.p.fulfil_target - f) * self.p.stockout_penalty

    # -- contracts -------------------------------------------------------------
    def refund(self, offered, qty, duration, start_tick, end_tick, current_tick):
        """ContractRefundCalculator.calculate()."""
        if start_tick is None and current_tick >= end_tick:
            return 0
        per_tick = offered * qty
        original = per_tick * duration
        remaining = duration
        if start_tick is not None:
            remaining = max(0, duration - (current_tick - start_tick))
        rc = per_tick * remaining
        pen = (rc // 100) * self.p.cancel_penalty + (rc % 100) * self.p.cancel_penalty // 100
        return max(0, min(original, rc - pen))

    def unit_cost_factor(self, duration):
        """Cost per delivered unit relative to the offered price, for a contract that
        activates one tick after signing and is cancelled just before its last delivery
        (pay d ticks, receive d-2 deliveries, refund (1-penalty) * 2 ticks)."""
        pen = self.p.cancel_penalty / 100.0
        d = max(3, int(duration))
        cancel = (d - 2 * (1 - pen)) / (d - 2)
        if d >= 2:
            plain = d / (d - 1.0)
            return min(cancel, plain)
        return cancel

    # -- valuation ---------------------------------------------------------------
    def best_margin(self, cost):
        """max over p of (p - cost) * (1 - p / R): profit per unit of max demand."""
        r = self.reservation
        if r <= cost:
            return 0.0
        return (r - cost) ** 2 / (4.0 * r)

    def store_tick_profit(self, store_id, owned_fraction, cost):
        """Expected profit per tick for a store if a fraction of the rival stores in its
        zones end up owned (equal ratings), pricing at the single-store optimum."""
        st = self.stores[store_id]
        r = self.reservation
        pool = 0.0
        for zid in st.zones:
            z = self.zones[zid]
            rivals = max(0, len(z.store_ids) - 1)
            pool += z.population / (1.0 + rivals * owned_fraction) * self.p.dpc
        if pool <= 0 or r <= cost:
            return 0.0
        p_opt = (r + cost) / 2.0
        q = pool * (1 - p_opt / r)
        if st.shelf and q > st.shelf:
            q = float(st.shelf)
            p_opt = r * (1 - q / pool)
        return max(0.0, (p_opt - cost) * q)
