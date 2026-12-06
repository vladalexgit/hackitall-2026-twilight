"""Offline Spice Rush simulator: the server's trading rules, without the server.

A line-for-line port of the tick in the game server's SimulationEngine.java
(deliveries, queue, expiry, shopping, ratings) plus ContractService (signing,
cancelling) and ScoringService (net worth). Pure Python, no dependencies.
`validate.py` replays a scripted game on the real server and checks that this
engine gives the same ratings, stock and balances every tick.

The auction is not simulated here in real time: the caller decides who owns
what (see harness.py for a simple sealed-bid model) and calls `award`.
"""

import math
from dataclasses import dataclass


def jround(x):
    """Java's Math.round: halves round up."""
    return int(math.floor(x + 0.5))


class RuleError(Exception):
    """An action the server would reject (HTTP 400/409)."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class Settings:
    playing_ticks: int = 50
    starting_balance: int = 100000
    max_stores_per_team: int = 2
    demand_per_customer: float = 1.5
    elasticity_k: float = 3.0
    fulfillment_target: float = 0.8
    fulfillment_reward: float = 0.02
    stockout_penalty: float = 0.05
    rating_delta_scale: float = 0.05
    initial_rating: float = 3.0
    min_rating: float = 0.5
    max_rating: float = 5.0
    cancel_penalty_percent: int = 20
    max_contract_fraction: float = 0.1
    max_live_contracts: int = 256
    max_total_contracts: int = 5000


class Game:
    def __init__(self, world, teams, settings=None):
        """world: {"zones": [{id, name, population, storeIds}], "stores": [{id, name, shelf}],
        "suppliers": [{id, name, price, capacity}]}; teams: list of names."""
        self.settings = settings or Settings()
        self.tick = 0
        self.phase = "AUCTION"
        self.zones = [dict(z) for z in sorted(world["zones"], key=lambda z: z["id"])]
        self.stores = {s["id"]: {"id": s["id"], "name": s["name"], "shelf": s["shelf"], "owner": None,
                                 "rating": self.settings.initial_rating, "price": None, "stock": None, "zones": []}
                       for s in world["stores"]}
        for z in self.zones:
            for sid in z["storeIds"]:
                self.stores[sid]["zones"].append(z["id"])
        self.suppliers = {s["id"]: {"id": s["id"], "name": s["name"], "price": s["price"],
                                    "capacity": s["capacity"], "used": 0} for s in world["suppliers"]}
        self.teams = {name: {"name": name, "cash": self.settings.starting_balance, "revenue": 0, "signed": 0}
                      for name in teams}
        self.contracts = {}          # id -> contract dict, in submission order
        self.next_contract = 1
        self.last_sales = {}         # store id -> units sold in the last tick

    # ------------------------------------------------------------ auction

    def award(self, store_id, team, price):
        store, t = self.stores[store_id], self.teams[team]
        if store["owner"] is not None:
            raise RuleError("store already owned", 409)
        if price > t["cash"]:
            raise RuleError("insufficient balance")
        t["cash"] -= price
        store["owner"] = team

    def start_playing(self):
        self.phase = "PLAYING"

    # ------------------------------------------------------------ actions

    def max_duration(self):
        cap = math.floor(self.settings.playing_ticks * self.settings.max_contract_fraction)
        return max(1, min(self.settings.playing_ticks, cap))

    def set_price(self, team, store_id, price):
        store = self.stores.get(store_id)
        if store is None or store["owner"] != team:
            raise RuleError(f"Team does not own store {store_id}")
        if not isinstance(price, int) or not 1 <= price <= 1000000:
            raise RuleError("price out of range")
        store["price"] = price

    def sign(self, team, supplier_id, store_id, quantity, offer, duration):
        if self.phase != "PLAYING":
            raise RuleError("wrong phase", 409)
        supplier, store, t = self.suppliers.get(supplier_id), self.stores.get(store_id), self.teams[team]
        if supplier is None or store is None:
            raise RuleError("not found")
        if store["owner"] != team:
            raise RuleError(f"Team does not own store {store_id}")
        if offer <= 0 or quantity <= 0 or duration <= 0:
            raise RuleError("Price, quantity and duration must be positive")
        if offer < supplier["price"]:
            raise RuleError(f"offeredPrice must be at least the supplier's listed price of {supplier['price']}")
        if quantity > supplier["capacity"]:
            raise RuleError(f"Quantity per tick must not exceed supplier capacity of {supplier['capacity']}")
        if duration > self.max_duration():
            raise RuleError(f"Contract duration must not exceed the limit of {self.max_duration()} ticks")
        cost = offer * quantity * duration
        live = sum(1 for c in self.contracts.values() if c["team"] == team and c["status"] in ("QUEUED", "ACTIVE"))
        if t["signed"] >= self.settings.max_total_contracts or live >= self.settings.max_live_contracts:
            raise RuleError("The team contract budget is exhausted", 429)
        if cost > t["cash"]:
            raise RuleError(f"Insufficient balance: need {cost}")
        t["cash"] -= cost
        t["signed"] += 1
        cid = self.next_contract
        self.next_contract += 1
        self.contracts[cid] = {"id": cid, "team": team, "supplier": supplier_id, "store": store_id,
                               "quantity": quantity, "offer": offer, "duration": duration,
                               "submitted": self.tick, "end": self.tick + duration, "start": None, "status": "QUEUED"}
        return cid

    def refund(self, c):
        """What cancelling this contract would pay back now (also its value in the score)."""
        if c["start"] is None and self.tick >= c["end"]:
            return 0
        per_tick = c["offer"] * c["quantity"]
        remaining = c["duration"]
        if c["start"] is not None:
            remaining = max(0, c["duration"] - (self.tick - c["start"]))
        rest = per_tick * remaining
        penalty = (rest // 100) * self.settings.cancel_penalty_percent \
            + (rest % 100) * self.settings.cancel_penalty_percent // 100
        return max(0, min(per_tick * c["duration"], rest - penalty))

    def cancel(self, team, contract_id):
        if self.phase != "PLAYING":
            raise RuleError("wrong phase", 409)
        c = self.contracts.get(contract_id)
        if c is None or c["team"] != team:
            raise RuleError("not your contract")
        if c["status"] not in ("QUEUED", "ACTIVE"):
            raise RuleError("contract is not live", 409)
        amount = self.refund(c)
        if c["status"] == "ACTIVE":
            self.suppliers[c["supplier"]]["used"] -= c["quantity"]
        c["status"] = "CANCELLED"
        self.teams[team]["cash"] += amount
        return amount

    # --------------------------------------------------------------- tick

    def step(self):
        """One simulation tick, in the server's order."""
        if self.phase != "PLAYING":
            return
        self.tick += 1
        tick = self.tick
        active = [c for c in self.contracts.values() if c["status"] == "ACTIVE"]

        # 1. Deliveries from contracts active at the start of the tick, capped by shelf space.
        for c in active:
            store = self.stores[c["store"]]
            space = store["shelf"] - (store["stock"] or 0)
            amount = min(c["quantity"], space)
            if amount > 0:
                store["stock"] = (store["stock"] or 0) + amount

        # 2. Queue: expire overdue requests, then activate by highest offer where capacity allows.
        queued = [c for c in self.contracts.values() if c["status"] == "QUEUED"]
        waiting = {}
        for c in queued:
            if tick >= c["end"]:
                c["status"] = "EXPIRED"
            else:
                waiting.setdefault(c["supplier"], []).append(c)
        for supplier_id, group in waiting.items():
            supplier = self.suppliers[supplier_id]
            for c in sorted(group, key=lambda c: -c["offer"]):       # stable: ties keep submission order
                if supplier["capacity"] - supplier["used"] >= c["quantity"]:
                    c["status"], c["start"] = "ACTIVE", tick
                    supplier["used"] += c["quantity"]

        # 3. Contracts that were active at the start and have reached their end expire.
        for c in active:
            if tick >= c["end"] and c["status"] == "ACTIVE":
                c["status"] = "EXPIRED"
                self.suppliers[c["supplier"]]["used"] -= c["quantity"]

        self._shop()
        if tick >= self.settings.playing_ticks:
            self.phase = "FINISHED"

    def reservation_price(self):
        prices = [s["price"] for s in self.suppliers.values()]
        return self.settings.elasticity_k * sum(prices) / len(prices)

    def _shop(self):
        st = self.settings
        reservation = self.reservation_price()
        pools = {}                    # store id -> [(zone id, demand pool)], in zone id order
        for zone in self.zones:
            owned = [self.stores[sid] for sid in zone["storeIds"] if self.stores[sid]["owner"] is not None]
            if not owned:
                continue
            total = sum(s["rating"] for s in owned)
            for s in owned:
                customers = jround(zone["population"] * s["rating"] / total) if total > 0 \
                    else zone["population"] // len(owned)
                pools.setdefault(s["id"], []).append((zone["id"], jround(customers * st.demand_per_customer)))

        sales = {}                    # zone id -> [(store id, units, price)]
        book = {}                     # store id -> (willing demand, units sold)
        self.last_sales = {}
        for sid, entries in pools.items():
            store = self.stores[sid]
            price = store["price"] or 0
            fraction = max(0.0, 1.0 - price / reservation) if reservation > 0 else 1.0
            willing = [jround(pool * fraction) for _, pool in entries]
            demand = [min(w, pool) for w, (_, pool) in zip(willing, entries)]
            sold_total = 0
            if store["stock"] is not None:        # an outpost never delivered to has no shelf row
                allocation = self._allocate(store["stock"], demand)
                for (zone_id, _), take in zip(entries, allocation):
                    if take:
                        sales.setdefault(zone_id, []).append((sid, take, price))
                        sold_total += take
                if sold_total:
                    store["stock"] -= sold_total
                    if price > 0:
                        owner = self.teams[store["owner"]]
                        owner["cash"] += price * sold_total
                        owner["revenue"] += price * sold_total
            book[sid] = (sum(demand), sold_total)
            self.last_sales[sid] = sold_total

        # Ratings: fulfilment against willing demand, plus price against the zone's average.
        price_delta = {}
        for zone_id, rows in sales.items():
            if len({sid for sid, _, _ in rows}) < 2:
                continue
            units = sum(q for _, q, _ in rows)
            average = sum(float(p) * q for _, q, p in rows) / units
            if average == 0:
                continue
            for sid, quantity, price in rows:
                diff = (average - price) / average
                weight = quantity / book[sid][1]
                price_delta[sid] = price_delta.get(sid, 0.0) + weight * diff * st.rating_delta_scale
        for sid, (demanded, sold) in book.items():
            delta = price_delta.get(sid, 0.0)
            if demanded > 0:
                fulfilled = sold / demanded
                if fulfilled >= st.fulfillment_target:
                    delta += (fulfilled - st.fulfillment_target) * st.fulfillment_reward
                else:
                    delta += -(st.fulfillment_target - fulfilled) * st.stockout_penalty
            store = self.stores[sid]
            store["rating"] = min(st.max_rating, max(st.min_rating, store["rating"] + delta))

    @staticmethod
    def _allocate(stock, demand):
        """Proportional whole-unit shares; leftover units go to the largest remainders."""
        allocated = [0] * len(demand)
        total = sum(demand)
        if total == 0 or stock == 0:
            return allocated
        available = min(stock, total)
        leftover = available
        remainders = []
        for i, d in enumerate(demand):
            allocated[i] = available * d // total
            leftover -= allocated[i]
            remainders.append((available * d) % total)
        for i in sorted(range(len(demand)), key=lambda i: (-remainders[i], i))[:leftover]:
            allocated[i] += 1
        return allocated

    # -------------------------------------------------------------- score

    def score(self, team):
        cheapest = min(s["price"] for s in self.suppliers.values())
        stock = sum((s["stock"] or 0) for s in self.stores.values() if s["owner"] == team)
        refunds = sum(self.refund(c) for c in self.contracts.values()
                      if c["team"] == team and c["status"] in ("QUEUED", "ACTIVE"))
        return self.teams[team]["cash"] + stock * cheapest + refunds

    def standings(self):
        return sorted(((self.score(t), t) for t in self.teams), reverse=True)
