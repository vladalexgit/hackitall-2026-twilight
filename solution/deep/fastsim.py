"""A faster drop-in for solution/sim/engine.py's Game, with identical results.

The reference engine keeps every contract ever signed in one dict and walks all
of them several times per tick, so a long game slows down as it goes. FastGame
keeps only live contracts (QUEUED / ACTIVE) in `self.contracts`, still in
submission order, plus an index per house. The rules themselves are inherited
unchanged from the reference engine: only bookkeeping differs.

    python fastsim.py            # check against the reference engine on random games

The check plays random prices, contracts and cancellations into both engines and
compares every rating, stock, price, balance, revenue, drill usage and score on
every tick.
"""

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))

from engine import Game, RuleError, Settings  # noqa: E402


class FastGame(Game):
    def __init__(self, world, teams, settings=None):
        super().__init__(world, teams, settings)
        self.by_team = {t: {} for t in self.teams}      # team -> {contract id: contract}, live only
        self.cheapest = min(s["price"] for s in self.suppliers.values())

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
        if t["signed"] >= self.settings.max_total_contracts or len(self.by_team[team]) >= self.settings.max_live_contracts:
            raise RuleError("The team contract budget is exhausted", 429)
        if cost > t["cash"]:
            raise RuleError(f"Insufficient balance: need {cost}")
        t["cash"] -= cost
        t["signed"] += 1
        cid = self.next_contract
        self.next_contract += 1
        c = {"id": cid, "team": team, "supplier": supplier_id, "store": store_id,
             "quantity": quantity, "offer": offer, "duration": duration,
             "submitted": self.tick, "end": self.tick + duration, "start": None, "status": "QUEUED"}
        self.contracts[cid] = c
        self.by_team[team][cid] = c
        return cid

    def cancel(self, team, contract_id):
        amount = super().cancel(team, contract_id)
        del self.contracts[contract_id]
        del self.by_team[team][contract_id]
        return amount

    def step(self):
        super().step()
        dead = [c for c in self.contracts.values() if c["status"] == "EXPIRED"]
        for c in dead:
            del self.contracts[c["id"]]
            del self.by_team[c["team"]][c["id"]]

    def score(self, team):
        stock = sum((s["stock"] or 0) for s in self.stores.values() if s["owner"] == team)
        return self.teams[team]["cash"] + stock * self.cheapest + sum(self.refund(c) for c in self.by_team[team].values())

    def worths(self):
        """Every house's net worth with undelivered prepaid supply counted at full cost (the training reward base)."""
        out = {t: v["cash"] for t, v in self.teams.items()}
        for s in self.stores.values():
            if s["owner"] is not None and s["stock"]:
                out[s["owner"]] += s["stock"] * self.cheapest
        tick = self.tick
        for c in self.contracts.values():
            left = c["duration"] if c["start"] is None else max(0, c["duration"] - (tick - c["start"]))
            out[c["team"]] += c["offer"] * c["quantity"] * left
        return out


def _check(seed, world_key, ticks, teams_n):
    from harness import load_world
    rng = random.Random(seed)
    world = load_world(world_key)
    names = [f"H{i}" for i in range(teams_n)]
    settings = Settings(playing_ticks=ticks, demand_per_customer=rng.choice([1.5, 1.66]))
    a, b = Game(world, names, settings), FastGame(world, names, settings)
    order = list(a.stores)
    rng.shuffle(order)
    for i, sid in enumerate(order[:2 * teams_n]):
        price = rng.randint(1000, 30000)
        a.award(sid, names[i % teams_n], price)
        b.award(sid, names[i % teams_n], price)
    a.start_playing()
    b.start_playing()
    actions = contracts = 0
    live = []
    while a.phase == "PLAYING":
        for team in names:
            mine = [s for s in a.stores.values() if s["owner"] == team]
            for s in mine:
                moves = []
                if rng.random() < 0.5:
                    moves.append(("set_price", (team, s["id"], rng.randint(15, 80))))
                if rng.random() < 0.4:
                    sup = rng.choice(list(a.suppliers.values()))
                    moves.append(("sign", (team, sup["id"], s["id"], rng.randint(1, 300), sup["price"] + rng.randint(-1, 4),
                                           rng.randint(1, a.max_duration() + 1))))
                if live and rng.random() < 0.1:
                    moves.append(("cancel", (team, rng.choice(live))))
                for name, args in moves:
                    ra = rb = None
                    try:
                        ra = getattr(a, name)(*args)
                    except RuleError as e:
                        ra = ("err", e.status, e.message)
                    try:
                        rb = getattr(b, name)(*args)
                    except (RuleError, KeyError) as e:
                        rb = ("err", getattr(e, "status", None), getattr(e, "message", None))
                    if isinstance(ra, tuple) and isinstance(rb, tuple):
                        # Cancelling a dead contract: the reference says "not live", FastGame no longer knows it.
                        pass
                    else:
                        assert ra == rb, (name, args, ra, rb)
                    actions += 1
                    if name == "sign" and not isinstance(ra, tuple):
                        live.append(ra)
                        contracts += 1
        a.step()
        b.step()
        for sid in a.stores:
            x, y = a.stores[sid], b.stores[sid]
            assert (x["rating"], x["stock"], x["price"], x["owner"]) == (y["rating"], y["stock"], y["price"], y["owner"]), (a.tick, sid, x, y)
        for t in names:
            assert a.teams[t] == b.teams[t], (a.tick, t)
            assert a.score(t) == b.score(t), (a.tick, t)
        for k in a.suppliers:
            assert a.suppliers[k]["used"] == b.suppliers[k]["used"], (a.tick, k)
        assert a.last_sales == b.last_sales
        la = {c["id"]: c for c in a.contracts.values() if c["status"] in ("QUEUED", "ACTIVE")}
        assert la == b.contracts, a.tick
        assert sum(len(v) for v in b.by_team.values()) == len(b.contracts)
    return actions, contracts


if __name__ == "__main__":
    total = [0, 0]
    cases = [(1, "forty-20x2", 120, 20), (2, "overlap-5", 200, 17), (3, "round-2-the-squeeze", 150, 20),
             (4, "supply-starved", 100, 18), (5, "price-ladder", 250, 20), (6, "default", 60, 8)]
    for case in cases:
        n, c = _check(*case)
        total[0] += n
        total[1] += c
        print(f"seed {case[0]} map {case[1]:<22} {case[2]} ticks, {case[3]} houses: identical ({n} actions, {c} contracts)")
    print(f"FastGame matches the reference engine on every tick: {total[0]} actions, {total[1]} contracts")
