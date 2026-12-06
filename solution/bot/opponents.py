"""Test opponents: houses that deliberately play differently from our bot.

Not for the competition. They exist so that the bot meets something other than
copies of itself, on the real server and in the simulator:

    python bot.py --server http://localhost:8081 --api-key KEY --persona sniper
    python arena.py --teams 20 --ours 10 --opponents all-in,sniper,deep-discounter,high-price,hoarder
    python ../sim/harness.py --teams 20 --variant "" --variant persona=all-in --variant persona=hoarder

Each one is our bot with one habit changed, so everything else (connecting,
supplying, not going bankrupt) still works and the difference seen in a game is
due to that habit.
"""

from bot import Bot


class AllIn(Bot):
    """Spends its cash on the first decent outposts offered, bidding the full amount at once."""

    def bid_limit(self, store):
        view = self.auction_view()
        if view["my_slots"] <= 0 or store["id"] not in view["values"]:
            return 0, 0
        value, units = view["values"][store["id"]]
        values = [v for v, _ in view["values"].values()]
        if value < 0.8 * sum(values) / len(values) and len(view["remaining"]) > 3:
            return super().bid_limit(store)
        supply = 2 * units * self.cheapest() * (view["owned"] + 1)      # two ticks of stock, nothing more
        share = 0.6 if view["my_slots"] >= 2 else 1.0
        return int(max(0.0, (self.cash - supply) * share)), 2


class Sniper(Bot):
    """Stays silent until the last half second of a round, then bids its full limit once."""

    def bid_limit(self, store):
        limit, urgency = super().bid_limit(store)
        return limit, max(urgency, 1)


class Hoarder(Bot):
    """Buys up the cheapest drill's free capacity with long contracts, needed or not."""

    keep_surplus = True

    def trade_step(self):
        super().trade_step()
        stores = self.my_stores()
        if not stores or not self.suppliers or not self.max_duration or self.tick < 1:
            return
        total = self.total_ticks or (self.tick + self.max_duration + 1)
        longest = min(self.max_duration, total - self.tick)
        if longest < 4:
            return
        drill = min(self.suppliers, key=lambda s: s["pricePerUnit"])
        queued = sum(c["quantityPerTick"] for c in list(self.contracts.values()) + self.pending
                     if c.get("status") == "QUEUED" and c.get("supplierId") == drill["id"])
        free = drill["capacityPerTick"] - drill["usedCapacity"] - queued
        units = int(min(free, 0.5 * self.cash // (drill["pricePerUnit"] * longest)))
        if units < 5:
            return
        store = min(stores, key=lambda s: (self.market.get(s["id"]) or {}).get("usedShelfSpace", 0))
        _, err = self.call(self.client.sign_contract, drill["id"], store["id"], units, drill["pricePerUnit"], longest)
        if err is None:
            self.cash -= units * drill["pricePerUnit"] * longest
            self.pending.append({"storeId": store["id"], "supplierId": drill["id"], "quantityPerTick": units,
                                 "status": "QUEUED", "endTick": self.tick + longest})
            self.record("contract", store=store["name"], units=units, offer=drill["pricePerUnit"], ticks=longest,
                        cost=units * drill["pricePerUnit"] * longest, why="hoard")


# name -> (class, parameters that differ from the bot's defaults)
PERSONAS = {
    "all-in": (AllIn, {}),
    "sniper": (Sniper, {"first_bid_at": 0.35, "last_bid_at": 0.35, "aggression": 1.3}),
    "deep-discounter": (Bot, {"adaptive_pricing": 0, "price_bias": 0.3, "usable_capacity": 10, "endgame_fraction": 0}),
    "high-price": (Bot, {"adaptive_pricing": 0, "price_bias": 1.1, "endgame_fraction": 0}),
    "hoarder": (Hoarder, {}),
}


def build(persona, client, params=None, *args, **kwargs):
    """A bot playing as `persona` (None or "" = our normal bot). Explicit params win over the persona's."""
    if not persona:
        return Bot(client, params, *args, **kwargs)
    if persona not in PERSONAS:
        raise SystemExit(f"unknown persona {persona!r}; known: {', '.join(PERSONAS)}")
    cls, preset = PERSONAS[persona]
    return cls(client, dict(preset, **(params or {})), *args, **kwargs)
