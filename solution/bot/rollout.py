"""Monte Carlo valuation for the auction: how much is the outpost on offer worth to us?

Used by the bot when the parameter `rollout_auction` is 1. For the outpost being
auctioned it plays out the rest of the auction many times at random, twice per
sample: once assuming we win this outpost at some price, once assuming a rival
does. Each play-out ends with an estimate of our final score. The bid limit is
the highest price at which winning is still at least as good as losing.

What a play-out contains:
- The remaining outposts come up in random order (the real order is unknown).
- Every house that can still buy states a willingness to pay: the outpost's share
  of the value still on offer, times the money rivals can still spend, with random
  noise per house, capped by its cash. A house with no outpost near the end bids
  all it can. The highest wins and pays about the second-highest.
- The general price level is corrected from the rounds already closed in this
  auction (prices paid against what this model predicted).
- Our final score: cash left, plus each outpost's estimated profit per tick over
  the game given who ended up serving the same tribes, minus what is lost while
  short of cash to stock the shelves at the start. No outpost at all scores zero.

It is a model: rivals may bid nothing like this. It values outposts; it does not
decide when to bid.
"""

import math
import random

GRID = 8            # prices tried between nothing and all our spendable cash
WORKING_TICKS = 2.5  # cash needed to run an outpost at full scale: this many ticks of supply


class Context:
    """Everything a play-out needs, taken from the bot's view of the auction."""

    def __init__(self, bot, store):
        p = bot.p
        self.me = bot.team
        self.cap = bot.settings.get("maxStoresPerTeam", 2)
        self.horizon = bot.cli_ticks or p["assumed_ticks"]
        self.r = bot.reservation()
        self.cost = bot.cheapest() * 1.1
        self.unit = bot.cheapest()
        self.dpc = bot.dpc()
        self.noise = p["rollout_noise"]
        self.pop = dict(bot.zones)
        self.target = store
        self.zones = {s["id"]: (s["zones"] or []) for s in bot.stores.values()}
        self.shelf = {s["id"]: s["shelf"] or 0 for s in bot.stores.values()}
        self.owned_in = {z: 0 for z in self.pop}        # owned outposts per tribe
        self.unsold_in = {z: 0 for z in self.pop}       # outposts still to be auctioned per tribe
        self.count = {}                                 # outposts per house
        self.mine = []
        self.remaining = []
        for s in bot.stores.values():
            if s["owner"]:
                self.count[s["owner"]] = self.count.get(s["owner"], 0) + 1
                for z in self.zones[s["id"]]:
                    self.owned_in[z] += 1
                if s["owner"] == self.me:
                    self.mine.append(s["id"])
            elif s["id"] == store["id"] or not bot.auctioned(s):
                for z in self.zones[s["id"]]:
                    self.unsold_in[z] += 1
                if s["id"] != store["id"]:
                    self.remaining.append(s["id"])
        teams = bot.active_teams(self.count)
        self.cash = {t: max(0, bot.balances.get(t, 0)) for t in teams}
        self.cash[self.me] = bot.cash
        slots = sum(max(0, self.cap - self.count.get(t, 0)) for t in teams)
        self.fill = min(1.0, slots / max(1, len(self.remaining) + 1))    # share of unsold outposts that will sell
        self.base = {sid: self.profit(sid, self.owned_in, self.unsold_in, self.fill)[0]
                     for sid in self.remaining + [store["id"]]}
        self.level = bot.rollout.get("level", 1.0)

    def profit(self, sid, owned_in, unsold_in, fill):
        """Profit per tick and units per tick of an outpost, given who else serves its tribes."""
        zones = self.zones[sid]
        if not zones:
            customers = sum(self.pop.values()) / max(1, len(self.zones))
        else:
            customers = 0.0
            for z in zones:
                others = owned_in[z] + fill * max(0, unsold_in[z] - 1)
                customers += self.pop.get(z, 0) / (1 + others)
        demand = customers * self.dpc
        price = (self.r + self.cost) / 2
        shelf = self.shelf[sid]
        if shelf and demand * (1 - price / self.r) > shelf:
            price = self.r * (1 - shelf / demand)
        units = demand * max(0.0, 1 - price / self.r)
        return (price - self.cost) * units, units

    def expected_price(self, sid, money, value_left, slots, count):
        """The price level the model expects for an outpost: its share of the money still chasing outposts."""
        chased = value_left * min(1.0, slots / max(1, count))
        return self.level * 0.9 * money * self.base[sid] / max(1e-9, chased)


def play(ctx, rng, win, price):
    """One play-out of the rest of the auction. Returns our estimated final score."""
    me, cap = ctx.me, ctx.cap
    cash, count = dict(ctx.cash), dict(ctx.count)
    owned_in, unsold_in = dict(ctx.owned_in), dict(ctx.unsold_in)
    mine = list(ctx.mine)
    order = ctx.remaining[:]
    rng.shuffle(order)
    order.insert(0, ctx.target["id"])
    value_left = sum(ctx.base.values())
    for index, sid in enumerate(order):
        left = len(order) - index
        buyers = [t for t in cash if count.get(t, 0) < cap]
        winner, paid = None, 0
        if buyers:
            money = sum(cash[t] for t in buyers)
            slots = sum(cap - count.get(t, 0) for t in buyers)
            level = ctx.expected_price(sid, money, value_left, slots, left)
            empty = sum(1 for t in buyers if count.get(t, 0) == 0)
            best = second = -1.0
            for t in buyers:
                if index == 0 and t == me:
                    continue                      # our part in the current round is given by `win`
                if count.get(t, 0) == 0 and (left <= 3 or left <= empty):
                    offer = 0.9 * cash[t]         # nothing yet and running out of chances
                else:
                    # We are modelled like everyone else in later rounds: an average bidder.
                    wobble = math.exp(ctx.noise * rng.gauss(0, 1))
                    offer = min(0.9 * cash[t], level * wobble)
                if offer > best:
                    best, second, winner = offer, best, t
                elif offer > second:
                    second = offer
            if index == 0 and win:
                winner, paid = me, price
            elif winner is not None:
                paid = min(best, max(1.0, second + 1))
        value_left -= ctx.base[sid]
        for z in ctx.zones[sid]:
            unsold_in[z] -= 1
        if winner is None or (paid < 1 and not (index == 0 and win)):
            continue
        cash[winner] -= paid
        count[winner] = count.get(winner, 0) + 1
        for z in ctx.zones[sid]:
            owned_in[z] += 1
        if winner == me:
            mine.append(sid)
    if not mine:
        return 0.0
    profit = units = 0.0
    for sid in mine:
        zones = ctx.zones[sid]
        # profit() counts the others serving each tribe; this outpost is itself in owned_in.
        gain, sold = ctx.profit(sid, {z: owned_in[z] - 1 for z in zones}, {z: 1 for z in zones}, 0.0)
        profit += gain
        units += sold
    money = cash[me]
    need = WORKING_TICKS * units * ctx.unit
    lost, tick = 0.0, 0
    scale = min(1.0, money / need) if need > 0 else 1.0
    running = money
    while scale < 1.0 and tick < ctx.horizon:
        lost += (1 - scale) * profit * 2
        running += scale * profit * 2
        scale = min(1.0, running / need)
        tick += 2
        if scale <= 0:
            lost = profit * ctx.horizon
            break
    return money + profit * ctx.horizon - lost


def limit(bot, store, seed=None):
    """The most we should pay for `store` now, by Monte Carlo play-outs; None if it cannot be estimated."""
    if not bot.suppliers or not bot.zones or bot.cash <= 0:
        return None
    ctx = Context(bot, store)
    if ctx.count.get(ctx.me, 0) >= ctx.cap:
        return 0
    samples = int(bot.p["rollout_samples"])
    spend = 0.95 * bot.cash
    prices = [spend * j / GRID for j in range(GRID + 1)]
    won = [0.0] * len(prices)
    lost = 0.0
    base_seed = random.randrange(1 << 30) if seed is None else seed
    for k in range(samples):
        lost += play(ctx, random.Random(base_seed + k), False, 0)
        for j, price in enumerate(prices):
            won[j] += play(ctx, random.Random(base_seed + k), True, price)     # same future, different price
    lost /= samples
    won = [w / samples for w in won]
    # Remember what the model expects this outpost to fetch, to correct the price level afterwards.
    money = sum(c for t, c in ctx.cash.items() if ctx.count.get(t, 0) < ctx.cap)
    slots = sum(ctx.cap - ctx.count.get(t, 0) for t in ctx.cash if ctx.count.get(t, 0) < ctx.cap)
    expected = ctx.expected_price(store["id"], money, sum(ctx.base.values()), slots, len(ctx.remaining) + 1)
    bot.rollout.setdefault("expected", {})[store["name"]] = expected / max(1e-9, ctx.level)
    if won[0] < lost:
        return 0
    for j in range(1, len(prices)):
        if won[j] < lost:
            # Winning stops paying somewhere between these two prices: interpolate.
            a, b = won[j - 1] - lost, lost - won[j]
            return int(prices[j - 1] + (prices[j] - prices[j - 1]) * a / max(1e-9, a + b))
    return int(prices[-1])


def learn(bot, event):
    """A round closed: compare the price paid with what the model expected, and adjust the price level."""
    paid = event.get("currentHighBid") or 0
    expected = bot.rollout.get("expected", {}).get(event.get("storeName"))
    if not expected or paid <= 0 or event.get("winOutcome") not in (None, "HIGH_BIDDER"):
        return
    ratios = bot.rollout.setdefault("ratios", [])
    ratios.append(paid / expected)
    recent = sorted(ratios[-9:])
    bot.rollout["level"] = max(0.3, min(3.0, recent[len(recent) // 2]))
