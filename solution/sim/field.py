"""Rival houses modelled on the logged games of 5 and 6 December (docs/LESSONS.md, game-logs/auctions.py).

A FieldPlayer trades like one of our bots (../bot or ../bot-prime with some knobs changed) and
bids by a short recipe instead of that bot's auction. The recipes are the kinds of bidder seen
in the ten logged auctions:

  raiser     bids in the open, 7-9 s before the end: small first bids on most outposts, raises
             of about 1.3x when outbid, up to 55-90% of its cash for the best outposts
             (Andrei's houses, "Bot 4/6/7", alpha, beta, kappa, Echipa 13)
  sniper     one bid 0.0-0.3 s before the end, a little above the standing bid or at its own
             figure, up to 70-93% of its cash for a top outpost (Team S, pi, Team K bot, Wildcard, Byte)
  fixed      the same amounts every game whatever the outpost (gamma: 36k then 26k; Yolooo 6k, 9k)
  scavenger  only ever a few hundred to three thousand coins (lambda, "Bot 1", Echipa 14)

What a recipe pays depends on the outpost's potential relative to the best on the map
(customers of its tribes shared equally among their outposts), as in the logs: outposts above
0.75 went for 68-93k all through the auction, those under 0.5 for a median of 0-20k.

draw_field() deals a field of them with the numbers randomised, in three moods: as seen, tougher
(more and richer snipers, more houses taking the cheap openers, copies of our own bot-hive) and
softer. Nothing here knows which house is the candidate.
"""

import math
import random

from harness import BotPlayer, SimClient  # noqa: F401


def potentials(game):
    """{store name: potential relative to the best outpost}, worked out once per game."""
    cached = getattr(game, "_potentials", None)
    if cached is None:
        raw = {s["id"]: 0.0 for s in game.stores.values()}
        for z in game.zones:
            for sid in z["storeIds"]:
                raw[sid] += z["population"] / max(1, len(z["storeIds"]))
        best = max(raw.values()) or 1.0
        cached = game._potentials = {game.stores[sid]["name"]: v / best for sid, v in raw.items()}
    return cached


class FieldPlayer(BotPlayer):

    def __init__(self, game, team, params=None, tell_ticks=True):
        params = dict(params or {})
        self.recipe = dict(params.pop("bidder"))
        super().__init__(game, team, params, tell_ticks)
        self.label = f"field/{self.recipe['kind']}/{self.label}"
        self.rel = potentials(game)
        self.best = 0                                  # the most it has paid for an outpost

    # The wrapped bot is not asked during the auction (that is most of a rule bot's auction time).
    def limit(self, event):
        r, g = self.recipe, self.game
        cash = g.teams[self.team]["cash"]
        start = g.settings.starting_balance
        scale = start / 100000.0
        owned = sum(1 for s in g.stores.values() if s["owner"] == self.team)
        name = event["storeName"]
        total = len(g.stores)
        index = event["roundId"]                       # 1-based
        left = total - index
        kind = r["kind"]
        if kind == "scavenger":
            amount = r["small"] * scale
        elif kind == "fixed":
            amount = 0.0
            if index >= r["from"] * total and self.rel[name] >= r["min_rel"] and owned < len(r["amounts"]):
                amount = r["amounts"][owned] * start
        else:
            # How good the outpost looks to this house: its potential, seen through the house's own
            # way of valuing (a fixed error per house and outpost).
            taste = random.Random(f"{self.team}-{name}-{r['ref']}").gauss(0.0, r["noise"])
            rel = self.rel[name] * math.exp(taste)
            if self.best < r["main"] * start:
                # Still after its main outpost: nearly all its cash for one that is good enough.
                # Until round `from` it lets everything below its mark pass.
                amount = cash * r["cap"] * min(1.0, rel / r["ref"]) ** r["gamma"]
                if rel < r["pick"] and index < r["from"] * total and left > r["panic"]:
                    amount = 0.0
                if owned == 0 and index >= r["small_from"] * total:
                    amount = max(amount, r["small"] * scale)       # a cheap bid on anything while it has nothing
            else:
                # Has its main outpost: the second one from what is left.
                amount = cash * r["cap2"] * min(1.0, rel / r["ref"]) ** r["gamma2"]
                if r["single"] or rel < r["pick2"]:
                    amount = 0.0
            if amount < r["least"] * scale and amount != r["small"] * scale:
                amount = 0.0                           # does not bother with small change
        self.last_limit = (int(min(amount, cash)), 0)
        return self.last_limit[0]

    def round_closed(self, event):
        if event.get("currentLeader") == self.team:
            self.best = max(self.best, event.get("currentHighBid") or 0)

    def auction_style(self):
        r = self.recipe
        if r["style"] == "late":
            return ("late", 0.0, 1.0)
        return ("open", r["first"], r["step"])

    def late_bid(self, event, high, leader):
        r = self.recipe
        limit = self.last_limit[0]
        own = r["shade"] * limit                       # its own figure; 0 = only ever just above the standing bid
        return int(min(limit, max(high * (1 + r["jump"]) + r["pad"], own, 1)))


# How the houses of the logged games traded, as knobs of our bots (deep/selfplay.FIELD_OF_6_DEC has the same list).
TRADERS = [
    (4, {"bot": "prime"}),
    (3, {"bot": "prime", "contest_share": 1.01, "cheap_bump": 1, "jam_ticks": 0, "rush_share": 99}),
    (1, {"bot": "prime", "contest_share": 1.01, "cheap_bump": 3, "jam_ticks": 0, "rush_share": 99, "dear_ratio": 1.0,
         "dear_length": 18}),
    (3, {"bot": "prime", "cheap_first": 0, "adaptive_pricing": 0, "price_bias": 0.85}),
    (2, {"bot": "prime", "cheap_first": 0, "adaptive_pricing": 0, "price_bias": 0.95, "cancel_trick": 0}),
    (2, {"bot": "prime", "jam_ticks": 0, "rush_share": 99}),
    (2, {}),
    (1, {"adaptive_pricing": 0, "price_bias": 0.8}),
    (1, {"cancel_trick": 0, "adaptive_pricing": 0, "price_bias": 1.0}),
]


def _pick(rng, weighted):
    total = sum(w for w, _ in weighted)
    x = rng.uniform(0, total)
    for w, item in weighted:
        x -= w
        if x <= 0:
            return item
    return weighted[-1][1]


def recipe(rng, kind, tough=0.0):
    """One bidder of a kind; tough in 0..1 moves the numbers towards the richest behaviour seen."""
    if kind in ("raiser", "sniper"):
        late = kind == "sniper"
        out = {"kind": kind,
               # what it pays for its main outpost: this share of its cash for one as good as `ref`
               # (potential relative to the best of the map), less for lesser ones
               "cap": rng.uniform((0.68 if late else 0.58) + 0.15 * tough, 0.92 + 0.05 * tough), "ref": rng.uniform(0.7, 1.0),
               "gamma": rng.uniform(0.8, 2.5), "noise": rng.choice([0.0, 0.1, 0.2, 0.3]),
               "pick": rng.uniform(0.5, 0.9), "panic": rng.randint(0, 5),
               # how long it lets lesser outposts pass: half hold out to the end for a good one
               "from": 1.0 if rng.random() < 0.5 else rng.uniform(0.3, 1.0),
               "main": rng.uniform(0.2, 0.4),
               # cheap bids on anything while it owns nothing
               "small": rng.choice([0] * 6 + [150, 400, 800, 1500]) * (1 + 2 * tough), "small_from": rng.choice([0.0, 0.0, 0.1]),
               # the second outpost
               "cap2": rng.uniform(0.5, 1.0), "gamma2": rng.uniform(0.2, 1.5), "single": rng.random() < 0.12,
               "pick2": rng.choice([0.0, 0.0, 0.0, 0.3, 0.5]), "least": rng.choice([0, 0, 500, 2000])}
        if late:
            out.update(style="late", first=0, step=1.0,
                       shade=rng.choice([0.0, rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), rng.uniform(0.85, 1.0)]),
                       jump=rng.uniform(0.005, 0.12), pad=rng.choice([1, 50, 300, 1000]))
        else:
            out.update(style="open", first=rng.choice([50, 50, 111, 500, 1000, 1500]), step=rng.uniform(1.25, 1.38),
                       shade=0.0, jump=0.0, pad=0)
        return out
    if kind == "fixed":
        amounts = rng.choice([[0.36, 0.26], [0.36, 0.26], [0.06, 0.09], [0.358, 0.358], [0.5, 0.3], [0.2, 0.2]])
        return {"kind": kind, "style": "open", "first": 1.0, "step": 1.0, "amounts": amounts,
                "from": rng.uniform(0.1, 0.7), "min_rel": rng.uniform(0.0, 0.5), "shade": 0.0, "jump": 0.0, "pad": 0}
    if kind == "scavenger":
        style = rng.choice(["open", "late"])
        return {"kind": kind, "style": style, "first": 1.0, "step": 1.2, "small": rng.choice([100, 300, 700, 1500, 3000]),
                "shade": 1.0, "jump": rng.uniform(0.05, 0.3), "pad": rng.choice([1, 50, 200])}
    raise ValueError(kind)


def draw_field(rng, count, mood=None):
    """Parameter dicts (for harness.make_player) of `count` rival houses, and the mood drawn."""
    mood = mood or _pick(rng, [(5, "seen"), (3, "tough"), (2, "soft")])
    tough = {"seen": rng.uniform(0.0, 0.4), "tough": rng.uniform(0.5, 1.0), "soft": 0.0}[mood]
    mix = {"seen": [(32, "raiser"), (32, "sniper"), (6, "fixed"), (10, "scavenger"), (12, "ours"), (8, "league")],
           "tough": [(20, "raiser"), (40, "sniper"), (3, "fixed"), (5, "scavenger"), (27, "ours"), (5, "league")],
           "soft": [(30, "raiser"), (15, "sniper"), (13, "fixed"), (24, "scavenger"), (5, "ours"), (13, "league")]}[mood]
    field = []
    for _ in range(count):
        kind = _pick(rng, mix)
        if kind == "ours":
            # A house that has learned what we learned: bot-hive with an opener and a blocker, or bot-prime.
            if rng.random() < 0.7:
                field.append({"bot": "hive", "role": "blocker", "cheap_grab": rng.choice([0.0, 0.03, 0.05, 0.08]),
                              "block_spend": rng.uniform(0.7, 0.95), "block_top": rng.choice([2, 3, 3, 4, 6])})
            else:
                field.append({"bot": "prime"})
        elif kind == "league":
            field.append(_pick(rng, [(3, {"bot": "diana"}), (2, {}), (1, {"aggression": 2.5, "value_share": 1.0}),
                                     (1, {"persona": "all-in"}), (1, {"persona": "sniper"})]))
        else:
            field.append(dict(_pick(rng, TRADERS), bot_field=True, bidder=recipe(rng, kind, tough)))
    return field, mood
