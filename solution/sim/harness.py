#!/usr/bin/env python3
"""Run whole games in the simulator, with our real bot code as the players.

    python harness.py --map forty-20x2 --teams 20 --ticks 500
    python harness.py --teams 20 --variant price_bias=0.6 --variant price_bias=0.9 --games 5

The bot (solution/bot/bot.py) is not modified or re-implemented: it runs against
`SimClient`, which answers the same calls as the real server from the simulator,
and receives the same events. So what is measured here is the code we deploy.

The auction is modelled, not replayed: outposts come up in random order, every
house states the most it would pay (the bot's own bid limit), the highest wins
and pays a price between the second-highest limit and its own (`--overpay`, 0 =
just above the runner-up, 1 = its full limit). Real-time bidding tactics are
not captured.
"""

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bot"))
sys.path.insert(0, os.path.join(HERE, "..", "maps"))

from api import ApiError  # noqa: E402
from bot import PARAMS  # noqa: E402
from opponents import PERSONAS, build  # noqa: E402
from engine import Game, RuleError, Settings  # noqa: E402

_WORLDS = {}


def tick_range():
    """Game lengths to train and evaluate on: within 10% of the expected length ($SPICERUSH_TICKS, else 500)."""
    expected = int(os.environ.get("SPICERUSH_TICKS") or 500)
    return round(0.9 * expected), round(1.1 * expected)


def load_world(key):
    """A simulator world by name: 'default', or the key of a synthetic map (see solution/maps)."""
    if not _WORLDS:
        _WORLDS["default"] = json.load(open(os.path.join(HERE, "worlds", "default.json")))
        import maps
        for spec, built, _ in maps.build_all():
            ids = {s["name"]: i + 1 for i, s in enumerate(built["stores"])}
            _WORLDS[spec.key] = {
                "stores": [{"id": ids[s["name"]], "name": s["name"], "shelf": s["shelfCapacity"]} for s in built["stores"]],
                "zones": [{"id": i + 1, "name": z["name"], "population": z["population"],
                           "storeIds": [ids[n] for n in z["stores"]]} for i, z in enumerate(built["zones"])],
                "suppliers": [{"id": i + 1, "name": s["name"], "price": s["pricePerUnit"],
                               "capacity": s["capacityPerTick"]} for i, s in enumerate(built["suppliers"])],
            }
    return _WORLDS[key]


def world_names():
    load_world("default")
    return sorted(_WORLDS)


class SimClient:
    """Answers the bot's server calls from a simulated game."""

    last_date = None

    def __init__(self, game, team):
        self.game, self.team = game, team
        self.zone_names = {z["id"]: z["name"] for z in game.zones}

    def _try(self, fn, *args):
        try:
            return fn(*args)
        except RuleError as e:
            raise ApiError(e.status, e.message) from None

    def me(self):
        return {"teamName": self.team, "displayName": self.team, "balance": self.game.teams[self.team]["cash"]}

    def game_state(self):
        g = self.game
        return {"phase": g.phase, "tick": g.tick, "gameName": "sim", "mapId": 0,
                "auctionSettings": {"startingBalance": g.settings.starting_balance, "roundDurationSeconds": 10,
                                    "bidCooldownMs": 500, "maxStoresPerTeam": g.settings.max_stores_per_team,
                                    "minBid": 1, "maxBid": 1000000},
                "stores": [{"id": s["id"], "name": s["name"], "rating": s["rating"], "owner": s["owner"]}
                           for s in g.stores.values()],
                "zones": [{"id": z["id"], "name": z["name"], "population": z["population"],
                           "storeIds": z["storeIds"]} for z in g.zones]}

    def map_geometry(self):
        return {"stores": [{"name": s["name"], "shelfCapacity": s["shelf"],
                            "zones": [self.zone_names[z] for z in s["zones"]]} for s in self.game.stores.values()]}

    def suppliers(self):
        return [{"id": s["id"], "name": s["name"], "productCategory": "PRODUCE", "qualityTier": "STANDARD",
                 "pricePerUnit": s["price"], "capacityPerTick": s["capacity"], "usedCapacity": s["used"]}
                for s in self.game.suppliers.values()]

    def store(self, store_id):
        s = self.game.stores[store_id]
        return {"id": s["id"], "name": s["name"], "rating": s["rating"], "shelfCapacity": s["shelf"], "owner": s["owner"]}

    def leaderboard(self):
        return [{"teamName": t, "score": self.game.score(t), "balance": v["cash"], "totalRevenue": v["revenue"]}
                for t, v in self.game.teams.items()]

    def set_display_name(self, name):
        return None

    def bid(self, round_id, amount):
        raise ApiError(409, "the simulator runs the auction itself")

    def set_price(self, store_id, price):
        return self._try(self.game.set_price, self.team, store_id, int(price))

    def sign_contract(self, supplier_id, store_id, quantity, price, duration):
        return self._try(self.game.sign, self.team, supplier_id, store_id, int(quantity), int(price), int(duration))

    def cancel_contract(self, contract_id):
        return self._try(self.game.cancel, self.team, contract_id)


_family = {}


def _load_family():
    """Prime (../bot-prime/bot.py) and Hive (../bot-hive/bot.py). Those files are also called bot.py,
    so they are loaded under other names. bot-hive loads bot-prime itself, and bot-prime imports
    ../bot/bot.py as `bot`, which is the module already loaded here: one Bot class for all."""
    if not _family:
        import importlib.util
        spec = importlib.util.spec_from_file_location("hive_bot", os.path.join(HERE, "..", "bot-hive", "bot.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["hive_bot"] = module
        spec.loader.exec_module(module)
        _family["hive"] = module.Hive
        _family["prime"] = module.prime.Prime
    return _family


def prime_class():
    return _load_family()["prime"]


def hive_class():
    return _load_family()["hive"]


def auction_mode():
    """SIM_AUCTION=timed: the auction as it runs on the server (see auction_round). Default: sealed bids."""
    return os.environ.get("SIM_AUCTION", "sealed")


def bidding_style(player):
    """(kind, first bid, raise) of whoever bids for this house. kind "open": bids early and in the
    open, starting at `first` (a share of its limit, or coins if above 1) and raising by up to
    `raise` when outbid. kind "late": one bid in the last instant, which nobody can answer."""
    bidder = getattr(player, "bidder_player", player)
    if hasattr(bidder, "auction_style"):
        return bidder.auction_style()
    return ("open", 0.25, 1.3)


def auction_round(game, players, event, settings, rng, overpay=0.25, mode=None):
    """One auction round: asks every house that may still buy, awards the outpost, returns the
    closed event (the caller tells the players).

    sealed (the old model): every house names its limit; the highest wins and pays a quarter of
    the way from the second limit to its own.

    timed (what the logged games of 5 and 6 Dec look like, docs/LESSONS.md): the server's auction
    is first-price with a fixed deadline. Houses that bid in the open (seconds before the end)
    raise each other, so the standing bid ends just above the second-highest of their limits, or at
    the leader's first bid if nobody else wants the outpost. Then the late bidders each send one
    bid in the last instant, knowing the standing bid but not each other's. The highest bid of
    all wins and is what the winner pays.
    """
    mode = mode or auction_mode()
    owned = {}
    for s in game.stores.values():
        if s["owner"]:
            owned[s["owner"]] = owned.get(s["owner"], 0) + 1
    store = next(s for s in game.stores.values() if s["name"] == event["storeName"])
    limits = []
    for p in players:
        if owned.get(p.team, 0) < settings.max_stores_per_team:
            amount = min(int(p.limit(event)), game.teams[p.team]["cash"])
            if amount >= 1:
                limits.append((amount, rng.random(), p))
    closed = dict(event, status="CLOSED", winOutcome="NO_BIDS")
    winner = price = None
    if mode != "timed":
        if limits:
            limits.sort(key=lambda x: x[:2], reverse=True)
            top, _, first = limits[0]
            second = limits[1][0] if len(limits) > 1 else 0
            winner, price = first.team, max(1, min(top, int(second + 1 + overpay * (top - second - 1))))
    else:
        styles = {id(p): bidding_style(p) for _, _, p in limits}
        opens = sorted((x for x in limits if styles[id(x[2])][0] == "open"), key=lambda x: x[:2], reverse=True)
        high, leader = 0, None
        if opens:
            top, _, first = opens[0]
            _, start, step = styles[id(first)]
            start = int(start) if start > 1 else int(start * top)
            high = max(1, min(top, start))
            if len(opens) > 1:
                high = max(high, min(top, int(opens[1][0] * rng.uniform(1.0, max(1.0, step))) + 1))
            leader = first.team
        shots = []
        now = dict(event, currentHighBid=high, currentLeader=leader)
        for amount, tie, p in limits:
            if styles[id(p)][0] == "late" and amount > high:
                bid = min(int(getattr(p, "bidder_player", p).late_bid(now, high, leader)), amount)
                if bid > high:
                    shots.append((bid, tie, p.team))
        if shots:
            price, _, winner = max(shots)
        elif leader is not None:
            winner, price = leader, high
    if winner is not None:
        game.award(store["id"], winner, price)
        closed.update(currentHighBid=price, currentLeader=winner, winOutcome="HIGH_BIDDER")
    return closed


class BotPlayer:
    """Our bot, driven tick by tick instead of by its own event loop."""

    factory = None          # set by a subclass to play a different Bot class (see QualityPlayer)

    def __init__(self, game, team, params=None, tell_ticks=True):
        """params may hold "persona": one of the test opponents in solution/bot/opponents.py."""
        self.game, self.team = game, team
        params = dict(params or {})
        persona = params.pop("persona", None)
        kind = params.pop("bot", None)
        role = params.pop("role", None)
        self.max_own = params.pop("max_own", None)  # an experiment: stop buying outposts at this many
        if kind in ("prime", "hive"):               # solution/bot-prime, solution/bot-hive
            self.factory = prime_class() if kind == "prime" else hive_class()
            persona = kind + (f"/{role}" if role else "")
        self.persona = persona
        self.label = ",".join(([f"persona={persona}"] if persona else []) +
                              [f"{k}={v:g}" for k, v in params.items()]) or "default"
        ticks = game.settings.playing_ticks if tell_ticks else None
        if self.factory is not None:
            self.bot = self.factory(SimClient(game, team), params, ticks, quiet=True)
        else:
            self.bot = build(persona, SimClient(game, team), params, ticks, quiet=True)
        if role:
            self.bot.role = role                    # bot-hive: "blocker"
        self.bot.team = team
        self.bot.phase = "AUCTION"
        self.bot.refresh_suppliers()
        self.sync()

    def sync(self):
        bot = self.bot
        bot.load_world(bot.client.game_state())
        bot.cash = self.game.teams[self.team]["cash"]
        bot.balances = {t: v["cash"] for t, v in self.game.teams.items()}

    def limit(self, event):
        self.sync()
        self.bot.on_auction(dict(event))
        self.last_limit = self.bot.bid_limit(self.bot.by_name[event["storeName"]])
        if self.max_own is not None and \
                sum(1 for s in self.game.stores.values() if s["owner"] == self.team) >= self.max_own:
            self.last_limit = (0, False)
        return self.last_limit[0]

    def auction_style(self):
        """See bidding_style. bot-prime and bot-hive send one late bid; ../bot bids in the open
        (first bid 1.4 s before the end, last one 0.75 s), as do its test personas except the sniper."""
        if hasattr(self.bot, "shot_amount") or self.persona == "sniper":
            return ("late", 0.0, 1.0)
        return ("open", self.bot.p["open_fraction"], 1.3)

    def late_bid(self, event, high, leader):
        """The one late bid, as Prime.auction_step sends it (0 = no bid)."""
        bot = self.bot
        limit, must = self.last_limit
        limit = min(int(limit), self.game.teams[self.team]["cash"])
        if not hasattr(bot, "shot_amount"):
            return limit
        floor = max(bot.settings.get("minBid", 1), high + max(1, math.ceil(high * 0.03)))
        if limit < floor or (bot.is_friend(leader) and not must):
            return 0
        amount = bot.shot_amount(bot.by_name[event["storeName"]], high, limit)[0]
        if must == 2:                               # last chance of all: the bot bids its whole limit early
            amount = limit
        elif must:
            amount = int(min(limit, max(amount, high * 1.25 + 1000, 0.8 * limit)))
        return amount

    def round_closed(self, event):
        self.bot.on_auction(dict(event))

    def start_trading(self):
        self.sync()
        self.bot.phase = "PLAYING"
        self.bot.started_trading = True
        self.bot.trade_step()

    def on_tick(self, events):
        for name, data in events:
            self.bot.on_event(name, data)
        if self.game.phase == "PLAYING":
            self.bot.trade_step()


class QualityPlayer(BotPlayer):
    """solution/bot-quality: our bot with the store-quality auction (trading is the same code)."""

    def __init__(self, game, team, params=None, tell_ticks=True):
        sys.path.insert(0, os.path.join(HERE, "..", "bot-quality"))
        from quality_bot import QualityBot
        QualityPlayer.factory = staticmethod(lambda client, p, ticks, quiet=True: QualityBot(client, p, ticks, quiet=quiet))
        super().__init__(game, team, params, tell_ticks)
        self.label = "quality" + ("," + self.label if self.label != "default" else "")


class DianaAuctionPlayer(BotPlayer):
    """Diana's AUCTION (her bid ceiling W) with our bot's trading: isolates the auction in a comparison."""

    def __init__(self, game, team, params=None, tell_ticks=True):
        super().__init__(game, team, params, tell_ticks)
        from diana import DianaPlayer
        self.diana = DianaPlayer(game, team, {}, tell_ticks)
        self.label = "diana-auction"

    def limit(self, event):
        ours = super().limit(event)                    # keeps our bot's view of the rounds up to date
        return self.diana.limit(event)

    def round_closed(self, event):
        self.diana.round_closed(event)
        super().round_closed(event)


def make_player(game, team, params=None, tell_ticks=True):
    """A player for one house. params may hold "bot": "diana" to play a teammate's bot instead of ours;
    the remaining entries are then that bot's own options."""
    params = dict(params or {})
    kind = params.pop("bot", None)
    if isinstance(params.get("bidder"), dict) and "kind" in params["bidder"]:
        from field import FieldPlayer       # a rival modelled on the logged games: trades as `kind`, bids by a recipe
        params.pop("bot_field", None)
        return FieldPlayer(game, team, dict(params, bot=kind) if kind else params, tell_ticks)
    if kind in ("diana", "diana-improved", "monopoly-pricer", "cheap-drill-hoarder"):
        from diana import DianaPlayer
        return DianaPlayer(game, team, params, tell_ticks, kind)
    if kind == "quality":
        return QualityPlayer(game, team, params, tell_ticks)
    if kind == "diana-auction":
        return DianaAuctionPlayer(game, team, params, tell_ticks)
    if kind == "strong":                    # solution/bot-strong, see sim/strong.py
        from strong import StrongPlayer
        return StrongPlayer(game, team, params, tell_ticks)
    if kind == "andrei":                    # solution/bot-andrei, see sim/andrei.py
        from andrei import AndreiPlayer
        return AndreiPlayer(game, team, params, tell_ticks)
    if kind in ("prime", "hive"):           # solution/bot-prime, solution/bot-hive
        return BotPlayer(game, team, dict(params, bot=kind), tell_ticks)
    if kind not in (None, "ours"):
        raise ValueError(f"unknown bot {kind}")
    return BotPlayer(game, team, params, tell_ticks)


def tick_events(game, team, public):
    """The events one house receives after a tick, in the server's shapes."""
    market = {"stores": [{"storeId": s["id"], "storeName": s["name"], "rating": s["rating"],
                          "shelfCapacity": s["shelf"], "usedShelfSpace": s["stock"] or 0}
                         for s in game.stores.values() if s["owner"] == team]}
    contracts = {"contracts": [{"contractId": c["id"], "supplierId": c["supplier"], "storeId": c["store"],
                                "quantityPerTick": c["quantity"], "offeredPrice": c["offer"],
                                "durationTicks": c["duration"], "startTick": c["start"], "endTick": c["end"],
                                "status": c["status"]}
                               for c in game.contracts.values()
                               if c["team"] == team and c["status"] in ("QUEUED", "ACTIVE")]}
    return public + [("market", market), ("contracts", contracts)]


def run_game(world, settings, make_players, seed=0, overpay=0.25, names=None, order=None, round_fn=None):
    """Play one game. make_players(game) -> list of players. Returns (game, players, auction log).

    names: the houses' names (default House 01...). order: outpost names in the order they are
    auctioned (default: shuffled). round_fn: plays an auction round instead of auction_round, with
    the same arguments (sim/replay.py: the logged bids of a real game)."""
    rng = random.Random(seed)
    names = list(names) if names else [f"House {i + 1:02d}" for i in range(make_players.count)]
    game = Game(world, names, settings)
    players = make_players(game, names)
    zone_names = {z["id"]: z["name"] for z in game.zones}

    stores = list(game.stores.values())
    rng.shuffle(stores)
    if order:
        by_name = {s["name"]: s for s in game.stores.values()}
        stores = [by_name[n] for n in order]
    order = stores
    auction = []
    for round_id, store in enumerate(order, 1):
        event = {"roundId": round_id, "storeName": store["name"], "shelfCapacity": store["shelf"], "status": "OPEN",
                 "currentHighBid": 0, "currentLeader": None, "endsAtEpochMs": 0,
                 "zoneNames": sorted(zone_names[z] for z in store["zones"])}
        closed = (round_fn or auction_round)(game, players, event, settings, rng, overpay)
        if closed.get("currentLeader"):
            auction.append((store["name"], closed["currentLeader"], closed["currentHighBid"]))
        for p in players:
            p.round_closed(closed)

    game.start_playing()
    for p in rng.sample(players, len(players)):
        p.start_trading()
    while game.phase == "PLAYING":
        game.step()
        board = [{"teamName": t, "score": 0, "balance": v["cash"], "totalRevenue": v["revenue"]}
                 for t, v in game.teams.items()]
        stats = {"zones": [{"zoneId": z["id"], "zoneName": z["name"], "population": z["population"],
                            "stores": [{"storeId": sid, "storeName": game.stores[sid]["name"],
                                        "rating": game.stores[sid]["rating"], "ownerTeam": game.stores[sid]["owner"]}
                                       for sid in z["storeIds"]]} for z in game.zones]}
        public = [("tick", {"tick": game.tick, "phase": game.phase, "leaderboard": board}), ("zone-stats", stats)]
        # Houses act in a different order every tick, as their requests would arrive.
        for p in rng.sample(players, len(players)):
            p.on_tick(tick_events(game, p.team, public))
    return game, players, auction


def bot_field(count, variants, tell_ticks=True, log_dir=None):
    """A field of our bots; variants (list of parameter dicts) are dealt out in turn.
    With log_dir, every bot writes its per-tick log there, as on the server (see bot/viewlog.py)."""
    def make(game, names):
        players = [make_player(game, name, variants[i % len(variants)], tell_ticks) for i, name in enumerate(names)]
        for p in players:
            if isinstance(p, BotPlayer):
                p.bot.log_dir = log_dir
        return players
    make.count = count
    return make


def parse_variant(text):
    params = {}
    for item in filter(None, text.split(",")):
        key, _, value = item.partition("=")
        if key == "bot":
            params[key] = value
            continue
        if key == "persona":
            if value not in PERSONAS:
                sys.exit(f"unknown persona {value}; known: {', '.join(PERSONAS)}")
            params[key] = value
            continue
        if key not in PARAMS and not key.startswith(("q_", "s_")):
            sys.exit(f"unknown parameter {key}")
        params[key] = float(value)
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="forty-20x2", help="'default' or a synthetic map key; 'list' to list them")
    ap.add_argument("--teams", type=int, default=20)
    ap.add_argument("--ticks", type=int, default=500)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", action="append", default=[],
                    help="PARAM=VALUE[,PARAM=VALUE] for some of the bots; persona=NAME plays a test opponent; "
                         "'' is the plain bot")
    ap.add_argument("--elasticity", type=float, default=3.0, help="reservation price / average drill price")
    ap.add_argument("--dpc", type=float, default=1.5, help="demand per customer")
    ap.add_argument("--overpay", type=float, default=0.25)
    ap.add_argument("--log-dir", help="write the bots' per-tick logs here (view with ../bot/viewlog.py)")
    args = ap.parse_args()
    if args.map == "list":
        print("\n".join(world_names()))
        return
    variants = [parse_variant(v) for v in args.variant] or [{}]
    totals = {}
    started = time.time()
    for g in range(args.games):
        settings = Settings(playing_ticks=args.ticks, elasticity_k=args.elasticity, demand_per_customer=args.dpc)
        game, players, auction = run_game(load_world(args.map), settings, bot_field(args.teams, variants, log_dir=args.log_dir),
                                          seed=args.seed + g, overpay=args.overpay)
        scores = sorted((game.score(p.team), p.label) for p in players)
        for score, label in scores:
            totals.setdefault(label, []).append(score)
        paid = [price for _, _, price in auction]
        print(f"game {g + 1}: {len(auction)}/{len(game.stores)} outposts sold, avg paid {sum(paid) // max(1, len(paid))}; "
              f"scores min {scores[0][0]} median {scores[len(scores) // 2][0]} max {scores[-1][0]}")
    for label, scores in sorted(totals.items()):
        print(f"{label:<44} n={len(scores):<4} mean {sum(scores) // len(scores):>9} min {min(scores):>9} max {max(scores):>9}")
    print(f"{args.games} game(s) in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
