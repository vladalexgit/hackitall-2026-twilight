#!/usr/bin/env python3
"""Let the trained network (model.py) trade on the real game server.

    .venv/bin/python play.py --server URL --api-key KEY --ckpt models/night1_best.pt
                             [--bidder ours|strong|prime|hive] [--role blocker] [--params FILE]
                             [--shadow] [--ticks N] [--budget-ms 150]
                             [--log-dir DIR] [--quiet]

The auction is played by the rule bot (solution/bot/bot.py, or solution/bot-strong with
--bidder strong). Once trading starts the network decides: `LiveGame` looks like the
simulator's game object to env.View / env.Seat / env.apply_action, but is filled from what
the bot sees on the server, and its set_price / sign / cancel go to the server. No feature
code is copied here: observations and action decoding are env.py's, as they are at run time.

Safety net: an exception, a field the server did not give us, a NaN in the observation or a
network step slower than --budget-ms => the rule bot's trade_step runs for that tick; after
5 failures in a row the rule bot plays the rest of the game. --shadow: the rule bot acts
and the network's choices are only logged next to it.
"""

import argparse
import collections
import json
import math
import os
import random
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("sim", "bot", "maps", "rl"):
    _path = os.path.join(HERE, "..", _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from api import ApiError, GameClient  # noqa: E402
from bot import PARAMS, Bot  # noqa: E402

MAX_FAILS = 5
LIVE = ("QUEUED", "ACTIVE")


class Missing(Exception):
    """Something the observation needs was not given by the server."""


class LiveGame:
    """What env.View / env.Seat / env.apply_action read from a FastGame, taken from a running Bot.

    stores[id]    {id, shelf, owner, rating, stock, price}: bot.stores (state, auction events, zone-stats);
                  stock = own market event usedShelfSpace, price = the price we last set (own outposts only)
    suppliers[id] {price, capacity, used}: GET suppliers
    zones         [{population, storeIds}]: bot.zones and the outposts' tribe links
    teams[name]   {cash, revenue}: leaderboard in the tick event (own cash: GET me)
    by_team[me]   own live contracts: the contracts event, plus those signed since (bot.pending)
    last_sales    own outposts: stock before + deliveries - stock now
    tick, max_duration(), reservation_price(), settings.initial_rating
    """

    def __init__(self, bot, rule_error):
        self.bot, self.RuleError = bot, rule_error
        self.settings = types.SimpleNamespace(initial_rating=3.0)       # server default, as the rule bot assumes
        self.team = bot.team
        self.stores, self.suppliers, self.teams, self.by_team = {}, {}, {}, {bot.team: {}}
        self.last_sales = {}
        self.tick = bot.tick
        self.signed, self.cancelled = [], []        # this tick's orders, for the log
        self.before = None                          # (stock, arriving per own outpost) after our last step
        self.r = bot.reservation()
        names = sorted(bot.zones)
        missing = [s["name"] for s in bot.stores.values() if not s["zones"]]
        if missing:
            raise Missing(f"tribe links of {len(missing)} outposts")
        self.zones = [{"name": z, "population": bot.zones[z],
                       "storeIds": sorted(s["id"] for s in bot.stores.values() if z in s["zones"])} for z in names]
        self.team_names = sorted(set(bot.active_teams()) | {s["owner"] for s in bot.stores.values() if s["owner"]}
                                 | {bot.team})

    # ---- read by env
    def reservation_price(self):
        return self.r

    def max_duration(self):
        return self.bot.max_duration

    def update(self):
        bot = self.bot
        self.tick = bot.tick
        self.signed, self.cancelled = [], []
        for s in bot.stores.values():
            sid = s["id"]
            entry = bot.market.get(sid) or {}
            mine = s["owner"] == bot.team
            shelf = (entry.get("shelfCapacity") if mine else None) or s["shelf"]
            if not shelf:
                raise Missing(f"shelf size of {s['name']}")
            row = self.stores.setdefault(sid, {"id": sid})
            row.update(shelf=shelf, owner=s["owner"], rating=s.get("rating", 3.0),
                       stock=entry.get("usedShelfSpace") if mine else None,
                       price=bot.prices.get(sid) if mine else None)
        for sid in [k for k in self.stores if k not in bot.stores]:
            del self.stores[sid]
        self.suppliers.clear()
        for s in bot.suppliers:
            self.suppliers[s["id"]] = {"id": s["id"], "price": s["pricePerUnit"], "capacity": s["capacityPerTick"],
                                       "used": s["usedCapacity"]}
        for t in self.team_names:
            if t == bot.team:
                cash = bot.cash
            elif t in bot.balances:
                cash = bot.balances[t]
            else:
                raise Missing(f"balance of {t}")
            if t in bot.revenues:
                revenue = bot.revenues[t]
            elif not bot.revenues:
                revenue = 0                              # no tick yet: nothing has been sold
            else:
                raise Missing(f"revenue of {t}")
            self.teams[t] = {"cash": cash, "revenue": revenue}
        live = {}
        for cid, c in bot.contracts.items():
            if c.get("status") in LIVE:
                live[cid] = self.contract(cid, c)
        for i, c in enumerate(bot.pending):
            live[("pending", i)] = self.contract(None, c)
        self.by_team = {bot.team: live}
        # Units sold in the tick just played: deliveries come first (as far as the shelf has room), then sales.
        self.last_sales = {}
        if self.before is not None:
            stock, arriving = self.before
            for s in bot.my_stores():
                sid = s["id"]
                if sid in stock:
                    had = stock[sid]
                    delivered = min(arriving.get(sid, 0), max(0, self.stores[sid]["shelf"] - had))
                    self.last_sales[sid] = max(0, had + delivered - (self.stores[sid]["stock"] or 0))

    def contract(self, cid, c):
        try:
            end, duration = c["endTick"], c["durationTicks"]
            return {"id": cid, "team": self.team, "store": c["storeId"], "supplier": c["supplierId"],
                    "quantity": c["quantityPerTick"], "offer": c["offeredPrice"], "duration": duration,
                    "end": end, "submitted": c.get("submitted", end - duration), "start": c.get("startTick"),
                    "status": c["status"]}
        except KeyError as e:
            raise Missing(f"contract field {e}") from None

    def remember(self):
        """Call at the end of every trading step: what is on the shelves and what will be delivered next tick."""
        bot = self.bot
        stock = {s["id"]: (bot.market.get(s["id"]) or {}).get("usedShelfSpace", 0) for s in bot.my_stores()}
        arriving = {}
        for c in bot.contracts.values():
            if c.get("status") == "ACTIVE":
                arriving[c.get("storeId")] = arriving.get(c.get("storeId"), 0) + c.get("quantityPerTick", 0)
        self.before = (stock, arriving)

    def sync_prices(self):
        for s in self.bot.my_stores():
            if s["id"] in self.stores:
                self.stores[s["id"]]["price"] = self.bot.prices.get(s["id"])

    # ---- called by env.apply_action: forwarded to the server
    def set_price(self, team, store_id, price):
        self.bot.set_price(self.bot.stores[store_id], int(price))
        self.stores[store_id]["price"] = self.bot.prices.get(store_id)

    def sign(self, team, supplier_id, store_id, quantity, offer, duration):
        bot = self.bot
        quantity, offer, duration = int(quantity), int(offer), int(duration)
        _, err = bot.call(bot.client.sign_contract, supplier_id, store_id, quantity, offer, duration,
                          what=f"contract {quantity}/tick x{duration} from drill {supplier_id}")
        if err is not None:
            raise self.RuleError(str(err.message), err.status)
        cost = quantity * offer * duration
        bot.cash -= cost
        self.teams[team]["cash"] -= cost
        bot.last_duration[store_id] = duration
        bot.pending.append({"storeId": store_id, "supplierId": supplier_id, "quantityPerTick": quantity,
                            "status": "QUEUED", "endTick": bot.tick + duration, "durationTicks": duration,
                            "offeredPrice": offer, "submitted": bot.tick})
        self.signed.append({"store": store_id, "drill": supplier_id, "units": quantity, "offer": offer,
                            "ticks": duration})
        bot.record("contract", store=bot.stores[store_id]["name"], units=quantity, offer=offer, ticks=duration,
                   cost=cost, by="net")

    def cancel(self, team, contract_id):
        bot = self.bot
        if contract_id is None:                      # signed this tick: the server has not told us its id yet
            return 0
        _, err = bot.call(bot.client.cancel_contract, contract_id, what="cancel contract (net)")
        if err is not None:
            raise self.RuleError(str(err.message), err.status)
        c = bot.contracts.pop(contract_id, None)
        self.by_team[team].pop(contract_id, None)
        self.cancelled.append({"contract": contract_id, "store": (c or {}).get("storeId")})
        bot.record("cancel", why="net", contract=contract_id)
        me, _ = bot.call(bot.client.me)              # the refund is paid at once: the purchases below may use it
        if me:
            bot.cash = me.get("balance", bot.cash)
            self.teams[team]["cash"] = bot.cash
        return 0


def net_bot_class(base=Bot):
    """The rule bot class `base` with its trading step replaced by the network."""

    class NetBot(base):
        ckpt = None
        shadow = False
        budget_ms = 150.0
        E = actor = None              # env module and model.Actor, set by load_network()
        load_error = None

        # ------------------------------------------------------------- set-up
        def load_network(self, path):
            try:
                import numpy  # noqa: F401
                import torch
                torch.set_num_threads(1)
                import env as E
                import model as M
                state = torch.load(path, map_location="cpu")
                # newer model.py reads the architecture from the checkpoint itself; older ones take bare weights
                self.actor = M.Actor(state) if hasattr(M, "load_net") else M.Actor(state.get("model", state))
                self.E = E
                import numpy as np
                self.actor.act(np.zeros((1, E.OBS), dtype=np.float32), None, True)       # warm up
                self.ckpt = path
            except Exception as e:                                        # noqa: BLE001
                self.E = self.actor = None
                self.load_error = f"{type(e).__name__}: {e}"
                print(f"NET: cannot load the network ({self.load_error}); playing the rule bot", flush=True)

        def reset(self):
            super().reset()
            self.revenues = {}                # team -> total revenue, from the tick event's leaderboard
            self.live = self.view = self.seat = self.hidden = None
            self.fails = 0
            self.net_off = None               # reason, once the rule bot has taken over for good
            self.stats = {"net": 0, "shadow": 0, "fallback": 0}
            self.reasons = collections.Counter()
            self.times = []
            self.logged = set()
            self.summarised = False

        def on_event(self, name, data):
            if name == "tick":
                for row in data.get("leaderboard") or []:
                    if row.get("totalRevenue") is not None:
                        self.revenues[row.get("teamName")] = row["totalRevenue"]
            super().on_event(name, data)

        def set_phase(self, phase):
            if phase == "FINISHED" and self.phase == "PLAYING":
                self.summary()
            super().set_phase(phase)

        def summary(self):
            if self.summarised:
                return
            self.summarised = True
            ms = sorted(self.times)
            info = {"net_ticks": self.stats["net"], "shadow_ticks": self.stats["shadow"],
                    "fallback_ticks": self.stats["fallback"], "reasons": dict(self.reasons),
                    "ms_median": round(ms[len(ms) // 2], 1) if ms else None, "ms_max": round(ms[-1], 1) if ms else None,
                    "gave_up": self.net_off}
            print(f"NET SUMMARY [{self.team}] {json.dumps(info)}", flush=True)
            self.record("net_summary", **info)

        # ------------------------------------------------------------- trading
        def refresh_suppliers(self):
            if getattr(self, "_fresh", False):
                return                         # already read in this trading step
            super().refresh_suppliers()

        def rule_step(self, reason=None):
            if reason is not None:
                kind = reason.split(":")[0]
                self.reasons[kind] += 1
                self.stats["fallback"] += 1
                self.fails += 1
                if kind not in self.logged:
                    self.logged.add(kind)
                    print(f"NET [{self.team}] tick {self.tick}: {reason}; the rule bot trades this tick", flush=True)
                    self.record("net_fallback", reason=reason)
                if self.fails >= MAX_FAILS and self.net_off is None:
                    self.net_off = reason
                    print(f"NET [{self.team}] tick {self.tick}: {MAX_FAILS} failures in a row; "
                          f"the rule bot plays the rest of the game", flush=True)
            try:
                super().trade_step()
            finally:
                self._fresh = False
            self.after_step()

        def after_step(self):
            try:
                if self.live is not None:
                    self.live.sync_prices()
                    self.live.remember()
                if self.seat is not None:
                    self.seat.after_acting()
            except Exception:                                             # noqa: BLE001
                pass

        def decide(self):
            """Observe and let the network choose. Returns (action [NS, 6], ms taken)."""
            import numpy as np
            E = self.E
            started = time.perf_counter()
            if self.live is None:
                self.live = LiveGame(self, E.RuleError)
            live = self.live
            live.update()
            if self.view is None:
                if len(self.my_stores()) > E.NS:
                    raise Missing(f"more than {E.NS} own outposts")
                view = E.View(live)
                view.fix_owners()
                self.seat = E.Seat(view, self.team, None)
                self.view = view
            self.seat.told = self.cli_ticks or None          # the announced length, as in training; None = not told
            self.view.refresh()
            obs = np.zeros((1, E.OBS), dtype=np.float32)
            self.seat.observe(obs[0])
            obs = obs.astype(np.float16).astype(np.float32)           # as stored and replayed in training
            if not np.isfinite(obs).all():
                raise Missing("observation has NaN or inf")
            act, _, _, self.hidden = self.actor.act(obs, self.hidden, True)
            action = act[0]
            self.seat.plan(action)
            return action, 1000.0 * (time.perf_counter() - started)

        def describe(self, action, ms, mode):
            E, seat, live = self.E, self.seat, self.live
            for k, sid in enumerate(seat.sids):
                a = [int(x) for x in action[k]]
                drill = self.view.dids[min(a[E.H_DRILL], len(self.view.dids) - 1)]
                self.record("net", mode=mode, store=self.stores[sid]["name"], ms=round(ms, 1),
                            price=E.decode_price(a[E.H_PRICE], self.view.r), price_now=self.prices.get(sid),
                            supply_level=a[E.H_SUP], supply_target=int(math.ceil(a[E.H_SUP] * E.SUP_STEP * seat.D[k])),
                            committed=int(seat.pre[k]), buy=bool(seat.buy[k]), diff=int(seat.diff[k]),
                            cancel=a[E.H_CANCEL], length=E.decode_length(a[E.H_LEN], seat.longest), drill=drill,
                            premium=(E.decode_premium(a[E.H_PREM], self.view.unit) if hasattr(E, "decode_premium")
                                     else E.PREM[a[E.H_PREM]]), action=a,
                            signed=[x for x in live.signed if x["store"] == sid],
                            cancelled=[x for x in live.cancelled if x["store"] == sid],
                            rule_signed=[{"drill": c.get("supplierId"), "units": c.get("quantityPerTick"),
                                          "ticks": c.get("durationTicks")} for c in self.pending
                                         if c.get("storeId") == sid and "submitted" not in c],
                            cash=self.cash, rating=self.stores[sid].get("rating"),
                            stock=live.stores[sid]["stock"], sold=live.last_sales.get(sid))

        def trade_step(self):
            if self.actor is None or self.net_off is not None:
                if self.my_stores():
                    self.stats["fallback"] += 1
                    self.reasons["rule bot for the rest of the game" if self.actor else "no network"] += 1
                return self.rule_step()
            if not self.my_stores():
                return
            # What the rule bot refreshes before it decides (Bot.trade_step).
            self.refresh_suppliers()
            me, _ = self.call(self.client.me)
            if me:
                self.cash = me.get("balance", self.cash)
            self.learn_limits()
            if not self.suppliers or self.max_duration is None:
                return
            self._fresh = True
            try:
                action, ms = self.decide()
            except Missing as e:
                return self.rule_step(f"missing: {e}")
            except Exception as e:                                        # noqa: BLE001
                return self.rule_step(f"error in observe/act: {type(e).__name__}: {e}")
            self.times.append(ms)
            if ms > self.budget_ms:
                return self.rule_step(f"slow: network step took {ms:.0f} ms (budget {self.budget_ms:.0f})")
            if self.shadow:
                self.stats["shadow"] += 1
                self.fails = 0
                self.rule_step()
                try:
                    self.describe(action, ms, "shadow")
                except Exception as e:                                    # noqa: BLE001
                    self.reasons[f"log: {type(e).__name__}"] += 1
                return
            try:
                self.E.apply_action(self.live, self.seat, action)
            except Exception as e:                                        # noqa: BLE001
                return self.rule_step(f"error in apply: {type(e).__name__}: {e}")
            self._fresh = False
            self.stats["net"] += 1
            self.fails = 0
            # Keep the rule bot's memory usable, should it have to take over later.
            self.prev_inventory = {sid: m.get("usedShelfSpace", 0) for sid, m in self.market.items()}
            self.prev_contracts = dict(self.contracts)
            self.game_end = self.total_ticks or self.game_end
            self.after_step()
            try:
                self.describe(action, ms, "net")
            except Exception as e:                                        # noqa: BLE001
                self.reasons[f"log: {type(e).__name__}"] += 1

    return NetBot


def bidder_class(kind):
    if kind in ("prime", "hive"):                   # ../bot-prime, ../bot-hive (loading them adds their knobs to PARAMS)
        import harness
        return harness.prime_class() if kind == "prime" else harness.hive_class()
    if kind == "strong":
        try:
            sys.path.insert(0, os.path.join(HERE, "..", "bot-strong"))
            from strong_bot import StrongBot
            return StrongBot
        except Exception as e:                                            # noqa: BLE001
            print(f"NET: --bidder strong is not available ({type(e).__name__}: {e}); using our rule bot", flush=True)
    return Bot


def build(client, ckpt, params=None, ticks=None, name=None, log_dir=None, quiet=False, bidder="ours",
          shadow=False, budget_ms=150.0):
    cls = net_bot_class(bidder_class(bidder))
    try:
        bot = cls(client, params, ticks, name, log_dir, quiet)
    except Exception as e:                                                # noqa: BLE001
        if bidder == "ours":
            raise
        print(f"NET: cannot build the {bidder} bidder ({type(e).__name__}: {e}); using our rule bot", flush=True)
        bot = net_bot_class(Bot)(client, params, ticks, name, log_dir, quiet)
    bot.shadow, bot.budget_ms = shadow, float(budget_ms)
    bot.load_network(ckpt)
    return bot


def main():
    ap = argparse.ArgumentParser(description="Spice Rush: the rule bot's auction, the network's trading")
    ap.add_argument("--server", default="http://localhost:8081")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--ckpt", default=os.path.join(HERE, "models", "night1_best.pt"))
    ap.add_argument("--bidder", choices=["ours", "strong", "prime", "hive"], default="ours",
                    help="who bids in the auction: ../bot, ../bot-strong, ../bot-prime or ../bot-hive")
    ap.add_argument("--role", choices=["normal", "blocker"], help="for --bidder hive (default: as the --params file says)")
    ap.add_argument("--shadow", action="store_true", help="the rule bot acts; the network's choices are only logged")
    ap.add_argument("--ticks", type=int, default=int(os.environ.get("SPICERUSH_TICKS") or 0) or None)
    ap.add_argument("--budget-ms", type=float, default=150.0)
    ap.add_argument("--name", help="display name to set in the lobby")
    ap.add_argument("--log-dir")
    ap.add_argument("--params", default=None,
                    help="JSON file of rule bot parameters (auction and fallback trading); default: the bot's own defaults, "
                         "which is what the network is trained beside")
    ap.add_argument("--set", action="append", default=[], metavar="PARAM=VALUE")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--once", action="store_true", help="exit when the game finishes")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    params, role = {}, args.role
    cls = bidder_class(args.bidder)                 # first: bot-prime and bot-hive add their knobs to PARAMS
    if args.params and os.path.exists(args.params):
        data = json.load(open(args.params))
        data = data.get("params", data)             # a file written by rl/hunt.py keeps the settings under "params"
        role = role or data.get("role")
        params = {k: v for k, v in data.items() if k in PARAMS}
    if args.bidder == "hive":
        cls.role = role or "normal"
    for item in args.set:
        key, _, value = item.partition("=")
        params[key] = float(value)
    if args.seed is not None:
        random.seed(args.seed)
    client = GameClient(args.server, args.api_key)
    bot = build(client, args.ckpt, params, args.ticks, args.name, args.log_dir, args.quiet, args.bidder,
                args.shadow, args.budget_ms)
    bot.exit_when_finished = args.once
    try:
        bot.run()
    except KeyboardInterrupt:
        pass
    finally:
        if bot.stats["net"] + bot.stats["shadow"] + bot.stats["fallback"]:
            bot.summary()


if __name__ == "__main__":
    main()
