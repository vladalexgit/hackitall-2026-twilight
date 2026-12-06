"""Diana's bots (solution/bot-diana and the bots built on it) as players in the simulator.

Which one is chosen by the harness's "bot" setting: diana, diana-improved,
monopoly-pricer or cheap-drill-hoarder (see FOLDERS).

Her bot is not modified: it talks to `FakeApi`, which answers the same HTTP
paths as the real server from the simulated game, and it is fed the same
events. Its network threads are never started and its thread pool is replaced
by one that runs calls in place, so games stay deterministic.

As for our own bot in harness.py, the auction is the simplified model: the
player states the most it would pay (her bot's `W`) and the harness decides who
wins. Her bid timing (late "shots", locking a round) is not exercised here.
"""

import importlib.util
import logging
import os
import re
import sys
import time

from engine import RuleError

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = {"diana": "bot-diana", "diana-improved": "bot-diana-improved",
           "monopoly-pricer": "bot-monopoly-pricer", "cheap-drill-hoarder": "bot-cheap-drill-hoarder"}
_modules = {}


def module(kind="diana"):
    """(bot module, its spice.api module) for one of her bots.

    Every folder has its own bot.py and its own `spice` package, under the same names (and
    ours is also called bot.py). Each is loaded under a private name; its `spice` modules are
    taken out of sys.modules again so that the next folder gets its own copies.
    """
    if kind not in _modules:
        root = os.path.join(HERE, "..", FOLDERS[kind])
        saved = {name: sys.modules.pop(name) for name in list(sys.modules)
                 if name == "spice" or name.startswith("spice.")}
        sys.path.insert(0, root)
        try:
            name = "diana_bot_" + kind.replace("-", "_")
            spec = importlib.util.spec_from_file_location(name, os.path.join(root, "bot.py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            api = sys.modules["spice.api"]
        finally:
            sys.path.remove(root)
            for name in list(sys.modules):
                if name == "spice" or name.startswith("spice."):
                    del sys.modules[name]
            sys.modules.update(saved)
        logging.getLogger().setLevel(logging.CRITICAL)
        for name in list(logging.root.manager.loggerDict):
            if name.startswith(("spice", "bot", "diana")):
                logging.getLogger(name).setLevel(logging.CRITICAL)
        _modules[kind] = (mod, api)
    return _modules[kind]


class InPlacePool:
    """Stands in for her ThreadPoolExecutor: runs each call at once, in the caller's thread."""

    class Done:
        def __init__(self, value):
            self.value = value

        def result(self, timeout=None):
            return self.value

    def submit(self, fn, *args, **kwargs):
        return self.Done(fn(*args, **kwargs))

    def map(self, fn, items):
        return [fn(item) for item in items]

    def shutdown(self, *args, **kwargs):
        pass


class FakeApi:
    """The server's HTTP interface, answered from a simulated game."""

    rtt = 0.0
    prefix = ""

    def __init__(self, game, team, client, result_class):
        self.game, self.team, self.client, self.Result = game, team, client, result_class

    def _reply(self, status, data):
        now = time.monotonic()
        return self.Result(status, data, {}, 0.0, now, now)

    def request(self, method, path, body=None, timeout=None, retries=None):
        g, c = self.game, self.client
        try:
            if method == "GET":
                if path == "/teams/me":
                    return self._reply(200, c.me())
                if path == "/game/state":
                    return self._reply(200, c.game_state())
                if path == "/suppliers":
                    return self._reply(200, c.suppliers())
                if path == "/leaderboard":
                    return self._reply(200, c.leaderboard())
                m = re.fullmatch(r"/stores/(\d+)", path)
                if m:
                    return self._reply(200, c.store(int(m.group(1))))
            elif method == "PUT":
                m = re.fullmatch(r"/stores/(\d+)/pricing", path)
                if m:
                    g.set_price(self.team, int(m.group(1)), int(body["price"]))
                    return self._reply(200, {})
            elif method == "POST":
                if path == "/contracts":
                    offer = body.get("offeredPrice")
                    if offer is None:
                        offer = g.suppliers[body["supplierId"]]["price"]
                    cid = g.sign(self.team, body["supplierId"], body["storeId"], int(body["quantityPerTick"]),
                                 int(offer), int(body["durationTicks"]))
                    return self._reply(201, {"contractId": cid})
                if path == "/auction/bid":
                    return self._reply(409, {"error": "the simulator runs the auction itself"})
            elif method == "DELETE":
                m = re.fullmatch(r"/contracts/(\d+)", path)
                if m:
                    return self._reply(200, {"refund": g.cancel(self.team, int(m.group(1)))})
        except RuleError as e:
            return self._reply(e.status, {"error": e.message})
        except KeyError:
            return self._reply(404, {"error": "not found"})
        return self._reply(404, {"error": f"no such path {method} {path}"})

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body, **kw):
        return self.request("POST", path, body=body, **kw)

    def put(self, path, body, **kw):
        return self.request("PUT", path, body=body, **kw)

    def delete(self, path, **kw):
        return self.request("DELETE", path, **kw)


class DianaPlayer:
    """Her bot, driven by the harness (same interface as harness.BotPlayer)."""

    def __init__(self, game, team, params=None, tell_ticks=True, kind="diana"):
        from harness import SimClient
        mod, api = module(kind)
        args = ["--server", "http://sim.invalid", "--api-key", "sim", "--log-level", "error"]
        if tell_ticks:
            args += ["--playing-ticks", str(game.settings.playing_ticks)]
        for key, value in (params or {}).items():           # her own command-line options, e.g. snipe_margin
            args += ["--" + key.replace("_", "-"), str(value)]

        class Bot(mod.Bot):
            def learned_path(self):                         # what real games taught her bot must not leak in
                return os.path.join(HERE, "no-such-file.json")

            def save_learned(self):
                pass

        self.game, self.team = game, team
        self.label = kind + "".join(f",{k}={v}" for k, v in (params or {}).items())
        self.bot = Bot(mod.parse_args(args))
        self.bot.api = FakeApi(game, team, SimClient(game, team), api.Result)
        self.bot.trader.pool = InPlacePool()
        self.bot.refresh_state(reload_world=True)           # learns the map and enters the AUCTION phase

    def limit(self, event):
        self.bot.handle("auction", dict(event))
        rnd = self.bot.auction.rounds.get(event["roundId"])
        limits = rnd.limits if rnd is not None else None
        return int(limits["W"]) if limits else 0

    def round_closed(self, event):
        self.bot.handle("auction", dict(event))

    def start_trading(self):
        self.bot.refresh_state()                            # sees PLAYING: signs its opening contracts

    def on_tick(self, events):
        for name, data in events:
            self.bot.handle(name, data)
        if self.bot.pending_tick is not None:               # her fallback when an event is missing
            self.bot.run_decision()
