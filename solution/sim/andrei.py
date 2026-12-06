"""Andrei's bot (solution/bot-andrei, package `spicerush`) as a player in the simulator.

His code is not modified. His Coordinator is given `FakeClient` in place of his GameClient
(same methods, returning his own model types built by his own `from_dict` parsers from
server-shaped JSON), and is fed the events of harness.tick_events through his own
`_handle_event`, which is what his run() loop calls for every event of the stream. His
run() loop, its timers and the event-stream thread are never started.

The auction is the harness's simplified model: `limit` returns the ceiling his
`decide_auction_bid` computes for the open round (`max_willing_bid`, the "ceiling=" of his
log line). His bid steps and timing inside a round are not exercised.

The clock his modules read is replaced by a simulated one (2 s per tick, 10 s per auction
round), so nothing here depends on wall time and games are deterministic.
"""

import dataclasses
import importlib
import logging
import os
import sys

from engine import RuleError

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "bot-andrei")
PACKAGE = "spicerush"
TICK_SECONDS = 2.0
ROUND_SECONDS = 10.0
_loaded = None


class Clock:
    """Stands in for the `time` module inside his package: simulated seconds."""

    now = 1_000_000.0

    def monotonic(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        pass


CLOCK = Clock()


class Modules:
    pass


def _is_his(name):
    return name == PACKAGE or name.startswith(PACKAGE + ".")


def modules():
    """His modules, loaded once and kept out of sys.modules.

    Other bot folders hold a package with the same name, so whatever `spicerush` was loaded
    before is put back afterwards and his copy lives only in the object returned here.
    """
    global _loaded
    if _loaded is None:
        saved = {name: sys.modules.pop(name) for name in list(sys.modules) if _is_his(name)}
        sys.path.insert(0, ROOT)
        try:
            m = Modules()
            for part in ("models", "config", "client", "state", "valuation", "coordinator"):
                setattr(m, part, importlib.import_module(f"{PACKAGE}.{part}"))
            mine = [mod for name, mod in sys.modules.items() if _is_his(name)]
        finally:
            sys.path.remove(ROOT)
            for name in list(sys.modules):
                if _is_his(name):
                    del sys.modules[name]
            sys.modules.update(saved)
        for mod in mine:                                    # his timers and timestamps read this clock
            if hasattr(mod, "time"):
                mod.time = CLOCK
        level = os.environ.get("ANDREI_SIM_LOG")            # e.g. INFO to see his decisions
        logging.getLogger(PACKAGE).setLevel(getattr(logging, level.upper()) if level else logging.CRITICAL)
        if level:
            logging.basicConfig(format="%(message)s")
        _loaded = m
    return _loaded


def error_code(message, status):
    """The server's error code for an engine rule violation (his handling keys on .code)."""
    text = message.lower()
    if "wrong phase" in text:
        return "WRONG_PHASE"
    if "insufficient balance" in text:
        return "INSUFFICIENT_BALANCE"
    if "contract budget" in text:
        return "CONTRACT_LIMIT_REACHED"
    if "does not own" in text or "not your" in text:
        return "FORBIDDEN"
    if "not found" in text:
        return "NOT_FOUND"
    if status == 409:
        return "CONFLICT"
    return "VALIDATION_ERROR"


class FakeClient:
    """His GameClient's interface, answered from a simulated game."""

    def __init__(self, game, team, sim_client, mods):
        self.game, self.team, self.sim, self.m = game, team, sim_client, mods
        self.writes = {"contracts": 0, "cancels": 0, "prices": 0, "rejected": 0}

    def _call(self, method, path, fn, *args):
        try:
            return fn(*args)
        except RuleError as e:
            self.writes["rejected"] += 1
            raise self.m.client.APIError(method, path, e.status, error_code(e.message, e.status), e.message) from None

    # ---- reads
    def get_me(self):
        return self.m.models.TeamInfo.from_dict(self.sim.me())

    def get_game_state(self):
        data = self.sim.game_state()
        data["teamDisplayNames"] = {t: t for t in self.game.teams}      # how he counts the houses
        return self.m.models.GameStateResponse.from_dict(data)

    def get_store_detail(self, store_id):
        mm = self.m.models
        s = self.game.stores.get(store_id)
        if s is None:
            raise self.m.client.APIError("GET", f"/stores/{store_id}", 404, "NOT_FOUND", "not found")
        data = self.sim.store(store_id)
        if s["owner"] == self.team:                                       # the owner also sees stock and price
            slot = {"productCategory": mm.PRODUCT_CATEGORY, "qualityTier": mm.QUALITY_TIER}
            data["inventory"] = [dict(slot, quantity=s["stock"])] if s["stock"] else []
            data["pricing"] = [dict(slot, price=s["price"])] if s["price"] else []
        return mm.StoreDetailResponse.from_dict(data)

    def get_suppliers(self):
        return [self.m.models.Supplier.from_dict(item) for item in self.sim.suppliers()]

    def get_leaderboard(self):
        rows = sorted(self.sim.leaderboard(), key=lambda r: -r["score"])
        return [self.m.models.LeaderboardEntry.from_dict(r) for r in rows]

    # ---- writes
    def can_bid_now(self):
        return True

    def place_bid(self, round_id, amount, cooldown_ms=500):
        pass                                                              # the harness runs the auction

    def set_display_name(self, display_name):
        pass

    def submit_contract(self, req):
        body = req.to_payload()
        self._call("POST", "/contracts", self.game.sign, self.team, body["supplierId"], body["storeId"],
                   body["quantityPerTick"], body["offeredPrice"], body["durationTicks"])
        self.writes["contracts"] += 1

    def cancel_contract(self, contract_id):
        self._call("DELETE", f"/contracts/{contract_id}", self.game.cancel, self.team, int(contract_id))
        self.writes["cancels"] += 1

    def set_pricing(self, store_id, price):
        self._call("PUT", f"/stores/{store_id}/pricing", self.game.set_price, self.team, int(store_id), price)
        self.writes["prices"] += 1

    def close(self):
        pass


class AndreiPlayer:
    """His bot, driven by the harness (same interface as harness.BotPlayer)."""

    def __init__(self, game, team, params=None, tell_ticks=True):
        from harness import SimClient
        m = self.m = modules()
        s = game.settings
        options = dict(playing_ticks=s.playing_ticks if tell_ticks else 0)
        fields = {f.name: f.type for f in dataclasses.fields(m.config.BotConfig)}
        for key, value in (params or {}).items():           # his own BotConfig fields, e.g. expected_auction_ticks
            if key not in fields:
                raise ValueError(f"unknown option {key} for bot=andrei")
            options[key] = int(value) if isinstance(getattr(m.config.BotConfig, key), int) else float(value)
        self.game, self.team = game, team
        self.label = "andrei" + "".join(f",{k}={v}" for k, v in (params or {}).items())
        self.cfg = m.config.BotConfig(**options)
        self.client = FakeClient(game, team, SimClient(game, team), m)
        self.state = m.state.WorldState()
        self.errors = []                                    # exceptions his loop would have logged and survived
        player = self

        class Coordinator(m.coordinator.Coordinator):
            def _safe(self, fn):
                try:
                    return fn()
                except Exception as exc:                    # as his own _safe, but remembered for checks
                    player.errors.append(repr(exc))
                    m.coordinator.log.warning("step error: %s", exc)
                    return None

        import threading
        self.coord = Coordinator(self.cfg, self.client, self.state, threading.Event())
        self.rounds = 0
        self.seen_done = set()                              # contracts already reported as expired/cancelled
        self.reasons = {}                                   # round id -> (ceiling, reason) of his decision
        self._clock()
        self.coord.bootstrap()                              # identifies the house, learns map, drills, shelves

    def _clock(self):
        CLOCK.now = 1_000_000.0 + self.rounds * ROUND_SECONDS + self.game.tick * TICK_SECONDS

    def _event(self, name, data):
        mm = self.m.models
        if name == "tick":
            return mm.SSEEvent(tick=mm.TickEvent.from_dict(data))
        if name == "auction":
            return mm.SSEEvent(auction=mm.AuctionEvent.from_dict(data))
        if name == "market":
            # The server lists what is on each shelf; the harness only gives the total.
            slot = {"productCategory": mm.PRODUCT_CATEGORY, "qualityTier": mm.QUALITY_TIER}
            stores = [dict(st, inventory=st.get("inventory") if st.get("inventory") is not None else
                           ([dict(slot, quantity=st["usedShelfSpace"])] if st.get("usedShelfSpace") else []))
                      for st in data.get("stores") or ()]
            return mm.SSEEvent(market=mm.MarketEvent.from_dict(dict(data, stores=stores)))
        if name == "contracts":
            if "expired" not in data and "cancelled" not in data:
                gone = {"EXPIRED": [], "CANCELLED": []}
                for c in self.game.contracts.values():
                    if c["team"] == self.team and c["status"] in gone and c["id"] not in self.seen_done:
                        self.seen_done.add(c["id"])
                        gone[c["status"]].append(c["id"])
                data = dict(data, expired=gone["EXPIRED"], cancelled=gone["CANCELLED"])
            return mm.SSEEvent(contracts=mm.ContractsEvent.from_dict(data))
        if name == "zone-stats":
            return mm.SSEEvent(zone_stats=mm.ZoneStatsEvent.from_dict(data))
        return None

    def _refresh(self):
        """What his loop does after every closed round and on reconnect: balance, owners, phase."""
        self.coord._safe(self.coord._refresh_me)
        self.coord._safe(lambda: self.coord._sync_world(force_details=False))

    # ---- the harness's interface
    def limit(self, event):
        self.rounds = max(self.rounds, int(event["roundId"]))
        self._clock()
        self._refresh()
        self.coord._handle_event(self._event("auction", dict(event)))    # his own bid goes to a no-op
        action = self.m.valuation.decide_auction_bid(self.cfg, self.state.snapshot())
        if action is None or action.round_id != event["roundId"]:
            return 0
        self.reasons[action.round_id] = (int(action.max_willing_bid), action.reason)
        return int(action.max_willing_bid)

    def round_closed(self, event):
        self._clock()
        self.coord._handle_event(self._event("auction", dict(event)))    # resyncs and arms the price shield

    def start_trading(self):
        self._clock()
        self._refresh()
        self.coord._safe(self.coord._check_phase_immediate)              # sees PLAYING at tick 0: first orders

    def on_tick(self, events):
        self._clock()
        for name, data in events:
            ev = self._event(name, data)
            if ev is not None:
                self.coord._handle_event(ev)                # trades when the tick's three frames are in
        snap = self.state.snapshot()
        if snap.phase == "PLAYING" and snap.tick > self.coord.last_processed_playing_tick:
            self.coord._safe(self.coord._step_playing)      # his fallback when a frame is missing
