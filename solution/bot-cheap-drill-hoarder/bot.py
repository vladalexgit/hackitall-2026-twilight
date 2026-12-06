#!/usr/bin/env python3
"""Spice Rush bot, "Cheap-Drill Hoarder" strategy (pure Python 3 standard library, no dependencies).

Same machinery as bot-diana with the supply side changed: it takes the cheapest drills'
capacity from the first tick with the longest contracts it can pay for and keeps renewing
it, limited to what its outposts can sell. See README.md.

    python3 bot.py --server http://localhost:8080 --api-key <team key> [--playing-ticks N]

The bot runs unattended across consecutive games: it identifies in LOBBY, bids in
AUCTION, trades in PLAYING, and after FINISHED waits for the next game.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spice.api import Api, ClockSync, SseStream  # noqa: E402
from spice.auction import Auction  # noqa: E402
from spice.trader import Trader  # noqa: E402
from spice.world import PRICE_MAX, Params, World  # noqa: E402

log = logging.getLogger("spice.bot")
HERE = os.path.dirname(os.path.abspath(__file__))


class Bot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.api = Api(cfg.server, cfg.api_key)
        self.clock = ClockSync()
        self.params = Params()
        self.apply_overrides()
        self.world = World(self.params)
        self.auction = Auction(self)
        self.trader = Trader(self)
        self.q = queue.Queue()
        self.sse = SseStream(self.api, self.q)
        self.team = None
        self.balance = None
        self.phase = None
        self.tick = 0
        self.game_key = None
        self.next_poll = 0.0
        self.next_identify = 0.0
        self.fast_poll_until = 0.0
        self.pending_tick = None
        self.tick_fallback = None
        self.last_tick_at = None
        self.tick_gaps = []
        self.learned = self.load_learned()
        self.finished_logged = False
        self.shelves_loaded = False
        self.next_geometry = 0.0
        self.last_clock_sample = 0.0

    # ------------------------------------------------------------- settings
    def apply_overrides(self):
        c, p = self.cfg, self.params
        for attr, val in (("dpc", c.demand_per_customer), ("k", c.elasticity_k),
                          ("cancel_penalty", c.cancel_penalty), ("contract_fraction", c.contract_fraction),
                          ("fulfil_target", c.fulfil_target), ("fulfil_reward", c.fulfil_reward),
                          ("stockout_penalty", c.stockout_penalty), ("rating_scale", c.rating_scale),
                          ("min_rating", c.min_rating), ("max_rating", c.max_rating)):
            if val is not None:
                setattr(p, attr, val)
        if c.playing_ticks:
            p.playing_ticks = int(c.playing_ticks)
            p.playing_ticks_exact = True

    def learned_path(self):
        return os.path.join(HERE, "learned.json")

    def load_learned(self):
        try:
            with open(self.learned_path()) as f:
                return json.load(f).get(self.cfg.server, {})
        except (OSError, ValueError):
            return {}

    def save_learned(self):
        try:
            data = {}
            try:
                with open(self.learned_path()) as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
            data[self.cfg.server] = self.learned
            with open(self.learned_path(), "w") as f:
                json.dump(data, f, indent=1)
        except OSError as e:
            log.debug("could not persist learned settings: %r", e)

    def assumed_ticks(self):
        """Game length used wherever the real value is not (yet) known."""
        p = self.params
        if p.playing_ticks:
            return int(p.playing_ticks)
        if self.learned.get("playing_ticks"):
            return int(self.learned["playing_ticks"])
        return int(self.cfg.default_ticks)

    # --------------------------------------------------------------- helpers
    def refresh_me(self):
        res = self.api.get("/teams/me", timeout=3.0)
        self.clock.add(res)
        if res.ok and isinstance(res.data, dict):
            self.team = res.data.get("teamName") or self.team
            self.balance = int(res.data.get("balance") or 0)
            return True
        if res.status in (401, 403):
            log.error("authentication failed (%s): check --api-key", res.status)
        return False

    def refresh_state(self, reload_world=False):
        res = self.api.get("/game/state", timeout=3.0)
        self.clock.add(res)
        if not res.ok or not isinstance(res.data, dict):
            return None
        st = res.data
        changed = self.world.load_state(st)
        if changed or reload_world or not self.shelves_loaded:
            self.load_shelves()
        if self.world.stores and not self.world.has_links() and time.monotonic() >= self.next_geometry:
            self.next_geometry = time.monotonic() + 5.0
            self.load_geometry()
        key = (st.get("gameName"), st.get("mapId"))
        phase = st.get("phase")
        tick = int(st.get("tick") or 0)
        if self.game_key is not None and key != self.game_key and phase in ("LOBBY", "AUCTION"):
            log.info("game changed: %s -> %s", self.game_key, key)
            self.new_game()
        self.game_key = key
        self.set_phase(phase, tick, st)
        return st

    def load_shelves(self):
        todo = [s for s in self.world.stores.values() if not s.shelf]
        if not todo:
            self.shelves_loaded = bool(self.world.stores)
            return

        def get(s):
            return s, self.api.get("/stores/%d" % s.id, timeout=3.0)

        ok = True
        for s, res in self.trader.pool.map(get, todo):
            if res.ok and isinstance(res.data, dict):
                s.shelf = int(res.data.get("shelfCapacity") or 0)
            else:
                ok = False
        self.shelves_loaded = ok and bool(self.world.stores)

    def load_geometry(self):
        """Fallback for servers whose /game/state has no storeIds per zone: the map
        geometry names the zones of every store (and its shelf size)."""
        res = self.api.get("/game/map", timeout=3.0)
        data = res.data.get("data") if res.ok and isinstance(res.data, dict) else None
        rows = (data.get("stores") or data.get("stores-geo") or []) if isinstance(data, dict) else []
        if not rows:
            res = self.api.get("/player/assets/stores-geo.json", timeout=3.0)
            rows = res.data if res.ok and isinstance(res.data, list) else []
        found = 0
        for g in rows:
            st = self.world.by_name.get(g.get("name")) if isinstance(g, dict) else None
            if st is None:
                continue
            if self.world.add_links(st.id, g.get("zones")):
                found += 1
            if not st.shelf and g.get("shelfCapacity"):
                st.shelf = int(g["shelfCapacity"])
        if found:
            log.info("zone links for %d stores taken from the map geometry (not in /game/state)", found)
            if self.auction.active:
                self.auction.prepare()
        else:
            log.warning("no store-zone links available yet: stores cannot be valued")

    def load_suppliers(self):
        res = self.api.get("/suppliers", timeout=3.0)
        if res.ok:
            self.world.load_suppliers(res.data)

    def load_team_count(self):
        res = self.api.get("/leaderboard", timeout=3.0)
        if res.ok and isinstance(res.data, list):
            self.world.team_count = len(res.data)

    def set_price(self, sid, price):
        res = self.api.put("/stores/%d/pricing" % sid,
                           {"productCategory": "PRODUCE", "qualityTier": "STANDARD", "price": int(price)},
                           timeout=2.5)
        if not res.ok:
            log.warning("price update for store %s failed: %s %s", sid, res.status, res.error)
        return res.ok

    def read_own_prices(self, state):
        for s in (state or {}).get("stores") or []:
            if s.get("owner") == self.team and s.get("pricing"):
                for pr in s["pricing"]:
                    if pr.get("productCategory") == "PRODUCE":
                        self.trader.controller(s["id"]).price = int(pr.get("price"))

    # ------------------------------------------------------------ lifecycle
    def new_game(self):
        log.info("=== new game: resetting per-game state ===")
        self.auction.reset()
        self.trader.reset()
        self.params.max_duration = None
        if not self.params.playing_ticks_exact:
            self.params.playing_ticks = None
        self.finished_logged = False
        self.pending_tick = None
        self.tick_fallback = None
        self.last_tick_at = None
        self.tick = 0

    def set_phase(self, phase, tick=None, state=None):
        if phase is None:
            return
        old = self.phase
        if tick is not None:
            if old == "PLAYING" and phase == "PLAYING" and tick + 1 < self.tick:
                log.info("tick went backwards (%s -> %s): new game", self.tick, tick)
                self.new_game()
                old = None
            self.tick = tick
        if phase == old:
            return
        order = {"LOBBY": 0, "AUCTION": 1, "PLAYING": 2, "FINISHED": 3}
        if old is not None and order.get(phase, 0) < order.get(old, 0):
            self.new_game()
        self.phase = phase
        log.info("phase: %s -> %s (tick %s)", old, phase, self.tick)
        if phase == "LOBBY":
            self.next_identify = 0.0
        elif phase == "AUCTION":
            self.refresh_me()
            self.load_suppliers()
            self.load_team_count()
            self.load_shelves()
            self.auction.prepare()
            log.info("auction settings: %s | teams=%d stores=%d | assumed game length %d ticks",
                     self.auction.settings, self.world.team_count, len(self.world.stores), self.assumed_ticks())
        elif phase == "PLAYING":
            self.start_playing(state)
        elif phase == "FINISHED":
            self.on_finished()

    def start_playing(self, state):
        self.last_tick_at = time.monotonic()
        self.refresh_me()
        self.trader.cash = self.balance
        if state is None:
            st = self.api.get("/game/state", timeout=3.0)
            state = st.data if st.ok else None
            if state:
                self.world.load_state(state)
        self.read_own_prices(state)
        if not self.world.suppliers:
            self.load_suppliers()
        self.load_shelves()
        mine = self.trader.my_store_ids()
        log.info("PLAYING started at tick %s: balance=%s stores=%s", self.tick, self.balance,
                 [self.world.stores[s].name for s in mine])
        if not mine:
            log.warning("we own no store in this game - nothing to trade")
            return
        if self.tick == 0:
            # sign the opening contracts before the first tick so they deliver at tick 2
            for sid in mine:
                c = self.trader.controller(sid)
                c.inv = 0
                c.rating = self.world.stores[sid].rating
            self.trader.contracts = {}
            self.trader.market_tick = 0
            self.trader.decide(0)

    def on_finished(self):
        if self.finished_logged:
            return
        self.finished_logged = True
        res = self.api.get("/leaderboard", timeout=3.0)
        if res.ok and isinstance(res.data, list):
            for i, e in enumerate(res.data):
                mark = " <== us" if e.get("teamName") == self.team else ""
                log.info("FINAL #%d %-24s score=%-9s balance=%-9s revenue=%-9s %s%s", i + 1, e.get("teamName"),
                         e.get("score"), e.get("balance"), e.get("totalRevenue"),
                         e.get("classificationStatus") or "", mark)
        if self.tick > 0:
            self.learned["playing_ticks"] = int(self.tick)
            if self.tick_gaps:
                gaps = sorted(self.tick_gaps)
                self.learned["tick_seconds"] = round(gaps[len(gaps) // 2], 3)
            self.save_learned()
        log.info("game finished at tick %s - waiting for the next game", self.tick)

    def on_store_won(self, store):
        """Price a freshly won store out of the market until it has stock: a store with
        willing customers and an empty shelf takes the stock-out rating penalty."""
        if self.set_price(store.id, PRICE_MAX):
            self.trader.controller(store.id).price = PRICE_MAX

    def after_round_closed(self):
        self.fast_poll_until = time.monotonic() + 4.0
        self.next_poll = 0.0

    # --------------------------------------------------------------- events
    def handle(self, name, data):
        if name == "_connected":
            log.info("event stream connected")
            self.refresh_state()
            return
        if name == "_disconnected":
            log.warning("event stream disconnected - reconnecting")
            return
        if name == "heartbeat" or not isinstance(data, dict):
            return
        if name == "tick":
            tick = int(data.get("tick") or 0)
            phase = data.get("phase")
            now = time.monotonic()
            if phase == "PLAYING" and self.phase == "PLAYING" and tick == self.tick + 1 and self.last_tick_at:
                self.tick_gaps.append(now - self.last_tick_at)
                self.tick_gaps = self.tick_gaps[-30:]
                self.params.tick_seconds = sorted(self.tick_gaps)[len(self.tick_gaps) // 2]
            self.last_tick_at = now
            self.set_phase(phase, tick)
            if phase in ("PLAYING", "FINISHED"):
                self.trader.on_tick(data)
            if phase == "PLAYING":
                if self.trader.last_decided is None or tick > self.trader.last_decided:
                    self.pending_tick = tick
                    self.tick_fallback = now + max(0.12, min(0.35, 0.25 * self.params.tick_seconds))
            elif phase == "FINISHED":
                self.pending_tick = None
                self.tick_fallback = None
        elif name == "zone-stats":
            self.trader.on_zone_stats(data, self.tick)
        elif name == "market":
            self.trader.on_market(data, self.tick)
        elif name == "contracts":
            self.trader.on_contracts(data, self.tick)
            if self.pending_tick is not None and self.trader.market_tick == self.pending_tick:
                self.run_decision()
        elif name == "auction":
            if self.phase in (None, "LOBBY", "FINISHED"):
                self.refresh_state(reload_world=True)
            was_leading = {r.id for r in self.auction.rounds.values() if r.leader == self.team}
            self.auction.on_event(data)
            rid = data.get("roundId")
            rnd = self.auction.rounds.get(rid)
            if rnd is not None and rid in was_leading and rnd.leader != self.team and rnd.status == "OPEN":
                self.auction.note_outbid(rnd)

    def run_decision(self):
        t = self.pending_tick
        self.pending_tick = None
        self.tick_fallback = None
        if t is None or self.phase != "PLAYING":
            return
        try:
            if self.trader.market_tick != t:
                self.refresh_inventory()
            self.trader.decide(t)
        except Exception:
            log.exception("decision for tick %s failed", t)

    def refresh_inventory(self):
        """Fallback when the market event for this tick did not arrive in time."""
        for sid in self.trader.my_store_ids():
            res = self.api.get("/stores/%d" % sid, timeout=2.0)
            if res.ok and isinstance(res.data, dict):
                c = self.trader.controller(sid)
                c.inv = sum(int(i.get("quantity") or 0) for i in res.data.get("inventory") or [])
                c.rating = float(res.data.get("rating") or c.rating or 0)

    # ----------------------------------------------------------------- loop
    def poll(self, now):
        phase = self.phase
        if phase in (None, "LOBBY"):
            if now >= self.next_identify:
                self.next_identify = now + 4.0
                if self.refresh_me() and self.team:
                    pass
            self.refresh_state()
            if self.phase == "LOBBY" and not self.world.suppliers:
                self.load_suppliers()
            self.next_poll = now + 1.5
        elif phase == "AUCTION":
            open_rounds = [r for r in self.auction.rounds.values() if r.status == "OPEN"]
            self.refresh_state()
            if not open_rounds or now < self.fast_poll_until:
                self.next_poll = now + 0.12
            else:
                self.next_poll = now + 2.0
        elif phase == "PLAYING":
            # watchdog: ticks should arrive continuously
            gap = now - (self.last_tick_at or now)
            limit = max(6.0, 4.0 * self.params.tick_seconds)
            if self.last_tick_at is None or gap > limit:
                self.refresh_state()
                if self.last_tick_at is not None and gap > 2 * limit and self.sse.connected:
                    log.warning("no tick for %.1fs - restarting the event stream", gap)
                    self.last_tick_at = now
                    self.sse.kick()
            self.next_poll = now + 2.0
        else:  # FINISHED
            self.refresh_state()
            self.next_poll = now + 2.0
        if now - self.last_clock_sample > 20.0 and self.phase in ("LOBBY", "AUCTION"):
            self.last_clock_sample = now

    def run(self):
        log.info("connecting to %s", self.cfg.server)
        while not self.refresh_me():
            time.sleep(2.0)
        log.info("identified as %r (balance %s)", self.team, self.balance)
        self.clock.calibrate(self.api)
        self.refresh_state(reload_world=True)
        self.load_suppliers()
        self.load_team_count()
        self.sse.start()
        while True:
            now = time.monotonic()
            wake = self.next_poll
            if self.phase == "AUCTION":
                aw = self.auction.next_wakeup()
                if aw is not None:
                    wake = min(wake, aw)
            if self.tick_fallback is not None:
                wake = min(wake, self.tick_fallback)
            timeout = max(0.0, min(1.0, wake - now))
            try:
                name, data = self.q.get(timeout=timeout) if timeout > 0 else self.q.get_nowait()
            except queue.Empty:
                name = None
            try:
                if name is not None:
                    self.handle(name, data)
                now = time.monotonic()
                if self.phase == "AUCTION":
                    self.auction.on_timer(now)
                if self.tick_fallback is not None and now >= self.tick_fallback:
                    self.run_decision()
                if now >= self.next_poll and self.q.empty():
                    self.poll(now)
            except Exception:
                log.exception("unexpected error in main loop (continuing)")
                time.sleep(0.05)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Spice Rush trading bot: Cheap-Drill Hoarder")
    ap.add_argument("--server", default=os.environ.get("SPICE_SERVER", "http://localhost:8080"))
    ap.add_argument("--api-key", default=os.environ.get("SPICE_API_KEY"))
    ap.add_argument("--playing-ticks", type=int, default=None,
                    help="game length announced by the organisers (strongly recommended)")
    ap.add_argument("--default-ticks", type=int, default=int(os.environ.get("SPICERUSH_TICKS") or 500),
                    help="game length assumed during the auction when nothing else is known")
    ap.add_argument("--pref-duration", type=int, default=0,
                    help="longest contract to sign on a hoard drill, in ticks (0 = the server's cap)")
    ap.add_argument("--cheap-spread", type=int, default=1,
                    help="drills priced within this much of the cheapest one are hoarded too")
    ap.add_argument("--hoard-extra", type=float, default=0.10,
                    help="capacity to hold beyond planned sales, as a fraction of them")
    ap.add_argument("--snipe-margin", type=float, default=0.35,
                    help="seconds before the auction deadline for the last bid (plus 2x RTT)")
    ap.add_argument("--demand-per-customer", type=float, default=None)
    ap.add_argument("--elasticity-k", type=float, default=None)
    ap.add_argument("--cancel-penalty", type=int, default=None)
    ap.add_argument("--contract-fraction", type=float, default=None)
    ap.add_argument("--fulfil-target", type=float, default=None)
    ap.add_argument("--fulfil-reward", type=float, default=None)
    ap.add_argument("--stockout-penalty", type=float, default=None)
    ap.add_argument("--rating-scale", type=float, default=None)
    ap.add_argument("--min-rating", type=float, default=None)
    ap.add_argument("--max-rating", type=float, default=None)
    ap.add_argument("--lock-params", action="store_true",
                    help="do not re-estimate demand parameters from observed sales")
    ap.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    ap.add_argument("--log-file", default=None, help="also write a DEBUG log to this file")
    cfg = ap.parse_args(argv)
    if not cfg.api_key:
        ap.error("--api-key (or SPICE_API_KEY) is required")
    return cfg


def main(argv=None):
    cfg = parse_args(argv)
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-7s %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(getattr(logging, cfg.log_level.upper()))
    ch.setFormatter(fmt)
    root.addHandler(ch)
    log_file = cfg.log_file
    if log_file is None:
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        log_file = os.path.join(HERE, "logs", "bot-%s-%d.log" % (time.strftime("%Y%m%d-%H%M%S"), os.getpid()))
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)
    try:
        Bot(cfg).run()
    except KeyboardInterrupt:
        log.info("stopped by user")


if __name__ == "__main__":
    main()
