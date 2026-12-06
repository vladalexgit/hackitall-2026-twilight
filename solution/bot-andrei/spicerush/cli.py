"""Command-line entry point for the Spice Rush autonomous house bot."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time

from .client import GameClient
from .config import BotConfig
from .coordinator import Coordinator
from .state import WorldState


def _env(key: str, default: str) -> str:
    val = os.environ.get(key, "").strip()
    return val or default


def build_parser() -> argparse.ArgumentParser:
    d = BotConfig()
    p = argparse.ArgumentParser(prog="spicerush", description="Spice Rush autonomous trading house bot")
    p.add_argument("--server", default=_env("SPICERUSH_SERVER", "http://localhost:8080"),
                   help="Game server base URL (env SPICERUSH_SERVER)")
    p.add_argument("--api-key", default=_env("SPICERUSH_API_KEY", ""),
                   help="Team API key (required; env SPICERUSH_API_KEY)")
    p.add_argument("--display-name", default=_env("SPICERUSH_DISPLAY_NAME", ""),
                   help="Optional display name set during LOBBY")
    p.add_argument("--playing-ticks", type=int, default=d.playing_ticks,
                   help="Exact playingTicks if announced (0 = auto-infer from server contract cap)")
    p.add_argument("--expected-ticks", type=int, default=d.expected_auction_ticks,
                   help="Expected playingTicks used during AUCTION when --playing-ticks is 0")
    p.add_argument("--max-duration-fraction", type=float, default=d.max_duration_fraction)
    p.add_argument("--cancel-penalty", type=int, default=d.cancel_penalty_percent)
    p.add_argument("--demand-per-customer", type=float, default=d.demand_per_customer)
    p.add_argument("--elasticity-k", type=float, default=d.demand_elasticity_k)
    p.add_argument("--fulfillment-target", type=float, default=d.fulfillment_target)
    p.add_argument("--fulfillment-reward", type=float, default=d.fulfillment_reward_scale)
    p.add_argument("--stockout-penalty", type=float, default=d.stockout_penalty_scale)
    p.add_argument("--rating-delta-scale", type=float, default=d.rating_delta_scale)
    p.add_argument("--keep-alive", action="store_true",
                   help="Stay running across FINISHED -> LOBBY resets for multi-round tournaments")
    p.add_argument("--log-level", default=_env("SPICERUSH_LOG_LEVEL", "info"),
                   choices=["debug", "info", "warn", "warning", "error"])
    return p


BOOTSTRAP_RETRY_S = 60.0     # how long to keep retrying the first contact with the server


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    level = {"debug": logging.DEBUG, "info": logging.INFO, "warn": logging.WARNING,
             "warning": logging.WARNING, "error": logging.ERROR}[args.log_level.lower()]
    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d %(levelname)-5s %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("spicerush")

    if not args.api_key.strip():
        log.error("--api-key (or SPICERUSH_API_KEY) is required")
        return 1

    d = BotConfig()
    cfg = BotConfig(
        display_name=args.display_name.strip(),
        playing_ticks=args.playing_ticks,
        expected_auction_ticks=args.expected_ticks,
        tick_interval_ms=d.tick_interval_ms,
        max_duration_fraction=args.max_duration_fraction,
        cancel_penalty_percent=args.cancel_penalty,
        demand_per_customer=args.demand_per_customer,
        demand_elasticity_k=args.elasticity_k,
        fulfillment_target=args.fulfillment_target,
        fulfillment_reward_scale=args.fulfillment_reward,
        stockout_penalty_scale=args.stockout_penalty,
        rating_delta_scale=args.rating_delta_scale,
        min_rating=d.min_rating,
        max_rating=d.max_rating,
        keep_alive=args.keep_alive,
    )

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        log.info("received signal %d; shutting down", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    client = GameClient(args.server, args.api_key)
    state = WorldState()
    coord = Coordinator(cfg, client, state, stop_event)

    log.info("starting Spice Rush autonomous bot server=%s keepAlive=%s", args.server, cfg.keep_alive)
    # The server answers 409 GAME_RESET while a game is being reset or created, and may be
    # briefly unreachable or busy; none of that is a reason to give up. Retry for a while
    # (without end under --keep-alive); a wrong API key or any other refusal still exits.
    deadline = time.monotonic() + BOOTSTRAP_RETRY_S
    delay = 0.25
    while True:
        try:
            coord.bootstrap()
            break
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            transient = (getattr(exc, "code", None) == "GAME_RESET" or status is None
                         or status == 429 or status >= 500)
            if not transient or stop_event.is_set() or (not cfg.keep_alive and time.monotonic() >= deadline):
                log.error("failed to bootstrap bot: %s", exc)
                client.close()
                return 1
            log.warning("bootstrap failed, retrying in %.2fs: %s", delay, exc)
            stop_event.wait(delay)
            delay = min(2.0, delay * 2)

    if state.snapshot().phase == "FINISHED" and not cfg.keep_alive:
        log.info("active game is already FINISHED; exiting (pass --keep-alive to wait for the next game)")
        client.close()
        return 0

    try:
        coord.run()
    finally:
        stop_event.set()
        client.close()
    log.info("bot shut down cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
