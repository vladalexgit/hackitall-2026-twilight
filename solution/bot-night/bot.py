#!/usr/bin/env python3
"""Spice Rush bot "night": ../bot-hive exactly as it won on Andrei's server in the night of 6 Dec.

    python3 bot.py --server http://HOST:8080 --api-key KEY [--ticks 500]

Blocker role with the opener (up to 5% of cash for a first outpost), default settings, and
WITHOUT the two supply rules added after the 03:00 game: it does not stay away from a drill
that queued its contracts, and it does not limit itself to a share of a drill in the opening
ticks. That is the bot that finished first at 02:30 (3.18M) and at 03:00 (1.87M).

No tuned settings from the night's search (that is ../bot-king). Options of ../bot-hive still
apply on top: --role normal, --set NAME=VALUE, --params FILE, --cancel-trick off, --friends.

The code is ../bot-hive, ../bot-prime and ../bot; the two rules are switched off through their
own settings rather than cut out, so those folders must sit next to this one.
"""

import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("hive_bot", os.path.join(HERE, "..", "bot-hive", "bot.py"))
hive = importlib.util.module_from_spec(_spec)
sys.modules["hive_bot"] = hive
_spec.loader.exec_module(hive)
base = hive.base

NIGHT = {
    "cheap_grab": 0.05,     # the opener, as played at 02:30 and 03:00
    "jam_ticks": 0,         # 0 = never avoid a drill that queued us
    "rush_share": 99,       # so large that the opening-ticks share never binds
}
unknown = [k for k in NIGHT if k not in base.PARAMS]
if unknown:
    sys.exit(f"bot-night: settings unknown to the bot code: {', '.join(unknown)}")
base.PARAMS.update(NIGHT)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--role", choices=["normal", "blocker"], default="blocker")
    own, rest = ap.parse_known_args()
    hive.Hive.role = own.role
    sys.argv = [sys.argv[0]] + rest
    base.Bot = hive.Hive
    base.main()


if __name__ == "__main__":
    main()
