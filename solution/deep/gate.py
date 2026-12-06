#!/usr/bin/env python3
"""The gate for the network: does it trade better than bot-prime in the competition's format?

    .venv/bin/python gate.py --ckpt ckpt/w1_best.pt --settings ../rl/snap/auction_0810.json --games 400 --workers 24

Every game is played twice with the same map, rivals, cash and auction order (rl/hunt.py's
games: 17-20 houses, 40 outposts, about 500 ticks, the server's kind of auction, rivals from
sim/field.py). One house is ours. In the first game bot-hive plays it with the given settings;
in the second the same bot-hive bids and the network trades. Reported: both scores over the
field's average and the difference with its standard error.
"""

import argparse
import multiprocessing
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rl"))


def job(args):
    path, settings_text, seed, greedy = args
    try:
        import env as E
        import hunt
        import selfplay
        params = hunt.load_settings(settings_text)
        world, settings, houses, tell, rivals, mood, seat = hunt.setup(seed)
        out = []
        for ours in ({"kind": "rule", "params": params}, {"kind": "net", "net": "a", "bidder": params}):
            seats = [{"kind": "rule", "params": r} for r in rivals]
            seats.insert(seat, ours)
            policies = {"a": selfplay.actor(path)} if ours["kind"] == "net" else None
            game = E.play_game(world, settings, seats, seed, tell, policies, params, greedy=greedy)
            scores = game["scores"]
            out.append((scores[seat] * len(scores) / max(1.0, sum(scores)), game["paid"][seat] / settings.starting_balance))
        return (out[0][0], out[1][0], out[0][1], out[1][1], mood, settings.starting_balance)
    except Exception as error:
        return ("error", f"{type(error).__name__}: {error}", seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--settings", default="", help="bot-hive's settings: a JSON file of rl/hunt.py, k=v,k=v, or empty for today's")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--first-seed", type=int, default=8 * 10 ** 8)
    ap.add_argument("--sample", action="store_true")
    args = ap.parse_args()
    os.environ["SIM_AUCTION"] = "timed"
    os.environ.setdefault("DEEP_BASE", "prime")
    settings = os.path.abspath(args.settings) if args.settings.endswith(".json") else args.settings
    jobs = [(os.path.abspath(args.ckpt), settings, args.first_seed + i, not args.sample) for i in range(args.games)]
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=50) as pool:
        results = pool.map(job, jobs, chunksize=1)
    good = [r for r in results if r[0] != "error"]
    bad = [r for r in results if r[0] == "error"]
    if bad:
        print(f"{len(bad)} games failed, first: {bad[0]}")
    if not good:
        return

    def line(name, part):
        n = len(part)
        rule = sum(r[0] for r in part) / n
        net = sum(r[1] for r in part) / n
        diff = [r[1] - r[0] for r in part]
        m = sum(diff) / n
        se = (sum((d - m) ** 2 for d in diff) / max(1, n - 1) / n) ** 0.5
        ahead = sum(d > 0 for d in diff)
        print(f"  {name:<16} bot-hive {rule:.3f}   network trading {net:.3f}   difference {m:+.3f} +- {se:.3f}   "
              f"network ahead in {ahead} of {n}")

    print(f"{args.ckpt} with settings '{args.settings or 'today'}', {len(good)} games (score over the field's average)")
    line("all games", good)
    for mood in ("seen", "tough", "soft"):
        part = [r for r in good if r[4] == mood]
        if part:
            line(f"field {mood}", part)
    for name, test in (("paid under 60%", lambda r: r[2] < 0.6), ("paid 60-85%", lambda r: 0.6 <= r[2] < 0.85),
                       ("paid over 85%", lambda r: r[2] >= 0.85)):
        part = [r for r in good if test(r)]
        if part:
            line(name, part)


if __name__ == "__main__":
    main()
