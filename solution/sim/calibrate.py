#!/usr/bin/env python3
"""Does the simulated auction look like the logged ones? Prints, for the logged 40-outpost games
and for simulated games against sim/field.py, the same tables: price by part of the auction and
outpost potential, outposts left unsold, and what the houses paid for their outposts.

    python calibrate.py [--games 48] [--mood seen] [--workers 24] LOG_FOLDER...
"""

import argparse
import multiprocessing
import os
import random
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("sim", "bot", "maps", "deep", "game-logs"):
    sys.path.insert(0, os.path.join(HERE, "..", _sub))

PARTS = ((0, 0.125), (0.125, 0.5), (0.5, 0.75), (0.75, 1.01))
BANDS = ((0, 0.5), (0.5, 0.75), (0.75, 1.01))


def simulate(job):
    seed, mood = job
    os.environ["SIM_AUCTION"] = "timed"
    import field
    import harness
    import worlds
    rng, world, _, settings, _ = worlds.draw_setup(seed, "train")
    rng = random.Random(f"calibrate-{seed}")
    settings.playing_ticks, settings.starting_balance = 20, 100000        # only the auction matters here
    houses = rng.choice([20, 20, 19, 19, 16])
    rivals, _ = field.draw_field(rng, houses - 3, mood)
    # As on Andrei's server: three of ours among them.
    ours = [{"bot": "prime"}, {"bot": "hive", "role": "blocker", "cheap_grab": 0.05}, {"bot": "hive", "cheap_grab": 0.05}]
    variants = rivals + ours
    rng.shuffle(variants)
    game, players, auction = harness.run_game(world, settings, harness.bot_field(houses, variants, True), seed=seed)
    rel = field.potentials(game)
    order = {name: i for i, (name, _, _) in enumerate(auction)}
    rounds = []
    sold = {name: (winner, price) for name, winner, price in auction}
    # run_game does not return the order of unsold rounds; they are few, so sold rounds keep their rank.
    n = len(game.stores)
    for i, (name, winner, price) in enumerate(auction):
        rounds.append({"round": i * n / max(1, len(auction)), "rel": rel[name], "price": price, "winner": winner})
    return {"rounds": rounds, "n": n, "unsold": n - len(auction), "houses": houses,
            "top": sum(1 for v in rel.values() if v > 0.75) / n}


def table(title, games):
    print(f"\n== {title}: {len(games)} games, unsold per game {sorted(g['unsold'] for g in games)}")
    print(f"  {'part':10s} " + " ".join(f"{c:>26s}" for c in ("potential <0.5", "0.5-0.75", ">0.75")))
    for a, b in PARTS:
        cells = []
        for lo, hi in BANDS:
            v = sorted(r["price"] / 1000 for g in games for r in g["rounds"]
                       if r["winner"] and a <= r["round"] / g["n"] < b and lo <= r["rel"] < hi)
            if v:
                q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
                cells.append(f"{q(0.25):4.1f} {q(0.5):4.1f} {q(0.75):4.1f} max {v[-1]:3.0f} n{len(v)}")
            else:
                cells.append("-")
        print(f"  {a:4.2f}-{b:4.2f}  " + " ".join(f"{c:>26s}" for c in cells))
    first, second, count = [], [], []
    for g in games:
        won = {}
        for r in g["rounds"]:
            if r["winner"]:
                won.setdefault(r["winner"], []).append(r["price"] / 1000)
        count += [len(v) for v in won.values()] + [0] * (g["houses"] - len(won))
        first += [max(v) for v in won.values()]
        second += [min(v) for v in won.values() if len(v) > 1]
    share = lambda k: sum(1 for c in count if c == k) / max(1, len(count))
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else 0
    print(f"  houses with 0 / 1 / 2 outposts: {share(0):.0%} / {share(1):.0%} / {share(2):.0%};  dearer outpost "
          f"quartiles {q(first, .25):.0f}k {q(first, .5):.0f}k {q(first, .75):.0f}k;  cheaper one {q(second, .25):.1f}k "
          f"{q(second, .5):.1f}k {q(second, .75):.1f}k")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--mood", default="seen")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    if args.logs:
        import auctions
        logged = []
        for folder in args.logs:
            g = auctions.load(folder)
            rs = g["rounds"]
            logged.append({"rounds": [{"round": r["round"], "rel": r["rel"], "price": r["price"], "winner": r["winner"]}
                                      for r in rs], "n": len(rs), "unsold": sum(1 for r in rs if not r["winner"]),
                           "houses": len(g["houses"])})
        table("logged", logged)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for mood in args.mood.split(","):
            games = pool.map(simulate, [(900 + i, mood) for i in range(args.games)])
            # The logged maps had 9 top outposts in 40; compare maps of that kind, and show the rest apart.
            table(f"simulated, field as {mood}, maps with at most 35% top outposts", [g for g in games if g["top"] <= 0.35])
            if mood == "seen":
                table(f"simulated, field as {mood}, maps with more top outposts", [g for g in games if g["top"] > 0.35])


if __name__ == "__main__":
    main()
