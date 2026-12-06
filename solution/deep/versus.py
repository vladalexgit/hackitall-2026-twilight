#!/usr/bin/env python3
"""The network against the best other bots we have, in simulated games of the expected final format.

    .venv/bin/python versus.py --ckpt models/night1_best.pt --games 132 --ticks 500

Every game: 40 outposts, 20 houses, `--ticks` ticks, on a map of `--split` (eval = the 100-map
evaluation set, the default; standard; train - see worlds.py). SEATS houses each for the
network and for every entry in ENTRIES; the remaining seats are drawn from the
league of rl/search.py. Reported per entry: average score relative to the field
average (a house with no outpost counts as 0) and its average finishing place.
"""

import argparse
import multiprocessing
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEATS = 2
NETWORKS = ["network", "network, Diana's bidding"]     # the second: her bot bids, the network trades
ENTRIES = {
    "our rule bot (defaults)": {},
    "our rule bot, slot bidding": {"slot_bidding": 1},
    "our rule bot, fixed discount": {"adaptive_pricing": 0, "price_bias": 0.2},
    "Diana's bot": {"bot": "diana"},
    "Diana's bot, improved": {"bot": "diana-improved"},
    "Diana's monopoly pricer": {"bot": "monopoly-pricer"},
    "Diana's cheap-drill hoarder": {"bot": "cheap-drill-hoarder"},
    "deep-discounter": {"persona": "deep-discounter"},
    "sniper": {"persona": "sniper"},
    "quality bot": {"bot": "quality"},
}
OPTIONAL = {"strong bot": "strong", "Andrei's bot": "andrei"}     # added by entries() if sim/<name>.py imports


def entries():
    import selfplay
    extra = selfplay.optional_bots()
    return dict(ENTRIES, **{label: extra[name] for label, name in OPTIONAL.items() if name in extra})


def job(args):
    path, seed, ticks, greedy, split = args
    import env as E
    import selfplay
    ENTRIES = entries()
    rng, world, _, settings, tell = E.draw_setup(seed, split)
    settings.playing_ticks = ticks
    teams = 20
    league = selfplay.rule_league()
    # More entries than fit: each game draws as many as fit, so all play equally often on average.
    playing = rng.sample(NETWORKS + list(ENTRIES), min(len(ENTRIES) + len(NETWORKS), teams // SEATS))
    kinds = []
    for name in playing:
        kinds += [name] * SEATS
    while len(kinds) < teams:
        kinds.append("league:" + rng.choice(sorted(league)))
    rng.shuffle(kinds)
    seats = []
    for k in kinds:
        if k == "network":
            seats.append({"kind": "net", "net": "a"})
        elif k == NETWORKS[1]:
            seats.append({"kind": "net", "net": "a", "bidder": {"bot": "diana"}})
        elif k in ENTRIES:
            seats.append({"kind": "rule", "params": ENTRIES[k]})
        else:
            seats.append({"kind": "rule", "params": league[k[7:]]})
    out = E.play_game(world, settings, seats, seed, tell, {"a": selfplay.actor(path)}, selfplay.base_params(), greedy=greedy)
    scores = out["scores"]
    field = sum(scores) / len(scores)
    order = sorted(range(teams), key=lambda i: -scores[i])
    place = {i: n + 1 for n, i in enumerate(order)}
    result = {}
    for name in playing:
        mine = [i for i, k in enumerate(kinds) if k == name]
        result[name] = (sum(scores[i] for i in mine) / len(mine) / field, sum(place[i] for i in mine) / len(mine),
                        min(place[i] for i in mine))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "models", "night1_best.pt"))
    ap.add_argument("--games", type=int, default=132)
    ap.add_argument("--ticks", type=int, default=500)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--first-seed", type=int, default=4 * 10 ** 6)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--split", choices=["eval", "standard", "train"], default="eval",
                    help="eval = the 100-map evaluation set (never trained on); standard = the hand-written maps")
    args = ap.parse_args()
    jobs = [(os.path.abspath(args.ckpt), args.first_seed + i, args.ticks, not args.sample, args.split) for i in range(args.games)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(job, jobs, chunksize=1)
    print(f"{args.games} games on {args.split} maps, {args.ticks} ticks, 20 houses, {SEATS} houses per entry")
    print(f"{'entry':<34}{'vs field':>10}{'+-':>7}{'avg place':>11}{'a house in top 3':>18}{'games':>7}")
    names = [n for n in NETWORKS + list(entries()) if any(n in r for r in results)]
    for name in sorted(names, key=lambda n: -np.mean([r[n][0] for r in results if n in r])):
        played = [r[name] for r in results if name in r]
        rel = np.array([r[0] for r in played])
        print(f"{name:<34}{rel.mean():>10.3f}{rel.std() / len(rel) ** 0.5:>7.3f}"
              f"{np.mean([r[1] for r in played]):>11.1f}"
              f"{np.mean([r[2] <= 3 for r in played]):>17.0%}{len(played):>7}")


if __name__ == "__main__":
    main()
