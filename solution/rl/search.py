#!/usr/bin/env python3
"""Stage 1 of the learning plan: search the bot's parameters in the simulator.

    python search.py                      # search, then write tuned_params.json
    python search.py --compare tuned_params.json --games 400   # tuned vs default, head to head
    python search.py --games 300 --candidate "" --candidate endgame_plan=1 --candidate heat_following=1
                                          # any settings side by side in the same games ("" = defaults)

Method: cross-entropy search. Each generation draws a population of parameter
sets around the current best guess, plays each in many simulated games against
a league of differently-behaving opponents, keeps the best quarter and re-centres
on them. Every candidate in a generation plays the same games (same maps, seeds
and opponents), so differences are due to the parameters and not to luck.

A candidate's result in a game is its houses' average score divided by the
average score of the whole field; a house that ends with no outpost counts as
zero. Games are randomised over the 40-outpost maps, 17-20 houses, 450-550
ticks, both demand settings, and whether the game length is announced.

The league is our own bot with different parameters (see LEAGUE). That is a
real limitation: nothing here says how other teams' bots behave.
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))

# Parameter: (lowest, highest) value searched.
SPACE = {
    "aggression": (0.6, 3.0),
    "pickiness": (0.0, 1.0),
    "reserve_ticks": (1.0, 12.0),
    "value_share": (0.2, 1.0),
    "price_bias": (0.2, 1.0),
    "discount_floor": (0.2, 0.95),
    "rating_goal": (0.0, 0.01),
    "discount_step": (0.005, 0.08),
    "endgame_fraction": (0.01, 0.2),
    "supply_margin": (1.0, 1.15),
    "buffer_ticks": (0.0, 2.0),
    "drill_headroom": (0.0, 0.2),
    "crowd_factor": (1.0, 15.0),
    "usable_capacity": (0.4, 1.0),
}

# Opponents: our bot, made to behave differently.
LEAGUE = {
    "default": {},
    "full-price": {"adaptive_pricing": 0, "price_bias": 1.0},
    "mild-discount": {"adaptive_pricing": 0, "price_bias": 0.8},
    "deep-discount": {"adaptive_pricing": 0, "price_bias": 0.55},
    "hard-bidder": {"aggression": 2.5, "value_share": 1.0, "reserve_ticks": 2},
    "timid-bidder": {"aggression": 0.7},
    "hoarder": {"supply_margin": 1.15, "buffer_ticks": 2.0},
    "picky": {"pickiness": 1.0},
    "grab-early": {"pickiness": 0.0, "aggression": 1.6},
    # Opponents with their own code (solution/bot/opponents.py).
    "all-in": {"persona": "all-in"},
    "sniper": {"persona": "sniper"},
    "deep-discounter": {"persona": "deep-discounter"},
    "high-price": {"persona": "high-price"},
    "drill-hoarder": {"persona": "hoarder"},
}
SEATS = 3      # houses per game that play the candidate


def play(job):
    """One game. job = (list of candidate parameter dicts, seed[, game settings to force]).
    Returns each candidate's relative score."""
    from engine import Settings
    from harness import BotPlayer, load_world, run_game, tick_range, world_names
    candidates, seed, forced = (tuple(job) + ({},))[:3]
    rng = random.Random(seed)
    forty = [k for k in world_names() if len(load_world(k)["stores"]) == 40]
    world = load_world(rng.choice(forty))
    teams = rng.randint(max(17, len(candidates) * SEATS + 4), 20) if len(candidates) * SEATS + 4 <= 20 else 20
    settings = Settings(playing_ticks=rng.randint(*tick_range()), demand_per_customer=rng.choice([1.5, 1.66]))
    for key, value in forced.items():
        setattr(settings, key, value)
    tell = rng.random() < 0.5
    kinds = []
    for index in range(len(candidates)):
        kinds += [("candidate", index)] * SEATS
    while len(kinds) < teams:
        kinds.append(("league", rng.choice(sorted(LEAGUE))))
    rng.shuffle(kinds)

    def make(game, names):
        players = []
        for name, (kind, which) in zip(names, kinds):
            params = candidates[which] if kind == "candidate" else LEAGUE[which]
            player = BotPlayer(game, name, params, tell)
            player.kind, player.which = kind, which
            players.append(player)
        return players
    make.count = teams

    game, players, _ = run_game(world, settings, make, seed=seed)
    owners = {s["owner"] for s in game.stores.values()}
    scores = {p.team: (game.score(p.team) if p.team in owners else 0) for p in players}
    field = sum(scores.values()) / len(scores)
    result = []
    for index in range(len(candidates)):
        mine = [scores[p.team] for p in players if p.kind == "candidate" and p.which == index]
        result.append(sum(mine) / len(mine) / field)
    return result


FIXED = {}     # settings every searched candidate also gets (--fixed)


def to_params(point):
    return dict(FIXED, **{k: lo + x * (hi - lo) for (k, (lo, hi)), x in zip(SPACE.items(), point)})


def forced_settings(args):
    return {"playing_ticks": args.ticks} if args.ticks else {}


def search(args, pool):
    from bot import PARAMS
    rng = random.Random(args.seed)
    mean = [min(1.0, max(0.0, (PARAMS[k] - lo) / (hi - lo))) for k, (lo, hi) in SPACE.items()]
    spread = [0.2] * len(SPACE)
    best = None
    for generation in range(args.generations):
        started = time.time()
        population = [mean[:]] + [[min(1.0, max(0.0, rng.gauss(m, s))) for m, s in zip(mean, spread)]
                                  for _ in range(args.population - 1)]
        seeds = [rng.randrange(10 ** 9) for _ in range(args.games)]
        jobs = [([to_params(point)], seed, forced_settings(args)) for point in population for seed in seeds]
        results = pool.map(play, jobs, chunksize=4)
        fitness = [sum(r[0] for r in results[i * args.games:(i + 1) * args.games]) / args.games
                   for i in range(len(population))]
        ranked = sorted(range(len(population)), key=lambda i: -fitness[i])
        elite = [population[i] for i in ranked[:max(2, args.population // 4)]]
        mean = [sum(p[d] for p in elite) / len(elite) for d in range(len(SPACE))]
        spread = [max(0.03, (sum((p[d] - mean[d]) ** 2 for p in elite) / len(elite)) ** 0.5) for d in range(len(SPACE))]
        best = mean
        print(f"generation {generation + 1}: current centre {fitness[0]:.3f}, best {fitness[ranked[0]]:.3f}, "
              f"elite average {sum(fitness[i] for i in ranked[:len(elite)]) / len(elite):.3f} "
              f"({time.time() - started:.0f}s)", flush=True)
    tuned = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in to_params(best).items()}
    json.dump(tuned, open(os.path.join(HERE, args.out), "w"), indent=1)
    print("tuned parameters (default in brackets):")
    for k, v in tuned.items():
        print(f"  {k:<18} {v!s:<8} ({PARAMS.get(k)})")
    return tuned


def compare(tuned, args, pool):
    """Tuned and default bots in the same games, against the league."""
    seeds = [10 ** 6 + i for i in range(args.games)]
    results = pool.map(play, [([tuned, {}], seed, forced_settings(args)) for seed in seeds], chunksize=4)
    a = [r[0] for r in results]
    b = [r[1] for r in results]
    wins = sum(1 for x, y in zip(a, b) if x > y)
    print(f"head to head over {len(seeds)} games (score relative to the field average):")
    print(f"  tuned   {sum(a) / len(a):.3f}")
    print(f"  default {sum(b) / len(b):.3f}")
    print(f"  tuned ahead in {wins} of {len(seeds)} games")


def side_by_side(args, pool):
    """Any number of settings in the same games against the league, with the spread of the difference."""
    from harness import parse_variant
    candidates = [json.load(open(c)) if c.endswith(".json") else parse_variant(c) for c in args.candidate]
    forced = {}
    if args.elasticity:
        forced["elasticity_k"] = args.elasticity
    if args.ticks:
        forced["playing_ticks"] = args.ticks
    seeds = [args.seed * 10 ** 6 + i for i in range(args.games)]
    results = pool.map(play, [(candidates, seed, forced) for seed in seeds], chunksize=4)
    print(f"{len(seeds)} games, score relative to the field average"
          + (f", forced settings {forced}" if forced else ""))
    base = [r[0] for r in results]
    for index, label in enumerate(args.candidate):
        mine = [r[index] for r in results]
        line = f"  {label or 'default':<44} {sum(mine) / len(mine):.3f}"
        if index:
            diff = [x - y for x, y in zip(mine, base)]
            mean = sum(diff) / len(diff)
            error = (sum((d - mean) ** 2 for d in diff) / max(1, len(diff) - 1) / len(diff)) ** 0.5
            line += (f"   vs first: {mean:+.3f} +/- {error:.3f} (standard error), "
                     f"ahead in {sum(1 for d in diff if d > 0)} of {len(diff)}")
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", type=int, default=32)
    ap.add_argument("--games", type=int, default=16, help="games per candidate per generation (or for --compare)")
    ap.add_argument("--generations", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, min(44, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--out", default="tuned_params.json")
    ap.add_argument("--compare", help="skip the search; compare this parameter file with the defaults")
    ap.add_argument("--candidate", action="append", default=[], metavar="SETTINGS",
                    help="skip the search; play these side by side: PARAM=VALUE[,...] or a JSON file, '' = defaults")
    ap.add_argument("--elasticity", type=float, help="with --candidate: force the reservation-price multiple")
    ap.add_argument("--ticks", type=int, help="force the game length (search, --compare and --candidate)")
    ap.add_argument("--space", help="search only these parameters (comma-separated names from SPACE)")
    ap.add_argument("--fixed", default="", metavar="SETTINGS", help="search: settings every candidate also gets")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "..", "bot"))
    if args.space:
        keep = args.space.split(",")
        for name in list(SPACE):
            if name not in keep:
                del SPACE[name]
    if args.fixed:
        from harness import parse_variant
        FIXED.update(parse_variant(args.fixed))
    with multiprocessing.Pool(args.workers) as pool:
        if args.candidate:
            side_by_side(args, pool)
        elif args.compare:
            compare(json.load(open(args.compare)), args, pool)
        else:
            tuned = search(args, pool)
            args.games = max(args.games, 300)
            compare(tuned, args, pool)


if __name__ == "__main__":
    main()
