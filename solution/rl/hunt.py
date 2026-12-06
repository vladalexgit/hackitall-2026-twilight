#!/usr/bin/env python3
"""Search bot-hive's settings in the competition's format: 20 houses, 40 outposts, about 500 ticks,
two outposts a house, a first-price auction with late bids (sim/harness.auction_round, "timed"),
against rivals modelled on the logged games (sim/field.py). One house per game plays the
candidate, as in the competition; the other 19 are drawn from the field.

    python hunt.py --space auction --generations 20 --out hunt_auction.json      # search
    python hunt.py --compare hunt_auction.json "" --games 2000                   # settings side by side ("" = today's)
    python hunt.py --space trading --fixed hunt_auction.json ...                 # search other knobs on top of a file

Method: cross-entropy search, as search.py. Every candidate of a generation plays the same games
(map, rivals, cash, length). A game's result is the candidate's score over the average score of
the field. What is unknown about the competition is drawn at random: the map (the generated
training maps and the standard ones), starting cash (half the games 100,000, else 50,000 to
200,000), 17 to 20 houses turning up, demand, 480 to 520 ticks, and the mood of the field
(as seen on 6 Dec, tougher, softer).
"""

import argparse
import json
import math
import multiprocessing
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("sim", "bot", "maps", "deep"):
    sys.path.insert(0, os.path.join(HERE, "..", _sub))

BASE = {"bot": "hive", "role": "blocker", "cheap_grab": 0.05}     # what won on Andrei's server on 6 Dec
# knob: (lowest, highest, whole number?)
SPACES = {
    "auction": {
        "block_top": (0, 8, True), "block_spend": (0.45, 0.98, False), "block_worth": (0.2, 1.0, False),
        "cheap_grab": (0.0, 0.15, False), "future_trust": (0.5, 1.0, False), "future_discount": (0.3, 1.1, False),
        "heat_prior": (0.2, 1.4, False), "worth_cap": (0.2, 0.95, False), "market_anchor": (0.1, 0.95, False),
        "prime_shade": (0.4, 1.0, False), "rival_share": (0.3, 1.0, False), "late_rounds": (2, 24, True),
        "late_share": (0.2, 0.95, False), "stretch_reserve": (0.0, 0.4, False), "stretch_worth": (4, 40, False),
        "reserve_ticks": (0.2, 6.0, False), "snipe_jump": (0.01, 0.35, False), "snipe_pad": (1, 2500, False),
    },
    "trading": {
        "rush_share": (0.4, 5.0, False), "jam_ticks": (0, 30, True), "cheap_bump": (0, 3, True),
        "contest_share": (0.02, 0.7, False), "chunk_units": (4, 40, True), "max_chunks": (1, 8, True),
        "dear_ratio": (1.0, 1.5, False), "dear_length": (3, 40, True), "room_share": (0.4, 1.0, False),
        "premium_decay": (0, 15, True), "discount_floor": (0.2, 0.95, False), "discount_step": (0.005, 0.08, False),
        "rating_goal": (0.0, 0.01, False), "endgame_fraction": (0.01, 0.2, False), "supply_margin": (0.9, 1.3, False),
        "buffer_ticks": (0.0, 4.0, False), "max_cash_share": (0.5, 1.0, False),
    },
}
SPACES["all"] = dict(SPACES["auction"], **SPACES["trading"])


def setup(seed):
    """The game of a seed: (world, settings, houses, tell, rivals, mood, seat of the candidate)."""
    import field
    import worlds
    rng, world, _, settings, _ = worlds.draw_setup(seed, "train")
    rng = random.Random(f"hunt-{seed}")
    settings.playing_ticks = rng.randint(480, 520)
    settings.starting_balance = 100000 if rng.random() < 0.5 else \
        int(round(math.exp(rng.uniform(math.log(50000), math.log(200000))), -3))
    houses = rng.choice([20] * 12 + [19] * 5 + [18] * 2 + [17])
    rivals, mood = field.draw_field(rng, houses - 1)
    return world, settings, houses, True, rivals, mood, rng.randrange(houses)


def play(job):
    """One game. job = (candidate settings, seed). Returns (score / field average, place, outposts,
    share of cash paid, mood), or None if the game failed."""
    params, seed = job
    try:
        import field
        import harness
        world, settings, houses, tell, rivals, mood, seat = setup(seed)
        variants = rivals[:seat] + [params] + rivals[seat:]
        game, players, auction = harness.run_game(world, settings, harness.bot_field(houses, variants, tell), seed=seed)
        scores = {p.team: game.score(p.team) for p in players}
        me = players[seat].team
        field_mean = sum(scores.values()) / len(scores)
        place = 1 + sum(1 for v in scores.values() if v > scores[me])
        mine = [s for s in game.stores.values() if s["owner"] == me]
        paid = sum(price for _, winner, price in auction if winner == me) / settings.starting_balance
        top = sum(1 for v in field.potentials(game).values() if v > 0.75) / len(game.stores)
        return (scores[me] / field_mean, place, len(mine), mood, houses, settings.starting_balance, paid, top)
    except Exception as error:                      # a broken game must not stop a night's search
        return ("error", f"{type(error).__name__}: {error}", seed)


def to_params(space, fixed, point):
    out = dict(BASE, **fixed)
    for (key, (lo, hi, whole)), x in zip(space.items(), point):
        value = lo + x * (hi - lo)
        out[key] = int(round(value)) if whole else round(value, 4)
    return out


def centre_of(space, fixed):
    """Where the search starts: the bots' own defaults (or the fixed settings), as points in 0..1."""
    import harness
    defaults = dict(harness.PARAMS)
    harness.hive_class()                            # loading bot-hive adds its knobs and bot-prime's to PARAMS
    from bot import PARAMS
    defaults = dict(PARAMS, **BASE)
    defaults.update(fixed)
    return [min(1.0, max(0.0, (defaults[k] - lo) / (hi - lo))) for k, (lo, hi, _) in space.items()]


def stats(results):
    good = [r for r in results if r and r[0] != "error"]
    n = max(1, len(good))
    mean = sum(r[0] for r in good) / n
    return {"games": len(good), "failed": len(results) - len(good), "score": mean,
            "top3": sum(r[1] <= 3 for r in good) / n, "first": sum(r[1] == 1 for r in good) / n,
            "bottom_half": sum(r[1] > r[4] / 2 for r in good) / n, "outposts": sum(r[2] for r in good) / n}


def search(args, pool, space, fixed):
    rng = random.Random(args.seed)
    mean = centre_of(space, fixed)
    spread = [args.spread] * len(space)
    out = os.path.join(HERE, args.out)
    history = []
    for generation in range(1, args.generations + 1):
        started = time.time()
        population = [mean[:]] + [[min(1.0, max(0.0, rng.gauss(m, s))) for m, s in zip(mean, spread)]
                                  for _ in range(args.population - 1)]
        seeds = [rng.randrange(10 ** 9) for _ in range(args.games)]
        jobs = [(to_params(space, fixed, point), seed) for point in population for seed in seeds]
        results = pool.map(play, jobs, chunksize=2)
        per = [stats(results[i * args.games:(i + 1) * args.games]) for i in range(len(population))]
        # What is ranked: the average score, with a little weight on not finishing in the bottom half.
        fitness = [p["score"] - args.risk * p["bottom_half"] for p in per]
        ranked = sorted(range(len(population)), key=lambda i: -fitness[i])
        elite = [population[i] for i in ranked[:max(4, args.population // 4)]]
        new = [sum(p[d] for p in elite) / len(elite) for d in range(len(space))]
        spread = [max(0.03, (sum((p[d] - new[d]) ** 2 for p in elite) / len(elite)) ** 0.5) for d in range(len(space))]
        mean = [0.3 * m + 0.7 * n for m, n in zip(mean, new)]
        failed = sum(p["failed"] for p in per)
        centre, best = per[0], per[ranked[0]]
        elite_score = sum(per[i]["score"] for i in ranked[:len(elite)]) / len(elite)
        print(f"generation {generation}: centre {centre['score']:.3f} (top3 {centre['top3']:.0%}, bottom half "
              f"{centre['bottom_half']:.0%}), best {best['score']:.3f}, elite {elite_score:.3f}, "
              f"{len(jobs)} games, {failed} failed, {time.time() - started:.0f}s", flush=True)
        if failed:
            print("  first failure:", next(r for r in results if r and r[0] == "error"), flush=True)
        tuned = to_params(space, fixed, mean)
        history.append({"generation": generation, "centre": centre, "best": best, "elite": elite_score})
        json.dump({"params": tuned, "history": history, "space": args.space, "games": args.games,
                   "population": args.population}, open(out, "w"), indent=1)
        print("  centre now: " + ", ".join(f"{k}={tuned[k]}" for k in space), flush=True)
    return to_params(space, fixed, mean)


def load_settings(text):
    """"" = today's settings; a JSON file written by a search, or one that is just the settings; or k=v,k=v.
    Several joined by "+" are merged, later ones winning: hunt_auction.json+hunt_trading.json+block_spend=0.9"""
    if not text:
        return dict(BASE)
    if "+" in text:
        out = {}
        for part in text.split("+"):
            new = load_settings(part)
            out.update(new if not out else {k: v for k, v in new.items() if k not in BASE or part.find(k + "=") >= 0
                                            or BASE[k] != v})
        return out
    if text.endswith(".json"):
        data = json.load(open(text if os.path.isabs(text) else os.path.join(HERE, text)))
        return dict(BASE, **data.get("params", data))
    out = dict(BASE)
    for item in text.split(","):
        key, _, value = item.partition("=")
        out[key] = value if key in ("bot", "role") else int(value) if key == "max_own" else float(value)
    return out


def compare(args, pool):
    """Settings side by side in the same games, with the spread of the difference to the first."""
    candidates = [load_settings(c) for c in args.compare]
    seeds = [7 * 10 ** 8 + args.seed * 10 ** 6 + i for i in range(args.games)]
    results = pool.map(play, [(c, seed) for c in candidates for seed in seeds], chunksize=2)
    print(f"{args.games} games each, score over the field's average")
    base = results[:args.games]
    for index, label in enumerate(args.compare):
        mine = results[index * args.games:(index + 1) * args.games]
        s = stats(mine)
        line = (f"  {label or 'today':<34} {s['score']:.3f}  first {s['first']:.0%}  top3 {s['top3']:.0%}  "
                f"bottom half {s['bottom_half']:.0%}  outposts {s['outposts']:.2f}  failed {s['failed']}")
        if index:
            diff = [a[0] - b[0] for a, b in zip(mine, base) if a and b and a[0] != "error" and b[0] != "error"]
            m = sum(diff) / max(1, len(diff))
            se = (sum((d - m) ** 2 for d in diff) / max(1, len(diff) - 1) / max(1, len(diff))) ** 0.5
            line += f"   vs first: {m:+.3f} +- {se:.3f}"
        print(line)
        good = [r for r in mine if r and r[0] != "error"]
        groups = [(f"field {m}", lambda r, m=m: r[3] == m) for m in ("seen", "tough", "soft")] + [
            ("cash under 80k", lambda r: r[5] < 80000), ("cash 80-120k", lambda r: 80000 <= r[5] <= 120000),
            ("cash over 120k", lambda r: r[5] > 120000),
            ("few top outposts", lambda r: r[7] <= 0.35), ("many top outposts", lambda r: r[7] > 0.35),
            ("paid under 40%", lambda r: r[6] < 0.4), ("paid 40-70%", lambda r: 0.4 <= r[6] < 0.7),
            ("paid 70-85%", lambda r: 0.7 <= r[6] < 0.85), ("paid over 85%", lambda r: r[6] >= 0.85),
            ("one outpost", lambda r: r[2] == 1), ("two outposts", lambda r: r[2] == 2)]
        for name, test in groups:
            part = [r for r in good if test(r)]
            if part:
                p = stats(part)
                print(f"      {name:<18} {p['score']:.3f}  top3 {p['top3']:.0%}  bottom half {p['bottom_half']:.0%}  ({len(part)} games)")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", choices=sorted(SPACES), default="auction")
    ap.add_argument("--only", help="search only these knobs of the space (comma-separated)")
    ap.add_argument("--fixed", default="", help="settings every candidate also gets: a JSON file or k=v,k=v")
    ap.add_argument("--population", type=int, default=48)
    ap.add_argument("--games", type=int, default=64, help="games per candidate per generation, or per setting with --compare")
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--spread", type=float, default=0.18)
    ap.add_argument("--risk", type=float, default=0.2, help="weight of the share of bottom-half finishes in what is ranked")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", default="hunt.json")
    ap.add_argument("--compare", nargs="+", metavar="SETTINGS", help="skip the search; play these side by side")
    ap.add_argument("--export", nargs=2, metavar=("SETTINGS", "FILE"),
                    help="write settings as a --params file for bot-hive / bot-prime (knobs only) and stop")
    args = ap.parse_args()
    if args.export:
        import harness
        harness.hive_class()
        from bot import PARAMS
        knobs = {k: v for k, v in load_settings(args.export[0]).items() if k in PARAMS}
        json.dump(knobs, open(args.export[1], "w"), indent=1)
        print(f"{len(knobs)} knobs written to {args.export[1]}; role: {load_settings(args.export[0]).get('role', 'normal')}")
        return
    os.environ["SIM_AUCTION"] = "timed"             # before the workers start: they inherit it
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=400) as pool:
        if args.compare:
            return compare(args, pool)
        space = SPACES[args.space]
        if args.only:
            space = {k: space[k] for k in args.only.split(",")}
        fixed = {k: v for k, v in load_settings(args.fixed).items() if k not in BASE or args.fixed} if args.fixed else {}
        tuned = search(args, pool, space, fixed)
        print("tuned settings:", json.dumps(tuned))


if __name__ == "__main__":
    main()
