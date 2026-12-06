#!/usr/bin/env python3
"""Every bot on every map of the evaluation set (solution/maps/evaluation-set), in the simulator.

    python evalset.py --games 4 --workers 26 --out evalset_results.json
    python evalset.py --report evalset_results.json          # print the tables again

Each map is played with the game its manifest suggests (number of houses,
outposts per house, demand per customer) for `--ticks` ticks. The seats of a
game are filled by going round the entries in random order, so every bot gets
the same number of houses as far as the number of houses allows. A bot's
result in a game is its houses' average score divided by the field's average;
a house that ends with no outpost counts as zero.
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.join(HERE, "..", "maps", "evaluation-set")
sys.path.insert(0, os.path.join(HERE, "..", "bot"))
sys.path.insert(0, os.path.join(HERE, "..", "rl"))

ENTRIES = {
    "ours": {},
    "ours, slot bidding": {"slot_bidding": 1},
    "ours, fixed discount": {"adaptive_pricing": 0, "price_bias": 0.2},
    "ours, pricing tuned for 500": "tuned_pricing_500.json",
    "diana": {"bot": "diana"},
    "diana-improved": {"bot": "diana-improved"},
    "monopoly-pricer": {"bot": "monopoly-pricer"},
    "cheap-drill-hoarder": {"bot": "cheap-drill-hoarder"},
    "deep-discounter": {"persona": "deep-discounter"},
    "sniper": {"persona": "sniper"},
    "all-in": {"persona": "all-in"},
    "high-price": {"persona": "high-price"},
}


def manifest():
    return json.load(open(os.path.join(SET, "manifest.json")))


def load_map(file):
    """A map of the evaluation set as a simulator world."""
    import yaml
    with zipfile.ZipFile(os.path.join(SET, file)) as z:
        stores = yaml.safe_load(z.read("stores.yaml"))["stores"]
        zones = yaml.safe_load(z.read("zones.yaml"))["zones"]
        suppliers = yaml.safe_load(z.read("suppliers.yaml"))["suppliers"]
    ids = {s["name"]: i + 1 for i, s in enumerate(stores)}
    return {"stores": [{"id": ids[s["name"]], "name": s["name"], "shelf": s.get("shelfCapacity")} for s in stores],
            "zones": [{"id": i + 1, "name": z["name"], "population": z["population"],
                       "storeIds": [ids[n] for n in z.get("stores") or []]} for i, z in enumerate(zones)],
            "suppliers": [{"id": i + 1, "name": s["name"], "price": s["pricePerUnit"],
                           "capacity": s["capacityPerTick"]} for i, s in enumerate(suppliers)]}


def params_of(name):
    value = ENTRIES[name]
    return json.load(open(os.path.join(HERE, "..", "rl", value))) if isinstance(value, str) else value


def play(job):
    row, seed, ticks = job
    from engine import Settings
    from harness import make_player, run_game
    rng = random.Random(seed)
    game_spec = row["suggestedGame"]
    houses = game_spec["houses"]
    settings = Settings(playing_ticks=ticks, demand_per_customer=game_spec["demandPerCustomer"],
                        max_stores_per_team=game_spec["auctionMaxStoresPerTeam"])
    names = list(ENTRIES)
    kinds = []
    while len(kinds) < houses:
        rng.shuffle(names)
        kinds += names[:houses - len(kinds)]
    rng.shuffle(kinds)

    def make(game, teams):
        players = []
        for team, kind in zip(teams, kinds):
            player = make_player(game, team, params_of(kind), True)
            player.entry = kind
            players.append(player)
        return players
    make.count = houses
    try:
        game, players, _ = run_game(load_map(row["file"]), settings, make, seed=seed)
    except Exception as error:                          # one broken game must not lose the whole run
        return {"map": row["mapName"], "error": f"{type(error).__name__}: {error}"}
    owners = {s["owner"] for s in game.stores.values()}
    scores = {p.team: (game.score(p.team) if p.team in owners else 0) for p in players}
    field = sum(scores.values()) / len(scores) or 1.0
    result = {}
    for kind in set(kinds):
        mine = [scores[p.team] for p in players if p.entry == kind]
        result[kind] = sum(mine) / len(mine) / field
    return {"map": row["mapName"], "seed": seed, "relative": result}


def report(results, rows):
    by_map = {r["mapName"]: r for r in rows}
    good = [r for r in results if "relative" in r]
    failed = [r for r in results if "error" in r]
    print(f"{len(good)} games on {len({r['map'] for r in good})} maps; {len(failed)} failed")
    for r in failed[:5]:
        print("  failed:", r["map"], r["error"][:150])

    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    def table(title, key):
        groups = sorted({key(by_map[r["map"]]) for r in good})
        print(f"\n{title}\n{'entry':<30}" + "".join(f"{str(g):>8}" for g in groups) + f"{'all':>8}")
        lines = []
        for name in ENTRIES:
            cells = [mean([r["relative"][name] for r in good if name in r["relative"] and key(by_map[r["map"]]) == g])
                     for g in groups]
            overall = mean([r["relative"][name] for r in good if name in r["relative"]])
            lines.append((overall, f"{name:<30}" + "".join(f"{c:>8.2f}" for c in cells) + f"{overall:>8.2f}"))
        for _, line in sorted(lines, reverse=True):
            print(line)

    table("Score relative to the field, by outposts allowed per house", lambda m: m["suggestedGame"]["auctionMaxStoresPerTeam"])
    table("... by number of houses", lambda m: m["suggestedGame"]["houses"])
    table("... by demand per customer", lambda m: m["suggestedGame"]["demandPerCustomer"])
    table("... by number of drills", lambda m: m["stats"]["drills"])
    table("... by drill capacity relative to peak demand", lambda m: m["stats"].get("supplyToPeakDemand"))
    # Who is best on each map.
    wins = {name: 0 for name in ENTRIES}
    maps = sorted({r["map"] for r in good})
    for name_of_map in maps:
        per = {name: mean([r["relative"][name] for r in good if r["map"] == name_of_map and name in r["relative"]])
               for name in ENTRIES}
        per = {k: v for k, v in per.items() if v == v}
        wins[max(per, key=per.get)] += 1
    print("\nMaps on which each entry has the best average:")
    for name, count in sorted(wins.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<30}{count:>4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=4, help="games per map")
    ap.add_argument("--ticks", type=int, default=500)
    ap.add_argument("--workers", type=int, default=26)
    ap.add_argument("--maps", type=int, help="only the first N maps")
    ap.add_argument("--out", default="evalset_results.json")
    ap.add_argument("--report", help="print the tables for a results file and exit")
    args = ap.parse_args()
    rows = manifest()
    if args.report:
        return report(json.load(open(args.report)), rows)
    chosen = rows[:args.maps] if args.maps else rows
    jobs = [(row, 5 * 10 ** 6 + 1000 * index + g, args.ticks) for index, row in enumerate(chosen) for g in range(args.games)]
    # Longest games first (many houses), so the pool does not end on a few slow ones.
    jobs.sort(key=lambda j: -j[0]["suggestedGame"]["houses"])
    with multiprocessing.Pool(args.workers) as pool:
        results = pool.map(play, jobs, chunksize=1)
    json.dump(results, open(args.out, "w"))
    report(results, rows)


if __name__ == "__main__":
    main()
