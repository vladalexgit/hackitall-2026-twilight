#!/usr/bin/env python3
"""Put a bot into the auctions of the logged games: what would it have bought, and for how much?

    python replay.py [--as "Diana 2"] [--repeat 3] SETTINGS [SETTINGS ...] -- LOG_FOLDER [LOG_FOLDER ...]

SETTINGS as for rl/hunt.py: "" (today's bot-hive), a JSON file of a search, or k=v,k=v.

The map, the drills, the order of the outposts and every other house's bids are those of the
log. Our bot takes the place of one house (by default each house of ours in that game in
turn). In every round it sees the highest bid that stood 0.3 s before the end, sends its one
late bid, and wins if that beats every logged bid, the last-instant ones included. The other
houses bid what they bid in the real game, as long as they still have the money and a free
slot in this replay; they do not react to us beyond that. After the auction the game is played
out in the simulator, with bot-prime trading for every other house, and the result is our
score over the field's average.

This is the check on the settings found against simulated rivals (sim/field.py): here the
rivals' bids are real.
"""

import argparse
import glob
import json
import multiprocessing
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _sub in ("sim", "bot", "maps", "deep", "game-logs", "rl"):
    sys.path.insert(0, os.path.join(HERE, "..", _sub))

VISIBLE = 0.3          # a bid placed later than this many seconds before the end is not seen when we bid


def load(folder):
    """(world, settings, house names, rounds of auctions.load, potentials by outpost name)."""
    import auctions
    from engine import Settings
    base = os.path.dirname(glob.glob(os.path.join(folder, "**", "db"), recursive=True)[0])
    status = json.load(open(os.path.join(base, "game.json")))["status"]
    data = json.load(open(os.path.join(base, "world.json")))
    # Which outposts a tribe buys from: the database's table (the older world.json files lack it).
    ids = {s["id"] for s in data["stores"]}
    members = {}
    for row in auctions.rows(os.path.join(base, "db", "zone_stores.csv")):
        if int(row["STORE_ID"]) in ids:
            members.setdefault(int(row["ZONE_ID"]), []).append(int(row["STORE_ID"]))
    zones = [{"id": z["id"], "name": z["name"], "population": z["population"], "storeIds": sorted(members[z["id"]])}
             for z in data["state"]["zones"] if members.get(z["id"])]
    world = {"key": os.path.basename(folder.rstrip("/")),
             "stores": [{"id": s["id"], "name": s["name"], "shelf": s["shelfCapacity"]} for s in data["stores"]],
             "zones": zones,
             "suppliers": [{"id": s["id"], "name": s["name"], "price": s["pricePerUnit"], "capacity": s["capacityPerTick"]}
                           for s in data["suppliers"]]}
    settings = Settings(playing_ticks=status["playingTicks"], starting_balance=status["startingBalance"],
                        max_stores_per_team=status["auctionMaxStoresPerTeam"],
                        demand_per_customer=status["demandPerCustomer"], elasticity_k=status["demandElasticityK"],
                        fulfillment_target=status["fulfillmentTarget"], fulfillment_reward=status["fulfillmentRewardScale"],
                        stockout_penalty=status["stockoutPenaltyScale"], rating_delta_scale=status["ratingDeltaScale"],
                        initial_rating=status["initialRating"], min_rating=status["minRating"], max_rating=status["maxRating"],
                        cancel_penalty_percent=status["contractCancelPenaltyPercent"],
                        max_contract_fraction=status["maxContractDurationFraction"])
    names = [t["name"] for t in status["participatingTeams"]]
    log = auctions.load(folder)
    by_id = {str(s["id"]): s["name"] for s in data["stores"]}
    rounds = [dict(r, name=by_id[str(r["store"])]) for r in log["rounds"]]
    return world, settings, names, rounds


def play(job):
    folder, house, params, seed = job
    try:
        import harness
        world, settings, names, rounds = load(folder)
        seat = names.index(house)
        bought = []

        def round_fn(game, players, event, settings, rng, overpay=0.25, mode=None):
            r = rounds[event["roundId"] - 1]
            me = players[seat]
            owned = {}
            for s in game.stores.values():
                if s["owner"]:
                    owned[s["owner"]] = owned.get(s["owner"], 0) + 1
            cap = settings.max_stores_per_team
            real = [e for e in r["bids"] if e["team"] != house and e["team"] in game.teams
                    and owned.get(e["team"], 0) < cap and e["amount"] <= game.teams[e["team"]]["cash"]]
            seen = [e for e in real if e["left"] > VISIBLE]
            stand = max(seen, key=lambda e: e["amount"]) if seen else None
            high, leader = (int(stand["amount"]), stand["team"]) if stand else (0, None)
            rival = max(real, key=lambda e: e["amount"]) if real else None
            bid = 0
            if owned.get(house, 0) < cap:
                limit = min(int(me.limit(event)), game.teams[house]["cash"])
                if limit > high:
                    bid = min(int(me.late_bid(dict(event, currentHighBid=high, currentLeader=leader), high, leader)), limit)
            closed = dict(event, status="CLOSED", winOutcome="NO_BIDS")
            winner = price = None
            if bid > high and (rival is None or bid > rival["amount"]):
                winner, price = house, bid
                bought.append((r["round"] + 1, round(r["rel"], 2), price, int(rival["amount"]) if rival else 0))
            elif rival:
                winner, price = rival["team"], int(rival["amount"])
            if winner:
                store = next(s for s in game.stores.values() if s["name"] == event["storeName"])
                game.award(store["id"], winner, price)
                closed.update(currentHighBid=price, currentLeader=winner, winOutcome="HIGH_BIDDER")
            return closed

        variants = [params if n == house else {"bot": "prime"} for n in names]
        game, players, _ = harness.run_game(world, settings, harness.bot_field(len(names), variants, True), seed=seed,
                                            names=names, order=[r["name"] for r in rounds], round_fn=round_fn)
        scores = {p.team: game.score(p.team) for p in players}
        mean = sum(scores.values()) / len(scores)
        place = 1 + sum(1 for v in scores.values() if v > scores[house])
        return (scores[house] / mean, place, bought, len(names))
    except Exception as error:
        import traceback
        return ("error", f"{type(error).__name__}: {error}", traceback.format_exc()[-600:])


def main():
    import hunt
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("settings", nargs="+")
    ap.add_argument("--as", dest="house", help="the house to replace (default: each house whose name matches --ours)")
    ap.add_argument("--ours", default="Diana")
    ap.add_argument("--repeat", type=int, default=2, help="games per house and setting (trading differs by chance)")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args(argv[:cut])
    folders = argv[cut + 1:] or sorted(f for f in glob.glob(os.path.join(HERE, "..", "game-logs", "2026*/")) if "public" not in f)
    os.environ["SIM_AUCTION"] = "timed"
    jobs, keys = [], []
    for folder in folders:
        _, _, names, _ = load(folder)
        houses = [args.house] if args.house else [n for n in names if args.ours in n]
        for house in houses:
            if house not in names:
                continue
            for index, text in enumerate(args.settings):
                for k in range(args.repeat):
                    jobs.append((folder, house, hunt.load_settings(text), 100 + k))
                    keys.append((os.path.basename(folder.rstrip("/"))[9:22], house, index))
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(play, jobs, chunksize=1)
    table, shown = {}, set()
    for key, r in zip(keys, results):
        if r[0] == "error":
            if "error" not in shown:
                print("failed:", r[1], r[2])
                shown.add("error")
            continue
        table.setdefault(key, []).append(r)
    print("score over the field's average, place, and what was bought: round, potential, price paid (best logged bid)")
    for index, text in enumerate(args.settings):
        every = []
        print(f"\n== {text or 'today'}")
        for (game, house, i), rs in sorted(table.items()):
            if i != index:
                continue
            score = sum(r[0] for r in rs) / len(rs)
            every.append(score)
            buys = ", ".join(f"r{a} {b:.2f} {c / 1000:.1f}k ({d / 1000:.1f}k)" for a, b, c, d in rs[0][2])
            print(f"  {game} {house:<8} {score:.2f}  place {'/'.join(str(r[1]) for r in rs)} of {rs[0][3]}   {buys}")
        if every:
            print(f"  average {sum(every) / len(every):.3f} over {len(every)} seats")


if __name__ == "__main__":
    main()
