#!/usr/bin/env python3
"""Search a tiny game for plans that beat our bots: a way to find tricks in the rules.

    python toy.py --scenario monopoly            # one outpost, one tribe, one drill
    python toy.py --scenario duopoly             # the same, plus a rival outpost run by our rule bot

One house's whole game is written as a plan: for every tick a price, at most one
new contract (units, length) and, per contract, after how many deliveries to
cancel it (or never). The exact engine scores a plan, and simulated annealing
looks for the best one from many random starts. The result is compared with
what our bot and Diana's bot earn in the same game; the best plan is printed
tick by tick so that whatever it does differently can be read off.

It is a search, not a proof: it can miss better plans, and the game is far
smaller than a real one (no auction, no crowded drills).
"""

import argparse
import math
import multiprocessing
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from engine import Game, RuleError, Settings  # noqa: E402
from harness import make_player, tick_events  # noqa: E402

TICKS = 40
WORLD = {"zones": [{"id": 1, "name": "Tribe", "population": 200, "storeIds": [1, 2]}],
         "stores": [{"id": 1, "name": "A", "shelf": 400}, {"id": 2, "name": "B", "shelf": 400}],
         "suppliers": [{"id": 1, "name": "Drill", "price": 18, "capacity": 2000},
                       {"id": 2, "name": "Dear drill", "price": 24, "capacity": 2000}]}
ME, RIVAL = "Planner", "Rival"


def new_game(scenario, cash):
    settings = Settings(playing_ticks=TICKS, starting_balance=cash, max_contract_fraction=0.25)
    game = Game(WORLD, [ME, RIVAL] if scenario == "duopoly" else [ME], settings)
    game.award(1, ME, 1)
    if scenario == "duopoly":
        game.award(2, RIVAL, 1)
    game.start_playing()
    return game


def drive(game, players, act):
    """Play the game: `act(tick)` is the planner's move before each tick; `players` are bots."""
    random.seed(7)
    for p in players:
        p.start_trading()
    act(0)
    trace = []
    while game.phase == "PLAYING":
        before = game.stores[1]["stock"] or 0
        game.step()
        board = [{"teamName": t, "score": 0, "balance": v["cash"], "totalRevenue": v["revenue"]}
                 for t, v in game.teams.items()]
        stats = {"zones": [{"zoneId": z["id"], "zoneName": z["name"], "population": z["population"],
                            "stores": [{"storeId": sid, "storeName": game.stores[sid]["name"],
                                        "rating": game.stores[sid]["rating"], "ownerTeam": game.stores[sid]["owner"]}
                                       for sid in z["storeIds"]]} for z in game.zones]}
        public = [("tick", {"tick": game.tick, "phase": game.phase, "leaderboard": board}), ("zone-stats", stats)]
        for p in players:
            p.on_tick(tick_events(game, p.team, public))
        s = game.stores[1]
        trace.append((game.tick, s["price"], before, game.last_sales.get(1, 0), s["stock"] or 0, round(s["rating"], 3),
                      game.teams[ME]["cash"]))
        if game.phase == "PLAYING":
            act(game.tick)
    return trace


def run_plan(plan, scenario, cash, explain=False):
    """plan[t] = (price, units, length, cancel_after). Returns the planner's final score (and a trace)."""
    game = new_game(scenario, cash)
    rivals = [make_player(game, RIVAL, {}, True)] if scenario == "duopoly" else []
    for p in rivals:
        p.bot.phase = "PLAYING"
    cancel_at = {}          # contract id -> tick after which to cancel
    notes = {}

    def act(tick):
        price, units, length, cancel_after = plan[tick]
        for cid, when in list(cancel_at.items()):
            if when == tick and game.contracts[cid]["status"] in ("QUEUED", "ACTIVE"):
                game.cancel(ME, cid)
                notes.setdefault(tick, []).append(f"cancel #{cid}")
        try:
            game.set_price(ME, 1, int(price))
        except RuleError:
            pass
        if units > 0:
            try:
                cid = game.sign(ME, 1, 1, int(units), 18, int(length))
                notes.setdefault(tick, []).append(f"sign #{cid} {units}x{length}" +
                                                  (f" (cancel after {cancel_after} deliveries)" if cancel_after else ""))
                if cancel_after:
                    cancel_at[cid] = tick + 1 + cancel_after      # delivers from tick+2
            except RuleError:
                pass
    trace = drive(game, rivals, act)
    score = game.score(ME)
    return (score, trace, notes) if explain else score


def bot_score(kind, scenario, cash):
    game = new_game(scenario, cash)
    params = {"bot": "diana"} if kind == "diana" else dict(kind)
    players = [make_player(game, ME, params, True)]
    if scenario == "duopoly":
        players.append(make_player(game, RIVAL, {}, True))
    for p in players:
        if hasattr(p.bot, "phase") and kind != "diana" or p.team == RIVAL:
            p.bot.phase = "PLAYING"
    trace = drive(game, players, lambda tick: None)
    return game.score(ME), trace


def anneal(job):
    scenario, cash, seed, steps = job
    rng = random.Random(seed)
    longest = max(1, math.floor(TICKS * 0.25))
    plan = [(rng.randint(30, 40), rng.choice([0, 0, 60, 100, 140]), rng.randint(2, longest), 0) for _ in range(TICKS)]
    score = run_plan(plan, scenario, cash)
    best, best_score = plan[:], score
    for step in range(steps):
        heat = 3000.0 * (1 - step / steps) + 1.0
        trial = plan[:]
        for _ in range(rng.choice([1, 1, 2, 3])):
            t = rng.randrange(TICKS)
            price, units, length, cancel_after = trial[t]
            move = rng.random()
            if move < 0.3:
                price = max(1, min(60, price + rng.choice([-3, -2, -1, 1, 2, 3])))
            elif move < 0.55:
                units = max(0, units + rng.choice([-40, -15, -5, -1, 1, 5, 15, 40])) if rng.random() < 0.8 else 0
            elif move < 0.75:
                length = max(2, min(longest, length + rng.choice([-2, -1, 1, 2])))
            elif move < 0.9:
                cancel_after = rng.choice([0, 0, max(1, length - 2), max(1, length - 3), rng.randint(1, max(1, length - 1))])
            else:                                   # move a whole decision to the neighbouring tick
                u = max(0, min(TICKS - 1, t + rng.choice([-1, 1])))
                trial[t], trial[u] = trial[u], trial[t]
                continue
            trial[t] = (price, units, length, cancel_after)
        new = run_plan(trial, scenario, cash)
        if new >= score or rng.random() < math.exp((new - score) / heat):
            plan, score = trial, new
            if score > best_score:
                best, best_score = plan[:], score
    return best_score, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["monopoly", "duopoly"], default="monopoly")
    ap.add_argument("--cash", type=int, default=20000)
    ap.add_argument("--starts", type=int, default=44)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=44)
    args = ap.parse_args()
    for label, kind in (("our bot", {}), ("our bot, no cancel trick", {"cancel_trick": 0}), ("Diana's bot", "diana")):
        score, _ = bot_score(kind, args.scenario, args.cash)
        print(f"{label:<28} {score}")
    with multiprocessing.Pool(args.workers) as pool:
        results = pool.map(anneal, [(args.scenario, args.cash, seed, args.steps) for seed in range(args.starts)])
    results.sort(key=lambda r: -r[0])
    print(f"{'best plan found':<28} {results[0][0]}   (the 5 best starts: {[r[0] for r in results[:5]]})")
    score, trace, notes = run_plan(results[0][1], args.scenario, args.cash, explain=True)
    print("tick price stock-before sold stock-after rating cash   actions before this tick")
    for tick, price, before, sold, after, rating, cash in trace:
        print(f"{tick:>4} {price or 0:>5} {before:>12} {sold:>4} {after:>11} {rating:>6} {cash:>7}   "
              + "; ".join(notes.get(tick - 1, [])))


if __name__ == "__main__":
    main()
