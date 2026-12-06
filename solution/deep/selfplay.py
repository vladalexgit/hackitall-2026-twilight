"""Jobs run by the worker processes: imitation data, league training games, evaluation games."""

import json
import math
import os
import random

import numpy as np

import env as E

HERE = os.path.dirname(os.path.abspath(__file__))
SEATS = 3
_cache = {}
_base = None


def base_params():
    global _base
    if _base is None:
        # DEEP_BASE=default: the bot's current defaults instead of the raw search output.
        # DEEP_BASE=prime: ../bot-prime (its own auction, cheapest-drill buying). It is then the
        # teacher, the yardstick of the evaluation and the bidder of the network's houses.
        kind = os.environ.get("DEEP_BASE")
        _base = {"bot": "prime"} if kind == "prime" else {} if kind == "default" else \
            json.load(open(os.path.join(HERE, "..", "rl", "tuned_params.json")))
    return _base


OTHER_TEAMS = {"diana": {"bot": "diana"}, "diana-improved": {"bot": "diana-improved"},
               "cheap-drill-hoarder": {"bot": "cheap-drill-hoarder"}, "monopoly-pricer": {"bot": "monopoly-pricer"},
               "quality": {"bot": "quality"}}
OPTIONAL = {"strong": "StrongPlayer", "andrei": "AndreiPlayer"}     # sim/<name>.py, if it imports
# Houses modelled on what the other teams did in the friendly games of 6 Dec (docs/LESSONS.md),
# built from ../bot-prime's knobs. They create the situations that cost us most there: a cheap
# drill that everyone rushes at tick 0 with offers above list price, rivals that start trading
# with almost no cash, flat pricers that never chase rating.
FIELD_OF_6_DEC = {
    # Team S, lambda: everything from the cheapest drill at 1 above list price, from the first tick.
    "rusher": {"bot": "prime", "contest_share": 1.01, "cheap_bump": 1, "jam_ticks": 0, "rush_share": 99},
    # Moto, Q Jumper: 3 above list price, short contracts.
    "rusher-3": {"bot": "prime", "contest_share": 1.01, "cheap_bump": 3, "jam_ticks": 0, "rush_share": 99,
                 "dear_ratio": 1.0, "dear_length": 18},
    # Andrei: list price, spread over the drills, a flat price a little under the monopoly price.
    "flat-spread": {"bot": "prime", "cheap_first": 0, "adaptive_pricing": 0, "price_bias": 0.85},
    # Octabot: flat and dear, no cancellation trick.
    "flat-dear": {"bot": "prime", "cheap_first": 0, "adaptive_pricing": 0, "price_bias": 0.95, "cancel_trick": 0},
    # A house that pays nearly everything for one outpost and starts trading broke (our blocker at 85%).
    "broke-start": {"bot": "prime", "reserve_ticks": 0.2},
    # bot-prime as it was before the fixes of 6 Dec: fights for the cheap drill and cancels its queued contracts.
    "prime-stubborn": {"bot": "prime", "jam_ticks": 0, "rush_share": 99, "reserve_ticks": 1.2},
}
_optional = None


def optional_bots():
    """{"strong": {"bot": "strong"}, ...} for the teammates' bots whose simulator player imports (checked once)."""
    global _optional
    if _optional is None:
        _optional = {}
        for name, cls in OPTIONAL.items():
            try:
                module = __import__(name)
                getattr(module, cls)
                _optional[name] = {"bot": name}
            except Exception as error:                  # missing or broken file: play without it
                print(f"selfplay: leaving out the '{name}' bot ({type(error).__name__}: {error})", flush=True)
    return _optional


def rule_league():
    """Opponents: our bot's variants and test opponents, plus the teammates' bots (DEEP_LEAGUE=narrow: without)."""
    from search import LEAGUE
    league = dict(LEAGUE, tuned=base_params())
    if os.environ.get("DEEP_LEAGUE") != "narrow":
        league.update(OTHER_TEAMS)
        league.update(optional_bots())
        league["diana-2"] = OTHER_TEAMS["diana"]          # her bot is the strongest opponent: twice as likely
    if os.environ.get("DEEP_BASE") == "prime":
        # bot-prime as an opponent too, with and without its cheapest-drill buying.
        league["prime"] = {"bot": "prime"}
        league["prime-spread"] = {"bot": "prime", "cheap_first": 0}
        league.update(FIELD_OF_6_DEC)
    return league


def random_start(rng):
    """Who bids for a learning house, and how much of its cash it keeps (the default; DEEP_START=fixed: off).

    The auction is not the network's job, and whatever does it later will not bid like our rule
    bot. So the network is trained from every kind of start: bidders from timid to all-in (which
    also varies which outposts it gets), and on top of that a random share of the cash removed.
    """
    seat = {}
    roll = rng.random()
    if roll < 0.2:
        seat["bidder"] = {"bot": "diana"}                 # spends nearly everything on good outposts
    elif roll < 0.75:
        rule = {k: v for k, v in base_params().items() if k != "bot"}     # these knobs belong to ../bot's auction
        seat["bidder"] = dict(rule, aggression=rng.uniform(0.6, 3.0), value_share=rng.uniform(0.2, 1.0),
                              reserve_ticks=rng.choice([0.2, 0.6, 1.2, 3.0, 6.0, 12.0]),
                              pickiness=rng.uniform(0.0, 1.0), slot_bidding=int(rng.random() < 0.3))
    if rng.random() < 0.4:
        seat["cash_scale"] = math.exp(rng.uniform(math.log(0.02), 0.0))     # keep 2%..100%, small shares as likely as large
    return seat


def actor(path):
    """The network stored at `path`, loaded once per worker (and again if the file changes)."""
    import torch
    import model as M
    torch.set_num_threads(1)
    stamp = os.path.getmtime(path)
    hit = _cache.get(path)
    if hit is None or hit[0] != stamp:
        if len(_cache) > 16:
            _cache.clear()
        state = torch.load(path, map_location="cpu")
        hit = _cache[path] = (stamp, M.Actor(state.get("model", state)))
    return hit[1]


def randomise_starts():
    return os.environ.get("DEEP_START") != "fixed"


def relative(scores, members):
    field = sum(scores) / len(scores)
    return sum(scores[i] for i in members) / len(members) / field if members and field > 0 else None


def teacher_job(seed):
    """A game of rule bots on a training map in which 6-10 houses play the tuned bot and are recorded.

    The recorded houses start like the network's will (random_start: any bidder, any cash left).
    """
    rng, world, teams, settings, tell = E.draw_setup(seed, "train")
    league = rule_league()
    n = min(rng.randint(6, 10), teams)
    seats = [dict({"kind": "teacher", "params": base_params()}, **(random_start(rng) if randomise_starts() else {}))
             for _ in range(n)]
    while len(seats) < teams:
        seats.append({"kind": "rule", "params": league[rng.choice(sorted(league))]})
    rng.shuffle(seats)
    out = E.play_game(world, settings, seats, seed, tell, base=base_params())
    return list(out["traj"].values())


def dagger_job(job):
    """A league game played by the network, with the tuned rule bot looking over its shoulder.

    4-10 houses are played by the network at `path`; for each, a rule bot sees the same game
    and says what it would have done. Those answers are the imitation targets (DAgger), so the
    network learns what the teacher does in the situations the network itself gets into.
    """
    path, seed = job
    rng, world, teams, settings, tell = E.draw_setup(seed, "train")
    league = rule_league()
    n = min(rng.randint(4, 10), teams)
    greedy = rng.random() < 0.5
    seats = [dict({"kind": "net", "net": "a", "learn": True, "shadow": True},
                  **(random_start(rng) if randomise_starts() else {})) for _ in range(n)]
    while len(seats) < teams:
        seats.append({"kind": "rule", "params": league[rng.choice(sorted(league))]})
    rng.shuffle(seats)
    out = E.play_game(world, settings, seats, seed, tell, {"a": actor(path)}, base_params(), greedy=greedy)
    return [{"obs": t["obs"], "act": t["label_act"], "buy": t["label_buy"], "rew": t["rew"]} for t in out["traj"].values()]


def eval_job(job):
    """The yardstick game of rl/train_pricing.py: 3 houses for the network, 3 for the tuned rule bot, the rest league.

    job: (path, seed, greedy) or (path, seed, greedy, split); split "eval" (default: the evaluation
    maps), "standard" or "train". Returns (network, rule) relative scores.
    """
    path, seed, greedy = job[:3]
    split = job[3] if len(job) > 3 else "eval"
    rng, world, teams, settings, tell = E.draw_setup(seed, split)
    league = rule_league()
    kinds = ["policy"] * SEATS + ["rule"] * SEATS
    while len(kinds) < teams:
        kinds.append(rng.choice(sorted(league)))
    rng.shuffle(kinds)
    seats = [{"kind": "net", "net": "a"} if k == "policy" else
             {"kind": "rule", "params": base_params() if k == "rule" else league[k]} for k in kinds]
    out = E.play_game(world, settings, seats, seed, tell, {"a": actor(path)}, base_params(), greedy=greedy)
    scores = out["scores"]
    return (relative(scores, [i for i, k in enumerate(kinds) if k == "policy"]),
            relative(scores, [i for i, k in enumerate(kinds) if k == "rule"]))


def train_job(job):
    """One league game for training.

    30%: every house is a network (the current one for at least half, frozen past snapshots for the rest).
    70%: 2-8 houses for the current network, 0-3 for past snapshots, the rest rule bots from the league.
    Only the current network's houses are recorded. "cur" is the relative score of the current
    network's houses that kept their cash (None if every one was handicapped); "cur_all" includes
    the houses that had cash taken away, which score lower through no fault of the network.
    """
    current, past, seed, cfg = job
    rng, world, teams, settings, tell = E.draw_setup(seed, "train")
    league = rule_league()
    policies = {"cur": actor(current)}
    seats = []
    if rng.random() < cfg.get("selfplay", 0.3):
        n_cur = rng.randint(teams // 2, teams) if past else teams
        kind = "selfplay"
    else:
        n_cur = min(rng.randint(2, 8), teams)
        kind = "league"
    randomise = randomise_starts()
    seats = [dict({"kind": "net", "net": "cur", "learn": True}, **(random_start(rng) if randomise else {}))
             for _ in range(n_cur)]
    if past:
        n_past = teams - n_cur if kind == "selfplay" else rng.randint(0, 3)
        for _ in range(n_past):
            p = rng.choice(past)
            policies[p] = actor(p)
            seats.append({"kind": "net", "net": p})
    names = []
    while len(seats) < teams:
        name = rng.choice(sorted(league))
        names.append(name)
        seats.append({"kind": "rule", "params": league[name]})
    rng.shuffle(seats)
    out = E.play_game(world, settings, seats, seed, tell, policies, base_params(),
                      relative=cfg.get("relative", 0.5), chunk=cfg.get("chunk", 32))
    scores = out["scores"]
    cur = [i for i, s in enumerate(seats) if s.get("net") == "cur"]
    fair = [i for i in cur if not out["handicapped"][i]]
    tuned = [i for i, s in enumerate(seats) if s["kind"] == "rule" and s["params"] is base_params()]
    return {"traj": list(out["traj"].values()), "kind": kind, "cur": relative(scores, fair),
            "cur_all": relative(scores, cur), "handicapped": len(cur) - len(fair),
            "tuned": relative(scores, tuned) if kind == "league" else None, "ticks": out["ticks"]}


def evaluate(pool, path, games, greedy=True, first_seed=10 ** 6, split="eval"):
    results = pool.map(eval_job, [(path, first_seed + i, greedy, split) for i in range(games)], chunksize=1)
    a = np.array([r[0] for r in results])
    b = np.array([r[1] for r in results])
    return float(a.mean()), float(b.mean()), int((a > b).sum()), float((a - b).std() / len(a) ** 0.5)
