#!/usr/bin/env python3
"""Run full test games on a local server and print the results.

    python arena.py --map "T Forty A" --teams 20 --ours 4 --ticks 300

Creates the houses it needs, creates and starts a game, launches our bot for
some houses, test opponents (--opponents, see opponents.py) or the organizers'
reference bot (--ref-bin) for the rest, waits for the end and prints the
standings. Our bots can run with different parameters to compare them in the
same game:

    python arena.py --ours 4 --variant price_bias=1.0 --variant price_bias=0.8
    python arena.py --teams 20 --ours 10 --opponents all-in,sniper,deep-discounter,high-price,hoarder

One game is noisy. --games N plays N games in a row with the same bots left
running (as on competition day) and prints the averages; --maps takes a list to
rotate through; --seed fixes the bots' own random choices. The server picks
the auction order itself, so two runs with the same seed still differ.

    python arena.py --games 3 --maps "T Forty A,T Forty B,T Forty C" --teams 20 --ours 20 --seed 1

Never point this at a server other people are playing on: it cancels the
running game.
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

from api import ApiError, GameClient

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8081")
    ap.add_argument("--secret", default="changeme-local")
    ap.add_argument("--map", default="Default")
    ap.add_argument("--teams", type=int, default=8)
    ap.add_argument("--ours", type=int, default=2, help="how many houses run our bot")
    ap.add_argument("--variant", action="append", default=[], help="PARAM=VALUE[,PARAM=VALUE] for one of our bots")
    ap.add_argument("--opponents", default="", help="comma-separated personas from opponents.py for the other houses")
    ap.add_argument("--extern", action="append", default=[], metavar="NAME:COUNT:COMMAND",
                    help="other bots, e.g. 'diana:3:python3 ../bot-diana/bot.py --server {server} --api-key {key}'; "
                         "{ticks} is the game length")
    ap.add_argument("--ref-bin", help="path to the compiled reference bot, for the other houses")
    ap.add_argument("--games", type=int, default=1, help="games to play in a row, bots left running")
    ap.add_argument("--maps", help="comma-separated map names to rotate through (instead of --map)")
    ap.add_argument("--seed", type=int, help="seed for the bots' random choices")
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--tick-ms", type=int, default=500, help="the server accepts 500 or more")
    ap.add_argument("--round-s", type=int, default=3)
    ap.add_argument("--max-stores", type=int, default=2)
    ap.add_argument("--cash", type=int, default=100000)
    ap.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    ap.add_argument("--tell-ticks", action="store_true", help="pass the game length to our bots")
    args = ap.parse_args()
    admin = GameClient(args.server, "", admin_secret=args.secret)
    os.makedirs(args.log_dir, exist_ok=True)

    # Houses: created once per server run, keys cached (the server only shows them once).
    cache_path = os.path.join(args.log_dir, "arena-teams.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    teams = cache.get(args.server, [])
    existing = {t["id"] for t in admin.admin_teams()}
    teams = [t for t in teams if t["id"] in existing]
    if len(teams) < args.teams:
        names = [f"Arena {i + 1:02d} {int(time.time()) % 10000}" for i in range(len(teams), args.teams)]
        teams += admin._request("POST", "/admin/teams/named-bulk", {"names": names}, admin=True)
    cache[args.server] = teams
    json.dump(cache, open(cache_path, "w"))
    teams = teams[:args.teams]

    maps = {m["name"]: m["id"] for m in admin.admin_maps()}
    rotation = [m.strip() for m in args.maps.split(",")] if args.maps else [args.map]
    for name in rotation:
        if name not in maps:
            sys.exit(f"no map named {name!r}; the server has: {', '.join(sorted(maps))}")
    for game in admin.admin_games():
        if game.get("status") in ("CREATED", "AUCTION", "PLAYING"):
            admin.admin_cancel(game["gameId"])

    # The bots are started once and stay connected for every game.
    procs, kinds, commands = [], {}, []
    variants = args.variant or [""]
    opponents = [o for o in args.opponents.split(",") if o]
    externs = []
    for item in args.extern:
        name, count, command = item.split(":", 2)
        externs += [(name, command)] * int(count)
    for i, team in enumerate(teams):
        cmd = [sys.executable, os.path.join(HERE, "bot.py"), "--server", args.server, "--api-key", team["apiKey"],
               "--quiet", "--log-dir", args.log_dir]
        if args.seed is not None:
            cmd += ["--seed", str(args.seed * 1000 + i)]
        if i < args.ours:
            variant = variants[i % len(variants)]
            for item in filter(None, variant.split(",")):
                cmd += ["--policy", item[7:]] if item.startswith("policy=") else ["--set", item]
            if args.tell_ticks:
                cmd += ["--ticks", str(args.ticks)]
            kinds[team["name"]] = "ours " + variant
        elif i - args.ours < len(externs):
            name, command = externs[i - args.ours]
            cmd = [part.format(server=args.server, key=team["apiKey"], ticks=args.ticks)
                   for part in shlex.split(command)]
            kinds[team["name"]] = "extern " + name
        elif opponents:
            persona = opponents[(i - args.ours - len(externs)) % len(opponents)]
            cmd += ["--persona", persona]
            kinds[team["name"]] = "opponent " + persona
        elif args.ref_bin:
            cmd = [args.ref_bin, "--server", args.server, "--api-key", team["apiKey"]]
            kinds[team["name"]] = "reference"
        else:
            kinds[team["name"]] = "absent"
            continue
        commands.append((i, cmd))

    def launch():
        """Start the bots. Called once the first game is published, so that no bot begins by
        seeing the end of whatever game was on the server before."""
        for i, cmd in commands:
            out = open(os.path.join(args.log_dir, f"arena-{i:02d}.out"), "w")
            procs.append(subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT))

    totals, relative = {}, {}
    try:
        for number in range(args.games):
            rows = play(admin, args, teams, kinds, maps, rotation[number % len(rotation)], number,
                        launch if number == 0 else None)
            scores = [r.get("finalScore") or 0 for r in rows]
            field = sum(scores) / max(1, len(scores))
            for r in rows:
                kind = kinds.get(r.get("teamName"), "")
                totals.setdefault(kind, []).append(r.get("finalScore") or 0)
                relative.setdefault(kind, []).append((r.get("finalScore") or 0) / max(1.0, field))
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()

    crashed = 0
    for i in range(len(teams)):
        path = os.path.join(args.log_dir, f"arena-{i:02d}.out")
        if os.path.exists(path) and re.search(r"Traceback|^panic:|^fatal error:", open(path).read(), re.M):
            crashed += 1
            print(f"bot {i} crashed, see {path}")
    if args.games > 1 or len(totals) > 1:
        print(f"\nOVERALL {args.games} game(s); crashed bots: {crashed}")
        print(f"{'bot':<44}{'n':>4}{'mean':>10}{'min':>10}{'max':>10}{'vs field':>10}")
        for kind, scores in sorted(totals.items(), key=lambda kv: -sum(relative[kv[0]]) / len(kv[1])):
            print(f"{kind or '?':<44}{len(scores):>4}{sum(scores) // len(scores):>10}{min(scores):>10}{max(scores):>10}"
                  f"{sum(relative[kind]) / len(scores):>10.3f}")


def play(admin, args, teams, kinds, maps, map_name, number, launch=None):
    """Create, start and wait for one game; print and return its standings."""
    game_id = admin.admin_init_game({
        "name": f"arena {time.strftime('%H:%M:%S')}", "tickIntervalMs": args.tick_ms, "playingTicks": args.ticks,
        "auctionRoundDurationSeconds": args.round_s, "startingBalance": args.cash,
        "participatingTeamIds": [t["id"] for t in teams], "mapId": maps[map_name],
        "auctionMaxStoresPerTeam": args.max_stores, "auctionStrategy": "SEQUENTIAL"})["gameId"]
    admin.admin_publish(game_id)
    if launch:
        launch()
    deadline = time.time() + 30
    wanted = sum(1 for k in kinds.values() if k != "absent")
    ready = 0
    while time.time() < deadline:
        lobby = admin.admin_lobby().get("teams") or []
        ready = sum(1 for t in lobby if t.get("connected") and t.get("name") in kinds)
        if ready >= wanted:
            break
        time.sleep(0.5)
    admin.admin_start_auction(game_id)
    print(f"game {number + 1}/{args.games} (id {game_id}) on {map_name}: {args.teams} houses ({args.ours} ours), "
          f"{args.ticks} ticks; {ready}/{wanted} connected", flush=True)

    status = None
    while status != "FINISHED":
        time.sleep(2)
        try:
            status = admin._request("GET", f"/admin/game/{game_id}/status", admin=True).get("status")
        except ApiError as e:
            print("status check failed:", e)
        if status == "CANCELLED":
            sys.exit("the game was cancelled")
    time.sleep(1)

    results = admin._request("GET", f"/admin/game/{game_id}/results", admin=True)
    rows = results.get("standings") or []
    ours = sorted(r.get("finalScore") or 0 for r in rows if kinds.get(r.get("teamName"), "").startswith("ours"))
    sold = sum(1 for s in results.get("stores") or [] if s.get("ownerTeamName"))
    groups = {}
    for r in rows:
        kind = kinds.get(r.get("teamName"), "")
        if kind.startswith("ours") and len(set(k for k in kinds.values() if k.startswith("ours"))) > 1:
            groups.setdefault(kind, []).append(r.get("finalScore") or 0)
    for kind, scores in sorted(groups.items()):
        print(f"VARIANT {kind:<40} n={len(scores)} mean {sum(scores) // len(scores)} min {min(scores)} max {max(scores)}")
    if ours:
        print(f"SUMMARY map={map_name!r} outposts sold {sold}/{len(results.get('stores') or [])}; ours: "
              f"min {ours[0]} median {ours[len(ours) // 2]} max {ours[-1]}; "
              f"below start {sum(1 for x in ours if x < args.cash)}")
    print(f"{'#':>2}  {'house':<22}{'bot':<34}{'score':>9}{'outposts':>9}{'revenue':>10}")
    for row in rows:
        print(f"{row.get('rank'):>2}  {row.get('teamName', ''):<22}{kinds.get(row.get('teamName'), ''):<34}"
              f"{row.get('finalScore'):>9}{row.get('ownedStores') if not isinstance(row.get('ownedStores'), list) else len(row['ownedStores']):>9}"
              f"{row.get('totalRevenue') or 0:>10}")
    return rows

if __name__ == "__main__":
    main()
