#!/usr/bin/env python3
"""Local test harness: create a game on a local server, launch bots, print the result.

Example (server started with the `local` profile):
    python3 tools/run_match.py --server http://localhost:8080 --mine 2 --ref 4 --ticks 50 --tick-ms 500

Roster entries (`--bots`) are comma separated `kind[:extra args]`:
    mine            our bot (bot.py)
    ref             the Go reference bot (needs --playbot path to a built binary)
    rival:<mode>    tools/rival.py personalities (allin, dumper, steady, sniper)
    ext             nothing is launched: the team's bot is already running (multi-game tests)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def call(server, method, path, secret=None, key=None, body=None):
    req = urllib.request.Request(server + path, method=method)
    if secret:
        req.add_header("X-Admin-Secret", secret)
    if key:
        req.add_header("X-Api-Key", key)
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, data=data, timeout=10) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8080")
    ap.add_argument("--secret", default="changeme-local")
    ap.add_argument("--bots", default="mine,ref,ref,ref")
    ap.add_argument("--ticks", type=int, default=50)
    ap.add_argument("--tick-ms", type=int, default=500)
    ap.add_argument("--auction-secs", type=int, default=3)
    ap.add_argument("--balance", type=int, default=100000)
    ap.add_argument("--max-stores", type=int, default=None)
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--extra", default="{}", help="extra JSON fields for /admin/game/init")
    ap.add_argument("--playbot", default=os.environ.get("PLAYBOT", ""))
    ap.add_argument("--tell-ticks", action="store_true", help="pass --playing-ticks to our bots")
    ap.add_argument("--mine-args", default="", help="extra args for our bot")
    ap.add_argument("--logdir", default=os.path.join(ROOT, "logs", "match-%s" % time.strftime("%H%M%S")))
    a = ap.parse_args()
    os.makedirs(a.logdir, exist_ok=True)

    roster = [b.strip() for b in a.bots.split(",") if b.strip()]
    # make sure the previous game is out of the way
    st, games = call(a.server, "GET", "/admin/games", a.secret)
    for g in games or []:
        if g.get("status") in ("AUCTION", "PLAYING"):
            call(a.server, "POST", "/admin/game/%s/cancel" % g["id"], a.secret)
    call(a.server, "POST", "/admin/reset", a.secret)

    st, teams = call(a.server, "GET", "/admin/teams", a.secret)
    players = [t for t in teams if not t.get("spectator") and t["name"] != "Spectator"]
    # create extra teams when the roster is larger than the seeded set
    keys = {}
    seeded = {
        "Team Alpha": "alpha-key-0000000100000000000000", "Team Beta": "beta-key-00000000200000000000000",
        "Team Gamma": "gamma-key-0000000300000000000000", "Team Delta": "delta-key-0000000400000000000000",
        "Team Epsilon": "epsilon-key-00000050000000000000", "Team Zeta": "zeta-key-00000006000000000000000",
        "Team Eta": "eta-key-000000007000000000000000", "Team Theta": "theta-key-0000000800000000000000",
    }
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    keyfile = os.path.join(ROOT, "logs", "extra-keys.json")
    try:
        extra_keys = json.load(open(keyfile))
    except (OSError, ValueError):
        extra_keys = {}
    usable = [(t["id"], t["name"]) for t in players if t["name"] in seeded or t["name"] in extra_keys]
    while len(usable) < len(roster):
        name = "House %d" % (len(usable) + 1 + int(time.time()) % 1000)
        st, res = call(a.server, "POST", "/admin/teams", a.secret, body={"name": name})
        if st != 200 and st != 201:
            print("could not create team:", st, res)
            sys.exit(1)
        k = res.get("apiKey") or res.get("key")
        extra_keys[res.get("name", name)] = k
        usable.append((res.get("id"), res.get("name", name)))
        json.dump(extra_keys, open(keyfile, "w"))
    for tid, name in usable:
        keys[name] = seeded.get(name) or extra_keys.get(name)
    chosen = usable[:len(roster)]

    body = {"name": "test-%d" % int(time.time()), "tickIntervalMs": a.tick_ms, "playingTicks": a.ticks,
            "auctionRoundDurationSeconds": a.auction_secs, "startingBalance": a.balance,
            "participatingTeamIds": [tid for tid, _ in chosen], "mapId": None}
    if a.max_stores:
        body["auctionMaxStoresPerTeam"] = a.max_stores
    if a.strategy:
        body["auctionStrategy"] = a.strategy
    body.update(json.loads(a.extra))
    st, res = call(a.server, "POST", "/admin/game/init", a.secret, body=body)
    if st != 200:
        print("init failed:", st, res)
        sys.exit(1)
    gid = res["gameId"]
    st, res = call(a.server, "POST", "/admin/game/%s/publish" % gid, a.secret)
    print("game", gid, "published:", st)

    procs = []
    labels = {}
    for (tid, name), kind in zip(chosen, roster):
        key = keys[name]
        base, _, extra = kind.partition(":")
        logf = open(os.path.join(a.logdir, "%s-%s.log" % (name.replace(" ", "_"), base)), "w")
        if base == "mine":
            cmd = [sys.executable, os.path.join(ROOT, "bot.py"), "--server", a.server, "--api-key", key,
                   "--log-level", "debug", "--log-file", os.path.join(a.logdir, name.replace(" ", "_") + ".debug.log")]
            if a.tell_ticks:
                cmd += ["--playing-ticks", str(a.ticks)]
            cmd += a.mine_args.split() + (extra.split() if extra else [])
        elif base == "ext":
            labels[name] = kind  # a bot started by hand (e.g. to test several games in a row)
            continue
        elif base == "ref":
            cmd = [a.playbot, "--server", a.server, "--api-key", key] + (extra.split() if extra else
                                                                       ["--contract-dur", "5", "--contract-qty", "30"])
        elif base == "rival":
            cmd = [sys.executable, os.path.join(HERE, "rival.py"), "--server", a.server, "--api-key", key,
                   "--mode", extra or "steady"]
        else:
            print("unknown bot kind", kind)
            sys.exit(1)
        procs.append(subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT))
        labels[name] = kind
    print("roster:", labels)

    # wait until everyone is connected
    deadline = time.time() + 30
    while time.time() < deadline:
        st, lobby = call(a.server, "GET", "/admin/lobby", a.secret)
        rows = lobby if isinstance(lobby, list) else (lobby or {}).get("teams", [])
        ready = [r for r in rows if r.get("connected")]
        if len(ready) >= len(roster):
            break
        time.sleep(0.5)
    print("connected:", len(ready), "of", len(roster))
    st, res = call(a.server, "POST", "/admin/game/%s/start-auction" % gid, a.secret)
    print("auction started:", st, res if st != 200 else "")
    t0 = time.time()
    spect = "spectator00000000000000000000000"
    last = None
    while True:
        time.sleep(2.0)
        st, s = call(a.server, "GET", "/game/state", key=spect)
        if st != 200:
            continue
        cur = (s["phase"], s["tick"] // 25)
        if cur != last:
            print("  %5.0fs phase=%s tick=%s" % (time.time() - t0, s["phase"], s["tick"]))
            last = cur
        if s["phase"] == "FINISHED":
            break
    time.sleep(1.0)
    st, lb = call(a.server, "GET", "/leaderboard", key=spect)
    st, s = call(a.server, "GET", "/game/state", key=spect)
    owned = {}
    for x in s["stores"]:
        if x.get("owner"):
            owned.setdefault(x["owner"], []).append("%s(%.2f)" % (x["name"].split()[0], x["rating"]))
    print("\n=== RESULT (game %s, %d ticks) ===" % (gid, a.ticks))
    for i, e in enumerate(lb):
        print("#%d %-14s %-22s score=%-8s bal=%-8s rev=%-8s %s %s" % (
            i + 1, e["teamName"], labels.get(e["teamName"], "?"), e["score"], e["balance"], e["totalRevenue"],
            e.get("classificationStatus") or "", " ".join(owned.get(e["teamName"], []))))
    time.sleep(1.0)
    for p in procs:
        p.terminate()
    print("logs in", a.logdir)


if __name__ == "__main__":
    main()
