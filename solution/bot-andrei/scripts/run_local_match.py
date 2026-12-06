#!/usr/bin/env python3
"""
Automated local match & benchmark runner for The Spice Rush.
Runs the Python `solution/spicerush` package (Team Alpha) against 7 tuned sparring bots on the local game-server.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEMO_TEAMS = [
    ("Team Alpha", "alpha-key-0000000100000000000000"),
    ("Team Beta", "beta-key-00000000200000000000000"),
    ("Team Gamma", "gamma-key-0000000300000000000000"),
    ("Team Delta", "delta-key-0000000400000000000000"),
    ("Team Epsilon", "epsilon-key-00000050000000000000"),
    ("Team Zeta", "zeta-key-00000006000000000000000"),
    ("Team Eta", "eta-key-000000007000000000000000"),
    ("Team Theta", "theta-key-0000000800000000000000"),
]


def http_json(url, method="GET", headers=None, body=None):
    data = None
    req_headers = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def wait_for_server(base_url, timeout_s=45):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            res = http_json(f"{base_url}/health")
            if res.get("status") == "UP":
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def main():
    parser = argparse.ArgumentParser(description="Run a local Spice Rush match")
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--admin-secret", default="changeme-local")
    parser.add_argument("--ticks", type=int, default=50)
    parser.add_argument("--tick-ms", type=int, default=500)
    parser.add_argument("--auction-sec", type=int, default=1)
    parser.add_argument("--mirror-count", type=int, default=1,
                        help="Number of houses running our spicerush bot (1..8; remaining run tuned playbot)")
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sol_dir = os.path.join(repo_root, "solution")
    playbot_dir = os.path.join(repo_root, "playbot")

    print("[1/6] Building playbot reference binary (the Python bot needs no build)...")
    playbot_bin = "/tmp/spicerush_playbot_ref"
    subprocess.run(["go", "build", "-o", playbot_bin, "./cmd/bot"], cwd=playbot_dir, check=True)

    print(f"[2/6] Waiting for game-server at {args.server}...")
    if not wait_for_server(args.server):
        print("ERROR: game-server is not reachable at", args.server, file=sys.stderr)
        sys.exit(1)

    admin_headers = {"X-Admin-Secret": args.admin_secret}

    # Cancel any active running game, then reset to clean LOBBY.
    try:
        games = http_json(f"{args.server}/admin/games", headers=admin_headers)
        for g in games:
            if g.get("status") in ("CREATED", "AUCTION", "PLAYING"):
                gid = g.get("id") or g.get("gameId")
                http_json(f"{args.server}/admin/game/{gid}/cancel", method="POST", headers=admin_headers)
    except Exception:
        pass
    http_json(f"{args.server}/admin/reset", method="POST", headers=admin_headers)

    teams_resp = http_json(f"{args.server}/admin/teams", headers=admin_headers)
    team_ids = [t["id"] for t in teams_resp if not t.get("spectator")][:8]

    init_body = {
        "name": f"Benchmark-SEQUENTIAL-{args.ticks}t",
        "tickIntervalMs": args.tick_ms,
        "playingTicks": args.ticks,
        "auctionRoundDurationSeconds": args.auction_sec,
        "startingBalance": 100000,
        "participatingTeamIds": team_ids,
        "auctionStrategy": "SEQUENTIAL",
        "mapId": None,
    }
    print(f"[3/6] Initializing & publishing game (SEQUENTIAL, {args.ticks} ticks @ {args.tick_ms}ms, {args.auction_sec}s auction)...")
    created = http_json(f"{args.server}/admin/game/init", method="POST", headers=admin_headers, body=init_body)
    game_id = created["gameId"]
    http_json(f"{args.server}/admin/game/{game_id}/publish", method="POST", headers=admin_headers)

    procs = []
    log_files = []
    max_dur = max(2, int(args.ticks * 0.1))

    # Varied tuned configs for playbot so opponents range from conservative to aggressive.
    playbot_profiles = [
        ("0.05", "1.20", "15"),  # default-ish low bidder
        ("0.12", "1.60", "45"),  # mid margin, solid volume
        ("0.18", "1.90", "65"),  # high margin, high volume
        ("0.08", "1.75", "55"),  # frugal auction, strong retail
        ("0.22", "1.50", "50"),  # aggressive bidder
        ("0.15", "2.10", "40"),  # premium pricer
        ("0.30", "1.35", "30"),  # classic naive bidder with valid dur
    ]

    try:
        print(f"[4/6] Launching {len(DEMO_TEAMS)} bots ({args.mirror_count} spicerush, {8 - args.mirror_count} playbot)...")
        for idx, (t_name, t_key) in enumerate(DEMO_TEAMS):
            lf = open(f"/tmp/bot_{idx}_{t_name.replace(' ', '_')}.log", "w")
            log_files.append(lf)
            if idx < args.mirror_count:
                cmd = [
                    sys.executable, "-m", "spicerush",
                    "--server", args.server,
                    "--api-key", t_key,
                    "--expected-ticks", str(args.ticks),
                ]
            else:
                bm, pm, qty = playbot_profiles[(idx - args.mirror_count) % len(playbot_profiles)]
                cmd = [
                    playbot_bin,
                    "--server", args.server,
                    "--api-key", t_key,
                    "--bid-multiplier", bm,
                    "--price-margin", pm,
                    "--contract-qty", qty,
                    "--contract-dur", str(max_dur),
                    "--max-contracts", "4",
                ]
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=sol_dir)
            procs.append((t_name, idx < args.mirror_count, p))

        # Wait until all 8 teams are connected in /admin/lobby
        deadline = time.time() + 15
        while time.time() < deadline:
            lobby = http_json(f"{args.server}/admin/lobby", headers=admin_headers)
            teams_lobby = [t for t in lobby.get("teams", []) if t.get("name") != "Spectator"]
            if len(teams_lobby) >= 8 and all(t.get("connected") and t.get("active") for t in teams_lobby):
                break
            time.sleep(0.25)

        print(f"[5/6] All houses connected & active! Starting auction for game {game_id}...")
        http_json(f"{args.server}/admin/game/{game_id}/start-auction", method="POST", headers=admin_headers)

        last_phase = ""
        while True:
            status = http_json(f"{args.server}/admin/status", headers=admin_headers)
            phase = status.get("phase")
            tick = status.get("tick")
            if phase != last_phase:
                print(f"      -> Phase: {phase} (tick {tick})")
                last_phase = phase
            if phase == "FINISHED":
                break
            time.sleep(0.5)

        print(f"[6/6] Match FINISHED! Fetching archived results for game {game_id}...\n")
        time.sleep(0.5)
        results = http_json(f"{args.server}/admin/game/{game_id}/results", headers=admin_headers)
        standings = results.get("standings", [])

        spicerush_names = {DEMO_TEAMS[i][0] for i in range(args.mirror_count)}
        print(f"{'Rank':<5} {'Bot':<11} {'House':<15} {'Score':>10} {'Cash':>10} {'Revenue':>10} {'InvVal':>8} {'Refund':>8} {'Stores':>6}")
        print("-" * 90)
        for row in standings:
            tag = "SPICERUSH*" if row["teamName"] in spicerush_names else "playbot"
            print(f"{row['rank']:<5} {tag:<11} {row['teamName']:<15} {row['finalScore']:>10} {row['balance']:>10} "
                  f"{row['totalRevenue']:>10} {row['inventoryValue']:>8} {row['contractRefundValue']:>8} {row['ownedStores']:>6}")

        print("\nOwned Stores Snapshot:")
        for st in results.get("stores", []):
            if st.get("ownerTeamName") in spicerush_names:
                print(f"  * {st['storeName']} ({st['ownerTeamName']}): finalRating={st['rating']:.3f}, inv={st['inventory']}, prices={st['prices']}")

    finally:
        for _, _, p in procs:
            if p.poll() is None:
                p.terminate()
        for _, _, p in procs:
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        for lf in log_files:
            lf.close()


if __name__ == "__main__":
    main()
