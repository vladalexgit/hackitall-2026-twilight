#!/usr/bin/env python3
"""Check the simulator against the real server.

    python validate.py --server http://localhost:8081 --map Default

Plays a scripted game on the server with four houses: fixed auction bids, then
random (seeded) prices, contracts and cancellations every tick. Every accepted
action is applied to the simulator too, and after every tick the two are
compared: every outpost's rating, every house's stock, cash, revenue and score,
every drill's used capacity and every contract's state.

It cancels any running game, so use a test server nobody is playing on.
"""

import argparse
import json
import os
import queue
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bot"))
from api import ApiError, EventStream, GameClient  # noqa: E402

from engine import Game, RuleError, Settings  # noqa: E402


def world_from_server(client, shelves):
    state = client.game_state()
    stores = [{"id": s["id"], "name": s["name"], "shelf": shelves[s["id"]]} for s in state["stores"]]
    suppliers = [{"id": s["id"], "name": s["name"], "price": s["pricePerUnit"], "capacity": s["capacityPerTick"]}
                 for s in client.suppliers()]
    zones = [{"id": z["id"], "name": z["name"], "population": z["population"], "storeIds": list(z["storeIds"])}
             for z in state["zones"]]
    return {"zones": zones, "stores": stores, "suppliers": suppliers}, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8081")
    ap.add_argument("--secret", default="changeme-local")
    ap.add_argument("--map", default="Default")
    ap.add_argument("--ticks", type=int, default=30)
    ap.add_argument("--tick-ms", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-world", help="write the map as a simulator world file")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    admin = GameClient(args.server, "", admin_secret=args.secret)

    names = [f"Validate {i + 1} {int(time.time()) % 10000}" for i in range(4)]
    created = admin._request("POST", "/admin/teams/named-bulk", {"names": names}, admin=True)
    maps = {m["name"]: m["id"] for m in admin.admin_maps()}
    for game in admin.admin_games():
        if game.get("status") in ("CREATED", "AUCTION", "PLAYING"):
            admin.admin_cancel(game["gameId"])
    settings = Settings(playing_ticks=args.ticks, max_stores_per_team=100, max_contract_fraction=0.25)
    game_id = admin.admin_init_game({
        "name": "simulator check", "tickIntervalMs": args.tick_ms, "playingTicks": args.ticks,
        "auctionRoundDurationSeconds": 2, "startingBalance": settings.starting_balance,
        "participatingTeamIds": [t["id"] for t in created], "mapId": maps[args.map],
        "auctionMaxStoresPerTeam": settings.max_stores_per_team,
        "maxContractDurationFraction": settings.max_contract_fraction, "auctionStrategy": "SEQUENTIAL"})["gameId"]
    admin.admin_publish(game_id)

    events = queue.Queue()
    clients = {}
    for t in created:
        client = GameClient(args.server, t["apiKey"])
        client.me()
        clients[t["name"]] = client
        EventStream(client, lambda n, d, team=t["name"]: events.put((team, n, d)), lambda *_: None).start()
    teams = list(clients)
    time.sleep(1.5)
    shelves = {s["id"]: clients[teams[0]].store(s["id"])["shelfCapacity"] for s in clients[teams[0]].game_state()["stores"]}
    admin.admin_start_auction(game_id)

    # ---- auction: house (k mod 4) bids on round k; every fifth outpost gets no bid ----
    seen, order = set(), []
    first = clients[teams[0]]
    while True:
        try:
            team, name, data = events.get(timeout=0.2)
        except queue.Empty:
            if first.game_state()["phase"] == "PLAYING":
                break
            continue
        if name == "auction" and data.get("status") == "OPEN" and data["roundId"] not in seen:
            seen.add(data["roundId"])
            k = len(order)
            order.append(data["storeName"])
            if k % 5 != 4:
                clients[teams[k % 4]].bid(data["roundId"], 500 + 10 * k)

    world, state = world_from_server(first, shelves)
    if args.save_world:
        json.dump(world, open(args.save_world, "w"), indent=1)
    sim = Game(world, teams, settings)
    by_name = {s["name"]: s["id"] for s in world["stores"]}
    for k, store_name in enumerate(order):
        if k % 5 != 4:
            sim.award(by_name[store_name], teams[k % 4], 500 + 10 * k)
    sim.start_playing()
    owners = {s["id"]: s["owner"] for s in state["stores"]}
    problems = []

    def check(what, real, mine, tick):
        if real != mine and not (isinstance(real, float) and abs(real - mine) < 1e-9):
            problems.append(f"tick {tick}: {what}: server {real}, simulator {mine}")

    for sid, store in sim.stores.items():
        check(f"owner of {store['name']}", owners[sid], store["owner"], 0)
    for team in teams:
        check(f"cash of {team}", clients[team].me()["balance"], sim.teams[team]["cash"], 0)

    contract_ids = {}       # server contract id -> simulator contract id
    live = {t: [] for t in teams}
    unmatched = {t: [] for t in teams}   # simulator ids of contracts whose server id is not known yet
    actions = accepted = 0

    history = []
    tick_seen = time.time()

    def act(tick):
        nonlocal actions, accepted
        started = time.time()
        for team in teams:
            client = clients[team]
            for store in [s for s in sim.stores.values() if s["owner"] == team]:
                roll = rng.random()
                try:
                    if roll < 0.3 or tick == 0:
                        price = rng.randint(12, 75)
                        actions += 1
                        client.set_price(store["id"], price)
                        sim.set_price(team, store["id"], price)
                        accepted += 1
                    if rng.random() < 0.45:
                        supplier = rng.choice(world["suppliers"])
                        quantity, duration = rng.randint(5, 160), rng.randint(1, 11)
                        offer = supplier["price"] + rng.choice([0, 0, 0, 1, 3, -1])
                        actions += 1
                        mine, why = None, ""
                        try:
                            mine = sim.sign(team, supplier["id"], store["id"], quantity, offer, duration)
                        except RuleError as e:
                            why = e.message
                        try:
                            client.sign_contract(supplier["id"], store["id"], quantity, offer, duration)
                        except ApiError as e:
                            if mine is not None:
                                problems.append(f"tick {tick}: server refused a contract the simulator took: {e}")
                            continue
                        if mine is None:
                            problems.append(f"tick {tick}: server took a contract the simulator refused ({why}): "
                                            f"{quantity} x {offer} x {duration}, cash {sim.teams[team]['cash']}")
                            continue
                        accepted += 1
                        unmatched[team].append(mine)
                        history.append((tick, team, "sign", mine, store["name"], supplier["name"], quantity, offer, duration, round(time.time() - tick_seen, 3)))
                    if rng.random() < 0.08 and live[team]:
                        server_id = rng.choice(live[team])
                        actions += 1
                        client.cancel_contract(server_id)
                        live[team].remove(server_id)
                        history.append((tick, team, "cancel", contract_ids.get(server_id), server_id, round(time.time() - tick_seen, 3)))
                        if server_id in contract_ids:
                            sim.cancel(team, contract_ids[server_id])
                        accepted += 1
                except (ApiError, RuleError) as e:
                    problems.append(f"tick {tick}: action failed on one side only: {e}")
        # Actions must all land between two ticks, or the two sides apply them at different times.
        if first.game_state()["tick"] != tick:
            print(f"INVALID RUN: the server moved past tick {tick} while its actions were being sent "
                  f"({time.time() - started:.2f}s); {len(problems)} differences before that. Use a longer --tick-ms.")
            sys.stdout.flush()
            os._exit(2)

    act(0)
    got = {t: {} for t in teams}        # per house: events of the tick being collected
    current = {t: None for t in teams}
    done_tick = 0
    while done_tick < args.ticks:
        team, name, data = events.get(timeout=30)
        if name == "tick":
            current[team] = data["tick"]
            got[team] = {"tick": data}
        elif name in ("zone-stats", "market", "contracts") and current[team] is not None:
            got[team][name] = data
        tick = done_tick + 1
        if not all(current[t] == tick and "contracts" in got[t] and "market" in got[t] and "zone-stats" in got[t]
                   for t in teams):
            continue
        sim.step()
        done_tick = tick
        tick_seen = time.time()
        before = len(problems)
        for zone in got[teams[0]]["zone-stats"]["zones"]:
            for s in zone["stores"]:
                check(f"rating of {s['storeName']}", float(s["rating"]), sim.stores[s["storeId"]]["rating"], tick)
        for row in got[teams[0]]["tick"]["leaderboard"]:
            t = row["teamName"]
            check(f"cash of {t}", row["balance"], sim.teams[t]["cash"], tick)
            check(f"revenue of {t}", row["totalRevenue"], sim.teams[t]["revenue"], tick)
            check(f"score of {t}", row["score"], sim.score(t), tick)
        for t in teams:
            for s in got[t]["market"]["stores"]:
                check(f"stock of {s['storeName']}", s["usedShelfSpace"], sim.stores[s["storeId"]]["stock"] or 0, tick)
            # The server does not return a contract's id when it is signed: ids are handed out in
            # order, so a house's new ids, sorted, match its signings in order.
            data = got[t]["contracts"]
            fresh = sorted({c["contractId"] for c in data["contracts"]} | set(data.get("expired") or [])
                           | set(data.get("cancelled") or []))
            for server_id in fresh:
                if server_id not in contract_ids and unmatched[t]:
                    contract_ids[server_id] = unmatched[t].pop(0)
            live[t] = []
            for c in got[t]["contracts"]["contracts"]:
                live[t].append(c["contractId"])
                if c["contractId"] not in contract_ids:
                    problems.append(f"tick {tick}: server contract {c['contractId']} unknown to the simulator: {c}")
                    continue
                mine = sim.contracts[contract_ids[c["contractId"]]]
                check(f"status of contract {c['contractId']}", c["status"], mine["status"], tick)
                check(f"start of contract {c['contractId']}", c.get("startTick"), mine["start"], tick)
            mine_live = sum(1 for c in sim.contracts.values() if c["team"] == t and c["status"] in ("QUEUED", "ACTIVE"))
            check(f"live contracts of {t}", len(live[t]), mine_live, tick)
        if len(problems) > before and not before:
            print("FIRST BAD TICK", tick)
            for line in problems: print("  ", line)
            for h in history:
                if h[0] >= tick - 2: print("   action", h)
            for t in teams:
                print("   server contracts", t, [(c["contractId"], contract_ids.get(c["contractId"]), c["storeId"], c["quantityPerTick"], c["status"], c.get("startTick"), c["endTick"]) for c in got[t]["contracts"]["contracts"]])
                print("   sim contracts   ", t, [(c["id"], c["store"], c["quantity"], c["status"], c["start"], c["end"]) for c in sim.contracts.values() if c["team"] == t and c["status"] in ("QUEUED", "ACTIVE")])
            sys.stdout.flush()
            os._exit(1)
        if tick < args.ticks:
            for s in first.suppliers():
                check(f"used capacity of {s['name']}", s["usedCapacity"], sim.suppliers[s["id"]]["used"], tick)
            act(tick)

    print(f"{args.map}: {args.ticks} ticks, {actions} actions tried, {accepted} accepted, "
          f"{len(sim.contracts)} contracts, {len(problems)} differences")
    for line in problems[:25]:
        print("  " + line)
    sys.stdout.flush()
    os._exit(1 if problems else 0)


if __name__ == "__main__":
    main()
