#!/usr/bin/env python3
"""Unit tests for the arithmetic we rely on: demand, ratings, contracts, score.

    python test_rules.py            (or: python -m unittest test_rules -v)

They run against the offline engine, which validate.py checks against the real
server. The numbers asserted here are the ones quoted in docs/ONBOARDING.md, so
a failure means either the engine or our understanding of a rule has changed.
The last tests check the bot's own arithmetic against the engine.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bot"))
sys.path.insert(0, os.path.join(HERE, "..", "maps"))

from engine import Game, RuleError, Settings  # noqa: E402


def world(stores=1, population=1000, shelf=10000, drills=((20, 5000),)):
    """One tribe served by `stores` outposts, and the given drills as (price, capacity)."""
    return {"stores": [{"id": i + 1, "name": f"S{i + 1}", "shelf": shelf} for i in range(stores)],
            "zones": [{"id": 1, "name": "Z", "population": population, "storeIds": list(range(1, stores + 1))}],
            "suppliers": [{"id": i + 1, "name": f"D{i + 1}", "price": p, "capacity": c}
                          for i, (p, c) in enumerate(drills)]}


def game(teams=1, ticks=50, **kw):
    g = Game(world(stores=teams, **kw), [f"T{i + 1}" for i in range(teams)], Settings(playing_ticks=ticks))
    for i in range(teams):
        g.award(i + 1, f"T{i + 1}", 0)
    g.start_playing()
    return g


class Demand(unittest.TestCase):
    def test_reservation_price_is_three_times_the_average_drill_price(self):
        g = game(drills=((20, 5000), (30, 5000)))
        self.assertEqual(g.reservation_price(), 75)

    def test_sales_follow_the_linear_demand_curve(self):
        g = game()                              # reservation 60, 1000 customers x 1.5
        g.stores[1]["stock"] = 10000
        g.set_price("T1", 1, 30)
        g.step()
        self.assertEqual(g.last_sales[1], 750)                 # 1500 x (1 - 30/60)
        self.assertEqual(g.teams["T1"]["revenue"], 750 * 30)

    def test_nothing_sells_at_the_reservation_price(self):
        g = game()
        g.stores[1]["stock"] = 10000
        g.set_price("T1", 1, 60)
        g.step()
        self.assertEqual(g.last_sales[1], 0)

    def test_no_price_gives_the_stock_away(self):
        g = game()
        g.stores[1]["stock"] = 10000
        g.step()
        self.assertEqual(g.last_sales[1], 1500)
        self.assertEqual(g.teams["T1"]["revenue"], 0)

    def test_sales_are_limited_by_stock(self):
        g = game()
        g.stores[1]["stock"] = 100
        g.set_price("T1", 1, 30)
        g.step()
        self.assertEqual(g.last_sales[1], 100)

    def test_customers_are_split_by_rating(self):
        g = game(teams=2)
        g.stores[1]["rating"], g.stores[2]["rating"] = 4.0, 1.0
        for sid, team in ((1, "T1"), (2, "T2")):
            g.stores[sid]["stock"] = 10000
            g.set_price(team, sid, 30)
        g.step()
        self.assertEqual((g.last_sales[1], g.last_sales[2]), (600, 150))     # 800 and 200 customers


class Ratings(unittest.TestCase):
    def one_tick(self, stock, price=30):
        g = game()
        g.stores[1]["stock"] = stock
        g.set_price("T1", 1, price)
        g.step()
        return g.stores[1]["rating"] - 3.0

    def test_serving_everyone_willing_gains_0_004(self):
        self.assertAlmostEqual(self.one_tick(10000), 0.004)

    def test_serving_80_percent_changes_nothing(self):
        self.assertAlmostEqual(self.one_tick(600), 0.0)

    def test_an_empty_shelf_loses_0_04(self):
        self.assertAlmostEqual(self.one_tick(0), -0.04)

    def test_an_empty_shelf_costs_nothing_if_nobody_is_willing(self):
        self.assertAlmostEqual(self.one_tick(0, price=61), 0.0)

    def test_a_high_price_with_a_full_shelf_is_not_a_stockout(self):
        self.assertAlmostEqual(self.one_tick(10000, price=55), 0.004)

    def test_cheaper_than_the_tribe_average_gains_rating(self):
        g = game(teams=2)
        for sid, team, price in ((1, "T1", 24), (2, "T2", 36)):
            g.stores[sid]["stock"] = 10000
            g.set_price(team, sid, price)
        g.step()
        sold = {1: g.last_sales[1], 2: g.last_sales[2]}
        average = (24 * sold[1] + 36 * sold[2]) / (sold[1] + sold[2])
        self.assertAlmostEqual(g.stores[1]["rating"] - 3.0, 0.004 + 0.05 * (average - 24) / average)
        self.assertAlmostEqual(g.stores[2]["rating"] - 3.0, 0.004 + 0.05 * (average - 36) / average)
        self.assertGreater(g.stores[1]["rating"], g.stores[2]["rating"])

    def test_price_has_no_effect_with_a_single_seller(self):
        g = game(teams=2)
        g.stores[1]["stock"] = 10000
        g.set_price("T1", 1, 50)
        g.set_price("T2", 2, 61)                 # owned, but sells nothing
        g.step()
        self.assertAlmostEqual(g.stores[1]["rating"] - 3.0, 0.004)

    def test_rating_stays_between_0_5_and_5(self):
        g = game(ticks=200)
        g.set_price("T1", 1, 30)
        for _ in range(100):
            g.step()
        self.assertEqual(g.stores[1]["rating"], 0.5)
        self.assertEqual(round((3.0 - 0.5) / 0.04), 62)       # ticks from 3.0 to the floor: "about 63"


class Contracts(unittest.TestCase):
    def test_cost_is_paid_up_front(self):
        g = game()
        g.sign("T1", 1, 1, 10, 20, 5)
        self.assertEqual(g.teams["T1"]["cash"], 100000 - 10 * 20 * 5)

    def test_n_ticks_deliver_n_minus_1_times(self):
        g = game()
        g.set_price("T1", 1, 61)                 # sell nothing, so the stock shows deliveries
        g.sign("T1", 1, 1, 10, 20, 5)
        for _ in range(8):
            g.step()
        self.assertEqual(g.stores[1]["stock"], 40)

    def test_a_one_tick_contract_delivers_nothing(self):
        g = game()
        g.sign("T1", 1, 1, 10, 20, 1)
        for _ in range(3):
            g.step()
        self.assertFalse(g.stores[1]["stock"])

    def test_offer_below_the_listed_price_is_rejected(self):
        with self.assertRaises(RuleError):
            game().sign("T1", 1, 1, 10, 19, 5)

    def test_longest_contract_is_a_tenth_of_the_game(self):
        g = game(ticks=50)
        g.sign("T1", 1, 1, 1, 20, 5)
        with self.assertRaises(RuleError) as ctx:
            g.sign("T1", 1, 1, 1, 20, 6)
        self.assertIn("5", ctx.exception.message)   # the bot reads the limit from this message

    def test_deliveries_beyond_the_shelf_are_lost(self):
        g = game(shelf=15)
        g.set_price("T1", 1, 61)
        g.sign("T1", 1, 1, 10, 20, 5)
        for _ in range(8):
            g.step()
        self.assertEqual(g.stores[1]["stock"], 15)

    def test_cancelling_refunds_80_percent_of_the_rest(self):
        g = game()
        cid = g.sign("T1", 1, 1, 10, 20, 5)
        g.step()                                  # active from tick 1
        g.step()                                  # one delivery, one tick used
        before = g.teams["T1"]["cash"]
        g.cancel("T1", cid)
        self.assertEqual(g.teams["T1"]["cash"] - before, int(0.8 * 10 * 20 * 4))

    def test_a_full_drill_queues_and_serves_the_highest_offer_first(self):
        g = game(teams=3, drills=((20, 10),))
        first = g.sign("T1", 1, 1, 10, 20, 3)
        g.step()
        low = g.sign("T2", 1, 2, 10, 20, 5)
        high = g.sign("T3", 1, 3, 10, 25, 5)
        g.step()
        self.assertEqual((g.contracts[low]["status"], g.contracts[high]["status"]), ("QUEUED", "QUEUED"))
        g.step()                                  # tick 3: the first contract ends, capacity frees up
        g.step()
        self.assertEqual(g.contracts[first]["status"], "EXPIRED")
        self.assertEqual((g.contracts[low]["status"], g.contracts[high]["status"]), ("QUEUED", "ACTIVE"))

    def test_a_contract_queued_to_its_end_expires_without_refund(self):
        g = game(teams=2, drills=((20, 10),))
        g.sign("T1", 1, 1, 10, 20, 5)
        g.step()
        stuck = g.sign("T2", 1, 2, 10, 20, 2)
        cash = g.teams["T2"]["cash"]
        for _ in range(3):
            g.step()
        self.assertEqual(g.contracts[stuck]["status"], "EXPIRED")
        self.assertEqual(g.teams["T2"]["cash"], cash)


class Score(unittest.TestCase):
    def test_net_worth(self):
        g = game(drills=((20, 5000), (30, 5000)))
        g.set_price("T1", 1, 100)
        g.sign("T1", 2, 1, 10, 30, 5)             # bought at 30, valued at the cheapest drill's 20
        g.step()
        g.step()
        cash = 100000 - 10 * 30 * 5
        self.assertEqual(g.stores[1]["stock"], 10)
        self.assertEqual(g.score("T1"), cash + 10 * 20 + int(0.8 * 10 * 30 * 4))

    def test_what_was_paid_for_an_outpost_is_gone(self):
        g = Game(world(), ["T1"], Settings())
        g.award(1, "T1", 40000)
        self.assertEqual(g.score("T1"), 60000)


class BotArithmetic(unittest.TestCase):
    """The bot's own formulas, checked against the engine."""

    def play(self, **settings):
        from harness import bot_field, load_world, run_game
        return run_game(load_world("forty-20x2"), Settings(playing_ticks=120, **settings), bot_field(20, [{}]), seed=7)

    def test_profit_maximising_price(self):
        from bot import Bot
        bot = Bot(None, {}, quiet=True)
        bot.suppliers = [{"pricePerUnit": 20}]
        price, sold, profit = bot.best_price(1500, 0, 22)
        self.assertEqual(price, 41)               # (reservation 60 + cost 22) / 2
        self.assertAlmostEqual(sold, 1500 * (1 - 41 / 60))
        price, sold, _ = bot.best_price(1500, 300, 22)        # a small shelf: price up until it just sells out
        self.assertAlmostEqual(sold, 300)
        self.assertAlmostEqual(price, 48)

    def test_the_bot_predicts_its_customers_exactly(self):
        game_, players, _ = self.play()
        for p in players:
            for store in p.bot.my_stores():
                pools = {s["id"]: 0 for s in game_.stores.values()}
                for zone in game_.zones:
                    owned = [game_.stores[i] for i in zone["storeIds"] if game_.stores[i]["owner"]]
                    total = sum(s["rating"] for s in owned)
                    for s in owned:
                        pools[s["id"]] += round(zone["population"] * s["rating"] / total)
                self.assertEqual(sum(p.bot.customers(store)), pools[store["id"]])

    def test_the_bot_measures_a_changed_reservation_price(self):
        for k in (2.4, 3.8):
            _, players, _ = self.play(elasticity_k=k)
            learned = [p.bot.k for p in players if p.bot.my_stores() and p.bot.k]
            self.assertGreater(len(learned), 10)
            for value in learned:
                self.assertAlmostEqual(value, k, delta=0.05 * k)

    def test_the_bot_keeps_the_default_reservation_price_when_it_is_right(self):
        _, players, _ = self.play()
        for p in players:
            if p.bot.suppliers:
                average = sum(s["pricePerUnit"] for s in p.bot.suppliers) / len(p.bot.suppliers)
                self.assertAlmostEqual(p.bot.reservation(), 3.0 * average)

    def test_no_contract_outlives_the_game(self):
        game_, _, _ = self.play()
        self.assertEqual([c for c in game_.contracts.values() if c["status"] in ("QUEUED", "ACTIVE")], [])


class BotFixesAndMainMerge(unittest.TestCase):
    """Regression tests for rollout_auction from main and live-server edge cases."""

    def _fake_client(self, state_fn, store_shelves, balances, suppliers=None):
        class FakeClient:
            last_date = None
            me_calls = 0

            def me(self):
                self.me_calls += 1
                return {"teamName": "Alpha", "displayName": "Alpha", "balance": balances.get("Alpha", 0)}

            def game_state(self):
                return state_fn()

            def map_geometry(self):
                return None     # uploaded map without optional geometry files

            def store(self, sid):
                return {"id": sid, "name": f"S{sid}", "rating": 3.0, "shelfCapacity": store_shelves[sid], "owner": None}

            def suppliers(self):
                return suppliers or [{"id": 1, "name": "D1", "productCategory": "PRODUCE", "qualityTier": "STANDARD",
                                      "pricePerUnit": 20, "capacityPerTick": 5000, "usedCapacity": 0}]

            def leaderboard(self):
                return [{"teamName": k, "score": v, "balance": v, "totalRevenue": 0} for k, v in balances.items()]

            def set_display_name(self, name):
                return None

        return FakeClient()

    def test_lobby_map_switch_resets_stale_stores_and_reads_shelves_from_store_api(self):
        from bot import Bot
        shelves = {1: 310, 2: 400, 10: 150, 11: 900}
        balances = {"Alpha": 0, "Beta": 0}
        current = {"phase": "LOBBY", "tick": 0, "gameName": None, "mapId": 1,
                   "auctionSettings": {"startingBalance": 100000, "maxStoresPerTeam": 2},
                   "stores": [{"id": 1, "name": "Goldsand", "rating": 3.0, "owner": None},
                              {"id": 2, "name": "Dustveil", "rating": 3.0, "owner": None}],
                   "zones": [{"id": 1, "name": "Z1", "population": 500, "storeIds": [1, 2]}]}
        client = self._fake_client(lambda: current, shelves, balances)
        bot = Bot(client, {}, quiet=True)
        bot.poll()
        self.assertEqual(set(bot.stores), {1, 2})
        self.assertEqual(bot.stores[1]["shelf"], 310)

        # Organizer publishes Round 1 while phase stays LOBBY; store 10 shares a name with Default's store 1.
        current = {"phase": "LOBBY", "tick": 0, "gameName": "Round 1", "mapId": 2,
                   "auctionSettings": {"startingBalance": 100000, "maxStoresPerTeam": 2},
                   "stores": [{"id": 10, "name": "Goldsand", "rating": 3.0, "owner": None},
                              {"id": 11, "name": "Mirage", "rating": 3.0, "owner": None}],
                   "zones": [{"id": 9, "name": "Dune", "population": 800, "storeIds": [10, 11]}]}
        me_before = client.me_calls
        bot.next_poll = 0.0
        bot.poll()
        self.assertEqual(set(bot.stores), {10, 11})
        self.assertEqual(bot.stores[10]["shelf"], 150)
        self.assertEqual(bot.stores[11]["shelf"], 900)
        self.assertEqual(bot.stores[10]["zones"], ["Dune"])
        self.assertGreater(client.me_calls, me_before)      # re-identified after publish wiped active=true

    def test_auction_start_immediately_loads_balances_and_filters_disconnected_houses(self):
        from bot import Bot
        shelves = {1: 400, 2: 400, 3: 400, 4: 400}
        balances = {"Alpha": 100000, "Beta": 100000, "Ghost1": 100000, "Ghost2": 100000}
        state = {"phase": "LOBBY", "tick": 0, "gameName": "Round 1", "mapId": 2,
                 "auctionSettings": {"startingBalance": 100000, "maxStoresPerTeam": 2},
                 "lobbyTeams": [{"name": "Alpha", "connected": True}, {"name": "Beta", "connected": True},
                                {"name": "Ghost1", "connected": False}, {"name": "Ghost2", "connected": False}],
                 "stores": [{"id": i, "name": f"S{i}", "rating": 3.0, "owner": None} for i in range(1, 5)],
                 "zones": [{"id": 1, "name": "Z1", "population": 600, "storeIds": [1, 2, 3, 4]}]}
        client = self._fake_client(lambda: state, shelves, balances)
        bot = Bot(client, {}, quiet=True)
        bot.poll()                                          # sets next_slow_poll 5 s in the future
        state = dict(state, phase="AUCTION")
        state.pop("lobbyTeams")
        bot.next_poll = 0.0
        bot.poll()                                          # must fetch leaderboard immediately despite slow_poll
        self.assertEqual(len(bot.balances), 4)
        view = bot.auction_view()
        self.assertEqual(view["rival_slots"], 2)            # only Beta is counted, not Ghost1/Ghost2
        self.assertEqual(view["rival_money"], 100000)

        # If Ghost1 connects late and leads a round, it is immediately recognized as active.
        bot.on_auction({"roundId": 1, "storeName": "S1", "status": "OPEN", "currentHighBid": 5000,
                        "currentLeader": "Ghost1", "endsAtEpochMs": 0})
        self.assertEqual(bot.auction_view()["rival_slots"], 4)

    def test_rollout_auction_runs_and_caps_at_richest_rival(self):
        from harness import bot_field, load_world, run_game
        game_, players, auction = run_game(load_world("default"), Settings(playing_ticks=60),
                                           bot_field(8, [{"rollout_auction": 1, "rollout_samples": 8}]), seed=3)
        self.assertGreater(len(auction), 0)
        # Cap check: if every rival has at most 12,000 left, rollout bid limit never exceeds 12,001.
        bot = players[0].bot
        bot.cash = 90000
        bot.balances = {p.team: (90000 if p.team == bot.team else 12000) for p in players}
        for s in bot.stores.values():
            s["owner"] = None
        bot.rounds.clear()
        bot.rollout_cache.clear()
        store = next(iter(bot.stores.values()))
        limit, _ = bot.bid_limit(store)
        self.assertGreater(limit, 0)
        self.assertLessEqual(limit, 12001)

    def test_game_client_reuses_keepalive_socket(self):
        import http.server
        import socketserver
        import threading
        from api import GameClient

        conns = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                conns.append(self.connection.fileno())
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with socketserver.TCPServer(("127.0.0.1", 0), Handler) as srv:
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                c = GameClient(f"http://127.0.0.1:{port}", "key")
                self.assertEqual(c.me(), {"ok": True})
                self.assertEqual(c.game_state(), {"ok": True})
                self.assertEqual(c.suppliers(), {"ok": True})
                self.assertEqual(len(set(conns)), 1)        # all three calls reused one TCP connection
                c._close_conn()
            finally:
                srv.shutdown()


if __name__ == "__main__":
    unittest.main()
