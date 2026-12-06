import io
import unittest
from unittest.mock import patch
from bot import Bot, game_round, offer, stream_events


class StrategyTests(unittest.TestCase):
    def test_rounding_matches_server(self):
        self.assertEqual([game_round(x) for x in (0.5, 1.5, 2.5)], [1, 2, 3])

    def test_offer_is_optimal_with_integer_demand(self):
        for stock in (1, 5, 50, 1000):
            price, units, profit = offer([103, 51], 63, 22.5, stock)
            self.assertLessEqual(units, stock)
            self.assertEqual(profit, (price - 22.5) * units)
            for candidate in range(1, 63):
                demand = sum(game_round(d * (1 - candidate / 63)) for d in (103, 51))
                self.assertGreaterEqual(profit, (candidate - 22.5) * min(stock, demand))

    def test_customer_allocation(self):
        bot = Bot("http://localhost", "test")
        bot.world = {"stores": [
            {"id": 1, "owner": "a", "rating": 4},
            {"id": 2, "owner": "b", "rating": 2},
            {"id": 3, "owner": None, "rating": 5}],
            "zones": [{"population": 150, "storeIds": [1, 2, 3]},
                      {"population": 30, "storeIds": [1]}]}
        self.assertEqual(bot.market(1), [150, 45])

    def test_sse_multiline_and_comments(self):
        data = b': ping\r\nevent: tick\r\ndata: {"tick": 1,\r\ndata: "phase": "PLAYING"}\r\n\r\n'
        self.assertEqual(list(stream_events(io.BytesIO(data))),
                         [("tick", {"tick": 1, "phase": "PLAYING"})])

    def test_tick_actions_wait_for_market_and_contracts(self):
        bot = Bot("http://localhost", "test")
        bot.world = {"phase": "PLAYING"}
        bot.suppliers = [{"id": 1}]
        with patch.object(bot, "trade") as trade:
            bot.handle("tick", {"tick": 1, "phase": "PLAYING"})
            bot.handle("contracts", {"contracts": []})
            trade.assert_not_called()
            bot.handle("market", {"stores": []})
            bot.handle("contracts", {"contracts": []})
            bot.handle("contracts", {"contracts": []})
            trade.assert_called_once_with([])


if __name__ == "__main__":
    unittest.main()
