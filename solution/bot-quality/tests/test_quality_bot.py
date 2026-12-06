from __future__ import annotations

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quality_bot import QualityBot  # noqa: E402


class FakeClient:
    def __init__(self):
        self.bids = []

    def bid(self, rid, amount):
        self.bids.append((rid, amount))
        return {}


def world(cash=100_000, rivals=None, owned_by_me=(), closed=(), n_stores=12):
    """Twelve outposts: a hub touching tribes A and B, singles, and one rival-owned; three rival houses."""
    cl = FakeClient()
    b = QualityBot(cl, {}, 50, "t", None, True)
    b.team = "me"
    b.cash = cash
    b.settings = {"maxStoresPerTeam": 2, "minBid": 1, "maxBid": 1_000_000, "startingBalance": 100_000,
                  "bidCooldownMs": 500, "roundDurationSeconds": 10}
    b.zones = {"A": 800, "B": 600, "C": 300}
    layout = {1: ("Hub", ["A", "B"], 700), 2: ("A1", ["A"], 400), 3: ("B1", ["B"], 400),
              4: ("C1", ["C"], 400), 5: ("C2", ["C"], 400), 6: ("A2", ["A"], 400),
              7: ("A3", ["A"], 400), 8: ("B2", ["B"], 400), 9: ("B3", ["B"], 400),
              10: ("C3", ["C"], 400), 11: ("A4", ["A"], 400), 12: ("B4", ["B"], 400)}
    for sid, (name, zs, shelf) in list(layout.items())[:n_stores]:
        owner = "me" if sid in owned_by_me else ("R1" if sid == 5 else None)
        b.stores[sid] = {"id": sid, "name": name, "zones": zs, "shelf": shelf, "owner": owner, "rating": 3.0}
        b.by_name[name] = b.stores[sid]
    for sid in closed:
        b.rounds[100 + sid] = {"storeName": b.stores[sid]["name"], "status": "CLOSED"}
    b.suppliers = [{"id": 1, "pricePerUnit": 20, "capacityPerTick": 2000, "productCategory": "PRODUCE"}]
    b.balances = {"me": cash, **(rivals or {f"R{i}": 100_000 for i in range(1, 4)})}
    b.present = None
    return b


class Limits(unittest.TestCase):
    def test_hub_gets_a_real_limit_and_beats_single_tribe_store(self):
        b = world()
        hub, _ = b.bid_limit(b.stores[1])
        small, _ = b.bid_limit(b.stores[4])
        self.assertGreater(hub, 0)
        self.assertGreaterEqual(hub, small)
        self.assertLessEqual(hub, b.cash - 6_000)           # never touches the cash kept for stock

    def test_limit_never_exceeds_richest_rival_plus_one(self):
        rivals = {"R1": 20_000, "R2": 15_000}
        b = world(rivals=rivals)
        limit, _ = b.bid_limit(b.stores[1])
        self.assertLessEqual(limit, 20_001)

    def test_less_cash_means_lower_limit(self):
        hi, _ = world(cash=100_000).bid_limit(world(cash=100_000).stores[1])
        w = world(cash=25_000)
        lo, _ = w.bid_limit(w.stores[1])
        self.assertGreaterEqual(hi, lo)
        self.assertLessEqual(lo, 25_000)

    def test_full_slots_means_no_bid(self):
        b = world(owned_by_me=(2, 3))
        self.assertEqual(b.bid_limit(b.stores[1]), (0, 0))

    def test_must_win_falls_back_to_parent_rules(self):
        # no outpost, only the last outpost left: parent's all-in rule applies (urgency 2)
        b = world(closed=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12))
        limit, urgency = b.bid_limit(b.stores[1])
        self.assertEqual(urgency, 2)
        self.assertGreater(limit, 40_000)

    def test_unknown_tribe_links_falls_back(self):
        b = world()
        b.stores[1]["zones"] = None
        limit, urgency = b.bid_limit(b.stores[1])          # parent copes with unknown links
        self.assertIsInstance(limit, int)

    def test_cache_reused_until_state_changes(self):
        b = world()
        b.bid_limit(b.stores[1])
        key, res = b.q_cache_key, b.q_cache
        b.bid_limit(b.stores[1])
        self.assertIs(b.q_cache, res)
        b.cash -= 1000
        b.bid_limit(b.stores[1])
        self.assertNotEqual(b.q_cache_key, key)


class Amounts(unittest.TestCase):
    def setUp(self):
        self.b = world()

    def test_early_shot_is_cheap(self):
        self.assertEqual(self.b.q_amount(0, 40_000, 1, 1.2, 0, float("inf")), 10_000)   # 25% of the limit

    def test_final_shot_raises_visible_price(self):
        self.assertEqual(self.b.q_amount(5_000, 40_000, 5_150, 0.5, 0, float("inf")), 11_000)   # 2.2 x 5000

    def test_final_shot_is_capped_by_limit(self):
        self.assertEqual(self.b.q_amount(30_000, 40_000, 30_900, 0.5, 0, float("inf")), 40_000)

    def test_lock_bid_when_affordable(self):
        self.assertEqual(self.b.q_amount(5_000, 40_000, 5_150, 0.5, 0, 30_001), 30_001)

    def test_must_win_bids_limit(self):
        self.assertEqual(self.b.q_amount(0, 50_000, 1, 1.2, 2, float("inf")), 50_000)


class Step(unittest.TestCase):
    def open_round(self, b, high=0, leader=None, left=0.9):
        now = time.time()
        b.rounds[7] = {"roundId": 7, "storeName": "Hub", "status": "OPEN", "currentHighBid": high,
                       "currentLeader": leader, "endsAtEpochMs": int((now + left + b.rtt + 0.15 + b.server_now() - now) * 1000)}
        b.phase = "AUCTION"

    def test_places_a_bid_inside_the_window(self):
        b = world()
        self.open_round(b, left=0.9)
        b.auction_step()
        self.assertEqual(len(b.client.bids), 1)
        rid, amt = b.client.bids[0]
        self.assertEqual(rid, 7)
        self.assertLessEqual(amt, b.cash)

    def test_no_bid_when_leading(self):
        b = world()
        self.open_round(b, high=900, leader="me")
        b.auction_step()
        self.assertEqual(b.client.bids, [])

    def test_no_bid_outside_window(self):
        b = world()
        self.open_round(b, left=8.0)
        b.auction_step()
        self.assertEqual(b.client.bids, [])

    def test_bid_does_not_repeat_within_cooldown(self):
        b = world()
        self.open_round(b, left=0.9)
        b.auction_step()
        b.rounds[7]["currentLeader"] = "R2"
        b.rounds[7]["currentHighBid"] = 20_000
        b.auction_step()
        self.assertEqual(len(b.client.bids), 1)


class Learning(unittest.TestCase):
    def test_closed_round_updates_observations(self):
        b = world()
        b.bid_limit(b.stores[1])
        b.rounds[7] = {"roundId": 7, "storeName": "Hub", "status": "OPEN", "currentHighBid": 1000}
        b.on_auction({"roundId": 7, "storeName": "Hub", "status": "CLOSED", "currentHighBid": 30_000,
                      "currentLeader": "R2", "winOutcome": "HIGH_BIDDER"})
        self.assertEqual(len(b.q_obs), 1)
        self.assertEqual(b.q_obs[0][0], 30_000.0)

    def test_reset_clears_state(self):
        b = world()
        b.q_obs.append((1.0, 2.0))
        b.reset()
        self.assertEqual(b.q_obs, [])


if __name__ == "__main__":
    unittest.main()
