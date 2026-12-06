from __future__ import annotations

import unittest

from store_quality import model_from_rest

GS = {
    "auctionSettings": {"maxStoresPerTeam": 2, "minBid": 1, "maxBid": 1000000, "startingBalance": 100000},
    "zones": [{"id": 1, "population": 800, "storeIds": [1, 2]}, {"id": 2, "population": 500, "storeIds": [2, 3]}],
    "stores": [{"id": 1, "name": "A", "owner": None}, {"id": 2, "name": "Hub", "owner": None},
               {"id": 3, "name": "C", "owner": "RivalX"}],
}
SUP = [{"pricePerUnit": 18, "capacityPerTick": 300}, {"pricePerUnit": 24, "capacityPerTick": 300}]
LB = [{"teamName": "me", "balance": 100000}, {"teamName": "RivalX", "balance": 80000},
      {"teamName": "RivalY", "balance": 100000}, {"teamName": "Spectator", "balance": 0}]


class Rest(unittest.TestCase):
    def build(self, **kw):
        return model_from_rest(GS, {1: 400, 2: 600, 3: 400}, SUP, LB, "me", 100000, playing_ticks=50, **kw)

    def test_parses_world(self):
        m = self.build()
        self.assertEqual(m.stores[2].zones, (1, 2))               # the hub touches both zones
        self.assertEqual({r.name for r in m.rivals}, {"RivalX", "RivalY"})   # not us, not the spectator
        self.assertEqual([r.stores for r in m.rivals if r.name == "RivalX"], [1])
        self.assertAlmostEqual(m.econ.reservation, 3.0 * 21)

    def test_assess(self):
        res = self.build().assess_all()
        self.assertEqual(set(res), {1, 2})                         # owned store 3 is not obtainable
        self.assertGreater(res[2].standalone_q, 0)
        self.assertGreater(res[2].zones, res[1].zones)

    def test_current_store_round(self):
        res = self.build(current_store_id=2).assess_all()
        self.assertEqual(set(res), {1, 2})

    def test_closed_unowned_is_excluded(self):
        res = self.build(closed_unowned=[1]).assess_all()
        self.assertEqual(set(res), {2})


if __name__ == "__main__":
    unittest.main()
