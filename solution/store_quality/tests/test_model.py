from __future__ import annotations

import math
import unittest

from store_quality.model import (
    Econ, Market, Rival, StoreQualityModel, StoreSpec, ZoneSpec, learn_rho, tick_profit,
)

ECON = Econ(reservation=60.0, unit_cost=22.0, selling_ticks=50, shelf_fill=1.0, our_rating_edge=1.0)


def model(zones, stores, rivals=None, me="me", cash=100_000, econ=ECON, mkt=None):
    rivals = rivals if rivals is not None else [Rival(f"r{i}", 100_000, 0) for i in range(6)]
    return StoreQualityModel(zones, stores, econ, mkt or Market(risk_aversion=0.0), me, cash, rivals)


def solo(sid=1, shelf=400, pop=400, owner=None):
    return [ZoneSpec(1, pop, (sid,))], [StoreSpec(sid, f"S{sid}", shelf, (1,), owner)]


class TickProfit(unittest.TestCase):
    def brute(self, A, S):
        best = 0.0
        p = 0.0
        while p < 60:
            u = min(A * (1 - p / 60.0), S)
            best = max(best, u * (p - 22.0))
            p += 0.01
        return best

    def test_matches_brute_force(self):
        for A, S in [(50, 400), (400, 100), (1000, 120), (300, 300), (90, 30), (5, 1000)]:
            got, price, units, _ = tick_profit(A, S, ECON)
            self.assertAlmostEqual(got, self.brute(A, S), delta=max(0.5, 0.002 * got))
            self.assertLessEqual(units, S + 1e-9)

    def test_binding_flag(self):
        self.assertEqual(tick_profit(1000, 100, ECON)[3], "shelf")
        self.assertEqual(tick_profit(100, 1000, ECON)[3], "demand")

    def test_no_margin_no_profit(self):
        self.assertEqual(tick_profit(500, 500, Econ(20.0, 25.0, 10))[0], 0.0)


class Factors(unittest.TestCase):
    def q(self, zones, stores, sid=1, **kw):
        m = model(zones, stores, **kw)
        return m.assess_all()[sid]

    def test_bigger_tribe_is_better(self):
        a = self.q(*solo(pop=200, shelf=900)).standalone_q
        b = self.q(*solo(pop=600, shelf=900)).standalone_q
        self.assertGreater(b, a)

    def test_shelf_helps_then_saturates(self):
        qs = [self.q(*solo(pop=800, shelf=s)).standalone_q for s in (50, 150, 400, 5000, 50000)]
        self.assertTrue(all(x <= y + 1e-6 for x, y in zip(qs, qs[1:])))
        self.assertAlmostEqual(qs[-1], qs[-2], delta=0.01 * qs[-1])
        self.assertEqual(self.q(*solo(pop=800, shelf=50)).binding, "shelf")
        self.assertEqual(self.q(*solo(pop=100, shelf=5000)).binding, "demand")

    def test_neighbours_hurt(self):
        def with_n(n, owned):
            ids = tuple(range(1, n + 2))
            z = [ZoneSpec(1, 600, ids)]
            st = [StoreSpec(1, "S1", 400, (1,))] + [
                StoreSpec(i, f"S{i}", 400, (1,), "rivalX" if owned else None) for i in ids[1:]]
            return self.q(z, st, rivals=[Rival("r", 100_000, 0)] * 6).standalone_q
        qs = [with_n(n, True) for n in (0, 1, 2, 3)]
        self.assertTrue(all(x > y for x, y in zip(qs, qs[1:])))

    def test_unowned_neighbours_hurt_less_than_owned(self):
        z = [ZoneSpec(1, 600, (1, 2, 3))]
        owned = [StoreSpec(1, "a", 400, (1,)), StoreSpec(2, "b", 400, (1,), "x"), StoreSpec(3, "c", 400, (1,), "y")]
        free = [StoreSpec(1, "a", 400, (1,)), StoreSpec(2, "b", 400, (1,)), StoreSpec(3, "c", 400, (1,))]
        poor = [Rival("x", 5_000, 0)] * 3        # nobody can afford a store -> neighbours stay empty
        self.assertGreater(self.q(z, free, rivals=poor).standalone_q, self.q(z, owned).standalone_q)

    def test_closed_unowned_neighbour_is_gone(self):
        z = [ZoneSpec(1, 600, (1, 2))]
        base = [StoreSpec(1, "a", 400, (1,)), StoreSpec(2, "b", 400, (1,), "x")]
        gone = [StoreSpec(1, "a", 400, (1,)), StoreSpec(2, "b", 400, (1,), None, True)]
        self.assertGreater(self.q(z, gone).standalone_q, self.q(z, base).standalone_q)

    def test_intersection_beats_single_zone_with_same_neighbours(self):
        # store 1 touches zones A and B (pop 300 each); store 4 only zone C (pop 300); each zone has one rival
        zones = [ZoneSpec(1, 300, (1, 2)), ZoneSpec(2, 300, (1, 3)), ZoneSpec(3, 300, (4, 5))]
        st = [StoreSpec(1, "hub", 800, (1, 2)), StoreSpec(2, "a", 400, (1,), "x"),
              StoreSpec(3, "b", 400, (2,), "y"), StoreSpec(4, "edge", 800, (3,)),
              StoreSpec(5, "c", 400, (3,), "z")]
        m = model(zones, st).assess_all()
        self.assertGreater(m[1].standalone_q, m[4].standalone_q)
        self.assertGreater(m[1].zones, m[4].zones)

    def test_intersection_shelf_is_shared(self):
        zones = [ZoneSpec(1, 900, (1,)), ZoneSpec(2, 900, (1,))]
        st = [StoreSpec(1, "hub", 100, (1, 2))]
        a = self.q(zones, st)
        self.assertEqual(a.binding, "shelf")
        self.assertLessEqual(a.units_tick, 100 + 1e-9)

    def test_intersection_lowers_risk(self):
        # two independent coin-flip rivals: spread across two zones vs both in one zone
        one = [ZoneSpec(1, 600, (1, 2, 3))]
        st1 = [StoreSpec(i, f"s{i}", 600, (1,)) for i in (1, 2, 3)]
        two = [ZoneSpec(1, 300, (1, 2)), ZoneSpec(2, 300, (1, 3))]
        st2 = [StoreSpec(1, "s1", 600, (1, 2)), StoreSpec(2, "s2", 600, (1,)), StoreSpec(3, "s3", 600, (2,))]
        riv = [Rival("r", 100_000, 0)] * 2
        cv1 = self.q(one, st1, rivals=riv).cv
        cv2 = self.q(two, st2, rivals=riv).cv
        self.assertLess(cv2, cv1)

    def test_jensen_expected_customers_beat_mean_neighbours(self):
        # E[1/(1+K)] > 1/(1+E[K]); the model must use the exact expectation
        z = [ZoneSpec(1, 1000, (1, 2, 3))]
        st = [StoreSpec(1, "a", 5000, (1,)), StoreSpec(2, "b", 5000, (1,)), StoreSpec(3, "c", 5000, (1,))]
        m = model(z, st)
        m.fit_ownership()
        m.pi = {1: 0.0, 2: 0.5, 3: 0.5}
        m._cache.clear()
        a = m._stats(frozenset([1]))
        exact_customers = a[3][1]
        naive = 1000 / (1 + 1.0)
        self.assertGreater(exact_customers, naive)

    def test_second_store_in_same_zone_is_worth_less_marginally(self):
        z = [ZoneSpec(1, 600, (1, 2, 3))]
        st = [StoreSpec(1, "mine", 500, (1,), "me"), StoreSpec(2, "cand", 500, (1,)), StoreSpec(3, "rival", 500, (1,), "x")]
        z2 = [ZoneSpec(1, 600, (2, 3)), ZoneSpec(2, 600, (4,))]
        st2 = [StoreSpec(1, "mine", 500, (2,), "me"), StoreSpec(2, "cand", 500, (1,)), StoreSpec(3, "rival", 500, (1,), "x"),
               StoreSpec(4, "z2", 500, (2,))]
        same = model(z, st).assess_all()[2]
        self.assertLess(same.marginal_q, same.standalone_q)
        self.assertGreater(same.marginal_q, 0)


class Money(unittest.TestCase):
    def setUp(self):
        self.z = [ZoneSpec(1, 800, (1,)), ZoneSpec(2, 800, (2,))]
        self.st = [StoreSpec(1, "a", 600, (1,)), StoreSpec(2, "b", 600, (2,))]

    def test_win_price_rises_with_rival_cash_then_caps(self):
        prices = []
        for cash in (8_000, 20_000, 60_000, 100_000):
            m = model(self.z, self.st, rivals=[Rival("r", cash, 0)])
            prices.append(m.assess_all()[1].win_price)
        self.assertTrue(all(x <= y for x, y in zip(prices, prices[1:])))
        self.assertLessEqual(prices[0], 8_000 - 6_000 + 1)       # cannot exceed its spendable cash

    def test_no_bidders_means_minimum_bid(self):
        m = model(self.z, self.st, rivals=[Rival("r", 100_000, 2), Rival("q", 1_000, 0)])
        a = m.assess_all()[1]
        self.assertEqual(a.win_price, 1)
        self.assertEqual(a.expected_price, 1)

    def test_poor_rivals_leave_stores_free(self):
        m = model(self.z, self.st, rivals=[Rival("r", 3_000, 0)] * 5)
        m.assess_all()
        self.assertTrue(all(p <= 0.05 for p in m.pi.values()))

    def test_rich_rivals_take_stores(self):
        m = model(self.z, self.st, rivals=[Rival("r", 100_000, 0)] * 8)
        m.assess_all()
        self.assertTrue(all(p >= 0.9 for p in m.pi.values()))

    def test_our_bid_never_exceeds_spendable_cash(self):
        for cash in (500, 9_000, 30_000, 100_000):
            m = model(self.z, self.st, cash=cash)
            for a in m.assess_all().values():
                self.assertLessEqual(a.max_bid, max(0, cash - 6_000))

    def test_cash_scarcity_lowers_bid(self):
        hi = model(self.z, self.st, cash=100_000).assess_all()[1].max_bid
        lo = model(self.z, self.st, cash=15_000).assess_all()[1].max_bid
        self.assertGreater(hi, lo)

    def test_full_slots_means_no_bid(self):
        st = [StoreSpec(1, "a", 600, (1,)), StoreSpec(2, "b", 600, (2,)),
              StoreSpec(3, "m1", 600, (1,), "me"), StoreSpec(4, "m2", 600, (2,), "me")]
        z = [ZoneSpec(1, 800, (1, 3)), ZoneSpec(2, 800, (2, 4))]
        a = model(z, st).assess_all()
        self.assertEqual(a[1].max_bid, 0)

    def test_bid_is_capped_by_richest_rival_lock(self):
        m = model(self.z, self.st, rivals=[Rival("r", 12_000, 0)], mkt=Market(risk_aversion=0.0, theta=5.0))
        a = m.assess_all()[1]
        self.assertLessEqual(a.max_bid, 12_000 - 6_000 + 1)

    def test_dnq_guard_when_we_have_nothing_and_stores_run_out(self):
        z = [ZoneSpec(1, 800, (1,))]
        st = [StoreSpec(1, "last", 600, (1,))]
        a = model(z, st, cash=50_000, rivals=[Rival("r", 100_000, 0)]).assess_all()[1]
        self.assertGreater(a.max_bid, 0)
        self.assertIn("last chance: all-in", a.notes)

    def test_learn_rho(self):
        self.assertEqual(learn_rho([]), 1.0)
        self.assertAlmostEqual(learn_rho([(2000, 4000)] * 8), 0.5, places=6)       # rivals pay half the fair price
        self.assertAlmostEqual(learn_rho([(2000, 4000)]), 0.875, places=6)         # one round: mostly the prior


class Pricing(unittest.TestCase):
    def crowd(self, n_stores, n_rivals, cash=100_000):
        zones = [ZoneSpec(1, 900, tuple(range(1, n_stores + 1)))]
        stores = [StoreSpec(i, f"s{i}", 500, (1,)) for i in range(1, n_stores + 1)]
        return model(zones, stores, rivals=[Rival(f"r{i}", cash, 0) for i in range(n_rivals)])

    def test_prices_follow_the_money_in_the_room_not_the_value(self):
        zones = [ZoneSpec(1, 3000, (1, 2)), ZoneSpec(2, 3000, (3, 4))]
        stores = [StoreSpec(i, f"s{i}", 900, (1 if i < 3 else 2,)) for i in range(1, 5)]
        a = model(zones, stores, rivals=[Rival(f"r{i}", 100_000, 0) for i in range(3)]).assess_all()[1]
        self.assertGreater(a.marginal_q, 3 * a.fair_price)         # worth far more than the cash it takes
        self.assertLess(a.fair_price, 150_000)

    def test_nobody_pays_more_than_the_store_is_worth(self):
        a = self.crowd(10, 8).assess_all()[1]                      # crowded zone: low value
        self.assertLessEqual(a.win_price, 0.9 * a.marginal_q + 1)

    def test_more_rival_cash_raises_the_price(self):
        lo = self.crowd(10, 8, cash=30_000).assess_all()[1].fair_price
        hi = self.crowd(10, 8, cash=100_000).assess_all()[1].fair_price
        self.assertGreater(hi, lo)

    def test_scarce_stores_make_waiting_pointless(self):
        # rivals can absorb every store: no better store will be left for us, so bid for this one now
        scarce = self.crowd(10, 8).assess_all()
        plenty = self.crowd(10, 1).assess_all()
        self.assertGreater(scarce[1].max_bid, 0)
        self.assertGreaterEqual(scarce[1].max_bid, plenty[1].max_bid)

    def test_bid_is_capped_near_the_expected_price(self):
        a = self.crowd(10, 8).assess_all()[1]
        self.assertLessEqual(a.max_bid, 1.3 * a.win_price + 1)


if __name__ == "__main__":
    unittest.main()
