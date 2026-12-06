from __future__ import annotations

import time
import unittest

from spicerush.config import BotConfig, calculate_contract_refund
from spicerush.models import (
    AuctionEvent,
    AuctionSettings,
    ContractsEvent,
    ContractState,
    GameStateResponse,
    InventoryItem,
    MarketEvent,
    MarketStore,
    SSEEvent,
    StateStore,
    StateZone,
    StoreDetailResponse,
    Supplier,
    TickEvent,
    java_round,
)
from spicerush.pricing import optimize_store_price_for_stock, plan_store_prices, simulate_allocate_stock
from spicerush.state import WorldState
from spicerush.supply import plan_contract_cancellations, plan_new_contracts
from spicerush.valuation import decide_auction_bid, evaluate_all_stores

CFG = BotConfig()


def apply(st: WorldState, ev: SSEEvent) -> None:
    st.apply_sse(
        ev,
        rating_delta_scale=CFG.rating_delta_scale,
        fulfillment_target=CFG.fulfillment_target,
        reward_scale=CFG.fulfillment_reward_scale,
        penalty_scale=CFG.stockout_penalty_scale,
        min_rating=CFG.min_rating,
        max_rating=CFG.max_rating,
        demand_per_cust=CFG.demand_per_customer,
        elasticity_k=CFG.demand_elasticity_k,
    )


def detail(store_id: int, owner: str | None, qty: int | None = None, name: str = "", cap: int = 400) -> StoreDetailResponse:
    inv = None if qty is None else (
        (InventoryItem("PRODUCE", "STANDARD", qty),) if qty > 0 else ()
    )
    return StoreDetailResponse(id=store_id, name=name, rating=3.0, shelf_capacity=cap, owner=owner, inventory=inv)


def build_sample_state() -> WorldState:
    st = WorldState("Team Alpha", 100_000)
    st.apply_game_state(
        GameStateResponse(
            phase="PLAYING",
            game_name="Test Match",
            map_id=1,
            tick=1,
            auction_settings=AuctionSettings(),
            team_display_names={"Team Alpha": "Alpha", "Team Beta": "Beta"},
            zones=(StateZone(id=1, name="Sandsong Ridge", population=200, store_ids=(10, 11)),),
            stores=(
                StateStore(id=10, name="Alpha Post", rating=3.0, owner="Team Alpha"),
                StateStore(id=11, name="Beta Post", rating=3.0, owner="Team Beta"),
            ),
        )
    )
    st.apply_store_detail(detail(10, "Team Alpha", name="Alpha Post"))
    st.apply_store_detail(detail(11, "Team Beta", name="Beta Post"))
    st.apply_suppliers([Supplier(1, "Drill A", "PRODUCE", "STANDARD", 20, 500, 0)])
    st.set_confirmed_max_duration(5)
    return st


class TestServerFormulaParity(unittest.TestCase):
    def test_java_round(self) -> None:
        self.assertEqual(java_round(2.5), 3)
        self.assertEqual(java_round(3.5), 4)
        self.assertEqual(java_round(-0.5), 0)

    def test_contract_refund_matches_java(self) -> None:
        # Manual example: 10/tick @ 50 for 5 ticks, activated tick 11, cancelled after tick 13 -> 1200.
        c = ContractState(1, 1, "", 1, 10, 50, 5, 11, 15, "ACTIVE")
        self.assertEqual(calculate_contract_refund(c, 13, 20), 1200)
        q = ContractState(2, 1, "", 1, 10, 50, 5, None, 15, "QUEUED")
        self.assertEqual(calculate_contract_refund(q, 15, 20), 0)
        self.assertEqual(calculate_contract_refund(q, 14, 20), 2000)
        odd = ContractState(3, 1, "", 1, 1, 103, 2, 1, 3, "ACTIVE")
        self.assertEqual(calculate_contract_refund(odd, 2, 20), 83)

    def test_allocate_stock_matches_manual(self) -> None:
        self.assertEqual(simulate_allocate_stock(7, [40, 60]), [3, 4])
        self.assertEqual(simulate_allocate_stock(1, [10, 10]), [1, 0])


class TestPricing(unittest.TestCase):
    def test_stockout_shield_and_scarcity_pricing(self) -> None:
        st = build_sample_state()
        snap = st.snapshot()
        decisions = plan_store_prices(CFG, snap)
        self.assertEqual(len(decisions), 1)
        self.assertTrue(decisions[0].shield_active)
        self.assertGreaterEqual(decisions[0].target_price, 1000)

        store = snap.my_owned_stores()[0]
        p_ample, _, _ = optimize_store_price_for_stock(CFG, snap, store, 200, 0)
        p_tight, sold_tight, dem_tight = optimize_store_price_for_stock(CFG, snap, store, 30, 0)
        self.assertGreater(p_tight, p_ample)
        self.assertLessEqual(sold_tight, 30)
        self.assertLessEqual(dem_tight, 40)

    def test_rival_price_inference_from_rating_delta(self) -> None:
        # Manual worked example: we price 40 with stock 50, rival prices 20; our next rating 2.981778.
        st = build_sample_state()
        st.apply_store_detail(detail(10, "Team Alpha", qty=50, name="Alpha Post"))
        st.record_set_price(10, 40)
        st.record_pre_tick_expectations()
        apply(st, SSEEvent(tick=TickEvent(tick=2, phase="PLAYING")))
        apply(st, SSEEvent(market=MarketEvent(stores=(MarketStore(10, "Alpha Post", 2.98177778, 400, 0, ()),))))
        snap = st.snapshot()
        self.assertIn(1, snap.zone_rival_price_ema)
        self.assertAlmostEqual(snap.zone_rival_price_ema[1], 20.0, delta=6.0)


class TestSupply(unittest.TestCase):
    def test_contract_arbitrage_and_late_game_duration(self) -> None:
        st = build_sample_state()
        st.apply_store_detail(detail(10, "Team Alpha", qty=120, name="Alpha Post"))
        apply(st, SSEEvent(tick=TickEvent(tick=4, phase="PLAYING")))
        apply(st, SSEEvent(contracts=ContractsEvent(contracts=(
            ContractState(101, 1, "", 10, 50, 20, 5, None, 5, "QUEUED"),
            ContractState(102, 1, "", 10, 50, 20, 5, 1, 5, "ACTIVE"),
        ))))
        cancels = plan_contract_cancellations(CFG, st.snapshot())
        self.assertEqual({c.contract_id for c in cancels}, {101, 102})

        # Tick 48 of 50 with empty shelf: optimal non-expiring duration = (50 - 48) + 1 = 3.
        st.apply_store_detail(detail(10, "Team Alpha", qty=0, name="Alpha Post"))
        apply(st, SSEEvent(tick=TickEvent(tick=48, phase="PLAYING")))
        apply(st, SSEEvent(contracts=ContractsEvent(contracts=())))
        orders = plan_new_contracts(CFG, st.snapshot())
        self.assertTrue(orders)
        self.assertEqual(orders[0].request.duration_ticks, 3)

        # Tick 49 of 50: nothing submitted now can ever deliver.
        apply(st, SSEEvent(tick=TickEvent(tick=49, phase="PLAYING")))
        self.assertEqual(plan_new_contracts(CFG, st.snapshot()), [])


class TestAuction(unittest.TestCase):
    def test_multi_zone_valuation_and_sequential_round(self) -> None:
        st = WorldState("Team Alpha", 100_000)
        st.apply_game_state(
            GameStateResponse(
                phase="AUCTION",
                game_name="Auction Test",
                map_id=1,
                tick=0,
                auction_settings=AuctionSettings(round_duration_seconds=2),
                team_display_names={"Team Alpha": "A", "Team Beta": "B", "Team Gamma": "G", "Team Delta": "D"},
                zones=(
                    StateZone(1, "Big Zone A", 450, (1, 2)),
                    StateZone(2, "Big Zone B", 400, (1, 3)),
                    StateZone(3, "Tiny Zone C", 180, (4, 5)),
                ),
                stores=(
                    StateStore(1, "Hub Dual Store", 3.0),
                    StateStore(2, "Single Store A", 3.0),
                    StateStore(3, "Single Store B", 3.0),
                    StateStore(4, "Tiny Store 1", 3.0),
                    StateStore(5, "Tiny Store 2", 3.0),
                ),
            )
        )
        for sid in range(1, 6):
            st.apply_store_detail(StoreDetailResponse(id=sid, name=["", "Hub Dual Store", "Single Store A",
                                                                    "Single Store B", "Tiny Store 1",
                                                                    "Tiny Store 2"][sid],
                                                      rating=3.0, shelf_capacity=420))
        st.apply_suppliers([Supplier(1, "Drill", "PRODUCE", "STANDARD", 20, 2000, 0)])

        vals = evaluate_all_stores(CFG, st.snapshot())
        self.assertGreater(vals[1].lifetime_profit, vals[4].lifetime_profit * 2)

        now_ms = int(time.time() * 1000)
        end_ms = now_ms + 1500
        # SEQUENTIAL auction: exactly one round is open at a time.
        apply(st, SSEEvent(auction=AuctionEvent(11, "Hub Dual Store", 420, 100, "Team Gamma", end_ms, False, "OPEN",
                                                ("Big Zone A", "Big Zone B"))))
        bid = decide_auction_bid(CFG, st.snapshot(), now_epoch_ms=now_ms)
        self.assertIsNotNone(bid)
        assert bid is not None
        self.assertEqual(bid.round_id, 11)
        self.assertGreater(bid.amount, 100)
        self.assertLessEqual(bid.amount, bid.max_willing_bid)

        # We already lead the only open round: the leader cannot raise its own bid.
        apply(st, SSEEvent(auction=AuctionEvent(11, "Hub Dual Store", 420, 900, "Team Alpha", end_ms, False, "OPEN",
                                                ("Big Zone A", "Big Zone B"))))
        self.assertIsNone(decide_auction_bid(CFG, st.snapshot(), now_epoch_ms=now_ms))

        # A round that is too far from its deadline, or inside the final 160 ms, is left alone.
        apply(st, SSEEvent(auction=AuctionEvent(11, "Hub Dual Store", 420, 100, "Team Gamma", now_ms + 60_000, False,
                                                "OPEN", ("Big Zone A", "Big Zone B"))))
        self.assertIsNone(decide_auction_bid(CFG, st.snapshot(), now_epoch_ms=now_ms))
        apply(st, SSEEvent(auction=AuctionEvent(11, "Hub Dual Store", 420, 100, "Team Gamma", now_ms + 100, False,
                                                "OPEN", ("Big Zone A", "Big Zone B"))))
        self.assertIsNone(decide_auction_bid(CFG, st.snapshot(), now_epoch_ms=now_ms))


if __name__ == "__main__":
    unittest.main()
