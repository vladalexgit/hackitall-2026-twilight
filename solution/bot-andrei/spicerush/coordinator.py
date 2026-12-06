from __future__ import annotations

import logging
import queue
import threading
import time

from .client import (
    APIError,
    GameClient,
    is_error_code,
    parse_balance_hint,
    parse_high_bid_hint,
    parse_max_duration_limit,
)
from .config import BotConfig
from .models import ContractRequest, SSEEvent
from .pricing import plan_store_prices
from .sse import start_sse_stream
from .state import WorldSnapshot, WorldState
from .supply import plan_contract_cancellations, plan_new_contracts
from .valuation import decide_auction_bid

log = logging.getLogger("spicerush")

AUCTION_POLL_S = 0.10
WATCHDOG_S = 2.0
COALESCE_S = 0.040


class Coordinator:
    """
    Orchestrates SSE ingestion, world-map sync, auction bidding, tick-0 fast-start contracts,
    stockout shielding, and coalesced once-per-tick PLAYING execution.
    """

    def __init__(self, cfg: BotConfig, client: GameClient, state: WorldState, stop_event: threading.Event) -> None:
        self.cfg = cfg
        self.client = client
        self.state = state
        self.stop_event = stop_event

        self.last_processed_playing_tick = -1
        self.probed_max_duration = False
        self.logged_final_for_game = False
        self.last_post_deadline_sync = 0.0

    # ------------------------------------------------------------------ bootstrap

    def bootstrap(self) -> None:
        me = self.client.get_me()
        self.state.apply_team_info(me)
        log.info("house identified team=%r displayName=%r balance=%d", me.team_name, me.display_name, me.balance)

        try:
            self._sync_world(force_details=True)
        except Exception as exc:
            log.warning("initial world sync incomplete (game may not be published yet): %s", exc)

        snap = self.state.snapshot()
        if self.cfg.display_name and snap.phase == "LOBBY" and me.display_name != self.cfg.display_name:
            try:
                self.client.set_display_name(self.cfg.display_name)
                log.info("displayName updated to %r", self.cfg.display_name)
            except Exception as exc:
                log.warning("could not set displayName %r: %s", self.cfg.display_name, exc)

    # ------------------------------------------------------------------ main loop

    def run(self) -> None:
        events, _thread = start_sse_stream(self.client, self.stop_event)

        next_auction_poll = time.monotonic()
        next_watchdog = time.monotonic() + WATCHDOG_S
        coalesce_deadline: float | None = None

        while not self.stop_event.is_set():
            now = time.monotonic()
            deadlines = [next_auction_poll, next_watchdog]
            if coalesce_deadline is not None:
                deadlines.append(coalesce_deadline)
            timeout = max(0.0, min(min(deadlines) - now, AUCTION_POLL_S))

            ev: SSEEvent | None
            try:
                ev = events.get(timeout=timeout)
            except queue.Empty:
                ev = None

            if ev is not None:
                result = self._handle_event(ev)
                if result == "finished":
                    if not self.cfg.keep_alive:
                        return
                    coalesce_deadline = None
                elif result == "frames_ready":
                    coalesce_deadline = None
                elif result == "tick_arrived":
                    coalesce_deadline = time.monotonic() + COALESCE_S

            now = time.monotonic()

            if coalesce_deadline is not None and now >= coalesce_deadline:
                coalesce_deadline = None
                if self.state.snapshot().phase == "PLAYING":
                    self._safe(self._step_playing)

            if now >= next_auction_poll:
                next_auction_poll = now + AUCTION_POLL_S
                self._safe(self._auction_poll)

            if now >= next_watchdog:
                next_watchdog = now + WATCHDOG_S
                finished = self._safe(lambda: self._watchdog(coalesce_deadline is not None))
                if finished and not self.cfg.keep_alive:
                    return

    def _safe(self, fn):
        try:
            return fn()
        except Exception as exc:
            if self.stop_event.is_set():
                return None
            log.warning("step error: %s", exc, exc_info=log.isEnabledFor(logging.DEBUG))
            return None

    def _handle_event(self, ev: SSEEvent) -> str | None:
        if ev.connected:
            # Reconcile on every (re)connect: an uncertain write may already have succeeded.
            self._safe(self._refresh_me)
            self._safe(lambda: self._sync_world(force_details=False))
            self._safe(self._check_phase_immediate)
            return None
        if ev.heartbeat:
            return None

        cfg = self.cfg
        tr = self.state.apply_sse(
            ev,
            rating_delta_scale=cfg.rating_delta_scale,
            fulfillment_target=cfg.fulfillment_target,
            reward_scale=cfg.fulfillment_reward_scale,
            penalty_scale=cfg.stockout_penalty_scale,
            min_rating=cfg.min_rating,
            max_rating=cfg.max_rating,
            demand_per_cust=cfg.demand_per_customer,
            elasticity_k=cfg.demand_elasticity_k,
        )

        if tr.game_reset_detected:
            self._reset_local_tracking()
            self._safe(self._refresh_me)
            self._safe(lambda: self._sync_world(force_details=True))
            return None

        if tr.phase_now_finished:
            self._safe(self._on_finished)
            return "finished"

        if tr.auction_opened_or_mod:
            self._safe(self._step_auction)

        if tr.auction_closed:
            # When the final round closes the server enters PLAYING at tick 0 WITHOUT a tick event.
            # Catching it now lets us order supply on tick 0 (first sales on tick 2 instead of 3).
            self._safe(self._refresh_me)
            self._safe(lambda: self._sync_world(force_details=False))
            self._safe(self._ensure_shield_on_owned_stores)
            self._safe(self._check_phase_immediate)

        if tr.all_tick_frames_ready:
            self._safe(self._step_playing)
            return "frames_ready"
        if tr.tick_arrived and self.state.snapshot().phase == "PLAYING":
            return "tick_arrived"
        return None

    def _auction_poll(self) -> None:
        snap = self.state.snapshot()
        if snap.phase != "AUCTION":
            return
        self._step_auction()
        now_ms = int(time.time() * 1000)
        past_deadline = any(
            a.ends_at_epoch_ms > 0 and now_ms > a.ends_at_epoch_ms + 150 for a in snap.open_auctions.values()
        )
        if past_deadline and time.monotonic() - self.last_post_deadline_sync > 0.35:
            self.last_post_deadline_sync = time.monotonic()
            self._sync_world(force_details=False)
            self._check_phase_immediate()

    def _watchdog(self, coalesce_pending: bool) -> bool:
        snap = self.state.snapshot()
        if snap.phase in ("LOBBY", ""):
            # Re-identify periodically: organizer publish/reset clears team.active.
            self._refresh_me()
            self._sync_world(force_details=False)
            self._check_phase_immediate()
        elif snap.phase == "AUCTION":
            self._sync_world(force_details=False)
            self._ensure_shield_on_owned_stores()
            self._check_phase_immediate()
        elif snap.phase == "PLAYING":
            if not coalesce_pending:
                gs = self.client.get_game_state()
                if gs.phase == "FINISHED":
                    self.state.apply_game_state(gs)
                    self._on_finished()
                    return True
                if gs.phase == "LOBBY":
                    self._reset_local_tracking()
                    self.state.apply_game_state(gs)
        elif snap.phase == "FINISHED" and self.cfg.keep_alive:
            gs = self.client.get_game_state()
            if gs.phase != "FINISHED":
                log.info("new game detected after FINISHED (phase=%s); resetting state", gs.phase)
                self._reset_local_tracking()
                self.state.reset_for_new_game()
                self._refresh_me()
                self._sync_world(force_details=True)
        return False

    # ------------------------------------------------------------------ helpers

    def _refresh_me(self) -> None:
        self.state.apply_team_info(self.client.get_me())

    def _reset_local_tracking(self) -> None:
        self.last_processed_playing_tick = -1
        self.probed_max_duration = False
        self.logged_final_for_game = False

    def _check_phase_immediate(self) -> None:
        snap = self.state.snapshot()
        if snap.phase == "AUCTION":
            self._ensure_shield_on_owned_stores()
            self._step_auction()
        elif snap.phase == "PLAYING":
            if snap.tick > self.last_processed_playing_tick:
                self._step_playing()
        elif snap.phase == "FINISHED":
            self._on_finished()

    def _sync_world(self, force_details: bool) -> None:
        gs = self.client.get_game_state()
        map_changed = self.state.apply_game_state(gs)
        if map_changed:
            self.probed_max_duration = False

        if force_details or map_changed or not self.state.snapshot().suppliers:
            try:
                self.state.apply_suppliers(self.client.get_suppliers())
            except Exception as exc:
                log.debug("supplier refresh failed: %s", exc)

        snap = self.state.snapshot()
        for sid, st in snap.stores.items():
            if force_details or map_changed or not st.shelf_known:
                try:
                    self.state.apply_store_detail(self.client.get_store_detail(sid))
                except Exception as exc:
                    log.debug("store detail %d failed: %s", sid, exc)

    # ------------------------------------------------------------------ auction

    def _step_auction(self) -> None:
        if not self.client.can_bid_now():
            return
        snap = self.state.snapshot()
        if snap.phase != "AUCTION":
            return
        if not snap.suppliers:
            self._sync_world(force_details=True)
            snap = self.state.snapshot()

        action = decide_auction_bid(self.cfg, snap)
        if action is None:
            return

        cooldown_ms = snap.auction_settings.bid_cooldown_ms or 500
        log.info(
            "auction: placing bid round=%d store=%r bid=%d ceiling=%d estProfit=%d reason=%s",
            action.round_id, action.store_name, action.amount, action.max_willing_bid,
            action.lifetime_value, action.reason,
        )
        try:
            self.client.place_bid(action.round_id, action.amount, cooldown_ms)
        except APIError as err:
            high = parse_high_bid_hint(err)
            if high is not None:
                self.state.update_auction_high_bid_hint(action.round_id, high)
            bal = parse_balance_hint(err)
            if bal is not None:
                self.state.set_balance_exact(bal)
            if err.code in ("GAME_RESET", "WRONG_PHASE", "STORE_LIMIT_REACHED"):
                self._sync_world(force_details=False)
                self._check_phase_immediate()
            log.debug("auction: bid rejected round=%d: %s", action.round_id, err)

    def _ensure_shield_on_owned_stores(self) -> None:
        """Arm the stockout shield on newly won stores so tick 1 neither sells at 0 nor takes -0.04."""
        snap = self.state.snapshot()
        if snap.phase not in ("AUCTION", "PLAYING"):
            return
        shield = self.cfg.stockout_shield_price(snap)
        for st in snap.my_owned_stores():
            if st.our_set_price == 0 and st.inventory_qty == 0:
                try:
                    self.client.set_pricing(st.id, shield)
                    self.state.record_set_price(st.id, shield)
                    log.info("pricing: armed stockout shield store=%r price=%d", st.name, shield)
                except Exception as exc:
                    log.debug("shield pricing failed for %r: %s", st.name, exc)

    # ------------------------------------------------------------------ playing

    def _probe_exact_max_duration(self, snap: WorldSnapshot) -> None:
        """Discover the exact maxDurationTicks side-effect-free (validation fails before any debit)."""
        if self.probed_max_duration or snap.confirmed_max_duration_ticks > 0:
            return
        owned = snap.my_owned_stores()
        if not owned or not snap.suppliers:
            return
        self.probed_max_duration = True
        sup = snap.suppliers[0]
        try:
            # playingTicks <= 100,000, so 100,001 always trips the exact duration-limit error.
            self.client.submit_contract(
                ContractRequest(
                    supplier_id=sup.id,
                    store_id=owned[0].id,
                    quantity_per_tick=1,
                    offered_price=max(1, sup.price_per_unit),
                    duration_ticks=100_001,
                )
            )
        except APIError as err:
            max_dur = parse_max_duration_limit(err)
            if max_dur is not None:
                self.state.set_confirmed_max_duration(max_dur)
                log.info(
                    "calibrated contract duration cap maxDurationTicks=%d effectivePlayingTicks=%d",
                    max_dur, self.cfg.effective_playing_ticks(self.state.snapshot()),
                )

    def _step_playing(self) -> None:
        snap = self.state.snapshot()
        if snap.phase != "PLAYING" or snap.tick <= self.last_processed_playing_tick:
            return

        if snap.tick == 0:
            self._refresh_me()
            self._sync_world(force_details=False)
            snap = self.state.snapshot()

        if not snap.my_owned_stores():
            self.last_processed_playing_tick = snap.tick
            return

        try:
            self.state.apply_suppliers(self.client.get_suppliers())
        except Exception as exc:
            log.debug("supplier refresh failed: %s", exc)
        self._probe_exact_max_duration(self.state.snapshot())

        snap = self.state.snapshot()
        self.last_processed_playing_tick = snap.tick

        # 1. Cancellations first (frees cash and supplier capacity).
        cancelled_ids: set[int] = set()
        for cd in plan_contract_cancellations(self.cfg, snap):
            try:
                self.client.cancel_contract(cd.contract_id)
            except APIError as err:
                if err.code in ("GAME_RESET", "WRONG_PHASE"):
                    return
                log.debug("contracts: cancel skipped id=%d: %s", cd.contract_id, err)
                continue
            cancelled_ids.add(cd.contract_id)
            self.state.mark_contract_cancelled_local(cd.contract_id)
            self.state.adjust_balance_optimistic(cd.expected_refund)
            log.info(
                "contracts: cancelled tick=%d id=%d refund=%d reason=%s",
                snap.tick, cd.contract_id, cd.expected_refund, cd.reason,
            )

        # 2. New pipeline supply contracts.
        for od in plan_new_contracts(self.cfg, snap, cancelled_ids):
            err: APIError | None = None
            try:
                self.client.submit_contract(od.request)
            except APIError as e:
                err = e
                max_dur = parse_max_duration_limit(e)
                if max_dur is not None:
                    self.state.set_confirmed_max_duration(max_dur)
                    if max_dur >= 2 and od.request.duration_ticks > max_dur:
                        od.request.duration_ticks = max_dur
                        od.upfront_cost = od.request.offered_price * od.request.quantity_per_tick * max_dur
                        try:
                            self.client.submit_contract(od.request)
                            err = None
                        except APIError as e2:
                            err = e2
            if err is not None:
                if err.code in ("GAME_RESET", "WRONG_PHASE"):
                    return
                log.warning(
                    "contracts: submit failed tick=%d store=%r supplier=%r qty=%d dur=%d: %s",
                    snap.tick, od.store_name, od.supplier_name, od.request.quantity_per_tick,
                    od.request.duration_ticks, err,
                )
                continue
            self.state.record_submitted_contract()
            self.state.adjust_balance_optimistic(-od.upfront_cost)
            log.info(
                "contracts: submitted tick=%d store=%r supplier=%r qty=%d offer=%d dur=%d cost=%d",
                snap.tick, od.store_name, od.supplier_name, od.request.quantity_per_tick,
                od.request.offered_price, od.request.duration_ticks, od.upfront_cost,
            )

        # 3. Retail prices (or stockout shield when next tick's shelf will be empty).
        snap_after = self.state.snapshot()
        for pd in plan_store_prices(self.cfg, snap_after):
            if pd.target_price == pd.current_price and pd.current_price > 0:
                continue
            try:
                self.client.set_pricing(pd.store_id, pd.target_price)
            except APIError as err:
                if err.code in ("GAME_RESET", "WRONG_PHASE"):
                    return
                log.warning("pricing: update failed store=%r price=%d: %s", pd.store_name, pd.target_price, err)
                continue
            self.state.record_set_price(pd.store_id, pd.target_price)
            log.info(
                "pricing: updated tick=%d store=%r price=%d nextStock=%d predSold=%d shield=%s",
                snap_after.tick, pd.store_name, pd.target_price, pd.expected_next_stock,
                pd.predicted_sales, pd.shield_active,
            )

        # 4. Snapshot pre-tick expectations for next tick's sales/rival-price inference.
        self.state.record_pre_tick_expectations()

    def _on_finished(self) -> None:
        if self.logged_final_for_game:
            return
        self.logged_final_for_game = True
        snap = self.state.snapshot()
        try:
            lb = self.client.get_leaderboard()
            for idx, e in enumerate(lb):
                if e.team_name == snap.team_name:
                    log.info(
                        "game finished — rank=%d/%d team=%r score=%d balance=%d revenue=%d classification=%s",
                        idx + 1, len(lb), e.team_name, e.score, e.balance, e.total_revenue,
                        e.classification_status or "",
                    )
                    return
        except Exception as exc:
            log.debug("leaderboard fetch failed: %s", exc)
        log.info(
            "game finished team=%r score=%d balance=%d revenue=%d",
            snap.team_name, snap.score, snap.balance, snap.revenue,
        )
