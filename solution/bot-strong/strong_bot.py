"""bot-strong: the team's merged AUCTION on top of ../bot/bot.py's trading (trading is inherited unchanged).

    value      - store_quality (Andrei): expected lifetime profit of every outpost still to come, marginal to
                 the outposts we already own (marginal_q), and the model's fair (cash-share) price.
    price      - the price level (paid / fair) is learned from closed rounds as Andrei and Diana both do,
                 separately for above-median and below-median outposts, starting from priors that match the
                 real-server evidence (top outposts sell above the model's fair price).
    selection  - Diana's improved logic: an outpost is compared with a TYPICAL (median) contested outpost still
                 to come, clearly below-average ones are refused while enough rounds remain, and the bar drops
                 as rounds per free slot run out.
    portfolio  - two outposts: with two free slots keep back what a typical partner will cost; with one slot
                 left, everything above the parent's trading reserve is available.
    crowding   - if top outposts sell well above fair while cheaper ones do not, do not escalate on the top
                 ones; accept somewhat lower-ranked outposts instead (they sell below their value).
    safety     - the parent's must-win rules and the richest-rival cap, unchanged; on any error or when the map
                 links are unknown the parent's bid_limit is used (logged once).
    timing     - QualityBot.auction_step (late, two shots, lock bid at richest rival's cash + 1): not changed.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTION = os.path.dirname(HERE)
for sub in ("bot", "store_quality", "bot-quality"):
    path = os.path.join(SOLUTION, sub)
    if path not in sys.path:
        sys.path.insert(0, path)

import bot as base  # noqa: E402  (solution/bot/bot.py)
from bot import Bot, clamp  # noqa: E402
from store_quality import learn_rho  # noqa: E402
from quality_bot import QUALITY_PARAMS, QualityBot  # noqa: E402  (model building + bid timing)

STRONG_PARAMS = {
    "s_rho": 0.75,         # prior price level: price paid / model's fair price, all outposts
    "s_rho_top": 0.8,      # prior level for above-median outposts (Andrei: rivals pay ~1.6x fair late)
    "s_cap": 0.9,          # bid at most this multiple of the predicted price while rounds are plentiful
    "s_top": 1.3,          # outposts worth at least this x the median are the ones to win ...
    "s_cap_top": 1.3,      # ... for them bid up to this multiple of the predicted (going) price
    "s_pick": 1.15,        # refuse outposts worth under this x the median contested one (relaxes with time)
    "s_patience": 6.0,     # rounds per free slot (beyond 2) over which the bar rises to s_pick
    "s_win": 1.15,         # cash kept for the partner: this x the predicted price of a typical outpost
    "s_first_min": 0.4,    # with two free slots, a target may always use this share of the spendable cash
    "s_first_max": 0.7,    # ... and never more than this share
    "s_bargain": 0.5,      # below the bar: still bid this share of the ceiling x (value/bar)^2 (0 = refuse)
    "s_late_cap": 1.2,     # rounds running out but enough outposts for everybody: at most this x predicted price
    "s_value_share": 0.4,  # never pay more than this share of the outpost's modelled lifetime profit
    "s_crowd": 1.3,        # top level / low level above this = everybody chases the top outposts
    "s_crowd_pick": 0.7,   # when crowded: the bar drops to this x the median
    "s_crowd_boost": 1.25, # when crowded: the cap for outposts between the bar and the top is raised by this
}


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else 0.0


class StrongBot(QualityBot):          # QualityBot is a Bot: only auction methods are overridden
    def __init__(self, client, params, *args, **kwargs):
        merged = dict(STRONG_PARAMS, **(params or {}))
        super().__init__(client, merged, *args, **kwargs)
        self.s_reset()

    def s_reset(self):
        self.s_key = None
        self.s_all = None           # store id -> Assessment, for the current state
        self.s_seen = {}            # store id -> (fair price, value relative to the median contested outpost)
        self.s_obs = []             # (paid, fair, rel) of closed rounds
        self.s_warned = False
        self.s_last = {}            # what the last decision was based on (for logs / tests)

    def reset(self):
        super().reset()
        self.s_reset()

    # ------------------------------------------------------------------ learning
    def s_levels(self):
        """(level for all, for top outposts, for the rest, crowded?) from closed rounds."""
        p = self.p
        pairs = [(paid, fair) for paid, fair, _ in self.s_obs]
        top = [(paid, fair) for paid, fair, rel in self.s_obs if rel >= 1.0]
        low = [(paid, fair) for paid, fair, rel in self.s_obs if rel < 1.0]
        lvl = learn_rho(pairs, p["s_rho"])
        shift = lvl / p["s_rho"] if p["s_rho"] > 0 else 1.0
        lvl_top = learn_rho(top, p["s_rho_top"] * (shift if pairs else 1.0))
        lvl_low = learn_rho(low, lvl)
        crowded = len(top) >= 2 and len(low) >= 1 and lvl_top > p["s_crowd"] * max(lvl_low, 1e-9)
        return lvl, lvl_top, lvl_low, crowded

    def on_auction(self, ev):
        old = self.rounds.get(ev.get("roundId"))
        super().on_auction(ev)
        if ev.get("status") == "CLOSED" and (old is None or old.get("status") != "CLOSED"):
            store = self.by_name.get(ev.get("storeName"))
            seen = self.s_seen.get(store["id"]) if store is not None else None
            if seen and seen[0] > 0 and ev.get("currentHighBid") and ev.get("winOutcome") in (None, "HIGH_BIDDER"):
                self.s_obs.append((float(ev["currentHighBid"]), float(seen[0]), float(seen[1])))

    # ------------------------------------------------------------------ the limit
    def s_fallback(self, store, why):
        if not self.s_warned:
            self.s_warned = True
            self.log(f"strong auction unavailable ({why}); using the parent's rule")
        return Bot.bid_limit(self, store)

    def bid_limit(self, store):
        """(most we would pay, urgency) - same contract as Bot.bid_limit."""
        view = self.auction_view()
        if view["my_slots"] <= 0 or store["id"] not in view["values"]:
            return 0, 0
        rounds_left = len(view["remaining"])
        # Must-win (no outpost, auction running out): the parent's rules, unchanged.
        if view["owned"] == 0 and (rounds_left <= self.p["panic_rounds"] or rounds_left <= view["empty_teams"]):
            return Bot.bid_limit(self, store)
        try:
            limit = self.s_limit(store, view)
        except Exception as exc:                       # never lose an auction to a modelling bug
            return self.s_fallback(store, repr(exc))
        if limit is None:
            return self.s_fallback(store, "map links unknown")
        squeeze = view["owned"] == 0 and rounds_left <= view["empty_teams"] + self.p["panic_rounds"]
        return int(max(0, min(view["enough"], limit))), (1 if squeeze else 0)

    def s_limit(self, store, view):
        p = self.p
        sid = store["id"]
        rounds_left = len(view["remaining"])
        need = view["my_slots"]
        key = (int(self.cash), rounds_left, tuple(sorted(view["counts"].items())),
               tuple(sorted((t, int(b) // 500) for t, b in self.balances.items())))
        if key != self.s_key:
            model = self.q_model(store)
            self.s_key, self.s_all = key, (model.assess_all() if model else None)
        rows = self.s_all
        if not rows or sid not in rows:
            return None
        a = rows[sid]
        q = {k: r.marginal_q for k, r in rows.items()}

        # Outposts the rivals can still absorb are contested; a typical one is the median of those.
        cap = view["cap"]
        min_bid = self.settings.get("minBid", 1)
        ranked = sorted(q, key=lambda k: -q[k])
        demand = min(len(ranked), view["rival_slots"] + need)
        contested = ranked[:max(1, demand)]
        typical_id = contested[len(contested) // 2]
        q_med = q[typical_id] or 1e-9
        for k, r in rows.items():
            self.s_seen[k] = (r.fair_price, q[k] / q_med)
        rel = q[sid] / q_med

        lvl, lvl_top, lvl_low, crowded = self.s_levels()

        def pred(k, chase=True):
            r = rows[k]
            top = q[k] >= q_med
            level = (lvl_top if chase else min(lvl_top, lvl)) if top else lvl_low
            return max(float(min_bid), level * r.fair_price)

        # Cash: the parent's reserve for the first contracts of every outpost we would then own.
        _, units = view["values"][sid]
        per_outpost = units * self.cheapest() * p["reserve_ticks"]
        reserve = min(0.4 * self.cash, per_outpost * (view["owned"] + 1))
        spendable = max(0.0, self.cash - reserve)

        slack = rounds_left / max(1, need)
        last_chance = slack <= 2

        # Selection (Diana): refuse clearly below-typical outposts while enough rounds remain.
        patience = clamp((slack - 2) / max(1e-9, p["s_patience"]), 0.0, 1.0)
        bar = (p["s_crowd_pick"] if crowded else p["s_pick"]) * patience
        free_later = len(ranked) - 1 - view["rival_slots"]       # outposts no rival can take
        if free_later >= need and len(ranked) > demand:
            # leftovers nobody can buy will go for the minimum bid: only they set the bar if they are better
            bar = max(bar, patience * q[ranked[min(len(ranked) - 1, demand + need - 1)]] / q_med)
        if view["owned"] >= 1:
            bar = min(bar, 1.0)
        self.s_last = {"rel": rel, "bar": bar, "lvl": lvl, "lvl_top": lvl_top, "lvl_low": lvl_low,
                       "crowded": crowded, "spendable": spendable, "pred": pred(sid)}
        scale = 1.0
        if rel < bar:
            scale = p["s_bargain"] * (rel / bar) ** 2      # a weak outpost only if it is cheap
            if scale <= 0:
                return 0

        # Portfolio: with two slots free, keep what a typical partner will cost.
        if need >= 2 and rounds_left > 1:
            partner = p["s_win"] * pred(typical_id)
            budget = clamp(spendable - partner, p["s_first_min"] * spendable, p["s_first_max"] * spendable)
            if view["owned"] == 0 and rounds_left <= view["empty_teams"] + p["panic_rounds"]:
                budget = spendable                       # squeezed: the parent stops saving for a second one
        else:
            budget = spendable
        worth = p["s_value_share"] * a.marginal_q        # never more than a share of what it should earn
        budget = min(budget, worth)
        self.s_last.update(budget=budget, worth=worth, q=a.marginal_q)
        # Is somebody going to be left without an outpost for this slot?  Then cash is no use later.
        scarce = rounds_left - 1 < view["rival_slots"] + need - 1
        late = budget if scarce else min(budget, p["s_late_cap"] * pred(sid))
        if last_chance:
            return late * (1.0 if scale >= 1.0 else max(scale, 0.5))

        # Price discipline: a multiple of the predicted price; do not escalate on crowded top outposts.
        mult = p["s_cap_top"] if rel >= p["s_top"] else p["s_cap"]
        if crowded and rel >= 1.0:
            ceiling = mult * pred(sid, chase=False)
        elif crowded:
            ceiling = mult * p["s_crowd_boost"] * pred(sid)
        else:
            ceiling = mult * pred(sid)
        # As rounds run out the ceiling opens up towards the whole budget.
        ceiling += (1.0 - patience) * max(0.0, late - ceiling)
        return min(budget, ceiling) * scale
