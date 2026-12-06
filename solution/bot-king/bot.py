#!/usr/bin/env python3
"""Spice Rush bot "king": our entry for 6 Dec. ../bot-hive with the settings of the night's search built in.

    python3 bot.py --server http://HOST:8080 --api-key KEY [--ticks 500]

That is the whole command: the blocker role and the 35 tuned settings are the defaults here.
Everything ../bot-hive, ../bot-prime and ../bot accept still works on top of it:

    --role normal            play without the blocker rule (the default here is blocker)
    --set NAME=VALUE         override one setting
    --params FILE            override several (a JSON file)
    --cancel-trick off       stop cancelling contracts before their last delivery
    --friends "A,B"          houses not to outbid once they lead a round

Besides the settings this folder adds three small rules (class King below): reach for any
outpost when the auction is running out and a slot is still free, leave 10% of the starting
cash for stocking the shelves, and keep bidding the blocker's amount on the best outpost
left while all we own is an opener. The rest of the code is ../bot (trading, pricing), ../bot-prime
(late single bid, buy-or-wait limit, cheapest-drill supply) and ../bot-hive (blocker, opener);
all three folders must sit next to this one.

Where the numbers come from: docs/training_results_partial.md. Two searches in the simulator
(auction and trading knobs) against houses modelled on the logged games of 5 and 6 Dec; in 400
simulated games in the competition's format the settings scored 1.70 of the field's average
against 1.29 for the defaults, and 1.75 against 1.53 on a replay of the ten logged real
auctions. What they change, in short:

  auction  - the full-amount bid goes only on the single best outpost still unsold, for up to
             73% of cash; other outposts it plans around get 92% of the limit; later outposts
             are expected to be much cheaper (so it waits more readily); up to 3% of cash for
             any outpost while it owns nothing; less cash kept back for supply.
  supply   - 2 above list price at a contested cheap drill; back to a drill that queued us
             after 4 ticks; drills up to 1.29 times the cheapest count as normal supply.
  pricing  - discount floor 0.30 (was 0.39), slightly higher rating goal.

The neural network is not part of this bot: at the last gate it was 0.17 behind these settings.
"""

import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# The four files are all called bot.py, so ../bot-hive is loaded under another name. It loads
# ../bot-prime the same way, which imports ../bot as `bot`.
_spec = importlib.util.spec_from_file_location("hive_bot", os.path.join(HERE, "..", "bot-hive", "bot.py"))
hive = importlib.util.module_from_spec(_spec)
sys.modules["hive_bot"] = hive
_spec.loader.exec_module(hive)
base = hive.base

# solution/bot-hive/tuned_6dec.json as of 6 Dec, 08:10 (the searches had levelled off).
KING = {
    # --- auction: ../bot-hive
    "cheap_grab": 0.0293,       # opener: up to this share of cash for any outpost while we own nothing
    "block_top": 1,             # blocker: only the single best outpost still unsold ...
    "block_spend": 0.7257,      # ... for up to this share of cash
    "block_worth": 0.7032,
    # --- auction: ../bot-prime
    "future_trust": 0.9872,
    "future_discount": 0.4169,  # later outposts are expected at this multiple of today's price level
    "heat_prior": 0.7981,
    "worth_cap": 0.6027,        # pay up to this share of an outpost's lifetime profit
    "market_anchor": 0.26,
    "prime_shade": 0.9223,      # an outpost we plan around: bid this share of the limit
    "rival_share": 0.6129,
    "late_rounds": 9,
    "late_share": 0.5479,
    "stretch_reserve": 0.0457,
    "stretch_worth": 19.4353,
    "reserve_ticks": 0.9275,    # cash kept back per outpost, in ticks of its supply
    "snipe_jump": 0.1201,
    "snipe_pad": 613.3733,
    # --- supply: ../bot-prime
    "rush_share": 1.253,
    "jam_ticks": 4,
    "cheap_bump": 2,
    "contest_share": 0.2993,
    "chunk_units": 13,
    "max_chunks": 4,
    "dear_ratio": 1.2865,
    "dear_length": 11,
    "room_share": 0.9387,
    "premium_decay": 4,
    # --- pricing and stock: ../bot
    "discount_floor": 0.3021,
    "discount_step": 0.0423,
    "rating_goal": 0.006,
    "endgame_fraction": 0.0746,
    "supply_margin": 1.0274,
    "buffer_ticks": 0.4323,
    "max_cash_share": 0.8715,
}
# Three rules of this folder's own, from the live test games of 6 Dec, 09:40 to 10:30:
RULES = {
    "start_floor": 0.10,        # no purchase takes the cash below this share of the starting cash (openers excepted)
    "block_again": 0.80,        # with this share of the starting cash still in hand, the blocker's bid applies again
    "last_slot_share": 0.30,    # in this last share of the auction, a house with a free slot reaches for anything
}
base.PARAMS.update(RULES)
unknown = [k for k in KING if k not in base.PARAMS]
if unknown:                     # a renamed knob would otherwise be ignored without a word
    sys.exit(f"bot-king: settings unknown to the bot code: {', '.join(unknown)}")
base.PARAMS.update(KING)


class King(hive.Hive):

    def bid_limit(self, store):
        """../bot-hive's limit with three corrections for what the simulator does not punish.

        1. With the tuned settings the bot expects good outposts to get cheap late, and with one
           outpost in hand it passes on everything else. In the test game one house ended with a
           single outpost and 26k unspent while nine outposts sold for 2k to 9k and two found no
           buyer. So in the last part of the auction a house with a free slot raises its limit
           step by step, up to all it can spend in the last round.
        3. ../bot-hive bids its full amount on the best outpost left only while it owns nothing.
           With the opener on it usually owns a cheap outpost after a few rounds, and from then
           on only the patient limit applies: in four local games six of eleven houses ended
           with two outposts for 3k to 30k in total and 70k or more unspent, places 7 to 14.
           So the full bid also applies while nearly all the cash is still there.
        2. No purchase may take the cash below a floor (openers excepted): a house left with
           1.5k needed 100 ticks to reach full supply and its rating fell to 2.2; one left with
           12k was at full supply from tick 1. On Andrei's server (6 Dec, 10:20) a house left
           with 6k had 64 queued contracts cancelled and was at rating 2.1 by tick 60.
        """
        limit, must = super().bid_limit(store)
        if must:
            return limit, must
        view = self.auction_view()
        sid = store["id"]
        if view["my_slots"] <= 0 or sid not in view["values"]:
            return limit, must
        start = self.settings.get("startingBalance") or self.cash
        # What one purchase may cost: all but the floor. An opener's price stays allowed below
        # the floor, or a dear first outpost would rule out the cheap second one for good.
        purse = max(self.cash - self.p["start_floor"] * start,
                    min(self.p["cheap_grab"] * start, 0.5 * self.cash), 0.0)
        horizon = self.cli_ticks or self.p["assumed_ticks"]
        if (self.role == "blocker" and view["owned"] >= 1
                and self.cash >= self.p["block_again"] * start):
            # 3. ../bot-hive's full bid on the best outpost left, also when all we own is an opener.
            value, units = view["values"][sid]
            better = sum(1 for v, _ in view["values"].values() if v > value)
            if better < self.p["block_top"]:
                reserve = min(0.4 * self.cash, units * self.cheapest() * self.p["reserve_ticks"])
                mine = value * self.p["life_factor"] * horizon
                block = min(self.cash - reserve, self.p["block_spend"] * self.cash,
                            self.p["block_worth"] * mine, view["enough"], purse)
                if block > limit:
                    limit = int(block)
                    self.forecast[sid] = (limit, limit, True)
                    self.blocking.add(sid)
        if view["owned"] >= 1:
            rounds_left = len(view["remaining"])              # counts the outpost on sale now
            window = max(4, int(self.p["last_slot_share"] * len(self.stores)))
            if rounds_left <= window:
                worth = self.p["worth_cap"] * view["values"][sid][0] * self.p["life_factor"] * horizon
                reach = min(purse * (1 - (rounds_left - 1) / window), worth)
                if reach > limit:
                    limit = int(reach)
                    old = self.forecast.get(sid, (0, 0, False))
                    self.forecast[sid] = (limit, old[1], old[2])
        if limit > purse:
            limit = int(purse)
            old = self.forecast.get(sid, (0, 0, False))
            self.forecast[sid] = (limit, min(old[1], limit) if old[1] else 0, old[2])
        return limit, must


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--role", choices=["normal", "blocker"], default="blocker")
    own, rest = ap.parse_known_args()
    King.role = own.role
    sys.argv = [sys.argv[0]] + rest
    base.Bot = King                     # ../bot's main() builds whatever base.Bot names
    base.main()


if __name__ == "__main__":
    main()
