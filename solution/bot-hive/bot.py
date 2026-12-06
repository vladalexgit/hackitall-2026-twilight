#!/usr/bin/env python3
"""Spice Rush bot "hive": ../bot-prime, playing as one of several houses that work together.

    python bot.py --server http://HOST:8080 --api-key KEY --ticks 500 \\
                  --friends "House A,House B,House C" [--role blocker]

Give every hive bot the same --friends list (house names as on the leaderboard; a bot
ignores its own name). Without --friends and --role it plays exactly as ../bot-prime.

What the houses do for each other:

  auction   - a house never outbids a friend that leads a round (unless it has no outpost
              and is running out of rounds), and does not count a friend's cash as a
              threat to the outpost on sale. Both come from ../bot and ../bot-prime.
  pricing   - OFF by default; turn on with --set cartel_pricing=1. Where every other outpost
              in a tribe belongs to the hive, nobody undercuts: all of them charge the full
              price from the first tick instead of buying rating with a discount.
  opener    - --set cheap_grab=0.05: while it owns nothing, a house pays up to 5% of its
              cash for any outpost. Off by default.
  blocker   - one house (--role blocker) puts most of its cash on one of the best outposts
              still unsold, so that it does not go to a rival, while the others wait for
              bargains as bot-prime does. It keeps its supply reserve and fills its second
              slot as usual. Use it for at most one house.

Everything here is ordinary play as seen from outside: late single bids, normal prices,
normal contracts. But the organizers' logs record every bid and price, so anyone who
reads them closely can see houses that never bid against each other.
"""

import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# All three files are called bot.py, so ../bot-prime is loaded under another name; it puts ../bot
# first on the path itself and imports that one as `bot`.
_spec = importlib.util.spec_from_file_location("prime_bot", os.path.join(HERE, "..", "bot-prime", "bot.py"))
prime = importlib.util.module_from_spec(_spec)
sys.modules["prime_bot"] = prime
_spec.loader.exec_module(prime)
base = prime.base

HIVE = {
    "block_top": 3,             # blocker: an outpost among this many best still unsold is one to take ...
    "block_spend": 0.85,        # ... for up to this share of our cash (never the supply reserve, never all of it)
    "block_worth": 0.7,         # ... and up to this share of its lifetime profit
    "cheap_grab": 0.0,          # opener: with both slots free, pay up to this share of cash for any outpost (0 = off)
    "cartel_pricing": 0,        # 1 = full price where all other outposts in our tribes are friends' (off by default)
}
base.PARAMS.update(HIVE)


class Hive(prime.Prime):
    role = "normal"                      # set from --role in main()

    def reset(self):
        super().reset()
        self.blocking = set()            # store ids the blocker bids its whole limit on

    # --------------------------------------------------------------- auction

    def bid_limit(self, store):
        limit, must = super().bid_limit(store)
        if must:
            return limit, must
        view = self.auction_view()
        if (self.p["cheap_grab"] > 0 and view["owned"] == 0 and view["my_slots"] >= 2
                and store["id"] in view["values"]):
            # Opener: the first outposts often go for 1% of the cash while everyone waits (game of
            # 6 Dec on Andrei's server: four outposts at 0.8k to 1.5k, each worth about 0.5M). One
            # of them as the second outpost leaves nearly all the cash for a good one.
            value = view["values"][store["id"]][0]
            horizon = self.cli_ticks or self.p["assumed_ticks"]
            grab = min(self.p["cheap_grab"] * self.cash, self.p["worth_cap"] * value * self.p["life_factor"] * horizon)
            if grab > limit:
                limit = int(grab)
                self.forecast[store["id"]] = (limit, 0, False)
        if self.role != "blocker":
            return limit, must
        if view["owned"] != 0 or view["my_slots"] <= 0 or store["id"] not in view["values"]:
            return limit, must
        value, units = view["values"][store["id"]]
        better = sum(1 for v, _ in view["values"].values() if v > value)
        if better >= self.p["block_top"]:
            return limit, must
        # One of the best outposts left: take it off the table. The amount is bid outright, so a
        # rival who wants it more has to put nearly everything on it.
        reserve = min(0.4 * self.cash, units * self.cheapest() * self.p["reserve_ticks"])
        horizon = self.cli_ticks or self.p["assumed_ticks"]
        mine = value * self.p["life_factor"] * horizon
        block = min(self.cash - reserve, self.p["block_spend"] * self.cash, self.p["block_worth"] * mine,
                    view["enough"])
        if block > limit:
            limit = int(block)
            self.forecast[store["id"]] = (limit, limit, True)
            self.blocking.add(store["id"])
        return limit, must

    def shot_amount(self, store, high, limit):
        amount, market, prime_flag = super().shot_amount(store, high, limit)
        if store["id"] in self.blocking:
            amount = max(amount, limit - int(self.p["bid_jitter"]))     # the jitter is already in `amount`
        return int(min(amount, limit)), market, prime_flag

    # --------------------------------------------------------------- pricing

    def discount(self, store, rating, sold, was_willing, scarce):
        if self.p["cartel_pricing"] and self.p["adaptive_pricing"] and self.friends and self.zone_stats:
            sid = store["id"]
            others = [e[2] for z in store["zones"] or [] for e in self.zone_stats.get(z, [])
                      if e[2] and e[0] != sid]
            if others and all(o == self.team or self.is_friend(o) for o in others):
                # Only the hive sells to these tribes: a discount would only take customers from
                # a friend, so keep the full price. (Alone in a tribe ../bot does the same.)
                self.last_rating[sid] = rating
                self.bias[sid] = 1.0
                return 1.0
        return super().discount(store, rating, sold, was_willing, scarce)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--role", choices=["normal", "blocker"], default="normal")
    own, rest = ap.parse_known_args()
    Hive.role = own.role
    sys.argv = [sys.argv[0]] + rest
    base.Bot = Hive                     # ../bot's main() builds whatever base.Bot names
    base.main()


if __name__ == "__main__":
    main()
