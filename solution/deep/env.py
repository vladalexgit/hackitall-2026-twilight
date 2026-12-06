"""The game as a learning environment: observations, actions, rewards, and the game loop.

A game is played by a mix of seats:
  "rule"    - the hand-written bot (solution/bot/bot.py) with some parameter set,
  "teacher" - the same, but everything it does is recorded as imitation targets,
  "net"     - a neural network (see model.py) that trades; its auction bidding is
              still done by the rule bot's `bid_limit` with the base parameters.

Observations contain only what a real player can see or work out: its own
outposts (stock, price, sales, contracts), public ratings / owners / balances /
revenue, drill prices and usage, the longest contract allowed (hence roughly the
game length). Rivals' prices, stock and contracts are never read.

Actions, per owned outpost, every tick (six categorical choices):
  price    - 72 levels from 10% to 98.75% of the reservation price, or "closed"
             (just above the reservation price: sell nothing)
  supply   - target for the supply committed from the tick after next, as a
             share (0..125%, 101 levels) of the outpost's full demand at price 0, counted on top
             of what is committed as the rule bot counts it (see Seat.observe);
             if the target is above what is already committed by at least
             max(2 units, 2% of full demand) the difference is bought now
  cancel   - 0 nothing, 1 cancel contracts that have waited in a queue longer than the rule
             bot's patience (2-4 ticks, see queue_patience), 2 the "trick": cancel
             running contracts (4+ ticks long) whose last delivery would be next tick,
             3 cancel the smallest running contract (surplus); 4-7 are the combinations
             queue+trick, trick+surplus, queue+surplus, all three (see CANCEL_SETS)
  length   - contract length for this tick's purchase (14 fixed lengths or "longest allowed")
  drill    - which drill to buy from first (overflow goes to the others, cheapest first)
  premium  - offer k units (k = 0..5, unit = max(1, round(8% of the cheapest drill's price)), as the
             rule bot steps its offers) plus optionally 1 coin above the drill's listed price
The last three only matter on ticks where a purchase is made.

The auction is harness.py's simplified sealed-bid model, with the same random
draws, so a game with a given seed is the same game as in the other trainers.
"""

import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("sim", "bot", "maps", "rl"):
    path = os.path.join(HERE, "..", sub)
    if path not in sys.path:
        sys.path.insert(0, path)

from api import ApiError  # noqa: E402
from engine import RuleError, Settings  # noqa: E402
from fastsim import FastGame  # noqa: E402
from harness import BotPlayer, SimClient, auction_round, make_player  # noqa: E402
from bot import PARAMS as BOT_PARAMS  # noqa: E402
import worlds  # noqa: E402

# ---------------------------------------------------------------- layout
NS, NO, ND, NC = 2, 40, 16, 24            # own outposts, outposts, drills, own contracts
G, S, O, DR, C = 30, 43, 14, 12, 14       # features per entity
OFF_G = 0
OFF_S = OFF_G + G
OFF_O = OFF_S + NS * S
OFF_D = OFF_O + NO * O
OFF_C = OFF_D + ND * DR
OBS = OFF_C + NC * C

PRICE_LO, PRICE_STEP, N_LEVELS = 0.10, 0.0125, 72
N_PRICE = N_LEVELS + 1                    # last = closed
SUP_STEP, N_SUP = 0.0125, 101             # 0..125% of full demand (the demand estimate can run low)
# cancel choice -> (queued contracts, the trick, the smallest running contract). The rule bot can do
# any combination in one tick, so every combination is a class: a recorded tick replays exactly.
CANCEL_SETS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
N_CANCEL = len(CANCEL_SETS)
TRICK_MIN = 4                             # the bot's trick applies to contracts of at least this length
ABS_LEN = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50]
N_LEN = len(ABS_LEN) + 1                  # last = longest allowed
N_DRILL = ND
PREM_K = 6                                # premium = k units (k < PREM_K) + 0 or 1 coin
N_PREM = 2 * PREM_K
HEADS = [N_PRICE, N_SUP, N_CANCEL, N_LEN, N_DRILL, N_PREM]
H_PRICE, H_SUP, H_CANCEL, H_LEN, H_DRILL, H_PREM = range(6)
JAM_TICKS = 10          # as bot-prime's jam_ticks
RUSH_SHARE = 1.5        # as bot-prime's rush_share
SCHEDULE = (3, 5, 10, 20, 35)
NOMINAL_DPC = 1.58                        # first guess only; replaced by what the sales show
DPC_RANGE = (0.4, 5.0)
REWARD_UNIT = 0.01                        # one tick of a typical house's profit = this much reward


def jround(x):
    return int(math.floor(x + 0.5))


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def decode_price(index, r):
    if index >= N_LEVELS:
        return int(math.ceil(r)) + 1
    return max(1, int(round((PRICE_LO + PRICE_STEP * index) * r)))


def encode_price(price, r):
    if price is None or price >= r:
        return N_LEVELS
    return int(clip(round((price / r - PRICE_LO) / PRICE_STEP), 0, N_LEVELS - 1))


def decode_length(index, longest):
    if index >= len(ABS_LEN):
        return longest
    return max(2, min(ABS_LEN[index], longest))


def encode_length(duration, longest):
    if duration >= longest:
        return len(ABS_LEN)
    best = 0
    for i, n in enumerate(ABS_LEN):
        if n <= duration:
            best = i
    return best


def premium_unit(cheapest):
    """One step of the rule bot's offer above the listed price (bot.py `buy`)."""
    return max(1, round(0.08 * cheapest))


def decode_premium(index, unit):
    return (int(index) // 2) * unit + int(index) % 2


def encode_premium(extra, unit):
    return min(range(N_PREM), key=lambda i: (abs(decode_premium(i, unit) - extra), i % 2, i))


def planned_length(longest, told=None):
    """(planned, low, high): Bot.game_length for the longest contract allowed, and the range of
    game lengths that longest contract is compatible with (10 L .. 10 L + 9 for a 10% share)."""
    share = BOT_PARAMS["contract_fraction"]
    low, high = math.ceil(longest / share), math.ceil((longest + 1) / share) - 1
    guess = told or int(BOT_PARAMS["assumed_ticks"])
    if low <= guess <= high:
        return guess, low, high
    nearest = low if guess < low else high
    if abs(nearest - guess) <= 0.15 * guess:
        return max(longest + 1, nearest), low, high
    if told:
        return told, low, high
    return max(longest + 1, round(longest / share)), low, high


def queue_patience(duration):
    """Ticks the rule bot leaves a contract in a drill's queue before cancelling it (bot.py trade_step).
    Cancel choice "queued" cancels the contracts that have waited longer than this, so that it
    replays the bot exactly; whether to cancel at all stays the network's choice."""
    return int(clip(round(0.15 * duration), 1, BOT_PARAMS["queue_patience"]))


def log1p_(x):
    return math.log1p(max(0.0, x))


def log_cash(x):
    """Cash in units of something to buy with it: 0 -> 0, 9 -> 1, 99 -> 2, ... never above 5."""
    return min(5.0, math.log10(1.0 + max(0.0, x)))


# ---------------------------------------------------------------- static view of a game

class View:
    """What every player sees of a game, as arrays. One per game, refreshed once per tick."""

    def __init__(self, game):
        self.game = game
        self.sids = sorted(game.stores)
        self.sidx = {sid: i for i, sid in enumerate(self.sids)}
        # The input has room for ND drills. On a map with more, the network is shown the ND cheapest:
        # every drill sells the same spice, so the dear ones only matter once the cheap ones are full,
        # and with ND of them listed that is rare. Contracts at an unlisted drill (signed by the rule
        # bot on a fallback tick) still count for the outpost, just not against a listed drill.
        ranked = sorted(game.suppliers, key=lambda d: (game.suppliers[d]["price"], d))
        self.unlisted_drills = max(0, len(ranked) - ND)
        self.dids = sorted(ranked[:ND])
        self.didx = {d: i for i, d in enumerate(self.dids)}
        assert len(self.sids) <= NO
        n, z = len(self.sids), len(game.zones)
        self.pop = np.array([zn["population"] for zn in game.zones], dtype=np.float64)
        self.member = np.zeros((z, n))
        for zi, zn in enumerate(game.zones):
            for sid in zn["storeIds"]:
                self.member[zi, self.sidx[sid]] = 1.0
        self.total_pop = float(self.pop.sum())
        self.shelf = np.array([game.stores[s]["shelf"] for s in self.sids], dtype=np.float64)
        self.dprice = np.array([game.suppliers[d]["price"] for d in self.dids], dtype=np.float64)
        self.dcap = np.array([game.suppliers[d]["capacity"] for d in self.dids], dtype=np.float64)
        self.r = game.reservation_price()
        self.cheapest = float(self.dprice.min())
        self.capacity = float(self.dcap.sum())
        self.by_price = [int(i) for i in np.argsort(self.dprice, kind="stable")]
        rank = np.empty(len(self.dids))
        rank[self.by_price] = np.arange(len(self.dids))
        self.teams = list(game.teams)
        self.tidx = {t: i for i, t in enumerate(self.teams)}
        self.L = game.max_duration()
        self.rating = np.full(n, game.settings.initial_rating)
        self.used = np.zeros(len(self.dids))
        self.revenue = np.zeros(len(self.teams))
        self.op = np.zeros((NO, O), dtype=np.float32)
        self.dr = np.zeros((ND, DR), dtype=np.float32)
        nd = len(self.dids)
        self.dr[:nd, 0] = 1.0
        self.dr[:nd, 1] = self.dprice / self.r
        self.dr[:nd, 2] = np.minimum(5.0, np.log(self.dprice / self.cheapest))
        # columns 3 and 5 (capacity, free capacity against demand) are filled per seat: they need its demand estimate
        self.unit = premium_unit(self.cheapest)
        self.dr[:nd, 7] = rank / 10.0
        self.dr[:nd, 8] = (self.dprice == self.cheapest)
        self.owner = None
        self.started = False

    def fix_owners(self):
        """Call once after the auction."""
        g = self.game
        n = len(self.sids)
        self.owner = np.array([self.tidx[g.stores[s]["owner"]] if g.stores[s]["owner"] else -1 for s in self.sids])
        self.owned = (self.owner >= 0).astype(np.float64)
        self.n_owned = int(self.owned.sum())
        counts = np.bincount(self.owner[self.owner >= 0], minlength=len(self.teams))
        self.op[:n, 0] = 1.0
        self.op[:n, 1] = self.owned
        # column 4 (shelf against demand) and 8 (revenue) are scaled per seat by its demand estimate
        self.shelf_rel = self.shelf * n / self.total_pop        # shelf / customers of an average outpost
        self.op[:n, 7] = np.where(self.owner >= 0, counts[np.maximum(self.owner, 0)] / 2.0, 0.0)

    def refresh(self):
        """Once per tick, after game.step()."""
        g = self.game
        n = len(self.sids)
        rating = np.array([g.stores[s]["rating"] for s in self.sids])
        d_rating = rating - self.rating
        self.rating = rating
        weight = rating * self.owned
        totals = self.member @ weight
        share = self.member * weight[None, :] / np.maximum(totals, 1e-9)[:, None]
        self.cust = np.floor(share * self.pop[:, None] + 0.5)           # zone x outpost customers next tick
        self.cust_total = self.cust.sum(0)
        self.zone_rating = totals
        used = np.array([g.suppliers[d]["used"] for d in self.dids], dtype=np.float64)
        d_used = used - self.used
        self.used = used
        self.free = self.dcap - used
        cash = np.array([g.teams[t]["cash"] for t in self.teams], dtype=np.float64)
        revenue = np.array([g.teams[t]["revenue"] for t in self.teams], dtype=np.float64)
        self.d_revenue = revenue - self.revenue
        self.revenue = revenue
        self.cash = cash
        self.cash_rank = np.argsort(np.argsort(-cash)) / max(1, len(cash))
        self.d_rating = d_rating
        op = self.op
        own = np.maximum(self.owner, 0)
        op[:n, 2] = rating / 5.0
        op[:n, 3] = np.clip(d_rating * 50.0, -2, 2)
        op[:n, 5] = np.log1p(self.cust_total * self.n_owned / self.total_pop)
        op[:n, 6] = np.where(self.owner >= 0, np.log10(np.maximum(cash[own], 0) + 1.0) / 7.0, 0.0)
        houses = max(1, len(set(self.owner[self.owner >= 0].tolist())))
        rev_unit = 0.25 * self.r * self.total_pop / houses             # per unit of demand per customer
        self.rev_rel = np.where(self.owner >= 0, np.maximum(0.0, self.d_revenue[own]) / rev_unit, 0.0)
        self.houses = houses
        nd = len(self.dids)
        dr = self.dr
        dr[:nd, 4] = used / self.dcap
        dr[:nd, 6] = np.clip(5.0 * d_used / self.dcap, -2, 2)
        self.mean_rating = float((rating * self.owned).sum() / max(1, self.n_owned))


class Seat:
    """One house's private view and the memory needed to build its observations."""

    def __init__(self, view, team, total_ticks=None):
        self.view, self.team = view, team
        g = view.game
        self.sids = sorted(s["id"] for s in g.stores.values() if s["owner"] == team)[:NS]
        self.idx = [view.sidx[s] for s in self.sids]
        self.alive = bool(self.sids)
        self.told = total_ticks
        self.dpc = NOMINAL_DPC
        self.prev_cust = [0.0] * NS
        self.prev_price = [None] * NS
        self.prev_rating = [g.settings.initial_rating] * NS
        self.effect = [0.0] * NS
        self.D = [1.0] * NS
        self.pre = [0] * NS                # supply already committed for the tick after next
        self.has_queued = [False] * NS
        self.own_queued = [0] * ND
        self.jam = {}                      # drill index -> tick until which orders go elsewhere (see apply_action)
        self.buy = [False] * NS
        self.diff = [0] * NS
        self.longest = 2
        n = len(view.sids)
        self.op_static = np.zeros((NO, 5), dtype=np.float32)
        for k, i in enumerate(self.idx):
            self.op_static[i, 0] = 1.0
            self.op_static[i, 1 + k] = 1.0
            zones = view.member[:, i]
            mine = float((zones * view.pop).sum())
            shared = (view.member * (zones * view.pop)[:, None]).sum(0) / max(1.0, mine)
            self.op_static[:n, 3 + k] = shared * view.owned
        self.rivals = []
        for i in self.idx:
            zones = view.member[:, i] > 0
            mask = (view.member[zones].sum(0) > 0) & (view.owned > 0)
            mask[i] = False
            self.rivals.append(mask)

    def observe(self, out):
        """Write this house's observation into `out` (length OBS)."""
        v = self.view
        g = v.game
        tick = g.tick
        r, cheapest, L = v.r, v.cheapest, v.L
        total, low, high = planned_length(L, self.told)       # what the rule bot plans for (Bot.game_length)
        if tick >= total:
            total = tick + L + 1                              # the game ran longer than planned (as the bot)
        left = total - tick
        longest = self.longest = max(0, min(L, left))
        cash = g.teams[self.team]["cash"]
        ti = v.tidx[self.team]

        # --- what last tick's sales say about demand per customer
        sold, willing, served = [0.0] * NS, [0.0] * NS, [1.0] * NS
        for k, sid in enumerate(self.sids):
            store = g.stores[sid]
            if tick > 0:
                units = g.last_sales.get(sid, 0)
                price = self.prev_price[k]
                fraction = max(0.0, 1.0 - (price or 0) / r)
                base = self.prev_cust[k] * fraction
                if units > 0 and (store["stock"] or 0) > 0 and base >= 20:
                    self.dpc = 0.5 * self.dpc + 0.5 * clip(units / base, *DPC_RANGE)
                sold[k] = units
        dpc = self.dpc
        for k, sid in enumerate(self.sids):
            if tick > 0:
                fraction = max(0.0, 1.0 - (self.prev_price[k] or 0) / r)
                willing[k] = self.prev_cust[k] * dpc * fraction
                served[k] = min(1.0, sold[k] / willing[k]) if willing[k] >= 5 else 1.0
        D = [1.0] * NS
        for k, i in enumerate(self.idx):
            D[k] = max(1.0, float(np.floor(v.cust[:, i] * dpc + 0.5).sum()))
        self.D = D
        d_mine = sum(D[:len(self.sids)]) or 1.0
        total_d = v.total_pop * dpc

        # --- own contracts
        arriving, committed, queued, n_live, n_queued, waited = ([0] * NS for _ in range(6))
        trick_now, trick_next = [0] * NS, [0] * NS            # running contracts the trick cancels now / next tick
        overdue = [0] * NS                                    # queued contracts past the bot's patience
        raw_committed = [0] * NS                              # supply for the tick after next if nothing is cancelled
        schedule = [[0] * len(SCHEDULE) for _ in range(NS)]
        d_active, d_queued = [0] * ND, [0] * ND
        slot_of = {sid: k for k, sid in enumerate(self.sids)}
        rows = []
        for c in g.by_team[self.team].values():
            k = slot_of.get(c["store"])
            if k is None:
                continue
            q, end = c["quantity"], c["end"]
            di = v.didx.get(c["supplier"])          # None: a drill beyond the ND listed ones
            n_live[k] += 1
            is_queued = c["status"] == "QUEUED"
            if is_queued:
                queued[k] += q
                n_queued[k] += 1
                waited[k] = max(waited[k], tick - c["submitted"])
                if tick - c["submitted"] > queue_patience(c["duration"]):
                    overdue[k] += 1
                if di is not None:
                    d_queued[di] += q
            else:
                arriving[k] += q
                if di is not None:
                    d_active[di] += q
                if c["duration"] >= TRICK_MIN:
                    if end == tick + 1:
                        trick_now[k] += q
                    elif end == tick + 2:
                        trick_next[k] += q
            if end >= tick + 2:
                raw_committed[k] += q
            # As the rule bot plans (Bot.last_delivery): a contract the trick will cancel makes its
            # last delivery a tick early. The supply target is counted on top of this.
            if c["duration"] >= TRICK_MIN and end + 4 <= total:
                end -= 1
            if end >= tick + 2:
                committed[k] += q
            for j, h in enumerate(SCHEDULE):
                if end >= tick + h:
                    schedule[k][j] += q
            rows.append((0 if is_queued else 1, c["end"], k, q, c, di))
        self.pre = committed
        self.has_queued = [n > 0 for n in n_queued]
        self.own_queued = d_queued

        # --- global
        gf = out[OFF_G:OFF_G + G]
        houses = v.houses
        cash_ticks = cash / (cheapest * d_mine)               # ticks of full demand the cash would buy
        gf[:] = (tick / total, left / 500.0, min(left, 60) / 60.0, min(left, 10) / 10.0, L / 50.0,
                 1.0 if self.told else 0.0, longest / 50.0, math.log10(max(cash, 0) + 1.0) / 7.0,
                 log_cash(cash_ticks), len(self.sids) / 2.0, math.log10(r) / 4.0, cheapest / r,
                 float(v.dprice.max() - cheapest) / r, min(5.0, log1p_(v.capacity / total_d)),
                 float(v.free.sum()) / v.capacity, len(v.teams) / 20.0, v.n_owned / 40.0, math.log(dpc),
                 float(v.cash_rank[ti]), min(3.0, max(0.0, float(v.d_revenue[ti])) / (0.25 * r * d_mine)),
                 1.0 if tick == 0 else 0.0, v.mean_rating / 5.0, math.log10(max(1.0, total_d / houses)) / 4.0,
                 min(5.0, log1p_(d_mine / (total_d / houses))),
                 clip((low - tick) / 500.0, -0.2, 2.0), clip((high - tick) / 500.0, -0.2, 2.0),
                 min(left, high - tick if high >= total else left) / 500.0,
                 houses / 20.0, v.unit / cheapest, math.log10(cheapest) / 3.0)

        # --- own outposts
        for k in range(NS):
            sf = out[OFF_S + k * S:OFF_S + (k + 1) * S]
            if k >= len(self.sids):
                sf[:] = 0.0
                continue
            sid, i = self.sids[k], self.idx[k]
            store = g.stores[sid]
            d = D[k]
            rating = store["rating"]
            change = rating - self.prev_rating[k]
            self.prev_rating[k] = rating
            if tick > 0:
                eff = change - (served[k] - 0.8) * (0.02 if served[k] >= 0.8 else 0.05)
                self.effect[k] = 0.5 * self.effect[k] + 0.5 * eff
            stock = store["stock"] or 0
            shelf = store["shelf"]
            price = store["price"]
            available = min(shelf, stock + arriving[k])
            rivals = self.rivals[k]
            n_rivals = int(rivals.sum())
            rival_rating = float(v.rating[rivals].mean()) if n_rivals else 0.0
            rival_change = float(v.d_rating[rivals].mean()) if n_rivals else 0.0
            zones = v.member[:, i] > 0
            zone_pop = float(v.pop[zones].sum())
            sf[:] = (1.0, rating / 5.0, clip(change * 50.0, -2, 2), clip(self.effect[k] * 50.0, -2, 2),
                     min(5.0, log1p_(shelf / d)), min(5.0, stock / d), stock / shelf,
                     min(1.2, (price or 0) / r), 1.0 if (price or 0) >= r else 0.0, 1.0 if price is None else 0.0,
                     min(2.0, sold[k] / d), min(2.0, willing[k] / d), served[k],
                     min(3.0, arriving[k] / d), min(5.0, available / d), min(3.0, committed[k] / d),
                     min(3.0, queued[k] / d),
                     min(3.0, schedule[k][0] / d), min(3.0, schedule[k][1] / d), min(3.0, schedule[k][2] / d),
                     min(3.0, schedule[k][3] / d), min(3.0, schedule[k][4] / d),
                     float(zones.sum()) / 6.0, float(v.cust_total[i]) / max(1.0, zone_pop),
                     min(5.0, log1p_(d / (total_d / houses))), min(n_rivals, 8) / 8.0,
                     0.0 if n_rivals else 1.0, rival_rating / 5.0, clip(rival_change * 50.0, -2, 2),
                     min(n_live[k], 100) / 50.0, min(n_queued[k], 5) / 5.0, min(waited[k], 5) / 5.0, 1.0 if overdue[k] else 0.0,
                     log_cash(cash / (cheapest * d)), 1.0 if shelf < 0.5 * d else 0.0, math.log10(d) / 4.0,
                     min(1.0, shelf / d), 1.0 - min(1.0, available / d), zone_pop / v.total_pop * 5.0,
                     log_cash(cash / (cheapest * d * max(2, longest))),
                     min(3.0, trick_now[k] / d), min(3.0, trick_next[k] / d),
                     min(3.0, raw_committed[k] / d))
            self.prev_cust[k] = float(v.cust_total[i])
            # prev_price is refreshed after acting (see `after_acting`)

        # --- outposts, drills, contracts
        op = out[OFF_O:OFF_D].reshape(NO, O)
        op[:, :9] = v.op[:, :9]
        n = len(v.sids)
        op[:n, 4] = np.minimum(5.0, np.log1p(v.shelf_rel / dpc))
        op[:n, 8] = np.minimum(5.0, np.log1p(v.rev_rel / dpc))
        op[:, 9:] = self.op_static
        dr = out[OFF_D:OFF_C].reshape(ND, DR)
        dr[:, :9] = v.dr[:, :9]
        nd = len(v.dids)
        dr[:nd, 3] = np.minimum(5.0, np.log1p(v.dcap / total_d))
        dr[:nd, 5] = np.minimum(5.0, np.log1p(20.0 * v.free / total_d))
        for di in range(nd):
            dr[di, 9] = min(3.0, d_active[di] / d_mine)
            dr[di, 10] = min(3.0, d_queued[di] / d_mine)
            dr[di, 11] = min(3.0, max(0.0, v.free[di] - d_queued[di]) / d_mine) / 3.0
        dr[nd:, 9:] = 0.0
        ct = out[OFF_C:OFF_C + NC * C].reshape(NC, C)
        ct[:] = 0.0
        if rows:
            rows.sort(key=lambda x: (x[0], x[1]))
            for j, (active, end, k, q, c, di) in enumerate(rows[:NC]):
                # A contract at a drill beyond the ND listed ones: its listed price is taken to be
                # what we offered, and it ranks behind every listed drill.
                listed = v.dprice[di] if di is not None else c["offer"]
                rank = v.dr[di, 7] if di is not None else ND / 10.0
                last = 1.0 if active and end == tick + 1 else 0.0          # its last delivery would be next tick
                ct[j] = (1.0, 1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0, min(2.0, q / D[k]),
                         min(1.0, (end - tick) / max(1, L)), min(1.0, (end - tick) / 10.0), 1.0 - active,
                         min(1.5, c["offer"] / r), clip((c["offer"] - listed) / v.unit, -1.0, 5.0),
                         min(5, tick - c["submitted"]) / 5.0 if not active else 0.0, rank,
                         last, last if c["duration"] >= TRICK_MIN else 0.0,
                         1.0 if not active and tick - c["submitted"] > queue_patience(c["duration"]) else 0.0)

    def plan(self, act):
        """Decide, from the chosen supply targets, which outposts buy this tick (before anything is applied)."""
        for k in range(len(self.sids)):
            target = int(math.ceil(act[k][H_SUP] * SUP_STEP * self.D[k]))
            diff = target - self.pre[k]
            self.diff[k] = diff
            self.buy[k] = self.longest >= 2 and diff >= max(2, 0.02 * self.D[k])
        for k in range(len(self.sids), NS):
            self.buy[k] = False

    def after_acting(self):
        g = self.view.game
        for k, sid in enumerate(self.sids):
            self.prev_price[k] = g.stores[sid]["price"]


def apply_action(game, seat, act):
    """Carry out one house's choices for this tick. `seat.plan(act)` must have been called."""
    v, team = seat.view, seat.team
    r = v.r
    for k, sid in enumerate(seat.sids):
        choice = int(act[k][H_CANCEL])
        if choice:
            want_queued, want_trick, want_surplus = CANCEL_SETS[choice]
            mine = [c for c in game.by_team[team].values() if c["store"] == sid]
            active = [c for c in mine if c["status"] == "ACTIVE"]
            victims = []
            if want_surplus and active:
                victims.append(min(active, key=lambda c: c["quantity"]))
            if want_queued:
                victims += [c for c in mine if c["status"] == "QUEUED"
                            and game.tick - c["submitted"] > queue_patience(c["duration"])]
            if want_trick:
                victims += [c for c in active if c["end"] == game.tick + 1 and c["duration"] >= TRICK_MIN
                            and c not in victims]
            for c in victims:
                try:
                    game.cancel(team, c["id"])
                except RuleError:
                    pass
        game.set_price(team, sid, decode_price(act[k][H_PRICE], r))
    buying = [k for k in range(len(seat.sids)) if seat.buy[k]]
    if not buying:
        return
    cash = game.teams[team]["cash"]
    weight = sum(seat.diff[k] for k in buying)
    queued = list(seat.own_queued)
    # How an order is carried out follows ../bot-prime's buy(), so that the network can do what
    # its teacher does (games of 6 Dec, docs/LESSONS.md):
    #  - a drill where one of our contracts sits in the queue is oversubscribed: orders go
    #    elsewhere for JAM_TICKS ticks;
    #  - in the opening ticks every house sees every drill free: take about our share of a
    #    drill and the rest from the next ones.
    tick = game.tick
    for di, units in enumerate(queued):
        if units > 0:
            seat.jam[di] = tick + JAM_TICKS
    rush = RUSH_SHARE / max(4, len(game.teams)) if tick <= 2 else None
    for k in buying:
        sid, need = seat.sids[k], seat.diff[k]
        budget = 0.9 * cash * need / weight
        duration = decode_length(act[k][H_LEN], seat.longest)
        premium = decode_premium(act[k][H_PREM], v.unit)
        chosen = min(int(act[k][H_DRILL]), len(v.dids) - 1)
        bought, any_room = 0, False
        try:
            for di in [chosen] + [d for d in v.by_price if d != chosen]:
                if need < 1:
                    break
                room = int(v.free[di] - queued[di])
                if room < 1:
                    continue
                any_room = True
                if seat.jam.get(di, -1) > tick:
                    continue
                if rush is not None:
                    room = min(room, int(rush * v.dcap[di]))
                    if room < 1:
                        continue
                offer = int(v.dprice[di]) + premium
                take = min(need, room, int(budget // (duration * offer)))
                if take < 1:
                    break
                game.sign(team, v.dids[di], sid, take, offer, duration)
                budget -= take * offer * duration
                need -= take
                bought += take
                queued[di] += take
            if not bought and not any_room and not seat.has_queued[k]:
                # Every drill is full: wait in the chosen drill's queue with a better offer.
                offer = int(v.dprice[chosen]) + max(premium, v.unit)
                take = min(need, int(v.dcap[chosen]), int(min(budget, 0.3 * cash) // (duration * offer)))
                if take >= 1:
                    game.sign(team, v.dids[chosen], sid, take, offer, duration)
        except RuleError:
            pass


# ---------------------------------------------------------------- recording the rule bot as a teacher

def cancel_info(c, tick):
    """(outpost, kind, contract id) of a cancellation: kind 0 queued, 1 the trick (a running contract of
    TRICK_MIN+ ticks with one delivery left), 2 any other running contract (the bot's surplus rule)."""
    if c["status"] == "QUEUED":
        kind = 0
    else:
        kind = 1 if c["end"] == tick + 1 and c["duration"] >= TRICK_MIN else 2
    return c["store"], kind, c["id"]


class RecordingClient(SimClient):
    """A SimClient that notes what the bot did this tick."""

    def __init__(self, game, team):
        super().__init__(game, team)
        self.signed, self.cancelled = [], []
        self.cash_seen = None                # the balance the bot read at the start of its turn

    def me(self):
        result = super().me()
        self.cash_seen = result.get("balance")
        return result

    def sign_contract(self, supplier_id, store_id, quantity, price, duration):
        result = super().sign_contract(supplier_id, store_id, quantity, price, duration)
        self.signed.append((store_id, supplier_id, int(quantity), int(price), int(duration)))
        return result

    def cancel_contract(self, contract_id):
        c = self.game.contracts.get(contract_id)
        info = cancel_info(c, self.game.tick) if c else None
        result = super().cancel_contract(contract_id)
        if info:
            self.cancelled.append(info)
        return result


class ShadowClient(RecordingClient):
    """For a rule bot that only advises: its orders are noted, not carried out."""

    def __init__(self, game, team):
        super().__init__(game, team)
        self.intended = {}

    def set_price(self, store_id, price):
        self.intended[store_id] = int(price)

    def sign_contract(self, supplier_id, store_id, quantity, price, duration):
        if duration > self.game.max_duration():          # the bot's probe for the longest contract allowed
            return SimClient.sign_contract(self, supplier_id, store_id, quantity, price, duration)
        self.signed.append((store_id, supplier_id, int(quantity), int(price), int(duration)))

    def cancel_contract(self, contract_id):
        c = self.game.contracts.get(contract_id)
        if c:
            self.cancelled.append(cancel_info(c, self.game.tick))
        raise ApiError(409, "advice only")


def teacher_labels(player, seat, shadow=False):
    """Translate what the rule bot just did into the network's action format. Returns (act [NS,6], buy [NS])."""
    v, client, bot = seat.view, player.bot.client, player.bot
    act = np.zeros((NS, 6), dtype=np.int16)
    buy = np.zeros(NS, dtype=bool)
    game = v.game
    # Was the teacher short of cash this tick? Its purchases share max_cash_share of its cash in
    # proportion to what each outpost needs (bot.py trade_step / buy).
    budget = bot.p["max_cash_share"] * (client.cash_seen if client.cash_seen is not None else game.teams[seat.team]["cash"])
    weight = sum(n for n in (player.needs.get(sid, 0) for sid in seat.sids) if n >= 2) or 1
    for k, sid in enumerate(seat.sids):
        price = client.intended.get(sid, bot.prices.get(sid)) if shadow else game.stores[sid]["price"]
        act[k, H_PRICE] = encode_price(price, v.r)
        signed = [x for x in client.signed if x[0] == sid]
        d, pre = seat.D[k], seat.pre[k]
        need = player.needs.get(sid, 0)
        if signed:
            first = signed[0]
            units = sum(x[2] for x in signed)
            spent = sum(x[2] * x[3] * x[4] for x in signed)
            if need > units and spent + (need - units) * first[3] * max(x[4] for x in signed) > budget * need / weight:
                # Short of cash: the target is what the teacher wanted, not what its cash allowed.
                # Replaying the label then asks for the same amount and is cut by the same budget,
                # instead of falling under the buy threshold.
                units = need
            level = (pre + units) / d
            act[k, H_LEN] = encode_length(max(x[4] for x in signed), seat.longest)
            act[k, H_DRILL] = v.didx[first[1]]
            act[k, H_PREM] = encode_premium(first[3] - int(v.dprice[v.didx[first[1]]]), v.unit)
            buy[k] = True
        else:
            level = min(pre, pre + need) / d
        act[k, H_SUP] = int(clip(round(level / SUP_STEP), 0, N_SUP - 1))
        kinds = {kind for store, kind, _ in client.cancelled if store == sid}
        act[k, H_CANCEL] = CANCEL_SETS.index((int(0 in kinds), int(1 in kinds), int(2 in kinds)))
    client.signed, client.cancelled = [], []
    player.needs = {}
    if shadow:
        client.intended = {}
    return act, buy


def shadow_sync(player, seat):
    """After the network has acted: make the advising bot's memory match what really happened."""
    bot, game = player.bot, seat.view.game
    r = bot.reservation()
    for sid in seat.sids:
        actual = game.stores[sid]["price"]
        bot.prices[sid] = actual
        store = bot.stores[sid]
        price = actual if actual is not None else bot.closed_price()
        bot.predicted[sid] = (bot.tick + 1, bot.max_demand(store) * max(0.0, 1 - price / r), price,
                              sum(bot.customers(store)))
    bot.pending = []


def make_teacher(game, team, params, tell, shadow=False, player=None):
    player = player or BotPlayer(game, team, params, tell)
    player.bot.client = (ShadowClient if shadow else RecordingClient)(game, team)
    player.needs = {}
    by_name = {s["name"]: s["id"] for s in game.stores.values()}

    def record(kind, **data):
        if kind == "store":
            player.needs[by_name[data["store"]]] = data["need"]
    player.bot.record = record
    return player


# ---------------------------------------------------------------- the game loop

def tick_events(game, team, public, owned):
    market = {"stores": [{"storeId": s["id"], "storeName": s["name"], "rating": s["rating"],
                          "shelfCapacity": s["shelf"], "usedShelfSpace": s["stock"] or 0} for s in owned]}
    contracts = {"contracts": [{"contractId": c["id"], "supplierId": c["supplier"], "storeId": c["store"],
                                "quantityPerTick": c["quantity"], "offeredPrice": c["offer"],
                                "durationTicks": c["duration"], "startTick": c["start"], "endTick": c["end"],
                                "status": c["status"]} for c in game.by_team[team].values()]}
    return public + [("market", market), ("contracts", contracts)]


def play_game(world, settings, seats, seed, tell, policies=None, base=None, overpay=0.25, greedy=False,
              relative=0.5, chunk=32):
    """Play one game.

    seats: one dict per house: {"kind": "rule" | "teacher", "params": {...}} or
           {"kind": "net", "net": key into policies, "learn": bool}.
    policies: {key: object with .act(obs [n, OBS] float32, h [n, H], greedy) -> (act [n, NS, 6], logp [n, NS, 6], value [n], h)}
    Returns {"scores": [...], "paid": [...], "traj": {seat index: {...}}, "handicapped": [...]}; a house
    with no outpost scores 0; handicapped marks seats that had cash taken away ("cash_scale").
    """
    rng = random.Random(seed)
    names = [f"House {i + 1:02d}" for i in range(len(seats))]
    game = FastGame(world, names, settings)
    total = settings.playing_ticks
    players = []
    for name, seat in zip(names, seats):
        if seat["kind"] == "teacher":
            p = make_teacher(game, name, seat["params"], tell)
            if seat.get("bidder") is not None:
                # Another player bids for this house (see selfplay.random_start); the teacher trades.
                bidder = make_player(game, name, seat["bidder"], tell)

                def limit(event, own=p.limit, other=bidder.limit):
                    own(event)                               # keeps the teacher's view of the rounds up to date
                    return other(event)

                def round_closed(event, own=p.round_closed, other=bidder.round_closed):
                    other(event)
                    own(event)
                p.limit, p.round_closed = limit, round_closed
                p.bidder_player = bidder                     # its bidding style and late bid (harness.auction_round)
        else:
            # make_player also builds other teams' bots (params {"bot": "diana"}).
            # A network seat may name who bids for it in the auction ("bidder": params, e.g. {"bot": "diana"}).
            p = make_player(game, name, seat["params"] if seat["kind"] == "rule" else seat.get("bidder", base), tell)
        p.kind, p.index = seat["kind"], len(players)
        players.append(p)
    zone_names = {z["id"]: z["name"] for z in game.zones}

    # ---- auction: identical to harness.run_game (same draws from rng)
    order = list(game.stores.values())
    rng.shuffle(order)
    paid = [0] * len(seats)
    for round_id, store in enumerate(order, 1):
        event = {"roundId": round_id, "storeName": store["name"], "shelfCapacity": store["shelf"], "status": "OPEN",
                 "currentHighBid": 0, "currentLeader": None, "endsAtEpochMs": 0,
                 "zoneNames": sorted(zone_names[z] for z in store["zones"])}
        closed = auction_round(game, players, event, settings, rng, overpay)
        if closed.get("currentLeader"):
            paid[names.index(closed["currentLeader"])] += closed["currentHighBid"]
        for p in players:
            p.round_closed(closed)
    game.start_playing()
    # Training only: a seat may start trading with part of its cash taken away ("cash_scale"), so
    # that the network learns to trade from any cash position an auction might leave it in.
    for name, seat in zip(names, seats):
        if seat.get("cash_scale") is not None:
            game.teams[name]["cash"] = max(1, int(game.teams[name]["cash"] * seat["cash_scale"]))

    # ---- trading
    view = View(game)
    view.fix_owners()
    owned_stores = {t: [s for s in game.stores.values() if s["owner"] == t] for t in names}
    told = total if tell else None
    net_seats, teachers, groups, shadows = {}, {}, {}, set()
    for p, seat in zip(players, seats):
        if seat["kind"] == "net":
            st = Seat(view, p.team, told)
            if st.alive:
                net_seats[p.index] = st
                groups.setdefault(seat["net"], []).append(p.index)
                st.learn = bool(seat.get("learn"))
                if seat.get("shadow"):
                    if seat.get("bidder") is not None:       # someone else bid: the adviser is a fresh base bot
                        q = make_teacher(game, p.team, base, tell, shadow=True)
                        q.kind, q.index = p.kind, p.index
                        players[p.index] = q
                    else:
                        make_teacher(game, p.team, base, tell, shadow=True, player=p)
                    shadows.add(p.index)
        elif seat["kind"] == "teacher":
            st = Seat(view, p.team, told)
            if st.alive:
                teachers[p.index] = st
    hidden = {key: None for key in groups}
    rec = {i: {"obs": [], "act": [], "logp": [], "buy": [], "val": [], "h": []}
           for i, st in net_seats.items() if st.learn}
    rec.update({i: {"obs": [], "act": [], "buy": []} for i in teachers})
    for i in shadows:
        if i in rec:
            rec[i]["label_act"], rec[i]["label_buy"] = [], []
    track = sorted(rec)
    worth_log = []
    true_dpc = settings.demand_per_customer
    # One tick of a typical house's profit. "Typical house" = a house that owns outposts: houses
    # left without any (more houses than the map has room for) must not change the reward scale.
    owning = max(1, len({s["owner"] for s in game.stores.values() if s["owner"]}))
    unit = 0.1 * view.r * view.total_pop * true_dpc / owning

    def act_phase(first, public):
        view.refresh()
        w = game.worths()
        worth_log.append((sum(w.values()) / len(w), [w[names[i]] for i in track]))
        actions = {}
        step_index = len(worth_log) - 1
        for key, members in groups.items():
            obs = np.zeros((len(members), OBS), dtype=np.float32)
            for row, i in enumerate(members):
                net_seats[i].observe(obs[row])
            obs = obs.astype(np.float16)
            act, logp, value, h_new = policies[key].act(obs.astype(np.float32), hidden[key], greedy)
            for row, i in enumerate(members):
                st = net_seats[i]
                st.plan(act[row])
                actions[i] = act[row]
                if i in rec:
                    rc = rec[i]
                    rc["obs"].append(obs[row])
                    rc["act"].append(act[row].astype(np.int16))
                    rc["logp"].append(logp[row])
                    rc["buy"].append(list(st.buy))
                    rc["val"].append(value[row])
                    if step_index % chunk == 0:
                        rc["h"].append(np.zeros(h_new.shape[1], dtype=np.float32) if hidden[key] is None
                                       else hidden[key][row].copy())
            hidden[key] = h_new
        for i, st in teachers.items():
            obs = np.zeros(OBS, dtype=np.float32)
            st.observe(obs)
            rec[i]["obs"].append(obs.astype(np.float16))
        for p in rng.sample(players, len(players)):
            i = p.index
            if p.kind == "net":
                if i in actions:
                    if i in shadows:
                        if first:
                            p.start_trading()
                        else:
                            p.on_tick(tick_events(game, p.team, public, owned_stores[p.team]))
                        act, buy = teacher_labels(p, net_seats[i], shadow=True)
                        if i in rec:
                            rec[i]["label_act"].append(act)
                            rec[i]["label_buy"].append(buy)
                    apply_action(game, net_seats[i], actions[i])
                    net_seats[i].after_acting()
                    if i in shadows:
                        shadow_sync(p, net_seats[i])
            elif first:
                p.start_trading()
            else:
                p.on_tick(tick_events(game, p.team, public, owned_stores[p.team]))
            if i in teachers:
                act, buy = teacher_labels(p, teachers[i])
                rec[i]["act"].append(act)
                rec[i]["buy"].append(buy)
                teachers[i].after_acting()

    act_phase(True, None)
    while game.phase == "PLAYING":
        game.step()
        board = [{"teamName": t, "score": 0, "balance": v["cash"], "totalRevenue": v["revenue"]}
                 for t, v in game.teams.items()]
        stats = {"zones": [{"zoneId": z["id"], "zoneName": z["name"], "population": z["population"],
                            "stores": [{"storeId": sid, "storeName": game.stores[sid]["name"],
                                        "rating": game.stores[sid]["rating"], "ownerTeam": game.stores[sid]["owner"]}
                                       for sid in z["storeIds"]]} for z in game.zones]}
        public = [("tick", {"tick": game.tick, "phase": game.phase, "leaderboard": board}), ("zone-stats", stats)]
        if game.phase == "PLAYING":
            act_phase(False, public)
        else:
            for p in rng.sample(players, len(players)):
                if p.kind != "net":
                    p.on_tick(tick_events(game, p.team, public, owned_stores[p.team]))

    owners = {s["owner"] for s in game.stores.values()}
    final = {t: game.score(t) for t in names}
    scores = [final[t] if t in owners else 0 for t in names]
    worth_log.append((sum(final.values()) / len(final), [final[names[i]] for i in track]))
    traj = {}
    if track:
        field = np.array([w[0] for w in worth_log], dtype=np.float64)
        mine = np.array([w[1] for w in worth_log], dtype=np.float64)          # [T + 1, seats]
        reward = ((mine[1:] - mine[:-1]) - relative * (field[1:] - field[:-1])[:, None]) / unit * REWARD_UNIT
        for col, i in enumerate(track):
            rc = rec[i]
            out = {"obs": np.stack(rc["obs"]), "act": np.stack(rc["act"]).astype(np.int16),
                   "buy": np.array(rc["buy"], dtype=bool), "rew": reward[:, col].astype(np.float32)}
            if "logp" in rc:
                out["logp"] = np.stack(rc["logp"]).astype(np.float32)
                out["val"] = np.array(rc["val"], dtype=np.float32)
                out["h"] = np.stack(rc["h"]).astype(np.float32)
            if "label_act" in rc:
                out["label_act"] = np.stack(rc["label_act"]).astype(np.int16)
                out["label_buy"] = np.stack(rc["label_buy"])
            traj[i] = out
    handicapped = [seat.get("cash_scale") is not None for seat in seats]
    return {"scores": scores, "paid": paid, "traj": traj, "ticks": total, "handicapped": handicapped}


def forty_maps():
    """Keys of the standard 40-outpost maps (kept for old callers; games draw maps through worlds.py)."""
    return worlds.split_keys("standard")


def draw_setup(seed, split="train"):
    """A random game from a seed: (rng, world, houses, settings, tell).

    split: "train" (generated + standard maps), "eval" (the 100-map evaluation set, never trained
    on) or "standard" (the hand-written 40-outpost maps only). See worlds.py.
    """
    return worlds.draw_setup(seed, split)
