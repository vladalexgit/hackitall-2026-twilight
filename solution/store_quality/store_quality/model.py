"""Expected quality of a store, what it will cost to win, and what we should be willing to pay.

Pure functions / plain data: no network, no bot-specific types, standard library only.  Any bot can use it;
see README.md for the derivation and `rest.py` for building the inputs from the server's JSON.

Three layers
------------
1. **Intrinsic quality Q** - expected lifetime operating profit of a store.
   Inputs: shelf capacity, tribe (zone) populations, neighbours (other stores in the same zones),
   intersections (a store in several zones shares one shelf and faces different rivals in each).
   Unowned neighbours are random: each is owned by the end of the auction with probability pi_j, which
   depends on how much money the *other* houses still have.  Q is computed exactly by enumerating who
   owns which unowned neighbour (shared neighbours of an intersection are correlated, which this keeps).

2. **Price to win** - stores are worth far more than anyone's cash, so the price is set by the money in the
   room: a store's price is its share of the (rivals' + our) spendable cash, in proportion to quality Q,
   capped by the richest eligible rival's cash.

3. **Our willingness** - what *we* can pay: limited by our remaining cash (after reserving working
   capital and the cash a second store would need), by a confidence haircut theta * marginal Q, and by the
   option value of waiting for a better store.

Per tick, for one store with total demand-at-price-zero A (units), shelf S_eff, reservation price R and
unit cost c, the best integer-free price and profit are

    p* = max( (R + c) / 2 ,  R * (1 - S_eff / A) )          # demand-limited vs shelf-limited
    units = min( A * (1 - p*/R) , S_eff )
    profit/tick = units * (p* - c)
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ENUM_LIMIT = 12          # enumerate 2^12 ownership worlds exactly; sample beyond that
MC_SAMPLES = 3000


# --------------------------------------------------------------------------------------- inputs
@dataclass(frozen=True)
class Econ:
    reservation: float              # R = k * average wholesale
    unit_cost: float                # c = effective cost of one unit delivered to a shelf
    selling_ticks: float            # ticks in which the store actually sells
    demand_per_customer: float = 1.5
    shelf_fill: float = 0.92        # share of the shelf that can really be sold each tick
    supply_per_store: float = math.inf   # drill capacity a single store can expect
    our_rating_edge: float = 1.05   # our rating relative to a typical rival (1.0 = equal)


@dataclass(frozen=True)
class StoreSpec:
    id: int
    name: str
    shelf: int
    zones: tuple[int, ...]
    owner: str | None = None        # team name, or None
    closed: bool = False            # its auction round is over (unowned + closed = never owned)


@dataclass(frozen=True)
class ZoneSpec:
    id: int
    population: int
    store_ids: tuple[int, ...]


@dataclass(frozen=True)
class Rival:
    name: str
    cash: float
    stores: int = 0


@dataclass(frozen=True)
class Market:
    slots_per_team: int = 2
    min_bid: int = 1
    max_bid: int = 1_000_000
    start_cash: float = 100_000
    working_capital: float = 6_000      # cash every house keeps back to stock one store
    theta: float = 0.6                  # confidence: we only pay this share of modelled value
    gamma: float = 0.85                 # confidence that waiting yields a comparable store
    rho: float = 1.0                    # price level relative to the fair (cash-share) price; learned from closed rounds
    price_cap_mult: float = 1.3         # never bid more than this multiple of the expected winning price
    second_reserve: float = 0.5         # share of the next store's expected price kept back when 2 slots are free
    competition_gain: float = 0.15      # ceiling grows ~ ln(#bidders)
    risk_aversion: float = 0.25         # Q_adj = mean - risk_aversion * sd


@dataclass(frozen=True)
class Assessment:
    store_id: int
    name: str
    standalone_q: float        # E[lifetime profit] if we owned only this store (risk adjusted)
    marginal_q: float          # extra lifetime profit on top of the stores we already own
    mean_profit_tick: float
    price: float               # profit-maximising retail price
    units_tick: float
    binding: str               # "shelf" | "demand"
    expected_rivals: float     # expected number of competing stores across its zones
    zones: int
    population: int
    cv: float                  # sd / mean of profit: how risky (intersections lower it)
    p_rival_owns: float        # probability a rival ends up owning it if we do not
    fair_price: float          # this store's share of the money in the room
    win_price: float           # price we must beat (highest rival ceiling)
    expected_price: float      # win_price weighted by the chance anyone bids at all
    surplus: float             # marginal_q - expected_price: rank stores by this
    max_bid: int               # most we should bid right now (0 = pass)
    notes: tuple[str, ...] = ()


# --------------------------------------------------------------------------------- core economics
def tick_profit(demand0: float, shelf_eff: float, econ: Econ) -> tuple[float, float, float, str]:
    """Best (profit, price, units, binding) for one store given demand-at-zero-price and shelf limit."""
    R, c = econ.reservation, econ.unit_cost
    if demand0 <= 0 or shelf_eff <= 0 or R <= c:
        return 0.0, R, 0.0, "demand"
    p_free = (R + c) / 2.0
    p_cap = R * (1.0 - shelf_eff / demand0)
    if p_cap > p_free:
        p, binding = p_cap, "shelf"
    else:
        p, binding = p_free, "demand"
    p = min(p, R)
    units = min(demand0 * (1.0 - p / R), shelf_eff)
    return max(0.0, units * (p - c)), p, units, binding


class StoreQualityModel:
    def __init__(
        self,
        zones: Iterable[ZoneSpec],
        stores: Iterable[StoreSpec],
        econ: Econ,
        market: Market,
        me: str,
        my_cash: float,
        rivals: Sequence[Rival],
        current_store_id: int | None = None,
    ) -> None:
        self.zones = {z.id: z for z in zones}
        self.stores = {s.id: s for s in stores}
        self.econ, self.mkt, self.me, self.cash = econ, market, me, my_cash
        self.rivals = list(rivals)
        self.current_id = current_store_id      # SEQUENTIAL auction: the one store whose round is open now
        self.pi: dict[int, float] = {}
        self._M = 0                      # stores the rivals can still absorb in total
        self._cache: dict[frozenset[int], tuple] = {}

    # ----------------------------------------------------------------------------- bookkeeping
    def mine(self) -> set[int]:
        return {s.id for s in self.stores.values() if s.owner == self.me}

    def future(self) -> list[StoreSpec]:
        """Stores nobody owns and whose auction has not finished (open ones included)."""
        return [s for s in self.stores.values() if s.owner is None and not s.closed]

    def shelf_eff(self, s: StoreSpec) -> float:
        return min(max(1, s.shelf) * self.econ.shelf_fill, self.econ.supply_per_store)

    # ------------------------------------------------------------------- portfolio expectation
    def _stats(self, mine: frozenset[int]):
        """Exact (mean, sd, {store: mean profit/tick}, {store: details}) of per-tick profit of `mine`.

        Enumerates which unowned neighbours end up owned by a rival (probability pi_j each).
        """
        hit = self._cache.get(mine)
        if hit is not None:
            return hit
        e = self.econ.our_rating_edge
        zone_ids = {z for sid in mine for z in self.stores[sid].zones}
        known = {}
        unk: list[int] = []
        for z in zone_ids:
            w = 0.0
            for j in self.zones[z].store_ids:
                if j in mine:
                    continue
                sj = self.stores[j]
                if sj.owner is not None:
                    w += e if sj.owner == self.me else 1.0
                elif not sj.closed and self.pi.get(j, 0.0) > 0.0 and j not in unk:
                    unk.append(j)
            known[z] = w
        unk.sort()
        mine_in_zone = {z: sum(1 for sid in mine if z in self.stores[sid].zones) for z in zone_ids}

        def world_profit(owned: frozenset[int]):
            total = 0.0
            per = {}
            for sid in mine:
                s = self.stores[sid]
                cust = 0.0
                for z in s.zones:
                    wz = known[z] + e * mine_in_zone[z] + sum(
                        1.0 for j in owned if z in self.stores[j].zones
                    )
                    cust += self.zones[z].population * e / wz
                p, *_ = tick_profit(cust * self.econ.demand_per_customer, self.shelf_eff(s), self.econ)
                per[sid] = (p, cust)
                total += p
            return total, per

        acc_m = acc_m2 = 0.0
        acc_per = {sid: 0.0 for sid in mine}
        acc_cust = {sid: 0.0 for sid in mine}
        acc_rivals = {sid: 0.0 for sid in mine}
        worlds: Iterable[tuple[frozenset[int], float]]
        if len(unk) <= ENUM_LIMIT:
            def gen():
                for bits in itertools.product((0, 1), repeat=len(unk)):
                    pr = 1.0
                    own = []
                    for b, j in zip(bits, unk):
                        pj = self.pi[j]
                        pr *= pj if b else 1.0 - pj
                        if b:
                            own.append(j)
                    if pr > 0.0:
                        yield frozenset(own), pr
            worlds = gen()
        else:
            rng = random.Random(1234 + sum(sorted(mine)))
            def gen_mc():
                for _ in range(MC_SAMPLES):
                    yield frozenset(j for j in unk if rng.random() < self.pi[j]), 1.0 / MC_SAMPLES
            worlds = gen_mc()
        for owned, pr in worlds:
            tot, per = world_profit(owned)
            acc_m += pr * tot
            acc_m2 += pr * tot * tot
            for sid, (p, cust) in per.items():
                acc_per[sid] += pr * p
                acc_cust[sid] += pr * cust
                s = self.stores[sid]
                acc_rivals[sid] += pr * sum(
                    1 for z in s.zones for j in self.zones[z].store_ids
                    if j != sid and (self.stores[j].owner is not None or j in owned)
                )
        sd = math.sqrt(max(0.0, acc_m2 - acc_m * acc_m))
        out = (acc_m, sd, acc_per, acc_cust, acc_rivals)
        self._cache[mine] = out
        return out

    def value(self, mine: Iterable[int]) -> tuple[float, float]:
        """(risk-adjusted lifetime value, per-tick mean) of owning exactly `mine`."""
        fm = frozenset(mine)
        if not fm:
            return 0.0, 0.0
        m, sd, *_ = self._stats(fm)
        return max(0.0, m - self.mkt.risk_aversion * sd) * self.econ.selling_ticks, m

    # ------------------------------------------------------------------ rivals' money -> pi_j
    def _prior_pi(self) -> None:
        for s in self.stores.values():
            self.pi[s.id] = 0.5 if (s.owner is None and not s.closed) else 0.0

    def _cash_per_slot(self) -> float:
        m = self.mkt
        free = sum(max(0, m.slots_per_team - r.stores) for r in self.rivals)
        cash = sum(max(0.0, r.cash - m.working_capital) for r in self.rivals)
        return max(float(m.min_bid), cash / free) if free else float(m.min_bid)

    def rival_slots(self, price_hat: float) -> int:
        """How many more stores the other houses can still afford in total."""
        m = self.mkt
        n = 0
        for r in self.rivals:
            free = max(0, m.slots_per_team - r.stores)
            spend = max(0.0, r.cash - m.working_capital)
            # any house with spare cash can take one store (it bids what it has); a second needs real money
            afford = 0 if spend < m.min_bid else max(1, int(spend // max(1.0, price_hat)))
            n += min(free, afford)
        return n

    def fit_ownership(self) -> None:
        """Set pi_j: the chance a rival owns each unowned store by the end.

        Rivals can only absorb `rival_slots` more stores; they take the best-looking ones first, so the
        top-ranked stores get pi near 1 and the surplus ones near 0.  Two passes: rank by quality under a
        neutral prior, then recompute quality with the fitted pi.
        """
        fut = self.future()
        if not fut:
            return
        self._prior_pi()
        for _ in range(2):
            self._cache.clear()
            q0 = {s.id: self.value([s.id])[0] for s in fut}
            mean_q = sum(q0.values()) / len(q0)
            price_hat = self._cash_per_slot()
            slots = self.rival_slots(price_hat)
            self._M = slots
            order = sorted(fut, key=lambda s: -q0[s.id])
            tau = max(0.75, 0.12 * len(fut))
            for rank, s in enumerate(order):
                p = 1.0 / (1.0 + math.exp((rank + 0.5 - slots) / tau))
                self.pi[s.id] = min(0.97, max(0.03, p)) if slots > 0 else 0.0
        self._cache.clear()

    # --------------------------------------------------------------------------- price to win
    def win_price(self, fair: float, q: float = math.inf) -> tuple[float, int]:
        """(highest rival ceiling, number of eligible bidders)."""
        m = self.mkt
        elig = [r for r in self.rivals
                if r.stores < m.slots_per_team and r.cash - m.working_capital >= m.min_bid]
        if not elig:
            return float(m.min_bid), 0
        richest = max(r.cash - m.working_capital for r in elig)
        ceiling = m.rho * fair * (1.0 + m.competition_gain * math.log(len(elig))) if len(elig) > 1 else m.rho * fair
        ceiling = min(ceiling, 0.9 * q)              # nobody pays more than the store is worth
        return float(min(max(m.min_bid, ceiling), richest, m.max_bid)), len(elig)

    # ------------------------------------------------------------------------------- assessment
    def assess_all(self) -> dict[int, Assessment]:
        """Assess every store that is still obtainable (SEQUENTIAL auction: one round open at a time)."""
        m = self.mkt
        self.fit_ownership()
        owned_mine = self.mine()
        base_v, _ = self.value(owned_mine) if owned_mine else (0.0, 0.0)
        fut = self.future()
        need = max(0, m.slots_per_team - len(owned_mine))
        budget = self.cash - m.working_capital * len(owned_mine)

        rows: dict[int, dict] = {}
        for s in fut:
            sid = s.id
            q_alone, mean_t = self.value([sid])
            q_with, _ = self.value(owned_mine | {sid})
            q_base, _ = self.value(owned_mine)
            q_marg = max(0.0, q_with - q_base)
            _, sd, per, cust, riv = self._stats(frozenset([sid]))
            pi = self.pi.get(sid, 0.0)
            _, price, units, binding = tick_profit(
                cust[sid] * self.econ.demand_per_customer, self.shelf_eff(s), self.econ)
            rows[sid] = dict(
                s=s, q_alone=q_alone, q_marg=q_marg, mean_t=mean_t, pi=pi,
                price=price, units=units, binding=binding, riv=riv[sid],
                cv=(sd / mean_t) if mean_t > 0 else 0.0,
                pop=sum(self.zones[z].population for z in s.zones),
            )

        # price = share of the money in the room: our cash and the rivals' spendable cash, divided among the
        # best (rival slots + our free slots) stores in proportion to their quality
        elig_cash = sum(max(0.0, r.cash - m.working_capital) for r in self.rivals
                        if r.stores < m.slots_per_team and r.cash - m.working_capital >= m.min_bid)
        money = elig_cash + max(0.0, budget - m.working_capital)
        top = sorted((r["q_marg"] for r in rows.values()), reverse=True)[: max(1, self._M + need)]
        denom = sum(top) or 1.0
        for r in rows.values():
            r["fair"] = r["q_marg"] / denom * money
            wp, n_elig = self.win_price(r["fair"], r["q_marg"])
            r["wp"] = wp
            r["exp"] = r["pi"] * wp + (1.0 - r["pi"]) * m.min_bid if n_elig else float(m.min_bid)

        # option value of waiting: k-th best surplus among the *other* unauctioned stores
        out: dict[int, Assessment] = {}
        for sid, r in rows.items():
            s = r["s"]
            ranked = sorted(((o["q_marg"] - o["exp"], o["exp"]) for k, o in rows.items()
                             if k != sid and k != self.current_id), reverse=True)
            others = [sur for sur, _ in ranked]
            r_after = len(others)
            kth = max(0.0, others[need - 1]) if need >= 1 and len(others) >= need else 0.0
            # a better store is only there for us if rivals cannot absorb them all, or if we win the fight for it
            free_frac = max(0, r_after - self._M) / float(r_after) if r_after else 0.0
            contested = need / float(need + self._M) if need else 0.0
            avail = free_frac + (1.0 - free_frac) * contested if need else 0.0
            option = m.gamma * avail * kth

            wc = m.working_capital
            spendable = budget - wc
            if need >= 2 and ranked:
                # keep back what the next-best store(s) will probably cost, so one win does not starve the other
                reserve2 = m.second_reserve * min(sum(p for _, p in ranked[: need - 1]), spendable * (need - 1) / need)
                spendable -= reserve2
            w_value = m.theta * r["q_marg"] - option
            notes = []
            ceiling = min(spendable, w_value, m.price_cap_mult * r["wp"])
            if need <= 0:
                ceiling = 0
                notes.append("no free store slot")
            if not owned_mine and need > 0:
                # never end the auction with nothing (DNQ ranks below every unclassified house)
                if r_after == 0:
                    ceiling = max(ceiling, spendable)
                    notes.append("last chance: all-in")
                elif r_after <= 2:
                    ceiling = max(ceiling, 0.8 * spendable)
                    notes.append("DNQ guard")
            richest = max((x.cash - m.working_capital for x in self.rivals), default=0.0)
            if richest > 0 and ceiling > richest + 1:
                ceiling = richest + 1
                notes.append("capped at richest rival's cash (a bid there locks the round)")
            max_bid = int(max(0, min(math.floor(ceiling), m.max_bid, spendable)))
            if max_bid < m.min_bid:
                max_bid = 0
            out[sid] = Assessment(
                store_id=sid, name=s.name, standalone_q=r["q_alone"], marginal_q=r["q_marg"],
                mean_profit_tick=r["mean_t"], price=r["price"], units_tick=r["units"],
                binding=r["binding"], expected_rivals=r["riv"], zones=len(s.zones),
                population=r["pop"], cv=r["cv"], p_rival_owns=r["pi"], fair_price=r["fair"], win_price=r["wp"],
                expected_price=r["exp"], surplus=r["q_marg"] - r["exp"], max_bid=max_bid,
                notes=tuple(notes),
            )
        return out


# ------------------------------------------------------------------------------------ helpers
def effective_unit_cost(base_wholesale: float, max_duration: int, cancel_penalty_pct: float) -> float:
    """Cost of a unit once the contract-refund trick is used (contract-refund trick, see GAME_MANUAL)."""
    mult = 1.15
    if max_duration >= 3:
        pen = cancel_penalty_pct / 100.0
        cancel = (1.0 - pen) + (max_duration * pen) / (max_duration - 2)
        expire = max_duration / (max_duration - 1)
        mult = min(cancel, expire)
    return base_wholesale * mult


def learn_rho(closed: Iterable[tuple[float, float]], prior: float = 1.0) -> float:
    """Re-estimate the price level from closed rounds: (final price, model's fair price) pairs.
    Returns the median ratio, blended with the prior until a few rounds have closed."""
    xs = [p / f for p, f in closed if f > 0 and p > 0]
    if not xs:
        return prior
    xs.sort()
    med = xs[len(xs) // 2]
    w = min(1.0, len(xs) / 4.0)
    return (1 - w) * prior + w * min(3.0, max(0.3, med))
