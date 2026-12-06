# Store quality model (`store_quality/`) - shared by every bot

Answers three questions for every store that is still up for auction:

1. **How good is it?**  Expected lifetime operating profit `Q`.
2. **What will it cost to win?**  The highest ceiling any rival can still reach.
3. **What should we pay?**  Our maximum bid, given our own remaining cash.

Standalone, standard-library-only package: it knows nothing about any particular bot.

```
solution/store_quality/
├── store_quality/model.py     # the maths (pure functions + StoreQualityModel)
├── store_quality/rest.py      # build the model from the server's plain JSON (any bot)
├── store_quality/__main__.py  # ranking table: demo or live
└── tests/                     # python3 -m unittest discover -s tests -t .
```

Run from `solution/store_quality/`:

```bash
python3 -m store_quality --demo
python3 -m store_quality --server http://localhost:8080 --api-key KEY --ticks 50
python3 -m unittest discover -s tests -t .
```

Use from a bot (add `solution/store_quality` to `sys.path`, or copy the package):

```python
from store_quality import model_from_rest
m = model_from_rest(game_state_json, {store_id: shelf}, suppliers_json, leaderboard_json,
                    me="Team Alpha", my_cash=balance, playing_ticks=50,
                    closed_unowned=ids_with_NO_BIDS, current_store_id=store_of_open_round)
best = sorted(m.assess_all().values(),
              key=lambda a: -a.surplus)
# a.max_bid is the most to bid now (0 = pass); a.win_price is what rivals can reach.
```

Works with Diana's bot too: its `world`/`auction` objects already hold the same JSON fields.

## 1. Intrinsic quality Q

Per tick, a store in zones *z* with rating weight 1 (ours: `our_rating_edge`) gets

    customers  = Σ_z  population_z · w_s / (w_s + Σ rivals' weights in z)
    A          = customers · demand_per_customer          (units wanted at price 0)
    S          = min(shelf · fill, drill supply per store)

Demand falls linearly to zero at the reservation price `R = k · wholesale`, with unit cost `c`:

    p*      = max( (R + c)/2 ,  R·(1 − S/A) )     # demand-limited, or shelf-limited
    units   = min( A·(1 − p*/R), S )
    profit  = units · (p* − c)

`Q = profit_per_tick × selling_ticks` (risk-adjusted below).

| Factor | Where it enters | Effect |
|---|---|---|
| **Tribe size** | `population_z` in `customers` | Linear in customers; saturates once `A > S`. |
| **Shelf capacity** | `S` | Only helps while the shelf binds. Once `S ≥ A·(1 − p*/R)` more shelf adds nothing (tests: saturation). When the shelf binds, the optimal price *rises* to `R(1 − S/A)`. |
| **Neighbours** | denominator `Σ rivals' weights` | Customers ∝ `1/(1+n)`. Owned neighbours count 1; unowned ones count by chance of being owned (below). |
| **Intersection** | sum over zones; one shared shelf | Demand adds up across zones, the shelf is shared (so it binds sooner). The rivals in each zone are different, so risk is spread: coefficient of variation `cv` is lower than for a single-zone store with the same neighbours. A rival that borders two of our zones is *one* random event, not two (the enumeration keeps this correlation). |
| **Closed & unowned** | pi = 0 | A neighbour whose round ended with no winner never opens; it stops being a neighbour. |
| **Our other stores** | `marginal_q = V(owned ∪ s) − V(owned)` | A second store in a zone we already serve captures a bigger zone share (2/(2+n) instead of 1/(1+n)) but not twice the profit, so it is worth less than its standalone `Q`. |

**Exactness.** Unowned neighbours are random, so `Q` is the exact expectation over every ownership
world (2^m worlds, m ≤ 12; deterministic sampling beyond). This matters: `E[1/(1+K)] > 1/(1+E[K])`
(Jensen), so plugging in an expected neighbour count would undervalue stores. Risk adjustment:
`Q_adj = (mean − risk_aversion·sd) · selling_ticks`.

## 2. Other houses' money → who will own what (`pi_j`)

Each unowned store *j* is owned by a rival by game start with probability `pi_j`.

    slots_i   = 0                                   if spendable_i < min_bid
              = min(free_slots_i, max(1, ⌊spendable_i / price_hat⌋))   otherwise
    M         = Σ_i slots_i                         (stores the rivals can still absorb)
    pi_j      = 1 / (1 + exp((rank_j + 0.5 − M) / τ))     rank by quality, best first

`spendable_i = cash_i − working_capital`, `price_hat = ρ · mean Q`. Rich rivals take the best stores
first, so the best ranks get `pi≈1` and the surplus stores `pi≈0` (nobody will even bid on them).
Fitted in two passes (rank under a neutral prior, then recompute Q with the fitted `pi`).

## 3. Price to win

    ceiling   = ρ · Q_marginal · (1 + g·ln n_bidders)        n_bidders = rivals with a free slot and cash
    win_price = min( ceiling , richest eligible rival's spendable cash )   ( = min_bid if nobody can bid )
    expected_price = pi·win_price + (1 − pi)·min_bid                       (no rival interested ⇒ minimum bid)

`ρ` (default 0.5) is the share of a store's value rivals will pay. `learn_rho()` re-estimates it from
closed rounds. Bidding exactly the richest rival's cash **locks** the round: nobody can top it.

## 4. Our willingness to pay (our money remaining)

    budget      = cash − committed bids − working_capital · stores we already own
    spendable   = budget − working_capital(new store) − reserve for the *next* store (if 2 slots are free)
    option      = γ · avail · (k-th best surplus among the other unauctioned stores)
    max_bid     = min( spendable ,  θ·Q_marginal − option ,  richest rival's cash + 1 )
    surplus     = Q_marginal − expected_price                    (rank stores by this)

* **Cash shortage** shrinks `spendable`, so the bid falls.
* **Option value**: with many good stores still to come, waiting is worth a lot, so mediocre stores get
  a low (or zero) bid; near the end it vanishes (`avail → 0`).
* **No-store guard**: with zero stores and ≤2 rounds left we raise the ceiling toward all spendable cash
  (a house with no store is DNQ and ranks below every unclassified house).
* If both slots are full, `max_bid = 0`.

## Extra factors included beyond the ones you listed

* **Rating edge** `our_rating_edge`: our store is assumed slightly better rated than a typical rival.
* **Drill capacity** `supply_per_store`: total supplier capacity shared by all houses limits units.
* **Selling horizon**: tick 1 has no deliveries, so `selling_ticks = playing_ticks − 1`.
* **Effective unit cost**: includes the refund trick on cancelled contracts (`effective_unit_cost`).
* **Variance / diversification** (`cv`), **closed-unowned** stores, **marginal value** over stores we own.

## Limits - read before trusting the numbers

* **SEQUENTIAL auctions only** (one round open at a time): no committed cash or slots in other open rounds.
* **Not wired into any bot yet.** It is a standalone estimator plus a ranking tool; each bot decides how to use `max_bid` / `surplus`.
* **Not validated against real games.** Only checked by unit tests (math vs brute force, monotonicity,
  caps) and a synthetic demo. `θ=0.6`, `γ=0.85`, `ρ=0.5`, `g=0.15`, `risk_aversion=0.25`, the logistic
  width `τ` and `our_rating_edge=1.05` are reasonable guesses, not fitted values.
* Ignores rating compounding over time, integer rounding of prices/demand, and the real tick-by-tick
  ramp-up (stock arrives at tick 2). Assumes equal ratings among rivals.
* Absolute `Q` is large compared with 100k starting cash, so cash, not value, is usually the binding
  constraint; rankings and `win_price` matter more than the absolute value.
* Rival cash must be passed in (`GET /leaderboard` balances); `python3 -m store_quality --server ...` does this.
