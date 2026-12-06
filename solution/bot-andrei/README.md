# Spice Rush — Autonomous House Bot (`solution/`)

An autonomous, game-theoretically optimized trading bot for **The Spice Rush** hackathon challenge, implemented in pure Python (3.10+, standard library only, zero external dependencies).

---

## Quick Start

### 1. Build the binary

No build step is needed — it is plain Python:

```bash
cd solution
python3 -m spicerush --help
```

### 2. Run against a local or competition server

Start the bot while the server is in **LOBBY** (before the auction starts):

```bash
python3 -m spicerush \
  --server http://localhost:8080 \
  --api-key alpha-key-0000000100000000000000
```

Or configure via environment variables:

```bash
export SPICERUSH_SERVER="https://YOUR_COMPETITION_SERVER"
export SPICERUSH_API_KEY="YOUR_TEAM_API_KEY"
python3 -m spicerush --keep-alive
```

Pass `--keep-alive` on competition day if you want one running process to automatically reset local state and play consecutive rounds (`LOBBY → AUCTION → PLAYING → FINISHED → LOBBY`) without restarting.

### 3. Run unit tests

```bash
cd solution
python3 -m unittest discover -s tests -t . -v
```

### 4. Run an automated 8-bot local match

With `game-server` running locally (`local` profile on `http://127.0.0.1:8080`):

```bash
python3 scripts/run_local_match.py --ticks 50 --tick-ms 500 --auction-sec 1
python3 scripts/run_local_match.py --ticks 100 --tick-ms 500 --auction-sec 2
```

---

## CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--server` | `http://localhost:8080` | Game server base URL (env: `SPICERUSH_SERVER`) |
| `--api-key` | *(required)* | Team API key (env: `SPICERUSH_API_KEY`) |
| `--display-name` | `""` | Optional custom house display name set during `LOBBY` |
| `--playing-ticks` | `0` *(auto)* | Exact `playingTicks` if announced; `0` auto-infers from server contract cap |
| `--expected-ticks` | `50` | Expected `playingTicks` used for auction valuation when `--playing-ticks` is `0` |
| `--max-duration-fraction` | `0.1` | Configured `maxContractDurationFraction` |
| `--cancel-penalty` | `20` | Cancellation penalty percent (also auto-inferred live from leaderboard score) |
| `--demand-per-customer` | `1.5` | Units demanded per customer per tick (adaptively refined online) |
| `--elasticity-k` | `3.0` | Reservation price multiplier $k$ ($P_{\text{res}} = k \cdot \bar{c}_{\text{wholesale}}$) |
| `--fulfillment-target` | `0.8` | Neutral fulfillment ratio for store rating updates |
| `--fulfillment-reward` | `0.02` | Rating reward scale above fulfillment target |
| `--stockout-penalty` | `0.05` | Rating penalty scale below fulfillment target |
| `--rating-delta-scale` | `0.05` | Zone price-comparison rating scale |
| `--keep-alive` | `false` | Stay alive across `FINISHED → LOBBY` resets across tournament rounds |
| `--log-level` | `info` | `debug`, `info`, `warn`, or `error` |

---

## Core Strategy & Architecture

### 1. Map-Agnostic Store Valuation & Auction Engine (`spicerush/valuation.py`)
- **Zero hardcoding:** Dynamically loads `zones`, `stores`, `shelfCapacity` (`GET /stores/{id}`), `suppliers`, and `auctionSettings` on connect and whenever `mapId` or `gameName` changes.
- **Net-Worth-Aware Valuation:** Store purchase prices have **zero resale value** in final net worth. Every store $s$ is valued by simulating expected customer share across all zones $z \in Z(s)$ (accounting for multi-zone hubs, shelf caps, global drill capacity, self-cannibalization penalties if we already own a store in that zone, and emerging monopolies when earlier rounds close with `NO_BIDS`/`NO_WINNER`).
- **Option Value & Empirical Clearing Calibration:** Tracks actual winning bids of closed rounds in real time to estimate the market clearing ratio $\text{bid}/\Pi(s)$, avoiding early overbidding when un-auctioned high-value stores remain while enforcing a strict **Working Capital Floor** so post-auction supply contracts are never cash-starved.
- **Anti-DNQ Guarantee:** Because tournament standings sort `unclassified > DNQ > DNS > DSQ` before total score, if the bot approaches the final auction rounds with `0` stores, it escalates willingness-to-pay up to full spendable capital to guarantee qualification.
- **`SEQUENTIAL` auctions only** (one store offered at a time; `ZONE_PARALLEL` is not supported): never bids on a round it already leads, pivots immediately when outbid, respects `bidCooldownMs` strictly without wasting tokens inside the final `160ms` expiry hazard window, and shifts from small increments early to decisive jumps on the final cooldown step.

### 2. Tick-0 Fast-Start & Stockout Shield (`spicerush/coordinator.py`, `spicerush/pricing.py`)
- **Tick-0 Supply Advantage:** When the final auction round closes, the server transitions `AUCTION → PLAYING` at `tick = 0` *without* broadcasting a `tick` SSE event until `Tick 1` finishes. By syncing `/game/state` immediately on auction close, `spicerush` submits contracts at **`tick = 0`**, activating on `Tick 1` and selling on **`Tick 2`** — a full tick earlier than bots waiting for `TickEvent`.
- **Stockout Shield Pricing:** In `SimulationEngine`, stockout penalties apply against *willing* demand (`willingDemand == 0` yields `0.000` penalty). Whenever a store's shelf stock for the upcoming shopping step will be `0` (such as on `Tick 1` before any delivery can arrive), the bot sets a shield price above $P_{\text{res}}$, avoiding the `-0.04` rating drop suffered by rivals, then switches to optimal retail pricing right before `Tick 2` deliveries arrive.

### 3. Exact Integer Shopping Simulator & Hidden Rival Price Inversion (`spicerush/pricing.py`, `spicerush/state.py`)
- Evaluates every integer price $p \in [1, \lceil P_{\text{res}} \rceil - 1]$ using the **exact** `Math.round` customer split, price-elasticity curve, and largest-remainder multi-zone stock allocation of `SimulationEngine.java`.
- **Hidden Rival Price Inference:** Even when `publicStoreVisibility` is disabled, after each tick $t$ the bot subtracts its exact `fulfillmentAdjustment` from the observed rating delta $r(t) - r(t-1)$ to isolate `priceAdjustment`, inverting the sales-weighted zone average formula to track rival prices per zone via EMA.
- Optimizes total expected Net Worth: immediate cash margin + future compounding value of $\Delta r(p)$ + Step-2 shelf-overflow avoidance + end-game shelf liquidation toward `MinSupplierPrice` on the final ticks.

### 4. Forward Supply Pipeline & Contract Refund Arbitrage (`spicerush/supply.py`)
- **Exact Runtime Cap Calibration:** Discovers `ConfirmedMaxDurationTicks` side-effect-free on `tick = 0` and infers `contractCancelPenaltyPercent` directly from live leaderboard score breakdowns.
- **Step-2 Before Step-5 Awareness:** Sizes orders so `postShoppingStock(t) + deliveries(t+1) <= shelfCapacity`, preventing pre-shopping delivery discards.
- **Doomed `QUEUED` Rescue:** Cancels any `QUEUED` contract before `endTick` expiry wipes out 100% of prepaid cash, recovering `80%` immediately and re-routing to open drills.
- **`EndTick - 1` Refund Arbitrage & Non-Expiring Late-Game Sizing:** Because queue time consumes 1+ ticks of `endTick` while cancellation refunds measure elapsed time from `startTick`, letting a 5-tick contract expire pays `1.60×` wholesale on its final delivery vs `1.133×` wholesale via overlapped `EndTick - 2` replacement + `EndTick - 1` cancellation. Near game end, contracts are sized to `dur = (playingTicks - t) + 1` (`endTick = playingTicks + 1`) so they deliver through the final tick without expiring, preserving remaining refund value in final Net Worth.

---

## Project Layout

```text
solution/
├── spicerush/
│   ├── __main__.py     # `python -m spicerush`
│   ├── cli.py          # CLI / env flags, bootstrap & graceful shutdown
│   ├── models.py       # REST & SSE data structures (strict integers)
│   ├── client.py       # HTTP client, cooldown & 429 handling
│   ├── sse.py          # SSE stream reader + heartbeat watchdog
│   ├── state.py        # Thread-safe world model & rival price inversion
│   ├── config.py       # Game physics parameters & refund math
│   ├── valuation.py    # Map-agnostic store valuation & auction bidder
│   ├── pricing.py      # Integer shopping simulator & dynamic price optimizer
│   ├── supply.py       # Forward pipeline & contract refund arbitrage
│   └── coordinator.py  # Event-coalesced phase state machine
├── tests/test_engine.py        # Unit tests verifying server formula parity
└── scripts/run_local_match.py  # Automated multi-bot match benchmark runner
```
