# Offline simulator

The server's trading rules as a plain Python library, so a game that takes
minutes on the server (it cannot tick faster than 500 ms) runs in seconds: a
20-house, 500-tick game takes about 4 seconds on one core.

| File | What it is |
|---|---|
| `engine.py` | The rules: deliveries, drill queues, contract expiry, shopping, ratings, cancelling, net worth. A port of the server's `SimulationEngine.java`, `ContractService.java` and `ScoringService.java`. |
| `harness.py` | Plays whole games with our real bot code as the players. |
| `validate.py` | Checks the engine against the real server. |
| `test_rules.py` | Unit tests: the rules as numbers (demand, ratings, contracts, score) and the bot's own arithmetic. `python test_rules.py`. |
| `worlds/default.json` | The Default map, exported from the server. The synthetic maps are loaded from `solution/maps`. |

```sh
python harness.py --map list                                   # available maps
python harness.py --map forty-20x2 --teams 20 --ticks 500
python harness.py --teams 20 --games 10 --variant price_bias=0.6,adaptive_pricing=0 --variant price_bias=0.9,adaptive_pricing=0
python harness.py --teams 20 --variant "" --variant persona=all-in --variant persona=hoarder   # test opponents
python harness.py --elasticity 2.4 --dpc 1.66                  # non-default demand settings
python harness.py --log-dir logs && python ../bot/viewlog.py logs   # charts of what each bot did
```

To compare settings properly (same games, many of them, with the spread of
the difference) use `../rl/search.py --candidate`.

## How far to trust it

**Trading: exact.** `validate.py` plays a scripted game on the real server
(random prices, contracts and cancellations every tick) and applies the same
actions to the engine. On the Default map (478 actions, 128 contracts) and on a
map with outposts serving up to five tribes (809 actions, 199 contracts), every
rating, stock level, balance, revenue, score, drill usage and contract state
matched on every tick. Re-run it whenever the organizers change the server:

```sh
python validate.py --server http://localhost:8081 --map Default
```

It cancels any running game, so use a test server. If it reports "INVALID RUN",
actions crossed a tick boundary; use a longer `--tick-ms`.

**Auction: a model.** The real auction is a timed ascending auction. Here each
house states the most it would pay, the highest wins, and pays a price between
the runner-up's limit and its own (`--overpay`). Bid timing, sniping and
bluffing are not captured, so auction tactics must still be tested on the
server (`solution/bot/arena.py`).

**Timing: ideal.** Every action lands before the next tick. On the server a
slow bot can miss a tick.

**Opponents: only what we write.** The players are our bot with different
parameters, or the test opponents in `../bot/opponents.py`. Results say how settings fare against each other, not against
other teams.
