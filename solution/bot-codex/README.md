# SpiceRush competition bot

This Python player uses the public team API and the authenticated event stream. It discovers the map, suppliers, prices and auction rules at runtime.

## Run

Install Python 3.10 or later. No third-party packages are required. From the repository root, run these PowerShell commands before the auction starts.

```powershell
cd solution
$env:SPICERUSH_API_KEY = 'your-team-key'
python bot.py --server http://localhost:8080
```

The defaults match the local 50-tick practice game. For a hosted game, supply the organizer's settings. For example, a 200-tick game with the standard economic settings uses this command.

```powershell
python bot.py --server https://your-game-host --ticks 200 --contract-fraction 0.1 --elasticity 3 --demand 1.5
```

| Flag | Game setting | Default |
| --- | --- | --- |
| `--ticks` | Number of playing ticks | `$SPICERUSH_TICKS`, else 500 |
| `--contract-fraction` | Maximum contract duration as a fraction of game length | 0.1 |
| `--elasticity` | Reservation price multiplier | 3 |
| `--demand` | Maximum units demanded per customer | 1.5 |

The server omits these four values from the public game state. In particular, a wrong tick count can cause premature shutdown of purchasing or rejected contracts. The bot exits after the final leaderboard arrives. Use one process per team key.

## Strategy

- Bids rise by the smallest legal increment. The bot reserves operating cash and accounts for its leading bids across concurrent rounds. It values locations using the populations and competition in their zones, and can pass on a second store when several stronger locations remain.
- The pricing model uses the server's per-zone customer and demand rounding. It estimates units sold at each candidate price, subject to shelf space and incoming supply, and maximizes projected margin. On the final selling tick it uses the cheapest supplier's price as the value of leftover stock.
- A five-tick contract bought after tick 10 can activate on tick 11 and deliver on ticks 12 through 15. The buyer pays for five ticks and receives at most four deliveries. The bot accounts for this cost, looks two ticks ahead to renew, and limits orders by available supplier capacity, working capital and forecast sales.
- In the standard price range it checks every legal price below the reservation price. For maps with a reservation price above 1,001 it samples prices around the continuous optimum and the price that clears the shelf. Auction valuations assume partial competition from currently vacant locations. Future rival bids, ratings and simultaneous supplier orders remain uncertain.

## Verify

```powershell
python -m unittest -v
python -m py_compile bot.py
```

The tests cover per-zone customer allocation, inventory limits and integer-price optimization. For a live match, run the server with its local profile, connect this bot and the reference player with distinct team keys, then start the game. With 50 playing ticks pass `--contract-dur 5` to the reference bot so its contracts fit the server's duration limit.

### Recorded Go-version local matches

On upstream revision `1144c9b`, both games used the Default map, 100,000 starting cash, 50 playing ticks at 500 ms and two-second auction rounds. The opponent was the repository's Go reference player with `--contract-dur 5 --contract-qty 50 --price-margin 1.9`.

| Auction | Solution score | Reference score | Outcome |
| --- | ---: | ---: | --- |
| Sequential | 871,041 | 100,000 | The solution outbid the reference, which finished DNQ. |
| Zone-parallel | 662,200 | 137,749 | The reference had the opening batch to itself. Both teams won stores and traded. |

These scores were obtained by the original Go implementation before conversion to Python. They are from individual matches. Auction order, opponent behavior and organizer settings affect future results.


### Python validation

The Python conversion passed five unit tests and syntax compilation. In a live 50-tick zone-parallel game on the Default map, it finished first with 432,587 points against the reference player's 136,124. Both teams owned stores and traded. The match used the same reference flags and economic settings described above.
