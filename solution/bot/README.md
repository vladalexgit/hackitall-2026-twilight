# Spice Rush bot

Plays a whole game on its own: lobby, auction, pricing, contracts. Python 3.9+,
standard library only.

```sh
python bot.py --server http://HOST:8080 --api-key YOUR_KEY
python bot.py --server http://HOST:8080 --api-key YOUR_KEY --ticks 500   # if the game length is announced
```

Start it before the auction (it must be connected in the lobby). It keeps
running after a game ends and plays the next one, so it can stay connected for
all three rounds. `--once` makes it exit when the game finishes, `--log-dir`
writes one JSON line per outpost per tick for analysis, and
`--set NAME=VALUE` overrides a strategy parameter (listed at the top of
`bot.py`).

It hardcodes nothing about the map: outposts, tribes, drills and auction
settings are read from the server. The game length is not published to
players, so the bot asks for an absurdly long contract (rejected at no cost;
the error names the longest allowed) and assumes the game is ten times that.
Pass `--ticks` when the organizers announce the real length.

## How it plays

**Auction**
- Values each outpost by the profit per tick it should make: the customers of
  its tribes, shared with the other outposts expected to be owned there, sold
  at the best price, limited by shelf size.
- Estimates a fair price for it: its share of the value still on offer,
  applied to the cash the houses that can still buy have left. It bids up to
  a little above that, never touching the cash set aside for first contracts.
- Bids in the last 1.4 seconds of a round, with a final raise near the end.
- Outposts well below what is still to come are only bought cheap.
- With no outpost and few rounds left it bids everything it can spend, and on
  the very last chance goes all-in: ending with no outpost means DNQ.

**Pricing**
- Rating decides the share of customers, and it falls every tick an outpost is
  dearer than its tribe's average price. Rivals' prices are hidden, so the bot
  reads its own rating changes to tell which side of the average it is on,
  discounts until it is slightly below, and raises the price again once the
  rating reaches the ceiling. It stops discounting when drills are nearly
  sold out, and never prices below what the drills could supply if everyone
  sold that cheap.
- A discount pays back through customers on later ticks, so the lowest
  discount still worth it rises as the game runs out and reaches the
  profit-maximising price on the last tick.
- It measures the price at which nobody buys from its own sales (a straight
  line through units sold per customer against price) and uses it in place of
  the server default when the two clearly differ.
- Each tick it knows what stock will be on the shelf, and raises the price
  until that stock covers everyone willing to buy. Nobody is turned away, so
  the rating never drops for stockouts. With an empty shelf it prices above
  what anyone will pay: no willing customers means no penalty.

**Supply**
- Orders the expected demand, spread at random over the cheapest drills that
  can jointly take everyone ordering at once, and leaves nearly full drills
  alone (a contract stuck in a queue costs 20% to cancel).
- Keeps about one tick of demand in stock.
- A contract of N ticks delivers N-1 times, so long ones are cheaper per unit
  but need cash. Each time, it picks the quantity and length that add the most
  profit per tick for the cash available; contracts get longer as cash grows.
- Renews before contracts end, never signs past the end of the game, cancels
  a contract that sits in a full drill's queue too long and retries with a
  higher offer.
- Learns the real demand per customer from its own sales.

Options that were tried and are off by default, with the reason, are listed
in `../docs/ONBOARDING.md` section 10 (`heat_following`, `price_tracking`,
`min_order_share`).

## Testing

`arena.py` runs full games on a local test server and prints the standings:

```sh
python arena.py --map "T Forty A" --teams 20 --ours 20 --ticks 120
python arena.py --teams 20 --ours 20 --variant price_bias=1.0 --variant price_bias=0.8
python arena.py --teams 20 --ours 10 --opponents all-in,sniper,deep-discounter,high-price,hoarder
python arena.py --games 3 --maps "T Forty A,T Forty Uneven,T Forty Ten Drills" --teams 20 --ours 20 --seed 1
```

It creates the houses it needs and cancels any running game, so use a server
nobody else is playing on (default `http://localhost:8081`). Load the test
maps first with `python ../maps/maps.py upload --server http://localhost:8081`.
`--variant` gives our bots different parameters in the same game, to compare
them. `--opponents` fills the other houses with the test opponents from
`opponents.py`. `--games` plays several games in a row with the same bot
processes, as on competition day, and prints averages per kind of bot.
The server does not allow ticks shorter than 500 ms.

| Opponent | What it does differently |
|---|---|
| `all-in` | Spends its cash on the first decent outposts, bidding the full amount at once. |
| `sniper` | Silent until the last half second of a round, then one bid at its full limit. |
| `deep-discounter` | Sells a little above cost all game. |
| `high-price` | Sells above the profit-maximising price all game. |
| `hoarder` | Buys up the cheapest drill's free capacity with long contracts, needed or not. |

`python bot.py ... --persona NAME` runs one of them by hand.

`viewlog.py` makes one HTML page of charts from the `--log-dir` files:

```sh
python viewlog.py logs                 # writes logs/report.html
python viewlog.py logs --house "Arena 03"
```

For anything that does not depend on auction timing, the simulator is far
quicker: see `../sim/README.md` and `../rl/search.py --candidate`.

## Not done yet

- Opponents: tested against copies of itself, the reference bot and our own
  five test opponents only.
- Supply-limited maps with a wide spread of drill prices still cause too many
  queued contracts.
- The rating scales are assumed to be the server defaults.
