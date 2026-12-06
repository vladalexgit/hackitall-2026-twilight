# Spice Rush bot: Monopoly Pricer

A copy of `../bot-diana` that plays one strategy differently: it tries to be the
only seller its customers have, and charges them the monopoly price. Python 3.9+,
standard library only.

```bash
python3 bot.py --server https://<server> --api-key <TEAM_KEY> --playing-ticks <N>
```

All options, the restart behaviour and the multi-game loop are bot-diana's; see
`../bot-diana/README.md`. One process per team key.

## The strategy

**Pricing.** Every outpost is priced as if no rival sold to its tribes. With
enough stock that is the whole price nearest `(R + cost) / 2`, where `R` is the
reservation price (`k` times the average drill price) and `cost` is what a unit
costs the outpost. With less stock the price rises until the shelf covers
everyone willing to buy, so there is never a stockout penalty. The bot never
discounts to win rating from a rival: bot-diana's price search includes the
rating gained or lost against the tribe's average price, and here that term is
left out. Rivals' prices are still estimated and logged (`Po=`), not used.

**Auction.** That price is only safe where there is nobody to compare against,
so the bot pays more for customers no rival can reach:

- A tribe served by one owned outpost sends it every customer whatever its
  rating, and the price part of the rating is zero there (the server compares
  prices only when two or more outposts sell to a tribe).
- An outpost's value is bot-diana's, with the customers of each tribe counted
  25% higher (`PREMIUM = 0.25` in `spice/auction.py`) in proportion to the
  chance that no rival outpost ends up selling to that tribe. The 25% is our
  choice, not something measured. An outpost in a tribe that will certainly
  be shared is valued exactly as bot-diana values it.
- That chance is updated after every round from what really happened: an
  outpost a rival bought is a certain rival, one that closed without a winner
  is none, and the bot's own outposts split customers without being price
  rivals. So once it holds one of a tribe's two outposts it bids the premium
  for the other, to close the tribe. Outposts not yet auctioned count with the
  share of outposts the houses can still buy, as in bot-diana.

Everything else is bot-diana unchanged: bid timing, the limit `W`, the DNQ
protection, supply contracts and the early-cancel refund, learning of the
demand parameters, recovery.

## Where it is weak

- In a tribe it shares with a discounter its rating falls steadily, and its
  share of customers with it. The auction side steers it away from that
  situation; it cannot always.
- When every outpost finds a buyer (20 houses, 40 outposts, two each), few
  tribes end up with one seller and the premium rarely applies. The strategy
  has most to gain where outposts stay unsold or tribes have one outpost.

## What changed against bot-diana

| File | Change |
|---|---|
| `spice/auction.py` | `prepare()` values outposts with the new `monopoly_tick_profit()`; `rival_presence()`; constant `PREMIUM`. |
| `spice/trader.py` | `decide()` passes no rival price to the price search (`po = None`); the log shows the estimate instead. |
| `bot.py` | Description only. |

`diff -ru ../bot-diana .` shows it exactly.

## Test

`../bot/arena.py --external` runs it against the other bots on a local test
server (never one people are playing on: it cancels the running game):

```bash
cd ../bot
python3 arena.py --server http://localhost:8081 --map "T Forty A" --teams 20 --ours 10 --ticks 120 --tell-ticks \
    --external "monopoly:10:python3 ../bot-monopoly-pricer/bot.py --server {server} --api-key {key} --playing-ticks {ticks}"
```
