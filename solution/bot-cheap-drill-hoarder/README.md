# Spice Rush bot: Cheap-Drill Hoarder

A copy of `../bot-diana` that plays the supply side differently: it takes
capacity on the cheapest drills from the first tick, with the longest contracts
it can pay for, and keeps renewing it. Python 3.9+, standard library only.

```bash
python3 bot.py --server https://<server> --api-key <TEAM_KEY> --playing-ticks <N>
```

All other options, the restart behaviour and the multi-game loop are
bot-diana's; see `../bot-diana/README.md`. One process per team key.

| Option | Default | Meaning |
|---|---|---|
| `--cheap-spread` | 1 | Drills priced within this much of the cheapest one are hoard drills too. |
| `--hoard-extra` | 0.10 | Capacity held beyond planned sales, as a fraction of them. |
| `--pref-duration` | 0 | Longest hoard contract in ticks; 0 means the server's cap (10% of the game). |

## The strategy

Capacity held by an ACTIVE contract cannot be taken by anyone, whatever they
offer. So the bot holds the cheap capacity it needs and does not let go of it.

- **Hoard drills.** The cheapest drill and any within `--cheap-spread` of it.
- **Long from the first tick.** No 5-tick pilot: the opening order goes to the
  hoard drills at 2 above list (activation goes by offered price and every
  house signs at once), for as many ticks as 85% of the cash pays for.
  Contracts get longer as cash grows, up to the server's cap. A long contract
  is also cheaper per unit: `(d - 1.6) / (d - 2)` of the offer, 1.13 at 5
  ticks, 1.01 at 30.
- **A flow, not a stock level.** bot-diana orders when the shelf is short. The
  hoarder keeps a number of units per tick under contract (planned sales plus
  `--hoard-extra`) and renews it whatever is on the shelf, so a full shelf
  never makes it give capacity back. The price search sells the stock down.
- **Limited to what it can sell.** It does not buy capacity to deny it to
  others: the test opponent that did (`../bot/opponents.py`, `hoarder`) scored
  0.17 of the field average.
- **Handover.** When a contract is about to end and no hoard drill has plenty
  of room, the replacement is signed on the same drill in the same moment the
  old contract is cancelled, at 1 above list. Capacity the bot releases itself
  is the only capacity other houses do not see as free. It costs one tick
  without a delivery, so it is done only when stock covers that tick; the
  extra 10% of flow builds that stock.
- **No races with long contracts.** Free capacity that is nearly gone is
  visible to every house at once. An order for it is short (8 ticks), split in
  three (a contract must fit whole, so a big one loses everything where small
  ones lose a part) and placed where bot-diana would place it. On a hoard
  drill it turns long at its next handover.
- **A lost race is waited out.** A long contract left in the queue keeps its
  full cancellation value while it waits, and once it activates the refund
  counts from the activation tick, so waiting costs 20% of the ticks waited
  while cancelling costs 20% of everything. It stays as a claim on the drill
  if the cash left can pay for other supply.
- **Contested drills.** A drill where any contract of the bot failed to
  activate gets no long contract and no handover for the next 16 ticks.
- **Dearer drills are bridges.** Anything bought elsewhere is short, so the
  next order can move to a hoard drill when capacity frees up.
- **Little cash.** It buys fewer units instead of contracts under 5 ticks.
- **Auction.** As bot-diana, but it keeps cash for 5 ticks of supply per
  outpost (bot-diana: 3.3), at most 18% of the starting cash each.

Pricing, learning, the early-cancel refund and recovery are bot-diana
unchanged.

## Where it is weak

- Several hoarders in one game take each other's capacity. Each one notices
  after a lost contract and plays that drill short for a while, like
  bot-diana.
- In a crowded game contracts that find the drill full are common for every
  bot (bot-diana lost 12,000 to 21,000 per bot over two 120-tick games to the
  20% penalty). The hoarder's contracts are larger, so each one costs more.
- The opening contracts are long before demand has been observed. If the
  outposts sell less than modelled, part of the order is cancelled at the 20%
  penalty; it is split in three so that this can be one third.
- Where the drill prices are close, holding the cheapest one is worth little.

## What changed against bot-diana

| File | Change |
|---|---|
| `spice/trader.py` | Supply: `decide()` step 3 (flow, handover), queued contracts, `allocate_supply()`, `place_orders()` (durations, cash rule), helpers under "hoard". |
| `spice/auction.py` | `working_capital()` and its two constants. |
| `bot.py` | `--cheap-spread`, `--hoard-extra`; `--pref-duration` now defaults to the cap. |

`diff -ru ../bot-diana .` shows it exactly.

## Test

`../bot/arena.py --external` runs it against the other bots on a local test
server (never one people are playing on: it cancels the running game):

```bash
cd ../bot
python3 arena.py --server http://localhost:8081 --map "T Forty A" --teams 20 --ours 10 --ticks 120 --tell-ticks \
    --external "hoarder:10:python3 ../bot-cheap-drill-hoarder/bot.py --server {server} --api-key {key} --playing-ticks {ticks}"
```
