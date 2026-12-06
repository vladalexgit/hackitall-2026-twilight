# bot-quality

`solution/bot` with a different **auction**. Trading (pricing, supply, contracts) is inherited **unchanged**
from `../bot/bot.py`; the auction uses the shared model in `../store_quality/`.

```bash
python3 run.py --server http://HOST:8080 --api-key KEY --ticks 50      # same options as ../bot/bot.py
python3 -m unittest discover -s tests -t .
```

Pass `--ticks` when the organizers announce the game length; otherwise the auction assumes `assumed_ticks`
(500) and values stores too high (cash, not value, is then the limit anyway).

## What it changes (`quality_bot.py`, class `QualityBot(Bot)`)

| Part | Behaviour |
|---|---|
| `bid_limit` | `store_quality` assesses the outpost: tribe sizes, neighbours (random ones averaged exactly), intersections, shelf, our other outposts, rivals' cash. Limit = `min(model max bid, richest rival's cash + 1)`. |
| must-win | No outpost and few rounds left (`panic_rounds`, or rounds ≤ houses with none): the parent's rules (all-in) are used unchanged. |
| bid shape | Early shot: 25% of the limit. Last shot: 2.2 x the visible price, capped at the limit; if the richest rival's cash + 1 is affordable, bid exactly that (nobody can top it). |
| learning | Prices paid in closed rounds update `rho` (share of value rivals pay). |
| fallback | If the tribe links are unknown or the model errors, the parent's `bid_limit` is used. |

Extra parameters (`--set q_theta=0.5`): `q_theta` 0.6, `q_gamma` 0.85, `q_rho` 0.5, `q_risk` 0.25,
`q_final_raise` 2.2, `q_working_share` 0.06 - guesses, not tuned.

## Status - experimental, does NOT beat `../bot` in the simulator

Offline simulator (`../sim/harness.py`, `forty-20x2`, 24 houses, 100 ticks, half `bot`, half `quality`):
mean score about 333k for `bot` against 223-238k for `quality` (4 games x 3 settings of `q_reserve`).
In a six-way field (`bot`, Diana, quality, all-in, sniper, deep-discounter) the order was
`bot` 353k > deep-discounter 345k > all-in 308k > sniper 306k > Diana 266k > quality 190k
(that run was before the fixes below). Fixes made after it: price = share of the money in the room
(not a share of value), waiting is only worth something if rivals cannot absorb every store.

Known problems: the model underprices the best outposts (rivals paid about 1.6x its fair price late in
the game), and when many houses run this same model they all bid everything on the same top stores.
The simulator's auction is a model (each house states a maximum), so this says nothing about real
bid timing. Not played on a live server. Use `../bot` for competition unless this is improved and re-tested.

```bash
cd ../sim
python3 harness.py --teams 24 --ticks 100 --games 4 --variant "" --variant "bot=quality"
```

Requires `../bot` and `../store_quality` next to this folder.
