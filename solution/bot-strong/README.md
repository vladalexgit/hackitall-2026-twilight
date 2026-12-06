# bot-strong

`../bot` trading (inherited unchanged) with a merged **auction**: `strong_bot.py`, class `StrongBot`
(a `Bot` via `QualityBot`, only auction methods overridden). Needs `../bot`, `../store_quality`, `../bot-quality`.

```bash
python3 run.py --server http://HOST:8080 --api-key KEY --ticks 500 [--set s_cap_top=1.3]   # same options as ../bot/bot.py
cd ../sim && python3 harness.py --teams 20 --ticks 150 --games 4 --variant "" --variant bot=strong
```

## What is merged from whom

| Part | Source | Behaviour |
|---|---|---|
| Value | Andrei, `store_quality` | lifetime profit of each outpost, marginal to the ones we own (`marginal_q`), and the fair (cash-share) price |
| Price level | Andrei + Diana | paid / fair learned from closed rounds, separately for above- and below-median outposts (priors `s_rho`, `s_rho_top`) |
| Selection | Diana (improved) | compare with the MEDIAN contested outpost still to come; below `s_pick` x median only a bargain bid (`s_bargain`, 0 = refuse); the bar falls as rounds per free slot run out |
| Portfolio | new | two slots free: keep `s_win` x the predicted price of a typical partner (share of cash between `s_first_min` and `s_first_max`); one slot: all cash above the parent's reserve (`reserve_ticks`); top outposts (`s_top`) may be bid to `s_cap_top` x the going price, others `s_cap`; late rounds open up to `s_late_cap` x predicted, or the whole budget if outposts are scarce |
| Anti-crowding | new | top level > `s_crowd` x low level: no escalation on top outposts, bar drops to `s_crowd_pick`, cap for the others raised by `s_crowd_boost` |
| Safety, timing | parent / QualityBot | must-win rules and richest-rival cap are the parent's; bid timing is `QualityBot.auction_step` (late, two shots, lock bid); parent's `bid_limit` on any error or unknown map links (logged once) |

Parameters and defaults: see `STRONG_PARAMS` in `strong_bot.py` (`--set s_x=...`, simulator variant `bot=strong,s_x=...`).

## Validation

Simulator only (`../sim/harness.py`, sealed-bid auction model, 20 houses, 150 ticks, 4-way field with the default bot,
quality and diana-improved). Defaults were tuned on a handful of 4-game runs, which are noisy (about +-30k on a mean).
NOT played on a live server; bid timing, crowding detection and the price-level priors are not validated.
