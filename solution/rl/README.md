# Learning-based bot

| Stage | What is learned | Status |
|---|---|---|
| 1. Parameter search | The hand-written bot's numbers (bid aggression, cash reserve, discount floor...) | `search.py`. Works: its result is now the bot's default, with two values kept at their old setting (see below). |
| 2. Learned pricing | A small policy that sets each outpost's discount every tick | `train_pricing.py` (PPO): a tie with the hand-written rule. `train_pricing_offpolicy.py` (TD3): failed. Not used by default. |
| 3. Learned bidding | The bid limit per outpost | not started |

Everything runs in the offline simulator (`../sim`), which reproduces the
server's trading rules exactly and plays a 20-house, 500-tick game in about 4
seconds per core.

## Stage 1: parameter search

```sh
python search.py                                    # search, write tuned_params.json, then compare with defaults
python search.py --compare tuned_params.json --games 400
python ../bot/bot.py --server http://HOST:8080 --api-key KEY --params ../rl/tuned_params.json
```

Cross-entropy search over 14 of the bot's parameters. Each candidate plays
simulated games against a league of opponents on the 40-outpost maps, with the
number of houses (17-20), game length (450-550 ticks: within 10% of the expected 500, see `tick_range` in sim/harness.py), demand setting and
whether the length is announced all randomised. Its result in a game is its
score divided by the field's average; ending with no outpost counts as zero.

To check one change, play it side by side with the defaults in the same games:

```sh
python search.py --games 300 --candidate "" --candidate endgame_plan=0
python search.py --games 200 --elasticity 2.4 --candidate learn_reservation=0 --candidate ""
```

The first candidate is the baseline; the others are reported as a difference
with its standard error. A difference under two standard errors is noise.

**Limits**
- The league is our own bot with different parameters (full-price, deep
  discounter, hard bidder, timid bidder, hoarder...) plus the five test
  opponents of `../bot/opponents.py`. The current defaults were tuned before
  those five were added. Tuned values are best
  against that league, not necessarily against other teams.
- The simulator's auction is a simplified model (highest stated limit wins),
  so the auction parameters it finds must be confirmed on the real server
  with `../bot/arena.py`.

## Results so far

**Parameter search.** On the real server, in three 300-tick games with five bots
per variant, the tuned set scored 17-32% above the old defaults every time. The
tuned values work as a set: with the old auction settings put back, the bot did
worse than the old defaults.

**Two tuned values are not used: `drill_headroom` and `crowd_factor`.** The
search set both close to "ignore how busy a drill is". That wins while most
rivals are careful, but a field made only of such bots collapses in the
simulator (average 119,000 over 150 ticks against 375,000-436,000 with the
careful settings): everyone orders from the same drill, contracts queue, and
cancelling costs 20%. In mixed fields the two settings score about the same. The
bot's defaults therefore keep the careful values (0.06 and 6).
`tuned_params.json` is the raw search output and still holds the risky ones.

**Learned pricing (PPO).** `pricing_policy.json` tied with the rule on 400
simulator games it was not selected on (1.250 against 1.228 of the field
average, ahead in 201) and was below it in two of three real-server games. Load
it with `bot.py --policy ../rl/pricing_policy.json` to experiment. Two lessons:
the reward must count prepaid supply at full cost (the score's 80% makes every
purchase look like a loss), and with several houses sharing the policy it
drifts into undercutting itself.

**Learned pricing (TD3).** Went to the highest price level and stayed there.
