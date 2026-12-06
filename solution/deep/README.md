# Deep-learning agent (experimental)

A neural network that makes all trading decisions for a house, trained the
AlphaStar / OpenAI Five way: first by imitating the rule-based bot, then by PPO
self-play against a league of its own past versions and rule-based bots.
Bidding in the auction is still done by the rule bot. It runs only in the
simulator so far; there is no adapter for the real server yet.

| File | What it is |
|---|---|
| `env.py` | The game as a learning environment: observations, the six choices per outpost per tick, rewards, the game loop. |
| `model.py` | The network (1.16 million parameters). |
| `fastsim.py` | A faster variant of `../sim/engine.py`, checked against it. |
| `bc.py` | Imitation learning from recorded rule-bot games. |
| `train.py` | PPO self-play with a league. |
| `selfplay.py` | The games the workers play: recording, training, evaluation. |
| `evaluate.py` | The yardstick shared with `../rl`: 3 houses for the network, 3 for the rule bot, the rest league. |
| `models/night1_best.pt` | The best network of the first training night. |

```sh
python3 -m venv .venv && .venv/bin/pip install torch numpy      # a CUDA build of PyTorch for GPU training
.venv/bin/python evaluate.py --ckpt models/night1_best.pt --games 220 --first-seed 3000000
DEEP_BASE=default .venv/bin/python evaluate.py --ckpt models/night1_best.pt --games 220 --first-seed 3000000
.venv/bin/python train.py --init models/night1_best.pt --hours 3
```

`DEEP_BASE=default` uses the bot's current defaults for the rule bot and for the
network's bidding; without it, the raw search output `../rl/tuned_params.json`.

## Results so far (simulator only)

`models/night1_best.pt` on 220 games it was not trained or selected on, score
relative to the field average:

| Opponent rule bot | Network | Rule bot | Network ahead in |
|---|---|---|---|
| Raw search output | 1.152 | 1.080 | 140 of 220 |
| Current bot defaults | 1.183 | 1.012 | 157 of 220 |
| Current defaults, imitation-only network | 1.151 | 1.023 | 153 of 220 |

Most of the lead comes from imitation; self-play added about 4 points. Part of
the lead over the current defaults is the drill-crowding effect described in
`../rl/README.md`: the network copied the bot that ignores how busy a drill is.
Nothing here has been tested on the real server.
