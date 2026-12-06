"""A learned pricing policy: a small neural network that replaces the bot's discount rule.

Pure Python, so the bot needs nothing installed to use it. The network is trained
in the simulator by solution/rl/train_pricing.py, which writes the weights file.

Every tick, for every outpost, the bot hands the network a few numbers describing
the outpost (FEATURES) and gets back how far to move the discount level.
"""

import json
import math

FEATURES = [
    "level",        # current discount level (1.0 = profit-maximising price, lower = cheaper)
    "rating",       # rating / 5
    "change",       # rating change last tick, x20
    "effect",       # smoothed part of the rating change explained by price, x20
    "served",       # share of willing demand we served last tick
    "spare",        # share of all drill capacity that is free
    "left",         # share of the game still to play
    "rivals",       # other owned outposts serving our tribes, /8
    "share",        # our share of our tribes' customers
    "stock",        # inventory / shelf
    "pressure",     # full demand / shelf, capped
    "alone",        # 1 if no rival serves our tribes
    "supply",       # total drill capacity / total demand, capped
]
STEP = 0.1                  # the level moves by STEP x action per tick
LOW, HIGH = 0.3, 1.15       # limits of the level
ACTION_LIMIT = 1.5


class Policy:
    def __init__(self, weights):
        self.w1, self.b1 = weights["w1"], weights["b1"]      # hidden x inputs, hidden
        self.w2, self.b2 = weights["w2"], weights["b2"]      # hidden, scalar
        self.log_std = weights.get("log_std", -0.7)
        if len(self.w1[0]) != len(FEATURES):
            raise ValueError("policy file does not match this bot's features")

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path)))

    def mean(self, x):
        out = self.b2
        for row, bias, weight in zip(self.w1, self.b1, self.w2):
            total = bias
            for a, b in zip(row, x):
                total += a * b
            out += weight * math.tanh(total)
        return out

    def act(self, x, key=None):
        """The action for these features. Training subclasses add noise and record it."""
        return self.mean(x)

    def new_level(self, level, x, key=None):
        action = max(-ACTION_LIMIT, min(ACTION_LIMIT, self.act(x, key)))
        return max(LOW, min(HIGH, level + STEP * action))
