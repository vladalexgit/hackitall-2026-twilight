#!/usr/bin/env python3
"""Measure a trained network on the same yardstick as rl/train_pricing.py.

    .venv/bin/python evaluate.py --ckpt ckpt/ppo_best.pt --games 132 --workers 44

Games against the league with 3 houses for the network and 3 for the tuned rule
bot (seeds 1000000 onwards, the seeds the other trainers evaluate on). Reported:
each group's average score divided by the field's average (a house with no
outpost counts as 0), and in how many games the network's group is ahead.
The network plays its most likely action unless --sample is given.
"""

import argparse
import multiprocessing
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "ckpt", "ppo_best.pt"))
    ap.add_argument("--games", type=int, default=132)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--first-seed", type=int, default=10 ** 6)
    ap.add_argument("--sample", action="store_true", help="sample actions instead of taking the most likely")
    ap.add_argument("--split", choices=["eval", "standard", "train"], default="eval",
                    help="maps: eval = the 100-map evaluation set (never trained on), standard = the hand-written "
                         "40-outpost maps, train = the training pool (see worlds.py)")
    args = ap.parse_args()
    import selfplay
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        a, b, wins, se = selfplay.evaluate(pool, os.path.abspath(args.ckpt), args.games, not args.sample, args.first_seed,
                                             args.split)
    print(f"{args.ckpt} on {args.split} maps: network {a:.3f}, tuned rule bot {b:.3f} (score relative to the field average), "
          f"network ahead in {wins} of {args.games} games, difference {a - b:+.3f} +- {se:.3f}")


if __name__ == "__main__":
    main()
