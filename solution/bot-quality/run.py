#!/usr/bin/env python3
"""Run the quality-auction bot.  Same options as ../bot/bot.py.

    python3 run.py --server http://HOST:8080 --api-key KEY [--ticks 50] [--name NAME] [--once] [--set q_theta=0.5]
"""
import quality_bot
from quality_bot import QUALITY_PARAMS, base

if __name__ == "__main__":
    base.Bot = quality_bot.QualityBot                 # base.main() builds `Bot`; give it ours
    base.PARAMS.update(QUALITY_PARAMS)                # so --set / --params accept the q_* names
    base.main()
