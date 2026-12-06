#!/usr/bin/env python3
"""Run bot-strong (merged auction, ../bot trading).  Same options as ../bot/bot.py.

    python3 run.py --server http://HOST:8080 --api-key KEY [--ticks 500] [--name NAME] [--once] [--set s_cap=1.5]
"""
import strong_bot
from strong_bot import QUALITY_PARAMS, STRONG_PARAMS, base

if __name__ == "__main__":
    base.Bot = strong_bot.StrongBot                   # base.main() builds `Bot`; give it ours
    base.PARAMS.update(QUALITY_PARAMS)                # so --set / --params accept the q_* and s_* names
    base.PARAMS.update(STRONG_PARAMS)
    base.main()
