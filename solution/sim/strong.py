"""Simulator player for solution/bot-strong (see harness.make_player, variant "bot=strong,s_x=...")."""
import os
import sys

from harness import HERE, BotPlayer


class StrongPlayer(BotPlayer):
    """solution/bot-strong: our bot's trading with the merged auction."""

    def __init__(self, game, team, params=None, tell_ticks=True):
        sys.path.insert(0, os.path.join(HERE, "..", "bot-strong"))
        from strong_bot import StrongBot
        StrongPlayer.factory = staticmethod(lambda client, p, ticks, quiet=True: StrongBot(client, p, ticks, quiet=quiet))
        super().__init__(game, team, params, tell_ticks)
        self.label = "strong" + ("," + self.label if self.label != "default" else "")
