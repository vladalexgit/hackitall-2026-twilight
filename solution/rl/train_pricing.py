#!/usr/bin/env python3
"""Stage 2 of the learning plan: train a pricing policy with reinforcement learning.

    python train_pricing.py                              # train, write pricing_policy.json
    python train_pricing.py --evaluate pricing_policy.json --games 400

The policy is a small neural network (solution/bot/policy.py) that replaces the
bot's hand-written discount rule: every tick, for every outpost, it sees a few
numbers the bot can observe and moves the outpost's discount level up or down.
Everything else in the bot (bidding, buying) stays as it is.

Method: PPO. Each iteration, simulated games are played in which some houses
price with the current policy plus random noise. The reward of a pricing
decision is the change in the house's net worth until its next decision
(counting prepaid supply at full cost, see `worth`). The
policy is then nudged towards the decisions that turned out better than
expected. One policy is shared by all outposts.

Opponents are the league from search.py plus the tuned rule-based bot, and other
houses using the same policy. Games are randomised as in search.py.

Needs PyTorch for training only. The bot runs the result without it.
"""

import argparse
import json
import multiprocessing
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.insert(0, os.path.join(HERE, "..", "bot"))

from search import LEAGUE  # noqa: E402

REWARD_SCALE = 10000.0
GAMMA, LAMBDA = 0.995, 0.95
HIDDEN = 16
SEATS = 3


def play(job):
    """One simulated game.

    mode "train": 2-8 houses use the noisy policy; returns their decisions and rewards.
    mode "eval":  3 houses use the policy, 3 the rule-based bot with the same parameters;
                  returns both groups' scores relative to the field average.
    """
    from engine import Settings
    from harness import BotPlayer, load_world, run_game, tick_range, world_names
    from policy import Policy
    weights, base, seed, mode = job
    rng = random.Random(seed)
    forty = [k for k in world_names() if len(load_world(k)["stores"]) == 40]
    world = load_world(rng.choice(forty))
    teams = rng.randint(17, 20)
    settings = Settings(playing_ticks=rng.randint(*tick_range()), demand_per_customer=rng.choice([1.5, 1.66]))
    tell = rng.random() < 0.5
    league = dict(LEAGUE, tuned=base)
    kinds = ["policy"] * (SEATS if mode == "eval" else rng.randint(2, 8))
    if mode == "eval":
        kinds += ["rule"] * SEATS
    while len(kinds) < teams:
        kinds.append(rng.choice(sorted(league)))
    rng.shuffle(kinds)

    class Noisy(Policy):
        def __init__(self, weights, seed):
            super().__init__(weights)
            self.rng, self.steps, self.clock = random.Random(seed), {}, 0
            self.std = 2.718281828 ** self.log_std

        def act(self, x, key=None):
            action = self.mean(x) + self.std * self.rng.gauss(0, 1)
            self.steps.setdefault(key, []).append((self.clock, x, action))
            return action

    class Learner(BotPlayer):
        """A house that prices with the policy; notes its net worth before every decision."""

        def __init__(self, game, team, policy):
            super().__init__(game, team, base, tell)
            self.bot.policy, self.scores = policy, []

        def worth(self):
            """Net worth with supply paid for but not yet delivered counted at full cost.

            The real score counts it at 80%, so every purchase looks like an instant 20% loss
            that only comes back many ticks later. Used as the reward, that teaches the policy
            to buy less, i.e. to price high. This measure has no such bias.
            """
            g = self.game
            cheapest = min(s["price"] for s in g.suppliers.values())
            total = g.teams[self.team]["cash"]
            total += sum((s["stock"] or 0) for s in g.stores.values() if s["owner"] == self.team) * cheapest
            for c in g.contracts.values():
                if c["team"] == self.team and c["status"] in ("QUEUED", "ACTIVE"):
                    left = c["duration"] if c["start"] is None else max(0, c["duration"] - (g.tick - c["start"]))
                    total += c["offer"] * c["quantity"] * left
            return total

        def mark(self):
            self.scores.append(self.worth())
            self.bot.policy.clock = len(self.scores) - 1

        def start_trading(self):
            self.mark()
            super().start_trading()

        def on_tick(self, events):
            if self.game.phase == "PLAYING":
                self.mark()
            super().on_tick(events)

    def make(game, names):
        players = []
        for i, (name, kind) in enumerate(zip(names, kinds)):
            if kind == "policy":
                policy = Noisy(weights, seed * 100 + i) if mode == "train" else Policy(weights)
                player = Learner(game, name, policy) if mode == "train" else BotPlayer(game, name, base, tell)
                player.bot.policy = policy
            else:
                player = BotPlayer(game, name, base if kind == "rule" else league[kind], tell)
            player.kind = kind
            players.append(player)
        return players
    make.count = teams

    game, players, _ = run_game(world, settings, make, seed=seed)
    owners = {s["owner"] for s in game.stores.values()}
    scores = {p.team: (game.score(p.team) if p.team in owners else 0) for p in players}
    field = sum(scores.values()) / len(scores)

    def relative(kind):
        mine = [scores[p.team] for p in players if p.kind == kind]
        return sum(mine) / len(mine) / field
    if mode == "eval":
        return relative("policy"), relative("rule")

    trajectories = []
    for p in players:
        if p.kind != "policy" or not p.bot.policy.steps:
            continue
        marks = p.scores + [game.score(p.team)]
        outposts = len(p.bot.policy.steps)
        for steps in p.bot.policy.steps.values():
            clocks = [c for c, _, _ in steps] + [len(marks) - 1]
            rewards = [(marks[clocks[i + 1]] - marks[clocks[i]]) / outposts / REWARD_SCALE for i in range(len(steps))]
            trajectories.append(([x for _, x, _ in steps], [a for _, _, a in steps], rewards))
    return trajectories, relative("policy")


def export(actor, log_std):
    first, last = actor[0], actor[2]
    return {"w1": first.weight.tolist(), "b1": first.bias.tolist(), "w2": last.weight[0].tolist(),
            "b2": last.bias.item(), "log_std": log_std.item()}


def evaluate(weights, base, games, pool, first=10 ** 6):
    """Games first..first+games-1. Training checks itself on the default range: use another to confirm."""
    results = pool.map(play, [(weights, base, first + i, "eval") for i in range(games)], chunksize=2)
    a = sum(r[0] for r in results) / games
    b = sum(r[1] for r in results) / games
    wins = sum(1 for r in results if r[0] > r[1])
    return a, b, wins


def train(args, base, pool):
    import numpy as np
    import torch
    from torch import nn
    from policy import FEATURES
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    n = len(FEATURES)
    actor = nn.Sequential(nn.Linear(n, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
    nn.init.zeros_(actor[2].weight)          # start by holding the discount level still
    nn.init.zeros_(actor[2].bias)
    log_std = nn.Parameter(torch.tensor(-0.7))
    critic = nn.Sequential(nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    optimiser = torch.optim.Adam([{"params": list(actor.parameters()) + [log_std], "lr": args.lr},
                                  {"params": critic.parameters(), "lr": 1e-3}])
    rng = random.Random(args.seed)
    best = None
    out = os.path.join(HERE, args.out)

    def check(label):
        nonlocal best
        weights = export(actor, log_std)
        a, b, wins = evaluate(weights, base, args.eval_games, pool)
        note = ""
        if best is None or a - b > best:
            best = a - b
            json.dump(weights, open(out, "w"))
            note = "  (saved)"
        print(f"  evaluation {label}: policy {a:.3f}, rule {b:.3f}, policy ahead in {wins} of {args.eval_games}{note}",
              flush=True)

    check("before training")
    for iteration in range(1, args.iterations + 1):
        started = time.time()
        weights = export(actor, log_std)
        results = pool.map(play, [(weights, base, rng.randrange(10 ** 9), "train") for _ in range(args.games)])
        trajectories = [t for r in results for t in r[0]]
        relative = sum(r[1] for r in results) / len(results)
        obs = torch.tensor(np.array([x for t in trajectories for x in t[0]], dtype=np.float32))
        actions = torch.tensor(np.array([a for t in trajectories for a in t[1]], dtype=np.float32))
        with torch.no_grad():
            values = critic(obs).squeeze(1).numpy()
            old_logp = torch.distributions.Normal(actor(obs).squeeze(1), log_std.exp()).log_prob(actions)
        advantages = np.zeros(len(values), dtype=np.float32)
        at = 0
        for _, _, rewards in trajectories:
            v = values[at:at + len(rewards)]
            running = 0.0
            for i in reversed(range(len(rewards))):
                after = v[i + 1] if i + 1 < len(rewards) else 0.0
                running = rewards[i] + GAMMA * after - v[i] + GAMMA * LAMBDA * running
                advantages[at + i] = running
            at += len(rewards)
        returns = torch.tensor(advantages + values)
        adv = torch.tensor((advantages - advantages.mean()) / (advantages.std() + 1e-8))
        for _ in range(args.epochs):
            order = torch.randperm(len(obs))
            for start in range(0, len(obs), args.batch):
                idx = order[start:start + args.batch]
                dist = torch.distributions.Normal(actor(obs[idx]).squeeze(1), log_std.exp())
                ratio = (dist.log_prob(actions[idx]) - old_logp[idx]).exp()
                gain = torch.min(ratio * adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * adv[idx]).mean()
                value_loss = (critic(obs[idx]).squeeze(1) - returns[idx]).pow(2).mean()
                # The first iterations only teach the critic what to expect; until it knows,
                # "better than expected" means nothing and the policy would be pushed at random.
                loss = 0.5 * value_loss if iteration <= args.warmup else -gain + 0.5 * value_loss
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                optimiser.step()
                with torch.no_grad():
                    log_std.clamp_(-2.5, 0.0)
        explained = 1 - float(np.var(returns.numpy() - values) / (np.var(returns.numpy()) + 1e-8))
        print(f"iteration {iteration}: {len(obs)} decisions, noisy policy scored {relative:.3f} of field average, "
              f"mean level {obs[:, 0].mean().item():.2f}, noise {log_std.exp().item():.2f}, value fit {explained:.2f} "
              f"({time.time() - started:.0f}s)", flush=True)
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            check(f"after {iteration}")
    print(f"best policy written to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3, help="iterations that train only the critic")
    ap.add_argument("--games", type=int, default=176, help="training games per iteration (or games for --evaluate)")
    ap.add_argument("--eval-games", type=int, default=132)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, min(44, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--base", default="tuned_params.json", help="the bot parameters used with the policy")
    ap.add_argument("--out", default="pricing_policy.json")
    ap.add_argument("--evaluate", help="skip training; compare this policy file with the rule-based bot")
    args = ap.parse_args()
    base_path = os.path.join(HERE, args.base)
    base = json.load(open(base_path)) if os.path.exists(base_path) else {}
    with multiprocessing.Pool(args.workers) as pool:
        if args.evaluate:
            a, b, wins = evaluate(json.load(open(args.evaluate)), base, args.games, pool, first=2 * 10 ** 6)
            print(f"policy {a:.3f}, rule {b:.3f} (score relative to the field average), "
                  f"policy ahead in {wins} of {args.games} games")
        else:
            train(args, base, pool)


if __name__ == "__main__":
    main()
