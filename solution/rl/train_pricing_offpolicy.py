#!/usr/bin/env python3
"""Stage 2, second method: train the pricing policy with an off-policy actor-critic.

    python train_pricing_offpolicy.py          # train, write pricing_policy_offpolicy.json

Same task, same games, same policy network and same evaluation as train_pricing.py
(PPO); only the learning method differs, so the two results are comparable.

Method: TD3 (twin critics, delayed policy updates, target smoothing) with two
additions from recent work: layer-normalised critics and n-step returns. Unlike
PPO it keeps every past decision in a replay buffer and learns a function
Q(situation, action) = expected future net-worth gain; the policy is moved
towards the actions that Q rates highest.
"""

import argparse
import copy
import json
import multiprocessing
import os
import random
import time

from train_pricing import GAMMA, HERE, HIDDEN, evaluate, export, play

N_STEP = 10
LIMIT = 1.5         # policy.ACTION_LIMIT


def transitions(trajectories):
    """(situation, action, reward over the next N_STEP decisions, situation then, discount)."""
    rows = []
    for obs, actions, rewards in trajectories:
        count = len(obs)
        for i in range(count):
            total, weight = 0.0, 1.0
            for k in range(i, min(i + N_STEP, count)):
                total += weight * rewards[k]
                weight *= GAMMA
            last = i + N_STEP >= count
            rows.append((obs[i], max(-LIMIT, min(LIMIT, actions[i])), total, obs[i] if last else obs[i + N_STEP],
                         0.0 if last else weight))
    return rows


def train(args, base, pool):
    import numpy as np
    import torch
    from torch import nn
    from policy import FEATURES
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    n = len(FEATURES)
    actor = nn.Sequential(nn.Linear(n, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
    nn.init.zeros_(actor[2].weight)
    nn.init.zeros_(actor[2].bias)
    noise = torch.tensor(args.explore).log()

    def critic():
        return nn.Sequential(nn.Linear(n + 1, 128), nn.LayerNorm(128), nn.ReLU(),
                             nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 1))
    q1, q2 = critic(), critic()
    target_actor, target_q1, target_q2 = copy.deepcopy(actor), copy.deepcopy(q1), copy.deepcopy(q2)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.critic_lr)

    size = args.buffer
    buf_obs = np.zeros((size, n), dtype=np.float32)
    buf_next = np.zeros((size, n), dtype=np.float32)
    buf_rest = np.zeros((size, 3), dtype=np.float32)        # action, reward, discount
    filled = cursor = 0
    rng = random.Random(args.seed)
    best = None
    out = os.path.join(HERE, args.out)

    def check(label):
        nonlocal best
        weights = export(actor, noise)
        a, b, wins = evaluate(weights, base, args.eval_games, pool)
        note = ""
        if best is None or a - b > best:
            best = a - b
            json.dump(weights, open(out, "w"))
            note = "  (saved)"
        print(f"  evaluation {label}: policy {a:.3f}, rule {b:.3f}, policy ahead in {wins} of {args.eval_games}{note}",
              flush=True)

    def act(net, obs):
        return net(obs).clamp(-LIMIT, LIMIT)

    check("before training")
    updates = 0
    for iteration in range(1, args.iterations + 1):
        started = time.time()
        weights = export(actor, noise)
        results = pool.map(play, [(weights, base, rng.randrange(10 ** 9), "train") for _ in range(args.games)])
        relative = sum(r[1] for r in results) / len(results)
        rows = transitions([t for r in results for t in r[0]])
        for start in range(0, len(rows), 100000):
            chunk = rows[start:start + 100000]
            idx = (cursor + np.arange(len(chunk))) % size
            buf_obs[idx] = np.array([r[0] for r in chunk], dtype=np.float32)
            buf_next[idx] = np.array([r[3] for r in chunk], dtype=np.float32)
            buf_rest[idx] = np.array([(r[1], r[2], r[4]) for r in chunk], dtype=np.float32)
            cursor = (cursor + len(chunk)) % size
            filled = min(size, filled + len(chunk))
        level = float(np.mean([r[0][0] for r in rows]))

        losses = []
        for _ in range(args.updates):
            idx = np.random.randint(0, filled, args.batch)
            obs, nxt, rest = torch.from_numpy(buf_obs[idx]), torch.from_numpy(buf_next[idx]), torch.from_numpy(buf_rest[idx])
            action, reward, discount = rest[:, 0:1], rest[:, 1:2], rest[:, 2:3]
            with torch.no_grad():
                smooth = (torch.randn_like(action) * 0.2).clamp(-0.5, 0.5)
                next_action = (act(target_actor, nxt) + smooth).clamp(-LIMIT, LIMIT)
                both = torch.cat([nxt, next_action], 1)
                target = reward + discount * torch.min(target_q1(both), target_q2(both))
            pair = torch.cat([obs, action], 1)
            loss = (q1(pair) - target).pow(2).mean() + (q2(pair) - target).pow(2).mean()
            critic_opt.zero_grad()
            loss.backward()
            critic_opt.step()
            losses.append(loss.item())
            updates += 1
            if updates % 2 == 0 and iteration > args.warmup:
                raw = actor(obs)
                # Maximise Q; discourage outputs beyond the limit, where the action no longer changes.
                gain = q1(torch.cat([obs, raw.clamp(-LIMIT, LIMIT)], 1)).mean()
                excess = (raw.abs() - LIMIT).clamp(min=0).pow(2).mean()
                actor_opt.zero_grad()
                (-gain + excess).backward()
                actor_opt.step()
            with torch.no_grad():
                for net, tgt in ((actor, target_actor), (q1, target_q1), (q2, target_q2)):
                    for p, tp in zip(net.parameters(), tgt.parameters()):
                        tp.mul_(0.995).add_(0.005 * p)
        print(f"iteration {iteration}: {len(rows)} decisions ({filled} kept), noisy policy scored {relative:.3f} "
              f"of field average, mean level {level:.2f}, critic loss {sum(losses) / len(losses):.3f} "
              f"({time.time() - started:.0f}s)", flush=True)
        if iteration % args.eval_every == 0 or iteration == args.iterations:
            check(f"after {iteration}")
    print(f"best policy written to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3, help="iterations that train only the critics")
    ap.add_argument("--games", type=int, default=176)
    ap.add_argument("--updates", type=int, default=600, help="gradient steps per iteration")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--buffer", type=int, default=4000000)
    ap.add_argument("--explore", type=float, default=0.5, help="noise added to the policy's actions while training")
    ap.add_argument("--actor-lr", type=float, default=1e-4)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--eval-games", type=int, default=132)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=max(1, min(44, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--base", default="tuned_params.json")
    ap.add_argument("--out", default="pricing_policy_offpolicy.json")
    args = ap.parse_args()
    base_path = os.path.join(HERE, args.base)
    base = json.load(open(base_path)) if os.path.exists(base_path) else {}
    with multiprocessing.Pool(args.workers) as pool:
        train(args, base, pool)


if __name__ == "__main__":
    main()
