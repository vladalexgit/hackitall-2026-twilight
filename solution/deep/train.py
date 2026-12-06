#!/usr/bin/env python3
"""League self-play training of the deep agent (PPO with GAE, recurrent, on the GPU).

    .venv/bin/python train.py --init ckpt/bc.pt --hours 2.5 --workers 44 --device cuda:1 --tag run1

Each iteration:
  1. the worker processes play `--games` simulated games with the current network
     (sampling its actions) against the league: itself, frozen past snapshots, and
     the rule bots of rl/search.py's LEAGUE plus the tuned rule bot (see selfplay.train_job);
  2. advantages are computed with GAE over each house's whole game. The reward per
     tick is the change in net worth with prepaid supply at full cost, minus
     `--relative` x the field's average change, in units of a typical house's profit
     per tick; the last tick's reward settles to the true final score;
  3. PPO updates on 32-tick chunks, each restarted from the memory state the GRU had
     at that point of the game.
Every `--snapshot-every` iterations the network joins the league as a frozen
opponent; every `--eval-every` it is measured on the yardstick (selfplay.eval_job)
and saved as ckpt/<tag>_current.pt and ckpt/<tag>_eval_<iteration>.pt; it replaces ckpt/<tag>_best.pt
only if it beats the best so far by more than one standard error of the paired difference.

The policy is protected from unconstrained drift: in warm-up iterations only the value head is
trained, on detached features; once the running mean of the minibatch KL passes 1.5 x --target-kl
the iteration's updates stop altogether. Scalars go to TensorBoard under runs/<tag>/.
"""

import argparse
import json
import multiprocessing
import os
import random
import time

import numpy as np

import env as E

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "ckpt")


def assemble(trajectories, chunk, gamma, lam):
    """Cut every house's game into chunks and compute advantages. Returns dict of arrays [chunks, chunk, ...]."""
    obs, act, buy, logp, adv, ret, mask, h0, val = ([] for _ in range(9))
    for t in trajectories:
        n = len(t["rew"])
        v, r = t["val"].astype(np.float64), t["rew"].astype(np.float64)
        a = np.zeros(n)
        running = 0.0
        for i in reversed(range(n)):
            after = v[i + 1] if i + 1 < n else 0.0
            running = r[i] + gamma * after - v[i] + gamma * lam * running
            a[i] = running
        k = -(-n // chunk)
        size = k * chunk

        def cut(x, dtype):
            out = np.zeros((size,) + x.shape[1:], dtype=dtype)
            out[:n] = x
            return out.reshape((k, chunk) + x.shape[1:])
        obs.append(cut(t["obs"], np.float16))
        act.append(cut(t["act"], np.int16))
        buy.append(cut(t["buy"], bool))
        logp.append(cut(t["logp"], np.float32))
        adv.append(cut(a, np.float32))
        ret.append(cut(a + v, np.float32))
        val.append(cut(v, np.float32))
        mask.append(cut(np.ones(n, dtype=bool), bool))
        h0.append(t["h"][:k])
    names = ("obs", "act", "buy", "logp", "adv", "ret", "mask", "h0", "val")
    return {k: np.concatenate(x) for k, x in zip(names, (obs, act, buy, logp, adv, ret, mask, h0, val))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(CKPT, "bc.pt"), help="starting checkpoint; also fixes the architecture")
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--iterations", type=int, default=100000)
    ap.add_argument("--games", type=int, default=132)
    ap.add_argument("--workers", type=int, default=44)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--baseline", type=float, help="skip the opening evaluation; the network's known difference to the rule bot")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--snapshot-every", type=int, default=8)
    ap.add_argument("--league-size", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1, help="first iterations train only the value head (on detached features)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024, help="chunks per minibatch")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--kl-window", type=int, default=4, help="minibatches in the running mean of KL that triggers the stop")
    ap.add_argument("--entropy", type=float, default=0.002)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--relative", type=float, default=0.5)
    ap.add_argument("--selfplay", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--allow-gpu0", action="store_true", help="GPU 0 drives the desktop; refused without this")
    ap.add_argument("--vram-gb", type=float, default=10.0, help="cap on this process's GPU memory")
    ap.add_argument("--tag", default="ppo")
    args = ap.parse_args()

    import torch
    import model as M
    import selfplay
    device = M.setup_device(args.device, args.allow_gpu0, args.vram_gb)       # before any worker is started
    os.makedirs(CKPT, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(args.workers, maxtasksperchild=200)
    torch.manual_seed(args.seed)
    net = M.load_net(torch.load(args.init, map_location="cpu"), device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    rng = random.Random(args.seed)
    cfg = {"relative": args.relative, "chunk": args.chunk, "selfplay": args.selfplay}
    current = os.path.join(CKPT, f"{args.tag}_current.pt")
    best_path = os.path.join(CKPT, f"{args.tag}_best.pt")
    first = os.path.join(CKPT, f"{args.tag}_snap_0000.pt")
    torch.save(M.checkpoint(net), first)
    league = [first]
    best = None
    began = time.time()
    total_steps = total_games = 0
    print(f"device {device}, {M.count_parameters(net)} parameters, architecture {net.cfg}, {args.workers} workers", flush=True)
    tb = M.run_writer(args.tag, args, {"architecture": net.cfg, "parameters": M.count_parameters(net)})

    def check(label, it):
        nonlocal best
        torch.save(M.checkpoint(net, label=label), current)
        t = time.time()
        a, b, wins, se = selfplay.evaluate(pool, current, args.eval_games)[:4]
        diff = a - b
        torch.save(M.checkpoint(net, eval=(a, b, wins, se), label=label), os.path.join(CKPT, f"{args.tag}_eval_{it:04d}.pt"))
        note = ""
        if best is None or diff > best + se:            # an improvement inside the noise is not an improvement
            best = diff
            torch.save(M.checkpoint(net, eval=(a, b, wins, se), label=label), best_path)
            note = "  (saved as best)"
        print(f"  evaluation {label}: network {a:.3f}, tuned rule bot {b:.3f}, network ahead in {wins} of "
              f"{args.eval_games} games, difference {diff:+.3f} +- {se:.3f}{note}, {time.time() - t:.0f}s", flush=True)
        for name, x in (("network", a), ("rule_bot", b), ("difference", diff), ("standard_error", se),
                        ("win_fraction", wins / args.eval_games), ("best_difference", best), ("seconds", time.time() - t)):
            tb.add_scalar(f"eval/{name}", x, it)
        tb.flush()

    if args.baseline is None:
        check("before training", 0)
    else:                                               # measured in an earlier run of the same checkpoint
        best = args.baseline
        print(f"  evaluation before training skipped: difference taken as {best:+.3f}", flush=True)
    it = 0
    for it in range(1, args.iterations + 1):
        if time.time() - began > args.hours * 3600:
            it -= 1
            break
        t0 = time.time()
        torch.save(M.checkpoint(net), current)
        past = league[:1] + league[1:][-(args.league_size - 1):]
        jobs = [(current, past, rng.randrange(10 ** 9), cfg) for _ in range(args.games)]
        results = list(pool.imap_unordered(selfplay.train_job, jobs))
        t1 = time.time()
        trajectories = [t for r in results for t in r["traj"]]
        data = assemble(trajectories, args.chunk, args.gamma, args.lam)
        steps = int(data["mask"].sum())
        total_steps += steps
        total_games += len(results)
        d = {k: torch.from_numpy(v).to(device) for k, v in data.items()}
        m_all = d["mask"]
        adv_mean = d["adv"][m_all].mean()
        adv_std = d["adv"][m_all].std() + 1e-8
        n = d["obs"].shape[0]
        warm = it <= args.warmup
        kls, stop, updates = [], False, 0
        stats = {"pl": [], "vl": [], "ent": [], "clipfrac": []}
        net.train()
        for epoch in range(args.epochs):
            order = torch.randperm(n, device=device)
            for at in range(0, n, args.batch):
                idx = order[at:at + args.batch]
                if at > 0 and len(idx) < args.batch / 2:        # a small last minibatch: noisy gradient and KL
                    break
                obs = d["obs"][idx].float().transpose(0, 1)
                act, buy = d["act"][idx].transpose(0, 1), d["buy"][idx].transpose(0, 1)
                mask = d["mask"][idx].transpose(0, 1).float()
                # warm-up: the value head learns on detached features, nothing else receives a gradient
                logits, value, _ = net(obs, d["h0"][idx], detach_value=warm)
                w = M.head_weights(obs, buy)
                new = (M.log_probs(logits, act) * w).sum((-1, -2))
                old = (d["logp"][idx].transpose(0, 1) * w).sum((-1, -2))
                adv = (d["adv"][idx].transpose(0, 1) - adv_mean) / adv_std
                ratio = (new - old).exp()
                gain = torch.min(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv)
                count = mask.sum().clamp(min=1.0)
                policy_loss = -(gain * mask).sum() / count
                entropy = ((M.entropies(logits) * w).sum((-1, -2)) * mask).sum() / count
                value_loss = (((value - d["ret"][idx].transpose(0, 1)) ** 2) * mask).sum() / count
                kls.append((((old - new) * mask).sum() / count).item())
                stats["pl"].append(policy_loss.item())
                stats["vl"].append(value_loss.item())
                stats["ent"].append(entropy.item())
                stats["clipfrac"].append((((ratio - 1).abs() > args.clip).float() * mask).sum().item() / count.item())
                # KL of the policy as it is now (before this step), averaged over the last few minibatches
                if not warm and float(np.mean(kls[-args.kl_window:])) > 1.5 * args.target_kl:
                    stop = True
                    break                                       # no further update of any kind this iteration
                loss = 0.5 * value_loss if warm else policy_loss + 0.5 * value_loss - args.entropy * entropy
                opt.zero_grad(set_to_none=True)                 # parameters without a gradient are left alone by Adam
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                updates += 1
            if stop:
                break
        net.eval()
        kl_mean, kl_last = float(np.mean(kls)), float(np.mean(kls[-args.kl_window:]))
        ret, val = data["ret"][data["mask"]], data["val"][data["mask"]]
        explained = 1 - float(np.var(ret - val) / (np.var(ret) + 1e-8))
        own = data["obs"][..., E.OFF_S].astype(np.float32)[data["mask"]] > 0.5
        price = data["act"][..., 0, E.H_PRICE][data["mask"]][own]
        supply = data["act"][..., 0, E.H_SUP][data["mask"]][own]
        level = E.PRICE_LO + E.PRICE_STEP * price[price < E.N_LEVELS].mean()
        closed = float(np.mean(price >= E.N_LEVELS))
        supply_target = float(supply.mean() * E.SUP_STEP)
        buy_rate = float(data["buy"][..., 0][data["mask"]][own].mean())
        cur = [r["cur"] for r in results if r["cur"] is not None and r["kind"] == "league"]
        tuned = [r["tuned"] for r in results if r["tuned"] is not None]
        cur_mean = float(np.mean(cur)) if cur else float("nan")
        tuned_mean = float(np.mean(tuned)) if tuned else float("nan")
        t2 = time.time()
        vram, rss = M.peak_memory(device)
        mode = " (value head only)" if warm else " (stopped early)" if stop else ""
        print(f"iteration {it}: {len(results)} games, {steps} decisions ({steps / (t1 - t0):.0f}/s), "
              f"sampled network {cur_mean:.3f} vs tuned rule {tuned_mean:.3f} of field average in league games, "
              f"price level {level:.3f}, closed {closed:.3f}, supply target {supply_target:.3f}, "
              f"buy rate {buy_rate:.3f}, entropy {np.mean(stats['ent']):.2f}, "
              f"kl {kl_mean:.4f} (last {kl_last:.4f}), {updates} updates{mode}, clipped {np.mean(stats['clipfrac']):.2f}, "
              f"value fit {explained:.2f}, play {t1 - t0:.0f}s, learn {t2 - t1:.0f}s, peak vram {vram:.1f} GB, peak rss {rss:.1f} GB, "
              f"total {total_steps / 1e6:.1f}M decisions in {total_games} games, {(t2 - began) / 60:.0f} min", flush=True)
        scalars = {
            "league/network": cur_mean, "league/rule_bot": tuned_mean, "league/difference": cur_mean - tuned_mean,
            "ppo/kl": kl_mean, "ppo/kl_last": kl_last, "ppo/clipped_fraction": float(np.mean(stats["clipfrac"])),
            "ppo/entropy": float(np.mean(stats["ent"])), "ppo/value_loss": float(np.mean(stats["vl"])),
            "ppo/value_fit": explained, "ppo/policy_loss": float(np.mean(stats["pl"])),
            "ppo/learning_rate": opt.param_groups[0]["lr"], "ppo/updates": updates, "ppo/stopped_early": float(stop),
            "speed/decisions_per_second": steps / (t1 - t0), "speed/seconds_play": t1 - t0, "speed/seconds_learn": t2 - t1,
            "speed/seconds_iteration": t2 - t0, "speed/decisions_total": total_steps,
            "behaviour/price_level": float(level), "behaviour/closed": closed, "behaviour/supply_target": supply_target,
            "behaviour/buy_rate": buy_rate, "memory/peak_vram_gb": vram, "memory/peak_rss_gb": rss,
        }
        for name, x in scalars.items():
            if x == x:                                          # skip NaN (e.g. no league game this iteration)
                tb.add_scalar(name, x, it)
        tb.flush()
        del d
        if it % args.snapshot_every == 0:
            snap = os.path.join(CKPT, f"{args.tag}_snap_{it:04d}.pt")
            torch.save(M.checkpoint(net), snap)
            league.append(snap)
        if it % args.eval_every == 0:
            check(f"after {it}", it)
    if it % args.eval_every != 0:                       # otherwise this network has just been evaluated
        check("at the end", it)
    torch.save(M.checkpoint(net), os.path.join(CKPT, f"{args.tag}_last.pt"))
    json.dump({"decisions": total_steps, "games": total_games, "minutes": (time.time() - began) / 60},
              open(os.path.join(CKPT, f"{args.tag}_summary.json"), "w"))
    print(f"done: {total_steps} decisions in {total_games} games, {(time.time() - began) / 60:.0f} minutes")
    tb.close()
    pool.close()


if __name__ == "__main__":
    main()
