#!/usr/bin/env python3
"""Imitation: teach the network to trade like the tuned rule bot before any self-play.

    .venv/bin/python bc.py generate --games 600 --workers 40     # record the rule bot, write data/teacher_*.npz
    .venv/bin/python bc.py train --epochs 30                     # fit the network, write ckpt/bc.pt
    .venv/bin/python bc.py generate --student ckpt/bc.pt --prefix dagger1 --seed 3000000 --games 300
    .venv/bin/python bc.py train --data teacher,dagger1 --init ckpt/bc.pt --out bc2.pt --epochs 10
The second pair is DAgger: the network plays, the rule bot says what it would have done
in each situation the network got itself into, and the network is trained on both sets.

Whole data files (so whole games) are held out; the headline numbers are the held-out exact-match
accuracies per choice and the policy loss above the floor that label smoothing implies. The dataset
stays in CPU memory, only minibatches go to the GPU. Scalars go to TensorBoard under runs/<tag>/.

Whole games are used as sequences, so the recurrent core learns to carry state.
The value head is trained at the same time on the teacher's discounted returns.
"""

import argparse
import multiprocessing
import os
import time

import numpy as np

import env as E

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DEEP_DATA") or os.path.join(HERE, "data")     # DEEP_DATA: e.g. a node-local disk on the cluster
CKPT = os.path.join(HERE, "ckpt")
GAMMA = 0.998


def generate(args):
    import selfplay
    os.makedirs(DATA, exist_ok=True)
    started = time.time()
    seeds = [args.seed + i for i in range(args.games)]
    part, buffer, count, steps = 0, [], 0, 0

    def flush():
        nonlocal part, buffer
        if not buffer:
            return
        lengths = np.array([len(t["obs"]) for t in buffer])
        np.savez(os.path.join(DATA, f"{args.prefix}_{part:03d}.npz"), lengths=lengths,
                 obs=np.concatenate([t["obs"] for t in buffer]), act=np.concatenate([t["act"] for t in buffer]),
                 buy=np.concatenate([t["buy"] for t in buffer]), rew=np.concatenate([t["rew"] for t in buffer]))
        part += 1
        buffer = []

    job, jobs = selfplay.teacher_job, seeds
    if args.student:
        job, jobs = selfplay.dagger_job, [(os.path.abspath(args.student), seed) for seed in seeds]
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=200) as pool:
        for trajectories in pool.imap_unordered(job, jobs):
            buffer += trajectories
            count += 1
            steps += sum(len(t["obs"]) for t in trajectories)
            if len(buffer) >= 400:
                flush()
            if count % 50 == 0:
                print(f"{count} games, {steps} decisions, {time.time() - started:.0f}s", flush=True)
    flush()
    print(f"{count} games, {steps} decisions recorded in {time.time() - started:.0f}s "
          f"({steps / (time.time() - started):.0f} decisions/s)")


def load(prefixes):
    """Recorded houses, grouped by the file they were recorded in: [(file name, [house, ...]), ...].

    A game's houses are always written to the same file (see generate), so whole files can be
    held out without a held-out house sharing a game with a training house.
    """
    files = sorted(f for f in os.listdir(DATA) if any(f.startswith(p + "_") for p in prefixes) and f.endswith(".npz"))
    groups = []
    for f in files:
        with np.load(os.path.join(DATA, f)) as z:          # each z[k] reads the whole array: do it once per file
            arrays = {k: z[k] for k in ("obs", "act", "buy", "rew")}
            lengths = z["lengths"]
        if arrays["obs"].shape[-1] != E.OBS or arrays["act"].shape[1:] != (E.NS, len(E.HEADS)):
            raise SystemExit(f"{f}: recorded with another observation/action layout (obs {arrays['obs'].shape[-1]} vs "
                             f"{E.OBS} now, act {arrays['act'].shape[1:]}); generate the data again")
        top = arrays["act"].reshape(-1, len(E.HEADS)).max(0)
        if any(int(t) >= n for t, n in zip(top, E.HEADS)):
            raise SystemExit(f"{f}: actions {top.tolist()} outside the current heads {list(E.HEADS)}; generate the data again")
        at, seqs = 0, []
        for n in lengths:
            seqs.append({k: v[at:at + n] for k, v in arrays.items()})
            at += n
        groups.append((f, seqs))
    return groups


def split(groups, rng, fraction=0.05):
    """(training houses, held-out houses, description): whole files are held out, so whole games are."""
    if not groups:
        raise SystemExit("no recorded data found")
    if len(groups) == 1:                                    # one file: hold out its last houses (games are contiguous,
        name, seqs = groups[0]                              # so at most one game straddles the cut)
        n_val = max(8, len(seqs) // 20)
        return seqs[:-n_val], seqs[-n_val:], f"last {n_val} houses of {name} (a single file: one game may straddle the cut)"
    names = sorted(name for name, _ in groups)
    n_files = max(1, int(round(len(names) * fraction)))
    held = set(rng.choice(names, size=n_files, replace=False).tolist())
    train = [s for name, seqs in groups if name not in held for s in seqs]
    val = [s for name, seqs in groups if name in held for s in seqs]
    return train, val, f"whole files {sorted(held)}"


def pad(seqs, t_max=None):
    n = len(seqs)
    t_max = t_max or max(len(s["obs"]) for s in seqs)
    obs = np.zeros((n, t_max, E.OBS), dtype=np.float16)
    act = np.zeros((n, t_max, E.NS, len(E.HEADS)), dtype=np.int16)
    buy = np.zeros((n, t_max, E.NS), dtype=bool)
    ret = np.zeros((n, t_max), dtype=np.float32)
    mask = np.zeros((n, t_max), dtype=bool)
    for i, s in enumerate(seqs):
        t = len(s["obs"])
        obs[i, :t], act[i, :t], buy[i, :t], mask[i, :t] = s["obs"], s["act"], s["buy"], True
        running = 0.0
        for j in reversed(range(t)):
            running = s["rew"][j] + GAMMA * running
            ret[i, j] = running
    return obs, act, buy, ret, mask


def smooth_targets(device):
    """Soft labels for the ordered choices (price, supply): neighbours of the right answer get some credit."""
    import torch
    out = []
    for i, n in enumerate(E.HEADS):
        eye = torch.eye(n, device=device)
        if i in (E.H_PRICE, E.H_SUP):
            idx = torch.arange(n, device=device, dtype=torch.float32)
            k = torch.exp(-(idx[:, None] - idx[None, :]) ** 2 / (2 * 0.6 ** 2))
            if i == E.H_PRICE:                # "closed" is not next to the highest price level
                k[-1, :] = 0
                k[:, -1] = 0
                k[-1, -1] = 1
            eye = k / k.sum(1, keepdim=True)
        out.append(eye)
    return out


def bc_loss(M, net, obs, act, buy, ret, mask, soft, h0=None):
    """obs [T, B, OBS] ... -> (loss, sums): the loss to minimise and, for exact averaging over batches,
    per-choice sums of cross-entropy, of the label-smoothing floor, of exact matches and of weight (each [6]),
    plus the value loss' sum and weight."""
    import torch
    from torch.nn import functional as F
    logits, value, _ = net(obs, h0)
    weights = M.head_weights(obs, buy) * mask.unsqueeze(-1).unsqueeze(-1)     # [T, B, NS, 6]
    loss, ces, floors, hits, ws = 0.0, [], [], [], []
    for i, y in enumerate(logits):
        w = weights[..., i]
        target = soft[i][act[..., i].long()]
        ce = (-(target * F.log_softmax(y, -1).clamp(min=-50)).sum(-1) * w).sum()
        loss = loss + ce / w.sum().clamp(min=1.0)
        with torch.no_grad():
            # the smoothed target's own entropy: the lowest value this cross-entropy can reach
            floors.append((-(target * target.clamp(min=1e-30).log()).sum(-1) * w).sum())
            hits.append(((y.argmax(-1) == act[..., i]).float() * w).sum())
            ws.append(w.sum())
            ces.append(ce.detach())
    m = mask.float()
    value_sum = (((value - ret) ** 2) * m).sum()
    value_loss = value_sum / m.sum().clamp(min=1.0)
    sums = {"ce": torch.stack(ces), "floor": torch.stack(floors), "hit": torch.stack(hits), "w": torch.stack(ws),
            "value": value_sum.detach(), "steps": m.sum()}
    return loss + 0.5 * value_loss, sums


class Totals:
    """Running sums of bc_loss' statistics over the batches of an epoch."""

    def __init__(self):
        self.sums = None

    def add(self, sums):
        sums = {k: v.double() for k, v in sums.items()}
        self.sums = sums if self.sums is None else {k: self.sums[k] + v for k, v in sums.items()}

    def result(self):
        s = {k: v.cpu().numpy() for k, v in self.sums.items()}
        w = np.maximum(s["w"], 1.0)
        ce, floor = s["ce"] / w, s["floor"] / w
        value = float(s["value"] / max(float(s["steps"]), 1.0))
        return {"policy": float(ce.sum()), "floor": float(floor.sum()), "excess": float((ce - floor).sum()),
                "excess_head": ce - floor, "acc": s["hit"] / w, "value": value, "loss": float(ce.sum()) + 0.5 * value}


HEAD_NAMES = ("price", "supply", "cancel", "length", "drill", "premium")


def train(args):
    import torch
    import model as M
    torch.manual_seed(args.seed)
    device = M.setup_device(args.device, args.allow_gpu0, args.vram_gb)
    rng = np.random.default_rng(args.seed)
    groups = load(args.data.split(","))
    train_seqs, val_seqs, held = split(groups, rng, args.holdout)
    del groups
    steps = sum(len(s["obs"]) for s in train_seqs) + sum(len(s["obs"]) for s in val_seqs)
    print(f"{len(train_seqs) + len(val_seqs)} recorded houses, {steps} decisions; held out: {len(val_seqs)} houses, "
          f"{held}; device {device}", flush=True)

    def host(seqs):
        """Padded arrays in CPU memory (page-locked if possible); only minibatches go to the GPU."""
        tensors = [torch.from_numpy(x) for x in pad(seqs)]
        if device.type == "cuda" and not args.no_pin:
            try:
                tensors = [x.pin_memory() for x in tensors]
            except RuntimeError as err:
                print(f"could not pin the dataset in memory ({err}); using ordinary memory", flush=True)
        return tensors

    val = host(val_seqs)
    del val_seqs
    data = host(train_seqs)
    del train_seqs
    if args.init:
        net = M.load_net(torch.load(args.init, map_location="cpu"), device)
    else:
        net = M.Net({"width": args.width, "norm": args.norm}).to(device)
    print(f"network: {M.count_parameters(net)} parameters, architecture {net.cfg}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    n, n_val = data[0].shape[0], val[0].shape[0]
    total_steps = args.epochs * (n // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    soft = smooth_targets(device)
    os.makedirs(CKPT, exist_ok=True)
    out = os.path.join(CKPT, args.out)
    tag = args.tag or "bc_" + os.path.splitext(os.path.basename(args.out))[0]
    tb = M.run_writer(tag, args, {"architecture": net.cfg, "parameters": M.count_parameters(net), "held_out": held,
                                  "houses_train": n, "houses_held_out": n_val})
    started = time.time()

    def batch(tensors, idx):
        obs, act, buy, ret, mask = (x[idx] for x in tensors)                  # gathered on the CPU
        t = int(mask.sum(1).max().item())
        obs, act, buy, ret, mask = (x[:, :t].to(device, non_blocking=True) for x in (obs, act, buy, ret, mask))
        return (obs.float().transpose(0, 1), act.transpose(0, 1), buy.transpose(0, 1),
                ret.transpose(0, 1), mask.transpose(0, 1))

    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(n)
        seen = Totals()
        for at in range(0, n - args.batch + 1, args.batch):
            loss, sums = bc_loss(M, net, *batch(data, order[at:at + args.batch]), soft)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            seen.add(sums)
        net.eval()
        held_out = Totals()
        with torch.no_grad():
            for at in range(0, n_val, args.batch):
                _, sums = bc_loss(M, net, *batch(val, torch.arange(at, min(n_val, at + args.batch))), soft)
                held_out.add(sums)
        tr, ho = seen.result(), held_out.result()
        acc = ho["acc"]
        vram, rss = M.peak_memory(device)
        lr = opt.param_groups[0]["lr"]
        print(f"epoch {epoch}: held-out exact-match " + " ".join(f"{name} {a:.3f}" for name, a in zip(HEAD_NAMES, acc))
              + f"; policy loss above the label-smoothing floor: train {tr['excess']:.3f}, held-out {ho['excess']:.3f} "
              f"(floor {ho['floor']:.3f}); loss train {tr['loss']:.3f}, held-out {ho['loss']:.3f}, value loss {ho['value']:.3f}, "
              f"lr {lr:.2e}, peak vram {vram:.1f} GB, peak rss {rss:.1f} GB ({time.time() - started:.0f}s)", flush=True)
        scalars = {"loss/train": tr["loss"], "loss/held_out": ho["loss"], "loss/train_excess_over_floor": tr["excess"],
                   "loss/held_out_excess_over_floor": ho["excess"], "loss/smoothing_floor": ho["floor"],
                   "value_loss/train": tr["value"], "value_loss/held_out": ho["value"], "learning_rate": lr,
                   "memory/peak_vram_gb": vram, "memory/peak_rss_gb": rss, "seconds": time.time() - started}
        for i, name in enumerate(HEAD_NAMES):
            scalars[f"accuracy_held_out/{name}"] = float(acc[i])
            scalars[f"accuracy_train/{name}"] = float(tr["acc"][i])
            scalars[f"excess_held_out/{name}"] = float(ho["excess_head"][i])
        for name, x in scalars.items():
            tb.add_scalar(name, x, epoch)
        tb.flush()
        torch.save(M.checkpoint(net, epoch=epoch, held_out={"accuracy": acc.tolist(), "excess": ho["excess"]}), out)
    tb.close()
    print(f"written {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--games", type=int, default=600)
    g.add_argument("--seed", type=int, default=2 * 10 ** 6)
    g.add_argument("--workers", type=int, default=40)
    g.add_argument("--prefix", default="teacher")
    g.add_argument("--student", help="checkpoint of a network that plays while the rule bot advises (DAgger)")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=48)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--device", default="cuda:1")
    t.add_argument("--allow-gpu0", action="store_true", help="GPU 0 drives the desktop; refused without this")
    t.add_argument("--vram-gb", type=float, default=10.0, help="cap on this process's GPU memory")
    t.add_argument("--no-pin", action="store_true", help="keep the dataset in ordinary (not page-locked) memory")
    t.add_argument("--data", default="teacher", help="comma-separated data file prefixes")
    t.add_argument("--holdout", type=float, default=0.05, help="share of the data files held out (whole files, at least one)")
    t.add_argument("--init", help="checkpoint to continue from (its architecture is used; --width/--norm are ignored)")
    t.add_argument("--width", type=float, default=1.0, help="multiplier for the embedding and core sizes")
    t.add_argument("--norm", action="store_true", help="no ReLU at the end of the entity encoders, LayerNorm before the GRU")
    t.add_argument("--out", default="bc.pt")
    t.add_argument("--tag", help="TensorBoard run name under runs/ (default: bc_<name of --out>)")
    args = ap.parse_args()
    generate(args) if args.cmd == "generate" else train(args)


if __name__ == "__main__":
    main()
