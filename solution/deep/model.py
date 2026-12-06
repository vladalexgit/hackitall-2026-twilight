"""The agent's neural network.

Shape (AlphaStar / OpenAI Five in miniature):
  entity encoders - small MLPs for the house's own outposts, every outpost on the map,
                    every drill, and the house's live contracts;
  attention       - each own outpost attends over all outposts (who shares its tribes,
                    how their ratings move); contracts are pooled per own outpost;
                    outposts and drills are also pooled into a map summary;
  core            - a GRU that carries memory from tick to tick (rivals' prices are
                    hidden and can only be inferred over time);
  heads           - per own outpost: price, supply target, cancel, contract length,
                    drill (a pointer over the drill entities) and offer premium;
                    plus one value estimate per house.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import env as E

EMB, HID, CT = 128, 256, 64
NEG = -1e9


DEFAULT_CFG = {"width": 1.0, "norm": False}


def mlp(n_in, n_hidden, n_out, last_relu=True):
    # the trailing ReLU has no parameters, so leaving it out does not change the state_dict keys
    layers = [nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_out)]
    return nn.Sequential(*(layers + [nn.ReLU()] if last_relu else layers))


def make_cfg(cfg=None):
    """Architecture settings with defaults filled in. Old checkpoints have none: width 1, no norm."""
    out = dict(DEFAULT_CFG)
    out.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT_CFG and v is not None})
    out["width"], out["norm"] = float(out["width"]), bool(out["norm"])
    return out


def sizes(width):
    """(EMB, HID) for a width multiplier; EMB stays divisible by the 4 attention heads."""
    return max(4, 4 * int(round(EMB * width / 4))), max(4, 4 * int(round(HID * width / 4)))


def split_checkpoint(state):
    """(state_dict, cfg) from either a full checkpoint dict {"model": ..., "cfg": ...} or a bare state_dict.

    Without a stored cfg the architecture is read off the weights themselves (GRU size -> width,
    presence of the pre-GRU LayerNorm -> norm), so a caller that strips the checkpoint down to
    state["model"] still gets the right network.
    """
    cfg = None
    if isinstance(state, dict) and "model" in state and not torch.is_tensor(state["model"]):
        cfg = state.get("cfg")
        state = state["model"]
    if cfg is None:
        cfg = {"width": state["gru.weight_hh_l0"].shape[1] / HID, "norm": "pre_norm.weight" in state}
    return state, make_cfg(cfg)


def load_net(state, device=None):
    """A Net built for, and loaded from, a checkpoint dict or bare state_dict."""
    sd, cfg = split_checkpoint(state)
    net = Net(cfg)
    net.load_state_dict(sd)
    return net if device is None else net.to(device)


def checkpoint(net, **extra):
    """What to torch.save: weights plus the architecture settings needed to rebuild the network."""
    return dict({"model": net.state_dict(), "cfg": dict(net.cfg)}, **extra)


class Net(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = make_cfg(cfg)
        EMB, HID = sizes(self.cfg["width"])
        self.emb, self.hid = EMB, HID
        norm = self.cfg["norm"]
        self.g_enc = nn.Sequential(nn.Linear(E.G, EMB), nn.ReLU())
        self.s_enc = mlp(E.S, EMB, EMB, not norm)
        self.o_enc = mlp(E.O, EMB, EMB, not norm)
        self.d_enc = mlp(E.DR, EMB, EMB, not norm)
        self.c_enc = mlp(E.C, CT, CT, not norm)
        self.attn = nn.MultiheadAttention(EMB, 4, batch_first=True)
        ctx = EMB + EMB + 2 * CT
        self.ctx = ctx
        self.core_in = nn.Sequential(nn.Linear(EMB + E.NS * ctx + EMB + 2 * EMB, HID), nn.ReLU())
        if norm:
            self.pre_norm = nn.LayerNorm(HID)
        self.gru = nn.GRU(HID, HID)
        self.slot = nn.Sequential(nn.Linear(HID + ctx, HID), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(HID, n) for n in (E.N_PRICE, E.N_SUP, E.N_CANCEL, E.N_LEN, EMB, E.N_PREM)])
        self.value = nn.Sequential(nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))
        self.register_buffer("abs_len", torch.tensor(E.ABS_LEN, dtype=torch.float32))

    def forward(self, obs, h0=None, detach_value=False):
        """obs [T, B, OBS], h0 [B, HID] or None -> (logits: list of 6 tensors [T, B, NS, n], value [T, B], h [B, HID])

        detach_value: the value head reads the core's output without sending gradients back into it
        (value-only training that must not move the policy).
        """
        T, B, _ = obs.shape
        EMB, HID = self.emb, self.hid
        x = obs.reshape(T * B, E.OBS)
        g = x[:, E.OFF_G:E.OFF_S]
        s = x[:, E.OFF_S:E.OFF_O].reshape(-1, E.NS, E.S)
        o = x[:, E.OFF_O:E.OFF_D].reshape(-1, E.NO, E.O)
        d = x[:, E.OFF_D:E.OFF_C].reshape(-1, E.ND, E.DR)
        c = x[:, E.OFF_C:].reshape(-1, E.NC, E.C)
        o_mask, d_mask = o[:, :, 0] > 0.5, d[:, :, 0] > 0.5
        ge, se, oe, de, ce = self.g_enc(g), self.s_enc(s), self.o_enc(o), self.d_enc(d), self.c_enc(c)
        att, _ = self.attn(se, oe, oe, key_padding_mask=~o_mask, need_weights=False)
        w = c[:, :, 1:3] * c[:, :, 0:1]                                   # [N, NC, NS] contract belongs to slot
        count = w.sum(1)                                                  # [N, NS]
        c_mean = torch.einsum("ncs,nce->nse", w, ce) / count.clamp(min=1.0).unsqueeze(-1)
        c_max = (ce.unsqueeze(2) + (w.unsqueeze(-1) - 1.0) * 1e4).amax(1) * (count > 0).unsqueeze(-1)
        ctx = torch.cat([se, att, c_mean, c_max], -1)                     # [N, NS, ctx]
        om = o_mask.unsqueeze(-1).float()
        dm = d_mask.unsqueeze(-1).float()
        o_pool = (oe * om).sum(1) / om.sum(1).clamp(min=1.0)
        d_pool = (de * dm).sum(1) / dm.sum(1).clamp(min=1.0)
        d_top = (de + (dm - 1.0) * 1e4).amax(1)
        if self.cfg["norm"]:
            d_top = d_top * (dm.sum(1) > 0)          # no drill at all: zeros, not -1e4 (kept as it was for old networks)
        core = self.core_in(torch.cat([ge, ctx.reshape(-1, E.NS * self.ctx), o_pool, d_pool, d_top], -1))
        if self.cfg["norm"]:
            core = self.pre_norm(core)
        out, h = self.gru(core.reshape(T, B, HID), None if h0 is None else h0.unsqueeze(0))
        out = out.reshape(T * B, HID)
        z = self.slot(torch.cat([out.unsqueeze(1).expand(-1, E.NS, -1), ctx], -1))   # [N, NS, HID]
        logits = []
        for i, head in enumerate(self.heads):
            y = head(z)
            if i == E.H_DRILL:
                y = torch.einsum("nse,nde->nsd", y, de) / EMB ** 0.5
                y = y.masked_fill(~d_mask.unsqueeze(1), NEG)
            elif i == E.H_LEN:
                longest = torch.round(g[:, 6] * 50.0)
                ok = self.abs_len.unsqueeze(0) <= longest.unsqueeze(1)                # [N, 14]
                ok = torch.cat([ok, torch.ones_like(ok[:, :1])], 1)
                y = y.masked_fill(~ok.unsqueeze(1), NEG)
            logits.append(y.reshape(T, B, E.NS, -1))
        value = self.value(out.detach() if detach_value else out).reshape(T, B)
        return logits, value, h.squeeze(0)


def present(obs):
    """[..., NS] 1.0 where the house owns an outpost in that slot."""
    return obs[..., E.OFF_S:E.OFF_O].reshape(*obs.shape[:-1], E.NS, E.S)[..., 0]


def head_weights(obs, buy):
    """[..., NS, 6] which choices count: all for an owned outpost, the purchase details only when buying."""
    own = present(obs).unsqueeze(-1)
    b = buy.float().unsqueeze(-1)
    ones = torch.ones_like(b)
    return own * torch.cat([ones, ones, ones, b, b, b], -1)


def log_probs(logits, act):
    """Per-choice log-probability of the actions taken: [..., NS, 6]."""
    return torch.stack([F.log_softmax(y, -1).gather(-1, act[..., i:i + 1].long()).squeeze(-1)
                        for i, y in enumerate(logits)], -1)


def entropies(logits):
    out = []
    for y in logits:
        lp = F.log_softmax(y, -1)
        out.append(-(lp.exp() * lp.clamp(min=-50)).sum(-1))
    return torch.stack(out, -1)


class Actor:
    """A network used to play (on the CPU, inside a rollout worker)."""

    def __init__(self, state=None, cfg=None):
        """state: None (random weights), a bare state_dict, or a full checkpoint dict with "model" (and "cfg")."""
        if state is None:
            self.net = Net(cfg)
        elif cfg is not None:
            self.net = Net(cfg)
            self.net.load_state_dict(state["model"] if "model" in state and not torch.is_tensor(state["model"]) else state)
        else:
            self.net = load_net(state)
        self.net.eval()

    @torch.no_grad()
    def act(self, obs, h, greedy=False):
        x = torch.from_numpy(obs).unsqueeze(0)
        logits, value, h_new = self.net(x, None if h is None else torch.from_numpy(h))
        acts, lps = [], []
        for y in logits:
            y = y[0]
            lp = F.log_softmax(y, -1)
            a = y.argmax(-1) if greedy else torch.distributions.Categorical(logits=y).sample()
            acts.append(a)
            lps.append(lp.gather(-1, a.unsqueeze(-1)).squeeze(-1))
        return (torch.stack(acts, -1).numpy(), torch.stack(lps, -1).numpy().astype(np.float32),
                value[0].numpy(), h_new.numpy())


def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


# ---------------------------------------------------------------- shared by the trainers (bc.py, train.py)

def setup_device(name, allow_gpu0=False, vram_gb=10.0):
    """The torch device for a trainer. cuda:0 drives the desktop: refused unless explicitly allowed.

    Also caps this process's GPU memory at `vram_gb` (allocations beyond it raise out-of-memory
    instead of taking the machine down).
    """
    if not torch.cuda.is_available() or name == "cpu":
        return torch.device("cpu")
    device = torch.device(name)
    index = device.index if device.index is not None else 0
    if device.type == "cuda" and index == 0 and not allow_gpu0:
        raise SystemExit(f"--device {name} is GPU 0, which drives the desktop; use cuda:1 or pass --allow-gpu0")
    device = torch.device("cuda", index)
    total = torch.cuda.get_device_properties(index).total_memory
    if vram_gb and vram_gb > 0:
        torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb * 2 ** 30 / total), index)
    return device


def peak_memory(device):
    """(peak GPU memory allocated by this process in GB, peak resident memory of this process in GB)."""
    import resource
    vram = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
    return vram, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # Linux: ru_maxrss is in kB


def git_commit():
    import os
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def run_writer(tag, args, extra=None):
    """TensorBoard writer for runs/<tag>/, with the settings and the git commit written as text."""
    import os
    from torch.utils.tensorboard import SummaryWriter
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", tag)
    writer = SummaryWriter(path)
    settings = dict(vars(args), **(extra or {}))
    commit = git_commit()
    writer.add_text("settings", "\n".join(f"    {k} = {v}" for k, v in sorted(settings.items())), 0)
    writer.add_text("git_commit", commit, 0)
    writer.flush()
    print(f"tensorboard: {path}; git commit {commit}; settings {settings}", flush=True)
    return writer
