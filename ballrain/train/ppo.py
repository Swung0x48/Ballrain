"""PPO pieces: actor-critic MLP, running observation normalisation, GAE over worker chunks, the clipped update.

A chunk is T consecutive steps of one worker (ballrain.train.worker): obs (normalised as the worker saw them),
raw obs, actions, behaviour log-probs and values, rewards, terminated / truncated flags, the value of the final
observation of a truncated step (bootstrap) and the value of the observation after the last step (bootstrap at
the chunk end). Terminated (BallOff, LevelFinish, GameOver) bootstraps 0; truncated (frame cap, stall, crash)
bootstraps the value of its final observation. Off-policy chunks (the volunteer pool) get V-trace targets instead of
GAE (vtrace) and are clipped around the policy at the start of the update (decoupled PPO: their "logp" in the batch is
the proximal policy's, the behaviour policy enters through the truncated importance weights of vtrace).
"""
from __future__ import annotations

import copy
import threading

import numpy as np
import torch
from torch import nn

_TLS = threading.local()
_GPU_RMS_CACHE_MAX = 16


def _rms_stats_cpu(rms: dict):
    """Mutation-safe per-thread cache of (mean32, inv_std32, mean4_64, inv_std4_64) for normalize()."""
    m_raw, v_raw = rms["mean"], rms["var"]
    if isinstance(m_raw, np.ndarray) and isinstance(v_raw, np.ndarray):
        mb = m_raw.tobytes()
        vb = v_raw.tobytes()
        c = getattr(_TLS, "rms_cpu", None)
        if c is not None and c[0] is m_raw and c[1] is v_raw and c[2] == mb and c[3] == vb:
            return c[4], c[5], c[6], c[7]
        mean64 = np.asarray(m_raw, np.float64)
        inv_std64 = 1.0 / np.sqrt(np.asarray(v_raw, np.float64) + 1e-8)
        m32 = mean64.astype(np.float32)
        is32 = inv_std64.astype(np.float32)
        k = min(4, mean64.shape[-1]) if mean64.ndim >= 1 and mean64.shape[-1] > 0 else 0
        m4 = mean64[..., :k].copy() if k else None
        is4 = inv_std64[..., :k].copy() if k else None
        _TLS.rms_cpu = (m_raw, v_raw, mb, vb, m32, is32, m4, is4)
        return m32, is32, m4, is4
    mean64 = np.asarray(m_raw, np.float64)
    inv_std64 = 1.0 / np.sqrt(np.asarray(v_raw, np.float64) + 1e-8)
    m32 = mean64.astype(np.float32)
    is32 = inv_std64.astype(np.float32)
    k = min(4, mean64.shape[-1]) if mean64.ndim >= 1 and mean64.shape[-1] > 0 else 0
    m4 = mean64[..., :k] if k else None
    is4 = inv_std64[..., :k] if k else None
    return m32, is32, m4, is4


def _rms_stats_device(rms: dict, dev: torch.device):
    """Mutation-safe per-thread bounded cache of (dm32, di32, dm4_64, di4_64, m4_np, is4_np) on dev."""
    m_raw, v_raw = rms["mean"], rms["var"]
    use_cache = isinstance(m_raw, np.ndarray) and isinstance(v_raw, np.ndarray)
    if use_cache:
        mb = m_raw.tobytes()
        vb = v_raw.tobytes()
        key = (dev, id(m_raw), id(v_raw))
        cache = getattr(_TLS, "rms_dev", None)
        if cache is None:
            cache = {}
            _TLS.rms_dev = cache
        c = cache.get(key)
        if c is not None and c[0] is m_raw and c[1] is v_raw and c[2] == mb and c[3] == vb:
            return c[4], c[5], c[6], c[7], c[8], c[9]
    mean64 = np.asarray(m_raw, np.float64)
    inv_std64 = 1.0 / np.sqrt(np.asarray(v_raw, np.float64) + 1e-8)
    dm = torch.as_tensor(mean64.astype(np.float32), dtype=torch.float32, device=dev)
    di = torch.as_tensor(inv_std64.astype(np.float32), dtype=torch.float32, device=dev)
    k = min(4, mean64.shape[-1]) if mean64.ndim >= 1 and mean64.shape[-1] > 0 else 0
    m4_np = mean64[..., :k].copy() if k else None
    is4_np = inv_std64[..., :k].copy() if k else None
    if k and dev.type != "mps":
        dm4 = torch.as_tensor(m4_np, dtype=torch.float64, device=dev)
        di4 = torch.as_tensor(is4_np, dtype=torch.float64, device=dev)
    else:
        dm4 = di4 = None
    if use_cache:
        if len(cache) >= _GPU_RMS_CACHE_MAX:
            cache.pop(next(iter(cache)))
        cache[key] = (m_raw, v_raw, mb, vb, dm, di, dm4, di4, m4_np, is4_np)
    return dm, di, dm4, di4, m4_np, is4_np


class RunningMeanStd:
    """Parallel (Chan et al.) running mean / variance, float64."""

    def __init__(self, shape, eps: float = 1e-4):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = eps

    def _merge(self, bm: np.ndarray, bv: np.ndarray, bc: int) -> None:
        d = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + d * bc / tot
        m2 = self.var * self.count + bv * bc + d * d * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float64)
        self._merge(x.mean(0), x.var(0), x.shape[0])

    def update_tensor(self, x: torch.Tensor) -> None:
        """Update running stats from a tensor; computes float64 mean/var on CUDA to avoid CPU bottleneck."""
        if x.device.type == "cuda":
            with torch.no_grad():
                x64 = x.to(dtype=torch.float64)
                bm_t = x64.mean(0)
                bv_t = (x64 - bm_t).square_().mean(0)
                bm = bm_t.cpu().numpy()
                bv = bv_t.cpu().numpy()
            self._merge(bm, bv, int(x.shape[0]))
        else:
            self.update(x.detach().cpu().numpy())

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = np.asarray(d["mean"], np.float64), np.asarray(d["var"], np.float64), float(d["count"])


def normalize(x: np.ndarray, rms: dict, clip: float = 10.0) -> np.ndarray:
    m32, is32, m4, is4 = _rms_stats_cpu(rms)
    x32 = np.asarray(x, np.float32)
    out = x32 - m32
    out *= is32
    if out.ndim >= 1 and out.shape[-1] > 0:
        k = min(4, out.shape[-1])
        out[..., :k] = np.clip((np.asarray(x[..., :k], np.float64) - m4) * is4,
                               -clip, clip).astype(np.float32)
    np.clip(out, -clip, clip, out=out)
    return out


def rms_stats_tensors(rms: dict, dev: torch.device):
    """Return cached (dm32, di32, dm4_64, di4_64, m4_np, is4_np) tensors on `dev` for normalize_tensor."""
    return _rms_stats_device(rms, dev)


def normalize_tensor(x: torch.Tensor, rms: dict, clip: float = 10.0, stats=None) -> torch.Tensor:
    dev = x.device
    dm, di, dm4, di4, m4_np, is4_np = _rms_stats_device(rms, dev) if stats is None else stats
    if x.dtype == torch.float32:
        out = x.sub(dm)
    else:
        out = x.to(dtype=torch.float32).sub_(dm)
    out.mul_(di).clamp_(-clip, clip)
    if out.dim() >= 1 and out.shape[-1] > 0:
        k = min(4, out.shape[-1])
        if dev.type != "mps":
            out[..., :k] = x[..., :k].to(dtype=torch.float64).sub_(dm4).mul_(di4).clamp_(-clip, clip).to(dtype=torch.float32)
        else:
            x4 = x[..., :k].detach().cpu().numpy().astype(np.float64)
            out[..., :k] = torch.as_tensor(
                np.clip((x4 - m4_np) * is4_np, -clip, clip).astype(np.float32),
                device=dev,
            )
    return out


_ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "leaky_relu": nn.LeakyReLU,
}


def _mlp(n_in, hidden, n_out, act, out_gain, layer_norm: bool = False):
    layers, d = [], n_in
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    out = nn.Linear(d, n_out)
    nn.init.orthogonal_(out.weight, out_gain)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class ActorCritic(nn.Module):
    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden=(256, 256),
        act: str = "tanh",
        actor_heads: str = "single",
        layer_norm: bool = False,
    ):
        super().__init__()
        if act not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation {act!r}; expected one of {tuple(_ACTIVATIONS)}")
        a = _ACTIVATIONS[act]
        self.act_name = act
        self.layer_norm = bool(layer_norm)
        self.pi = _mlp(n_obs, hidden, n_act, a, 0.01, layer_norm=self.layer_norm)
        self.v = _mlp(n_obs, hidden, 1, a, 1.0, layer_norm=self.layer_norm)

        if actor_heads not in ("single", "ball_type"):
            raise ValueError(f"unsupported actor_heads {actor_heads!r}")
        self.actor_heads = actor_heads
        if actor_heads == "ball_type":
            if n_obs < 4:
                raise ValueError("ball_type needs observation columns 1:4")
            # Head zero stays at its legacy name; append parameters AFTER the critic for Adam migration.
            self.extra_heads = nn.ModuleList(copy.deepcopy(self.pi[-1]) for _ in range(2))

    @staticmethod
    def context(x):
        # make_layout always begins with valid, ball_type[3]. RMS of a binary column
        # preserves the sign: a present bit is positive, absent bits nonpositive.
        strength, index = x[..., 1:4].max(dim=-1)
        return torch.where(strength > 0, index, 0)

    def actor_logits(self, x, ctx=None, active=None):
        """Actor logits only (skips critic self.v).

        When active is provided (tuple of active head indices in {0, 1, 2}) or when gradients are
        disabled, avoids ctx.unique().tolist() CPU-GPU synchronization while preserving exact
        ball_type routing and unused-head grad=None semantics during training.
        On CUDA, packs active heads into a single Linear GEMM + gather.
        """
        if self.actor_heads == "single":
            return self.pi(x)
        ctx = self.context(x) if ctx is None else ctx
        h = self.pi[:-1](x)
        heads = (self.pi[-1], *self.extra_heads)
        if active is None:
            if not torch.is_grad_enabled():
                if x.is_cuda:
                    out_n = heads[0].out_features
                    wp = torch.cat([heads[0].weight, heads[1].weight, heads[2].weight], dim=0)
                    bp = torch.cat([heads[0].bias, heads[1].bias, heads[2].bias], dim=0)
                    l3 = nn.functional.linear(h, wp, bp).view(*h.shape[:-1], 3, out_n)
                    return l3.gather(-2, ctx[..., None, None].expand(*h.shape[:-1], 1, out_n)).squeeze(-2)
                logits = heads[0](h)
                logits = torch.where((ctx == 1).unsqueeze(-1), heads[1](h), logits)
                logits = torch.where((ctx == 2).unsqueeze(-1), heads[2](h), logits)
                return logits
            # Keep the dense GEMM shape identical to legacy. Do not even call unused
            # heads: grad=None means Adam skips their moments as well as their weights.
            active = ctx.unique().tolist()
        if not active:
            return heads[0](h)
        if x.is_cuda and len(active) == 3:
            out_n = heads[0].out_features
            wp = torch.cat([heads[0].weight, heads[1].weight, heads[2].weight], dim=0)
            bp = torch.cat([heads[0].bias, heads[1].bias, heads[2].bias], dim=0)
            l3 = nn.functional.linear(h, wp, bp).view(*h.shape[:-1], 3, out_n)
            return l3.gather(-2, ctx[..., None, None].expand(*h.shape[:-1], 1, out_n)).squeeze(-2)
        if x.is_cuda and len(active) == 2:
            i0, i1 = active[0], active[1]
            out_n = heads[0].out_features
            wp = torch.cat([heads[i0].weight, heads[i1].weight], dim=0)
            bp = torch.cat([heads[i0].bias, heads[i1].bias], dim=0)
            l2 = nn.functional.linear(h, wp, bp).view(*h.shape[:-1], 2, out_n)
            sel = (ctx == i1).to(torch.long)
            return l2.gather(-2, sel[..., None, None].expand(*h.shape[:-1], 1, out_n)).squeeze(-2)
        logits = heads[active[0]](h)
        for i in active[1:]:
            logits = torch.where((ctx == i).unsqueeze(-1), heads[i](h), logits)
        return logits

    def forward(self, x):
        return self.actor_logits(x), self.v(x).squeeze(-1)

    @torch.no_grad()
    def act(self, x: np.ndarray, temperature: float = 1.0, greedy: bool = False, gen=None):
        """x: (n_obs,) or (B, n_obs) normalised. Returns (actions, logp, values) as numpy (behaviour log-probs
        of the temperature-1 policy are only meaningful for temperature 1)."""
        t = torch.as_tensor(x, dtype=torch.float32)
        single = t.dim() == 1
        if single:
            t = t[None]
        logits, v = self(t)
        if greedy:
            a = logits.argmax(-1)
        else:
            probs = torch.softmax(logits / max(temperature, 1e-6), -1)
            a = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        logp = torch.log_softmax(logits, -1).gather(-1, a[:, None]).squeeze(-1)
        out = a.numpy(), logp.numpy(), v.numpy()
        return tuple(o[0] for o in out) if single else out

    @torch.no_grad()
    def value(self, x: np.ndarray) -> float:
        return float(self.v(torch.as_tensor(x, dtype=torch.float32)[None]).squeeze())


class NumpyPolicy:
    """The worker's per-step policy without torch (2026-11-26): ActorCritic's forward for one observation in numpy
    float32 (torch's per-call overhead was ~0.4 ms of a ~3.3 ms worker step for a 330 -> 256 -> 256 network).
    Same layers, same head choice (ball_type: the head of the largest of columns 1:4 when it is positive, else 0;
    ties to the first, like torch.max), sampling from the softmax with the worker's numpy generator. Not bit-identical
    to torch (float32 summation order), so the logp it reports differs from the learner's by ~1e-7 at most."""

    def __init__(self, model: ActorCritic):
        self.heads_mode = model.actor_heads
        self.refresh(model)

    @staticmethod
    def _extract_layers(seq):
        mods = list(seq)
        layers = []
        for i, m in enumerate(mods):
            if isinstance(m, nn.Linear):
                w = m.weight.detach().cpu().numpy().astype(np.float32).T.copy()
                b = m.bias.detach().cpu().numpy().astype(np.float32)
                ln_w = ln_b = None
                ln_eps = 1e-5
                if i + 1 < len(mods) and isinstance(mods[i + 1], nn.LayerNorm):
                    ln = mods[i + 1]
                    ln_w = ln.weight.detach().cpu().numpy().astype(np.float32) if ln.weight is not None else None
                    ln_b = ln.bias.detach().cpu().numpy().astype(np.float32) if ln.bias is not None else None
                    ln_eps = float(ln.eps)
                layers.append((w, b, ln_w, ln_b, ln_eps))
        return layers

    def refresh(self, model: ActorCritic):
        def lin(m):
            return (m.weight.detach().cpu().numpy().astype(np.float32).T.copy(),
                    m.bias.detach().cpu().numpy().astype(np.float32))

        act_mod = next((m for m in model.pi[:-1] if isinstance(m, (nn.Tanh, nn.ReLU, nn.SiLU, nn.LeakyReLU))), None)
        if isinstance(act_mod, nn.Tanh):
            self.act_name = "tanh"
        elif isinstance(act_mod, nn.SiLU):
            self.act_name = "silu"
        elif isinstance(act_mod, nn.LeakyReLU):
            self.act_name = "leaky_relu"
        else:
            self.act_name = "relu"
        self.tanh = self.act_name == "tanh"
        self.pi_hidden = self._extract_layers(model.pi[:-1])
        self.pi_heads = [lin(model.pi[-1])] + ([lin(h) for h in model.extra_heads] if self.heads_mode == "ball_type" else [])
        self.v_hidden = self._extract_layers(model.v[:-1])
        self.v_out = lin(model.v[-1])

    def _hidden(self, x, layers):
        for w, b, ln_w, ln_b, ln_eps in layers:
            x = x @ w + b
            if ln_w is not None:
                mean = x.mean(axis=-1, keepdims=True)
                var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
                x = (x - mean) / np.sqrt(var + np.float32(ln_eps)) * ln_w
                if ln_b is not None:
                    x = x + ln_b
            if self.act_name == "tanh":
                np.tanh(x, out=x)
            elif self.act_name == "relu":
                np.maximum(x, 0, out=x)
            elif self.act_name == "silu":
                x = x / (np.float32(1.0) + np.exp(-np.clip(x, -80.0, 80.0)))
            elif self.act_name == "leaky_relu":
                x = np.where(x > 0, x, np.float32(0.01) * x)
        return x

    def logits(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        k = 0
        if self.heads_mode == "ball_type":
            k = int(np.argmax(x[1:4]))
            if not x[1 + k] > 0:
                k = 0
        W, b = self.pi_heads[k]
        return self._hidden(x, self.pi_hidden) @ W + b

    def value(self, x: np.ndarray) -> float:
        W, b = self.v_out
        return float((self._hidden(np.asarray(x, np.float32), self.v_hidden) @ W + b)[0])

    def act(self, x: np.ndarray, rng: np.random.Generator):
        """One observation (normalised): (action, logp, value) like ActorCritic.act at temperature 1."""
        x32 = np.asarray(x, np.float32)
        z = self.logits(x32).astype(np.float64)
        z -= z.max()
        lse = np.log(np.exp(z).sum())
        logp_all = z - lse
        p = np.exp(logp_all)
        a = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right"))
        a = min(a, len(p) - 1)
        return a, np.float32(logp_all[a]), np.float32(self.value(x32))


@torch.no_grad()
def actor_health_metrics(model: ActorCritic, obs_norm, max_rows: int = 2048) -> dict[str, float]:
    """Compute actor saturation / dead-unit, weight-norm, logit-L2 and action-margin diagnostics."""
    was_training = model.training
    model.eval()
    try:
        dev = next(model.parameters()).device
        if torch.is_tensor(obs_norm):
            x = obs_norm[:max_rows].to(device=dev, dtype=torch.float32)
        else:
            x = torch.as_tensor(np.asarray(obs_norm[:max_rows], dtype=np.float32), dtype=torch.float32, device=dev)
        if x.numel() == 0:
            return {}
        out: dict[str, float] = {}
        h = x
        lin_idx = 0
        act_idx = 0
        sat_vals: list[float] = []
        dead_vals: list[float] = []
        sq_sum = 0.0
        for m in model.pi[:-1]:
            if isinstance(m, nn.Linear):
                w = m.weight.detach()
                w2 = float((w * w).sum().item())
                out[f"actor_w_norm_l{lin_idx}"] = float(w2 ** 0.5)
                sq_sum += w2
                lin_idx += 1
            h = m(h)
            if isinstance(m, nn.Tanh):
                v = float((h.abs() > 0.99).float().mean().item())
                out[f"sat99_l{act_idx}"] = v
                sat_vals.append(v)
                act_idx += 1
            elif isinstance(m, (nn.ReLU, nn.SiLU, nn.LeakyReLU)):
                v = float((h.max(dim=0).values <= 0.0).float().mean().item())
                out[f"dead_relu_l{act_idx}"] = v
                dead_vals.append(v)
                act_idx += 1
        heads = [model.pi[-1]] + (list(model.extra_heads) if model.actor_heads == "ball_type" else [])
        head_norms = []
        for hd in heads:
            w = hd.weight.detach()
            w2 = float((w * w).sum().item())
            head_norms.append(float(w2 ** 0.5))
            sq_sum += w2
        out["actor_w_norm_out"] = float(np.mean(head_norms))
        out["actor_w_norm"] = float(sq_sum ** 0.5)
        if sat_vals:
            out["sat99"] = float(np.mean(sat_vals))
        if dead_vals:
            out["dead_relu"] = float(np.mean(dead_vals))
        logits = model.actor_logits(x)
        centered = logits - logits.mean(dim=-1, keepdim=True)
        out["logit_l2"] = float(centered.norm(dim=-1).median().item())
        if logits.shape[-1] >= 2:
            top2 = logits.topk(2, dim=-1).values
            out["margin_med"] = float((top2[:, 0] - top2[:, 1]).median().item())
        return out
    finally:
        model.train(was_training)


_GAE_CUDA_GRAPHS: dict = {}
_GAE_GRAPH_CACHE_MAX = 8


def _gae_block_scan_64(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    trunc_values: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    lam: float,
    reward_scale: float,
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized float64 parallel block-scan GAE over (C, T) trajectory tensors."""
    C, T = rewards.shape
    r = rewards.to(torch.float64) * reward_scale
    v = values.to(torch.float64)
    tv = trunc_values.to(torch.float64)
    lv = last_values.to(torch.float64).unsqueeze(1)
    v_next = torch.cat([v[:, 1:], lv], dim=1) if T > 1 else lv
    nv = torch.where(terminated, 0.0, torch.where(truncated, tv, v_next))
    delta = r + gamma * nv - v
    disc = torch.where(terminated | truncated, 0.0, gamma * lam)

    blk = min(block_size, T)
    rem = T % blk
    if rem:
        pad = blk - rem
        delta_p = nn.functional.pad(delta, (0, pad))
        disc_p = nn.functional.pad(disc, (0, pad))
        T_pad = T + pad
    else:
        delta_p = delta
        disc_p = disc
        T_pad = T
    K = T_pad // blk
    d_cols = delta_p.view(C, K, blk).unbind(2)
    g_cols = disc_p.view(C, K, blk).unbind(2)
    adv_cols = [None] * blk
    gain_cols = [None] * blk
    cur_a = d_cols[-1]
    cur_g = g_cols[-1]
    adv_cols[-1] = cur_a
    gain_cols[-1] = cur_g
    for j in range(blk - 2, -1, -1):
        cur_a = d_cols[j] + g_cols[j] * cur_a
        cur_g = g_cols[j] * cur_g
        adv_cols[j] = cur_a
        gain_cols[j] = cur_g
    local_adv = torch.stack(adv_cols, dim=2)
    if K > 1:
        local_gain = torch.stack(gain_cols, dim=2)
        blk_a = adv_cols[0].unbind(1)
        blk_g = gain_cols[0].unbind(1)
        carries = [None] * K
        c_acc = torch.zeros((C,), dtype=torch.float64, device=rewards.device)
        carries[-1] = c_acc
        for k in range(K - 2, -1, -1):
            c_acc = blk_a[k + 1] + blk_g[k + 1] * c_acc
            carries[k] = c_acc
        carry = torch.stack(carries, dim=1).unsqueeze(2)
        adv_64 = (local_adv + local_gain * carry).view(C, T_pad)[:, :T]
    else:
        adv_64 = local_adv.view(C, T_pad)[:, :T]
    ret_64 = adv_64 + v
    return adv_64.to(torch.float32), ret_64.to(torch.float32)


@torch.no_grad()
def gae_batch_gpu(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    trunc_values: torch.Tensor,
    last_values: torch.Tensor,
    gamma: float,
    lam: float,
    reward_scale: float = 1.0,
    block_size: int = 16,
    use_cuda_graph: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float64 block-scan GAE on GPU over (C, T) tensors, with CUDAGraph acceleration."""
    C, T = rewards.shape
    dev = rewards.device
    if C == 0 or T == 0:
        return torch.zeros((C, T), dtype=torch.float32, device=dev), torch.zeros((C, T), dtype=torch.float32, device=dev)
    if not use_cuda_graph or dev.type != "cuda":
        return _gae_block_scan_64(rewards, values, terminated, truncated, trunc_values, last_values,
                                  gamma, lam, reward_scale, block_size=block_size)
    key = (dev.index, C, T, float(gamma), float(lam), float(reward_scale), int(block_size))
    entry = _GAE_CUDA_GRAPHS.get(key)
    if entry is None:
        bufs = {
            "r": torch.empty((C, T), dtype=torch.float32, device=dev),
            "v": torch.empty((C, T), dtype=torch.float32, device=dev),
            "term": torch.empty((C, T), dtype=torch.bool, device=dev),
            "trunc": torch.empty((C, T), dtype=torch.bool, device=dev),
            "tv": torch.empty((C, T), dtype=torch.float32, device=dev),
            "lv": torch.empty((C,), dtype=torch.float32, device=dev),
            "adv": torch.empty((C, T), dtype=torch.float32, device=dev),
            "ret": torch.empty((C, T), dtype=torch.float32, device=dev),
        }
        bufs["r"].copy_(rewards)
        bufs["v"].copy_(values)
        bufs["term"].copy_(terminated)
        bufs["trunc"].copy_(truncated)
        bufs["tv"].copy_(trunc_values)
        bufs["lv"].copy_(last_values)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                a_t, r_t = _gae_block_scan_64(bufs["r"], bufs["v"], bufs["term"], bufs["trunc"], bufs["tv"],
                                              bufs["lv"], gamma, lam, reward_scale, block_size=block_size)
                bufs["adv"].copy_(a_t)
                bufs["ret"].copy_(r_t)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                a_t, r_t = _gae_block_scan_64(bufs["r"], bufs["v"], bufs["term"], bufs["trunc"], bufs["tv"],
                                              bufs["lv"], gamma, lam, reward_scale, block_size=block_size)
                bufs["adv"].copy_(a_t)
                bufs["ret"].copy_(r_t)
        torch.cuda.current_stream(dev).wait_stream(s)
        if len(_GAE_CUDA_GRAPHS) >= _GAE_GRAPH_CACHE_MAX:
            _GAE_CUDA_GRAPHS.pop(next(iter(_GAE_CUDA_GRAPHS)))
        entry = (g, bufs)
        _GAE_CUDA_GRAPHS[key] = entry
    else:
        g, bufs = entry
        bufs["r"].copy_(rewards)
        bufs["v"].copy_(values)
        bufs["term"].copy_(terminated)
        bufs["trunc"].copy_(truncated)
        bufs["tv"].copy_(trunc_values)
        bufs["lv"].copy_(last_values)
        g.replay()
    return bufs["adv"].clone(), bufs["ret"].clone()


def gae(chunk: dict, gamma: float, lam: float, reward_scale: float = 1.0):
    """Advantages and returns of one chunk (arrays of length T)."""
    r = chunk["rewards"].astype(np.float64) * reward_scale
    v = chunk["values"].astype(np.float64)
    term = np.asarray(chunk["terminated"], dtype=bool)
    trunc = np.asarray(chunk["truncated"], dtype=bool)
    tv = chunk["trunc_values"].astype(np.float64)
    T = len(r)
    if T == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    v_next = np.empty(T, np.float64)
    if T > 1:
        v_next[:-1] = v[1:]
    v_next[-1] = float(chunk["last_value"])
    nv = np.where(term, 0.0, np.where(trunc, tv, v_next))
    delta = (r + gamma * nv - v).tolist()
    disc = np.where(term | trunc, 0.0, gamma * lam).tolist()
    adv = [0.0] * T
    last = 0.0
    for t in range(T - 1, -1, -1):
        last = delta[t] + disc[t] * last
        adv[t] = last
    adv_a = np.asarray(adv, np.float64)
    return adv_a.astype(np.float32), (adv_a + v).astype(np.float32)


def vtrace(chunk: dict, logp_cur, v_cur, v_last: float, gamma: float, lam: float, reward_scale: float = 1.0,
           rho_bar: float = 1.0, c_bar: float = 1.0):
    """V-trace (Espeholt et al. 2018, IMPALA) targets and policy-gradient advantages of one off-policy chunk (pool data:
    collected by an older policy version). logp_cur: log pi(a_t | x_t) of the policy at the start of this update (the
    proximal policy), v_cur: its values V(x_t), v_last: V of the row after the chunk. With the behaviour log-probs mu of
    the chunk: rho_t = min(rho_bar, pi / mu), c_t = lam * min(c_bar, pi / mu) (lam as in GAE);
        v_s = V(x_s) + delta_s + gamma c_s (v_{s+1} - V(x_{s+1})),  delta_s = rho_s (r_s + gamma V(x_{s+1}) - V(x_s));
        adv_s = rho_s (r_s + gamma v_{s+1} - V(x_s)).
    Terminated steps bootstrap 0, truncated ones V of the row after them (no trace across either). Returns (adv, v_s,
    rho) as float32 arrays. On-policy (pi = mu, rho_bar = c_bar = 1) v_s is GAE(lam)'s return with the current values;
    the advantage is IMPALA's (r_s + gamma v_{s+1} - V(x_s)), the form APPO-style learners use with PPO's clipping."""
    r = chunk["rewards"].astype(np.float64) * reward_scale
    v = np.asarray(v_cur, np.float64)
    T = len(r)
    if T == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    ratio = np.exp(np.asarray(logp_cur, np.float64) - chunk["logp"].astype(np.float64))
    rho = np.minimum(rho_bar, ratio)
    c = lam * np.minimum(c_bar, ratio)
    term, trunc = np.asarray(chunk["terminated"], bool), np.asarray(chunk["truncated"], bool)
    v_next = np.r_[v[1:], float(v_last)]
    nv = np.where(term, 0.0, v_next)
    cont = (~term & ~trunc).astype(np.float64)
    delta_l = (rho * (r + gamma * nv - v)).tolist()
    gc_l = (gamma * c * cont).tolist()
    acc = 0.0
    vs_v = [0.0] * T
    for t in range(T - 1, -1, -1):
        acc = delta_l[t] + gc_l[t] * acc
        vs_v[t] = acc
    vs = v + np.asarray(vs_v, np.float64)
    vs_next = np.where(term, 0.0, np.where(trunc, v_next, np.r_[vs[1:], float(v_last)]))
    adv = rho * (r + gamma * vs_next - v)
    return adv.astype(np.float32), vs.astype(np.float32), rho.astype(np.float32)


def _clip_grad_norm_fast(params: list[torch.Tensor], max_grad_norm: float, dev: torch.device) -> torch.Tensor:
    """Fast foreach L2 gradient clipping with minimal Python dispatch (CUDAGraph-capturable)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.zeros((), dtype=torch.float32, device=dev)
    norms = torch._foreach_norm(grads, 2.0)
    total = torch.linalg.vector_norm(torch.stack(norms), 2.0)
    clip_coef = torch.clamp(max_grad_norm / (total + 1e-6), max=1.0)
    torch._foreach_mul_(grads, clip_coef)
    return total


def _active_heads_cpu(parts: list[np.ndarray]) -> tuple[int, ...]:
    """Active ball_type head indices (sorted tuple subset of (0, 1, 2)) computed on CPU with zero CUDA sync."""
    present = [False, False, False]
    for arr in parts:
        if arr.size == 0:
            continue
        if not present[0] and (arr == 0).any():
            present[0] = True
        if not present[1] and (arr == 1).any():
            present[1] = True
        if not present[2] and (arr == 2).any():
            present[2] = True
        if present[0] and present[1] and present[2]:
            return (0, 1, 2)
    return tuple(i for i, ok in enumerate(present) if ok)


def _active_params(model: ActorCritic, active_heads: tuple[int, ...] | None, value_only: bool) -> list[torch.Tensor]:
    if value_only:
        return list(model.v.parameters())
    if model.actor_heads == "single":
        return list(model.parameters())
    heads = (model.pi[-1], *model.extra_heads)
    out = list(model.v.parameters()) + list(model.pi[:-1].parameters())
    for i in (active_heads if active_heads else (0,)):
        out.extend(heads[i].parameters())
    return out


def _opt_state_ptrs(opt, params: list[torch.Tensor]) -> tuple | None:
    """Return tuple of tensor data_ptrs for active parameters' Adam state, or None if any is uninitialized."""
    ptrs = []
    for p in params:
        st = opt.state.get(p)
        if not st:
            return None
        for k in sorted(st):
            v = st[k]
            if torch.is_tensor(v):
                ptrs.append((k, v.data_ptr(), v.shape, v.device.index))
    return tuple(ptrs)


@torch.no_grad()
def _capture_cuda_backup(model: ActorCritic, opt, params: list[torch.Tensor], dev: torch.device):
    """Pre-allocated GPU non-finite backup using torch._foreach_copy_ (zero deepcopy overhead)."""
    live_gpu = [p.detach() for p in params]
    cpu_bufs = []
    for b in model.buffers():
        if b.device == dev:
            live_gpu.append(b.detach())
        else:
            cpu_bufs.append((b, b.detach().clone()))
    present = set()
    cpu_state = []
    scalar_state = []
    for p in params:
        st = opt.state.get(p)
        if st:
            present.add(p)
            for sk, sv in st.items():
                if torch.is_tensor(sv):
                    if sv.device == dev:
                        live_gpu.append(sv.detach())
                    else:
                        cpu_state.append((p, sk, sv.detach().clone()))
                else:
                    scalar_state.append((p, sk, copy.deepcopy(sv)))
    ptrs = tuple((t.data_ptr(), t.shape, t.dtype) for t in live_gpu)
    bak_cache = getattr(opt, "_ppo_gpu_backup", None)
    if bak_cache is None or bak_cache[0] != ptrs:
        bak_gpu = [torch.empty_like(t) for t in live_gpu]
        bak_cache = (ptrs, bak_gpu)
        opt._ppo_gpu_backup = bak_cache
    else:
        bak_gpu = bak_cache[1]
    if live_gpu:
        torch._foreach_copy_(bak_gpu, live_gpu)
    return live_gpu, bak_gpu, present, cpu_bufs, cpu_state, scalar_state


@torch.no_grad()
def _restore_cuda_backup(opt, params: list[torch.Tensor], backup) -> None:
    live_gpu, bak_gpu, present, cpu_bufs, cpu_state, scalar_state = backup
    for p in params:
        if p not in present and p in opt.state:
            del opt.state[p]
    if live_gpu:
        torch._foreach_copy_(live_gpu, bak_gpu)
    for b, val in cpu_bufs:
        b.copy_(val)
    for p, sk, val in cpu_state:
        opt.state[p][sk].copy_(val)
    for p, sk, val in scalar_state:
        opt.state[p][sk] = val


def _ppo_minibatch_compute(model: ActorCritic, opt, params: list[torch.Tensor], dev: torch.device,
                           b_obs, b_act, b_old_lp, b_adv, b_ret,
                           b_tlp, b_tmask, b_tw, c_tcoef,
                           b_dobs, b_dact, b_dmask, c_dcoef,
                           b_sobs, b_sact, b_sret, b_smask, c_scoef, c_sscale,
                           b_alp, b_aw, c_acoef, c_ascale,
                           clip: float, vf_coef: float, ent_coef: float, max_grad_norm: float,
                           sil_vcoef: float, sil_wmax: float, sil_fixed_weight: bool,
                           use_teacher: bool, has_tw: bool, use_demo: bool, use_sil: bool, use_anchor: bool,
                           value_only: bool, active_heads: tuple[int, ...] | None,
                           out_s: torch.Tensor, do_step: bool = True) -> None:
    """Single fixed-shape PPO minibatch step writing 16 scalar metrics into out_s (CUDAGraph-capturable)."""
    M = b_obs.shape[0]
    if value_only:
        with torch.no_grad():
            logits = model.actor_logits(b_obs, active=active_heads)
        v = model.v(b_obs).squeeze(-1)
        dl = sl = sv = None
    else:
        if use_demo or use_sil:
            pi_parts = [b_obs]
            pi_sizes = [M]
            if use_demo:
                pi_parts.append(b_dobs)
                pi_sizes.append(b_dobs.shape[0])
            if use_sil:
                pi_parts.append(b_sobs)
                pi_sizes.append(b_sobs.shape[0])
            x_pi = torch.cat(pi_parts, dim=0)
            l_all = model.actor_logits(x_pi, active=active_heads)
            splits = l_all.split(pi_sizes, dim=0)
            logits = splits[0]
            pos = 1
            dl = splits[pos] if use_demo else None
            if use_demo:
                pos += 1
            sl = splits[pos] if use_sil else None
        else:
            logits = model.actor_logits(b_obs, active=active_heads)
            dl = sl = None
        if use_sil and not sil_fixed_weight:
            v_all = model.v(torch.cat([b_obs, b_sobs], dim=0)).squeeze(-1)
            v, sv = v_all.split([M, b_sobs.shape[0]], dim=0)
        else:
            v = model.v(b_obs).squeeze(-1)
            sv = None

    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(-1, b_act[:, None]).squeeze(-1)
    ent = -(logp_all.exp() * logp_all).sum(-1).mean()
    a = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
    ratio = (logp - b_old_lp).exp()
    pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
    vl = 0.5 * ((v - b_ret) ** 2).mean()
    loss = vf_coef * vl if value_only else pg + vf_coef * vl - ent_coef * ent

    zero = torch.zeros((), dtype=torch.float32, device=dev)
    kl_t = zero
    if use_teacher and not value_only:
        lt_safe = torch.where(b_tmask.unsqueeze(-1), b_tlp, torch.zeros_like(b_tlp))
        kl_r = (lt_safe.exp() * (lt_safe - logp_all)).sum(-1)
        if has_tw:
            tw_safe = torch.where(b_tmask, b_tw, torch.zeros_like(b_tw))
            kl_r = kl_r * tw_safe
        mf = b_tmask.to(kl_r.dtype)
        kl_t = (kl_r * mf).sum() / mf.sum().clamp(min=1.0)
        loss = loss + c_tcoef * kl_t

    ce = demo_acc = zero
    if use_demo:
        dmf = b_dmask.to(dl.dtype)
        d_cnt = dmf.sum().clamp(min=1.0)
        ce_all = nn.functional.cross_entropy(dl, b_dact, reduction="none")
        ce = (ce_all * dmf).sum() / d_cnt
        loss = loss + c_dcoef * ce
        demo_acc = ((dl.argmax(-1) == b_dact).to(dl.dtype) * dmf).sum() / d_cnt

    s_pg = s_w = s_pos = zero
    if use_sil:
        smf = b_smask.to(logits.dtype)
        s_cnt = smf.sum().clamp(min=1.0)
        s_logp = torch.log_softmax(sl, -1).gather(-1, b_sact[:, None]).squeeze(-1)
        if sil_fixed_weight:
            w = b_sret.clamp(0.0, sil_wmax)
            s_pg = -(w * s_logp * smf).sum() / s_cnt
            loss = loss + c_scoef * s_pg
        else:
            gap = b_sret - sv
            w = (gap.detach() / c_sscale).clamp(0.0, sil_wmax)
            s_pg = -(w * s_logp * smf).sum() / s_cnt
            s_vl = 0.5 * ((gap.clamp(min=0.0) ** 2) * smf).sum() / s_cnt / (c_sscale * c_sscale)
            loss = loss + c_scoef * (s_pg + sil_vcoef * s_vl)
        s_w = (w * smf).sum() / s_cnt
        s_pos = ((w > 0).to(w.dtype) * smf).sum() / s_cnt

    kl_a = zero
    if use_anchor and not value_only:
        ma = b_aw > 0
        aw_safe = torch.where(ma, b_aw, torch.zeros_like(b_aw))
        la_safe = torch.where(ma.unsqueeze(-1), b_alp, torch.zeros_like(b_alp))
        kl_a = (aw_safe * (la_safe.exp() * (la_safe - logp_all)).sum(-1)).sum() * c_ascale
        loss = loss + c_acoef * kl_a

    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = _clip_grad_norm_fast(params, max_grad_norm, dev)
    if do_step:
        opt.step()
    with torch.no_grad():
        lr = logp - b_old_lp
        kl = ((lr.exp() - 1) - lr).mean()
        clip_frac = ((ratio - 1).abs() > clip).float().mean()
        out_s[0] = loss.detach()
        out_s[1] = gn.detach()
        out_s[2] = pg.detach()
        out_s[3] = vl.detach()
        out_s[4] = ent.detach()
        out_s[5] = kl
        out_s[6] = clip_frac
        out_s[7] = kl_t.detach()
        out_s[8] = ce.detach()
        out_s[9] = demo_acc.detach()
        out_s[10] = s_pg.detach()
        out_s[11] = s_w.detach()
        out_s[12] = s_pos.detach()
        out_s[13] = kl_a.detach()
        out_s[14] = b_tmask.any().to(torch.float32) if (use_teacher and not value_only) else zero
        out_s[15] = (b_aw > 0).any().to(torch.float32) if (use_anchor and not value_only) else zero


def _record_mb_stats(stats: dict, row: np.ndarray, use_teacher: bool, has_t: bool, use_demo: bool, use_sil: bool,
                     use_anchor: bool, has_a: bool, value_only: bool) -> None:
    if use_teacher and not value_only and has_t:
        stats["teacher_kl"].append(float(row[7]))
    if use_demo:
        stats["demo_ce"].append(float(row[8]))
        stats["demo_acc"].append(float(row[9]))
    if use_sil:
        stats["sil_pg"].append(float(row[10]))
        stats["sil_w"].append(float(row[11]))
        stats["sil_pos"].append(float(row[12]))
    if use_anchor and not value_only and has_a:
        stats["anchor_kl"].append(float(row[13]))
    stats["pg_loss"].append(float(row[2]))
    stats["v_loss"].append(float(row[3]))
    stats["entropy"].append(float(row[4]))
    stats["approx_kl"].append(float(row[5]))
    stats["clip_frac"].append(float(row[6]))
    stats["grad_norm"].append(float(row[1]))


def _build_nonfinite(row: np.ndarray, ep: int, mb: int, rows_np: np.ndarray,
                     use_teacher: bool, has_t: bool, use_anchor: bool, has_a: bool, value_only: bool) -> dict:
    terms = {"pg_loss": float(row[2]), "v_loss": float(row[3]), "entropy": float(row[4])}
    if use_teacher and not value_only and has_t:
        terms["teacher_kl"] = float(row[7])
    if use_anchor and not value_only and has_a:
        terms["anchor_kl"] = float(row[13])
    terms["grad_norm"] = float(row[1])
    return {"term": next((k for k, x in terms.items() if not np.isfinite(x)), "loss"),
            "epoch": ep, "minibatch": mb, "rows": rows_np, **terms}


_CUDA_GRAPH_CACHE_MAX = 8


def _get_or_capture_epoch_graph(
    model: ActorCritic, opt, params: list[torch.Tensor], active_params: list[torch.Tensor],
    dev: torch.device, key: tuple, n: int, n_obs: int, n_act: int, mb_sizes: tuple[int, ...],
    D_cap: int, dm_cap: int, S_cap: int, sm_cap: int,
    clip: float, vf_coef: float, ent_coef: float, max_grad_norm: float,
    sil_vcoef: float, sil_wmax: float, sil_fixed_weight: bool,
    use_teacher: bool, has_tw: bool, use_demo: bool, use_sil: bool, use_anchor: bool,
    value_only: bool, active_heads: tuple[int, ...] | None, use_gpu_rng: bool,
    init_tensors: dict,
):
    """Fetch cached whole-epoch CUDAGraph bundle for key, or capture one preserving model & opt state."""
    cache = getattr(opt, "_ppo_cuda_graphs", None)
    if cache is None:
        cache = {}
        opt._ppo_cuda_graphs = cache
    entry = cache.get(key)
    if entry is not None:
        return entry

    n_mb = len(mb_sizes)
    uniform_mb = all(s == mb_sizes[0] for s in mb_sizes)
    M0 = mb_sizes[0]

    bufs = {
        "obs": torch.empty((n, n_obs), dtype=torch.float32, device=dev),
        "act": torch.empty((n,), dtype=torch.long, device=dev),
        "old_lp": torch.empty((n,), dtype=torch.float32, device=dev),
        "adv": torch.empty((n,), dtype=torch.float32, device=dev),
        "ret": torch.empty((n,), dtype=torch.float32, device=dev),
        "perm": torch.empty((n,), dtype=torch.long, device=dev),
        "tlp": torch.empty((n, n_act), dtype=torch.float32, device=dev) if (use_teacher and not value_only) else None,
        "tmask": torch.empty((n,), dtype=torch.bool, device=dev) if (use_teacher and not value_only) else None,
        "tw": torch.empty((n,), dtype=torch.float32, device=dev) if (use_teacher and not value_only and has_tw) else None,
        "dobs": torch.empty((D_cap, n_obs), dtype=torch.float32, device=dev) if use_demo else None,
        "dact": torch.empty((D_cap,), dtype=torch.long, device=dev) if use_demo else None,
        "dlen": torch.ones((), dtype=torch.long, device=dev) if use_demo else None,
        "dmask": torch.empty((dm_cap,), dtype=torch.bool, device=dev) if use_demo else None,
        "dis": torch.empty((n_mb * dm_cap,), dtype=torch.long, device=dev) if use_demo else None,
        "sobs": torch.empty((S_cap, n_obs), dtype=torch.float32, device=dev) if use_sil else None,
        "sact": torch.empty((S_cap,), dtype=torch.long, device=dev) if use_sil else None,
        "sret": torch.empty((S_cap,), dtype=torch.float32, device=dev) if use_sil else None,
        "slen": torch.ones((), dtype=torch.long, device=dev) if use_sil else None,
        "smask": torch.empty((sm_cap,), dtype=torch.bool, device=dev) if use_sil else None,
        "sis": torch.empty((n_mb * sm_cap,), dtype=torch.long, device=dev) if use_sil else None,
        "alp": torch.empty((n, n_act), dtype=torch.float32, device=dev) if (use_anchor and not value_only) else None,
        "aw": torch.empty((n,), dtype=torch.float32, device=dev) if (use_anchor and not value_only) else None,
        "c_tcoef": torch.zeros((), dtype=torch.float32, device=dev),
        "c_dcoef": torch.zeros((), dtype=torch.float32, device=dev),
        "c_scoef": torch.zeros((), dtype=torch.float32, device=dev),
        "c_sscale": torch.ones((), dtype=torch.float32, device=dev),
        "c_acoef": torch.zeros((), dtype=torch.float32, device=dev),
        "c_ascale": [torch.tensor(float(n) / float(m), dtype=torch.float32, device=dev) for m in mb_sizes],
        "ep_out": torch.empty((n_mb, 16), dtype=torch.float32, device=dev),
    }
    for k, v in init_tensors.items():
        if v is None or bufs[k] is None:
            continue
        if k in ("dobs", "dact"):
            bufs[k][:v.shape[0]].copy_(v)
        elif k in ("sobs", "sact", "sret"):
            bufs[k][:v.shape[0]].copy_(v)
        else:
            bufs[k].copy_(v)

    cap_m = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cap_o = {p: {sk: (sv.detach().clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                 for sk, sv in opt.state[p].items()} for p in active_params}

    def run_epoch():
        if use_gpu_rng:
            bufs["perm"].copy_(torch.randperm(n, device=dev))
            if use_demo:
                raw_di = torch.randint(0, 0x7FFFFFFF, (n_mb * dm_cap,), device=dev) % bufs["dlen"]
                raw_di = torch.where(bufs["dmask"].unsqueeze(0), raw_di.view(n_mb, dm_cap), 0).reshape(-1)
                bufs["dis"].copy_(raw_di)
            if use_sil:
                raw_si = torch.randint(0, 0x7FFFFFFF, (n_mb * sm_cap,), device=dev) % bufs["slen"]
                raw_si = torch.where(bufs["smask"].unsqueeze(0), raw_si.view(n_mb, sm_cap), 0).reshape(-1)
                bufs["sis"].copy_(raw_si)
        perm = bufs["perm"]
        p_obs = bufs["obs"].index_select(0, perm)
        p_act = bufs["act"].index_select(0, perm)
        p_olp = bufs["old_lp"].index_select(0, perm)
        p_adv = bufs["adv"].index_select(0, perm)
        p_ret = bufs["ret"].index_select(0, perm)
        if uniform_mb:
            p_obs = p_obs.view(n_mb, M0, n_obs)
            p_act = p_act.view(n_mb, M0)
            p_olp = p_olp.view(n_mb, M0)
            p_adv = p_adv.view(n_mb, M0)
            p_ret = p_ret.view(n_mb, M0)
        else:
            p_obs = p_obs.split(mb_sizes, dim=0)
            p_act = p_act.split(mb_sizes, dim=0)
            p_olp = p_olp.split(mb_sizes, dim=0)
            p_adv = p_adv.split(mb_sizes, dim=0)
            p_ret = p_ret.split(mb_sizes, dim=0)

        if use_teacher and not value_only:
            p_tlp = bufs["tlp"].index_select(0, perm)
            p_tmask = bufs["tmask"].index_select(0, perm)
            p_tw = bufs["tw"].index_select(0, perm) if has_tw else None
            if uniform_mb:
                p_tlp = p_tlp.view(n_mb, M0, n_act)
                p_tmask = p_tmask.view(n_mb, M0)
                if has_tw:
                    p_tw = p_tw.view(n_mb, M0)
            else:
                p_tlp = p_tlp.split(mb_sizes, dim=0)
                p_tmask = p_tmask.split(mb_sizes, dim=0)
                if has_tw:
                    p_tw = p_tw.split(mb_sizes, dim=0)
        else:
            p_tlp = p_tmask = p_tw = None

        if use_demo:
            dis = bufs["dis"]
            p_dobs = bufs["dobs"].index_select(0, dis).view(n_mb, dm_cap, n_obs)
            p_dact = bufs["dact"].index_select(0, dis).view(n_mb, dm_cap)
        else:
            p_dobs = p_dact = None

        if use_sil:
            sis = bufs["sis"]
            p_sobs = bufs["sobs"].index_select(0, sis).view(n_mb, sm_cap, n_obs)
            p_sact = bufs["sact"].index_select(0, sis).view(n_mb, sm_cap)
            p_sret = bufs["sret"].index_select(0, sis).view(n_mb, sm_cap)
        else:
            p_sobs = p_sact = p_sret = None

        if use_anchor and not value_only:
            p_alp = bufs["alp"].index_select(0, perm)
            p_aw = bufs["aw"].index_select(0, perm)
            if uniform_mb:
                p_alp = p_alp.view(n_mb, M0, n_act)
                p_aw = p_aw.view(n_mb, M0)
            else:
                p_alp = p_alp.split(mb_sizes, dim=0)
                p_aw = p_aw.split(mb_sizes, dim=0)
        else:
            p_alp = p_aw = None

        for mb in range(n_mb):
            _ppo_minibatch_compute(
                model, opt, params, dev,
                p_obs[mb], p_act[mb], p_olp[mb], p_adv[mb], p_ret[mb],
                p_tlp[mb] if p_tlp is not None else None,
                p_tmask[mb] if p_tmask is not None else None,
                p_tw[mb] if p_tw is not None else None,
                bufs["c_tcoef"],
                p_dobs[mb] if p_dobs is not None else None,
                p_dact[mb] if p_dact is not None else None,
                bufs["dmask"] if use_demo else None,
                bufs["c_dcoef"],
                p_sobs[mb] if p_sobs is not None else None,
                p_sact[mb] if p_sact is not None else None,
                p_sret[mb] if p_sret is not None else None,
                bufs["smask"] if use_sil else None,
                bufs["c_scoef"], bufs["c_sscale"],
                p_alp[mb] if p_alp is not None else None,
                p_aw[mb] if p_aw is not None else None,
                bufs["c_acoef"], bufs["c_ascale"][mb],
                clip, vf_coef, ent_coef, max_grad_norm, sil_vcoef, sil_wmax, sil_fixed_weight,
                use_teacher, has_tw, use_demo, use_sil, use_anchor, value_only, active_heads,
                bufs["ep_out"][mb], do_step=True,
            )

    try:
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                run_epoch()
        torch.cuda.current_stream(dev).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            run_epoch()
        torch.cuda.current_stream(dev).wait_stream(s)
    finally:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(cap_m[k])
            for p, st_src in cap_o.items():
                st_dst = opt.state[p]
                for sk, sv in st_src.items():
                    if torch.is_tensor(st_dst[sk]):
                        st_dst[sk].copy_(sv)
                    else:
                        st_dst[sk] = sv
        opt.zero_grad(set_to_none=True)

    if len(cache) >= _CUDA_GRAPH_CACHE_MAX:
        cache.pop(next(iter(cache)))
    entry = (g, bufs)
    cache[key] = entry
    return entry


def ppo_update(model: ActorCritic, opt, batch: dict, epochs: int, minibatch: int, clip: float, vf_coef: float,
               ent_coef: float, max_grad_norm: float, device="cpu", gen=None, target_kl: float | None = None,
               teacher_logp=None, teacher_mask=None, teacher_coef: float = 0.0, teacher_weight=None,
               anchor_logp=None, anchor_weight=None, anchor_coef: float = 0.0, value_only: bool = False,
               demo_obs=None, demo_act=None, demo_coef: float = 0.0, demo_batch: int = 256,
               sil_obs=None, sil_act=None, sil_ret=None, sil_coef: float = 0.0, sil_scale: float = 1.0,
               sil_batch: int = 256, sil_vcoef: float = 0.01, sil_wmax: float = 5.0,
               sil_fixed_weight: bool = False) -> dict:
    """teacher_logp (n, n_act) log-probabilities of a frozen teacher policy on the batch states, teacher_mask (n,) bool:
    the loss gets + teacher_coef * KL(teacher || policy) averaged over the masked states of each minibatch (e.g. keep the
    back half of a level near a faster earlier policy while the front changes); stats teacher_kl / teacher_n.
    teacher_weight (n,) float, optional: per-state multipliers of that KL inside the mean (None = all 1, unchanged).

    anchor_logp (n, n_act) teacher log-probabilities and anchor_weight (n,) row weights summing to 1 (the mastered-state
    anchor, ballrain.train.anchor.row_weights; 0 = not anchored): the loss gets + anchor_coef * sum_r w_r KL_r over the
    rows of each minibatch, scaled by n / minibatch rows, so that over an epoch it is the weighted batch sum (a weighted
    mean over families, not over rows); stats anchor_kl (that term) / anchor_n (rows with w > 0) / anchor_coef.
    Independent of the teacher term (both can be on).

    Non-finite guard (gradient clipping does not help: one NaN / inf gradient makes every parameter NaN): a minibatch
    whose loss or gradient norm is not finite is not stepped, the parameters and the optimiser state of the start of
    the update are restored (earlier minibatches of this update are undone) and the update ends; the same when a
    parameter is not finite after the last minibatch. The stats then carry "nonfinite": {"term" (pg_loss, v_loss,
    entropy, teacher_kl, grad_norm or params), "epoch", "minibatch", "rows" (batch rows of that minibatch), the values
    of the terms}, and the caller must treat the update as not done. A finite update is unchanged (no extra key)."""
    dev = torch.device(device)
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=dev)
    act = torch.as_tensor(batch["actions"], dtype=torch.long, device=dev)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=dev)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=dev)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=dev)
    n, n_obs = obs.shape[0], obs.shape[1]
    stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clip_frac": [], "grad_norm": []}
    use_teacher = teacher_logp is not None and teacher_mask is not None and teacher_coef > 0
    if use_teacher:
        t_logp = torch.as_tensor(teacher_logp, dtype=torch.float32, device=dev)
        t_mask = torch.as_tensor(teacher_mask, dtype=torch.bool, device=dev)
        t_w = None if teacher_weight is None else torch.as_tensor(teacher_weight, dtype=torch.float32, device=dev)
        stats["teacher_kl"] = []
    use_anchor = anchor_logp is not None and anchor_weight is not None and anchor_coef > 0
    if use_anchor:
        a_logp = torch.as_tensor(anchor_logp, dtype=torch.float32, device=dev)
        a_w = torch.as_tensor(anchor_weight, dtype=torch.float32, device=dev)
        use_anchor = bool((a_w > 0).any())
        if use_anchor:
            stats["anchor_kl"] = []
    # imitation term (train_m2 --demo): + demo_coef * cross-entropy of the policy against a demonstration's actions on
    # its states (normalised observations), a random demo_batch of them per minibatch, beside the PPO loss
    use_demo = (demo_obs is not None and demo_act is not None and demo_coef > 0 and not value_only
                and len(demo_act) > 0 and demo_batch > 0)
    if use_demo:
        d_obs = torch.as_tensor(demo_obs, dtype=torch.float32, device=dev)
        d_act = torch.as_tensor(demo_act, dtype=torch.long, device=dev)
        stats["demo_ce"], stats["demo_acc"] = [], []
    # self-imitation (ballrain.train.sil, train_m2 --sil-coef): the policy's own better-than-expected actions, weighted
    # by clamp((R - V(s)) / sil_scale, 0, sil_wmax) with V(s) detached, plus a one-sided value term
    use_sil = (sil_obs is not None and sil_act is not None and sil_ret is not None and sil_coef > 0 and not value_only
               and len(sil_act) > 0 and (sil_fixed_weight or sil_scale > 0) and sil_batch > 0)
    if use_sil:
        s_obs = torch.as_tensor(sil_obs, dtype=torch.float32, device=dev)
        s_act = torch.as_tensor(sil_act, dtype=torch.long, device=dev)
        s_ret = torch.as_tensor(sil_ret, dtype=torch.float32, device=dev)
        stats["sil_pg"], stats["sil_w"], stats["sil_pos"] = [], [], []
    stop, nonfinite, ep = False, None, 0
    # Minibatch bounds. A batch filled with pool chunks is not a multiple of the minibatch; a short remainder (under
    # half a minibatch) joins the previous minibatch instead of being stepped on its own: the per-minibatch advantage
    # normalisation divides by the std of the minibatch, which is NaN for a single row (the r8 NaN at u16870, a batch
    # of 8193 rows) and noise for a handful. A multiple of the minibatch is split exactly as before.
    bounds = [(i, min(i + minibatch, n)) for i in range(0, n, minibatch)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < minibatch // 2:
        bounds[-2:] = [(bounds[-2][0], n)]

    if dev.type == "cpu":
        snap = {k: v.detach().clone() for k, v in model.state_dict().items()}  # restored when the update turns non-finite
        opt_snap = copy.deepcopy(opt.state_dict())
        # Exact CPU path: preserves bit-for-bit parity with legacy ppo_update and test_nonfinite_guard.
        for ep in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for mb, (i, j) in enumerate(bounds):
                idx = perm[i:j]
                logits, v = model(obs[idx])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(-1, act[idx, None]).squeeze(-1)
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - old_logp[idx]).exp()
                pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
                vl = 0.5 * ((v - ret[idx]) ** 2).mean()
                # value_only (a value warm-up after a reward change): the actor gets no gradient (its .grad stays None, so
                # Adam leaves it and its moments untouched); the policy terms below are skipped too
                loss = vf_coef * vl if value_only else pg + vf_coef * vl - ent_coef * ent
                if use_teacher and not value_only:
                    m = t_mask[idx]
                    if bool(m.any()):
                        lt = t_logp[idx][m]
                        kl_r = (lt.exp() * (lt - logp_all[m])).sum(-1)
                        kl_t = kl_r.mean() if t_w is None else (t_w[idx][m] * kl_r).mean()
                        loss = loss + teacher_coef * kl_t
                        stats["teacher_kl"].append(kl_t.item())
                if use_demo:
                    di = torch.randint(0, len(d_act), (min(demo_batch, len(d_act)),), generator=gen)
                    dl = model.actor_logits(d_obs[di])
                    ce = nn.functional.cross_entropy(dl, d_act[di])
                    loss = loss + demo_coef * ce
                    stats["demo_ce"].append(ce.item())
                    stats["demo_acc"].append(float((dl.argmax(-1) == d_act[di]).float().mean()))
                if use_sil:
                    si = torch.randint(0, len(s_act), (min(sil_batch, len(s_act)),), generator=gen)
                    if sil_fixed_weight:
                        sl = model.actor_logits(s_obs[si])
                        w = s_ret[si].clamp(0.0, sil_wmax)
                        s_logp = torch.log_softmax(sl, -1).gather(-1, s_act[si, None]).squeeze(-1)
                        s_pg = -(w * s_logp).mean()
                        loss = loss + sil_coef * s_pg
                    else:
                        sl, sv = model(s_obs[si])
                        gap = s_ret[si] - sv
                        w = (gap.detach() / sil_scale).clamp(0.0, sil_wmax)
                        s_logp = torch.log_softmax(sl, -1).gather(-1, s_act[si, None]).squeeze(-1)
                        s_pg = -(w * s_logp).mean()
                        s_vl = 0.5 * (gap.clamp(min=0.0) ** 2).mean() / (sil_scale ** 2)
                        loss = loss + sil_coef * (s_pg + sil_vcoef * s_vl)
                    stats["sil_pg"].append(s_pg.item())
                    stats["sil_w"].append(w.mean().item())
                    stats["sil_pos"].append(float((w > 0).float().mean()))
                if use_anchor and not value_only:
                    wa = a_w[idx]
                    ma = wa > 0
                    if bool(ma.any()):
                        la = a_logp[idx][ma]
                        kl_a = (wa[ma] * (la.exp() * (la - logp_all[ma])).sum(-1)).sum() * (n / len(idx))
                        loss = loss + anchor_coef * kl_a
                        stats["anchor_kl"].append(kl_a.item())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)  # total norm before clipping
                if not (torch.isfinite(loss) and torch.isfinite(gn)):  # no step: back to the start of the update (below)
                    terms = {"pg_loss": pg.item(), "v_loss": vl.item(), "entropy": ent.item()}
                    if use_teacher and not value_only and bool(m.any()):
                        terms["teacher_kl"] = kl_t.item()
                    if use_anchor and not value_only and bool(ma.any()):
                        terms["anchor_kl"] = kl_a.item()
                    terms["grad_norm"] = float(gn)
                    nonfinite = {"term": next((k for k, x in terms.items() if not np.isfinite(x)), "loss"), "epoch": ep,
                                 "minibatch": mb, "rows": idx.cpu().numpy(), **terms}
                    break
                opt.step()
                with torch.no_grad():
                    lr = logp - old_logp[idx]
                    kl = ((lr.exp() - 1) - lr).mean().item()
                    stats["pg_loss"].append(pg.item())
                    stats["v_loss"].append(vl.item())
                    stats["entropy"].append(ent.item())
                    stats["approx_kl"].append(kl)
                    stats["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
                    stats["grad_norm"].append(float(gn))
                if target_kl is not None and kl > 1.5 * target_kl:
                    stop = True
                    break
            if stop or nonfinite is not None:
                break
        if nonfinite is None and not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            nonfinite = {"term": "params", "epoch": ep, "minibatch": -1, "rows": None}
    else:
        # Accelerator path (CUDA / MPS): eliminates per-minibatch syncs, uses packed 3-head linear,
        # pre-allocated _foreach_copy_ backup, and whole-epoch CUDAGraph when Adam(capturable=True) is warm on CUDA.
        params = list(model.parameters())
        if dev.type == "cuda":
            cuda_backup = _capture_cuda_backup(model, opt, params, dev)
        else:
            snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
            opt_snap = copy.deepcopy(opt.state_dict())
        is_ball_type = model.actor_heads == "ball_type"
        if is_ball_type:
            with torch.no_grad():
                c_obs = model.context(obs)
                m0 = (c_obs == 0).any()
                m1 = (c_obs == 1).any()
                m2 = (c_obs == 2).any()
                flags = torch.stack([m0, m1, m2]).cpu().tolist()
                if not value_only and not all(flags):
                    need_check = False
                    if use_demo:
                        c_d = model.context(d_obs)
                        m0 = m0 | (c_d == 0).any()
                        m1 = m1 | (c_d == 1).any()
                        m2 = m2 | (c_d == 2).any()
                        need_check = True
                    if use_sil:
                        c_s = model.context(s_obs)
                        m0 = m0 | (c_s == 0).any()
                        m1 = m1 | (c_s == 1).any()
                        m2 = m2 | (c_s == 2).any()
                        need_check = True
                    if need_check:
                        flags = torch.stack([m0, m1, m2]).cpu().tolist()
            batch_active_heads = tuple(i for i, ok in enumerate(flags) if ok) or (0,)
        else:
            batch_active_heads = None

        is_std_adam = (
            ((type(opt) is torch.optim.Adam and type(opt).step is torch.optim.Adam.step)
             or (type(opt) is torch.optim.AdamW and type(opt).step is torch.optim.AdamW.step))
            and "step" not in opt.__dict__
        )
        can_cuda_graph = (dev.type == "cuda" and is_std_adam
                          and bool(opt.param_groups) and all(g.get("capturable", False) for g in opt.param_groups))
        # Check target_kl per epoch on accelerator (4 syncs/upd instead of 64) so CUDAGraph stays active
        # with --target-kl; keep per-minibatch sync only when opt.step is custom/monkeypatched.
        sync_per_mb = not is_std_adam
        dm_sz = min(demo_batch, len(d_act)) if use_demo else 0
        sm_sz = min(sil_batch, len(s_act)) if use_sil else 0
        # Fixed CUDAGraph capacities (demo_batch / sil_batch) with boolean masks so fluctuating
        # len(sil) < sil_batch (e.g. r10) never thrashes the CUDAGraph cache.
        dm_cap = int(demo_batch) if use_demo else 0
        sm_cap = int(sil_batch) if use_sil else 0
        d_mask_t = (torch.arange(dm_cap, device=dev) < dm_sz) if use_demo else None
        s_mask_t = (torch.arange(sm_cap, device=dev) < sm_sz) if use_sil else None
        n_act = int(model.pi[-1].out_features)
        has_tw = bool(use_teacher and t_w is not None)
        c_vec = torch.tensor(
            [float(teacher_coef), float(demo_coef), float(sil_coef), float(sil_scale), float(anchor_coef)],
            dtype=torch.float32, device=dev,
        )
        c_tcoef_t, c_dcoef_t, c_scoef_t, c_sscale_t, c_acoef_t = c_vec.unbind(0)
        param_ptrs = tuple(p.data_ptr() for p in params) if can_cuda_graph else ()
        lr_tuple = tuple(float(g["lr"]) for g in opt.param_groups) if can_cuda_graph else ()
        wd_tuple = tuple(float(g.get("weight_decay", 0.0)) for g in opt.param_groups) if can_cuda_graph else ()
        n_mb = len(bounds)
        mb_sizes = tuple(j - i for i, j in bounds)
        ep_buf = torch.empty((n_mb, 16), dtype=torch.float32, device=dev)
        eager_out = torch.empty((16,), dtype=torch.float32, device=dev)
        use_gpu_rng = (gen is None or gen.device.type == "cuda")

        use_whole_epoch_graph = False
        epoch_graph = None
        epoch_bufs = None
        if can_cuda_graph and not sync_per_mb:
            act_p = _active_params(model, batch_active_heads, value_only)
            st_ptrs = _opt_state_ptrs(opt, act_p)
            if st_ptrs is not None:
                D_cap = max(1024, 1 << (len(d_act) - 1).bit_length()) if use_demo else 0
                S_cap = max(1024, 1 << (len(s_act) - 1).bit_length()) if use_sil else 0
                g_key = ("epoch", id(model), n, n_obs, n_act, mb_sizes, D_cap, dm_cap, S_cap, sm_cap,
                         batch_active_heads, use_teacher, has_tw, use_anchor, use_demo, use_sil,
                         bool(sil_fixed_weight), value_only, use_gpu_rng, float(clip), float(vf_coef), float(ent_coef),
                         float(max_grad_norm), float(sil_vcoef), float(sil_wmax),
                         type(opt).__name__, lr_tuple, wd_tuple, param_ptrs, st_ptrs)
                cache = getattr(opt, "_ppo_cuda_graphs", None)
                if cache is None or g_key not in cache:
                    init_t = {
                        "obs": obs, "act": act, "old_lp": old_logp, "adv": adv, "ret": ret,
                        "perm": torch.arange(n, dtype=torch.long, device=dev),
                        "tlp": t_logp if (use_teacher and not value_only) else None,
                        "tmask": t_mask if (use_teacher and not value_only) else None,
                        "tw": t_w if (use_teacher and not value_only and has_tw) else None,
                        "dobs": d_obs if use_demo else None,
                        "dact": d_act if use_demo else None,
                        "dlen": torch.tensor(len(d_act), dtype=torch.long, device=dev) if use_demo else None,
                        "dmask": d_mask_t if use_demo else None,
                        "dis": torch.zeros((n_mb * dm_cap,), dtype=torch.long, device=dev) if use_demo else None,
                        "sobs": s_obs if use_sil else None,
                        "sact": s_act if use_sil else None,
                        "sret": s_ret if use_sil else None,
                        "slen": torch.tensor(len(s_act), dtype=torch.long, device=dev) if use_sil else None,
                        "smask": s_mask_t if use_sil else None,
                        "sis": torch.zeros((n_mb * sm_cap,), dtype=torch.long, device=dev) if use_sil else None,
                        "alp": a_logp if (use_anchor and not value_only) else None,
                        "aw": a_w if (use_anchor and not value_only) else None,
                        "c_tcoef": c_tcoef_t, "c_dcoef": c_dcoef_t, "c_scoef": c_scoef_t,
                        "c_sscale": c_sscale_t, "c_acoef": c_acoef_t,
                    }
                    epoch_graph, epoch_bufs = _get_or_capture_epoch_graph(
                        model, opt, params, act_p, dev, g_key, n, n_obs, n_act, mb_sizes,
                        D_cap, dm_cap, S_cap, sm_cap,
                        clip, vf_coef, ent_coef, max_grad_norm, sil_vcoef, sil_wmax, bool(sil_fixed_weight),
                        use_teacher, has_tw, use_demo, use_sil, use_anchor,
                        value_only, batch_active_heads, use_gpu_rng, init_t,
                    )
                else:
                    epoch_graph, epoch_bufs = cache[g_key]
                    epoch_bufs["obs"].copy_(obs)
                    epoch_bufs["act"].copy_(act)
                    epoch_bufs["old_lp"].copy_(old_logp)
                    epoch_bufs["adv"].copy_(adv)
                    epoch_bufs["ret"].copy_(ret)
                    if use_teacher and not value_only:
                        epoch_bufs["tlp"].copy_(t_logp)
                        epoch_bufs["tmask"].copy_(t_mask)
                        if has_tw:
                            epoch_bufs["tw"].copy_(t_w)
                    if use_demo:
                        nd = len(d_act)
                        epoch_bufs["dobs"][:nd].copy_(d_obs)
                        epoch_bufs["dact"][:nd].copy_(d_act)
                        epoch_bufs["dlen"].fill_(nd)
                        epoch_bufs["dmask"].copy_(d_mask_t)
                    if use_sil:
                        ns = len(s_act)
                        epoch_bufs["sobs"][:ns].copy_(s_obs)
                        epoch_bufs["sact"][:ns].copy_(s_act)
                        epoch_bufs["sret"][:ns].copy_(s_ret)
                        epoch_bufs["slen"].fill_(ns)
                        epoch_bufs["smask"].copy_(s_mask_t)
                    if use_anchor and not value_only:
                        epoch_bufs["alp"].copy_(a_logp)
                        epoch_bufs["aw"].copy_(a_w)
                    epoch_bufs["c_tcoef"].copy_(c_tcoef_t)
                    epoch_bufs["c_dcoef"].copy_(c_dcoef_t)
                    epoch_bufs["c_scoef"].copy_(c_scoef_t)
                    epoch_bufs["c_sscale"].copy_(c_sscale_t)
                    epoch_bufs["c_acoef"].copy_(c_acoef_t)
                use_whole_epoch_graph = True

        for ep in range(epochs):
            if use_whole_epoch_graph:
                perm_cpu = None
                if not use_gpu_rng:
                    perm_cpu_t = torch.randperm(n, generator=gen)
                    perm_cpu = perm_cpu_t.numpy()
                    epoch_bufs["perm"].copy_(perm_cpu_t, non_blocking=True)
                    if use_demo or use_sil:
                        di_cpu_list, si_cpu_list = [], []
                        for _ in range(n_mb):
                            if use_demo:
                                di_cpu_list.append(torch.randint(0, len(d_act), (dm_sz,), generator=gen))
                            if use_sil:
                                si_cpu_list.append(torch.randint(0, len(s_act), (sm_sz,), generator=gen))
                        if use_demo:
                            dis = torch.stack(di_cpu_list)
                            if dm_sz < dm_cap:
                                dis = torch.cat([dis, dis[:, :1].expand(n_mb, dm_cap - dm_sz)], dim=1)
                            epoch_bufs["dis"].copy_(dis.reshape(-1), non_blocking=True)
                        if use_sil:
                            sis = torch.stack(si_cpu_list)
                            if sm_sz < sm_cap:
                                sis = torch.cat([sis, sis[:, :1].expand(n_mb, sm_cap - sm_sz)], dim=1)
                            epoch_bufs["sis"].copy_(sis.reshape(-1), non_blocking=True)
                epoch_graph.replay()
                ep_np = epoch_bufs["ep_out"].cpu().numpy()
                fin = np.isfinite(ep_np[:, 0]) & np.isfinite(ep_np[:, 1])
                if not fin.all():
                    bad_mb = int(np.flatnonzero(~fin)[0])
                    for k in range(bad_mb):
                        _record_mb_stats(stats, ep_np[k], use_teacher, bool(ep_np[k, 14] > 0.5), use_demo, use_sil,
                                         use_anchor, bool(ep_np[k, 15] > 0.5), value_only)
                    bi, bj = bounds[bad_mb]
                    bad_rows = (perm_cpu[bi:bj].copy() if perm_cpu is not None
                                else epoch_bufs["perm"][bi:bj].cpu().numpy())
                    nonfinite = _build_nonfinite(ep_np[bad_mb], ep, bad_mb, bad_rows,
                                                 use_teacher, bool(ep_np[bad_mb, 14] > 0.5),
                                                 use_anchor, bool(ep_np[bad_mb, 15] > 0.5), value_only)
                else:
                    for k in range(n_mb):
                        _record_mb_stats(stats, ep_np[k], use_teacher, bool(ep_np[k, 14] > 0.5), use_demo, use_sil,
                                         use_anchor, bool(ep_np[k, 15] > 0.5), value_only)
                    if target_kl is not None and bool((ep_np[:, 5] > 1.5 * target_kl).any()):
                        stop = True
                if stop or nonfinite is not None:
                    break
                continue

            if use_gpu_rng:
                perm = torch.randperm(n, device=dev)
                perm_cpu = None
                if use_demo:
                    dis = torch.randint(0, len(d_act), (n_mb, dm_sz), device=dev)
                    if dm_sz < dm_cap:
                        dis = torch.cat([dis, dis[:, :1].expand(n_mb, dm_cap - dm_sz)], dim=1)
                else:
                    dis = None
                if use_sil:
                    sis = torch.randint(0, len(s_act), (n_mb, sm_sz), device=dev)
                    if sm_sz < sm_cap:
                        sis = torch.cat([sis, sis[:, :1].expand(n_mb, sm_cap - sm_sz)], dim=1)
                else:
                    sis = None
            else:
                perm_cpu_t = torch.randperm(n, generator=gen)
                perm_cpu = perm_cpu_t.numpy()
                perm = perm_cpu_t.to(dev, non_blocking=True)
                di_cpu_list, si_cpu_list = [], []
                if use_demo or use_sil:
                    for _ in range(n_mb):
                        if use_demo:
                            di_cpu_list.append(torch.randint(0, len(d_act), (dm_sz,), generator=gen))
                        if use_sil:
                            si_cpu_list.append(torch.randint(0, len(s_act), (sm_sz,), generator=gen))
                if use_demo:
                    dis = torch.stack(di_cpu_list).to(dev, non_blocking=True)
                    if dm_sz < dm_cap:
                        dis = torch.cat([dis, dis[:, :1].expand(n_mb, dm_cap - dm_sz)], dim=1)
                else:
                    dis = None
                if use_sil:
                    sis = torch.stack(si_cpu_list).to(dev, non_blocking=True)
                    if sm_sz < sm_cap:
                        sis = torch.cat([sis, sis[:, :1].expand(n_mb, sm_cap - sm_sz)], dim=1)
                else:
                    sis = None
            ran_mbs = 0

            for mb, (i, j) in enumerate(bounds):
                M = j - i
                idx = perm[i:j]
                di = dis[mb] if use_demo else None
                si = sis[mb] if use_sil else None
                ascale = float(n) / float(M)

                _ppo_minibatch_compute(
                    model, opt, params, dev,
                    obs[idx], act[idx], old_logp[idx], adv[idx], ret[idx],
                    t_logp[idx] if (use_teacher and not value_only) else None,
                    t_mask[idx] if (use_teacher and not value_only) else None,
                    t_w[idx] if (use_teacher and not value_only and has_tw) else None,
                    c_tcoef_t,
                    d_obs[di] if use_demo else None,
                    d_act[di] if use_demo else None,
                    d_mask_t if use_demo else None,
                    c_dcoef_t,
                    s_obs[si] if use_sil else None,
                    s_act[si] if use_sil else None,
                    s_ret[si] if use_sil else None,
                    s_mask_t if use_sil else None,
                    c_scoef_t, c_sscale_t,
                    a_logp[idx] if (use_anchor and not value_only) else None,
                    a_w[idx] if (use_anchor and not value_only) else None,
                    c_acoef_t,
                    torch.tensor(ascale, dtype=torch.float32, device=dev),
                    clip, vf_coef, ent_coef, max_grad_norm, sil_vcoef, sil_wmax, bool(sil_fixed_weight),
                    use_teacher, has_tw, use_demo, use_sil, use_anchor, value_only, batch_active_heads,
                    eager_out, do_step=not sync_per_mb,
                )
                if sync_per_mb:
                    row_np = eager_out.cpu().numpy()
                    has_t = bool(row_np[14] > 0.5)
                    has_a = bool(row_np[15] > 0.5)
                    if not (np.isfinite(row_np[0]) and np.isfinite(row_np[1])):
                        bad_rows = perm_cpu[i:j].copy() if perm_cpu is not None else idx.cpu().numpy()
                        nonfinite = _build_nonfinite(row_np, ep, mb, bad_rows,
                                                     use_teacher, has_t, use_anchor, has_a, value_only)
                        break
                    opt.step()
                    _record_mb_stats(stats, row_np, use_teacher, has_t, use_demo, use_sil,
                                     use_anchor, has_a, value_only)
                    if target_kl is not None and float(row_np[5]) > 1.5 * target_kl:
                        stop = True
                        break
                else:
                    ep_buf[mb].copy_(eager_out)
                ran_mbs = mb + 1

            if not sync_per_mb and ran_mbs > 0:
                ep_np = ep_buf[:ran_mbs].cpu().numpy()
                fin = np.isfinite(ep_np[:, 0]) & np.isfinite(ep_np[:, 1])
                if not fin.all():
                    bad_mb = int(np.flatnonzero(~fin)[0])
                    for k in range(bad_mb):
                        _record_mb_stats(stats, ep_np[k], use_teacher, bool(ep_np[k, 14] > 0.5), use_demo, use_sil,
                                         use_anchor, bool(ep_np[k, 15] > 0.5), value_only)
                    bi, bj = bounds[bad_mb]
                    bad_rows = perm_cpu[bi:bj].copy() if perm_cpu is not None else perm[bi:bj].cpu().numpy()
                    nonfinite = _build_nonfinite(ep_np[bad_mb], ep, bad_mb, bad_rows,
                                                 use_teacher, bool(ep_np[bad_mb, 14] > 0.5),
                                                 use_anchor, bool(ep_np[bad_mb, 15] > 0.5), value_only)
                else:
                    for k in range(ran_mbs):
                        _record_mb_stats(stats, ep_np[k], use_teacher, bool(ep_np[k, 14] > 0.5), use_demo, use_sil,
                                         use_anchor, bool(ep_np[k, 15] > 0.5), value_only)
                    if target_kl is not None and bool((ep_np[:, 5] > 1.5 * target_kl).any()):
                        stop = True
            if stop or nonfinite is not None:
                break

        if nonfinite is None:
            if dev.type == "cuda":
                p_norms = torch._foreach_norm([p.detach() for p in params], float("inf"))
                params_ok = bool(torch.isfinite(torch.stack(p_norms)).all())
            else:
                params_ok = bool(torch.stack([torch.isfinite(p).all() for p in params]).all())
            if not params_ok:
                nonfinite = {"term": "params", "epoch": ep, "minibatch": -1, "rows": None}

    if nonfinite is not None:
        if dev.type == "cuda":
            _restore_cuda_backup(opt, params, cuda_backup)
        else:
            model.load_state_dict(snap)
            opt.load_state_dict(opt_snap)
        if hasattr(opt, "_ppo_cuda_graphs"):
            opt._ppo_cuda_graphs.clear()
        opt.zero_grad(set_to_none=True)
    out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
    out["early_stop"] = float(stop)
    if nonfinite is not None:
        out["nonfinite"] = nonfinite
    if use_teacher:
        out["teacher_n"] = float(t_mask.sum().item())
        out["teacher_coef"] = float(teacher_coef)
    if use_sil:
        out["sil_n"] = float(len(s_act))
    if use_anchor:
        out["anchor_n"] = float((a_w > 0).sum().item())
        out["anchor_coef"] = float(anchor_coef)
    return out


def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    vt = np.var(target)
    return float("nan") if vt == 0 else float(1 - np.var(target - pred) / vt)
