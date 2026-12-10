"""Growing a checkpoint's observation (scripts/train_m2.py): a policy trained on n_old entries continues on a layout
with blocks appended at the end (f6 look-ahead, f7 reach, f8 contact / rail blocks: every f8 entry is in [-1, 1], so the
neutral statistics below leave it unscaled).

The new input columns of the first layers (pi.0.weight, v.0.weight) are zero, so the actions' logits and the value
are unchanged for any values in the new entries; the Adam first moments of those columns are zero and their second
moments the mean of the same row's old columns (the other entries keep theirs, so the optimiser continues where it
was): with zero second moments and the checkpoint's large step count (no bias correction left) the first steps of the
new columns would be 3-6x the learning rate (exp_avg / sqrt(exp_avg_sq) = 0.1 g / (0.03 |g|)); seeded they move like
the old columns. The observation statistics of the new entries are mean 0, var 1 with the checkpoint's count. A
shrink, or an old layout that is not a prefix of the new one, is refused.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

FIRST_LAYERS = ("pi.0.weight", "v.0.weight")


class GrowError(ValueError):
    pass


def _features_layout(features: dict) -> list[tuple[str, int]]:
    from dataclasses import fields

    from ballrain.features import FeatureConfig, make_layout
    known = {f.name for f in fields(FeatureConfig)}
    return make_layout(FeatureConfig(**{k: v for k, v in features.items() if k in known}))


def check_prefix(old_features: dict | None, new_features: dict | None, n_old: int, n_new: int) -> None:
    """GrowError unless the checkpoint's layout (its env_config features) is the start of the new one. Without a
    feature config in the checkpoint (old checkpoints) only the sizes are checked."""
    if n_old > n_new:
        raise GrowError(f"checkpoint has {n_old} observation entries, this config {n_new}: a shrink is not supported")
    if old_features is None or new_features is None:
        return
    lo = _features_layout(old_features)
    ln = _features_layout(new_features)
    if sum(k for _, k in lo) != n_old:
        raise GrowError(f"checkpoint n_obs {n_old} does not match its own feature config ({sum(k for _, k in lo)})")
    if [tuple(x) for x in ln[:len(lo)]] != [tuple(x) for x in lo]:
        raise GrowError(f"the checkpoint's observation layout is not a prefix of this config's: "
                        f"{[n for n, _ in lo]} vs {[n for n, _ in ln]}")


def prune_keep_indices(old_features: dict | None, new_features: dict | None, n_old: int, n_new: int) -> tuple[np.ndarray, list[str]]:
    """Return (kept column indices, dropped block names) when new_features's layout is an ordered subset of
    old_features's layout; otherwise raise GrowError."""
    if old_features is None or new_features is None:
        raise GrowError(f"checkpoint has {n_old} observation entries, this config {n_new}: a shrink is not supported")
    lo = _features_layout(old_features)
    ln = _features_layout(new_features)
    if sum(k for _, k in lo) != n_old:
        raise GrowError(f"checkpoint n_obs {n_old} does not match its own feature config ({sum(k for _, k in lo)})")
    if sum(k for _, k in ln) != n_new:
        raise GrowError(f"target n_obs {n_new} does not match target feature config ({sum(k for _, k in ln)})")
    keep: list[int] = []
    dropped: list[str] = []
    j, offset = 0, 0
    for name, size in lo:
        if j < len(ln) and tuple(ln[j]) == (name, size):
            keep.extend(range(offset, offset + size))
            j += 1
        else:
            dropped.append(name)
        offset += size
    if j != len(ln) or len(keep) != n_new:
        raise GrowError(f"checkpoint has {n_old} observation entries, this config {n_new}: "
                        f"shrink is not a named-block subset")
    return np.asarray(keep, dtype=np.int64), dropped


def prune_model_state(sd: dict, n_old: int, keep_idx) -> dict:
    """Slice first-layer input columns to `keep_idx`."""
    sd = dict(sd)
    idx_cpu = torch.as_tensor(keep_idx, dtype=torch.long)
    for k in FIRST_LAYERS:
        w = sd[k]
        if w.shape[1] != n_old:
            raise GrowError(f"{k} has {w.shape[1]} inputs, the checkpoint says n_obs {n_old}")
        sd[k] = w.index_select(1, idx_cpu.to(w.device)).clone()
    return sd


def prune_rms_state(st: dict, keep_idx) -> dict:
    """Slice RunningMeanStd mean/var to `keep_idx`, keeping count."""
    idx = np.asarray(keep_idx, dtype=np.int64)
    return {"mean": np.asarray(st["mean"], np.float64)[idx].copy(),
            "var": np.asarray(st["var"], np.float64)[idx].copy(),
            "count": st["count"]}


def grow_model_state(sd: dict, n_old: int, n_new: int) -> dict:
    sd = dict(sd)
    for k in FIRST_LAYERS:
        w = sd[k]
        if w.shape[1] != n_old:
            raise GrowError(f"{k} has {w.shape[1]} inputs, the checkpoint says n_obs {n_old}")
        sd[k] = torch.cat([w, torch.zeros(w.shape[0], n_new - n_old, dtype=w.dtype, device=w.device)], 1)
    return sd


def grow_rms_state(st: dict, n_old: int, n_new: int) -> dict:
    return {"mean": np.r_[np.asarray(st["mean"], np.float64), np.zeros(n_new - n_old)],
            "var": np.r_[np.asarray(st["var"], np.float64), np.ones(n_new - n_old)], "count": st["count"]}


def _seed_columns(v: torch.Tensor, n_new: int) -> torch.Tensor:
    """Second-moment columns for the new inputs: per row the mean of its old columns (a row whose old columns are all
    zero takes the mean of the whole tensor; an all-zero tensor stays zero)."""
    n_old = v.shape[1]
    row = v.mean(1, keepdim=True)
    row = torch.where(row > 0, row, v.mean())
    return torch.cat([v, row.expand(v.shape[0], n_new - n_old).to(device=v.device, dtype=v.dtype)], 1)


def _group_model_indices(groups: list[dict], model) -> list[int]:
    """Map checkpoint param_groups back to indices in list(model.parameters()) for 1-group Adam and 2-group AdamW."""
    plist = list(model.parameters())
    n_total = len(plist)
    if len(groups) == 1 and len(groups[0]["params"]) == n_total:
        return list(range(n_total))
    if len(groups) == 2:
        decay = [i for i, p in enumerate(plist) if p.ndim >= 2]
        nodecay = [i for i, p in enumerate(plist) if p.ndim < 2]
        if len(groups[0]["params"]) == len(decay) and len(groups[1]["params"]) == len(nodecay):
            return decay + nodecay
    raise GrowError(f"unsupported optimiser param_groups layout ({[len(g['params']) for g in groups]} vs {n_total} params)")


def remap_optimizer_state(opt_sd: dict, opt, model) -> dict:
    """Remap optimizer state across 1-group Adam and 2-group AdamW (weight decay on weights, 0 on biases/norms)."""
    plist = list(model.parameters())
    src_groups = opt_sd["param_groups"]
    src_model_idx = _group_model_indices(src_groups, model)
    src_ids = [pid for g in src_groups for pid in g["params"]]
    by_model_idx = {}
    for pid, midx in zip(src_ids, src_model_idx):
        if pid in opt_sd["state"]:
            by_model_idx[midx] = copy.deepcopy(opt_sd["state"][pid])

    tgt_sd = opt.state_dict()
    tgt_groups = copy.deepcopy(tgt_sd["param_groups"])
    if len(tgt_groups) == 1 and len(tgt_groups[0]["params"]) == len(plist):
        tgt_model_idx = list(range(len(plist)))
    elif len(tgt_groups) == 2:
        decay = [i for i, p in enumerate(plist) if p.ndim >= 2]
        nodecay = [i for i, p in enumerate(plist) if p.ndim < 2]
        if len(tgt_groups[0]["params"]) != len(decay) or len(tgt_groups[1]["params"]) != len(nodecay):
            raise GrowError("target 2-group optimiser does not match model ndim>=2 / ndim<2 split")
        tgt_model_idx = decay + nodecay
    else:
        raise GrowError(f"unsupported target optimiser param_groups ({[len(g['params']) for g in tgt_groups]})")

    tgt_ids = [pid for g in tgt_groups for pid in g["params"]]
    new_state = {}
    for pid, midx in zip(tgt_ids, tgt_model_idx):
        if midx in by_model_idx:
            s = by_model_idx[midx]
            ea = s.get("exp_avg")
            if torch.is_tensor(ea) and tuple(ea.shape) != tuple(plist[midx].shape):
                raise GrowError(f"optimiser moment shape {tuple(ea.shape)} != param {tuple(plist[midx].shape)}")
            new_state[pid] = s
    return {"state": new_state, "param_groups": tgt_groups}


def _first_layer_param_positions(opt_sd: dict, model) -> tuple[list[dict], set[int], dict]:
    names = [n for n, _ in model.named_parameters()]
    idx = {names.index(k) for k in FIRST_LAYERS}
    groups = opt_sd["param_groups"]
    n_params = sum(len(g["params"]) for g in groups)
    if n_params != len(names):
        raise GrowError(f"optimiser state has {n_params} parameters, the model {len(names)}")
    model_indices = _group_model_indices(groups, model)
    order = [p for g in groups for p in g["params"]]
    return groups, idx, {pid: midx for pid, midx in zip(order, model_indices)}


def grow_optimizer_state(opt_sd: dict, model, n_old: int, n_new: int) -> dict:
    """Adam (or any per-parameter state) of a checkpoint for the grown model: tensors of the first layers' weights
    with n_old columns get columns appended: zero for exp_avg (and any other state), the row mean of the old columns
    for exp_avg_sq / max_exp_avg_sq (module docstring; the step count is per tensor and stays). The optimiser's
    parameter order is model.parameters() (torch indexes the state by position)."""
    groups, idx, pos = _first_layer_param_positions(opt_sd, model)
    state = {}
    for pid, s in opt_sd["state"].items():
        s = dict(s)
        if pos[pid] in idx:
            for k, v in list(s.items()):
                if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == n_old:
                    if k in ("exp_avg_sq", "max_exp_avg_sq"):
                        s[k] = _seed_columns(v, n_new)
                    else:
                        s[k] = torch.cat([v, torch.zeros(v.shape[0], n_new - n_old, dtype=v.dtype, device=v.device)], 1)
        state[pid] = s
    return {"state": state, "param_groups": groups}


def prune_optimizer_state(opt_sd: dict, model, n_old: int, keep_idx) -> dict:
    """Slice first-layer 2D optimiser moment tensors to `keep_idx`."""
    groups, idx, pos = _first_layer_param_positions(opt_sd, model)
    idx_cpu = torch.as_tensor(keep_idx, dtype=torch.long)
    state = {}
    for pid, s in opt_sd["state"].items():
        s = dict(s)
        if pos[pid] in idx:
            for k, v in list(s.items()):
                if torch.is_tensor(v) and v.dim() == 2 and v.shape[1] == n_old:
                    s[k] = v.index_select(1, idx_cpu.to(v.device)).clone()
        state[pid] = s
    return {"state": state, "param_groups": groups}


def _split_output(model, sd, opt_sd):
    """Preserve the legacy parameter order and append independent copies of the output slots."""
    sd = dict(sd)
    names = list(dict(model.named_parameters()))
    extra = [n for n in names if n.startswith("extra_heads.")]
    if opt_sd is not None:
        opt_sd = copy.deepcopy(opt_sd)
        groups = opt_sd["param_groups"]
        if len(groups) != 1 or len(groups[0]["params"]) != len(names) - len(extra) or names[-len(extra):] != extra:
            raise GrowError("actor split expects the trainer's single ordered Adam parameter group")
        ids = groups[0]["params"]
    for name in extra:
        source = f"pi.{len(model.pi) - 1}.{name.rsplit('.', 1)[1]}"
        sd[name] = sd[source].clone()
        if opt_sd is not None:
            old_id, new_id = ids[names.index(source)], max(ids) + 1
            ids.append(new_id)
            if old_id in opt_sd["state"]:
                opt_sd["state"][new_id] = copy.deepcopy(opt_sd["state"][old_id])
    return sd, opt_sd


def load_grown(model, opt, rms, src: dict, n_obs: int, new_features: dict | None = None, load_opt: bool = True,
               log=None) -> bool:
    """Model, observation statistics and (load_opt) optimiser state of a checkpoint dict into model / opt / rms,
    grown to n_obs entries and/or split into actor heads if requested. Returns True for either migration."""
    sd, n_old = src["model"], int(src["n_obs"])
    st = src["rms"]
    old_features = (src.get("env_config") or {}).get("features")
    opt_sd = src["opt"] if load_opt else None
    split = model.actor_heads == "ball_type" and "extra_heads.0.weight" not in sd
    if split:
        sd, opt_sd = _split_output(model, sd, opt_sd)
        if log:
            log("split actor output into wood / paper / stone heads")
    elif model.actor_heads == "single" and "extra_heads.0.weight" in sd:
        raise GrowError("cannot merge trained heads; use --actor-heads ball_type or a pre-split checkpoint")
    if n_old == n_obs:
        model.load_state_dict(sd)
        rms.load_state_dict(st)
        if load_opt:
            opt.load_state_dict(remap_optimizer_state(opt_sd, opt, model))
        return split
    if n_old > n_obs:
        keep_idx, dropped = prune_keep_indices(old_features, new_features, n_old, n_obs)
        model.load_state_dict(prune_model_state(sd, n_old, keep_idx))
        rms.load_state_dict(prune_rms_state(st, keep_idx))
        if load_opt:
            opt.load_state_dict(remap_optimizer_state(prune_optimizer_state(opt_sd, model, n_old, keep_idx), opt, model))
        if log is not None:
            log(f"policy pruned from {n_old} to {n_obs} observation entries (dropped {', '.join(dropped)})")
        return True
    check_prefix(old_features, new_features, n_old, n_obs)
    model.load_state_dict(grow_model_state(sd, n_old, n_obs))
    rms.load_state_dict(grow_rms_state(st, n_old, n_obs))
    if load_opt:
        opt.load_state_dict(remap_optimizer_state(grow_optimizer_state(opt_sd, model, n_old, n_obs), opt, model))
    if log is not None:
        log(f"policy grown from {n_old} to {n_obs} observation entries (zero input weights; Adam for the new columns: "
            f"zero first moments, second moments seeded with the row mean of the old columns; observation statistics "
            f"mean 0 / var 1)")
    return True
