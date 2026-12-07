"""Drop-in fused CUDA MLP + PPO + Adam update API for Ballrain ActorCritic."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn

from ballrain.train.ppo import ActorCritic, ppo_update
from ballrain.train.fused_ppo_cuda.build import get_extension

_GRAPH_CACHE_MAX = 8
_SPLIT_K_GEMM = 4
_SPLIT_K_FC3 = 8


def _pad32(x: int) -> int:
    return ((x + 31) // 32) * 32


def _extract_model_parts(model: ActorCritic) -> dict[str, Any] | None:
    """Extract linear layers for the r10-compatible ActorCritic(n_obs, n_act, (h1, h2), 'tanh', heads)."""
    if not isinstance(model, ActorCritic):
        return None
    if model.actor_heads not in ("single", "ball_type"):
        return None
    if len(model.pi) != 5 or len(model.v) != 5:
        return None
    if not (isinstance(model.pi[0], nn.Linear) and isinstance(model.pi[1], nn.Tanh)
            and isinstance(model.pi[2], nn.Linear) and isinstance(model.pi[3], nn.Tanh)
            and isinstance(model.pi[4], nn.Linear)):
        return None
    if not (isinstance(model.v[0], nn.Linear) and isinstance(model.v[1], nn.Tanh)
            and isinstance(model.v[2], nn.Linear) and isinstance(model.v[3], nn.Tanh)
            and isinstance(model.v[4], nn.Linear)):
        return None
    n_obs = int(model.pi[0].in_features)
    h1 = int(model.pi[0].out_features)
    h2 = int(model.pi[2].out_features)
    n_act = int(model.pi[4].out_features)
    if int(model.v[0].in_features) != n_obs or int(model.v[0].out_features) != h1 or int(model.v[2].out_features) != h2:
        return None
    if int(model.v[4].out_features) != 1 or n_act > 16:
        return None
    n_heads = 3 if model.actor_heads == "ball_type" else 1
    if n_heads == 3 and len(getattr(model, "extra_heads", ())) != 2:
        return None
    h2_pad = _pad32(h2)
    total_out = n_heads * n_act
    smem_floats = (total_out + 1) * h2_pad + 2 * total_out + 17
    if smem_floats * 4 > 49152:
        return None

    heads = [model.pi[4]] + (list(model.extra_heads) if n_heads == 3 else [])
    for m in (model.pi[0], model.pi[2], model.v[0], model.v[2], model.v[4], *heads):
        if m.weight.dtype != torch.float32 or m.bias.dtype != torch.float32:
            return None
        if not m.weight.is_contiguous() or not m.bias.is_contiguous():
            return None

    return {
        "n_obs": n_obs,
        "h1": h1,
        "h2": h2,
        "n_act": n_act,
        "n_heads": n_heads,
        "is_ball_type": model.actor_heads == "ball_type",
        "W_pi0": model.pi[0].weight, "b_pi0": model.pi[0].bias,
        "W_pi2": model.pi[2].weight, "b_pi2": model.pi[2].bias,
        "W_h0": heads[0].weight, "b_h0": heads[0].bias,
        "W_h1": heads[1].weight if n_heads == 3 else None,
        "b_h1": heads[1].bias if n_heads == 3 else None,
        "W_h2": heads[2].weight if n_heads == 3 else None,
        "b_h2": heads[2].bias if n_heads == 3 else None,
        "W_v0": model.v[0].weight, "b_v0": model.v[0].bias,
        "W_v2": model.v[2].weight, "b_v2": model.v[2].bias,
        "W_v4": model.v[4].weight, "b_v4": model.v[4].bias,
    }


def _is_supported_adam(opt) -> bool:
    if not isinstance(opt, torch.optim.Adam):
        return False
    if type(opt).step is not torch.optim.Adam.step or "step" in opt.__dict__:
        return False
    for g in opt.param_groups:
        if g.get("amsgrad", False) or g.get("maximize", False) or g.get("differentiable", False):
            return False
    return True


def can_fuse(model: ActorCritic, opt, device) -> bool:
    """Return True if model, optimizer, and device are supported by the fused CUDA kernels."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if _extract_model_parts(model) is None:
        return False
    for p in model.parameters():
        if p.device != dev or p.dtype != torch.float32:
            return False
    if opt is not None and not _is_supported_adam(opt):
        return False
    return True


def _param_roles(model: ActorCritic) -> list[tuple[str, torch.Tensor, int]]:
    """Return ordered (name, param, role) pairs: 0=critic, 1=actor_trunk, 2=head0, 3=head1, 4=head2."""
    out = [
        ("pi.0.weight", model.pi[0].weight, 1),
        ("pi.0.bias", model.pi[0].bias, 1),
        ("pi.2.weight", model.pi[2].weight, 1),
        ("pi.2.bias", model.pi[2].bias, 1),
        ("pi.4.weight", model.pi[4].weight, 2),
        ("pi.4.bias", model.pi[4].bias, 2),
        ("v.0.weight", model.v[0].weight, 0),
        ("v.0.bias", model.v[0].bias, 0),
        ("v.2.weight", model.v[2].weight, 0),
        ("v.2.bias", model.v[2].bias, 0),
        ("v.4.weight", model.v[4].weight, 0),
        ("v.4.bias", model.v[4].bias, 0),
    ]
    if model.actor_heads == "ball_type":
        out.extend([
            ("extra_heads.0.weight", model.extra_heads[0].weight, 3),
            ("extra_heads.0.bias", model.extra_heads[0].bias, 3),
            ("extra_heads.1.weight", model.extra_heads[1].weight, 4),
            ("extra_heads.1.bias", model.extra_heads[1].bias, 4),
        ])
    return out


def _grad_tensors_for_parts(parts: dict, dev: torch.device) -> dict[str, torch.Tensor | None]:
    n_obs = parts["n_obs"]
    h1, h2 = parts["h1"], parts["h2"]
    n_act, n_heads = parts["n_act"], parts["n_heads"]
    g: dict[str, torch.Tensor | None] = {
        "pi.0.weight": torch.empty((h1, n_obs), dtype=torch.float32, device=dev),
        "pi.0.bias": torch.empty((h1,), dtype=torch.float32, device=dev),
        "pi.2.weight": torch.empty((h2, h1), dtype=torch.float32, device=dev),
        "pi.2.bias": torch.empty((h2,), dtype=torch.float32, device=dev),
        "pi.4.weight": torch.empty((n_act, h2), dtype=torch.float32, device=dev),
        "v.0.weight": torch.empty((h1, n_obs), dtype=torch.float32, device=dev),
        "v.0.bias": torch.empty((h1,), dtype=torch.float32, device=dev),
        "v.2.weight": torch.empty((h2, h1), dtype=torch.float32, device=dev),
        "v.2.bias": torch.empty((h2,), dtype=torch.float32, device=dev),
        "v.4.weight": torch.empty((1, h2), dtype=torch.float32, device=dev),
        "v.4.bias": torch.empty((1,), dtype=torch.float32, device=dev),
        "g_b_heads": torch.empty((n_heads * n_act,), dtype=torch.float32, device=dev),
    }
    g["pi.4.bias"] = g["g_b_heads"][:n_act]  # type: ignore[index]
    if n_heads == 3:
        g["extra_heads.0.weight"] = torch.empty((n_act, h2), dtype=torch.float32, device=dev)
        g["extra_heads.1.weight"] = torch.empty((n_act, h2), dtype=torch.float32, device=dev)
        g["extra_heads.0.bias"] = g["g_b_heads"][n_act:2 * n_act]  # type: ignore[index]
        g["extra_heads.1.bias"] = g["g_b_heads"][2 * n_act:3 * n_act]  # type: ignore[index]
    else:
        g["extra_heads.0.weight"] = None
        g["extra_heads.1.weight"] = None
        g["extra_heads.0.bias"] = None
        g["extra_heads.1.bias"] = None
    return g


def _alloc_workspace(parts: dict, epochs_run: int, n: int, mb_offsets: list[int], mb_sizes: list[int],
                     SM_cap: int, DM_cap: int, use_teacher: bool, has_tw: bool,
                     use_anchor: bool, use_sil: bool, use_demo: bool, dev: torch.device) -> dict[str, Any]:
    n_obs = parts["n_obs"]
    n_obs_pad = _pad32(n_obs)
    h1, h2 = parts["h1"], parts["h2"]
    h1_pad = _pad32(h1)
    h2_pad = _pad32(h2)
    n_act = parts["n_act"]
    n_heads = parts["n_heads"]
    n_mb = len(mb_sizes)
    M_max = max(mb_sizes)
    M_pi_max = M_max + SM_cap + DM_cap
    M_v_max = M_max + SM_cap
    total_out = n_heads * n_act
    has_aux = (SM_cap > 0 or DM_cap > 0)

    ws: dict[str, Any] = {
        "obs_all": torch.empty((n, n_obs), dtype=torch.float32, device=dev),
        "act_all": torch.empty((n,), dtype=torch.int64, device=dev),
        "old_lp_all": torch.empty((n,), dtype=torch.float32, device=dev),
        "adv_all": torch.empty((n,), dtype=torch.float32, device=dev),
        "ret_all": torch.empty((n,), dtype=torch.float32, device=dev),
        "perm": torch.empty((epochs_run * n,), dtype=torch.int32, device=dev),
        "mb_offsets_t": torch.tensor(mb_offsets, dtype=torch.int32, device=dev),
        "mb_sizes_t": torch.tensor(mb_sizes, dtype=torch.int32, device=dev),

        "tlp_all": torch.empty((n, n_act), dtype=torch.float32, device=dev) if use_teacher else None,
        "tmask_all": torch.empty((n,), dtype=torch.uint8, device=dev) if use_teacher else None,
        "tw_all": torch.empty((n,), dtype=torch.float32, device=dev) if (use_teacher and has_tw) else None,
        "alp_all": torch.empty((n, n_act), dtype=torch.float32, device=dev) if use_anchor else None,
        "aw_all": torch.empty((n,), dtype=torch.float32, device=dev) if use_anchor else None,

        "ep_obs_pad": torch.empty((n, n_obs_pad), dtype=torch.float32, device=dev),
        "ep_ctx": torch.empty((n,), dtype=torch.uint8, device=dev),
        "ep_act": torch.empty((n,), dtype=torch.int32, device=dev),
        "ep_old_lp": torch.empty((n,), dtype=torch.float32, device=dev),
        "ep_adv": torch.empty((n,), dtype=torch.float32, device=dev),
        "ep_ret": torch.empty((n,), dtype=torch.float32, device=dev),
        "ep_tlp": torch.empty((n, n_act), dtype=torch.float32, device=dev) if use_teacher else None,
        "ep_tmask": torch.empty((n,), dtype=torch.uint8, device=dev) if use_teacher else None,
        "ep_tw": torch.empty((n,), dtype=torch.float32, device=dev) if (use_teacher and has_tw) else None,
        "ep_alp": torch.empty((n, n_act), dtype=torch.float32, device=dev) if use_anchor else None,
        "ep_aw": torch.empty((n,), dtype=torch.float32, device=dev) if use_anchor else None,
        "ep_mb_meta": torch.empty((n_mb, 4), dtype=torch.float32, device=dev),
        "ep_head_used": torch.empty((n_mb, 4), dtype=torch.int32, device=dev),

        "ep_sobs": torch.empty((epochs_run * n_mb * SM_cap, n_obs), dtype=torch.float32, device=dev) if use_sil else None,
        "ep_sact": torch.empty((epochs_run * n_mb * SM_cap,), dtype=torch.int64, device=dev) if use_sil else None,
        "ep_sret": torch.empty((epochs_run * n_mb * SM_cap,), dtype=torch.float32, device=dev) if use_sil else None,
        "smask_buf": torch.empty((SM_cap,), dtype=torch.uint8, device=dev) if use_sil else None,
        "sis_all": (torch.arange(epochs_run * n_mb * SM_cap, dtype=torch.int32, device=dev)
                    .view(epochs_run, n_mb, SM_cap) if use_sil else None),

        "ep_dobs": torch.empty((epochs_run * n_mb * DM_cap, n_obs), dtype=torch.float32, device=dev) if use_demo else None,
        "ep_dact": torch.empty((epochs_run * n_mb * DM_cap,), dtype=torch.int64, device=dev) if use_demo else None,
        "dmask_buf": torch.empty((DM_cap,), dtype=torch.uint8, device=dev) if use_demo else None,
        "dis_all": (torch.arange(epochs_run * n_mb * DM_cap, dtype=torch.int32, device=dev)
                    .view(epochs_run, n_mb, DM_cap) if use_demo else None),

        "mb_obs_pad": torch.empty((M_pi_max if has_aux else 1, n_obs_pad), dtype=torch.float32, device=dev),
        "mb_ctx": torch.empty((M_pi_max if has_aux else 1,), dtype=torch.uint8, device=dev),
        "mb_sact": torch.empty((SM_cap,), dtype=torch.int32, device=dev) if use_sil else None,
        "mb_sret": torch.empty((SM_cap,), dtype=torch.float32, device=dev) if use_sil else None,
        "mb_smask": torch.empty((SM_cap,), dtype=torch.uint8, device=dev) if use_sil else None,
        "mb_dact": torch.empty((DM_cap,), dtype=torch.int32, device=dev) if use_demo else None,
        "mb_dmask": torch.empty((DM_cap,), dtype=torch.uint8, device=dev) if use_demo else None,

        "H1_pi": torch.empty((M_pi_max, h1_pad), dtype=torch.float32, device=dev),
        "H1_v": torch.empty((M_v_max, h1_pad), dtype=torch.float32, device=dev),
        "H2_pi": torch.empty((M_pi_max, h2_pad), dtype=torch.float32, device=dev),
        "H2_v": torch.empty((M_v_max, h2_pad), dtype=torch.float32, device=dev),
        "d_logits_compact": torch.empty((M_pi_max, n_act), dtype=torch.float32, device=dev),
        "d_v_all": torch.empty((M_v_max,), dtype=torch.float32, device=dev),
        "d_H2_pi": torch.empty((M_pi_max, h2_pad), dtype=torch.float32, device=dev),
        "d_H2_v": torch.empty((M_v_max, h2_pad), dtype=torch.float32, device=dev),
        "d_H1_pi": torch.empty((M_pi_max, h1_pad), dtype=torch.float32, device=dev),
        "d_H1_v": torch.empty((M_v_max, h1_pad), dtype=torch.float32, device=dev),

        "gW_pi2_sp": torch.empty((_SPLIT_K_GEMM, h2 * h1), dtype=torch.float32, device=dev),
        "gb_pi2_sp": torch.empty((_SPLIT_K_GEMM, h2), dtype=torch.float32, device=dev),
        "gW_v2_sp": torch.empty((_SPLIT_K_GEMM, h2 * h1), dtype=torch.float32, device=dev),
        "gb_v2_sp": torch.empty((_SPLIT_K_GEMM, h2), dtype=torch.float32, device=dev),
        "gW_pi0_sp": torch.empty((_SPLIT_K_GEMM, h1 * n_obs), dtype=torch.float32, device=dev),
        "gb_pi0_sp": torch.empty((_SPLIT_K_GEMM, h1), dtype=torch.float32, device=dev),
        "gW_v0_sp": torch.empty((_SPLIT_K_GEMM, h1 * n_obs), dtype=torch.float32, device=dev),
        "gb_v0_sp": torch.empty((_SPLIT_K_GEMM, h1), dtype=torch.float32, device=dev),
        "gW3_sp": torch.empty((_SPLIT_K_FC3, (total_out + 1) * h2), dtype=torch.float32, device=dev),
        "gb3_sp": torch.empty((_SPLIT_K_FC3, total_out + 1), dtype=torch.float32, device=dev),

        "grads": _grad_tensors_for_parts(parts, dev),
        "d_hparams": torch.zeros((16,), dtype=torch.float32, device=dev),
        "d_scalars": torch.zeros((32,), dtype=torch.float32, device=dev),
        "d_doubles": torch.zeros((4,), dtype=torch.float64, device=dev),
        "d_ints": torch.zeros((8,), dtype=torch.int32, device=dev),
        "ep_buf": torch.empty((epochs_run, n_mb, 16), dtype=torch.float32, device=dev),
    }
    return ws


def _prepare_opt_vectors(model: ActorCritic, opt, grads: dict[str, torch.Tensor | None],
                         dev: torch.device, scratch_holder: dict):
    """Prepare flat AdamParamTable vectors and track any non-capturable CPU step mirrors."""
    p_to_group = {}
    for g in opt.param_groups:
        lr = float(g["lr"])
        b1, b2 = float(g["betas"][0]), float(g["betas"][1])
        eps = float(g["eps"])
        wd = float(g["weight_decay"])
        for p in g["params"]:
            p_to_group[id(p)] = (lr, b1, b2, eps, wd)

    opt_params, opt_grads, opt_exp_avg, opt_exp_avg_sq, opt_steps = [], [], [], [], []
    opt_roles, opt_lrs, opt_b1s, opt_b2s, opt_epss, opt_wds = [], [], [], [], [], []
    cpu_step_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    for name, p, role in _param_roles(model):
        lr, b1, b2, eps, wd = p_to_group[id(p)]
        g_t = grads[name]
        st = opt.state.get(p)
        if st:
            ea = st["exp_avg"]
            eas = st["exp_avg_sq"]
            st_t = st["step"]
            if not torch.is_tensor(st_t):
                st_t = torch.tensor(float(st_t), dtype=torch.float32, device=dev)
                st["step"] = st_t
            elif st_t.device != dev:
                gpu_st = scratch_holder.get(id(p))
                if gpu_st is None:
                    gpu_st = torch.empty((), dtype=torch.float32, device=dev)
                    scratch_holder[id(p)] = gpu_st
                gpu_st.fill_(float(st_t.item()))
                cpu_step_pairs.append((st_t, gpu_st))
                st_t = gpu_st
        else:
            sc = scratch_holder.get(("dummy", name))
            if sc is None:
                sc = (
                    torch.zeros_like(p),
                    torch.zeros_like(p),
                    torch.zeros((), dtype=torch.float32, device=dev),
                )
                scratch_holder[("dummy", name)] = sc
            ea, eas, st_t = sc
        opt_params.append(p)
        opt_grads.append(g_t)
        opt_exp_avg.append(ea)
        opt_exp_avg_sq.append(eas)
        opt_steps.append(st_t)
        opt_roles.append(role)
        opt_lrs.append(lr)
        opt_b1s.append(b1)
        opt_b2s.append(b2)
        opt_epss.append(eps)
        opt_wds.append(wd)

    return {
        "opt_params": opt_params,
        "opt_grads": opt_grads,
        "opt_exp_avg": opt_exp_avg,
        "opt_exp_avg_sq": opt_exp_avg_sq,
        "opt_steps": opt_steps,
        "opt_roles": opt_roles,
        "opt_lrs": opt_lrs,
        "opt_b1s": opt_b1s,
        "opt_b2s": opt_b2s,
        "opt_epss": opt_epss,
        "opt_wds": opt_wds,
        "cpu_step_pairs": cpu_step_pairs,
    }


def _ensure_active_opt_state(model: ActorCritic, opt, obs: torch.Tensor, d_obs: torch.Tensor | None,
                             s_obs: torch.Tensor | None, value_only: bool, dev: torch.device) -> None:
    """Initialize opt.state lazily ONLY for parameters that will actually be stepped."""
    params = list(model.parameters())
    if len(opt.state) == len(params):
        return

    capturable = bool(opt.param_groups) and all(g.get("capturable", False) for g in opt.param_groups)
    active_roles = {0}
    if not value_only:
        active_roles.add(1)
        if model.actor_heads == "single":
            active_roles.add(2)
        else:
            with torch.no_grad():
                ctx_list = [model.context(obs)]
                if d_obs is not None and d_obs.shape[0] > 0:
                    ctx_list.append(model.context(d_obs))
                if s_obs is not None and s_obs.shape[0] > 0:
                    ctx_list.append(model.context(s_obs))
                ctx_all = torch.cat(ctx_list, dim=0) if len(ctx_list) > 1 else ctx_list[0]
                pres = torch.stack([(ctx_all == 0).any(), (ctx_all == 1).any(), (ctx_all == 2).any()]).cpu().tolist()
                for h, ok in enumerate(pres):
                    if ok:
                        active_roles.add(2 + h)

    for _, p, role in _param_roles(model):
        if role in active_roles and p not in opt.state:
            opt.state[p] = {
                "step": torch.zeros((), dtype=torch.float32, device=dev if capturable else "cpu"),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }


def _snapshot_state(model: ActorCritic, opt, params: list[torch.Tensor], dev: torch.device):
    """Fast GPU snapshot via pre-allocated buffers + _foreach_copy_."""
    cache = getattr(opt, "_fused_ppo_snap", None)
    if cache is None or cache["ptrs"] != tuple(p.data_ptr() for p in params):
        cache = {
            "ptrs": tuple(p.data_ptr() for p in params),
            "m_snap": [p.detach().clone() for p in params],
            "o_snap": {},
        }
        opt._fused_ppo_snap = cache

    with torch.no_grad():
        torch._foreach_copy_(cache["m_snap"], [p.detach() for p in params])

    missing_ids: set[int] = set()
    src_ea, dst_ea = [], []
    src_eas, dst_eas = [], []
    src_st, dst_st = [], []
    cpu_steps: list[tuple[torch.Tensor | None, float]] = []

    o_snap = cache["o_snap"]
    for p in params:
        st = opt.state.get(p)
        if not st:
            missing_ids.add(id(p))
            continue
        pid = id(p)
        buf = o_snap.get(pid)
        if buf is None or buf[0].shape != p.shape:
            buf = [
                torch.empty_like(p),
                torch.empty_like(p),
                torch.empty((), dtype=torch.float32, device=dev),
            ]
            o_snap[pid] = buf
        src_ea.append(st["exp_avg"])
        dst_ea.append(buf[0])
        src_eas.append(st["exp_avg_sq"])
        dst_eas.append(buf[1])
        st_t = st["step"]
        if torch.is_tensor(st_t) and st_t.device == dev:
            src_st.append(st_t)
            dst_st.append(buf[2])
        elif torch.is_tensor(st_t):
            cpu_steps.append((st_t, float(st_t.item())))
        else:
            cpu_steps.append((None, float(st_t)))

    with torch.no_grad():
        if src_ea:
            torch._foreach_copy_(dst_ea, src_ea)
            torch._foreach_copy_(dst_eas, src_eas)
        if src_st:
            torch._foreach_copy_(dst_st, src_st)

    return cache, missing_ids, cpu_steps


def _restore_state(model: ActorCritic, opt, params: list[torch.Tensor], snap_bundle, dev: torch.device):
    cache, missing_ids, cpu_steps = snap_bundle
    with torch.no_grad():
        torch._foreach_copy_([p.detach() for p in params], cache["m_snap"])
        o_snap = cache["o_snap"]
        src_ea, dst_ea = [], []
        src_eas, dst_eas = [], []
        src_st, dst_st = [], []
        cpu_idx = 0
        for p in params:
            if id(p) in missing_ids:
                opt.state.pop(p, None)
                continue
            st = opt.state.get(p)
            if not st:
                continue
            buf = o_snap[id(p)]
            src_ea.append(buf[0])
            dst_ea.append(st["exp_avg"])
            src_eas.append(buf[1])
            dst_eas.append(st["exp_avg_sq"])
            st_t = st["step"]
            if torch.is_tensor(st_t) and st_t.device == dev:
                src_st.append(buf[2])
                dst_st.append(st_t)
            else:
                _, val = cpu_steps[cpu_idx]
                cpu_idx += 1
                if torch.is_tensor(st_t):
                    st_t.fill_(val)
                else:
                    st["step"] = val
        if src_ea:
            torch._foreach_copy_(dst_ea, src_ea)
            torch._foreach_copy_(dst_eas, src_eas)
        if src_st:
            torch._foreach_copy_(dst_st, src_st)
    if hasattr(opt, "_fused_ppo_cuda_graphs"):
        opt._fused_ppo_cuda_graphs.clear()
    opt.zero_grad(set_to_none=True)


def _record_mb_stats(stats: dict, row: np.ndarray, use_teacher: bool, use_demo: bool, use_sil: bool,
                     use_anchor: bool, value_only: bool) -> None:
    has_t = float(row[14]) > 0.0
    has_a = float(row[15]) > 0.0
    if use_teacher and not value_only and has_t:
        stats["teacher_kl"].append(float(row[7]))
    if use_demo and not value_only:
        stats["demo_ce"].append(float(row[8]))
        stats["demo_acc"].append(float(row[9]))
    if use_sil and not value_only:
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
                     use_teacher: bool, use_anchor: bool, value_only: bool) -> dict:
    has_t = float(row[14]) > 0.0
    has_a = float(row[15]) > 0.0
    terms = {"pg_loss": float(row[2]), "v_loss": float(row[3]), "entropy": float(row[4])}
    if use_teacher and not value_only and has_t:
        terms["teacher_kl"] = float(row[7])
    if use_anchor and not value_only and has_a:
        terms["anchor_kl"] = float(row[13])
    terms["grad_norm"] = float(row[1])
    return {"term": next((k for k, x in terms.items() if not np.isfinite(x)), "loss"),
            "epoch": ep, "minibatch": mb, "rows": rows_np, **terms}


@torch.no_grad()
def fused_forward(model: ActorCritic, obs: torch.Tensor, *, use_tf32: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the fused CUDA forward pass (ActorCritic logits + value) for obs (B, n_obs) on CUDA."""
    parts = _extract_model_parts(model)
    if parts is None or not obs.is_cuda:
        return model(obs)
    ext = get_extension()
    dev = obs.device
    obs_c = obs.contiguous().to(dtype=torch.float32)
    M = int(obs_c.shape[0])
    n_obs = parts["n_obs"]
    n_obs_pad = _pad32(n_obs)
    h1_pad = _pad32(parts["h1"])
    h2_pad = _pad32(parts["h2"])
    obs_pad_buf = torch.empty((M, n_obs_pad), dtype=torch.float32, device=dev) if n_obs != n_obs_pad else obs_c
    H1_pi = torch.empty((M, h1_pad), dtype=torch.float32, device=dev)
    H1_v = torch.empty((M, h1_pad), dtype=torch.float32, device=dev)
    H2_pi = torch.empty((M, h2_pad), dtype=torch.float32, device=dev)
    H2_v = torch.empty((M, h2_pad), dtype=torch.float32, device=dev)
    out_logits = torch.empty((M, parts["n_act"]), dtype=torch.float32, device=dev)
    out_v = torch.empty((M,), dtype=torch.float32, device=dev)
    ext.fused_forward(
        obs_c, obs_pad_buf, H1_pi, H1_v, H2_pi, H2_v, out_logits, out_v,
        parts["W_pi0"], parts["b_pi0"], parts["W_pi2"], parts["b_pi2"],
        parts["W_h0"], parts["b_h0"], parts["W_h1"], parts["b_h1"], parts["W_h2"], parts["b_h2"],
        parts["W_v0"], parts["b_v0"], parts["W_v2"], parts["b_v2"], parts["W_v4"], parts["b_v4"],
        n_obs, parts["h1"], parts["h2"], parts["n_act"], parts["n_heads"],
        parts["is_ball_type"], bool(use_tf32),
    )
    return out_logits, out_v


def _launch_epoch_ext(ext, ws: dict, parts: dict, opt_vec: dict, mb_offsets: list[int], mb_sizes: list[int],
                      eff_teacher: bool, has_tw: bool, eff_anchor: bool, use_sil: bool, sm_cap: int,
                      use_demo: bool, dm_cap: int, epochs_run: int, value_only: bool, do_step: bool,
                      use_tf32: bool, n: int):
    ext.fused_ppo_epoch(
        ws["obs_all"], ws["act_all"], ws["old_lp_all"], ws["adv_all"], ws["ret_all"], ws["perm"],
        ws["mb_offsets_t"], ws["mb_sizes_t"], mb_offsets, mb_sizes,
        eff_teacher, has_tw, ws["tlp_all"], ws["tmask_all"], ws["tw_all"],
        eff_anchor, ws["alp_all"], ws["aw_all"],
        use_sil, sm_cap, ws["ep_sobs"], ws["ep_sact"], ws["ep_sret"], ws["smask_buf"], ws["sis_all"],
        use_demo, dm_cap, ws["ep_dobs"], ws["ep_dact"], ws["dmask_buf"], ws["dis_all"],
        ws["ep_obs_pad"], ws["ep_ctx"], ws["ep_act"], ws["ep_old_lp"], ws["ep_adv"], ws["ep_ret"],
        ws["ep_tlp"], ws["ep_tmask"], ws["ep_tw"], ws["ep_alp"], ws["ep_aw"],
        ws["ep_mb_meta"], ws["ep_head_used"],
        ws["mb_obs_pad"], ws["mb_ctx"],
        ws["mb_sact"], ws["mb_sret"], ws["mb_smask"], ws["mb_dact"], ws["mb_dmask"],
        ws["H1_pi"], ws["H1_v"], ws["H2_pi"], ws["H2_v"],
        ws["d_logits_compact"], ws["d_v_all"], ws["d_H2_pi"], ws["d_H2_v"], ws["d_H1_pi"], ws["d_H1_v"],
        ws["gW_pi2_sp"], ws["gb_pi2_sp"], ws["gW_v2_sp"], ws["gb_v2_sp"],
        ws["gW_pi0_sp"], ws["gb_pi0_sp"], ws["gW_v0_sp"], ws["gb_v0_sp"], ws["gW3_sp"], ws["gb3_sp"],
        ws["grads"]["pi.0.weight"], ws["grads"]["pi.0.bias"],
        ws["grads"]["pi.2.weight"], ws["grads"]["pi.2.bias"],
        ws["grads"]["pi.4.weight"], ws["grads"]["extra_heads.0.weight"], ws["grads"]["extra_heads.1.weight"],
        ws["grads"]["g_b_heads"],
        ws["grads"]["v.0.weight"], ws["grads"]["v.0.bias"],
        ws["grads"]["v.2.weight"], ws["grads"]["v.2.bias"],
        ws["grads"]["v.4.weight"], ws["grads"]["v.4.bias"],
        ws["d_hparams"], ws["d_scalars"], ws["d_doubles"], ws["d_ints"], ws["ep_buf"],
        parts["W_pi0"], parts["b_pi0"], parts["W_pi2"], parts["b_pi2"],
        parts["W_h0"], parts["b_h0"], parts["W_h1"], parts["b_h1"], parts["W_h2"], parts["b_h2"],
        parts["W_v0"], parts["b_v0"], parts["W_v2"], parts["b_v2"], parts["W_v4"], parts["b_v4"],
        opt_vec["opt_params"], opt_vec["opt_grads"], opt_vec["opt_exp_avg"],
        opt_vec["opt_exp_avg_sq"], opt_vec["opt_steps"], opt_vec["opt_roles"],
        opt_vec["opt_lrs"], opt_vec["opt_b1s"], opt_vec["opt_b2s"], opt_vec["opt_epss"], opt_vec["opt_wds"],
        int(epochs_run), parts["n_obs"], parts["h1"], parts["h2"], parts["n_act"], parts["n_heads"],
        parts["is_ball_type"], bool(value_only), bool(do_step), bool(use_tf32), n,
    )


def fused_ppo_minibatch_grads(
    model: ActorCritic,
    opt,
    obs: torch.Tensor,
    act: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ret: torch.Tensor,
    *,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    teacher_logp: torch.Tensor | None = None,
    teacher_mask: torch.Tensor | None = None,
    teacher_coef: float = 0.0,
    teacher_weight: torch.Tensor | None = None,
    anchor_logp: torch.Tensor | None = None,
    anchor_weight: torch.Tensor | None = None,
    anchor_coef: float = 0.0,
    value_only: bool = False,
    demo_obs: torch.Tensor | None = None,
    demo_act: torch.Tensor | None = None,
    demo_coef: float = 0.0,
    sil_obs: torch.Tensor | None = None,
    sil_act: torch.Tensor | None = None,
    sil_ret: torch.Tensor | None = None,
    sil_coef: float = 0.0,
    sil_scale: float = 1.0,
    sil_vcoef: float = 0.01,
    sil_wmax: float = 5.0,
    use_tf32: bool = True,
) -> tuple[np.ndarray, dict[str, torch.Tensor | None]]:
    """Compute a single minibatch's backward parameter gradients (unclipped) & scalar metrics without stepping."""
    parts = _extract_model_parts(model)
    if parts is None:
        raise ValueError("Unsupported model for fused_ppo_minibatch_grads")
    dev = obs.device
    ext = get_extension()
    n = int(obs.shape[0])
    use_t = teacher_logp is not None and teacher_mask is not None and teacher_coef > 0 and not value_only
    has_tw = bool(use_t and teacher_weight is not None)
    use_a = anchor_logp is not None and anchor_weight is not None and anchor_coef > 0 and not value_only
    use_d = (demo_obs is not None and demo_act is not None and demo_coef > 0 and not value_only
             and len(demo_act) > 0)
    use_s = (sil_obs is not None and sil_act is not None and sil_ret is not None and sil_coef > 0 and not value_only
             and len(sil_act) > 0 and sil_scale > 0)
    SM_cap = int(len(sil_act)) if use_s else 0
    DM_cap = int(len(demo_act)) if use_d else 0

    ws = _alloc_workspace(parts, 1, n, [0], [n], SM_cap, DM_cap, use_t, has_tw, use_a, use_s, use_d, dev)
    ws["obs_all"].copy_(obs)
    ws["act_all"].copy_(act)
    ws["old_lp_all"].copy_(old_logp)
    ws["adv_all"].copy_(adv)
    ws["ret_all"].copy_(ret)
    ws["perm"].copy_(torch.arange(n, dtype=torch.int32, device=dev))
    if use_t:
        ws["tlp_all"].copy_(teacher_logp)
        ws["tmask_all"].copy_(teacher_mask.to(dtype=torch.uint8))
        if has_tw:
            ws["tw_all"].copy_(teacher_weight)
    if use_a:
        ws["alp_all"].copy_(anchor_logp)
        ws["aw_all"].copy_(anchor_weight)
    if use_s:
        ws["ep_sobs"].copy_(sil_obs)
        ws["ep_sact"].copy_(sil_act)
        ws["ep_sret"].copy_(sil_ret)
        ws["smask_buf"].fill_(1)
    if use_d:
        ws["ep_dobs"].copy_(demo_obs)
        ws["ep_dact"].copy_(demo_act)
        ws["dmask_buf"].fill_(1)

    hp = torch.tensor([
        float(clip), float(vf_coef), float(ent_coef), float(max_grad_norm),
        float(teacher_coef if use_t else 0.0), float(anchor_coef if use_a else 0.0),
        float(demo_coef if use_d else 0.0), float(sil_coef if use_s else 0.0),
        float(sil_scale), float(sil_vcoef), float(sil_wmax),
        float(SM_cap), float(DM_cap), 0.0, 0.0, 0.0,
    ], dtype=torch.float32, device=dev)
    ws["d_hparams"].copy_(hp)

    for k, gt in ws["grads"].items():
        if gt is not None and k != "g_b_heads":
            gt.zero_()
    ws["grads"]["g_b_heads"].zero_()

    scratch: dict = {}
    opt_vec = _prepare_opt_vectors(model, opt, ws["grads"], dev, scratch)
    _launch_epoch_ext(
        ext, ws, parts, opt_vec, [0], [n],
        use_t, has_tw, use_a, use_s, SM_cap, use_d, DM_cap,
        1, bool(value_only), False, bool(use_tf32), n,
    )
    row = ws["ep_buf"][0, 0].cpu().numpy()
    active_heads = set(int(x) for x in torch.nonzero(ws["d_ints"][:3]).view(-1).cpu().tolist())
    out_grads: dict[str, torch.Tensor | None] = {}
    for name, _, role in _param_roles(model):
        if role == 1 and value_only:
            out_grads[name] = None
        elif role >= 2 and (value_only or (role - 2) not in active_heads):
            out_grads[name] = None
        else:
            out_grads[name] = ws["grads"][name].clone()  # type: ignore[union-attr]
    return row, out_grads


def fused_ppo_update(
    model: ActorCritic,
    opt,
    batch: dict,
    epochs: int,
    minibatch: int,
    clip: float,
    vf_coef: float,
    ent_coef: float,
    max_grad_norm: float,
    device="cpu",
    gen=None,
    target_kl: float | None = None,
    teacher_logp=None,
    teacher_mask=None,
    teacher_coef: float = 0.0,
    teacher_weight=None,
    anchor_logp=None,
    anchor_weight=None,
    anchor_coef: float = 0.0,
    value_only: bool = False,
    demo_obs=None,
    demo_act=None,
    demo_coef: float = 0.0,
    demo_batch: int = 256,
    sil_obs=None,
    sil_act=None,
    sil_ret=None,
    sil_coef: float = 0.0,
    sil_scale: float = 1.0,
    sil_batch: int = 256,
    sil_vcoef: float = 0.01,
    sil_wmax: float = 5.0,
    *,
    use_tf32: bool = True,
    use_cuda_graph: bool = True,
) -> dict:
    """Drop-in fused CUDA replacement for ballrain.train.ppo.ppo_update."""
    if not can_fuse(model, opt, device):
        return ppo_update(
            model, opt, batch, epochs, minibatch, clip, vf_coef, ent_coef, max_grad_norm,
            device=device, gen=gen, target_kl=target_kl,
            teacher_logp=teacher_logp, teacher_mask=teacher_mask,
            teacher_coef=teacher_coef, teacher_weight=teacher_weight,
            anchor_logp=anchor_logp, anchor_weight=anchor_weight, anchor_coef=anchor_coef,
            value_only=value_only,
            demo_obs=demo_obs, demo_act=demo_act, demo_coef=demo_coef, demo_batch=demo_batch,
            sil_obs=sil_obs, sil_act=sil_act, sil_ret=sil_ret, sil_coef=sil_coef,
            sil_scale=sil_scale, sil_batch=sil_batch, sil_vcoef=sil_vcoef, sil_wmax=sil_wmax,
        )

    ext = get_extension()
    dev = torch.device(device)
    parts = _extract_model_parts(model)
    assert parts is not None

    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=dev)
    act = torch.as_tensor(batch["actions"], dtype=torch.long, device=dev)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=dev)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=dev)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=dev)
    n = int(obs.shape[0])

    stats: dict[str, list[float]] = {
        "pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clip_frac": [], "grad_norm": []
    }
    use_teacher = teacher_logp is not None and teacher_mask is not None and teacher_coef > 0
    if use_teacher:
        t_logp = torch.as_tensor(teacher_logp, dtype=torch.float32, device=dev)
        t_mask = torch.as_tensor(teacher_mask, dtype=torch.bool, device=dev)
        t_w = None if teacher_weight is None else torch.as_tensor(teacher_weight, dtype=torch.float32, device=dev)
        stats["teacher_kl"] = []
    else:
        t_logp = t_mask = t_w = None

    use_anchor = anchor_logp is not None and anchor_weight is not None and anchor_coef > 0
    if use_anchor:
        a_logp = torch.as_tensor(anchor_logp, dtype=torch.float32, device=dev)
        a_w = torch.as_tensor(anchor_weight, dtype=torch.float32, device=dev)
        use_anchor = bool((a_w > 0).any())
        if use_anchor:
            stats["anchor_kl"] = []
    else:
        a_logp = a_w = None

    use_demo = (demo_obs is not None and demo_act is not None and demo_coef > 0 and not value_only
                and len(demo_act) > 0 and demo_batch > 0)
    if use_demo:
        d_obs = torch.as_tensor(demo_obs, dtype=torch.float32, device=dev)
        d_act = torch.as_tensor(demo_act, dtype=torch.long, device=dev)
        stats["demo_ce"], stats["demo_acc"] = [], []
    else:
        d_obs = d_act = None

    use_sil = (sil_obs is not None and sil_act is not None and sil_ret is not None and sil_coef > 0 and not value_only
               and len(sil_act) > 0 and sil_scale > 0 and sil_batch > 0)
    if use_sil:
        s_obs = torch.as_tensor(sil_obs, dtype=torch.float32, device=dev)
        s_act = torch.as_tensor(sil_act, dtype=torch.long, device=dev)
        s_ret = torch.as_tensor(sil_ret, dtype=torch.float32, device=dev)
        stats["sil_pg"], stats["sil_w"], stats["sil_pos"] = [], [], []
    else:
        s_obs = s_act = s_ret = None

    bounds = [(i, min(i + minibatch, n)) for i in range(0, n, minibatch)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < minibatch // 2:
        bounds[-2:] = [(bounds[-2][0], n)]
    mb_offsets = [b[0] for b in bounds]
    mb_sizes = [b[1] - b[0] for b in bounds]
    n_mb = len(bounds)

    dm_sz = min(demo_batch, len(d_act)) if use_demo else 0
    sm_sz = min(sil_batch, len(s_act)) if use_sil else 0
    dm_cap = int(demo_batch) if use_demo else 0
    sm_cap = int(sil_batch) if use_sil else 0
    has_tw = bool(use_teacher and t_w is not None)

    params = list(model.parameters())
    snap_bundle = _snapshot_state(model, opt, params, dev)
    _ensure_active_opt_state(model, opt, obs, d_obs, s_obs, value_only, dev)

    eff_teacher = bool(use_teacher and not value_only)
    eff_anchor = bool(use_anchor and not value_only)
    lr_tuple = tuple(float(g["lr"]) for g in opt.param_groups)
    beta_tuple = tuple((float(g["betas"][0]), float(g["betas"][1])) for g in opt.param_groups)
    eps_tuple = tuple(float(g["eps"]) for g in opt.param_groups)
    wd_tuple = tuple(float(g["weight_decay"]) for g in opt.param_groups)
    param_ptrs = tuple(p.data_ptr() for p in params)
    opt_ptrs = tuple(
        (p in opt.state,
         opt.state[p]["exp_avg"].data_ptr() if p in opt.state else 0,
         opt.state[p]["step"].data_ptr() if (p in opt.state and torch.is_tensor(opt.state[p]["step"])
                                             and opt.state[p]["step"].device == dev) else 0)
        for p in params
    )
    epochs_run = 1 if (target_kl is not None or epochs <= 1) else int(epochs)
    g_key = (
        id(model), epochs_run, n, tuple(bounds), dm_cap, sm_cap,
        eff_teacher, has_tw, eff_anchor, use_demo, use_sil, bool(value_only), bool(use_tf32),
        lr_tuple, beta_tuple, eps_tuple, wd_tuple, param_ptrs, opt_ptrs,
    )

    graph_cache = getattr(opt, "_fused_ppo_cuda_graphs", None)
    if graph_cache is None:
        graph_cache = {}
        opt._fused_ppo_cuda_graphs = graph_cache

    bundle = graph_cache.get(g_key) if use_cuda_graph else None
    if bundle is None:
        ws = _alloc_workspace(parts, epochs_run, n, mb_offsets, mb_sizes, sm_cap, dm_cap,
                              eff_teacher, has_tw, eff_anchor, use_sil, use_demo, dev)
        scratch_opt: dict = {}
        opt_vec = _prepare_opt_vectors(model, opt, ws["grads"], dev, scratch_opt)

        def run_epoch():
            _launch_epoch_ext(
                ext, ws, parts, opt_vec, mb_offsets, mb_sizes,
                eff_teacher, has_tw, eff_anchor, use_sil, sm_cap, use_demo, dm_cap,
                epochs_run, bool(value_only), True, bool(use_tf32), n,
            )

        if use_cuda_graph:
            cap_m = [p.detach().clone() for p in params]
            cap_o = {
                p: {sk: (sv.detach().clone() if torch.is_tensor(sv) else copy.deepcopy(sv))
                    for sk, sv in opt.state[p].items()}
                for p in params if p in opt.state
            }
            try:
                ws["obs_all"].copy_(obs)
                ws["act_all"].copy_(act)
                ws["old_lp_all"].copy_(old_logp)
                ws["adv_all"].zero_()
                ws["ret_all"].zero_()
                ws["perm"].copy_(torch.arange(n, dtype=torch.int32, device=dev).repeat(epochs_run))
                if eff_teacher:
                    ws["tlp_all"].zero_()
                    ws["tmask_all"].zero_()
                    if has_tw:
                        ws["tw_all"].zero_()
                if eff_anchor:
                    ws["alp_all"].zero_()
                    ws["aw_all"].zero_()
                if use_sil:
                    ws["ep_sobs"].zero_()
                    ws["ep_sact"].zero_()
                    ws["ep_sret"].zero_()
                    ws["smask_buf"].zero_()
                if use_demo:
                    ws["ep_dobs"].zero_()
                    ws["ep_dact"].zero_()
                    ws["dmask_buf"].zero_()
                ws["d_hparams"].copy_(torch.tensor([
                    float(clip), float(vf_coef), float(ent_coef), float(max_grad_norm),
                    0.0, 0.0, 0.0, 0.0, float(sil_scale), float(sil_vcoef), float(sil_wmax),
                    float(sm_sz), float(dm_sz), 0.0, 0.0, 0.0,
                ], dtype=torch.float32, device=dev))

                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    run_epoch()
                torch.cuda.current_stream(dev).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    run_epoch()
                torch.cuda.current_stream(dev).wait_stream(s)
            finally:
                with torch.no_grad():
                    torch._foreach_copy_([p.detach() for p in params], cap_m)
                    for p, st_src in cap_o.items():
                        st_dst = opt.state[p]
                        for sk, sv in st_src.items():
                            if torch.is_tensor(st_dst[sk]):
                                st_dst[sk].copy_(sv)
                            else:
                                st_dst[sk] = sv
                    for cpu_st, gpu_st in opt_vec["cpu_step_pairs"]:
                        gpu_st.fill_(float(cpu_st.item()))
            if len(graph_cache) >= _GRAPH_CACHE_MAX:
                graph_cache.pop(next(iter(graph_cache)))
            bundle = (g, ws, opt_vec, scratch_opt, run_epoch)
            graph_cache[g_key] = bundle
        else:
            bundle = (None, ws, opt_vec, scratch_opt, run_epoch)

    graph, ws, opt_vec, _scratch, run_epoch = bundle

    ws["obs_all"].copy_(obs)
    ws["act_all"].copy_(act)
    ws["old_lp_all"].copy_(old_logp)
    ws["adv_all"].copy_(adv)
    ws["ret_all"].copy_(ret)
    if eff_teacher:
        ws["tlp_all"].copy_(t_logp)
        ws["tmask_all"].copy_(t_mask.to(dtype=torch.uint8))
        if has_tw:
            ws["tw_all"].copy_(t_w)
    if eff_anchor:
        ws["alp_all"].copy_(a_logp)
        ws["aw_all"].copy_(a_w)
    if use_sil:
        ws["smask_buf"][:sm_sz] = 1
        if sm_sz < sm_cap:
            ws["smask_buf"][sm_sz:] = 0
    if use_demo:
        ws["dmask_buf"][:dm_sz] = 1
        if dm_sz < dm_cap:
            ws["dmask_buf"][dm_sz:] = 0

    hp_tensor = torch.tensor([
        float(clip), float(vf_coef), float(ent_coef), float(max_grad_norm),
        float(teacher_coef if eff_teacher else 0.0), float(anchor_coef if eff_anchor else 0.0),
        float(demo_coef if use_demo else 0.0), float(sil_coef if use_sil else 0.0),
        float(sil_scale), float(sil_vcoef), float(sil_wmax),
        float(sm_sz), float(dm_sz), 0.0, 0.0, 0.0,
    ], dtype=torch.float32, device=dev)
    ws["d_hparams"].copy_(hp_tensor)

    gen_on_cpu = gen is not None and gen.device.type == "cpu"
    stop, nonfinite, last_ep = False, None, max(0, epochs - 1)

    def _fill_epoch_inputs_batch(num_ep: int):
        """Fill ws['perm'] and aux buffers for num_ep epochs, matching ppo.py RNG order when gen is set."""
        if gen is None:
            if num_ep == 1:
                ws["perm"].copy_(torch.randperm(n, dtype=torch.int32, device=dev))
            else:
                ws["perm"].copy_(torch.rand(num_ep, n, device=dev).argsort(dim=-1).to(torch.int32).reshape(-1))
            if use_demo:
                total_mb = num_ep * n_mb
                dis = torch.randint(0, len(d_act), (total_mb, dm_sz), device=dev)
                if dm_sz < dm_cap:
                    dis = torch.cat([dis, dis[:, :1].expand(total_mb, dm_cap - dm_sz)], dim=1)
                flat_di = dis.reshape(-1)
                torch.index_select(d_obs, 0, flat_di, out=ws["ep_dobs"])
                torch.index_select(d_act, 0, flat_di, out=ws["ep_dact"])
            if use_sil:
                total_mb = num_ep * n_mb
                sis = torch.randint(0, len(s_act), (total_mb, sm_sz), device=dev)
                if sm_sz < sm_cap:
                    sis = torch.cat([sis, sis[:, :1].expand(total_mb, sm_cap - sm_sz)], dim=1)
                flat_si = sis.reshape(-1)
                torch.index_select(s_obs, 0, flat_si, out=ws["ep_sobs"])
                torch.index_select(s_act, 0, flat_si, out=ws["ep_sact"])
                torch.index_select(s_ret, 0, flat_si, out=ws["ep_sret"])
            return None

        perm_list, di_list, si_list = [], [], []
        for _ in range(num_ep):
            if gen_on_cpu:
                perm_list.append(torch.randperm(n, generator=gen, dtype=torch.int32))
                if use_demo or use_sil:
                    for _ in range(n_mb):
                        if use_demo:
                            di_list.append(torch.randint(0, len(d_act), (dm_sz,), generator=gen))
                        if use_sil:
                            si_list.append(torch.randint(0, len(s_act), (sm_sz,), generator=gen))
            else:
                perm_list.append(torch.randperm(n, generator=gen, dtype=torch.int32, device=dev))
                if use_demo or use_sil:
                    for _ in range(n_mb):
                        if use_demo:
                            di_list.append(torch.randint(0, len(d_act), (dm_sz,), generator=gen, device=dev))
                        if use_sil:
                            si_list.append(torch.randint(0, len(s_act), (sm_sz,), generator=gen, device=dev))

        perm_t = perm_list[0] if num_ep == 1 else torch.cat(perm_list, dim=0)
        if gen_on_cpu:
            ws["perm"].copy_(perm_t.to(dev, non_blocking=True))
            perm_np = perm_t.numpy()
        else:
            ws["perm"].copy_(perm_t)
            perm_np = None

        total_mb = num_ep * n_mb
        if use_demo:
            dis = torch.stack(di_list)
            if gen_on_cpu:
                dis = dis.to(dev, non_blocking=True)
            if dm_sz < dm_cap:
                dis = torch.cat([dis, dis[:, :1].expand(total_mb, dm_cap - dm_sz)], dim=1)
            flat_di = dis.reshape(-1)
            torch.index_select(d_obs, 0, flat_di, out=ws["ep_dobs"])
            torch.index_select(d_act, 0, flat_di, out=ws["ep_dact"])
        if use_sil:
            sis = torch.stack(si_list)
            if gen_on_cpu:
                sis = sis.to(dev, non_blocking=True)
            if sm_sz < sm_cap:
                sis = torch.cat([sis, sis[:, :1].expand(total_mb, sm_cap - sm_sz)], dim=1)
            flat_si = sis.reshape(-1)
            torch.index_select(s_obs, 0, flat_si, out=ws["ep_sobs"])
            torch.index_select(s_act, 0, flat_si, out=ws["ep_sact"])
            torch.index_select(s_ret, 0, flat_si, out=ws["ep_sret"])
        return perm_np

    if epochs > 0 and epochs_run == epochs:
        perm_cpu_all = _fill_epoch_inputs_batch(epochs_run)
        if graph is not None:
            graph.replay()
        else:
            run_epoch()

        ep_np_all = ws["ep_buf"].cpu().numpy()  # (epochs_run, n_mb, 16)
        fin = np.isfinite(ep_np_all[..., 0]) & np.isfinite(ep_np_all[..., 1])
        if not fin.all():
            flat_bad = int(np.flatnonzero(~fin.reshape(-1))[0])
            bad_ep, bad_mb = divmod(flat_bad, n_mb)
            last_ep = bad_ep
            for e_i in range(bad_ep + 1):
                end_k = bad_mb if e_i == bad_ep else n_mb
                for k in range(end_k):
                    _record_mb_stats(stats, ep_np_all[e_i, k], use_teacher, use_demo, use_sil, use_anchor, value_only)
            if perm_cpu_all is None:
                perm_cpu_all = ws["perm"].cpu().numpy()
            bi, bj = bounds[bad_mb]
            ep_off = bad_ep * n
            nonfinite = _build_nonfinite(
                ep_np_all[bad_ep, bad_mb], bad_ep, bad_mb, perm_cpu_all[ep_off + bi:ep_off + bj].copy(),
                use_teacher, use_anchor, value_only,
            )
        else:
            for e_i in range(epochs_run):
                for k in range(n_mb):
                    _record_mb_stats(stats, ep_np_all[e_i, k], use_teacher, use_demo, use_sil, use_anchor, value_only)
    else:
        for ep in range(epochs):
            last_ep = ep
            perm_cpu = _fill_epoch_inputs_batch(1)
            if graph is not None:
                graph.replay()
            else:
                run_epoch()

            ep_np = ws["ep_buf"][0].cpu().numpy()
            fin = np.isfinite(ep_np[:, 0]) & np.isfinite(ep_np[:, 1])
            if not fin.all():
                bad_mb = int(np.flatnonzero(~fin)[0])
                for k in range(bad_mb):
                    _record_mb_stats(stats, ep_np[k], use_teacher, use_demo, use_sil, use_anchor, value_only)
                if perm_cpu is None:
                    perm_cpu = ws["perm"].cpu().numpy()
                bi, bj = bounds[bad_mb]
                nonfinite = _build_nonfinite(
                    ep_np[bad_mb], ep, bad_mb, perm_cpu[bi:bj].copy(),
                    use_teacher, use_anchor, value_only,
                )
                break

            for k in range(n_mb):
                _record_mb_stats(stats, ep_np[k], use_teacher, use_demo, use_sil, use_anchor, value_only)
            if target_kl is not None and bool((ep_np[:, 5] > 1.5 * target_kl).any()):
                stop = True
                break

    if nonfinite is None and epochs > 0:
        if int(ws["d_ints"][4].item()) != 0:
            nonfinite = {"term": "params", "epoch": last_ep, "minibatch": -1, "rows": None}

    if nonfinite is not None:
        _restore_state(model, opt, params, snap_bundle, dev)
    else:
        for cpu_st, gpu_st in opt_vec["cpu_step_pairs"]:
            cpu_st.fill_(float(gpu_st.item()))

    out: dict[str, Any] = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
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
