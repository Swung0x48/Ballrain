"""Parity, edge-case, CUDAGraph, and non-finite guard tests for ballrain.train.fused_ppo_cuda."""

from __future__ import annotations

import copy
import math
import pytest
import torch
import torch.nn.functional as F

from ballrain.train.ppo import ActorCritic, ppo_update
from ballrain.train.fused_ppo_cuda import (
    can_fuse,
    fused_forward,
    fused_ppo_minibatch_grads,
    fused_ppo_update,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _make_batch(
    model: ActorCritic,
    n: int,
    n_obs: int,
    device: torch.device,
    *,
    seed: int = 123,
    ball_types: tuple[int, ...] = (0, 1, 2),
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    obs = torch.randn(n, n_obs, generator=g, dtype=torch.float32)
    if n_obs >= 4:
        obs[:, 1:4] = 0.0
        bt_choices = torch.tensor(ball_types, dtype=torch.long)
        idx = torch.randint(0, len(ball_types), (n,), generator=g)
        bt = bt_choices[idx]
        obs[torch.arange(n), 1 + bt] = 1.0
    obs = obs.to(device)
    with torch.no_grad():
        logits, _ = model(obs)
        dist = torch.distributions.Categorical(logits=logits)
        act = dist.sample()
        old_lp = dist.log_prob(act)
    adv = torch.randn(n, generator=g, dtype=torch.float32).to(device)
    ret = torch.randn(n, generator=g, dtype=torch.float32).to(device)
    return {"obs": obs, "actions": act, "logp": old_lp, "adv": adv, "ret": ret}


def _make_aux(
    n: int,
    n_obs: int,
    n_act: int,
    device: torch.device,
    *,
    seed: int = 456,
    n_demo: int = 300,
    n_sil: int = 240,
    ball_types: tuple[int, ...] = (0, 1, 2),
) -> dict:
    g = torch.Generator(device="cpu").manual_seed(seed)
    bt_choices = torch.tensor(ball_types, dtype=torch.long)

    t_lp = torch.log_softmax(torch.randn(n, n_act, generator=g), dim=-1).to(device)
    t_mask = ((torch.arange(n) % 3) != 0).to(device)
    t_lp[~t_mask] = float("nan")
    t_w = (torch.rand(n, generator=g) + 0.1).to(device)
    t_w[~t_mask] = float("-inf")

    a_lp = torch.log_softmax(torch.randn(n, n_act, generator=g), dim=-1).to(device)
    a_w = torch.rand(n, generator=g).to(device)
    a_w[0::2] = 0.0

    d_obs = torch.randn(n_demo, n_obs, generator=g)
    if n_obs >= 4:
        d_obs[:, 1:4] = 0.0
        d_bt = bt_choices[torch.randint(0, len(ball_types), (n_demo,), generator=g)]
        d_obs[torch.arange(n_demo), 1 + d_bt] = 1.0
    d_obs = d_obs.to(device)
    d_act = torch.randint(0, n_act, (n_demo,), generator=g).to(device)

    s_obs = torch.randn(n_sil, n_obs, generator=g)
    if n_obs >= 4:
        s_obs[:, 1:4] = 0.0
        s_bt = bt_choices[torch.randint(0, len(ball_types), (n_sil,), generator=g)]
        s_obs[torch.arange(n_sil), 1 + s_bt] = 1.0
    s_obs = s_obs.to(device)
    s_act = torch.randint(0, n_act, (n_sil,), generator=g).to(device)
    s_ret = (torch.randn(n_sil, generator=g) * 2.5).to(device)

    return {
        "teacher_logp": t_lp,
        "teacher_mask": t_mask,
        "teacher_coef": 0.15,
        "teacher_weight": t_w,
        "anchor_logp": a_lp,
        "anchor_weight": a_w,
        "anchor_coef": 0.12,
        "demo_obs": d_obs,
        "demo_act": d_act,
        "demo_coef": 0.25,
        "demo_batch": 64,
        "sil_obs": s_obs,
        "sil_act": s_act,
        "sil_ret": s_ret,
        "sil_coef": 0.2,
        "sil_scale": 0.5,
        "sil_batch": 64,
    }


def _reference_single_mb_grads(
    model: ActorCritic,
    batch: dict[str, torch.Tensor],
    *,
    clip: float,
    vf_coef: float,
    ent_coef: float,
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
    sil_obs=None,
    sil_act=None,
    sil_ret=None,
    sil_coef: float = 0.0,
    sil_scale: float = 1.0,
    sil_vcoef: float = 0.01,
    sil_wmax: float = 5.0,
) -> dict[str, torch.Tensor | None]:
    model.zero_grad(set_to_none=True)
    mb_obs = batch["obs"]
    mb_act = batch["actions"]
    mb_olp = batch["logp"]
    mb_adv = batch["adv"]
    mb_ret = batch["ret"]
    m = len(mb_act)

    logits, v = model(mb_obs)
    dist = torch.distributions.Categorical(logits=logits)
    logp = dist.log_prob(mb_act)
    ent = dist.entropy().mean()
    a_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
    ratio = (logp - mb_olp).exp()
    pg_loss = -torch.min(ratio * a_norm, ratio.clamp(1 - clip, 1 + clip) * a_norm).mean()
    v_loss = 0.5 * (v - mb_ret).pow(2).mean()
    loss = (vf_coef * v_loss) if value_only else (pg_loss + vf_coef * v_loss - ent_coef * ent)

    if not value_only and teacher_logp is not None and teacher_mask is not None and teacher_coef > 0 and teacher_mask.any():
        lp_all = F.log_softmax(logits[teacher_mask], dim=-1)
        tlp_m = teacher_logp[teacher_mask]
        kl_row = (tlp_m.exp() * (tlp_m - lp_all)).sum(dim=-1)
        if teacher_weight is not None:
            tw_m = teacher_weight[teacher_mask]
            tkl = (kl_row * tw_m).mean()
        else:
            tkl = kl_row.mean()
        loss = loss + teacher_coef * tkl

    if not value_only and anchor_logp is not None and anchor_weight is not None and anchor_coef > 0:
        am = anchor_weight > 0
        if am.any():
            lp_a = F.log_softmax(logits[am], dim=-1)
            alp_m = anchor_logp[am]
            akl_row = (alp_m.exp() * (alp_m - lp_a)).sum(dim=-1)
            akl = (akl_row * anchor_weight[am]).sum()
            loss = loss + anchor_coef * akl

    if not value_only and demo_obs is not None and demo_act is not None and demo_coef > 0 and len(demo_act) > 0:
        dlogits, _ = model(demo_obs)
        loss = loss + demo_coef * F.cross_entropy(dlogits, demo_act)

    if not value_only and sil_obs is not None and sil_act is not None and sil_ret is not None and sil_coef > 0 and len(sil_act) > 0 and sil_scale > 0:
        slogits, sv = model(sil_obs)
        sdist = torch.distributions.Categorical(logits=slogits)
        gap = sil_ret - sv
        w = (gap.detach() / sil_scale).clamp(0.0, sil_wmax)
        sil_pg = -(w * sdist.log_prob(sil_act)).mean()
        pos_gap = gap.clamp(min=0.0)
        sil_vl = 0.5 * (pos_gap / sil_scale).pow(2).mean()
        loss = loss + sil_coef * (sil_pg + sil_vcoef * sil_vl)

    loss.backward()
    return {name: (None if p.grad is None else p.grad.detach().clone()) for name, p in model.named_parameters()}


def _assert_models_close(m_ref: ActorCritic, opt_ref, m_got: ActorCritic, opt_got, atol: float) -> None:
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_got.named_parameters()):
        assert n1 == n2
        diff = (p1.detach() - p2.detach()).abs().max().item()
        assert diff <= atol, f"param {n1} diff {diff:.3e} > {atol:.3e}"
        in1, in2 = (p1 in opt_ref.state), (p2 in opt_got.state)
        assert in1 == in2, f"opt.state presence mismatch for {n1}: ref={in1}, got={in2}"
        if in1:
            ea_diff = (opt_ref.state[p1]["exp_avg"] - opt_got.state[p2]["exp_avg"]).abs().max().item()
            eas_diff = (opt_ref.state[p1]["exp_avg_sq"] - opt_got.state[p2]["exp_avg_sq"]).abs().max().item()
            assert ea_diff <= atol, f"{n1} exp_avg diff {ea_diff:.3e} > {atol:.3e}"
            assert eas_diff <= atol, f"{n1} exp_avg_sq diff {eas_diff:.3e} > {atol:.3e}"


def test_can_fuse_and_cpu_fallback():
    m_ok = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type")
    opt_ok = torch.optim.Adam(m_ok.parameters(), lr=3e-4)
    assert not can_fuse(m_ok, opt_ok, "cpu")

    m_relu = ActorCritic(349, 9, hidden=(256, 256), act="relu", actor_heads="ball_type")
    assert not can_fuse(m_relu, torch.optim.Adam(m_relu.parameters()), "cpu")

    m_1layer = ActorCritic(349, 9, hidden=(256,), act="tanh", actor_heads="single")
    assert not can_fuse(m_1layer, torch.optim.Adam(m_1layer.parameters()), "cpu")

    sgd = torch.optim.SGD(m_ok.parameters(), lr=1e-2)
    assert not can_fuse(m_ok, sgd, "cpu")

    # CPU fallback matches ppo_update identically.
    m_ref = copy.deepcopy(m_ok)
    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=3e-4, eps=1e-5)
    opt_fused = torch.optim.Adam(m_ok.parameters(), lr=3e-4, eps=1e-5)
    batch = _make_batch(m_ref, 64, 349, torch.device("cpu"))
    g1 = torch.Generator(device="cpu").manual_seed(17)
    g2 = torch.Generator(device="cpu").manual_seed(17)
    s1 = ppo_update(m_ref, opt_ref, batch, 2, 32, 0.2, 0.5, 0.01, 0.5, device="cpu", gen=g1)
    s2 = fused_ppo_update(m_ok, opt_fused, batch, 2, 32, 0.2, 0.5, 0.01, 0.5, device="cpu", gen=g2)
    assert s1 == s2
    _assert_models_close(m_ref, opt_ref, m_ok, opt_fused, atol=0.0)


@requires_cuda
def test_can_fuse_cuda_variants():
    dev = torch.device("cuda:0")
    m_bt = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    opt_bt = torch.optim.Adam(m_bt.parameters(), lr=3e-4)
    assert can_fuse(m_bt, opt_bt, dev)

    m_s = ActorCritic(128, 6, hidden=(128, 128), act="tanh", actor_heads="single").to(dev)
    opt_s = torch.optim.Adam(m_s.parameters(), lr=3e-4)
    assert can_fuse(m_s, opt_s, dev)

    assert not can_fuse(m_bt, torch.optim.SGD(m_bt.parameters(), lr=1e-2), dev)
    m_relu = ActorCritic(349, 9, hidden=(256, 256), act="relu", actor_heads="ball_type").to(dev)
    assert not can_fuse(m_relu, torch.optim.Adam(m_relu.parameters()), dev)
    m_big_act = ActorCritic(64, 17, hidden=(64, 64), act="tanh", actor_heads="single").to(dev)
    assert not can_fuse(m_big_act, torch.optim.Adam(m_big_act.parameters()), dev)


@requires_cuda
@pytest.mark.parametrize("actor_heads", ["ball_type", "single"])
@pytest.mark.parametrize("shape", [(349, (256, 256), 9), (64, (128, 128), 6), (35, (96, 64), 7)])
@pytest.mark.parametrize("use_tf32", [False, True])
def test_fused_forward_parity(actor_heads, shape, use_tf32):
    dev = torch.device("cuda:0")
    n_obs, hidden, n_act = shape
    torch.manual_seed(11)
    model = ActorCritic(n_obs, n_act, hidden=hidden, act="tanh", actor_heads=actor_heads).to(dev)
    obs = torch.randn(1024, n_obs, device=dev)
    obs[:, 0] = torch.randint(0, 3, (1024,), device=dev).float()

    with torch.no_grad():
        logits_ref, v_ref = model(obs)
    logits_got, v_got = fused_forward(model, obs, use_tf32=use_tf32)

    atol_logits = 1e-4 if not use_tf32 else 1e-3
    atol_v = 1e-4 if not use_tf32 else 1.5e-3
    assert (logits_got - logits_ref).abs().max().item() <= atol_logits
    assert (v_got - v_ref).abs().max().item() <= atol_v


@requires_cuda
@pytest.mark.parametrize("actor_heads", ["ball_type", "single"])
@pytest.mark.parametrize("use_tf32", [False, True])
def test_single_minibatch_backward_grad_parity(actor_heads, use_tf32):
    dev = torch.device("cuda:0")
    torch.manual_seed(29)
    m_ref = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads=actor_heads).to(dev)
    m_got = copy.deepcopy(m_ref)
    opt_got = torch.optim.Adam(m_got.parameters(), lr=3e-4, eps=1e-5)

    # Restrict ball types to (0, 1) so head 2 stays unused when actor_heads == "ball_type".
    bt = (0, 1) if actor_heads == "ball_type" else (0, 1, 2)
    batch = _make_batch(m_ref, 512, 349, dev, seed=71, ball_types=bt)
    aux = _make_aux(512, 349, 9, dev, seed=81, n_demo=96, n_sil=80, ball_types=bt)

    ref_grads = _reference_single_mb_grads(
        m_ref,
        batch,
        clip=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        teacher_logp=aux["teacher_logp"],
        teacher_mask=aux["teacher_mask"],
        teacher_coef=aux["teacher_coef"],
        teacher_weight=aux["teacher_weight"],
        anchor_logp=aux["anchor_logp"],
        anchor_weight=aux["anchor_weight"],
        anchor_coef=aux["anchor_coef"],
        demo_obs=aux["demo_obs"],
        demo_act=aux["demo_act"],
        demo_coef=aux["demo_coef"],
        sil_obs=aux["sil_obs"],
        sil_act=aux["sil_act"],
        sil_ret=aux["sil_ret"],
        sil_coef=aux["sil_coef"],
        sil_scale=aux["sil_scale"],
    )
    _, got_grads = fused_ppo_minibatch_grads(
        m_got,
        opt_got,
        batch["obs"],
        batch["actions"],
        batch["logp"],
        batch["adv"],
        batch["ret"],
        clip=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        max_grad_norm=0.5,
        teacher_logp=aux["teacher_logp"],
        teacher_mask=aux["teacher_mask"],
        teacher_coef=aux["teacher_coef"],
        teacher_weight=aux["teacher_weight"],
        anchor_logp=aux["anchor_logp"],
        anchor_weight=aux["anchor_weight"],
        anchor_coef=aux["anchor_coef"],
        demo_obs=aux["demo_obs"],
        demo_act=aux["demo_act"],
        demo_coef=aux["demo_coef"],
        sil_obs=aux["sil_obs"],
        sil_act=aux["sil_act"],
        sil_ret=aux["sil_ret"],
        sil_coef=aux["sil_coef"],
        sil_scale=aux["sil_scale"],
        use_tf32=use_tf32,
    )

    atol = 1e-4 if not use_tf32 else 1e-3
    for name in ref_grads:
        rg, gg = ref_grads[name], got_grads[name]
        if rg is None:
            assert gg is None, f"expected None grad for unused {name}"
        else:
            assert gg is not None, f"missing grad for {name}"
            diff = (rg - gg).abs().max().item()
            assert diff <= atol, f"grad {name} diff {diff:.3e} > {atol:.3e}"


@requires_cuda
@pytest.mark.parametrize("with_aux", [False, True])
@pytest.mark.parametrize("use_tf32", [False, True])
def test_4epoch_16mb_r10_update_parity(with_aux, use_tf32):
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    m_ref = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    m_got = copy.deepcopy(m_ref)
    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=3e-4, eps=1e-5)
    opt_got = torch.optim.Adam(m_got.parameters(), lr=3e-4, eps=1e-5)

    n, mb, epochs = 16384, 1024, 4
    batch = _make_batch(m_ref, n, 349, dev, seed=101)
    aux = _make_aux(n, 349, 9, dev, seed=202) if with_aux else {}
    max_gn = 0.2 if with_aux else 0.5  # forces active grad-norm clipping with aux

    g_ref = torch.Generator(device="cpu").manual_seed(333)
    g_got = torch.Generator(device="cpu").manual_seed(333)

    sr = ppo_update(m_ref, opt_ref, batch, epochs, mb, 0.2, 0.5, 0.01, max_gn, device=dev, gen=g_ref, **aux)
    sg = fused_ppo_update(
        m_got, opt_got, batch, epochs, mb, 0.2, 0.5, 0.01, max_gn,
        device=dev, gen=g_got, use_tf32=use_tf32, **aux,
    )

    atol = 1e-4 if not use_tf32 else 1e-3
    _assert_models_close(m_ref, opt_ref, m_got, opt_got, atol=atol)
    for k in sr:
        diff = abs(sr[k] - sg[k])
        assert diff <= atol, f"stat {k} diff {diff:.3e} > {atol:.3e}"


@requires_cuda
@pytest.mark.parametrize("value_only", [False, True])
def test_non_multiple_minibatch_and_value_only(value_only):
    dev = torch.device("cuda:0")
    torch.manual_seed(53)
    m_ref = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    m_got = copy.deepcopy(m_ref)
    pi_before = [p.detach().clone() for n, p in m_got.named_parameters() if not n.startswith("v.")]

    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=3e-4, eps=1e-5)
    opt_got = torch.optim.Adam(m_got.parameters(), lr=3e-4, eps=1e-5)

    n = 500
    batch = _make_batch(m_ref, n, 349, dev, seed=54)
    aux = _make_aux(n, 349, 9, dev, seed=55, n_demo=64, n_sil=64)
    g_ref = torch.Generator(device="cpu").manual_seed(91)
    g_got = torch.Generator(device="cpu").manual_seed(91)

    sr = ppo_update(
        m_ref, opt_ref, batch, 3, 128, 0.2, 0.5, 0.01, 0.5,
        device=dev, gen=g_ref, value_only=value_only, **aux,
    )
    sg = fused_ppo_update(
        m_got, opt_got, batch, 3, 128, 0.2, 0.5, 0.01, 0.5,
        device=dev, gen=g_got, value_only=value_only, use_tf32=False, **aux,
    )

    _assert_models_close(m_ref, opt_ref, m_got, opt_got, atol=1e-4)
    for k in sr:
        if math.isnan(sr[k]):
            assert math.isnan(sg[k])
        else:
            assert abs(sr[k] - sg[k]) <= 1e-4

    if value_only:
        pi_after = [p.detach() for n, p in m_got.named_parameters() if not n.startswith("v.")]
        for p0, p1 in zip(pi_before, pi_after):
            assert torch.equal(p0, p1)


@requires_cuda
def test_target_kl_early_stop():
    dev = torch.device("cuda:0")
    torch.manual_seed(61)
    m_ref = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    m_got = copy.deepcopy(m_ref)
    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=2e-3, eps=1e-5)
    opt_got = torch.optim.Adam(m_got.parameters(), lr=2e-3, eps=1e-5)

    batch = _make_batch(m_ref, 1024, 349, dev, seed=62)
    g_ref = torch.Generator(device="cpu").manual_seed(63)
    g_got = torch.Generator(device="cpu").manual_seed(63)

    sr = ppo_update(m_ref, opt_ref, batch, 4, 256, 0.2, 0.5, 0.01, 0.5, device=dev, gen=g_ref, target_kl=1e-4)
    sg = fused_ppo_update(
        m_got, opt_got, batch, 4, 256, 0.2, 0.5, 0.01, 0.5,
        device=dev, gen=g_got, target_kl=1e-4, use_tf32=False,
    )
    assert sr["early_stop"] == 1.0
    assert sg["early_stop"] == 1.0
    _assert_models_close(m_ref, opt_ref, m_got, opt_got, atol=1e-4)


@requires_cuda
def test_cuda_graph_fluctuating_aux_and_lr_recapture():
    dev = torch.device("cuda:0")
    torch.manual_seed(73)
    m_ref = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    m_got = copy.deepcopy(m_ref)
    opt_ref = torch.optim.Adam(m_ref.parameters(), lr=3e-4, eps=1e-5)
    opt_got = torch.optim.Adam(m_got.parameters(), lr=3e-4, eps=1e-5)

    batch = _make_batch(m_ref, 512, 349, dev, seed=74)
    g_ref = torch.Generator(device="cpu").manual_seed(75)
    g_got = torch.Generator(device="cpu").manual_seed(75)

    for step_i, (n_d, n_s) in enumerate([(80, 70), (30, 25), (120, 90)]):
        aux = _make_aux(512, 349, 9, dev, seed=80 + step_i, n_demo=n_d, n_sil=n_s)
        sr = ppo_update(m_ref, opt_ref, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev, gen=g_ref, **aux)
        sg = fused_ppo_update(
            m_got, opt_got, batch, 2, 256, 0.2, 0.5, 0.01, 0.5,
            device=dev, gen=g_got, use_tf32=False, **aux,
        )
        _assert_models_close(m_ref, opt_ref, m_got, opt_got, atol=1e-4)
        for k in sr:
            assert abs(sr[k] - sg[k]) <= 1e-4
        assert len(opt_got._fused_ppo_cuda_graphs) == 1

    # LR change triggers recapture and matches PyTorch with the new LR.
    opt_ref.param_groups[0]["lr"] = 1e-3
    opt_got.param_groups[0]["lr"] = 1e-3
    aux = _make_aux(512, 349, 9, dev, seed=90, n_demo=50, n_sil=50)
    ppo_update(m_ref, opt_ref, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev, gen=g_ref, **aux)
    fused_ppo_update(m_got, opt_got, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev, gen=g_got, use_tf32=False, **aux)
    _assert_models_close(m_ref, opt_ref, m_got, opt_got, atol=1e-4)
    assert len(opt_got._fused_ppo_cuda_graphs) == 2


@requires_cuda
def test_unused_ball_type_heads_preserved_and_absent_from_opt_state():
    dev = torch.device("cuda:0")
    torch.manual_seed(111)
    model = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    extra_before = [p.detach().clone() for p in model.extra_heads.parameters()]
    batch = _make_batch(model, 512, 349, dev, seed=112, ball_types=(0,))
    aux = _make_aux(512, 349, 9, dev, seed=113, n_demo=64, n_sil=64, ball_types=(0,))

    for _ in range(3):
        fused_ppo_update(model, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev, **aux)

    for p_before, p_now in zip(extra_before, model.extra_heads.parameters()):
        assert torch.equal(p_before, p_now.detach())
        assert p_now not in opt.state


@requires_cuda
def test_nonfinite_guard_and_rollback():
    dev = torch.device("cuda:0")
    torch.manual_seed(141)
    model = ActorCritic(349, 9, hidden=(256, 256), act="tanh", actor_heads="ball_type").to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    batch = _make_batch(model, 512, 349, dev, seed=142)

    # First run a clean step so opt.state is populated.
    clean = fused_ppo_update(model, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev)
    assert "nonfinite" not in clean

    snap_w = [p.detach().clone() for p in model.parameters()]
    snap_o = {
        p: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        for p, st in opt.state.items()
    }

    # Case A: NaN in batch['logp']
    bad_batch = {k: v.clone() for k, v in batch.items()}
    bad_batch["logp"][17] = float("nan")
    res_a = fused_ppo_update(model, opt, bad_batch, 4, 256, 0.2, 0.5, 0.01, 0.5, device=dev)
    assert "nonfinite" in res_a
    assert len(res_a["nonfinite"]["rows"]) > 0
    for p0, p1 in zip(snap_w, model.parameters()):
        assert torch.equal(p0, p1.detach())
    for p, st0 in snap_o.items():
        for k, v0 in st0.items():
            if torch.is_tensor(v0):
                assert torch.equal(v0, opt.state[p][k])

    # Case B: NaN/-Inf on masked teacher rows passes; NaN on unmasked teacher row rolls back.
    aux = _make_aux(512, 349, 9, dev, seed=143, n_demo=40, n_sil=40)
    res_b_ok = fused_ppo_update(
        model, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev,
        teacher_logp=aux["teacher_logp"], teacher_mask=aux["teacher_mask"],
        teacher_coef=0.15, teacher_weight=aux["teacher_weight"],
    )
    assert "nonfinite" not in res_b_ok

    snap_w2 = [p.detach().clone() for p in model.parameters()]
    unmasked_idx = int(torch.nonzero(aux["teacher_mask"])[0].item())
    bad_tlp = aux["teacher_logp"].clone()
    bad_tlp[unmasked_idx, 0] = float("nan")
    res_b_bad = fused_ppo_update(
        model, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device=dev,
        teacher_logp=bad_tlp, teacher_mask=aux["teacher_mask"],
        teacher_coef=0.15, teacher_weight=aux["teacher_weight"],
    )
    assert "nonfinite" in res_b_bad
    assert res_b_bad["nonfinite"]["term"] == "teacher_kl"
    for p0, p1 in zip(snap_w2, model.parameters()):
        assert torch.equal(p0, p1.detach())
