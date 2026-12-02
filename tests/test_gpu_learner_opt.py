"""Parity, safety, and transport tests for GPU learner optimizations (ppo.py, sil.py, remote.py, train_m2.py)."""
from __future__ import annotations

import copy
import queue
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ballrain.train.ppo import (ActorCritic, RunningMeanStd, gae, normalize, normalize_tensor, ppo_update, vtrace)  # noqa: E402
from ballrain.train.remote import RemoteHub  # noqa: E402
from ballrain.train.sil import SILBuffer, value_fn  # noqa: E402

HAS_CUDA = torch.cuda.is_available()


def _make_batch(n: int, n_obs: int, n_act: int = 9, seed: int = 0, ball_types=(0, 1, 2)):
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 1.0, size=(n, n_obs)).astype(np.float32)
    obs[:, 0] = 1.0
    obs[:, 1:4] = -1.0
    bt = np.asarray(ball_types, dtype=np.int64)
    chosen = bt[np.arange(n) % len(bt)]
    obs[np.arange(n), 1 + chosen] = 1.0
    act = rng.integers(0, n_act, size=n, dtype=np.int64)
    logp = rng.uniform(-3.0, -0.5, size=n).astype(np.float32)
    adv = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    ret = rng.normal(0.0, 2.0, size=n).astype(np.float32)
    return {"obs": obs, "actions": act, "logp": logp, "adv": adv, "ret": ret}


# --------------------------------------------------------------------------------------------- normalize cache & RMS

def test_normalize_cache_detects_inplace_mutation_and_preserves_fp64_prefix():
    rng = np.random.default_rng(11)
    n_obs = 64
    rms = RunningMeanStd(n_obs)
    batch = rng.normal(0.0, 5.0, size=(4000, n_obs)).astype(np.float32)
    batch[:, 0] = 1.0
    batch[:, 1:4] = (0.0, 1.0, 0.0)
    rms.update(batch)
    st = rms.state_dict()

    x = batch[0].copy()
    y1 = normalize(x, st)
    y2 = normalize(x, st)
    np.testing.assert_array_equal(y1, y2)
    assert y1[2] > 0.0  # float64 prefix preserves positive sign when mean rounds to 1.0 in float32

    # Mutating rms arrays in place must invalidate the cache immediately
    st["mean"][10] += 5.0
    y3 = normalize(x, st)
    expected3 = np.clip((x.astype(np.float64) - st["mean"]) / np.sqrt(st["var"] + 1e-8), -10.0, 10.0).astype(np.float32)
    np.testing.assert_allclose(y3, expected3, rtol=1e-5, atol=1e-5)
    assert abs(float(y3[10] - y1[10])) > 0.1

    st["var"][11] *= 4.0
    y4 = normalize(x, st)
    expected4 = np.clip((x.astype(np.float64) - st["mean"]) / np.sqrt(st["var"] + 1e-8), -10.0, 10.0).astype(np.float32)
    np.testing.assert_allclose(y4, expected4, rtol=1e-5, atol=1e-5)
    assert abs(float(y4[11] - y3[11])) > 0.05


def test_gae_and_vtrace_empty_and_exact_parity():
    a0, r0 = gae({"rewards": np.zeros(0, np.float32), "values": np.zeros(0, np.float32),
                  "terminated": np.zeros(0, bool), "truncated": np.zeros(0, bool),
                  "trunc_values": np.zeros(0, np.float32), "last_value": 0.0}, 0.99, 0.95)
    assert len(a0) == 0 and len(r0) == 0

    rng = np.random.default_rng(3)
    T = 128
    chunk = {
        "rewards": rng.normal(size=T).astype(np.float32),
        "values": rng.normal(size=T).astype(np.float32),
        "terminated": rng.random(T) < 0.05,
        "truncated": rng.random(T) < 0.05,
        "trunc_values": rng.normal(size=T).astype(np.float32),
        "last_value": 0.42,
        "logp": rng.uniform(-3.0, -0.2, size=T).astype(np.float32),
    }
    adv, ret = gae(chunk, 0.997, 0.95, 0.1)
    # Reference scalar loop
    r = chunk["rewards"].astype(np.float64) * 0.1
    v = chunk["values"].astype(np.float64)
    tv = chunk["trunc_values"].astype(np.float64)
    ref_adv = np.zeros(T, np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        if chunk["terminated"][t]:
            nv, cont = 0.0, 0.0
        elif chunk["truncated"][t]:
            nv, cont = tv[t], 0.0
        else:
            nv = v[t + 1] if t + 1 < T else float(chunk["last_value"])
            cont = 1.0
        last = (r[t] + 0.997 * nv - v[t]) + 0.997 * 0.95 * cont * last
        ref_adv[t] = last
    np.testing.assert_array_equal(adv, ref_adv.astype(np.float32))
    np.testing.assert_array_equal(ret, (ref_adv + v).astype(np.float32))

    # V-trace sanity
    lp_cur = chunk["logp"] + rng.normal(scale=0.1, size=T).astype(np.float32)
    va, vs, rho = vtrace(chunk, lp_cur, chunk["values"], 0.42, 0.997, 0.95, 0.1)
    assert va.shape == (T,) and vs.shape == (T,) and rho.shape == (T,)
    assert np.isfinite(va).all() and np.isfinite(vs).all() and np.isfinite(rho).all()


# --------------------------------------------------------------------------------------------- SIL batched offer

def test_sil_batched_offer_matches_sequential_semantics_and_skips_empty():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    T = 16
    chunks = []
    raws = []
    advs = []
    for wid in range(4):
        c = {
            "actions": np.arange(T, dtype=np.int64),
            "terminated": np.zeros(T, bool),
            "truncated": np.zeros(T, bool),
            "episodes": [],
            "wid": wid,
            "copy": f"c{wid}",
        }
        raw = np.zeros((T, 4), dtype=np.float32)
        raw[:, 0] = wid * 100 + np.arange(T, dtype=np.float32)
        raw[:, 1] = 0.25
        adv = np.zeros(T, dtype=np.float32)
        if wid in (0, 2):
            adv[2] = 5.0
            raw[8:, 1] = 0.50  # confirms row 2
        if wid == 3:
            c["terminated"][10] = True
            c["episodes"] = [{"end": "LevelFinish"}]
            adv[4] = 6.0
        chunks.append(c)
        raws.append(raw)
        advs.append(adv)
    raw_all = np.concatenate(raws)
    adv_all = np.concatenate(advs)
    act_all = np.concatenate([c["actions"] for c in chunks])
    ret_all = np.ones(len(act_all), dtype=np.float32)

    rev0 = b._rev
    added = b.offer(chunks, raw_all, act_all, ret_all, adv_all, 1.0)
    assert added == 3 and len(b) == 3 and b.confirmed == 3 and b._rev > rev0
    assert sorted(b.raw[:, 0].tolist()) == [2.0, 202.0, 304.0]
    assert not b.pending

    # Critic-only value_fn matches ActorCritic.forward value
    m = ActorCritic(4, 9, (16,), actor_heads="ball_type")
    with torch.no_grad():
        _, v_ref = m(torch.as_tensor(raw_all[:8]))
    np.testing.assert_allclose(value_fn(m)(raw_all[:8]), v_ref.numpy(), atol=1e-6)


# --------------------------------------------------------------------------------------------- RemoteHub shared pickle

def test_remote_hub_shared_params_serialization_roundtrip():
    from multiprocessing.connection import Client

    data_q: queue.Queue = queue.Queue()
    template = {"env": None, "seed": 1, "run": "test", "worker": {}}
    hub = RemoteHub(("127.0.0.1", 0), b"secret-key", data_q, template, log=lambda s: None)
    try:
        addr = hub._listener.address
        payload = {"version": 7, "model": {"w": np.arange(6, dtype=np.float32)}, "rms": {"mean": np.zeros(2)}}
        hub.publish(payload)

        c1 = Client(addr, authkey=b"secret-key")
        c2 = Client(addr, authkey=b"secret-key")
        try:
            for idx, c in enumerate((c1, c2)):
                c.send({"type": "hello", "protocol": 1, "host": f"h{idx}", "session": 1, "backend": "headless", "n_workers": 1})
                cfg = c.recv()
                assert cfg["type"] == "config"
            m1 = c1.recv()
            m2 = c2.recv()
            assert m1["type"] == "params" and m2["type"] == "params"
            assert m1["msg"]["version"] == 7 and m2["msg"]["version"] == 7
            np.testing.assert_array_equal(m1["msg"]["model"]["w"], payload["model"]["w"])
            np.testing.assert_array_equal(m2["msg"]["model"]["w"], payload["model"]["w"])
            assert hub.stats["bytes_params"] > 0
            # Verify cache returned the identical serialized bytes object for both clients
            assert hub._latest_bytes is not None and hub._latest_bytes[0] is payload
            for c in (c1, c2):
                c.send({"type": "bye"})
        finally:
            c1.close()
            c2.close()
    finally:
        hub.close()


# --------------------------------------------------------------------------------------------- CUDA parity & CUDAGraph

@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_rms_update_and_normalize_tensor_parity():
    rng = np.random.default_rng(19)
    raw = rng.normal(0.0, 10.0, size=(2048, 349)).astype(np.float32)
    raw[:, 0] = 1.0
    raw[:, 1:4] = (0.0, 0.0, 1.0)

    r_cpu = RunningMeanStd(349)
    r_gpu = RunningMeanStd(349)
    r_cpu.update(raw)
    r_gpu.update_tensor(torch.as_tensor(raw, device="cuda:0"))
    np.testing.assert_allclose(r_gpu.mean, r_cpu.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_gpu.var, r_cpu.var, rtol=1e-12, atol=1e-12)
    assert r_gpu.count == r_cpu.count

    st = r_gpu.state_dict()
    y_cpu = normalize(raw, st)
    y_gpu = normalize_tensor(torch.as_tensor(raw, device="cuda:0"), st).cpu().numpy()
    np.testing.assert_allclose(y_gpu, y_cpu, rtol=1e-5, atol=1e-5)
    assert (y_gpu[:, 3] > 0.0).all()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
@pytest.mark.parametrize("actor_heads", ["single", "ball_type"])
@pytest.mark.parametrize("value_only", [False, True])
def test_cuda_graph_ppo_update_matches_cpu_baseline(actor_heads, value_only):
    torch.manual_seed(7)
    n, n_obs, n_act = 512, 32, 9
    m0 = ActorCritic(n_obs, n_act, (64, 64), "tanh", actor_heads)
    batch = _make_batch(n, n_obs, n_act, seed=3)
    rng = np.random.default_rng(5)
    t_logp = np.log(np.full((n, n_act), 1.0 / n_act, dtype=np.float32))
    t_mask = (np.arange(n) % 3 == 0)
    # Put non-finite garbage on unmasked rows of t_logp, t_w, a_logp, and negative/NaN on unmasked a_w!
    t_logp[~t_mask] = -np.inf
    t_w = np.where(np.arange(n) % 2 == 0, 2.0, 1.0).astype(np.float32)
    t_w[~t_mask] = np.nan
    a_logp = np.log(np.full((n, n_act), 1.0 / n_act, dtype=np.float32))
    a_w = np.zeros(n, dtype=np.float32)
    a_w[:64] = 1.0 / 64.0
    a_w[64:96] = -1.5  # negative unmasked anchor weight must be ignored (like legacy wa[wa > 0])
    a_w[96:112] = np.nan  # NaN unmasked anchor weight must not poison the sum
    a_logp[64:] = -np.inf
    d_obs = _make_batch(128, n_obs, n_act, seed=8)["obs"]
    d_act = rng.integers(0, n_act, size=128, dtype=np.int64)
    s_obs = _make_batch(128, n_obs, n_act, seed=9)["obs"]
    s_act = rng.integers(0, n_act, size=128, dtype=np.int64)
    s_ret = rng.normal(1.0, 1.0, size=128).astype(np.float32)

    # Warm up CPU and GPU twins with 1 identical step so Adam state is populated and CUDAGraph activates!
    m_cpu = copy.deepcopy(m0)
    o_cpu = torch.optim.Adam(m_cpu.parameters(), lr=3e-4, eps=1e-5)
    l0, v0 = m_cpu(torch.as_tensor(batch["obs"][:32]))
    (l0.sum() + v0.sum()).backward()
    o_cpu.step()
    o_cpu.zero_grad(set_to_none=True)

    m_gpu = copy.deepcopy(m_cpu).to("cuda:0")
    o_gpu = torch.optim.Adam(m_gpu.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
    o_gpu.load_state_dict(copy.deepcopy(o_cpu.state_dict()))
    for g in o_gpu.param_groups:
        g["fused"] = True
        g["capturable"] = True
    for st in o_gpu.state.values():
        if "step" in st and torch.is_tensor(st["step"]):
            st["step"] = st["step"].to("cuda:0")

    kw = dict(
        epochs=2, minibatch=128, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
        teacher_logp=t_logp, teacher_mask=t_mask, teacher_coef=0.1, teacher_weight=t_w,
        anchor_logp=a_logp, anchor_weight=a_w, anchor_coef=0.1, value_only=value_only,
        demo_obs=d_obs, demo_act=d_act, demo_coef=0.1, demo_batch=32,
        sil_obs=s_obs, sil_act=s_act, sil_ret=s_ret, sil_coef=0.1, sil_scale=1.0, sil_batch=32,
    )
    # Run 2 updates: update 1 captures graph, update 2 replays cached graph (no extra capture!)
    keys_after_u1 = None
    for upd in range(2):
        st_cpu = ppo_update(m_cpu, o_cpu, batch, device="cpu", gen=torch.Generator().manual_seed(10 + upd), **kw)
        st_gpu = ppo_update(m_gpu, o_gpu, batch, device="cuda:0", gen=torch.Generator().manual_seed(10 + upd), **kw)
        assert "nonfinite" not in st_cpu and "nonfinite" not in st_gpu
        for k in st_cpu:
            if np.isnan(st_cpu[k]):
                assert np.isnan(st_gpu[k]), k
            else:
                np.testing.assert_allclose(st_gpu[k], st_cpu[k], rtol=1e-4, atol=1e-5, err_msg=f"stat {k} upd {upd}")
        for (name, p_cpu), (_, p_gpu) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
            np.testing.assert_allclose(p_gpu.detach().cpu().numpy(), p_cpu.detach().numpy(), rtol=1e-4, atol=1e-5,
                                       err_msg=f"param {name} upd {upd}")
        if upd == 0:
            keys_after_u1 = list(o_gpu._ppo_cuda_graphs.keys())
            assert len(keys_after_u1) >= 1
        else:
            assert list(o_gpu._ppo_cuda_graphs.keys()) == keys_after_u1, "Expected CUDAGraph cache reuse on update 2"

    # Changing LR must miss the cached graph key and capture a new graph matching CPU parity!
    for g in o_cpu.param_groups:
        g["lr"] = 1e-4
    for g in o_gpu.param_groups:
        g["lr"] = 1e-4
    st_cpu = ppo_update(m_cpu, o_cpu, batch, device="cpu", gen=torch.Generator().manual_seed(99), **kw)
    st_gpu = ppo_update(m_gpu, o_gpu, batch, device="cuda:0", gen=torch.Generator().manual_seed(99), **kw)
    assert "nonfinite" not in st_cpu and "nonfinite" not in st_gpu
    assert len(o_gpu._ppo_cuda_graphs) > len(keys_after_u1), "Expected new CUDAGraph capture after LR change"
    for (name, p_cpu), (_, p_gpu) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
        np.testing.assert_allclose(p_gpu.detach().cpu().numpy(), p_cpu.detach().numpy(), rtol=1e-4, atol=1e-5,
                                   err_msg=f"param {name} after LR change")


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_ball_type_unused_head_and_nonfinite_restore():
    torch.manual_seed(21)
    n, n_obs, n_act = 128, 16, 9
    m = ActorCritic(n_obs, n_act, (32, 32), "tanh", "ball_type").to("cuda:0")
    o = torch.optim.Adam(m.parameters(), lr=1e-3, eps=1e-5, fused=True, capturable=True)
    # Warm up all 3 heads so Adam has nonzero state on every head
    b_all = _make_batch(n, n_obs, n_act, seed=1, ball_types=(0, 1, 2))
    ppo_update(m, o, b_all, 1, 64, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=torch.Generator().manual_seed(1))
    before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    step_h0 = int(o.state[m.pi[-1].weight]["step"].item())
    step_h1 = int(o.state[m.extra_heads[0].weight]["step"].item())

    # Stone-only batch (head 2): heads 0 & 1 must stay untouched even under CUDAGraph!
    b_stone = _make_batch(n, n_obs, n_act, seed=2, ball_types=(2,))
    st = ppo_update(m, o, b_stone, 2, 64, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=torch.Generator().manual_seed(2))
    assert "nonfinite" not in st
    for k in ("pi.4.weight", "pi.4.bias", "extra_heads.0.weight", "extra_heads.0.bias"):
        assert torch.equal(before[k], m.state_dict()[k]), f"{k} was modified on stone-only batch!"
    assert int(o.state[m.pi[-1].weight]["step"].item()) == step_h0
    assert int(o.state[m.extra_heads[0].weight]["step"].item()) == step_h1
    assert not torch.equal(before["extra_heads.1.weight"], m.state_dict()["extra_heads.1.weight"])

    # Non-finite minibatch on CUDA: must restore model & opt state exactly and remain usable afterward!
    before_nf = {k: v.detach().clone() for k, v in m.state_dict().items()}
    step_before_nf = {p: o.state[p]["step"].clone() for p in m.parameters() if p in o.state}
    bad = {k: v.copy() for k, v in b_all.items()}
    bad["logp"][0] = -1e4
    bad["adv"][0] = -50.0
    st_nf = ppo_update(m, o, bad, 2, 64, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=torch.Generator().manual_seed(3))
    assert "nonfinite" in st_nf and st_nf["nonfinite"]["term"] in ("pg_loss", "grad_norm", "loss")
    assert not getattr(o, "_ppo_cuda_graphs", None), "Stale CUDAGraphs must be cleared on nonfinite restore"
    for k, v in before_nf.items():
        assert torch.equal(v, m.state_dict()[k]), f"{k} was not restored on nonfinite!"
    for p, s_old in step_before_nf.items():
        assert torch.equal(s_old, o.state[p]["step"])

    # Subsequent finite update after restore must succeed cleanly (no stale CUDAGraph pointers!)
    st_ok = ppo_update(m, o, b_all, 2, 64, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=torch.Generator().manual_seed(4))
    assert "nonfinite" not in st_ok and np.isfinite(st_ok["pg_loss"])


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_graph_with_target_kl_captures_reuses_and_matches_cpu():
    torch.manual_seed(31)
    n, n_obs, n_act = 512, 32, 9
    m_cpu = ActorCritic(n_obs, n_act, (64, 64), "tanh", "ball_type")
    o_cpu = torch.optim.Adam(m_cpu.parameters(), lr=3e-4, eps=1e-5)
    batch = _make_batch(n, n_obs, n_act, seed=13)
    # Use near-on-policy old log-probs so approx_kl stays well below 1.5 * 0.0134
    with torch.no_grad():
        logits0, _ = m_cpu(torch.as_tensor(batch["obs"]))
        lp0 = torch.log_softmax(logits0, -1).gather(-1, torch.as_tensor(batch["actions"])[:, None]).squeeze(-1).numpy()
    batch["logp"] = lp0.astype(np.float32)

    # Warm up 1 step so Adam state is populated and CUDAGraph activates immediately
    l0, v0 = m_cpu(torch.as_tensor(batch["obs"][:32]))
    (l0.sum() + v0.sum()).backward()
    o_cpu.step()
    o_cpu.zero_grad(set_to_none=True)

    m_gpu = copy.deepcopy(m_cpu).to("cuda:0")
    o_gpu = torch.optim.Adam(m_gpu.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
    o_gpu.load_state_dict(copy.deepcopy(o_cpu.state_dict()))
    for g in o_gpu.param_groups:
        g["fused"] = True
        g["capturable"] = True
    for st in o_gpu.state.values():
        if "step" in st and torch.is_tensor(st["step"]):
            st["step"] = st["step"].to("cuda:0")

    keys_u1 = None
    for upd in range(2):
        st_cpu = ppo_update(m_cpu, o_cpu, batch, epochs=2, minibatch=128, clip=0.2, vf_coef=0.5, ent_coef=0.01,
                            max_grad_norm=0.5, device="cpu", gen=torch.Generator().manual_seed(50 + upd),
                            target_kl=0.0134)
        st_gpu = ppo_update(m_gpu, o_gpu, batch, epochs=2, minibatch=128, clip=0.2, vf_coef=0.5, ent_coef=0.01,
                            max_grad_norm=0.5, device="cuda:0", gen=torch.Generator().manual_seed(50 + upd),
                            target_kl=0.0134)
        assert "nonfinite" not in st_cpu and "nonfinite" not in st_gpu
        assert st_cpu["early_stop"] == 0.0 and st_gpu["early_stop"] == 0.0
        for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "grad_norm"):
            np.testing.assert_allclose(st_gpu[k], st_cpu[k], rtol=1e-4, atol=1e-5, err_msg=f"stat {k} upd {upd}")
        for (name, p_cpu), (_, p_gpu) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
            np.testing.assert_allclose(p_gpu.detach().cpu().numpy(), p_cpu.detach().numpy(), rtol=1e-4, atol=1e-5,
                                       err_msg=f"param {name} upd {upd}")
        if upd == 0:
            keys_u1 = list(getattr(o_gpu, "_ppo_cuda_graphs", {}).keys())
            assert len(keys_u1) > 0, "Expected CUDAGraph capture when target_kl=0.0134"
        else:
            assert list(o_gpu._ppo_cuda_graphs.keys()) == keys_u1, "Expected CUDAGraph reuse on update 2 with target_kl"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_graph_target_kl_early_stops_and_preserves_nonfinite_restore():
    torch.manual_seed(37)
    n, n_obs, n_act = 256, 16, 9
    m = ActorCritic(n_obs, n_act, (32, 32), "tanh", "ball_type").to("cuda:0")
    o = torch.optim.Adam(m.parameters(), lr=3e-3, eps=1e-5, fused=True, capturable=True)
    batch = _make_batch(n, n_obs, n_act, seed=17)
    # Warm up Adam state
    ppo_update(m, o, batch, 1, 64, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=torch.Generator().manual_seed(1))

    # Tight target_kl=1e-6 with 4 epochs (4 minibatches/epoch): must early-stop after epoch 0 via CUDAGraph!
    step_before = int(o.state[m.v[0].weight]["step"].item())
    st_stop = ppo_update(m, o, batch, epochs=4, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
                         device="cuda:0", gen=torch.Generator().manual_seed(2), target_kl=1e-6)
    step_after = int(o.state[m.v[0].weight]["step"].item())
    assert "nonfinite" not in st_stop
    assert st_stop["early_stop"] == 1.0
    assert len(getattr(o, "_ppo_cuda_graphs", {})) > 0
    assert step_after - step_before == n // 64  # stopped after 1 epoch (4 mbs), did not run all 4 epochs (16 mbs)

    # Non-finite minibatch with target_kl set: must restore state & clear stale CUDAGraphs cleanly!
    before_nf = {k: v.detach().clone() for k, v in m.state_dict().items()}
    steps_nf = {p: o.state[p]["step"].clone() for p in m.parameters() if p in o.state}
    bad = {k: v.copy() for k, v in batch.items()}
    bad["logp"][0] = -1e4
    bad["adv"][0] = -50.0
    st_nf = ppo_update(m, o, bad, epochs=2, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
                       device="cuda:0", gen=torch.Generator().manual_seed(3), target_kl=0.0134)
    assert "nonfinite" in st_nf and st_nf["early_stop"] == 0.0
    assert not getattr(o, "_ppo_cuda_graphs", None), "Stale CUDAGraphs must be cleared on nonfinite restore"
    for k, v in before_nf.items():
        assert torch.equal(v, m.state_dict()[k])
    for p, s_old in steps_nf.items():
        assert torch.equal(s_old, o.state[p]["step"])

    # Clean recovery on subsequent finite update with target_kl=0.0134
    st_ok = ppo_update(m, o, batch, epochs=2, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
                       device="cuda:0", gen=torch.Generator().manual_seed(4), target_kl=0.0134)
    assert "nonfinite" not in st_ok and np.isfinite(st_ok["pg_loss"])
    assert len(getattr(o, "_ppo_cuda_graphs", {})) > 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_graph_fluctuating_sil_and_demo_below_batch_zero_recapture_and_parity():
    """Fluctuating len(sil) < sil_batch and len(demo) < demo_batch must not re-capture CUDAGraphs and must match CPU."""
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    n, n_obs, n_act = 512, 32, 9
    sil_batch, demo_batch = 256, 64
    m_cpu = ActorCritic(n_obs, n_act, (64, 64), "tanh", "ball_type")
    o_cpu = torch.optim.Adam(m_cpu.parameters(), lr=3e-4, eps=1e-5)

    batch = _make_batch(n, n_obs, n_act, seed=41)
    # Near-on-policy logp so approx_kl stays below 1.5 * target_kl across all updates
    with torch.no_grad():
        logits0, _ = m_cpu(torch.as_tensor(batch["obs"]))
        lp0 = torch.log_softmax(logits0, -1).gather(-1, torch.as_tensor(batch["actions"])[:, None]).squeeze(-1).numpy()
    batch["logp"] = lp0.astype(np.float32)

    t_logp = torch.log_softmax(torch.randn(n, n_act), -1).numpy().astype(np.float32)
    t_mask = np.ones(n, dtype=bool)
    t_mask[::5] = False
    t_w = rng.uniform(0.5, 2.0, size=n).astype(np.float32)

    # Warm up 1 step with all 3 ball types so Adam state is populated and CUDAGraph activates on update 0
    l0, v0 = m_cpu(torch.as_tensor(batch["obs"][:32]))
    (l0.sum() + v0.sum()).backward()
    o_cpu.step()
    o_cpu.zero_grad(set_to_none=True)

    m_gpu = copy.deepcopy(m_cpu).to("cuda:0")
    o_gpu = torch.optim.Adam(m_gpu.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
    o_gpu.load_state_dict(copy.deepcopy(o_cpu.state_dict()))
    for g in o_gpu.param_groups:
        g["fused"] = True
        g["capturable"] = True
    for st in o_gpu.state.values():
        if "step" in st and torch.is_tensor(st["step"]):
            st["step"] = st["step"].to("cuda:0")

    sil_sizes = [1, 9, 13, 38, 41, 77, 89, 126, 177, 231, 255, 291]
    demo_sizes = [1, 7, 15, 23, 37, 45, 52, 63, 64, 80, 19, 110]
    keys_after_u0 = None

    for upd, (s_len, d_len) in enumerate(zip(sil_sizes, demo_sizes)):
        s_obs = _make_batch(s_len, n_obs, n_act, seed=100 + upd)["obs"]
        s_act = rng.integers(0, n_act, size=s_len).astype(np.int64)
        s_ret = rng.normal(0.5, 1.5, size=s_len).astype(np.float32)
        d_obs = _make_batch(d_len, n_obs, n_act, seed=200 + upd)["obs"]
        d_act = rng.integers(0, n_act, size=d_len).astype(np.int64)

        kw = dict(
            epochs=2, minibatch=128, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
            target_kl=0.0134,
            teacher_logp=t_logp, teacher_mask=t_mask, teacher_coef=0.1, teacher_weight=t_w,
            demo_obs=d_obs, demo_act=d_act, demo_coef=0.15, demo_batch=demo_batch,
            sil_obs=s_obs, sil_act=s_act, sil_ret=s_ret, sil_coef=0.2, sil_scale=1.25,
            sil_batch=sil_batch, sil_vcoef=0.5, sil_wmax=2.0,
        )
        st_cpu = ppo_update(m_cpu, o_cpu, batch, device="cpu", gen=torch.Generator().manual_seed(300 + upd), **kw)
        st_gpu = ppo_update(m_gpu, o_gpu, batch, device="cuda:0", gen=torch.Generator().manual_seed(300 + upd), **kw)

        assert "nonfinite" not in st_cpu and "nonfinite" not in st_gpu
        assert st_cpu["early_stop"] == 0.0 and st_gpu["early_stop"] == 0.0
        for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "grad_norm",
                  "teacher_kl", "demo_ce", "demo_acc", "sil_pg", "sil_w", "sil_pos", "sil_n"):
            np.testing.assert_allclose(st_gpu[k], st_cpu[k], rtol=1e-4, atol=1e-5,
                                       err_msg=f"stat {k} upd {upd} (sil={s_len}, demo={d_len})")
        for (name, p_cpu), (_, p_gpu) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
            np.testing.assert_allclose(p_gpu.detach().cpu().numpy(), p_cpu.detach().numpy(), rtol=1e-4, atol=1e-5,
                                       err_msg=f"param {name} upd {upd} (sil={s_len}, demo={d_len})")

        cache_keys = list(getattr(o_gpu, "_ppo_cuda_graphs", {}).keys())
        assert 1 <= len(cache_keys) <= 2, f"Expected <=2 CUDAGraphs, got {len(cache_keys)} at upd {upd}"
        if upd == 0:
            keys_after_u0 = cache_keys
        else:
            assert cache_keys == keys_after_u0, (
                f"Unexpected CUDAGraph re-capture at upd {upd} (sil={s_len}, demo={d_len})"
            )


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
def test_cuda_graph_padded_sil_demo_preserves_ball_type_unused_heads():
    """Padded SIL/demo batches on stone-only ball_type rows must leave paper/wood heads untouched & un-captured."""
    torch.manual_seed(43)
    rng = np.random.default_rng(43)
    n, n_obs, n_act = 256, 24, 9
    m_cpu = ActorCritic(n_obs, n_act, (32, 32), "tanh", "ball_type")
    o_cpu = torch.optim.Adam(m_cpu.parameters(), lr=3e-4, eps=1e-5)

    def _stone_only_obs(rows: int, seed: int) -> np.ndarray:
        b = _make_batch(rows, n_obs, n_act, seed=seed)["obs"]
        b[:, 0] = 1.0
        b[:, 1:4] = -1.0  # context() == 0 (stone only; paper & wood unused)
        return b

    batch = _make_batch(n, n_obs, n_act, seed=43)
    batch["obs"] = _stone_only_obs(n, seed=43)
    with torch.no_grad():
        logits0, _ = m_cpu(torch.as_tensor(batch["obs"]))
        lp0 = torch.log_softmax(logits0, -1).gather(-1, torch.as_tensor(batch["actions"])[:, None]).squeeze(-1).numpy()
    batch["logp"] = lp0.astype(np.float32)

    # Warm up stone-only so paper/wood heads stay absent from opt.state
    l0, v0 = m_cpu(torch.as_tensor(batch["obs"][:32]))
    (l0.sum() + v0.sum()).backward()
    o_cpu.step()
    o_cpu.zero_grad(set_to_none=True)

    m_gpu = copy.deepcopy(m_cpu).to("cuda:0")
    o_gpu = torch.optim.Adam(m_gpu.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
    o_gpu.load_state_dict(copy.deepcopy(o_cpu.state_dict()))
    for g in o_gpu.param_groups:
        g["fused"] = True
        g["capturable"] = True
    for st in o_gpu.state.values():
        if "step" in st and torch.is_tensor(st["step"]):
            st["step"] = st["step"].to("cuda:0")

    paper_init = {k: v.detach().clone() for k, v in m_gpu.state_dict().items() if "extra_heads" in k}
    assert len(paper_init) > 0

    for upd, (s_len, d_len) in enumerate([(1, 1), (3, 5), (7, 11), (19, 31), (64, 64)]):
        kw = dict(
            epochs=2, minibatch=64, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
            target_kl=0.0134,
            demo_obs=_stone_only_obs(d_len, seed=500 + upd),
            demo_act=rng.integers(0, n_act, size=d_len).astype(np.int64),
            demo_coef=0.1, demo_batch=64,
            sil_obs=_stone_only_obs(s_len, seed=600 + upd),
            sil_act=rng.integers(0, n_act, size=s_len).astype(np.int64),
            sil_ret=rng.normal(0.5, 1.0, size=s_len).astype(np.float32),
            sil_coef=0.2, sil_scale=1.0, sil_batch=64, sil_vcoef=0.5, sil_wmax=2.0,
        )
        st_cpu = ppo_update(m_cpu, o_cpu, batch, device="cpu", gen=torch.Generator().manual_seed(700 + upd), **kw)
        st_gpu = ppo_update(m_gpu, o_gpu, batch, device="cuda:0", gen=torch.Generator().manual_seed(700 + upd), **kw)
        for k in ("pg_loss", "v_loss", "demo_ce", "demo_acc", "sil_pg", "sil_w", "sil_pos"):
            np.testing.assert_allclose(st_gpu[k], st_cpu[k], rtol=1e-4, atol=1e-5, err_msg=f"{k} upd {upd}")
        for (name, p_cpu), (_, p_gpu) in zip(m_cpu.named_parameters(), m_gpu.named_parameters()):
            np.testing.assert_allclose(p_gpu.detach().cpu().numpy(), p_cpu.detach().numpy(), rtol=1e-4, atol=1e-5,
                                       err_msg=f"param {name} upd {upd}")

    # Unused paper/wood heads must be untouched and absent from Adam state; exactly 1 graph captured
    for k, v0 in paper_init.items():
        assert torch.equal(v0, m_gpu.state_dict()[k]), f"Unused head {k} mutated!"
    for name, p in m_gpu.named_parameters():
        if "extra_heads" in name:
            assert p not in o_gpu.state, f"Unused head {name} entered Adam state!"
    assert len(getattr(o_gpu, "_ppo_cuda_graphs", {})) == 1


def test_value_only_skips_teacher_terms_in_train_m2():
    """train_m2 must gate teacher_terms on `not value_only` during --value-warmup, matching ppo_update(value_only=True)."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "scripts" / "train_m2.py").read_text(encoding="utf-8")
    assert "value_only = updates_this_process < a.value_warmup" in src
    assert "if (teacher is not None and not value_only) else (None, None, 0.0, None)" in src

    torch.manual_seed(47)
    n, n_obs, n_act = 128, 16, 9
    batch = _make_batch(n, n_obs, n_act, seed=47)
    t_logp = torch.log_softmax(torch.randn(n, n_act), -1).numpy().astype(np.float32)
    t_mask = np.ones(n, dtype=bool)

    m1 = ActorCritic(n_obs, n_act, (32, 32), "tanh", "ball_type")
    m2 = copy.deepcopy(m1)
    o1 = torch.optim.Adam(m1.parameters(), lr=3e-4, eps=1e-5)
    o2 = torch.optim.Adam(m2.parameters(), lr=3e-4, eps=1e-5)
    st1 = ppo_update(m1, o1, batch, 2, 64, 0.2, 0.5, 0.01, 0.5, device="cpu",
                     gen=torch.Generator().manual_seed(11),
                     teacher_logp=t_logp, teacher_mask=t_mask, teacher_coef=0.5, value_only=True)
    st2 = ppo_update(m2, o2, batch, 2, 64, 0.2, 0.5, 0.01, 0.5, device="cpu",
                     gen=torch.Generator().manual_seed(11),
                     teacher_logp=None, teacher_mask=None, teacher_coef=0.0, value_only=True)
    for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "grad_norm"):
        assert st1[k] == st2[k]
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)
