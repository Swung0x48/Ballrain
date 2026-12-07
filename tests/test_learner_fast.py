"""Tests and parity checks for Wave 1 learner & GPU update optimizations."""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_m2  # noqa: E402
from ballrain.train.ppo import (ActorCritic, RunningMeanStd, gae, gae_batch_gpu, normalize, normalize_tensor,
                                ppo_update, rms_stats_tensors)  # noqa: E402
from ballrain.train.sil import SILBuffer  # noqa: E402


def _ref_sil_offer(buf_state: dict, chunks: list, raw: np.ndarray, act: np.ndarray, ret: np.ndarray,
                   adv: np.ndarray, adv_std: float, *, adv_min: float, horizon: int,
                   max_pending: int, sector_col: int | None):
    """Exact reference scalar SILBuffer.offer() loop (pre-vectorization baseline)."""
    pending = buf_state["pending"]
    thr = adv_min * adv_std if adv_std > 0 else np.inf
    committed = []
    off = 0

    def discard_rows(st):
        if st["rows"]:
            buf_state["discarded"] += len(st["rows"])
            st["rows"].clear()
        st["ep_id"] = None

    for c in chunks:
        T = len(c["actions"])
        key = (c.get("wid"), c.get("copy"))
        st = pending.get(key)
        cand_arr = np.flatnonzero(adv[off:off + T] > thr)
        if st is None and len(cand_arr) == 0:
            off += T
            continue
        if st is None:
            st = {"n": 0, "rows": [], "worker_uid": None, "chunk_seq": None, "ep_id": None}
            pending[key] = st
        wuid = c.get("worker_uid")
        cseq = c.get("chunk_seq")
        if st["rows"]:
            if wuid != st.get("worker_uid"):
                discard_rows(st)
            elif cseq is not None or st.get("chunk_seq") is not None:
                prev_seq = st.get("chunk_seq")
                if cseq is None or prev_seq is None or int(cseq) != int(prev_seq) + 1:
                    discard_rows(st)
        st["worker_uid"] = wuid
        st["chunk_seq"] = None if cseq is None else int(cseq)

        raw_ep_id = c.get("episode_id")
        if raw_ep_id is None:
            ep_ids = None
            if st["rows"] and st.get("ep_id") is not None:
                discard_rows(st)
        else:
            if st["rows"] and st.get("ep_id") is None:
                discard_rows(st)
            if np.ndim(raw_ep_id) == 0:
                ep_val = raw_ep_id.item() if isinstance(raw_ep_id, np.generic) else raw_ep_id
                ep_ids = [ep_val] * T
            else:
                ep_arr = np.asarray(raw_ep_id)
                if len(ep_arr) != T:
                    discard_rows(st)
                    ep_ids = None
                else:
                    ep_ids = ep_arr.tolist()

        rows = st["rows"]
        if not rows and len(cand_arr) == 0:
            pending.pop(key, None)
            off += T
            continue

        ends = np.flatnonzero(np.asarray(c.get("terminated", np.zeros(T, bool)))
                              | np.asarray(c.get("truncated", np.zeros(T, bool))))
        if "end_reasons" in c and c["end_reasons"] is not None:
            er = c["end_reasons"]
            end_at = {int(idx): er.get(int(idx)) for idx in ends.tolist()}
        else:
            eps = c.get("episodes") or []
            reasons = [e.get("end") for e in eps] if len(eps) == len(ends) else [None] * len(ends)
            end_at = dict(zip(ends.tolist(), reasons))
        cand = set(cand_arr.tolist())
        for t in range(T):
            ep_t = None if ep_ids is None else ep_ids[t]
            if rows and ep_t is not None and st.get("ep_id") is not None and ep_t != st["ep_id"]:
                discard_rows(st)
            st["n"] += 1
            i = off + t
            if t in cand:
                key_t = float(raw[i, sector_col]) if sector_col is not None else st["n"] + horizon
                rows.append([key_t, np.array(raw[i], dtype=np.float32, copy=True), int(act[i]), float(ret[i]),
                             float(adv[i] / adv_std)])
                if ep_t is not None:
                    st["ep_id"] = ep_t
            if t in end_at:
                if rows:
                    if end_at[t] == "LevelFinish":
                        buf_state["confirmed"] += len(rows)
                        committed.extend(rows)
                    else:
                        buf_state["discarded"] += len(rows)
                    rows.clear()
                st["ep_id"] = None
                continue
            k = 0
            if sector_col is not None:
                sec = float(raw[i, sector_col])
                while k < len(rows) and rows[k][0] < sec - 1e-6:
                    k += 1
            else:
                while k < len(rows) and rows[k][0] <= st["n"]:
                    k += 1
            if k:
                buf_state["confirmed"] += k
                committed.extend(rows[:k])
                del rows[:k]
                if not rows:
                    st["ep_id"] = None
        if len(rows) > max_pending:
            buf_state["discarded"] += len(rows) - max_pending
            del rows[:len(rows) - max_pending]
        if not rows:
            pending.pop(key, None)
        off += T
    return committed


@pytest.mark.parametrize("sector_col", [2, None])
def test_sil_offer_fuzz_parity_and_speed(sector_col):
    rng = np.random.default_rng(123 if sector_col is not None else 456)
    buf = SILBuffer(capacity=4096, adv_min=1.5, horizon=7, max_pending=25, sector_col=sector_col)
    ref_state = {"pending": {}, "confirmed": 0, "discarded": 0}
    ref_committed_all = []
    n_obs = 12
    seqs = {w: 0 for w in range(6)}
    ep_cur = {w: 1 for w in range(6)}

    for step_idx in range(15):
        chunks = []
        raw_parts, act_parts, ret_parts, adv_parts = [], [], [], []
        for _ in range(rng.integers(3, 10)):
            w = int(rng.integers(0, 6))
            T = int(rng.integers(4, 48))
            if rng.random() < 0.12:
                seqs[w] += int(rng.integers(1, 3))  # chunk gap
            else:
                seqs[w] += 1
            wuid = f"w{w}-{step_idx // 5 if rng.random() < 0.2 else 0}"
            term = np.zeros(T, dtype=bool)
            trunc = np.zeros(T, dtype=bool)
            ep_arr = np.empty(T, dtype=np.int64)
            end_reasons = {}
            cur_ep = ep_cur[w]
            raw = rng.normal(size=(T, n_obs)).astype(np.float32)
            sec_val = float(rng.choice([0.25, 0.5, 0.75, 1.0]))
            for t in range(T):
                if rng.random() < 0.05:
                    cur_ep += 1  # abrupt episode_id change without end flag
                ep_arr[t] = cur_ep
                if rng.random() < 0.08:
                    sec_val = float(min(1.0, sec_val + 0.25))
                elif rng.random() < 0.03:
                    sec_val = float(max(0.25, sec_val - 0.25))  # non-monotonic sector dip
                raw[t, 2] = sec_val
                if rng.random() < 0.07:
                    if rng.random() < 0.7:
                        term[t] = True
                        end_reasons[t] = rng.choice(["LevelFinish", "BallOff", None])
                    else:
                        trunc[t] = True
                        end_reasons[t] = rng.choice(["stall", "cap"])
                    cur_ep += 1
                    sec_val = 0.25
            ep_cur[w] = cur_ep
            ep_field = int(ep_arr[0]) if (np.all(ep_arr == ep_arr[0]) and rng.random() < 0.3) else ep_arr
            if rng.random() < 0.05:
                ep_field = None
            c = {
                "actions": rng.integers(0, 9, size=T, dtype=np.int64),
                "terminated": term,
                "truncated": trunc,
                "wid": w,
                "copy": f"c{w}",
                "worker_uid": wuid,
                "chunk_seq": seqs[w],
                "episode_id": ep_field,
                "end_reasons": end_reasons if rng.random() < 0.8 else None,
                "episodes": [{"end": end_reasons[idx]} for idx in np.flatnonzero(term | trunc)],
            }
            adv = rng.normal(0.0, 2.0, size=T).astype(np.float32)
            ret = rng.normal(0.0, 1.0, size=T).astype(np.float32)
            chunks.append(c)
            raw_parts.append(raw)
            act_parts.append(c["actions"])
            ret_parts.append(ret)
            adv_parts.append(adv)

        raw_all = np.concatenate(raw_parts)
        act_all = np.concatenate(act_parts)
        ret_all = np.concatenate(ret_parts)
        adv_all = np.concatenate(adv_parts)
        adv_std = float(rng.choice([1.25, 0.0]))

        buf.offer(chunks, raw_all, act_all, ret_all, adv_all, adv_std)
        ref_c = _ref_sil_offer(ref_state, chunks, raw_all, act_all, ret_all, adv_all, adv_std,
                               adv_min=1.5, horizon=7, max_pending=25, sector_col=sector_col)
        ref_committed_all.extend(ref_c)

        assert buf.confirmed == ref_state["confirmed"]
        assert buf.discarded == ref_state["discarded"]
        assert set(buf.pending.keys()) == set(ref_state["pending"].keys())
        for k in buf.pending:
            assert buf.pending[k]["n"] == ref_state["pending"][k]["n"]
            assert buf.pending[k]["ep_id"] == ref_state["pending"][k]["ep_id"]
            assert len(buf.pending[k]["rows"]) == len(ref_state["pending"][k]["rows"])
            for r_got, r_ref in zip(buf.pending[k]["rows"], ref_state["pending"][k]["rows"]):
                assert r_got[0] == r_ref[0]
                np.testing.assert_array_equal(r_got[1], r_ref[1])
                assert r_got[2:] == r_ref[2:]
        if ref_committed_all:
            assert len(buf) == len(ref_committed_all)
            np.testing.assert_array_equal(buf.raw, np.stack([r[1] for r in ref_committed_all]))
            np.testing.assert_array_equal(buf.act, np.asarray([r[2] for r in ref_committed_all], np.int64))
            np.testing.assert_array_equal(buf.ret, np.asarray([r[3] for r in ref_committed_all], np.float32))
            np.testing.assert_array_equal(buf.score, np.asarray([r[4] for r in ref_committed_all], np.float32))


def test_sil_offer_latency_under_0_3ms():
    rng = np.random.default_rng(7)
    C, T, n_obs = 64, 256, 349
    raw_all = rng.normal(size=(C * T, n_obs)).astype(np.float32)
    raw_all[:, 4] = 0.25
    act_all = np.zeros(C * T, dtype=np.int64)
    ret_all = np.ones(C * T, dtype=np.float32)
    adv_all = np.zeros(C * T, dtype=np.float32)
    adv_all[10::1024] = 3.5
    chunks = [{
        "actions": act_all[i * T:(i + 1) * T],
        "terminated": np.zeros(T, dtype=bool),
        "truncated": np.zeros(T, dtype=bool),
        "episodes": [],
        "wid": i % 16,
        "copy": f"c{i % 16}",
        "episode_id": np.full(T, i // 16 + 1, dtype=np.int64),
        "worker_uid": f"u{i % 16}",
        "chunk_seq": i // 16,
    } for i in range(C)]
    buf = SILBuffer(capacity=65536, adv_min=2.0, sector_col=4)
    times = []
    for _ in range(30):
        buf.pending.clear()
        buf.raw = None
        buf.act = np.zeros(0, dtype=np.int64)
        buf.ret = np.zeros(0, dtype=np.float32)
        buf.score = np.zeros(0, dtype=np.float32)
        t0 = time.perf_counter()
        buf.offer(chunks, raw_all, act_all, ret_all, adv_all, 1.0)
        times.append((time.perf_counter() - t0) * 1e3)
    assert float(np.median(times)) < 0.3, f"sil.offer median {np.median(times):.3f} ms >= 0.3 ms"


@pytest.mark.parametrize("C,T", [(64, 256), (128, 128), (4096, 4), (37, 53), (16, 1)])
def test_gpu_gae_block_scan_parity_and_cudagraph(C, T):
    dev = torch.device("cuda:0")
    rng = np.random.default_rng(100 + C + T)
    rew = rng.normal(size=(C, T)).astype(np.float32)
    val = rng.normal(size=(C, T)).astype(np.float32)
    term = rng.random((C, T)) < 0.04
    trunc = (rng.random((C, T)) < 0.03) & (~term)
    tval = rng.normal(size=(C, T)).astype(np.float32)
    lval = rng.normal(size=(C,)).astype(np.float32)

    ref_a, ref_r = [], []
    for c in range(C):
        a_c, r_c = gae({
            "rewards": rew[c], "values": val[c], "terminated": term[c],
            "truncated": trunc[c], "trunc_values": tval[c], "last_value": float(lval[c]),
        }, 0.997, 0.95, 0.1)
        ref_a.append(a_c)
        ref_r.append(r_c)
    ref_a_np = np.stack(ref_a)
    ref_r_np = np.stack(ref_r)

    r_t = torch.as_tensor(rew, device=dev)
    v_t = torch.as_tensor(val, device=dev)
    term_t = torch.as_tensor(term, device=dev)
    trunc_t = torch.as_tensor(trunc, device=dev)
    tv_t = torch.as_tensor(tval, device=dev)
    lv_t = torch.as_tensor(lval, device=dev)

    for _ in range(2):
        adv_t, ret_t = gae_batch_gpu(r_t, v_t, term_t, trunc_t, tv_t, lv_t, 0.997, 0.95, 0.1)
        np.testing.assert_allclose(adv_t.cpu().numpy(), ref_a_np, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(ret_t.cpu().numpy(), ref_r_np, rtol=0.0, atol=1e-6)


def test_packed_3head_and_whole_epoch_cudagraph_gpu_rng():
    dev = torch.device("cuda:0")
    torch.manual_seed(55)
    n_obs, n_act, n = 349, 9, 1024
    m = ActorCritic(n_obs, n_act, (256, 256), "tanh", "ball_type").to(dev)
    x = torch.randn(64, n_obs, device=dev)
    x[:, 1:4] = -1.0
    x[torch.arange(64, device=dev), 1 + (torch.arange(64, device=dev) % 3)] = 1.0
    # Compare packed CUDA actor_logits vs CPU ActorCritic
    m_cpu = copy.deepcopy(m).cpu()
    with torch.no_grad():
        l_gpu = m.actor_logits(x).cpu().numpy()
        l_cpu = m_cpu.actor_logits(x.cpu()).numpy()
    np.testing.assert_allclose(l_gpu, l_cpu, rtol=1e-5, atol=1e-5)

    # Whole-epoch CUDAGraph with GPU RNG (gen=None) + _foreach_copy_ backup
    opt = torch.optim.Adam(m.parameters(), lr=3e-4, eps=1e-5, fused=True, capturable=True)
    obs = torch.randn(n, n_obs, device=dev)
    obs[:, 1:4] = -1.0
    obs[torch.arange(n, device=dev), 1 + (torch.arange(n, device=dev) % 3)] = 1.0
    batch = {
        "obs": obs,
        "actions": torch.randint(0, n_act, (n,), device=dev),
        "logp": torch.full((n,), -2.2, device=dev),
        "adv": torch.randn(n, device=dev),
        "ret": torch.randn(n, device=dev),
    }
    st0 = ppo_update(m, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=None)
    st1 = ppo_update(m, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=None)
    st2 = ppo_update(m, opt, batch, 2, 256, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=None)
    assert "nonfinite" not in st0 and "nonfinite" not in st1 and "nonfinite" not in st2
    assert len(opt._ppo_cuda_graphs) == 1

    # Nonfinite guard restores exact model & optimizer state using _foreach_copy_ backup
    snap_m = {k: v.detach().clone() for k, v in m.state_dict().items()}
    snap_s = {p: opt.state[p]["step"].clone() for p in m.parameters()}
    bad = dict(batch)
    bad["logp"] = batch["logp"].clone()
    bad["adv"] = batch["adv"].clone()
    bad["logp"][0] = -1e4
    bad["adv"][0] = -50.0
    st_nf = ppo_update(m, opt, bad, 2, 256, 0.2, 0.5, 0.01, 0.5, device="cuda:0", gen=None)
    assert "nonfinite" in st_nf
    for k, v in snap_m.items():
        assert torch.equal(v, m.state_dict()[k])
    for p, s0 in snap_s.items():
        assert torch.equal(s0, opt.state[p]["step"])


def test_teacher_evaluator_cudagraph_parity():
    dev = torch.device("cuda:0")
    torch.manual_seed(77)
    n_obs, n_act, n_rows = 64, 9, 512
    t0_m = ActorCritic(48, n_act, (64, 64), "tanh", "ball_type").to(dev).eval()
    t1_m = ActorCritic(64, n_act, (64, 64), "tanh", "single").to(dev).eval()
    rms0 = RunningMeanStd(48)
    rms1 = RunningMeanStd(64)
    rng = np.random.default_rng(77)
    rms0.update(rng.normal(size=(256, 48)).astype(np.float32))
    rms1.update(rng.normal(size=(256, 64)).astype(np.float32))
    r0_sd, r1_sd = rms0.state_dict(), rms1.state_dict()
    teacher = {
        "model": t0_m, "rms": r0_sd, "col": 4, "lo": 0.2, "hi": 0.8, "u0": 0, "n_obs": 48,
        "rms_gpu": rms_stats_tensors(r0_sd, dev),
        "extra": [{
            "model": t1_m, "rms": r1_sd, "lo": 0.5, "hi": 0.7, "n_obs": 64,
            "camera": "own", "weight": 2.5, "rms_gpu": rms_stats_tensors(r1_sd, dev),
        }],
    }

    def cam_view_cpu(raw):
        out = np.array(raw, copy=True)
        out[:, 10] = 1.0
        return out

    def cam_view_gpu(raw_t):
        out = raw_t.clone()
        out[:, 10] = 1.0
        return out

    ev = train_m2.TeacherEvaluator(teacher, True, "tas", cam_view_cpu, cam_view_gpu, n_obs, n_act, dev)
    raw = rng.normal(size=(n_rows, n_obs)).astype(np.float32)
    raw[:, 0] = 1.0
    raw[:, 1:4] = -1.0
    raw[np.arange(n_rows), 1 + (np.arange(n_rows) % 3)] = 1.0
    raw[:, 4] = np.linspace(0.0, 1.0, n_rows, dtype=np.float32)
    raw_t = torch.as_tensor(raw, device=dev)

    lt_ref, mask_ref, w_ref = ev.eval_cpu(raw)
    for _ in range(2):
        lt_g, mask_g, w_g = ev.eval_gpu(raw_t, use_cuda_graph=True)
        np.testing.assert_array_equal(mask_g.cpu().numpy(), mask_ref)
        np.testing.assert_allclose(w_g.cpu().numpy()[mask_ref], w_ref[mask_ref], atol=1e-6)
        np.testing.assert_allclose(lt_g.cpu().numpy()[mask_ref], lt_ref[mask_ref], rtol=1e-5, atol=1e-5)
    assert len(ev._graphs) == 1


def test_subsample_demo_before_normalize_and_rms_cache():
    dev = torch.device("cuda:0")
    n_obs = 64
    rng = np.random.default_rng(19)
    rms = RunningMeanStd(n_obs)
    rms.update(rng.normal(size=(500, n_obs)).astype(np.float32))
    rms_sd = rms.state_dict()
    rms_gpu = rms_stats_tensors(rms_sd, dev)

    n_demo = 40000
    raw = rng.normal(size=(n_demo, n_obs)).astype(np.float32)
    raw[:, 0] = 1.0
    raw[:, 1:4] = (-1.0, 1.0, -1.0)
    act = rng.integers(0, 9, size=n_demo, dtype=np.int64)
    demo = {"raw": raw, "act": act, "raw_t": torch.as_tensor(raw, device=dev), "act_t": torch.as_tensor(act, device=dev)}
    out = train_m2.subsample_demo(demo, rms_sd, rms_gpu, sample_n=16384, gen=torch.Generator(device=dev).manual_seed(9), dev=dev)
    assert out["demo_obs"].shape == (16384, n_obs)
    assert out["demo_act"].shape == (16384,)

    # Same generator yields exact same indices and exact match to normalize_tensor(..., stats=rms_gpu)
    idx_ref = torch.randint(0, n_demo, (16384,), generator=torch.Generator(device=dev).manual_seed(9), device=dev)
    ref_obs = normalize_tensor(demo["raw_t"].index_select(0, idx_ref), rms_sd, stats=rms_gpu)
    assert torch.equal(out["demo_obs"], ref_obs)
    assert torch.equal(out["demo_act"], demo["act_t"].index_select(0, idx_ref))


def test_pinned_batch_buffer_double_buffered_h2d():
    dev = torch.device("cuda:0")
    rng = np.random.default_rng(23)
    n_obs, C, T = 32, 8, 64
    pbuf = train_m2.PinnedBatchBuffer(dev, n_obs)
    for upd in range(4):
        chunks = [{
            "raw": rng.normal(size=(T, n_obs)).astype(np.float32),
            "actions": rng.integers(0, 9, size=T, dtype=np.int64),
            "logp": rng.normal(size=T).astype(np.float32),
            "rewards": rng.normal(size=T).astype(np.float32),
            "values": rng.normal(size=T).astype(np.float32),
            "terminated": rng.random(T) < 0.05,
            "truncated": rng.random(T) < 0.05,
            "trunc_values": rng.normal(size=T).astype(np.float32),
            "last_value": float(rng.normal()),
        } for _ in range(C)]
        n = C * T
        slot = pbuf.upload_chunks(chunks, n)
        np.testing.assert_array_equal(slot["gpu_raw"][:n].cpu().numpy(), np.concatenate([c["raw"] for c in chunks]))
        np.testing.assert_array_equal(slot["gpu_act"][:n].cpu().numpy(), np.concatenate([c["actions"] for c in chunks]))
        np.testing.assert_array_equal(slot["gpu_rew"][:n].cpu().numpy(), np.concatenate([c["rewards"] for c in chunks]))
        np.testing.assert_array_equal(slot["gpu_lval"][:C].cpu().numpy(), np.array([c["last_value"] for c in chunks], np.float32))
        pbuf.mark_done(slot)

    # Flat pinned vecenv upload parity
    n = C * T
    flat = {
        "raw": torch.from_numpy(rng.normal(size=(n, n_obs)).astype(np.float32)).pin_memory(),
        "actions": torch.from_numpy(rng.integers(0, 9, size=n, dtype=np.int64)).pin_memory(),
        "logp": torch.from_numpy(rng.normal(size=n).astype(np.float32)).pin_memory(),
        "rewards": torch.from_numpy(rng.normal(size=n).astype(np.float32)).pin_memory(),
        "values": torch.from_numpy(rng.normal(size=n).astype(np.float32)).pin_memory(),
        "terminated": torch.from_numpy(rng.random(n) < 0.05).pin_memory(),
        "truncated": torch.from_numpy(rng.random(n) < 0.05).pin_memory(),
        "trunc_values": torch.from_numpy(rng.normal(size=n).astype(np.float32)).pin_memory(),
        "last_values": torch.from_numpy(rng.normal(size=C).astype(np.float32)).pin_memory(),
    }
    slot = pbuf.upload_flat(flat, n, C)
    assert torch.equal(slot["gpu_raw"][:n].cpu(), flat["raw"])
    assert torch.equal(slot["gpu_lval"][:C].cpu(), flat["last_values"])
    pbuf.mark_done(slot)


def test_train_m2_hooks_and_async_ckpt_cuda_fake(tmp_path):
    a_def = train_m2.parse(["--run", "x"])
    assert not a_def.vecenv and not a_def.gpusim and not a_def.fused_ppo and not a_def.no_tf32
    sa = train_m2.saved_args(a_def)
    for k in ("vecenv", "gpusim", "fused_ppo", "no_tf32"):
        assert k in sa and sa[k] is False
    a_on = train_m2.parse(["--run", "x", "--vecenv", "--gpusim", "--fused-ppo", "--no-tf32"])
    assert a_on.vecenv and a_on.gpusim and a_on.fused_ppo and a_on.no_tf32

    from ballrain.pool import dev as pool_dev
    rec = pool_dev.fake_record(tmp_path / "rec")
    env = dict(os.environ, BALLRAIN_RUNTIME=str(tmp_path / "rt"))
    args = [
        sys.executable, str(ROOT / "scripts" / "train_m2.py"),
        "--run", "fast-smoke", "--fake", "--workers", "1", "--device", "cuda:0",
        "--record", str(rec),
        "--total-steps", "1024", "--batch-steps", "512", "--chunk", "64",
        "--minibatch", "256", "--epochs", "2", "--log-every", "1", "--ckpt-every", "1",
    ]
    p = subprocess.run(args, env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", timeout=120)
    assert p.returncode == 0, p.stdout[-3000:]
    run_dir = tmp_path / "rt" / "m2-train" / "fast-smoke"
    assert (run_dir / "latest.pt").is_file()
    ck = torch.load(run_dir / "latest.pt", weights_only=False)
    assert ck["counters"]["update"] >= 2
    assert ck["counters"]["steps"] >= 1024
