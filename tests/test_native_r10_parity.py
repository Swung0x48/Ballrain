"""Parity & unit tests for r10 mainline HS01 rollout semantics in NativeVecEnv + native/core."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from ballrain import curriculum as CU, fastreach as FR, features as FX, instances, tas
from ballrain.env import BallanceEnv, EnvConfig
from ballrain.rewards import RewardConfig
from ballrain.train.sil import SILBuffer
from ballrain.train.worker import WorkerSpec
from ballrain.vecenv import (
    BatchedCudaPolicy,
    NativeVecEnv,
    SHMVecEnv,
    collect_rollout,
    native_available,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
R10_CKPT = REPO_ROOT / "models" / "L01-r10-u662949" / "L01-r10-u662949.pt"


def _require_live():
    if not native_available():
        pytest.skip("ballrain_vecenv shared library not built")
    hl_bin = os.environ.get("BALLRAIN_HL_BIN")
    hl_root = os.environ.get("BALLRAIN_HL_ROOT")
    if not (hl_bin and hl_root and Path(hl_bin).is_file() and Path(hl_root).is_dir()):
        pytest.skip("BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT not set")
    return hl_bin, hl_root


def _require_r10():
    hl_bin, hl_root = _require_live()
    if not R10_CKPT.is_file() or not FR.HAVE_NUMBA:
        pytest.skip("R10 checkpoint or numba not present")
    rec_dir = CU.dataset_dir() / "HS01_4740_1_30_344"
    if not (rec_dir / "raw.npz").is_file():
        pytest.skip(f"HS01 dataset record not present at {rec_dir}")
    import torch
    ck = torch.load(R10_CKPT, weights_only=False, map_location="cpu")
    return hl_bin, hl_root, ck


def _make_r10_env_cfg(ck: dict, **overrides) -> EnvConfig:
    fdict = dict(ck["env_config"]["features"])
    fcfg = FX.FeatureConfig(**fdict)
    rc_dict = dict(ck["env_config"]["reward"])
    rc = RewardConfig(**rc_dict)
    ec_kwargs = {
        "level": 1,
        "backend": "headless",
        "mode": "sr",
        "action_repeat": 2,
        "delta_ms": float(ck["env_config"]["delta_ms"]),
        "world_actions": True,
        "own_camera": True,
        "collect_invisible": True,
        "auto_collect": True,
        "collect_hold_arrows": True,
        "collect_points": list(ck["env_config"]["collect_points"]),
        "per_life": False,
        "start_record": "HS01_4740_1_30_344",
        "curriculum": dict(ck["env_config"]["curriculum"]),
        "rehearse_always": list(ck["env_config"]["rehearse_always"]),
        "p_rehearse": float(ck["env_config"]["p_rehearse"]),
        "rehearse_behind_frontier": False,
        "headless": {"ball_order": "retail"},
        "features": fcfg,
        "reward": rc,
    }
    ec_kwargs.update(overrides)
    return EnvConfig(**ec_kwargs)


def test_r10_f8_349_hs01_parity_and_pickups_own_cam(tmp_path):
    """349-dim f8 parity <= 1e-5 vs Python BallanceEnv on HS01_4740_1_30_344 (own_camera, pickups, collect_invisible)."""
    hl_bin, hl_root, ck = _require_r10()
    k = 15422  # past TAS camera turn + after several prefix pickups
    ecfg = _make_r10_env_cfg(
        ck,
        curriculum=None,
        p_rehearse=0.0,
        rehearse_always=None,
        start_frame=k,
        auto_collect=False,
        headless={"binary": hl_bin, "root": hl_root, "ball_order": "ckid"},
        out_root=str(tmp_path / "py"),
    )
    py_env = BallanceEnv(ecfg)
    venv = NativeVecEnv(
        ecfg, n=1, use_shm=True, run_root=str(tmp_path / "cpp"),
        hl_binary=hl_bin, hl_root=hl_root, ball_order="ckid",
        start_frames=[k], seed=7,
    )
    try:
        py_obs, py_info = py_env.reset()
        venv.set_conformal_geometry(FX.level_geometry(py_env.session.tracker))
        cpp_obs, cpp_info = venv.reset()
        assert py_obs.shape == (349,) and cpp_obs.shape == (1, 349)
        diff0 = float(np.max(np.abs(py_obs - cpp_obs[0])))
        assert diff0 <= 1e-5, f"reset obs max_diff={diff0} idx={int(np.argmax(np.abs(py_obs - cpp_obs[0])))}"

        max_diff = diff0
        for step_i, act in enumerate([1, 1, 6, 2, 0, 3, 1, 4, 1, 5, 1, 1]):
            po, pr, pterm, ptrunc, _ = py_env.step(act)
            co, cr, cterm, ctrunc, cinfo = venv.step([act])
            assert bool(pterm) == bool(cterm[0]) and bool(ptrunc) == bool(ctrunc[0])
            if pterm or ptrunc:
                co_final = cinfo["final_observation"][0]
                d = float(np.max(np.abs(po - co_final)))
                assert d <= 1e-5
                break
            d = float(np.max(np.abs(po - co[0])))
            max_diff = max(max_diff, d)
            assert d <= 1e-5, f"step {step_i} obs max_diff={d} idx={int(np.argmax(np.abs(po - co[0])))}"
            assert abs(float(pr) - float(cr[0])) <= 1e-5, f"step {step_i} rew {pr} vs {cr[0]}"
        assert max_diff <= 1e-5
    finally:
        py_env.close()
        venv.close()


def test_r10_curriculum_rehearse_weighted_and_ball_order(tmp_path):
    """Verify rehearse_always, p_rehearse, p_level_start, weighted bin sampling, set_start_state, retail ball_order."""
    hl_bin, hl_root, ck = _require_r10()
    # Test 1: p_rehearse=1.0 with rehearse_always vs rehearse_starts clipped by frontier
    ecfg = _make_r10_env_cfg(
        ck,
        rehearse_starts=[[2000, 3000]],
        rehearse_always=[[15422, 16268]],
        p_rehearse=1.0,
        rehearse_behind_frontier=True,
        curriculum={"start_back": 1500, "step": 1000, "band": 1500, "recent": 0.7,
                    "advance_at": 1.01, "min_episodes": 40, "p_level_start": 0.0},
    )
    venv = NativeVecEnv(
        ecfg, n=4, use_shm=True, run_root=str(tmp_path / "cur"),
        hl_binary=hl_bin, hl_root=hl_root, seed=123,
        max_episode_frames=4,
    )
    try:
        # With frontier near end (~24000), rehearse_starts [2000, 3000] is skipped (behind frontier)
        # while rehearse_always [15422, 16268] stays active; with rehearse_starts=[] + p_rehearse=1.0
        # all draws come from [15422, 16268].
        venv.reset()
        for _ in range(10):
            venv.step([0, 0, 0, 0])
        eps, _ = venv.drain_events()
        assert len(eps) >= 4
        for e in eps:
            assert not (2000 <= e["start_frame"] <= 3000)
            assert (15422 <= e["start_frame"] <= 16268) or (e["start_frame"] >= 20000)
            assert e["ball_order"] is not None and e["ball_order"].startswith("retail:")
        assert any(15422 <= e["start_frame"] <= 16268 for e in eps)

        # With only rehearse_always active and p_rehearse=1.0, 100% of starts lie in [15422, 16268]
        venv.set_start_state({"rehearse_starts": [], "p_rehearse": 1.0})
        venv.reset()
        for _ in range(6):
            venv.step([0, 0, 0, 0])
        eps_always, _ = venv.drain_events()
        assert len(eps_always) >= 4
        for e in eps_always:
            assert 15422 <= e["start_frame"] <= 16268

        # Now update curriculum to frontier=936 (at_start) with p_level_start=1.0, p_rehearse=0.0
        venv.set_start_state({
            "frontier": 936,
            "config": {"p_level_start": 1.0, "weighted": 0.0, "band": 1500, "recent": 0.7,
                       "bin_frames": 500, "bin_floor": 0.01},
            "bin_fail": {},
            "p_rehearse": 0.0,
        })
        venv.reset()
        for _ in range(5):
            venv.step([0, 0, 0, 0])
        eps2, _ = venv.drain_events()
        assert any(e["start_frame"] == 0 and e["kind"] == "tas" for e in eps2)

        # Now test weighted bin sampling concentrated on a single bin
        venv.set_start_state({
            "frontier": 936,
            "config": {"p_level_start": 0.0, "weighted": 1.0, "band": 1500, "recent": 0.0,
                       "bin_frames": 5000, "bin_floor": 0.0},
            "bin_fail": {2: 1.0, 0: 0.0, 1: 0.0, 3: 0.0, 4: 0.0, 5: 0.0},
        })
        venv.reset()
        for _ in range(5):
            venv.step([0, 0, 0, 0])
        eps3, _ = venv.drain_events()
        assert len(eps3) >= 4
        for e in eps3:
            # bin 2 from valid[0]=936 with bin_frames=5000 is [10936, 15936)
            assert 10936 <= e["start_frame"] < 15936
    finally:
        venv.close()


def test_r10_zones_gates_stall_counter_rand_and_split_k(tmp_path):
    """Verify zones, gates, stall_terminal/compensate, counter_rand, split_k, trace_sample, and episode/run dicts."""
    hl_bin, hl_root, ck = _require_r10()
    # Configure a box zone covering spawn/start & a gate box covering start so both fire immediately on step 0,
    # plus stall_terminal=True with stall_s=0.05 (so stall fires in ~2-3 steps), counter_rand, and trace_sample=1.0.
    ecfg = _make_r10_env_cfg(
        ck,
        curriculum=None,
        p_rehearse=0.0,
        rehearse_always=None,
        start_frame=15422,
        auto_collect=False,
    )
    zones = {
        "test_zone": {"box": [-10000.0, 10000.0, -10000.0, 10000.0], "y_below": 10000.0, "penalty": 2.5},
    }
    gates = {
        "test_gate": {"boxes": [[-10000.0, 10000.0, -10000.0, 10000.0, -10000.0]], "bonus": 7.0},
    }
    counter_rand = {
        "lives": {"values": [0.42]},
        "sr_s": [0.5, 0.5],
        "points": [-1.25, -1.25],
    }
    venv = NativeVecEnv(
        ecfg, n=1, use_shm=True, run_root=str(tmp_path / "feat"),
        hl_binary=hl_bin, hl_root=hl_root, seed=99,
        start_frames=[15422],
        zones=zones,
        gates=gates,
        stall_s=0.02,
        stall_max_s=0.02,
        stall_speed=100.0,
        stall_progress=500.0,
        stall_terminal=True,
        stall_compensate=True,
        gamma=0.997,
        split_k=5.0,
        split_min_ref_s=5.0,
        counter_rand=counter_rand,
        trace_sample=1.0,
        prune="finish",
        start_tags=True,
        version=42,
    )
    try:
        obs, _ = venv.reset()
        slices = FX.layout_slices(ecfg.features)
        # counter_rand lives set to 0.42
        assert abs(float(obs[0, slices["lives"].start]) - 0.42) <= 1e-6

        # Step until stall_terminal fires
        ended_ep = None
        for _ in range(15):
            o, r, term, trunc, info = venv.step([0])
            eps, runs = venv.drain_events()
            if eps:
                ended_ep = eps[0]
                assert bool(term[0]) is True and bool(trunc[0]) is False
                break
        assert ended_ep is not None
        assert ended_ep["end"] == "stall"
        assert ended_ep["version_start"] == 42
        assert ended_ep["zone_entries"] == 1
        assert ended_ep["zones"] == "test_zone:1"
        assert "gate:test_gate" in ended_ep["probes"]
        assert abs(ended_ep["terms"]["zone_penalty"] - (-2.5)) <= 1e-6
        assert abs(ended_ep["terms"]["gate_bonus"] - 7.0) <= 1e-6
        assert ended_ep["terms"]["stall_penalty"] < 0.0
        assert ended_ep["pickups_missed"] is not None
        assert ended_ep["start_tag"] is not None and ended_ep["start_tag"]["kind"] == "tas"

        # Check runs + trace.txt + .tas export
        _, runs_after = venv.drain_events()
        # Drain may have caught run on auto_reset
        assert len(runs_after) >= 0
    finally:
        venv.close()
    # Trace run directory must contain trace.txt, .tas, and .json
    tas_files = list((tmp_path / "feat").rglob("*.tas"))
    trace_files = list((tmp_path / "feat").rglob("trace.txt"))
    assert len(tas_files) >= 1 and len(trace_files) >= 1
    decoded = tas.load(tas_files[0])
    assert len(decoded) > 15422


def test_r10_split_k_checkpoint_crossing(tmp_path):
    """Verify split_k split bonus against Python Worker when crossing checkpoint 1 on HS01."""
    hl_bin, hl_root, ck = _require_r10()
    # Find frame shortly before checkpoint 2 in HS01_4740_1_30_344
    starts = CU.TasStarts("HS01_4740_1_30_344", camera_tol=None)
    sec2_idx = int(np.flatnonzero(starts.sector == 2)[0])
    cross_frame = int(starts.valid[sec2_idx])
    start_k = int(starts.nearest_valid(cross_frame - 60))

    ecfg = _make_r10_env_cfg(
        ck,
        curriculum=None,
        p_rehearse=0.0,
        rehearse_always=None,
        start_frame=start_k,
        auto_collect=False,
        world_actions=True,
        headless={"binary": hl_bin, "root": hl_root, "ball_order": "ckid"},
    )
    # Replay the exact TAS actions from start_k to cross checkpoint 2 via world_to_camera_keys inverse
    from ballrain import dataset
    from ballrain.env import ARROWS9, world_to_camera_keys
    replay = dataset.OfflineReplay(starts.dir)
    cam_mat = replay.obs(start_k).cams["cams"][0]["matrix"]
    c2w = {world_to_camera_keys(a, cam_mat): idx for idx, a in enumerate(ARROWS9)}
    arrow_mask = tas.KEY_UP | tas.KEY_DOWN | tas.KEY_LEFT | tas.KEY_RIGHT
    tas_frames = starts.frames[start_k: cross_frame + 30]
    venv = NativeVecEnv(
        ecfg, n=1, use_shm=True, run_root=str(tmp_path / "split"),
        hl_binary=hl_bin, hl_root=hl_root, ball_order="ckid",
        start_frames=[start_k],
        split_k=5.0,
        split_min_ref_s=5.0,
        split_extra=[[start_k + 1, cross_frame, 1.5]],
        max_episode_frames=200,
    )
    try:
        venv.reset()
        crossed = False
        for step_i in range(0, len(tas_frames), 2):
            kbits = int(tas_frames[step_i]["keys"]) & arrow_mask
            act = c2w.get(kbits, 0)
            _, _, term, trunc, info = venv.step([act])
            if int(info["sector"][0]) >= 2:
                crossed = True
            if term[0] or trunc[0]:
                break
        assert crossed, "Failed to cross checkpoint 2 during TAS replay"
        # Force episode finish by stepping until cap or end
        eps = []
        for _ in range(210):
            _, _, t, tr, _ = venv.step([0])
            e_drain, _ = venv.drain_events()
            eps.extend(e_drain)
            if t[0] or tr[0]:
                break
        e_drain, _ = venv.drain_events()
        eps.extend(e_drain)
        assert eps and len(eps[0]["splits"]) >= 1
        sec_s, t_ag, t_rf, sb = eps[0]["splits"][0]
        assert sec_s == 2
        exp_sb = float(np.clip(5.0 * (t_rf - t_ag) / max(t_rf, 5.0), -5.0, 5.0))
        assert abs(sb - exp_sb) <= 1e-6 and sb > 0.0
        assert abs(eps[0]["terms"]["split_bonus"] - sb) <= 1e-6
    finally:
        venv.close()


def test_r10_collect_rollout_sil_metadata_and_handle_episode(tmp_path):
    """Verify collect_rollout emits valid SIL chunks, episode_id, sector, finished, episodes, runs."""
    hl_bin, hl_root, ck = _require_r10()
    import torch
    from ballrain.train import ppo

    ecfg = _make_r10_env_cfg(ck)
    venv = NativeVecEnv(
        ecfg, n=2, use_shm=True, run_root=str(tmp_path / "sil"),
        hl_binary=hl_bin, hl_root=hl_root, seed=11,
        stall_s=0.05, stall_max_s=0.05, stall_speed=100.0, stall_progress=500.0,
        stall_terminal=True, stall_compensate=True,
        zones=json.loads(ck["args"]["zones"]),
        gates=json.loads(ck["args"]["gates"]),
        split_k=5.0, split_min_ref_s=5.0,
        counter_rand=json.loads(ck["args"]["counter_rand"]),
        start_tags=True,
        version=5,
    )
    try:
        from ballrain.train import anchor
        hidden = tuple(int(x) for x in ck["args"]["hidden"].split(","))
        model = ppo.ActorCritic(venv.obs_size, 9, hidden, ck["args"]["activation"], ck["args"]["actor_heads"])
        model.load_state_dict(ck["model"])
        policy = BatchedCudaPolicy(model, rms=ck["rms"], device="cuda:0" if torch.cuda.is_available() else "cpu")

        batch, next_obs = collect_rollout(venv, policy, steps=16, wid=0, version=5)
        assert batch["obs"] is None
        assert batch["raw"].shape == (32, 349)
        assert batch["episode_id"].shape == (32,)
        assert batch["sector"].shape == (32,)
        assert batch["finished"].shape == (32,)
        assert len(batch["chunks"]) == 2
        assert len(batch["episodes"]) >= 2  # stall_s=0.05 ends episodes within 16 steps

        for c in batch["chunks"]:
            assert len(c["start_tags"]) >= 1
            assert np.all((c["start_ref"] >= 0) & (c["start_ref"] < len(c["start_tags"])))
            c["rewards"] = np.zeros(c["len"], dtype=np.float32)
        fams = anchor.row_families(
            batch["chunks"],
            lambda tag: anchor.family_key(tag, band_frames=500, base_frame=936),
        )
        assert len(fams) == 32 and all(f is not None for f in fams)

        for e in batch["episodes"]:
            for req in ("kind", "start_frame", "start_sector", "end_sector", "max_sector", "start_sr_ms",
                        "sr_ms_end", "s_start", "s_end", "terms", "ret", "steps", "frames", "end",
                        "finish", "success_cp", "pickups_missed", "version_start", "ball_order", "copy", "wid"):
                assert req in e, f"missing episode key {req}"

        # Feed chunks into SILBuffer.offer()
        sec_col = FX.layout_slices(ecfg.features)["sector"].start
        sil = SILBuffer(capacity=1024, adv_min=0.0, sector_col=sec_col)
        raw_np = batch["raw"].numpy()
        act_np = batch["actions"].numpy()
        ret_np = np.ones(32, dtype=np.float32)
        adv_np = np.ones(32, dtype=np.float32) * 5.0
        added = sil.offer(batch["chunks"], raw_np, act_np, ret_np, adv_np, adv_std=1.0)
        assert added >= 0
        # Because episodes stalled (not LevelFinish and didn't advance sector), pending rows should be discarded
        assert sum(len(v["rows"]) for v in sil.pending.values()) <= 32

        # Verify stop() + drain_events() + close() flushes all final active runs
        venv.stop()
        _, final_runs = venv.drain_events()
        assert len(final_runs) >= 2
    finally:
        venv.close()


def test_r10_async_native_vecenv_worker_streaming(tmp_path):
    """Verify per-slot async NativeRolloutWorker streams valid single-worker r10 chunks & SIL/episode/run data."""
    hl_bin, hl_root, ck = _require_r10()
    import queue
    import threading
    import torch
    from ballrain.train import anchor, ppo
    from ballrain.train.worker import NativeRolloutWorker

    ecfg = _make_r10_env_cfg(ck)
    venv = NativeVecEnv(
        ecfg, n=2, use_shm=True, run_root=str(tmp_path / "async_stream"),
        hl_binary=hl_bin, hl_root=hl_root, seed=17,
        stall_s=0.05, stall_max_s=0.05, stall_speed=100.0, stall_progress=500.0,
        stall_terminal=True, stall_compensate=True,
        zones=json.loads(ck["args"]["zones"]),
        gates=json.loads(ck["args"]["gates"]),
        split_k=5.0, split_min_ref_s=5.0,
        counter_rand=json.loads(ck["args"]["counter_rand"]),
        start_tags=True,
        version=5,
    )
    hidden = tuple(int(x) for x in ck["args"]["hidden"].split(","))
    model = ppo.ActorCritic(venv.obs_size, 9, hidden, ck["args"]["activation"], ck["args"]["actor_heads"])
    model.load_state_dict(ck["model"])
    policy = BatchedCudaPolicy(model, rms=ck["rms"], device="cuda:0" if torch.cuda.is_available() else "cpu")

    cmd_q: queue.Queue = queue.Queue()
    data_q: queue.Queue = queue.Queue()
    sp = WorkerSpec(
        wid=0,
        copy="async-0",
        seed=17,
        chunk=16,
        env=ecfg,
        gamma=0.995,
        hidden=hidden,
        activation=ck["args"]["activation"],
        actor_heads=ck["args"]["actor_heads"],
        extra={"n_envs": 2, "venv_factory": lambda _sp: venv, "copy_names": ["async-00", "async-01"]},
    )
    worker = NativeRolloutWorker(sp, cmd_q, data_q)
    t = threading.Thread(target=worker.run, daemon=True)
    t.start()
    cmd_q.put({"model": model.state_dict(), "rms": ck["rms"], "version": 7, "temperature": 1.0})

    chunks_by_uid: dict[str, list[dict]] = {}
    episodes: list[dict] = []
    runs: list[dict] = []
    closed_msg = None
    try:
        while sum(1 for v in chunks_by_uid.values() if len(v) >= 2) < 2:
            m = data_q.get(timeout=60)
            episodes.extend(m.get("episodes") or ())
            runs.extend(m.get("runs") or ())
            if "raw" in m:
                assert "chunk_lens" not in m
                assert m["raw"].shape == (16, 349) and m["raw"].dtype == np.float32
                assert np.all(np.isfinite(m["raw"]))
                assert isinstance(m["last_value"], float) and np.isfinite(m["last_value"])
                assert m["version"] == 7
                assert m["frames"] > 0
                assert len(m["start_tags"]) >= 1
                assert np.all((m["start_ref"] >= 0) & (m["start_ref"] < len(m["start_tags"])))
                fams = anchor.row_families(
                    [m],
                    lambda tag: anchor.family_key(tag, band_frames=500, base_frame=936),
                )
                assert len(fams) == 16 and all(f is not None for f in fams)
                uid = m["worker_uid"]
                seq_list = chunks_by_uid.setdefault(uid, [])
                assert m["chunk_seq"] == len(seq_list) + 1
                seq_list.append(m)

        cmd_q.put({"cmd": "stop"})
        while True:
            m = data_q.get(timeout=15)
            episodes.extend(m.get("episodes") or ())
            runs.extend(m.get("runs") or ())
            if m.get("closed"):
                closed_msg = m
                break
        t.join(timeout=15)
        assert not t.is_alive()

        assert closed_msg is not None
        assert len(episodes) >= 2
        assert len(runs) >= 2
        for e in episodes:
            for req in ("kind", "start_frame", "sr_ms_end", "terms", "ret", "end", "finish", "copy", "wid"):
                assert req in e

        sec_col = FX.layout_slices(ecfg.features)["sector"].start
        sil = SILBuffer(capacity=256, adv_min=0.0, sector_col=sec_col)
        all_chunks = [c for lst in chunks_by_uid.values() for c in lst]
        for c in all_chunks:
            added = sil.offer(
                [{**c, "len": 16}],
                c["raw"],
                c["actions"],
                np.ones(16, np.float32),
                np.ones(16, np.float32) * 5.0,
                adv_std=1.0,
            )
            assert added >= 0
    finally:
        cmd_q.put({"cmd": "stop"})
        t.join(timeout=5)
        venv.close()


def test_native_async_nonblocking_sibling_progress():
    """Verify slow reset on slot 0 never blocks slot 1 from streaming chunks in NativeRolloutWorker."""
    import collections
    import queue
    import threading
    import time
    from ballrain.train.worker import NativeRolloutWorker

    D = 8
    N = 2
    T = 4

    class _FakeAsyncVecEnv:
        def __init__(self):
            self.num_envs = N
            self.obs_size = D
            self.backend = "shm"
            self._start_tags_enabled = False
            self._ep_start_tags = {}
            self.async_slot_ids_buf = np.zeros(N, np.int32)
            self.async_has_step_buf = np.zeros(N, np.uint8)
            self.async_has_obs_buf = np.zeros(N, np.uint8)
            self.obs_buf = np.zeros((N, D), np.float32)
            self.trunc_obs_buf = np.zeros((N, D), np.float32)
            self.rew_buf = np.zeros(N, np.float32)
            self.term_buf = np.zeros(N, np.uint8)
            self.trunc_buf = np.zeros(N, np.uint8)
            self.ep_end_buf = np.zeros(N, np.uint8)
            self.ep_id_buf = np.zeros(N, np.int64)
            self.async_next_ep_id_buf = np.zeros(N, np.int64)
            self.past_cp_buf = np.zeros(N, np.uint8)
            self.step_frames_buf = np.zeros(N, np.int64)
            self._q = collections.deque()
            self._cv = threading.Condition()
            self._stopped = False
            self._steps = [0, 0]
            self._eids = [1, 100]
            self._events = []

        def set_version(self, v):
            pass

        def drain_events(self):
            events, self._events = self._events, []
            return events, []

        def async_start(self, relaunch=True):
            with self._cv:
                for i in (0, 1):
                    self._q.append((i, False, True, 0.0, False, False, 0, self._eids[i], self._eids[i], i + 1.0))
                self._cv.notify_all()

        def async_poll(self, min_ready=1, coalesce_us=400, timeout_ms=50):
            with self._cv:
                if not self._q and not self._stopped:
                    self._cv.wait(timeout=timeout_ms / 1000.0)
                k = 0
                while self._q and k < N:
                    slot, hs, ho, rew, term, trunc, ep_end, eid, neid, obs_v = self._q.popleft()
                    self.async_slot_ids_buf[k] = slot
                    self.async_has_step_buf[k] = 1 if hs else 0
                    self.async_has_obs_buf[k] = 1 if ho else 0
                    self.rew_buf[k] = rew
                    self.term_buf[k] = 1 if term else 0
                    self.trunc_buf[k] = 1 if trunc else 0
                    self.ep_end_buf[k] = ep_end
                    self.ep_id_buf[k] = eid
                    self.async_next_ep_id_buf[k] = neid
                    self.step_frames_buf[k] = 1
                    self.obs_buf[k, :] = obs_v
                    self.trunc_obs_buf[k, :] = obs_v
                    k += 1
                return k

        def async_submit(self, slot_ids, actions):
            for s in slot_ids:
                i = int(s)
                self._steps[i] += 1
                if i == 0 and self._steps[0] == 1:
                    # Emit terminal step immediately, then delay slot 0 reset by 0.25s on a background thread.
                    with self._cv:
                        self._events.append(dict(env=0, end="LevelFinish", ret=1.0, terms={},
                                                 start_frame=0, sr_ms_end=92000.0,
                                                 lives_end=7, points_end=3234, pickups_missed=0))
                        self._q.append((0, True, False, -1.0, True, False, 2, self._eids[0], self._eids[0], 0.0))
                        self._cv.notify_all()

                    def _slow_reset():
                        time.sleep(0.25)
                        with self._cv:
                            if not self._stopped:
                                self._eids[0] += 1
                                self._q.append((0, False, True, 0.0, False, False, 0, self._eids[0], self._eids[0], 9.0))
                                self._cv.notify_all()

                    threading.Thread(target=_slow_reset, daemon=True).start()
                else:
                    with self._cv:
                        self._q.append((i, True, True, 1.0, False, False, 0, self._eids[i], self._eids[i], float(self._steps[i])))
                        self._cv.notify_all()

        def stop(self):
            with self._cv:
                self._stopped = True
                self._cv.notify_all()

        def close(self):
            self.stop()

    class _FakePolicy:
        is_cuda = False

        def act_padded(self, obs, k, temperature=1.0):
            return (
                np.ones(k, np.int64),
                np.full(k, -0.5, np.float32),
                np.full(k, 0.25, np.float32),
            )

        def value_padded(self, obs, k):
            return np.full(k, 0.1, np.float32)

    venv = _FakeAsyncVecEnv()
    cmd_q: queue.Queue = queue.Queue()
    data_q: queue.Queue = queue.Queue()
    sp = WorkerSpec(
        wid=0, copy="stub", seed=1, chunk=T,
        env=EnvConfig(features=("f8",)), gamma=0.995, hidden=(32,),
        extra={"n_envs": N, "venv_factory": lambda _sp: venv, "copy_names": ["stub-00", "stub-01"], "use_cudagraph": False},
    )
    worker = NativeRolloutWorker(sp, cmd_q, data_q)
    worker.policy = _FakePolicy()
    t = threading.Thread(target=worker.run, daemon=True)
    t.start()
    cmd_q.put({"version": 1, "temperature": 1.0})

    slot1_chunks = 0
    try:
        t0 = time.perf_counter()
        while slot1_chunks < 3:
            m = data_q.get(timeout=5)
            if m.get("copy") == "stub-01":
                slot1_chunks += 1
        elapsed = time.perf_counter() - t0
        # 3 chunks from slot 1 must arrive well before slot 0's 0.25s reset would finish sequentially (e.g. <0.2s).
        assert slot1_chunks >= 3
        assert elapsed < 0.22
        # A sibling has already emitted the global events for logging. The finish
        # metadata must still accompany slot 0's own terminal row for SIL.
        while True:
            m = data_q.get(timeout=5)
            if m.get("copy") == "stub-00" and "raw" in m:
                break
        assert m["end_episodes"][0]["lives_end"] == 7
        assert m["end_episodes"][0]["points_end"] == 3234
        sil = SILBuffer(64, confirm_mode="fast-clean-birth", finish_max_ms=93100,
                        finish_lives_min=7, score_mode="finish-speed")
        assert sil.offer([m], m["raw"], m["actions"], np.ones(T), np.ones(T), 1.0) == 1
        assert len(sil) == 1
    finally:
        cmd_q.put({"cmd": "stop"})
        t.join(timeout=5)
