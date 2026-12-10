"""Regression test: NativeVecEnv preserves lives_end and points_end after finish_process() closes the session."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from ballrain import features as FX
from ballrain.env import EnvConfig
from ballrain.train.sil import SILBuffer
from ballrain.vecenv import NativeVecEnv, native_available


def _hl_paths():
    hl_bin = os.environ.get("BALLRAIN_HL_BIN")
    hl_root = os.environ.get("BALLRAIN_HL_ROOT")
    if hl_bin and hl_root and Path(hl_bin).is_file() and Path(hl_root).is_dir():
        return hl_bin, hl_root
    return None, None


def _make_chunk(ep_meta: dict, ep_id: int, n_rows: int = 4) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    chunk = {
        "worker_uid": "native-0",
        "wid": 0,
        "copy": "c0",
        "chunk_seq": ep_id,
        "actions": np.zeros(n_rows, np.int64),
        "rewards": np.zeros(n_rows, np.float32),
        "values": np.zeros(n_rows, np.float32),
        "terminated": np.array([False] * (n_rows - 1) + [True], dtype=bool),
        "truncated": np.zeros(n_rows, dtype=bool),
        "episode_ids": np.full(n_rows, ep_id, dtype=np.int64),
        "end_episodes": {n_rows - 1: ep_meta},
    }
    raw = np.zeros((n_rows, 8), np.float32)
    act = np.zeros(n_rows, np.int64)
    ret = np.ones(n_rows, np.float32)
    adv = np.full(n_rows, 5.0, np.float32)
    return chunk, raw, act, ret, adv


def test_sil_fast_clean_birth_requires_integer_lives_end():
    sil = SILBuffer(256, adv_min=2.0, keep_min=0.1, horizon=4, confirm_mode="fast-clean-birth",
                    finish_max_ms=95000.0, finish_lives_min=7)

    # Missing lives_end (None, as produced before caching pre-close tracker state) must be rejected.
    c_bad, raw, act, ret, adv = _make_chunk(
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 92000.0,
         "lives_end": None, "points_end": None},
        ep_id=1,
    )
    assert sil.offer([c_bad], raw, act, ret, adv, 1.0) == 0
    assert len(sil) == 0

    # Integer lives_end >= 7 must admit all 4 qualifying rows.
    c_ok, raw2, act2, ret2, adv2 = _make_chunk(
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 92000.0,
         "lives_end": 7, "points_end": 3200},
        ep_id=2,
    )
    assert sil.offer([c_ok], raw2, act2, ret2, adv2, 1.0) == 4
    assert len(sil) == 4


def test_native_vecenv_episode_keeps_lives_and_points_end_when_process_ends(tmp_path):
    if not native_available():
        pytest.skip("ballrain_vecenv shared library not built")
    hl_bin, hl_root = _hl_paths()
    if not hl_bin:
        pytest.skip("BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT not set")

    fcfg = FX.FeatureConfig(version="f8", camera="world", path_source="checkpoints", hs_block=False)
    ecfg = EnvConfig(
        level=1, backend="headless", action_repeat=2, world_actions=True,
        per_life=False, max_episode_frames=6, features=fcfg,
    )
    affinity = int(os.environ.get("BALLRAIN_AFFINITY_MASK", "0x0FFFFF00"), 0)
    venv = NativeVecEnv(
        ecfg, n=1, use_shm=False, run_root=str(tmp_path / "vec_meta"),
        hl_binary=hl_bin, hl_root=hl_root, affinity_mask=affinity,
    )
    try:
        venv.reset()
        done_seen = False
        for _ in range(10):
            _, _, terms, truncs, _ = venv.step(np.array([0], dtype=np.int32))
            if bool(terms[0] or truncs[0]):
                done_seen = True
                break
        assert done_seen
        eps, _runs = venv.drain_events()
        assert len(eps) >= 1
        ep = eps[0]
        assert isinstance(ep["lives_end"], int) and not isinstance(ep["lives_end"], bool)
        assert isinstance(ep["points_end"], int) and not isinstance(ep["points_end"], bool)
        assert ep["lives_end"] >= 0 and ep["points_end"] >= 0

        # Confirm the exact episode metadata shape emitted by NativeVecEnv works inside SILBuffer.
        sil = SILBuffer(64, adv_min=2.0, confirm_mode="fast-clean-birth",
                        finish_max_ms=95000.0, finish_lives_min=ep["lives_end"])
        ep_sim = {**ep, "end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 92000.0}
        c_sim, raw, act, ret, adv = _make_chunk(ep_sim, ep_id=10)
        assert sil.offer([c_sim], raw, act, ret, adv, 1.0) == 4
        assert len(sil) == 4
    finally:
        venv.close()
