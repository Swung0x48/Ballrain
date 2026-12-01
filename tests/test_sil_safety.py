"""Safety tests for SIL pending memory isolation and cross-life / worker-restart isolation."""
from __future__ import annotations

import gc
import queue
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ballrain.train.ppo import ActorCritic, RunningMeanStd  # noqa: E402
from ballrain.train.sil import SILBuffer  # noqa: E402
from ballrain.train.worker import Worker, WorkerSpec  # noqa: E402


def _make_chunk(T, wid=0, copy=None, ends=(), adv_rows=(), *, episode_id=None, worker_uid=None,
                chunk_seq=None, end_reasons=None, extra_episodes=()):
    term = np.zeros(T, bool)
    eps = list(extra_episodes)
    for t, reason in ends:
        term[t] = True
        eps.append({"end": reason})
    c = {
        "actions": np.zeros(T, np.int64),
        "terminated": term,
        "truncated": np.zeros(T, bool),
        "episodes": eps,
        "wid": wid,
        "copy": f"c{wid}" if copy is None else copy,
    }
    if episode_id is not None:
        c["episode_id"] = episode_id
    if worker_uid is not None:
        c["worker_uid"] = worker_uid
    if chunk_seq is not None:
        c["chunk_seq"] = chunk_seq
    if end_reasons is not None:
        c["end_reasons"] = end_reasons
    adv = np.array([5.0 if t in adv_rows else 0.0 for t in range(T)], np.float32)
    return c, adv


def test_pending_rows_do_not_share_memory_with_batch_raw():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    # Full learner-batch-sized raw array (~22 MiB: 16384 x 349 float32).
    n_rows, n_obs = 16384, 349
    batch_raw = np.zeros((n_rows, n_obs), dtype=np.float32)
    batch_raw[:, 0] = np.arange(n_rows, dtype=np.float32)
    batch_raw[:, 1] = 0.25  # stays in sector 0.25 so candidate stays pending
    c, adv = _make_chunk(n_rows, wid=0, adv_rows=(7, 42), episode_id=np.ones(n_rows, np.int64),
                         worker_uid="w0-a", chunk_seq=0)
    act = np.arange(n_rows, dtype=np.int64)
    ret = np.ones(n_rows, dtype=np.float32)

    assert b.offer([c], batch_raw, act, ret, adv, adv_std=1.0) == 0
    rows = b.pending[(0, "c0")]["rows"]
    assert len(rows) == 2
    for row_idx, entry in zip((7, 42), rows):
        pending_raw = entry[1]
        assert isinstance(pending_raw, np.ndarray)
        assert pending_raw.dtype == np.float32
        assert pending_raw.shape == (n_obs,)
        assert pending_raw.flags.owndata
        assert pending_raw.base is None
        assert not np.shares_memory(pending_raw, batch_raw)
        assert pending_raw[0] == float(row_idx)

    # Mutating batch_raw in-place must not affect the stored pending copies.
    batch_raw[:] = -999.0
    assert rows[0][1][0] == 7.0 and rows[1][1][0] == 42.0


def test_dropped_balloff_chunk_discards_life_a_pending_on_new_episode_id():
    for scalar_ep in (False, True):
        b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)

        # Life A (episode_id=1) emits a candidate in sector 0.25; chunk ends while Life A is still alive.
        ep_a = 1 if scalar_ep else np.full(8, 1, np.int64)
        c1, adv1 = _make_chunk(8, wid=0, adv_rows=(2,), episode_id=ep_a)
        raw1 = np.stack([np.arange(8, dtype=np.float32), np.full(8, 0.25, np.float32)], axis=1)
        assert b.offer([c1], raw1, np.arange(8), np.ones(8, np.float32), adv1, 1.0) == 0
        assert len(b) == 0 and len(b.pending[(0, "c0")]["rows"]) == 1

        # Life A's BallOff chunk is DROPPED (never offered to SILBuffer).
        # Life B starts with episode_id=2 and reaches the next checkpoint (sector 0.50).
        ep_b = 2 if scalar_ep else np.full(8, 2, np.int64)
        c2, adv2 = _make_chunk(8, wid=0, adv_rows=(), episode_id=ep_b)
        raw2 = np.stack([np.arange(100, 108, dtype=np.float32), np.full(8, 0.50, np.float32)], axis=1)
        assert b.offer([c2], raw2, np.arange(8), np.ones(8, np.float32), adv2, 1.0) == 0
        assert len(b) == 0
        assert b.confirmed == 0
        assert b.discarded == 1
        assert (0, "c0") not in b.pending


def test_worker_restart_discards_pending_even_if_episode_id_repeats():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    c1, adv1 = _make_chunk(6, wid=0, adv_rows=(1,), episode_id=np.ones(6, np.int64),
                           worker_uid="incarnation-1", chunk_seq=0)
    raw1 = np.stack([np.arange(6, dtype=np.float32), np.full(6, 0.25, np.float32)], axis=1)
    assert b.offer([c1], raw1, np.arange(6), np.ones(6, np.float32), adv1, 1.0) == 0

    # Restarted worker on same (wid, copy) starts fresh at episode_id=1, chunk_seq=0, new worker_uid.
    c2, adv2 = _make_chunk(6, wid=0, adv_rows=(), episode_id=np.ones(6, np.int64),
                           worker_uid="incarnation-2", chunk_seq=0)
    raw2 = np.stack([np.arange(10, 16, dtype=np.float32), np.full(6, 0.75, np.float32)], axis=1)
    assert b.offer([c2], raw2, np.arange(6), np.ones(6, np.float32), adv2, 1.0) == 0
    assert len(b) == 0 and b.confirmed == 0 and b.discarded == 1


def test_chunk_seq_gap_discards_pending_in_horizon_mode():
    b = SILBuffer(capacity=100, adv_min=2.0, horizon=3)
    c1, adv1 = _make_chunk(4, wid=0, adv_rows=(2,), episode_id=np.ones(4, np.int64),
                           worker_uid="inc-1", chunk_seq=10)
    raw1 = np.arange(4, dtype=np.float32)[:, None].repeat(2, 1)
    assert b.offer([c1], raw1, np.arange(4), np.ones(4, np.float32), adv1, 1.0) == 0

    # Chunk 11 was dropped; chunk 12 arrives.
    c2, adv2 = _make_chunk(4, wid=0, adv_rows=(), episode_id=np.ones(4, np.int64),
                           worker_uid="inc-1", chunk_seq=12)
    raw2 = np.arange(10, 14, dtype=np.float32)[:, None].repeat(2, 1)
    assert b.offer([c2], raw2, np.arange(4), np.ones(4, np.float32), adv2, 1.0) == 0
    assert len(b) == 0 and b.confirmed == 0 and b.discarded == 1


def test_explicit_end_reasons_survives_zero_row_error_episode_mismatch():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    # Chunk 0: Life 1 pending in sector 0.25.
    c1, adv1 = _make_chunk(4, wid=0, adv_rows=(1,), episode_id=np.ones(4, np.int64),
                           worker_uid="inc-1", chunk_seq=0, end_reasons={})
    raw1 = np.stack([np.arange(4, dtype=np.float32), np.full(4, 0.25, np.float32)], axis=1)
    assert b.offer([c1], raw1, np.arange(4), np.ones(4, np.float32), adv1, 1.0) == 0

    # Chunk 1: Life 1 errored at t=0 (0 rows written, appended to episodes!), then Life 2 finished at t=5.
    # len(episodes) == 2 != len(ends) == 1, so legacy zip would turn row 5's reason into None.
    c2, adv2 = _make_chunk(6, wid=0, ends=((5, "LevelFinish"),), adv_rows=(2,),
                           episode_id=np.full(6, 2, np.int64), worker_uid="inc-1", chunk_seq=1,
                           end_reasons={5: "LevelFinish"}, extra_episodes=({"end": "error"},))
    raw2 = np.stack([np.arange(10, 16, dtype=np.float32), np.full(6, 0.25, np.float32)], axis=1)
    assert b.offer([c2], raw2, np.arange(6), np.ones(6, np.float32), adv2, 1.0) == 1
    assert b.discarded == 1  # Life 1 discarded on episode_id change at t=0
    assert b.confirmed == 1  # Life 2 confirmed by explicit end_reasons[5] == "LevelFinish"
    assert b.raw[0, 0] == 12.0


def test_drop_worker_targets_exact_wid_and_copy():
    b = SILBuffer(capacity=100, adv_min=2.0, horizon=10)
    c_local, adv_l = _make_chunk(4, wid=0, copy="train-0", adv_rows=(1,))
    c_pool, adv_p = _make_chunk(4, wid=0, copy="pool", adv_rows=(1,))
    raw = np.zeros((8, 2), np.float32)
    b.offer([c_local, c_pool], raw, np.arange(8), np.ones(8, np.float32), np.concatenate([adv_l, adv_p]), 1.0)
    assert (0, "train-0") in b.pending and (0, "pool") in b.pending

    assert b.drop_worker(0, "train-0") == 1
    assert (0, "train-0") not in b.pending
    assert (0, "pool") in b.pending and b.discarded == 1


def test_worker_exception_after_truncation_preserves_bootstrap_and_emits_ids():
    """First step after a legitimate truncation throws: previous row's bootstrap & end_reason stay intact."""
    n_obs, n_act = 6, 4

    class FakeEnv:
        def __init__(self, state):
            self.state = state
            self.observation_space = SimpleNamespace(shape=(n_obs,))
            self.action_space = SimpleNamespace(n=n_act)
            self.starts = None
            self.curriculum = None
            self.pickups = None
            self.session = None
            self.finished_runs = []
            self.branch_rules = SimpleNamespace(stall_odometer="s", stall_speed_source="speed", stall_pause_speed=3.0)
            self.reward = SimpleNamespace(s=0.0, cfg=SimpleNamespace(death_penalty=1.0, death_refund=0.0), sector_paid=0.0)
            self.fx = SimpleNamespace(compute=lambda tracker: (np.zeros(n_obs, np.float32), {}))
            self.cfg = SimpleNamespace(trace=False)
            self._ep_frames = 0

        def reset(self, options=None):
            self.state["resets"] += 1
            self._ep_frames = 0
            obs = np.full(n_obs, float(self.state["resets"]), np.float32)
            return obs, {"sector": 1, "sr_ms": 0.0, "start": {"kind": "tas", "frame": 100}}

        def step(self, a):
            self.state["step_calls"] += 1
            call = self.state["step_calls"]
            self._ep_frames += 2
            if call == 1:
                # Life 1, row 0: normal step
                return np.full(n_obs, 10.0, np.float32), 0.1, False, False, {"sector": 1, "frames_done": 2}
            if call == 2:
                # Life 1, row 1: legitimate truncation with distinct obs2 = 50.0
                return (np.full(n_obs, 50.0, np.float32), 0.2, False, True,
                        {"sector": 1, "frames_done": 4, "episode_end": "cap"})
            if call == 3:
                # Life 2's VERY FIRST step throws! Must NOT overwrite row 1's trunc_values or end_reasons.
                raise RuntimeError("boom on first step of life 2")
            # Life 3 steps normally
            return np.full(n_obs, 30.0, np.float32), 0.3, False, False, {"sector": 1, "frames_done": self._ep_frames}

        def close(self):
            pass

    state = {"resets": 0, "step_calls": 0}
    env_cfg = SimpleNamespace(delta_ms=10.0, action_repeat=2, backend="fake")
    spec = WorkerSpec(wid=3, copy="c3", env=env_cfg, seed=11, chunk=4, hidden=(8,), stall_s=999.0)

    ctrl_q: queue.Queue = queue.Queue()
    data_q: queue.Queue = queue.Queue()

    orig_make_env = Worker._make_env

    def _fake_make_env(self):
        self.env = FakeEnv(state)
        self.runs_seen = 0

    Worker._make_env = _fake_make_env
    try:
        w = Worker(spec, ctrl_q, data_q)
        rms = RunningMeanStd(n_obs).state_dict()
        model_sd = {k: v.detach().cpu().numpy().copy() for k, v in w.model.state_dict().items()}
        ctrl_q.put({"version": 1, "model": model_sd, "rms": rms})
        # Queue a stop right after the first chunk so run() emits exactly 1 chunk and exits.
        orig_put = data_q.put

        def _stop_after_first(item):
            orig_put(item)
            if "obs" in item:
                ctrl_q.put({"cmd": "stop"})

        data_q.put = _stop_after_first
        w.run()
    finally:
        Worker._make_env = orig_make_env

    chunk = data_q.get_nowait()
    assert chunk["worker_uid"] == w._worker_uid and isinstance(chunk["worker_uid"], str) and chunk["worker_uid"]
    assert chunk["chunk_seq"] == 0
    # Rows 0 and 1 belong to Life 1; Life 2 threw before writing any row; rows 2 and 3 belong to Life 3.
    assert chunk["episode_id"].tolist() == [1, 1, 3, 3]
    assert not chunk["terminated"][1] and chunk["truncated"][1]
    assert chunk["end_reasons"] == {1: "cap"}
    expected_boot = (w.np_policy or w.model).value(np.clip(np.full(n_obs, 50.0, np.float32), -10.0, 10.0))
    assert np.isclose(chunk["trunc_values"][1], expected_boot, atol=1e-5)
    assert [e["end"] for e in chunk["episodes"]] == ["cap", "error"]
    gc.collect()
