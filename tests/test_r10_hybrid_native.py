"""Tests for Hybrid Local NativeVecEnv + RemoteHub training (scripts/train_m2.py & NativeRolloutWorker)."""
from __future__ import annotations

import csv
import json
import os
import queue
import socket
import sys
import threading
import time
from dataclasses import asdict
from multiprocessing.connection import Client
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_m2  # noqa: E402
from ballrain.env import EnvConfig  # noqa: E402
from ballrain.features import FeatureConfig, layout_size, layout_slices  # noqa: E402
from ballrain.pool import dev as pool_dev  # noqa: E402
from ballrain.train.ppo import ActorCritic, RunningMeanStd  # noqa: E402
from ballrain.train.remote import PROTOCOL, decode_message, encode_message, supported_codecs  # noqa: E402
from ballrain.train.sil import SILBuffer  # noqa: E402
from ballrain.train.worker import WorkerSpec, worker_main  # noqa: E402
from ballrain.vecenv import BatchedCudaPolicy, native_available  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeNativeVecEnv:
    """Deterministic in-memory NativeVecEnv stand-in with full #263 curriculum, episode, run & SIL support."""

    def __init__(self, spec: WorkerSpec, n_obs: int, sector_col: int, path_col: int):
        self.spec = spec
        self.num_envs = int(spec.extra.get("n_envs", 4))
        self.obs_size = int(n_obs)
        self.sector_col = int(sector_col)
        self.path_col = int(path_col)
        self.config = spec.env
        self.backend = "shm"
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_size,), np.float32)
        self.single_action_space = gym.spaces.Discrete(9)

        self.obs_buf = np.zeros((self.num_envs, self.obs_size), dtype=np.float32)
        self.obs_tensor = None
        self.trunc_obs_buf = np.zeros((self.num_envs, self.obs_size), dtype=np.float32)
        self.act_buf = np.zeros((self.num_envs,), dtype=np.int32)
        self.rew_buf = np.zeros((self.num_envs,), dtype=np.float32)
        self.term_buf = np.zeros((self.num_envs,), dtype=np.uint8)
        self.trunc_buf = np.zeros((self.num_envs,), dtype=np.uint8)
        self.sr_buf = np.zeros((self.num_envs,), dtype=np.float32)
        self.s_buf = np.zeros((self.num_envs,), dtype=np.float32)
        self.sector_buf = np.ones((self.num_envs,), dtype=np.int32)
        self.ball_type_buf = np.zeros((self.num_envs,), dtype=np.int32)
        self.frames_buf = np.zeros((self.num_envs,), dtype=np.int64)
        self.ep_ret_buf = np.zeros((self.num_envs,), dtype=np.float64)
        self.ep_steps_buf = np.zeros((self.num_envs,), dtype=np.int32)
        self.ep_end_buf = np.zeros((self.num_envs,), dtype=np.uint8)
        self.new_proc_buf = np.zeros((self.num_envs,), dtype=np.uint8)
        self.ok_buf = np.ones((self.num_envs,), dtype=np.uint8)
        self.ep_id_buf = np.arange(1, self.num_envs + 1, dtype=np.int64)
        self.past_cp_buf = np.zeros((self.num_envs,), dtype=np.uint8)
        self._action_repeat = int(getattr(self.config, "action_repeat", 2) or 2)
        self.step_frames_buf = np.full((self.num_envs,), self._action_repeat, dtype=np.int64)

        self._wid = int(spec.wid)
        self._copy_names = list(spec.extra.get("copy_names") or [f"hl-{j:02d}" for j in range(self.num_envs)])
        self._pool_uid = str(spec.extra.get("worker_uid") or f"fake-native-{spec.wid}")
        self._chunk_seq = 0
        self._start_tags_enabled = bool(getattr(spec, "start_tags", False))

        self.curriculum_history: list[dict] = []
        self.version_history: list[int] = []
        self.bin_fail_history: list[dict] = []
        self.start_frames_history: list[list[int]] = []
        self._stopped = False
        self.closed = False
        self._step_cnt = np.zeros((self.num_envs,), dtype=np.int32)
        self._ep_ids = self.ep_id_buf
        self._next_ep_id = self.num_envs + 1
        self._run_seq = 0
        self._events_eps: list[dict] = []
        self._events_runs: list[dict] = []
        self._rng = np.random.default_rng(spec.seed)
        self._state_log_path = spec.extra.get("state_log_path")
        self._seq = 0
        self._fill_obs()

    def _flush_state_log(self):
        if not self._state_log_path:
            return
        p = Path(self._state_log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "closed": self.closed,
            "curriculum_history": self.curriculum_history,
            "version_history": self.version_history,
        }), encoding="utf-8")
        os.replace(tmp, p)

    def _fill_obs(self):
        self.obs_buf[:] = 0.0
        self.obs_buf[:, 0] = 1.0
        self.obs_buf[:, 1:4] = -1.0
        self.obs_buf[:, 1] = 1.0  # wood ball
        self.obs_buf[:, self.sector_col] = self.sector_buf.astype(np.float32) / 4.0
        self.obs_buf[:, self.path_col] = 0.25

    def set_start_state(self, state: dict) -> None:
        self.curriculum_history.append(dict(state))
        self._flush_state_log()

    def set_bin_fail(self, fail: dict) -> None:
        self.bin_fail_history.append(dict(fail))

    def set_version(self, version: int) -> None:
        self.version_history.append(int(version))
        self._flush_state_log()

    def set_start_frames(self, frames: list[int]) -> None:
        self.start_frames_history.append(list(frames))

    def reset_into(self, obs_out=None, relaunch: bool = True):
        self._fill_obs()
        dst = self.obs_buf if obs_out is None else obs_out
        if dst is not self.obs_buf:
            np.copyto(dst, self.obs_buf)
        return dst, {"sector": self.sector_buf.copy(), "new_process": np.ones(self.num_envs, dtype=bool)}

    def step_into(self, actions, obs_out=None, trunc_obs_out=None):
        self.ep_end_buf[:] = 0
        self.term_buf[:] = 0
        self.trunc_buf[:] = 0
        for i in range(self.num_envs):
            self._step_cnt[i] += 1
            self.frames_buf[i] += int(getattr(self.config, "action_repeat", 2))
            self.rew_buf[i] = 1.0 if i == 0 else 0.1
            self.ep_ret_buf[i] += float(self.rew_buf[i])
            self.ep_steps_buf[i] = self._step_cnt[i]
            self.sr_buf[i] = float(self.frames_buf[i]) * 5.0
            self.s_buf[i] = 50.0 + float(self._step_cnt[i]) * 5.0
            # Advance sector mid-episode on env 0 so SIL confirms on sector change, and finish on step 6.
            if self._step_cnt[i] == 3:
                self.sector_buf[i] = 2
                self.past_cp_buf[i] = 1
            elif self._step_cnt[i] >= 6:
                self.term_buf[i] = 1
                is_fin = (i % 2 == 0)
                self.ep_end_buf[i] = 2 if is_fin else 1  # 2=LevelFinish, 1=BallOff
                end_str = "LevelFinish" if is_fin else "BallOff"
                ver = self.version_history[-1] if self.version_history else 0
                c_names = self.spec.extra.get("copy_names") or [f"hl-{j:02d}" for j in range(self.num_envs)]
                self._events_eps.append({
                    "kind": "tas",
                    "start_frame": 100,
                    "start_sector": 1,
                    "end": end_str,
                    "end_sector": int(self.sector_buf[i]),
                    "max_sector": int(self.sector_buf[i]),
                    "success_cp": True,
                    "finish": is_fin,
                    "ret": float(self.ep_ret_buf[i]),
                    "steps": int(self.ep_steps_buf[i]),
                    "frames": int(self.ep_steps_buf[i]) * int(getattr(self.config, "action_repeat", 2)),
                    "sr_ms_end": float(self.sr_buf[i]),
                    "start_sr_ms": 0.0,
                    "s_start": 40.0,
                    "s_end": float(self.s_buf[i]),
                    "terms": {"progress": float(self.ep_ret_buf[i])},
                    "jumps": 0,
                    "actions": [0] * 9,
                    "version_start": ver,
                    "copy": c_names[i],
                    "start_tag": {"kind": "tas", "frame": 100, "sector": 1, "source": {"src": "curriculum"}},
                })
                if is_fin:
                    self._run_seq += 1
                    self._events_runs.append({
                        "run_id": f"nat-{self._run_seq}",
                        "copy": c_names[i],
                        "end_reason": "LevelFinish",
                        "sr_ms": float(self.sr_buf[i]),
                        "start_frame": 100,
                        "frames": int(self.frames_buf[i]),
                        "lives": 1,
                        "deaths": 0,
                        "framelog_match": True,
                        "handover_mismatches": 0,
                        "invalid": None,
                        "ball_order": "retail:1",
                        "dir": f"nat/{self._run_seq}",
                    })
                self._step_cnt[i] = 0
                self.ep_ret_buf[i] = 0.0
                self.sector_buf[i] = 1
                self.past_cp_buf[i] = 0
                self._ep_ids[i] = self._next_ep_id
                self._next_ep_id += 1
        self._fill_obs()
        dst = self.obs_buf if obs_out is None else obs_out
        if dst is not self.obs_buf:
            np.copyto(dst, self.obs_buf)
        return dst, self.rew_buf, self.term_buf.view(bool), self.trunc_buf.view(bool)

    def drain_events(self) -> tuple[list[dict], list[dict]]:
        eps, runs = self._events_eps, self._events_runs
        self._events_eps, self._events_runs = [], []
        return eps, runs

    def stop(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._events_runs.append({
                "run_id": "nat-final",
                "copy": "hl-00",
                "end_reason": "stopped",
                "sr_ms": None,
                "start_frame": 100,
                "frames": 12,
                "lives": 1,
                "deaths": 0,
                "framelog_match": True,
                "handover_mismatches": 0,
                "invalid": None,
                "ball_order": "retail:1",
                "dir": "nat/final",
            })

    def close(self) -> None:
        self.stop()
        self.closed = True
        self._flush_state_log()


def _picklable_fake_venv(spec: WorkerSpec) -> _FakeNativeVecEnv:
    return _FakeNativeVecEnv(
        spec,
        n_obs=int(spec.extra["test_n_obs"]),
        sector_col=int(spec.extra["test_sector_col"]),
        path_col=int(spec.extra["test_path_col"]),
    )


def _picklable_rich_collect(venv: _FakeNativeVecEnv, policy, steps: int, *, obs0=None, temperature: float = 1.0,
                            greedy: bool = False, wid: int = 0, version: int = 0):
    from ballrain.vecenv import collect_rollout as base_collect

    N, T = venv.num_envs, int(steps)
    ep_st = np.empty((T, N), dtype=np.int64)
    sec_st = np.empty((T, N), dtype=np.int32)
    fin_st = np.zeros((T, N), dtype=bool)
    orig_step_into = venv.step_into
    t_cur = [0]

    def _spy_step(actions, obs_out=None, trunc_obs_out=None):
        t = t_cur[0]
        ep_st[t] = venv._ep_ids
        sec_st[t] = venv.sector_buf
        res = orig_step_into(actions, obs_out=obs_out, trunc_obs_out=trunc_obs_out)
        fin_st[t] = (venv.ep_end_buf == 2)
        t_cur[0] = t + 1
        return res

    venv.step_into = _spy_step
    try:
        batch, next_obs = base_collect(venv, policy, steps, obs0=obs0, temperature=temperature, greedy=greedy)
    finally:
        venv.step_into = orig_step_into

    ev_eps, ev_runs = venv.drain_events()
    ev_eps.extend(batch.get("episodes") or ())
    ev_runs.extend(batch.get("runs") or ())
    term_arr = batch["terminated"].numpy()
    trunc_arr = batch["truncated"].numpy()
    copy_names = venv.spec.extra.get("copy_names") or [f"hl-{j:02d}" for j in range(N)]
    tag_sample = {"kind": "tas", "frame": 100, "sector": 1, "source": {"src": "curriculum"}}
    venv._seq += 1
    chunks = []
    off = 0
    for i in range(N):
        ep_i = np.ascontiguousarray(ep_st[:, i])
        fin_i = fin_st[:, i]
        t_i = term_arr[off:off + T]
        tr_i = trunc_arr[off:off + T]
        end_r = {}
        for t_loc in np.flatnonzero(t_i | tr_i).tolist():
            end_r[t_loc] = "LevelFinish" if fin_i[t_loc] else ("BallOff" if t_i[t_loc] else "truncated")
        chunks.append({
            "len": T,
            "wid": wid,
            "copy": copy_names[i],
            "worker_uid": f"native-{wid}",
            "chunk_seq": venv._seq,
            "episode_id": ep_i,
            "terminated": t_i,
            "truncated": tr_i,
            "end_reasons": end_r,
            "start_tags": [tag_sample],
            "start_ref": np.zeros(T, dtype=np.int16),
            "past_cp": np.zeros(T, dtype=bool),
        })
        off += T
    batch["obs"] = None
    batch["episode_id"] = torch.from_numpy(np.ascontiguousarray(ep_st.T.reshape(-1)))
    batch["sector"] = torch.from_numpy(np.ascontiguousarray(sec_st.T.reshape(-1)))
    batch["finished"] = torch.from_numpy(np.ascontiguousarray(fin_st.T.reshape(-1)))
    batch["chunks"] = chunks
    batch["episodes"] = ev_eps
    batch["runs"] = ev_runs
    return batch, next_obs


def _make_rich_collect_fn(holder: dict):
    """Wrap standard collect_rollout to emit #263 rich fields (chunks, episodes, runs, start_tags, sil arrays)."""
    from ballrain.vecenv import collect_rollout as base_collect

    def _collect(venv: _FakeNativeVecEnv, policy, steps: int, *, obs0=None, temperature: float = 1.0,
                 greedy: bool = False, wid: int = 0, version: int = 0):
        holder["venv"] = venv
        # Track per-step episode_id & sector before base_collect steps
        N, T = venv.num_envs, int(steps)
        ep_st = np.empty((T, N), dtype=np.int64)
        sec_st = np.empty((T, N), dtype=np.int32)
        fin_st = np.zeros((T, N), dtype=bool)
        orig_step_into = venv.step_into
        t_cur = [0]

        def _spy_step(actions, obs_out=None, trunc_obs_out=None):
            t = t_cur[0]
            ep_st[t] = venv._ep_ids
            sec_st[t] = venv.sector_buf
            res = orig_step_into(actions, obs_out=obs_out, trunc_obs_out=trunc_obs_out)
            fin_st[t] = (venv.ep_end_buf == 2)
            t_cur[0] = t + 1
            return res

        venv.step_into = _spy_step
        try:
            batch, next_obs = base_collect(venv, policy, steps, obs0=obs0, temperature=temperature, greedy=greedy)
        finally:
            venv.step_into = orig_step_into

        ev_eps, ev_runs = venv.drain_events()
        ev_eps.extend(batch.get("episodes") or ())
        ev_runs.extend(batch.get("runs") or ())
        # Give env 0 high-advantage reward/value structure on step 0 so SIL reliably picks candidates.
        term_arr = batch["terminated"].numpy()
        trunc_arr = batch["truncated"].numpy()
        copy_names = venv.spec.extra.get("copy_names") or [f"hl-{j:02d}" for j in range(N)]
        tag_sample = {"kind": "tas", "frame": 100, "sector": 1, "source": {"src": "curriculum"}}
        chunks = []
        off = 0
        for i in range(N):
            ep_i = np.ascontiguousarray(ep_st[:, i])
            fin_i = fin_st[:, i]
            t_i = term_arr[off:off + T]
            tr_i = trunc_arr[off:off + T]
            end_r = {}
            for t_loc in np.flatnonzero(t_i | tr_i).tolist():
                end_r[t_loc] = "LevelFinish" if fin_i[t_loc] else ("BallOff" if t_i[t_loc] else "truncated")
            chunks.append({
                "len": T,
                "wid": wid,
                "copy": copy_names[i],
                "worker_uid": f"native-{wid}",
                "chunk_seq": holder.setdefault("seq", 0) + 1,
                "episode_id": ep_i,
                "terminated": t_i,
                "truncated": tr_i,
                "end_reasons": end_r,
                "start_tags": [tag_sample],
                "start_ref": np.zeros(T, dtype=np.int16),
                "past_cp": np.zeros(T, dtype=bool),
            })
            off += T
        holder["seq"] += 1
        batch["obs"] = None
        batch["episode_id"] = torch.from_numpy(np.ascontiguousarray(ep_st.T.reshape(-1)))
        batch["sector"] = torch.from_numpy(np.ascontiguousarray(sec_st.T.reshape(-1)))
        batch["finished"] = torch.from_numpy(np.ascontiguousarray(fin_st.T.reshape(-1)))
        batch["chunks"] = chunks
        batch["episodes"] = ev_eps
        batch["runs"] = ev_runs
        return batch, next_obs

    return _collect


def test_hybrid_cli_flags_and_validation():
    a = train_m2.parse(["--run", "h1", "--native-local", "--workers", "16", "--remote-listen", "127.0.0.1:29625"])
    assert a.native_local is True
    assert a.workers == 16
    assert a.remote_listen == "127.0.0.1:29625"

    a_alias = train_m2.parse(["--run", "h2", "--vecenv-hybrid", "--workers", "16"])
    assert a_alias.native_local is True

    a_vec = train_m2.parse(["--run", "h4", "--vecenv", "--workers", "16", "--remote-listen", "127.0.0.1:29625"])
    assert a_vec.vecenv is True and a_vec.remote_listen == "127.0.0.1:29625"

    sa = train_m2.saved_args(train_m2.parse(["--run", "h3"]))
    assert sa["native_local"] is False

    with pytest.raises(SystemExit):
        train_m2.main(["--run", "bad-mix", "--gpusim", "--native-local"])
    with pytest.raises(SystemExit):
        train_m2.main(["--run", "bad-w", "--native-local", "--workers", "0"])


def test_native_rollout_worker_broadcast_and_stop(tmp_path):
    fc = FeatureConfig(version="f8", camera="world", path_source="checkpoints", hs_block=False)
    n_obs = layout_size(fc)
    sl = layout_slices(fc)
    sector_col = sl["sector"].start
    path_col = sl["path_progress"].start
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    env_cfg = EnvConfig(
        level=1,
        action_repeat=2,
        world_actions=True,
        features=fc,
        rehearse_starts=[[50, 80]],
        rehearse_always=[[10, 30]],
        p_rehearse=0.25,
        rehearse_behind_frontier=True,
    )
    holder = {}
    spec = WorkerSpec(
        wid=0,
        copy="native-00",
        env=env_cfg,
        seed=7,
        chunk=8,
        hidden=(32, 32),
        activation="tanh",
        actor_heads="single",
        start_tags=True,
        extra={
            "native_vecenv": True,
            "n_envs": 3,
            "copy_names": ["hl-00", "hl-01", "hl-02"],
            "policy_device": dev_str,
            "venv_factory": lambda sp: _FakeNativeVecEnv(sp, n_obs, sector_col, path_col),
            "collect_fn": _make_rich_collect_fn(holder),
        },
    )
    ctrl_q: queue.Queue = queue.Queue()
    data_q: queue.Queue = queue.Queue()
    th = threading.Thread(target=worker_main, args=(spec, ctrl_q, data_q), daemon=True)
    th.start()
    try:
        model = ActorCritic(n_obs, 9, (32, 32), "tanh", "single")
        rms = RunningMeanStd(n_obs)
        cu_state = {
            "frontier": 4200,
            "config": {"weighted": 0.4, "bin_frames": 2000, "bin_floor": 0.05},
            "bin_fail": {0: 0.75, 1: 0.2},
            "outcomes": [True, False],
            "history": [],
        }
        ctrl_q.put({
            "version": 3,
            "model": {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()},
            "rms": rms.state_dict(),
            "curriculum": cu_state,
        })
        b0 = data_q.get(timeout=15.0)
        assert "fatal" not in b0, b0.get("fatal")
        assert b0["obs"] is None
        assert b0["version"] == 3
        assert b0["raw"].shape == (24, n_obs)
        assert b0["chunk_lens"].tolist() == [8, 8, 8]
        assert len(b0["chunks"]) == 3
        assert len(b0["episodes"]) >= 3

        venv = holder["venv"]
        assert venv.version_history[0] == 3
        assert venv.curriculum_history[0]["frontier"] == 4200
        assert venv.curriculum_history[0]["bin_fail"] == {0: 0.75, 1: 0.2}
        assert venv.curriculum_history[0]["rehearse_always"] == [[10, 30]]
        assert venv.curriculum_history[0]["p_rehearse"] == 0.25

        # Legacy weights + starts + updated curriculum broadcast
        cu_state2 = dict(cu_state, frontier=3200, bin_fail={0: 0.9})
        ctrl_q.put({"type": "weights", "state_dict": model.state_dict(), "rms": rms.state_dict(), "version": 4})
        ctrl_q.put({"type": "starts", "start_frames": [100, 200, 300]})
        ctrl_q.put({"version": 4, "curriculum": cu_state2})
        b1 = None
        deadline_v4 = time.time() + 15.0
        while time.time() < deadline_v4:
            cand = data_q.get(timeout=15.0)
            if cand.get("version") == 4:
                b1 = cand
                break
        assert b1 is not None and b1["version"] == 4
        assert venv.start_frames_history[-1] == [100, 200, 300]
        assert venv.curriculum_history[-1]["frontier"] == 3200
    finally:
        ctrl_q.put({"cmd": "stop"})
        closed_msg = None
        deadline = time.time() + 10.0
        while time.time() < deadline:
            m = data_q.get(timeout=5.0)
            if m.get("closed"):
                closed_msg = m
                break
        th.join(timeout=10.0)
        assert not th.is_alive()
        assert closed_msg is not None and closed_msg["closed"] is True
        assert holder["venv"].closed is True
        assert any(r["run_id"] == "nat-final" for r in closed_msg["runs"])


@pytest.mark.parametrize("with_chunks_meta", [True, False])
def test_unpack_vecenv_batch_and_sil_offer_modes(with_chunks_meta):
    N, T, n_obs, sec_col = 2, 6, 16, 4
    raw = np.zeros((N * T, n_obs), dtype=np.float32)
    # Env 0: advances sector 1 -> 2 at t=3 (confirms t=1 candidate), ends at t=5 with LevelFinish
    raw[0:3, sec_col] = 0.25
    raw[3:6, sec_col] = 0.50
    # Env 1: stays in sector 1, ends at t=4 with BallOff (discards t=1 candidate)
    raw[6:12, sec_col] = 0.25

    term = np.zeros((N * T,), dtype=bool)
    term[5] = True
    term[10] = True
    fin = np.zeros((N * T,), dtype=bool)
    fin[5] = True

    ep_ids = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3], dtype=np.int64)
    adv = np.zeros((N * T,), dtype=np.float32)
    adv[1] = 3.5   # env 0 candidate -> should confirm
    adv[7] = 3.5   # env 1 candidate -> should discard on BallOff
    ret = np.arange(N * T, dtype=np.float32) + 1.0

    batch = {
        "obs": None,
        "raw": torch.from_numpy(raw),
        "actions": torch.ones((N * T,), dtype=torch.int64),
        "logp": torch.full((N * T,), -2.0),
        "values": torch.zeros((N * T,), dtype=torch.float32),
        "rewards": torch.ones((N * T,), dtype=torch.float32),
        "terminated": torch.from_numpy(term),
        "truncated": torch.zeros((N * T,), dtype=bool),
        "trunc_values": torch.zeros((N * T,), dtype=torch.float32),
        "last_values": torch.zeros((N,), dtype=torch.float32),
        "chunk_lens": torch.tensor([T, T], dtype=torch.int64),
        "episode_id": torch.from_numpy(ep_ids),
        "sector": torch.tensor([1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1], dtype=torch.int32),
        "finished": torch.from_numpy(fin),
        "wid": 0,
        "copy": "native-00",
        "backend": "shm",
        "version": 1,
        "worker_uid": "uid0",
        "chunk_seq": 1,
    }
    if with_chunks_meta:
        batch["chunks"] = [
            {
                "len": T, "wid": 0, "copy": "hl-00", "worker_uid": "uid0", "chunk_seq": 1,
                "episode_id": ep_ids[:T], "end_reasons": {5: "LevelFinish"},
            },
            {
                "len": T, "wid": 0, "copy": "hl-01", "worker_uid": "uid0", "chunk_seq": 1,
                "episode_id": ep_ids[T:], "end_reasons": {4: "BallOff"},
            },
        ]

    chunks = train_m2.unpack_vecenv_batch(batch)
    assert len(chunks) == 2
    assert chunks[0]["copy"] != chunks[1]["copy"]
    assert chunks[0]["end_reasons"] == {5: "LevelFinish"}
    assert chunks[1]["end_reasons"] == {4: "BallOff"}

    sil = SILBuffer(capacity=128, adv_min=2.0, keep_min=0.1, horizon=0, sector_col=sec_col)
    added = sil.offer(chunks, raw, batch["actions"].numpy(), ret, adv, adv_std=1.0)
    assert added == 1
    assert sil.confirmed == 1
    assert sil.discarded == 1
    assert float(sil.ret[0]) == pytest.approx(2.0)


def test_hybrid_native_local_plus_remote_hub_e2e(tmp_path, monkeypatch):
    rec_dir = pool_dev.fake_record(tmp_path / "rec")
    rt_dir = tmp_path / "rt"
    monkeypatch.setenv("BALLRAIN_RUNTIME", str(rt_dir))

    from ballrain.path import file_sha256
    fc = FeatureConfig(
        version="f8", camera="world", path_source="tas", path_dir="benchmarks/refpaths",
        path_sha256=file_sha256(ROOT / "benchmarks" / "refpaths" / "L01.npz"), hs_block=False,
    )
    n_obs = layout_size(fc)
    sl = layout_slices(fc)
    sector_col = sl["sector"].start
    path_col = sl["path_progress"].start
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Build demo, teacher, and teacher-extra artifacts matching n_obs & benchmarks/refpaths/L01.npz
    rng = np.random.default_rng(123)
    demo_raw = rng.normal(0.0, 0.5, size=(64, n_obs)).astype(np.float32)
    demo_raw[:, 0] = 1.0
    demo_raw[:, 1:4] = (-1.0, 1.0, -1.0)
    demo_path = tmp_path / "demo.npz"
    np.savez(
        demo_path,
        obs=demo_raw,
        act=rng.integers(0, 9, size=64, dtype=np.int64),
        features=np.array(json.dumps(asdict(fc))),
        delta_ms=np.array(np.float32(1000.0 / 132.0)),
        ranges=np.array("0-100"),
    )

    def _save_teacher(p: Path):
        tm = ActorCritic(n_obs, 9, (32, 32), "tanh", "single")
        trms = RunningMeanStd(n_obs)
        torch.save({
            "model": tm.state_dict(),
            "rms": trms.state_dict(),
            "n_obs": n_obs,
            "n_act": 9,
            "args": {"hidden": "32,32", "activation": "tanh", "actor_heads": "single"},
            "env_config": {"features": asdict(fc)},
            "counters": {"update": 1},
        }, p)

    t_main = tmp_path / "teacher.pt"
    t_ext = tmp_path / "teacher_ext.pt"
    _save_teacher(t_main)
    _save_teacher(t_ext)

    state_log = tmp_path / "native_state.json"
    orig_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [str(ROOT), str(ROOT / "tests")] + ([orig_pp] if orig_pp else [])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(pp_parts))

    import multiprocessing as _mp
    real_ctx = _mp.get_context("spawn")

    class _SpawnWrapperCtx:
        @staticmethod
        def Queue():
            return real_ctx.Queue()

        @staticmethod
        def Process(target, args=(), daemon=True, name=""):
            s, cq, dq = args
            s.extra["test_n_obs"] = n_obs
            s.extra["test_sector_col"] = sector_col
            s.extra["test_path_col"] = path_col
            s.extra["state_log_path"] = str(state_log)
            s.extra["venv_factory"] = _picklable_fake_venv
            s.extra["collect_fn"] = _picklable_rich_collect
            return real_ctx.Process(target=target, args=(s, cq, dq), daemon=daemon, name=name)

    monkeypatch.setattr(train_m2, "mp_context", lambda log, default_linux="spawn": _SpawnWrapperCtx())

    # Spy on SILBuffer.offer to assert rows are confirmed across hybrid batches
    sil_offers: list[tuple[int, int]] = []
    orig_offer = SILBuffer.offer

    def _spy_offer(self_sil, chunks, raw, act, ret, adv, adv_std):
        # Boost one row in the first local chunk above adv_min so SIL confirms during test
        adv_mod = adv.copy()
        if len(adv_mod) > 10 and adv_std > 0:
            adv_mod[0] = max(float(adv_mod[0]), 3.0 * float(adv_std))
        added = orig_offer(self_sil, chunks, raw, act, ret, adv_mod, adv_std)
        sil_offers.append((added, len(self_sil)))
        return added

    monkeypatch.setattr(SILBuffer, "offer", _spy_offer)

    port = _free_port()
    run_name = "hybrid-e2e"
    run_dir = rt_dir / "m2-train" / run_name

    # Simulated RemoteHub bridge client
    remote_state = {"params": [], "sent": 0, "done": threading.Event()}

    def _remote_client():
        deadline = time.time() + 30.0
        conn = None
        while time.time() < deadline and not remote_state["done"].is_set():
            try:
                conn = Client(("127.0.0.1", port), authkey=b"test-hybrid-key")
                break
            except OSError:
                time.sleep(0.05)
        if remote_state["done"].is_set() and conn is None:
            return
        assert conn is not None, "failed to connect to RemoteHub"
        try:
            codecs = supported_codecs()
            conn.send({
                "type": "hello",
                "protocol": PROTOCOL,
                "host": "sim-remote",
                "session": 1,
                "branch_assets_version": 1,
                "branch_rules_version": 1,
                "multi_branch_v2": True,
                "actor_ball_type_v1": True,
                "branch_move_v1": True,
                "features_f8": True,
                "branch_entry_context_v1": True,
                "codecs": codecs,
                "backend": "headless2002",
                "n_workers": 1,
            })
            cfg_msg = conn.recv()
            assert cfg_msg["type"] == "config"
            codec = cfg_msg.get("codec")
            T_r = 16
            seq = 0
            while not remote_state["done"].is_set():
                if conn.poll(0.05):
                    raw_p = conn.recv_bytes() if (codec and hasattr(conn, "recv_bytes")) else None
                    pm = decode_message(raw_p) if raw_p is not None else conn.recv()
                    if pm.get("type") == "params":
                        remote_state["params"].append(pm["msg"])
                ver = int(remote_state["params"][-1]["version"]) if remote_state["params"] else 0
                seq += 1
                raw_r = np.zeros((T_r, n_obs), dtype=np.float32)
                raw_r[:, 0] = 1.0
                raw_r[:, 1:4] = (-1.0, 1.0, -1.0)
                raw_r[:, sector_col] = 0.25
                raw_r[T_r // 2:, sector_col] = 0.50
                raw_r[:, path_col] = 0.25
                term_r = np.zeros(T_r, dtype=bool)
                term_r[-1] = True
                chunk_msg = {
                    "obs": None,
                    "raw": raw_r,
                    "actions": np.zeros(T_r, dtype=np.int64),
                    "logp": np.full(T_r, -2.197, dtype=np.float32),
                    "values": np.zeros(T_r, dtype=np.float32),
                    "rewards": np.full(T_r, 0.2, dtype=np.float32),
                    "terminated": term_r,
                    "truncated": np.zeros(T_r, dtype=bool),
                    "trunc_values": np.zeros(T_r, dtype=np.float32),
                    "last_value": 0.0,
                    "episode_id": np.full(T_r, seq, dtype=np.int64),
                    "end_reasons": {T_r - 1: "LevelFinish"},
                    "start_tags": [{"kind": "tas", "frame": 100, "sector": 1, "source": {"src": "curriculum"}}],
                    "start_ref": np.zeros(T_r, dtype=np.int16),
                    "past_cp": np.zeros(T_r, dtype=bool),
                    "wid": 0,
                    "copy": "rem-00",
                    "backend": "headless2002",
                    "version": ver,
                    "worker_uid": "rem-uid-0",
                    "chunk_seq": seq,
                    "t_chunk": 0.01,
                    "t_reset": 0.0,
                    "frames": T_r * 2,
                    "errors": [],
                    "runs": [{
                        "run_id": f"rem-run-{seq}",
                        "copy": "rem-00",
                        "end_reason": "LevelFinish",
                        "sr_ms": 12000.0 + seq,
                        "start_frame": 100,
                        "frames": T_r * 2,
                        "lives": 1,
                        "deaths": 0,
                        "framelog_match": True,
                        "handover_mismatches": 0,
                        "invalid": None,
                        "ball_order": "retail:2",
                        "dir": f"rem/{seq}",
                    }] if seq == 1 else [],
                    "episodes": [{
                        "kind": "tas",
                        "start_frame": 100,
                        "copy": "rem-00",
                        "start_sector": 1,
                        "end_sector": 2,
                        "max_sector": 2,
                        "start_sr_ms": 0.0,
                        "sr_ms_end": 5000.0,
                        "s_start": 40.0,
                        "s_end": 90.0,
                        "end": "LevelFinish",
                        "finish": True,
                        "success_cp": True,
                        "ret": 3.2,
                        "steps": T_r,
                        "frames": T_r * 2,
                        "terms": {"progress": 3.2},
                        "jumps": 0,
                        "actions": [0] * 9,
                        "version_start": ver,
                        "start_tag": {"kind": "tas", "frame": 100, "sector": 1, "source": {"src": "curriculum"}},
                    }],
                }
                payload = {"type": "data", "msg": chunk_msg}
                if codec and hasattr(conn, "send_bytes"):
                    conn.send_bytes(encode_message(payload, codec))
                else:
                    conn.send(payload)
                remote_state["sent"] += 1
                time.sleep(0.03)
        except (EOFError, OSError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    # Watchdog thread triggers clean STOP once >= 3 updates have landed with both local & remote data
    def _stop_trigger():
        deadline = time.time() + 45.0
        while time.time() < deadline:
            upd_csv = run_dir / "updates.csv"
            ep_csv = run_dir / "episodes.csv"
            if upd_csv.is_file() and ep_csv.is_file():
                lines = upd_csv.read_text(encoding="utf-8").strip().splitlines()
                ep_txt = ep_csv.read_text(encoding="utf-8")
                if len(lines) >= 4 and ("shm" in ep_txt) and ("headless2002" in ep_txt):
                    (run_dir / "STOP").write_text("stop", encoding="utf-8")
                    return
            time.sleep(0.1)
        (run_dir / "STOP").write_text("timeout", encoding="utf-8")

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_threads = torch.get_num_threads()
    rc_th = threading.Thread(target=_remote_client, daemon=True)
    st_th = threading.Thread(target=_stop_trigger, daemon=True)
    rc_th.start()
    st_th.start()
    try:
        rc = train_m2.main([
            "--run", run_name,
            "--record", str(rec_dir),
            "--native-local", "--workers", "4",
            "--remote-listen", f"127.0.0.1:{port}",
            "--remote-key", "test-hybrid-key",
            "--remote-backend", "headless2002",
            "--device", dev_str,
            "--hidden", "32,32",
            "--action-repeat", "2",
            "--world-actions",
            "--contacts",
            "--path-dir", "benchmarks/refpaths",
            "--chunk", "16",
            "--batch-steps", "96",
            "--total-steps", "5000",
            "--epochs", "2",
            "--minibatch", "32",
            "--log-every", "1",
            "--ckpt-every", "1",
            "--sil-coef", "0.05",
            "--sil-adv-min", "0.5",
            "--sil-confirm", "checkpoint",
            "--cu-weighted", "0.5",
            "--rehearse-starts", "200-250",
            "--rehearse-always", "100-150",
            "--p-rehearse", "0.2",
            "--demo", str(demo_path),
            "--demo-coef", "0.1",
            "--teacher", str(t_main),
            "--teacher-s-min", "10",
            "--teacher-s-max", "500",
            "--teacher-coef", "0.05",
            "--teacher-extra", json.dumps([{"ckpt": str(t_ext), "s_min": 100.0, "s_max": 300.0}]),
            "--anchor-mastered",
            "--anchor-window", "2",
            "--anchor-min-lives", "2",
            "--anchor-threshold", "0.5",
            "--anchor-coef", "0.05",
        ])
        assert rc == 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        torch.set_num_threads(prev_threads)
        remote_state["done"].set()
        rc_th.join(timeout=5.0)
        st_th.join(timeout=5.0)

    # Verify hybrid episodes, runs, updates, anchor, SIL, broadcast propagation, and clean checkpoint
    with open(run_dir / "episodes.csv", encoding="utf-8") as fh:
        eps = list(csv.DictReader(fh))
    backends = {e["backend"] for e in eps}
    assert "shm" in backends and "headless2002" in backends

    with open(run_dir / "runs.csv", encoding="utf-8") as fh:
        runs = list(csv.DictReader(fh))
    run_ids = {r["run_id"] for r in runs}
    assert any(rid.startswith("nat-") for rid in run_ids)
    assert "nat-final" in run_ids
    assert any(rid.startswith("rem-run-") for rid in run_ids)

    with open(run_dir / "updates.csv", encoding="utf-8") as fh:
        upds = list(csv.DictReader(fh))
    assert len(upds) >= 3
    assert any(u.get("u_teacher_kl") for u in upds[1:])
    assert (run_dir / "anchor.csv").is_file()
    assert any(added > 0 for added, _ in sil_offers) and sil_offers[-1][1] > 0

    st_data = json.loads(state_log.read_text(encoding="utf-8"))
    assert st_data["closed"] is True
    assert len(st_data["curriculum_history"]) >= 3
    assert st_data["curriculum_history"][-1]["rehearse_always"] == [[100, 150]]
    assert st_data["curriculum_history"][-1]["p_rehearse"] == 0.2
    assert len(remote_state["params"]) >= 2

    ck = torch.load(run_dir / "latest.pt", weights_only=False, map_location="cpu")
    assert ck["counters"]["update"] >= 3
    assert ck["args"]["native_local"] is True


def test_live_native_rollout_worker_shm_smoke(tmp_path):
    if not native_available():
        pytest.skip("ballrain_vecenv shared library not built")
    hl_bin = os.environ.get("BALLRAIN_HL_BIN")
    hl_root = os.environ.get("BALLRAIN_HL_ROOT")
    if not (hl_bin and hl_root and Path(hl_bin).is_file() and Path(hl_root).is_dir()):
        pytest.skip("BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT not set")

    fc = FeatureConfig(version="f8", camera="world", path_source="checkpoints", hs_block=False)
    n_obs = layout_size(fc)
    ecfg = EnvConfig(
        level=1, backend="headless", action_repeat=2, world_actions=True, features=fc,
        headless={"binary": hl_bin, "root": hl_root},
    )
    affinity = int(os.environ.get("BALLRAIN_AFFINITY_MASK", "0x0FFFFF00"), 0)
    spec = WorkerSpec(
        wid=0,
        copy="native-live",
        env=ecfg,
        seed=1,
        chunk=8,
        extra={
            "native_vecenv": True,
            "n_envs": 2,
            "use_shm": True,
            "run_root": str(tmp_path / "live_vec"),
            "hl_binary": hl_bin,
            "hl_root": hl_root,
            "affinity_mask": affinity,
            "policy_device": "cuda:0" if torch.cuda.is_available() else "cpu",
        },
    )
    ctrl_q: queue.Queue = queue.Queue()
    data_q: queue.Queue = queue.Queue()
    th = threading.Thread(target=worker_main, args=(spec, ctrl_q, data_q), daemon=True)
    th.start()
    try:
        m0 = ActorCritic(n_obs, 9)
        rms0 = RunningMeanStd(n_obs)
        ctrl_q.put({"version": 1, "model": m0.state_dict(), "rms": rms0.state_dict()})
        seen_slots = set()
        while len(seen_slots) < 2:
            b0 = data_q.get(timeout=30.0)
            assert "fatal" not in b0, b0.get("fatal")
            if "raw" not in b0:
                continue
            assert "chunk_lens" not in b0
            assert b0["raw"].shape == (8, n_obs)
            assert len(b0["rewards"]) == 8
            seen_slots.add(b0["worker_uid"])
    finally:
        ctrl_q.put({"cmd": "stop"})
        while True:
            msg = data_q.get(timeout=15.0)
            if msg.get("closed"):
                break
        th.join(timeout=15.0)
        assert not th.is_alive()
