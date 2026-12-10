"""M2 training: PPO on level 1 (SR) with a reverse curriculum of TAS start states (launches the game).

    uv run python scripts/train_m2.py --run <name> [--workers 12] [--total-steps 50e6] ...
    uv run python scripts/train_m2.py --run <name> --resume            # continue from <run>/latest.pt
    uv run python scripts/train_m2.py --run smoke --fake --workers 2 --total-steps 3000   # no game (FakeLauncher)

Learner in this process, one rollout worker process per game copy (ballrain.train.worker; copies
train-<copy_offset> .. ). Outputs in <runtime>/m2-train/<run>/: config.json, updates.csv (one row per update),
episodes.csv (one row per RL episode), runs.csv (one row per game process), tb/ (tensorboard), ckpt_*.pt and
latest.pt (model, optimiser, observation statistics, curriculum state, counters), episodes/<copy>/<run_id>/ (kept
runs: finishing processes, .json + .tas), pids.json, train.log, nonfinite-u<update>.npz (the batch of a skipped
non-finite update, ballrain.train.nonfinite; at most 5), anchor.csv (--anchor-mastered: one row per update; the
mastered-state anchor, ballrain.train.anchor; its family statistics and teacher snapshots are in the checkpoints).

Stop: create the file <run>/STOP (the learner stops the workers, which close their game processes; any game
process still running in the copies used is then stopped by path, never by image name).

Curriculum (docs/observations.md 9): one ReverseCurriculum over SR01_1_14_457_264 in the learner; a TAS-start
episode succeeds when, within that life, it reaches the next checkpoint (the sector number grows) or LevelFinish
(--success cp, default) or only at LevelFinish (--success finish). The state is pushed to the workers after every update.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import json
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from ballrain import clock  # noqa: E402
from ballrain.train.mp_context import mp_context  # noqa: E402

RECORD = "SR01_1_14_457_264"
RECORDS = {1: RECORD, 2: "SR02_1_28_992_264"}  # default start record per level (--record overrides)
TERMS = ("progress", "time", "finish", "death", "death_refund", "shaping", "checkpoint", "stall_penalty", "gate_bonus", "split_bonus",
         "camera_off_quarter", "zone_penalty", "wall_push", "pickup", "pickup_followers_finish", "pickup_death_life", "pickup_shaping")
EP_COLS = ["update", "t", "wid", "backend", "host", "copy", "kind", "probes", "death_probe", "splits", "start_frame", "start_sector", "end", "end_sector", "max_sector",
           "success_cp", "finish", "ret", "steps", "frames", "sr_ms_end", "start_sr_ms", "agent_s", "s_start", "s_end",
           "speed", "jumps", "cap_frames", "version_start", "new_process", "run_id", "ball_order", "respawn_skipped", "zone_entries", "zones"] + [f"r_{k}" for k in TERMS] + ["actions", "end_x", "end_y", "end_z", "points_end", "lives_end", "pickups_missed"]
UPDATE_COLS = (["update", "steps", "frames", "wall_s", "steps_per_s", "frames_per_s", "frontier", "frontier_sector",
                "band_success", "band_n", "band_finish", "gate_blocked", "episodes", "ret_mean", "ret_tas", "ret_respawn", "success_cp_tas", "finish_tas",
                "deaths", "finishes", "stalls", "caps", "camera_off_quarter", "invalid_runs", "speed_mean", "runs", "finish_runs", "sr_ms_min", "sr_ms_k0_min",
                "k_p10", "k_p50", "k0_eps", "update_s", "collect_s", "reset_frac", "dropped_chunks", "worker_restarts",
                "nonfinite_skipped", "best_sr_k0", "best_sr_any"] + [f"deaths_s{s}" for s in range(1, 5)]
               + [f"{p}_bin{b}" for b in range(12) for p in ("cp", "fin")]
               + [f"{p}_sec{s}" for s in range(1, 5) for p in ("cp", "fin")]
               + [f"{p}_sec{s}" for s in range(1, 5) for p in ("rsp_cp", "rsp_n")]
               + [f"{p}_sec{s}" for s in range(1, 5) for p in ("rest_cp", "rest_n")]
               + [f"u_{k}" for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac", "early_stop",
                                     "explained_var", "adv_std", "ret_mean", "grad_norm", "watch_entropy", "watch_n",
                                     "teacher_kl", "teacher_n", "teacher_coef")])
ANCHOR_COLS = ["update", "steps", "families", "mastered", "in_grace", "teachers", "batch_families", "rows", "tagged_rows",
               "kl_pre", "kl", "n", "coef", "terms_s", "ppo_s", "n_mastered", "n_released", "n_retired", "n_dropped",
               "top"]
RUN_COLS = ["update", "t", "copy", "run_id", "end_reason", "sr_ms", "start_frame", "frames", "lives", "deaths",
            "framelog_match", "handover_mismatches", "invalid", "ball_order", "dir"]


def start_record(a) -> str:
    """The TAS start record of the run: --record, else the level's default (RECORDS)."""
    if a.record:
        return a.record
    if a.level not in RECORDS:
        raise SystemExit(f"--level {a.level}: no default start record, give --record")
    return RECORDS[a.level]


def parse_rest_starts(spec: str):
    """--rest-starts: "lo-hi", "lo-hi@x:z:jitter" or "lo-hi@x:z:jitter:max_frames" entries -> [[lo, hi]] /
    [[lo, hi, x, z, jitter]] / [[lo, hi, x, z, jitter, max_frames]] (None when empty).
    Branch forms carry a target dict; k-k@branch-move:<member>:<station> requires an exact pinned sample.
    """
    out = []
    for r in spec.split(","):
        r = r.strip()
        if not r:
            continue
        rng, _, tgt = r.partition("@")
        if tgt.startswith("branch-move:"):
            import math
            import re
            name, sep, station = tgt.removeprefix("branch-move:").rpartition(":")
            try:
                e = [int(v) for v in rng.split("-")]
                value = float(station)
                if (len(e) != 2 or not 0 < e[0] == e[1] or not sep or
                        not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name) or not math.isfinite(value) or value < 0):
                    raise ValueError
            except ValueError:
                raise SystemExit(f"--rest-starts entry {r!r}: k-k@branch-move:<member>:<recorded station>") from None
            out.append([*e, {"branch_s": value, "id": name, "branch_move": True}])
            continue
        e = [int(v) for v in rng.split("-")]
        if tgt.startswith("branch:"):
            name, sep, station = tgt.removeprefix("branch:").rpartition(":")
            e.append({"branch_s": float(station), **({"id": name} if sep else {})})
        elif tgt:
            e += [float(v) for v in tgt.split(":")]
            if len(e) not in (5, 6):
                raise SystemExit(f"--rest-starts entry {r!r}: lo-hi@x:z:jitter[:max_frames]")
            if len(e) == 6:
                e[5] = int(e[5])
        out.append(e)
    return out or None


def gated_curriculum(starts, cfg, finish_gate: float, *, valid=None):
    """ReverseCurriculum whose frontier also needs the LevelFinish rate of the band episodes to reach finish_gate:
    with --success cp a frontier in an early sector only has to reach the next checkpoint, and the gate keeps it from
    running ahead of whole-run competence (the band episodes continue to the end of the level after the checkpoint)."""
    from ballrain.curriculum import ReverseCurriculum

    class Gated(ReverseCurriculum):
        def __init__(self):
            super().__init__(starts, cfg, valid=valid)
            self.finishes = deque(maxlen=max(cfg.min_episodes, 1))
            self.finish_gate = finish_gate
            self.gate_blocked = 0
            self.floor = 0  # --frontier-floor: the frontier never moves below this frame (0 = no floor)

        def update_gated(self, k: int, success: bool, finish: bool) -> bool:
            if not self.in_band(k):
                return False
            self.outcomes.append(bool(success))
            self.finishes.append(bool(finish))
            if len(self.outcomes) >= self.cfg.min_episodes and not self.at_start:
                rate, frate = float(np.mean(self.outcomes)), float(np.mean(self.finishes))
                if rate >= self.cfg.advance_at:
                    if frate < self.finish_gate:
                        self.gate_blocked += 1
                        return False
                    new = self.next_frontier(max(self.frontier - self.cfg.step, self.floor))
                    if new >= self.frontier or new < self.floor:  # at the floor: no move
                        self.outcomes.clear()
                        self.finishes.clear()
                        return False
                    self.frontier = new
                    self.history.append((self.frontier, rate))
                    self.outcomes.clear()
                    self.finishes.clear()
                    return True
            return False

        def state_dict(self):
            return dict(super().state_dict(), finishes=list(self.finishes), finish_gate=self.finish_gate)

        def load_state_dict(self, st):
            super().load_state_dict(st)
            self.finishes = deque(st.get("finishes", []), maxlen=max(self.cfg.min_episodes, 1))

    return Gated()


def build_broadcast_msg(version: int, rms, cu, model=None) -> dict:
    """Build an immutable snapshot message for async worker / remote-hub fan-out.

    On CPU, ``v.detach().cpu().numpy()`` aliases live parameter storage; copying
    prevents later in-place ``opt.step()`` writes from mutating arrays still
    queued for ``QueueFeederThread`` or ``RemoteHub._sender``. On CUDA/MPS,
    ``.cpu().numpy()`` already returns an owned host copy.
    """
    msg = {"version": int(version), "rms": rms.state_dict(), "curriculum": cu.state_dict()}
    if model is not None:
        msg["model"] = {
            k: (v.detach().cpu().numpy().copy() if v.device.type == "cpu" else v.detach().cpu().numpy())
            for k, v in model.state_dict().items()
        }
    return msg


def _to_cpu_np(x):
    import torch
    if torch.is_tensor(x):
        return x.detach().cpu().numpy() if x.device.type != "cpu" else x.detach().numpy()
    return np.asarray(x)


_NATIVE_END_MAP = {
    1: "BallOff",
    2: "LevelFinish",
    3: "GameOver",
    4: "truncated",
    5: "camera_off_quarter",
}


def _normalize_episode_record(e: dict, wid, backend: str, default_copy: str, version: int) -> dict:
    """Fill safe defaults for handle_episode() on minimal/raw NativeVecEnv episode dicts."""
    if "ret" in e and "end" in e and "terms" in e and "sr_ms_end" in e:
        e.setdefault("wid", wid)
        e.setdefault("backend", backend)
        e.setdefault("copy", default_copy)
        e.setdefault("version_start", version)
        e.setdefault("start_sr_ms", 0.0)
        e.setdefault("s_start", None)
        e.setdefault("s_end", e.get("s"))
        return e
    end_s = e.get("end") or _NATIVE_END_MAP.get(int(e.get("end_code", 0)), "truncated")
    fin = bool(e.get("finish", end_s == "LevelFinish"))
    sec_start = int(e.get("start_sector", 1) or 1)
    sec_end = int(e.get("end_sector", e.get("sector") or sec_start) or sec_start)
    max_sec = int(e.get("max_sector", max(sec_end, sec_start)))
    steps = int(e.get("steps", e.get("ep_steps", 0)))
    e.setdefault("wid", wid)
    e.setdefault("backend", backend)
    e.setdefault("copy", default_copy)
    e.setdefault("kind", "tas")
    e.setdefault("start_frame", 0)
    e["start_sector"] = sec_start
    e["end_sector"] = sec_end
    e["max_sector"] = max_sec
    e.setdefault("start_sr_ms", 0.0)
    e["sr_ms_end"] = float(e.get("sr_ms_end", e.get("sr_ms") or 0.0))
    e.setdefault("s_start", None)
    e["s_end"] = e.get("s_end", e.get("s"))
    e["end"] = end_s
    e["finish"] = fin
    e["success_cp"] = bool(e.get("success_cp", fin or max_sec > sec_start))
    e["ret"] = float(e.get("ret", e.get("ep_ret", 0.0)))
    e["steps"] = steps
    e.setdefault("frames", steps)
    e.setdefault("terms", {})
    e.setdefault("jumps", 0)
    e.setdefault("actions", [])
    e.setdefault("version_start", version)
    return e


def unpack_vecenv_batch(m: dict) -> list[dict]:
    """Expand a #231 multi-env NativeRolloutWorker batch into per-env standard chunk dicts.

    Preserves zero-copy numpy views over pinned host arrays/tensors and carries SIL/anchor
    metadata from either ``m['chunks']`` or flat ``episode_id`` / ``finished`` arrays.
    """
    raw_clens = m.get("chunk_lens")
    clens = [int(x) for x in raw_clens] if raw_clens is not None else []
    if not clens:
        return [m]
    raw_np = _to_cpu_np(m["raw"])
    act_np = _to_cpu_np(m["actions"])
    lp_np = _to_cpu_np(m["logp"])
    val_np = _to_cpu_np(m["values"])
    rew_np = _to_cpu_np(m["rewards"])
    term_np = _to_cpu_np(m["terminated"]).astype(bool, copy=False)
    trunc_np = _to_cpu_np(m["truncated"]).astype(bool, copy=False)
    tval_np = _to_cpu_np(m["trunc_values"])
    lv_src = m.get("last_values", m.get("last_value"))
    lv_np = _to_cpu_np(lv_src).reshape(-1) if lv_src is not None else np.zeros(len(clens), dtype=np.float32)
    ep_id_flat = _to_cpu_np(m["episode_id"]) if m.get("episode_id") is not None else None
    fin_flat = _to_cpu_np(m["finished"]).astype(bool, copy=False) if m.get("finished") is not None else None
    chunks_meta = m.get("chunks")
    base_wid = int(m.get("wid", 0))
    base_copy = m.get("copy") or "native"
    wuid = m.get("worker_uid") or f"native-{base_wid}"
    cseq = m.get("chunk_seq")
    be = m.get("backend", "shm")
    ver = int(m.get("version", 0))
    ep_reason_map = {}
    ep_dict_map = {}
    for e in m.get("episodes") or ():
        if "env" in e and "step" in e:
            key_es = (int(e["env"]), int(e["step"]))
            ep_dict_map[key_es] = e
            if "end" in e or "end_code" in e:
                ep_reason_map[key_es] = e.get("end") or _NATIVE_END_MAP.get(
                    int(e.get("end_code", 0)), "truncated"
                )

    out = []
    off = 0
    for idx, T_c in enumerate(clens):
        end = off + T_c
        t_slice = term_np[off:end]
        tr_slice = trunc_np[off:end]
        meta = chunks_meta[idx] if (chunks_meta is not None and idx < len(chunks_meta)) else {}
        ep_ids_i = meta.get("episode_id")
        if ep_ids_i is None and ep_id_flat is not None:
            ep_ids_i = ep_id_flat[off:end]
        end_reasons_i = meta.get("end_reasons")
        if end_reasons_i is None:
            end_reasons_i = {}
            for t_loc in np.flatnonzero(t_slice | tr_slice).tolist():
                if (idx, t_loc) in ep_reason_map:
                    end_reasons_i[t_loc] = ep_reason_map[(idx, t_loc)]
                elif fin_flat is not None and bool(fin_flat[off + t_loc]):
                    end_reasons_i[t_loc] = "LevelFinish"
                elif bool(t_slice[t_loc]):
                    end_reasons_i[t_loc] = "BallOff"
                else:
                    end_reasons_i[t_loc] = "truncated"
        end_episodes_i = meta.get("end_episodes")
        if end_episodes_i is None:
            end_episodes_i = {
                t_loc: ep_dict_map[(idx, t_loc)]
                for t_loc in np.flatnonzero(t_slice | tr_slice).tolist()
                if (idx, t_loc) in ep_dict_map
            }
        c_i = {
            "obs": None,
            "raw": raw_np[off:end],
            "actions": act_np[off:end],
            "logp": lp_np[off:end],
            "values": val_np[off:end],
            "rewards": rew_np[off:end],
            "terminated": t_slice,
            "truncated": tr_slice,
            "trunc_values": tval_np[off:end],
            "last_value": float(lv_np[idx]) if idx < len(lv_np) else 0.0,
            "wid": int(meta.get("wid", base_wid)),
            "copy": meta.get("copy") or f"{base_copy}-{idx:02d}",
            "backend": be,
            "version": ver,
            "worker_uid": meta.get("worker_uid") or wuid,
            "chunk_seq": meta.get("chunk_seq") if meta.get("chunk_seq") is not None else cseq,
            "episode_id": ep_ids_i,
            "end_reasons": end_reasons_i,
            "end_episodes": end_episodes_i,
        }
        if meta.get("start_tags") is not None:
            c_i["start_tags"] = meta["start_tags"]
            c_i["start_ref"] = meta.get("start_ref")
            c_i["past_cp"] = meta.get("past_cp")
        if "remote" in m:
            c_i["remote"] = m["remote"]
        if "host" in m:
            c_i["host"] = m["host"]
        out.append(c_i)
        off = end
    return out


class PinnedBatchBuffer:
    """Double-buffered pinned host + device staging for zero-concatenate async H2D rollout uploads."""

    def __init__(self, dev: torch.device, n_obs: int):
        import torch
        self.dev = dev
        self.n_obs = int(n_obs)
        self.h2d_stream = torch.cuda.Stream(device=dev)
        self.slots = [None, None]
        self.slot_idx = 0

    def _ensure_slot(self, idx: int, n: int, c: int) -> dict:
        import torch
        s = self.slots[idx]
        if s is not None:
            if s["ev_done"] is not None:
                s["ev_done"].synchronize()
            if s["cap_n"] >= n and s["cap_c"] >= c:
                return s
        cap_n = max(n, s["cap_n"] if s is not None else 0, 16384)
        cap_c = max(c, s["cap_c"] if s is not None else 0, 128)
        pin_raw = torch.empty((cap_n, self.n_obs), dtype=torch.float32, pin_memory=True)
        pin_act = torch.empty((cap_n,), dtype=torch.int64, pin_memory=True)
        pin_logp = torch.empty((cap_n,), dtype=torch.float32, pin_memory=True)
        pin_rew = torch.empty((cap_n,), dtype=torch.float32, pin_memory=True)
        pin_val = torch.empty((cap_n,), dtype=torch.float32, pin_memory=True)
        pin_term = torch.empty((cap_n,), dtype=torch.bool, pin_memory=True)
        pin_trunc = torch.empty((cap_n,), dtype=torch.bool, pin_memory=True)
        pin_tval = torch.empty((cap_n,), dtype=torch.float32, pin_memory=True)
        pin_lval = torch.empty((cap_c,), dtype=torch.float32, pin_memory=True)
        pin_adv = torch.empty((cap_n,), dtype=torch.float32, pin_memory=True)
        pin_ret = torch.empty((cap_n,), dtype=torch.float32, pin_memory=True)
        s = {
            "cap_n": cap_n, "cap_c": cap_c,
            "pin_raw": pin_raw, "pin_raw_np": pin_raw.numpy(),
            "pin_act": pin_act, "pin_act_np": pin_act.numpy(),
            "pin_logp": pin_logp, "pin_logp_np": pin_logp.numpy(),
            "pin_rew": pin_rew, "pin_rew_np": pin_rew.numpy(),
            "pin_val": pin_val, "pin_val_np": pin_val.numpy(),
            "pin_term": pin_term, "pin_term_np": pin_term.numpy(),
            "pin_trunc": pin_trunc, "pin_trunc_np": pin_trunc.numpy(),
            "pin_tval": pin_tval, "pin_tval_np": pin_tval.numpy(),
            "pin_lval": pin_lval, "pin_lval_np": pin_lval.numpy(),
            "pin_adv": pin_adv, "pin_adv_np": pin_adv.numpy(),
            "pin_ret": pin_ret, "pin_ret_np": pin_ret.numpy(),
            "gpu_raw": torch.empty((cap_n, self.n_obs), dtype=torch.float32, device=self.dev),
            "gpu_act": torch.empty((cap_n,), dtype=torch.int64, device=self.dev),
            "gpu_logp": torch.empty((cap_n,), dtype=torch.float32, device=self.dev),
            "gpu_rew": torch.empty((cap_n,), dtype=torch.float32, device=self.dev),
            "gpu_val": torch.empty((cap_n,), dtype=torch.float32, device=self.dev),
            "gpu_term": torch.empty((cap_n,), dtype=torch.bool, device=self.dev),
            "gpu_trunc": torch.empty((cap_n,), dtype=torch.bool, device=self.dev),
            "gpu_tval": torch.empty((cap_n,), dtype=torch.float32, device=self.dev),
            "gpu_lval": torch.empty((cap_c,), dtype=torch.float32, device=self.dev),
            "gpu_adv": torch.empty((cap_n,), dtype=torch.float32, device=self.dev),
            "gpu_ret": torch.empty((cap_n,), dtype=torch.float32, device=self.dev),
            "ev_h2d": torch.cuda.Event(),
            "ev_done": None,
        }
        self.slots[idx] = s
        return s

    def upload_chunks(self, chunks: list, n: int) -> dict:
        import torch
        idx = self.slot_idx
        self.slot_idx ^= 1
        c_cnt = len(chunks)
        s = self._ensure_slot(idx, n, c_cnt)
        raw_np, act_np, lp_np = s["pin_raw_np"], s["pin_act_np"], s["pin_logp_np"]
        rew_np, val_np, term_np = s["pin_rew_np"], s["pin_val_np"], s["pin_term_np"]
        trunc_np, tval_np, lval_np = s["pin_trunc_np"], s["pin_tval_np"], s["pin_lval_np"]
        off = 0
        for ci, c in enumerate(chunks):
            T_c = len(c["rewards"])
            end = off + T_c
            raw_np[off:end] = c["raw"]
            act_np[off:end] = c["actions"]
            lp_np[off:end] = c["logp"]
            rew_np[off:end] = c["rewards"]
            val_np[off:end] = c["values"]
            term_np[off:end] = c["terminated"]
            trunc_np[off:end] = c["truncated"]
            tval_np[off:end] = c["trunc_values"]
            lval_np[ci] = float(c["last_value"])
            off = end
        with torch.cuda.stream(self.h2d_stream):
            s["gpu_raw"][:n].copy_(s["pin_raw"][:n], non_blocking=True)
            s["gpu_act"][:n].copy_(s["pin_act"][:n], non_blocking=True)
            s["gpu_logp"][:n].copy_(s["pin_logp"][:n], non_blocking=True)
            s["gpu_rew"][:n].copy_(s["pin_rew"][:n], non_blocking=True)
            s["gpu_val"][:n].copy_(s["pin_val"][:n], non_blocking=True)
            s["gpu_term"][:n].copy_(s["pin_term"][:n], non_blocking=True)
            s["gpu_trunc"][:n].copy_(s["pin_trunc"][:n], non_blocking=True)
            s["gpu_tval"][:n].copy_(s["pin_tval"][:n], non_blocking=True)
            s["gpu_lval"][:c_cnt].copy_(s["pin_lval"][:c_cnt], non_blocking=True)
            s["ev_h2d"].record(self.h2d_stream)
        torch.cuda.current_stream(self.dev).wait_event(s["ev_h2d"])
        return s

    def upload_flat(self, batch: dict, n: int, c_cnt: int) -> dict:
        """Upload contiguous pinned host tensors or numpy arrays from a vecenv batch."""
        import torch
        idx = self.slot_idx
        self.slot_idx ^= 1
        s = self._ensure_slot(idx, n, c_cnt)

        def _stage(key: str, pin_t: torch.Tensor, pin_np: np.ndarray, sz: int):
            src = batch[key]
            if torch.is_tensor(src) and src.is_pinned():
                return src.reshape((-1, self.n_obs) if key == "raw" else (-1,))[:sz]
            pin_np[:sz] = np.asarray(src).reshape((-1, self.n_obs) if key == "raw" else (-1,))[:sz]
            return pin_t[:sz]

        src_raw = _stage("raw", s["pin_raw"], s["pin_raw_np"], n)
        src_act = _stage("actions", s["pin_act"], s["pin_act_np"], n)
        src_lp = _stage("logp", s["pin_logp"], s["pin_logp_np"], n)
        src_rew = _stage("rewards", s["pin_rew"], s["pin_rew_np"], n)
        src_val = _stage("values", s["pin_val"], s["pin_val_np"], n)
        src_term = _stage("terminated", s["pin_term"], s["pin_term_np"], n)
        src_trunc = _stage("truncated", s["pin_trunc"], s["pin_trunc_np"], n)
        src_tval = _stage("trunc_values", s["pin_tval"], s["pin_tval_np"], n)
        lv_key = "last_values" if "last_values" in batch else "last_value"
        src_lv = _stage(lv_key, s["pin_lval"], s["pin_lval_np"], c_cnt)
        with torch.cuda.stream(self.h2d_stream):
            s["gpu_raw"][:n].copy_(src_raw, non_blocking=True)
            s["gpu_act"][:n].copy_(src_act, non_blocking=True)
            s["gpu_logp"][:n].copy_(src_lp, non_blocking=True)
            s["gpu_rew"][:n].copy_(src_rew, non_blocking=True)
            s["gpu_val"][:n].copy_(src_val, non_blocking=True)
            s["gpu_term"][:n].copy_(src_term, non_blocking=True)
            s["gpu_trunc"][:n].copy_(src_trunc, non_blocking=True)
            s["gpu_tval"][:n].copy_(src_tval, non_blocking=True)
            s["gpu_lval"][:c_cnt].copy_(src_lv, non_blocking=True)
            s["ev_h2d"].record(self.h2d_stream)
        torch.cuda.current_stream(self.dev).wait_event(s["ev_h2d"])
        return s

    def mark_done(self, s: dict) -> None:
        import torch
        if s["ev_done"] is None:
            s["ev_done"] = torch.cuda.Event()
        s["ev_done"].record(torch.cuda.current_stream(self.dev))


def subsample_demo(demo: dict, rms_sd: dict, rms_gpu, sample_n: int = 16384, gen=None, dev=None) -> dict:
    """Subsample up to `sample_n` demo rows BEFORE normalize_tensor to avoid 288k-row normalization."""
    import torch
    from ballrain.train.ppo import normalize, normalize_tensor
    if "raw_t" in demo:
        raw_t, act_t = demo["raw_t"], demo["act_t"]
        if len(act_t) > sample_n:
            idx = torch.randint(0, len(act_t), (sample_n,), generator=gen, device=dev or raw_t.device)
            raw_t = raw_t.index_select(0, idx)
            act_t = act_t.index_select(0, idx)
        return {"demo_obs": normalize_tensor(raw_t, rms_sd, stats=rms_gpu), "demo_act": act_t}
    return {"demo_obs": normalize(demo["raw"], rms_sd), "demo_act": demo["act"]}


class TeacherEvaluator:
    """Frozen teacher inference with CUDAGraph capture and sync-free GPU routing."""

    def __init__(self, teacher: dict, teacher_needs_tas_cam: bool, teacher_camera: str,
                 cam_view, cam_view_tensor, n_obs: int, n_act: int, dev):
        self.teacher = teacher
        self.needs_tas_cam = bool(teacher_needs_tas_cam)
        self.camera = teacher_camera
        self.cam_view = cam_view
        self.cam_view_tensor = cam_view_tensor
        self.n_obs = int(n_obs)
        self.n_act = int(n_act)
        self.dev = dev
        self._graphs: dict = {}

    def _run_gpu_eager(self, raw_t):
        import torch
        from ballrain.train.ppo import normalize_tensor
        t = self.teacher
        extras = t.get("extra") or ()
        s_col = raw_t[:, t["col"]]
        mask_t = s_col >= t["lo"]
        if t.get("hi") is not None:
            mask_t = mask_t & (s_col <= t["hi"])
        owner_t = torch.where(mask_t, 0, -1)
        has_weights = any(e.get("weight", 1.0) != 1.0 for e in extras)
        w_t = torch.ones((raw_t.shape[0],), dtype=torch.float32, device=self.dev) if has_weights else None
        for k, e in enumerate(extras, start=1):
            m = (s_col >= e["lo"]) & (s_col <= e["hi"])
            if has_weights:
                w_t = torch.where(m, float(e.get("weight", 1.0)), w_t)
            owner_t = torch.where(m, k, owner_t)
            mask_t = mask_t | m

        raw_tas_t = self.cam_view_tensor(raw_t) if self.needs_tas_cam else raw_t
        with torch.no_grad():
            r0_t = raw_tas_t if self.camera == "tas" else raw_t
            x0 = normalize_tensor(r0_t[:, :t["n_obs"]], t["rms"], stats=t.get("rms_gpu"))
            lt0 = torch.log_softmax(t["model"].actor_logits(x0), -1)
            lt_t = torch.where((owner_t == 0).unsqueeze(-1), lt0, 0.0)
            for k, e in enumerate(extras, start=1):
                re_t = raw_tas_t if e.get("camera", "tas") == "tas" else raw_t
                xe = normalize_tensor(re_t[:, :e["n_obs"]], e["rms"], stats=e.get("rms_gpu"))
                ltk = torch.log_softmax(e["model"].actor_logits(xe), -1)
                lt_t = torch.where((owner_t == k).unsqueeze(-1), ltk, lt_t)
        return lt_t, mask_t, w_t

    def eval_gpu(self, raw_t, use_cuda_graph: bool = True):
        import torch
        n_rows = int(raw_t.shape[0])
        if not use_cuda_graph or self.dev.type != "cuda" or not raw_t.is_cuda:
            return self._run_gpu_eager(raw_t)
        entry = self._graphs.get(n_rows)
        if entry is None:
            buf_raw = torch.empty((n_rows, self.n_obs), dtype=torch.float32, device=self.dev)
            buf_raw.copy_(raw_t)
            has_weights = any(e.get("weight", 1.0) != 1.0 for e in (self.teacher.get("extra") or ()))
            out_lt = torch.empty((n_rows, self.n_act), dtype=torch.float32, device=self.dev)
            out_mask = torch.empty((n_rows,), dtype=torch.bool, device=self.dev)
            out_w = torch.empty((n_rows,), dtype=torch.float32, device=self.dev) if has_weights else None
            s = torch.cuda.Stream(device=self.dev)
            s.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(s):
                for _ in range(3):
                    lt, mask, w = self._run_gpu_eager(buf_raw)
                    out_lt.copy_(lt)
                    out_mask.copy_(mask)
                    if out_w is not None:
                        out_w.copy_(w)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    lt, mask, w = self._run_gpu_eager(buf_raw)
                    out_lt.copy_(lt)
                    out_mask.copy_(mask)
                    if out_w is not None:
                        out_w.copy_(w)
            torch.cuda.current_stream(self.dev).wait_stream(s)
            if len(self._graphs) >= 4:
                self._graphs.pop(next(iter(self._graphs)))
            entry = (g, buf_raw, out_lt, out_mask, out_w)
            self._graphs[n_rows] = entry
        else:
            g, buf_raw, out_lt, out_mask, out_w = entry
            buf_raw.copy_(raw_t)
            g.replay()
        return out_lt, out_mask, out_w

    def eval_cpu(self, raw):
        import torch
        from ballrain.train.ppo import normalize
        t = self.teacher
        n_rows = len(raw)
        s_col = raw[:, t["col"]]
        mask = s_col >= t["lo"]
        if t.get("hi") is not None:
            mask &= s_col <= t["hi"]
        owner = np.where(mask, 0, -1).astype(np.int32)
        w = None
        extras = t.get("extra") or ()
        for k, e in enumerate(extras, start=1):
            m = (s_col >= e["lo"]) & (s_col <= e["hi"])
            if e.get("weight", 1.0) != 1.0 or w is not None:
                w = np.ones(n_rows, np.float32) if w is None else w
                w[m] = e.get("weight", 1.0)
            if m.any():
                owner[m] = k
                mask = mask | m
        raw_tas = self.cam_view(raw) if self.needs_tas_cam else raw
        lt = np.zeros((n_rows, self.n_act), dtype=np.float32)
        with torch.no_grad():
            idx0 = np.flatnonzero(owner == 0)
            if idx0.size:
                r0 = raw_tas if self.camera == "tas" else raw
                x0 = torch.as_tensor(normalize(r0[idx0, :t["n_obs"]], t["rms"]), device=self.dev)
                lt[idx0] = torch.log_softmax(t["model"].actor_logits(x0), -1).cpu().numpy()
            for k, e in enumerate(extras, start=1):
                idxk = np.flatnonzero(owner == k)
                if idxk.size:
                    re_ = raw_tas if e.get("camera", "tas") == "tas" else raw
                    xe = torch.as_tensor(normalize(re_[idxk, :e["n_obs"]], e["rms"]), device=self.dev)
                    lt[idxk] = torch.log_softmax(e["model"].actor_logits(xe), -1).cpu().numpy()
        return lt, mask, w


def parse(argv=None):
    return build_parser().parse_args(argv)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--level", type=int)
    p.add_argument("--record", default="", help="TAS start record (tas-v1 dataset; default: RECORDS[level])")
    p.add_argument("--rehearse-behind-frontier", action="store_true",
                   help="rehearsal starts only from the part of each range at or after the curriculum frontier "
                        "(EnvConfig.rehearse_behind_frontier): a section is rehearsed once the frontier has passed it")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", help="checkpoint to initialise model / obs stats from (new run)")
    p.add_argument("--init-full", action="store_true",
                   help="with --init-from: also take the optimiser, curriculum state and counters (continue a run elsewhere)")
    p.add_argument("--fake", action="store_true", help="FakeLauncher (no game), for smoke tests")
    p.add_argument("--backend", choices=("retail", "headless"), default="retail",
                   help="retail: Player.exe copies train-NN; headless: the approximate engine (ballrain.headless), instances hl-NN")
    p.add_argument("--hl-bin", default=None, help="headless: SimTool binary (default $BALLRAIN_HL_BIN)")
    p.add_argument("--hl-root", default=None, help="headless: Ballance game folder (default $BALLRAIN_HL_ROOT)")
    p.add_argument("--hl-socket", default=None, help="headless: unix | tcp (default $BALLRAIN_HL_SOCKET)")
    p.add_argument("--hl-ball-order", default=None,
                   help="headless: ball-ball contact order (ckid | reverse | perm:<seed> | table:... | retail[:<seed>])")
    p.add_argument("--split-k", type=float, default=0.0, help="split bonus scale (0 = off; WorkerSpec.split_k)")
    p.add_argument("--split-min-ref-s", type=float, default=5.0)
    p.add_argument("--split-extra", default="", help="JSON [[lo_frame, hi_frame, seconds], ...] (WorkerSpec.split_extra)")
    p.add_argument("--slow-fail", default="",
                   help='JSON {"lag_s": X, "penalty": P, "min_ref_s": M} (WorkerSpec.slow_fail): a split that lost more than X s '
                        'against the start record (from the hand-over or previous checkpoint) ends the life as a failure '
                        '(default reward: the death penalty; end "slow_fail", column r_slow_fail). Empty: off')
    p.add_argument("--exclude-starts", default="", help="record frame ranges lo-hi never used as starts")
    p.add_argument("--branch-update", action="store_true", help="explicitly replace the checkpoint branch pin")
    p.add_argument("--branch-dir", help="paired ball-type diversion assets (main line unchanged)")
    p.add_argument("--path-dir", default=None, help="directory of the reference line assets (FeatureConfig.path_dir)")
    p.add_argument("--gates", default="", help="JSON sub-goal gates (ballrain.train.worker.WorkerSpec.gates)")
    p.add_argument("--zones", default="",
                   help='JSON penalty zones {name: {"box": [xmin, xmax, zmin, zmax], "y_below": y, "penalty": p, '
                        '"wall_push": true}} (WorkerSpec.zones: one-off penalty per entry, the life goes on; '
                        '"wall_push": the wall push applies inside this zone)')
    p.add_argument("--wall-push-rate", type=float, default=0.0,
                   help="penalty per game second while pushing into an unclimbable wall (WorkerSpec.wall_push_rate; 0 = off); "
                        'only inside zones with "wall_push": true unless --wall-push-everywhere')
    p.add_argument("--wall-push-everywhere", action="store_true",
                   help="wall push on the whole route (the behaviour before zone-limited wall push)")
    p.add_argument("--zone-stall-exempt", action="store_true",
                   help="a life that entered a penalty zone pays no stall penalty when it ends by stall (WorkerSpec.zone_stall_exempt)")
    p.add_argument("--wall-min-rise", type=float, default=2.0, help="wall height above the ball's lowest point that counts as unclimbable")
    p.add_argument("--wall-max-progress", type=float, default=2.0, help="wall push: only below this route progress (units / s)")
    p.add_argument("--route-probes", default="", help='JSON {name: [xmin, xmax, zmin, zmax]}: per-route visit / death stats')
    p.add_argument("--remote-listen", default=None,
                   help="HOST:PORT: accept remote rollout workers (scripts/remote_worker_m2.py, ballrain.train.remote)")
    p.add_argument("--remote-key", default=None, help="shared secret (default $BALLRAIN_REMOTE_KEY)")
    p.add_argument("--remote-backend", default="retail", help="backend of the remote workers' env")
    p.add_argument("--max-stale-remote", type=int, default=2, help="max_stale for remote chunks")
    p.add_argument("--pool-ingest", action="store_true",
                   help="train on volunteer-pool chunks (host 'pool' on the remote hub: ballrain.pool.learner_link); "
                        "off by default: pool chunks are dropped and counted (pool_refused)")
    p.add_argument("--pool-max-lag", type=int, default=300,
                   help="drop pool chunks whose policy is more than this many updates old (pool_dropped)")
    p.add_argument("--pool-correction", choices=("vtrace", "none"), default="vtrace",
                   help="vtrace: V-trace targets / advantages with the current critic and PPO clipping around the "
                        "current policy (ppo.vtrace); none: like a remote chunk (GAE on the behaviour values, ratio to "
                        "the behaviour policy; for comparison runs)")
    p.add_argument("--pool-rho-bar", type=float, default=1.0, help="V-trace importance-weight truncation (rho bar)")
    p.add_argument("--pool-c-bar", type=float, default=1.0, help="V-trace trace truncation (c bar)")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--copy-offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=float, default=200e6)
    p.add_argument("--batch-steps", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--max-stale", type=int, default=1, help="drop chunks collected more than this many updates ago")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--hidden", default="256,256")
    p.add_argument("--actor-heads", choices=("single", "ball_type"), default=None,
                   help="actor routing (default: checkpoint layout on resume, otherwise single)")
    p.add_argument("--activation", default="tanh", help="hidden activation: tanh, relu, silu, leaky_relu")
    p.add_argument("--layer-norm", action="store_true",
                   help="insert LayerNorm before hidden activations in ActorCritic (new networks / re-distill)")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="AdamW decoupled weight decay on Linear weights only (0 = legacy Adam)")
    p.add_argument("--health-every", type=int, default=50,
                   help="log actor health metrics (dead_relu/sat99, w_norm, logit_l2, margin_med) to TensorBoard every N updates (0 = off)")
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--action-repeat", type=int, default=4)
    p.add_argument("--fps", type=float, default=None,
                   help="game frames per second the env injects (delta_ms = f32(1000 / fps)); default: the resumed or "
                        "--init-from checkpoint's, else 132. 264 = the HS01 TAS's own rate (its keys reproduce the record "
                        "at action_repeat 2 there, not at 132 fps)")
    p.add_argument("--hs-block", action="store_true", help="keep the HS feature block (off for SR)")
    p.add_argument("--value-warmup", type=int, default=0,
                   help="the first N updates of this process train the value head only (the policy is frozen): after a reward change, e.g. --init-from an SR policy for HS")
    p.add_argument("--pickups", action="store_true",
                   help="the pickup block (FeatureConfig.pickups: nearest score / life balls still present in the sector, "
                        "after every other entry; a checkpoint without it is grown with zero input weights)")
    p.add_argument("--spin", action="store_true",
                   help="the spin block (FeatureConfig.spin: the ball's angular velocity rotated from its body frame to "
                        "the directional features' frame, 3 entries, after every other entry; a checkpoint without it "
                        "is grown with zero input weights). Sticky like --pickups")
    p.add_argument("--orient", action="store_true",
                   help="the orientation block (FeatureConfig.orient: the ball's body x and y axes in the directional "
                        "features' frame, 6 entries, after every other entry; a checkpoint without it is grown with zero "
                        "input weights). Sticky like --spin")
    p.add_argument("--pressure", action="store_true",
                   help="the contact-pressure block (FeatureConfig.pressure: the friction contacts' normal force and "
                        "normal from the engine, 19 entries, after every other entry; a checkpoint without it is grown "
                        "with zero input weights). Needs a headless build that sends the FRCP section; sticky like --spin")
    p.add_argument("--no-score-counters", action="store_true",
                   help="omit lives, points, and sr_s from the counters observation block (FeatureConfig.score_counters=False); "
                        "sticky on resume, and prunes a 349-dim checkpoint/teacher/demo to 346 dims")
    p.add_argument("--pickups-success", action="store_true",
                   help="for the failure-weighted starts a finish that left a score / life ball behind is a failure")
    p.add_argument("--auto-collect", action="store_true",
                   help="the harness collects small score balls (Esc, wait, Esc) after any step that leaves some following (EnvConfig.auto_collect); with --reward pickup_weight for HS training without an Esc action")
    p.add_argument("--far-waypoints", default="", help="f6: line points this far ahead in arc units, e.g. 20,30,45")
    p.add_argument("--ref-speed-at", default="", help="f6: reference speed at these arc offsets, e.g. 0,15,30")
    p.add_argument("--reach-mechanisms", action="store_true",
                   help="opt into retail mechanism layers for f7; Python workers only, requires --reach")
    p.add_argument("--reach", action="store_true",
                   help="f7: append the fastreach reach block (FeatureConfig.reach, ballrain.reach_features; 59 entries) "
                        "after every other observation entry; a checkpoint without it is grown with zero input weights "
                        "(--resume / --init-from). Sticky: a run resumed from a reach checkpoint keeps it. Needs numba")
    p.add_argument("--contacts", action="store_true",
                   help="f8: append the contact / rail blocks (FeatureConfig(version='f8'): top-4 merged contacts, "
                        "aggregates, left / right rails; 49 entries) after the reach block; an f7 checkpoint is grown "
                        "with zero input weights (--resume / --init-from). Sticky like --reach. Workers on older code "
                        "cannot unpickle the f8 template and refuse it")
    p.add_argument("--world-actions", action="store_true",
                   help="world-frame directional features (FeatureConfig camera=world) and world-direction actions")
    p.add_argument("--own-camera", action="store_true",
                   help="the agent's own (spawn) camera in the camera inputs on every life, TAS hand-overs included "
                        "(ballrain.own_camera; on stays on across resumes). Frozen teachers read the TAS camera at the "
                        "row's route s (--teacher-camera, per extra teacher its \"camera\" key: \"tas\" or \"own\"); an "
                        "explicit anchor teacher reads, per family, the TAS camera at the family's first start frame "
                        "(what it saw when the family was mastered); demo rows get the own camera")
    p.add_argument("--collect-hold-arrows", action="store_true",
                   help="auto-collect macro keeps the held arrows on the simulated frames of its Esc actions "
                        "(EnvConfig.collect_hold_arrows: no push lost at a collect; on stays on across resumes)")
    p.add_argument("--collect-at", choices=("each", "tas-pauses"), default=None,
                   help="where the auto-collect macro may run: each = whenever small balls follow (as before); tas-pauses = "
                        "once per sector at the start record's own pauses (EnvConfig.collect_points, "
                        "ballrain.collect_points; the L1 TAS pauses once before each checkpoint). Not given: the resumed "
                        "checkpoint's choice, else each")
    p.add_argument("--collect-invisible", action="store_true",
                   help="the collect pause leaves no trace for the agent: the points input and the pickup reward count "
                        "the small balls following as collected from the moment they appear (EnvConfig.collect_invisible, "
                        "RewardConfig.pending_followers_as_points); on stays on across resumes")
    p.add_argument("--teacher-camera", choices=("tas", "own"), default="tas",
                   help="with --own-camera: the camera the --teacher reads (tas: the TAS camera at the row's route s, for "
                        "teachers trained on hand-overs after a TAS camera turn; own: the rows as they are)")
    p.add_argument("--reward", default="{}", help="RewardConfig overrides as JSON")
    p.add_argument("--no-respawn", action="store_true",
                   help="end the game process at BallOff (EnvConfig.per_life=False): no respawn lives at the checkpoint")
    p.add_argument("--cap-mult", type=float, default=2.5)
    p.add_argument("--stall-s", type=float, default=10.0)
    p.add_argument("--stall-terminal", action="store_true",
                   help="a stall is a terminal failure (death penalty + sector refund) instead of a bootstrapped truncation")
    p.add_argument("--stall-speed", type=float, default=None,
                   help="the stall clock pauses while the ball is faster than this (units/s): run-ups are not cut")
    p.add_argument("--stall-max-s", type=float, default=15.0, help="with --stall-speed: max time without new arc progress")
    p.add_argument("--rest-starts", default="", help="at-rest or moving branch starts: lo-hi record frame ranges, e.g. 11760-11900,13450-13650; "
                   "lo-hi@branch:<id>:s uses a measured branch drive (lo-hi@branch:s for legacy); lo-hi@x:z:jitter drives the ball to a target in [x +- jitter] x [z +- jitter] before braking "
                   "(lo-hi@x:z:jitter:max_frames: that entry's drive limit; the hand-over may be an excluded frame)")
    p.add_argument("--counter-rand", default="",
                   help='counter randomisation on TAS / at-rest starts (WorkerSpec.counter_rand), JSON, e.g. '
                   '{"lives": {"values": [0.0, 0.1, 0.2, 0.3], "p": [0.2, 0.2, 0.2, 0.4]}, "sr_s": [0, 0.3], '
                   '"points": [-0.05, 0.45]}')
    p.add_argument("--respawn-level-starts", action="store_true",
                   help="play every respawn of a process started from level load (WorkerSpec.respawn_level_starts)")
    p.add_argument("--p-rest", type=float, default=0.0, help="probability of an at-rest start for a new process")
    p.add_argument("--rehearse-starts", default="", help="rehearsal start ranges lo-hi (record frames), e.g. 4900-5075")
    p.add_argument("--p-rehearse", type=float, default=0.0, help="probability of a rehearsal start for a new process")
    p.add_argument("--rehearse-always", default="",
                   help="rehearsal ranges lo-hi that --rehearse-behind-frontier never clips (EnvConfig.rehearse_always): "
                        "drawn like --rehearse-starts entries, also behind the frontier")
    p.add_argument("--stall-extra", type=float, default=0.0, help="with --stall-terminal: extra penalty on top of a death's")
    p.add_argument("--stall-compensate", action="store_true",
                   help="with --stall-terminal: divide the stall penalty by gamma ** window steps (never cheaper than dying now)")
    p.add_argument("--respawn-stall-s", type=float, default=None, help="stall limit of respawn lives (default --stall-s)")
    p.add_argument("--p-early-respawn", type=float, default=1.0,
                   help="probability of playing a respawn life whose sector the record enters before the frontier; "
                        "otherwise the process ends and a new curriculum start follows (WorkerSpec.p_early_respawn; "
                        "1.0 = always, the old behaviour)")
    p.add_argument("--success", choices=("cp", "finish"), default="cp")
    p.add_argument("--finish-gate", type=float, default=0.0,
                   help="the frontier also needs this LevelFinish rate over the band episodes (with --success cp)")
    p.add_argument("--set-frontier", type=int, default=None, help="move the curriculum frontier to this frame (resume)")
    p.add_argument("--cu-weighted", type=float, default=0.0,
                   help="fraction of the starts drawn by failure-weighted bins (ReverseCurriculum weighted)")
    p.add_argument("--cu-bin-floor", type=float, default=0.05)
    p.add_argument("--cu-bin-frames", type=int, default=2000)
    p.add_argument("--start-back", type=int, default=1500)
    p.add_argument("--cu-step", type=int, default=1000)
    p.add_argument("--cu-band", type=int, default=1500)
    p.add_argument("--cu-recent", type=float, default=0.7)
    p.add_argument("--advance-at", type=float, default=0.6)
    p.add_argument("--min-episodes", type=int, default=40)
    p.add_argument("--p-level-start", type=float, default=0.3, help="k = 0 probability once the frontier is at the start")
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--ckpt-keep-every", type=int, default=250,
                   help="besides the newest 5, keep the checkpoints of updates divisible by this (rollback targets)")
    p.add_argument("--auto-rollback", default="",
                   help="JSON ballrain.train.guard.ReachGuard fields, e.g. {\"lo\": 4100, \"hi\": 4299, \"bin\": 100, "
                        "\"min_n\": 20, \"low\": 0.5, \"good\": 0.7}: reload the newest good bin's checkpoint when the "
                        "TAS starts in [lo, hi] reach the next checkpoint at < low in consecutive bins of policy versions")
    p.add_argument("--frontier-floor", type=int, default=0,
                   help="the curriculum frontier never moves below this TAS frame (0 = no floor)")
    p.add_argument("--perturb-starts", default="",
                   help='JSON {"frames": [lo, hi], "steps": [a, b], "p": p}: a TAS start handed over at a record frame in '
                        "[lo, hi] is, with probability p, followed by a + random(b - a) uniformly random actions before the "
                        "policy takes over (real engine states beside the TAS line; WorkerSpec.perturb_starts). Off when empty")
    p.add_argument("--window-death", default="",
                   help='JSON {"s": [lo, hi], "fee": F, "ema": a}: a BallOff with route s in [lo, hi) costs only the fee F '
                        "(no death / refund / lost-life terms) and ends as a truncation bootstrapped with a survivor's "
                        "value at that point of the route, a per-worker running mean per route bin "
                        "(WorkerSpec.window_death; episodes.csv column window_death). Off when empty")
    p.add_argument("--rail-gate", default="",
                   help='JSON {"s": route arc length, "below": TAS frame}: truncate (bootstrapped, end gate_truncate) a 灏忚妭-1 '
                        'life not started at or after "below" once it reaches route s (WorkerSpec.rail_gate)')
    p.add_argument("--demo", default="",
                   help="demonstration set (scripts/build_demo.py: states of a TAS record with its actions): the PPO loss "
                        "gets + coef x cross-entropy of the policy against the demonstrated actions (imitation beside RL)")
    p.add_argument("--demo-coef", type=float, default=0.0, help="weight of the imitation term at the start of the process")
    p.add_argument("--demo-coef-floor", type=float, default=0.0, help="weight after --demo-decay-updates")
    p.add_argument("--demo-decay-updates", type=int, default=0,
                   help="linear decay of the imitation weight to the floor over this many updates of the process (0 = constant)")
    p.add_argument("--profile-sample", type=float, default=0.0,
                   help="sample every thread's Python stack every 10 ms for this many seconds after the start and write "
                        "the counts to <run>/profile.json (ballrain.train.stack_sampler; 0 = off)")
    p.add_argument("--sil-coef", type=float, default=0.0,
                   help="self-imitation (ballrain.train.sil): the PPO loss gets + coef x the policy's own better-than-"
                        "expected actions (batch rows with advantage above --sil-adv-min std, kept while their return "
                        "still beats the value head), weighted by clamp((R - V) / adv_std, 0, --sil-wmax); 0 = off")
    p.add_argument("--sil-capacity", type=int, default=65536)
    p.add_argument("--sil-adv-min", type=float, default=2.0, help="advantage (batch std) a row needs to enter the buffer")
    p.add_argument("--sil-keep-min", type=float, default=0.1, help="(R - V) / adv_std a buffer row needs to stay")
    p.add_argument("--sil-confirm", choices=("checkpoint", "horizon", "fast-clean-birth"), default="checkpoint",
                   help="when a candidate row enters the buffer: its life reaches the next checkpoint (or finishes the "
                        "level) / its life goes on --sil-horizon-s without ending / the entire birth run finishes "
                        "with 0 missed pickups and sr_ms <= --sil-finish-max-ms; a life that fails criteria drops it")
    p.add_argument("--sil-horizon-s", type=float, default=8.0,
                   help="a candidate row enters the buffer only after its life went on this many game seconds without "
                        "ending (or finished the level within them); a death, stall or cut-off first drops it")
    p.add_argument("--sil-finish-max-ms", type=float, default=None,
                   help="maximum sr_ms_end for --sil-confirm fast-clean-birth (required > 0 in that mode)")
    p.add_argument("--sil-lives-min", type=int, default=None,
                   help="minimum lives_end required when --sil-confirm fast-clean-birth confirms a life")
    p.add_argument("--sil-score", choices=("adv", "finish-speed", "sector-speed"), default="adv",
                   help="adv = filter/weight by GAE advantage; finish-speed = admit full fast clean birth runs "
                        "weighted by (finish_max_ms - sr_ms) / --sil-speed-scale-ms; "
                        "sector-speed = admit clean birth runs scored independently per sector by --sil-sector-max-s")
    p.add_argument("--sil-sector-max-s", default="",
                   help='JSON map {sector_id: max_seconds} for --sil-score sector-speed')
    p.add_argument("--sil-speed-scale-ms", type=float, default=500.0,
                   help="ms denominator for --sil-score finish-speed weights")
    p.add_argument("--sil-batch", type=int, default=256)
    p.add_argument("--sil-vcoef", type=float, default=0.01)
    p.add_argument("--sil-wmax", type=float, default=5.0)
    p.add_argument("--teacher", default="", help="checkpoint of a frozen teacher policy: the PPO loss gets + coef x "
                   "KL(teacher || policy) on batch states whose route s (path_progress x line length) is >= --teacher-s-min")
    p.add_argument("--teacher-allow-context-append", action="store_true",
                   help="allow byte-preserving moving metadata additions or an unchanged teacher beyond an appended ordinary-only branch span")
    p.add_argument("--teacher-coef", type=float, default=0.1)
    p.add_argument("--teacher-coef-floor", type=float, default=None,
                   help="decay the coefficient linearly to this floor over --teacher-decay-updates (default: constant)")
    p.add_argument("--teacher-decay-updates", type=int, default=0)
    p.add_argument("--teacher-s-min", type=float, default=331.4,
                   help="route arc length from which the teacher term applies (L1 refpaths-alt: 331.4 = TAS frame 4460)")
    p.add_argument("--teacher-extra", default="",
                   help='JSON list [{"ckpt": PATH, "s_min": S, "s_max": S}, ...]: more --teacher policies, each on its own '
                        "route s window with the same coefficient (needs --teacher); inside a window the extra teacher's "
                        "log-probabilities replace the main one's (later entries win). An entry's optional \"weight\" "
                        "multiplies the KL coefficient on its window (default 1). Empty = unchanged")
    p.add_argument("--teacher-s-max", type=float, default=None,
                   help="route arc length up to which the teacher term applies (default: no upper bound, unchanged)")
    p.add_argument("--anchor-mastered", action="store_true",
                   help="mastered-state anchor (ballrain.train.anchor): + coef x KL(teacher || policy) on the batch rows of "
                        "lives that started in a start family (--rest-starts entry, rehearsal range, curriculum band, respawn "
                        "sector) whose rolling success (the learner's: next checkpoint, or finish with --success finish) "
                        "is >= --anchor-threshold; a mean over families of the mean KL within each. Off: unchanged")
    p.add_argument("--anchor-teacher", default="",
                   help="with --anchor-mastered: one explicit teacher checkpoint for every family (the --teacher layout "
                        "rules); default: per family the snapshot of the policy that mastered it")
    p.add_argument("--anchor-coef", type=float, default=0.1,
                   help="coefficient of the anchor term (a mean over families: each family's pull is coef / families "
                        "present, not comparable to --teacher-coef, a mean over rows)")
    p.add_argument("--anchor-window", type=int, default=40, help="lives per family in the rolling success")
    p.add_argument("--anchor-min-lives", type=int, default=40, help="lives in the window before a family can be mastered")
    p.add_argument("--anchor-threshold", type=float, default=0.9, help="rolling success at which a family is mastered")
    p.add_argument("--anchor-grace", type=int, default=80,
                   help="lives in a row below the threshold before a mastered family is released (hysteresis)")
    p.add_argument("--anchor-drop-scale", type=float, default=0.0,
                   help="family weight 1 + this x (peak rate - current rate)+: a slipping family is pulled harder (0 = equal)")
    p.add_argument("--anchor-families", default="rest,rehearse,band,respawn,level",
                   help="start family kinds that can be anchored (ballrain.train.anchor.KINDS)")
    p.add_argument("--anchor-band-frames", type=int, default=0,
                   help="record frames per curriculum band family (0 = --cu-bin-frames)")
    p.add_argument("--anchor-min-rows", type=int, default=16,
                   help="a family with fewer rows in the batch gets rows / this of a full share")
    p.add_argument("--anchor-max-teachers", type=int, default=8, help="policy snapshots kept (automatic teachers)")
    p.add_argument("--anchor-rows", choices=("life", "first-cp"), default="life",
                   help="rows of a life in a mastered family that are anchored: life = all of them (also after it reached "
                        "later checkpoints); first-cp = only those before it reached its next checkpoint (the stretch "
                        "its success measures; with --success finish both are the whole life)")
    p.add_argument("--anchor-only", default="",
                   help="comma-separated family keys (e.g. rehearse:4000-4450): only these families are anchored when "
                        "mastered; the others are still counted (anchor.csv) but never pulled. Empty: every family")
    p.add_argument("--anchor-max-s", default="",
                   help='per-family row cutoff, e.g. "rehearse:936-1000=300,rehearse:2000-3500=300": rows of that family '
                        "whose route s (path_progress x line length) is above the value are not anchored (weight 0), so a "
                        "family protects only the stretch before it. Empty: every row (unchanged)")
    p.add_argument("--anchor-ratchet", action="store_true",
                   help="automatic teachers: a family whose last --anchor-window lives were all played by policies newer "
                        "than its snapshot, at >= the rate it had then, moves to a newer snapshot (follows improvements)")
    p.add_argument("--watch-s", default="",
                   help="LO,HI: also log the behaviour policy's entropy on batch states whose route position (feature "
                        "path_progress x line length) is in [LO, HI] (u_watch_entropy, u_watch_n; L1 r6: 300,400, the exit)")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--prune", default="finish")
    p.add_argument("--trace-sample", type=float, default=0.0,
                   help="fraction of game processes traced and kept for export spot-checks (scripts/sim2real_m2.py)")
    p.add_argument("--vecenv", action="store_true",
                   help="opt-in zero-copy SHM vecenv rollout collection (ballrain.vecenv)")
    p.add_argument("--native-local", "--vecenv-hybrid", dest="native_local", action="store_true",
                   help="spawn one local NativeRolloutWorker process owning --workers C++ SHM NativeVecEnv envs + "
                        "BatchedCudaPolicy, feeding data_q alongside --remote-listen workers")
    p.add_argument("--gpusim", action="store_true",
                   help="opt-in Track B GPU-resident rollout engine (ballrain.gpusim)")
    p.add_argument("--fused-ppo", action="store_true",
                   help="opt-in custom CUDA fused MLP+PPO+Adam backend (ballrain.train.fused_ppo_cuda)")
    p.add_argument("--no-tf32", action="store_true",
                   help="disable TF32 tensor cores on CUDA")
    return p


class Logger:
    def __init__(self, run_dir: Path, resume: bool):
        from torch.utils.tensorboard import SummaryWriter
        self.dir = run_dir
        self.tb = SummaryWriter(str(run_dir / "tb"))
        self.files = {}
        self.writers = {}
        self.cols = {"episodes": EP_COLS, "runs": RUN_COLS}
        self.resume = resume
        self.log = open(run_dir / "train.log", "a", encoding="utf-8")
        self._lock = threading.RLock()

    def row(self, name: str, d: dict, cols=None):
        with self._lock:
            if name not in self.writers:
                f = self.dir / f"{name}.csv"
                cols = cols or self.cols.get(name) or list(d.keys())
                i = 1
                while f.is_file():  # an existing file with fewer columns (older trainer): continue in <name>.<i>.csv
                    with open(f, encoding="utf-8") as fh:
                        old_cols = next(csv.reader(fh), [])
                    if set(cols) <= set(old_cols):
                        cols = old_cols
                        break
                    f = self.dir / f"{name}.{i}.csv"
                    i += 1
                new = not f.is_file()
                fh = open(f, "a", newline="", encoding="utf-8")
                w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
                if new:
                    w.writeheader()
                self.files[name], self.writers[name] = fh, w
            self.writers[name].writerow(d)

    def flush(self):
        with self._lock:
            for fh in self.files.values():
                fh.flush()
            self.tb.flush()
            self.log.flush()

    def msg(self, s: str):
        line = f"{clock.stamp()} {s}"
        with self._lock:
            print(line, flush=True)
            self.log.write(line + "\n")
            self.log.flush()


def saved_args(a) -> dict:
    """vars(a) as config.json / the checkpoint store them: without the --anchor-* options while --anchor-mastered is off
    (a run that does not use the anchor writes exactly what it wrote before the option existed)."""
    d = dict(vars(a))
    if not d.get("anchor_mastered"):
        d = {k: v for k, v in d.items() if not k.startswith("anchor_")}
    return d


def checkpoint_config(env):
    ec = asdict(env)
    return {"branch_assets": ec.pop("branch_assets"), "env_config": ec}


def obs_layout(fc):
    """(n_obs, {block: slice}) of a FeatureConfig from the layout alone (no FeatureExtractor, no numba)."""
    from ballrain.features import layout_size, layout_slices
    return layout_size(fc), layout_slices(fc)


def collect_points_for(a, *, level, path_dir):
    """--collect-at tas-pauses: [[sector, route s], ...] from the start record's pauses; None for "each"."""
    if (getattr(a, "collect_at", None) or "each") != "tas-pauses":
        return None
    from ballrain import collect_points as CP
    from ballrain.curriculum import TasStarts
    from ballrain.path import ReferencePath, asset_path, resolve_path_dir
    pts = CP.points(TasStarts(start_record(a), camera_tol=None),
                    ReferencePath.load(asset_path(level, resolve_path_dir(path_dir))))
    if not pts:
        raise SystemExit("--collect-at tas-pauses: the start record has no pause after its first controllable frame")
    print(f"collect points (sector, route s): {pts}", flush=True)
    return pts


def make_env_config(a, out_root: Path, ck=None, init=None):
    """ck: the checkpoint resumed from (--resume); init: the one a new run starts from (--init-from), whose route
    branch bundle the new run keeps unless --branch-dir names one (it must match that checkpoint's pin)."""
    from ballrain.branch_assets import read_bundle, uses_entry_context, validate
    from ballrain.path import RouteError
    from ballrain.env import EnvConfig
    from ballrain.features import FeatureConfig
    from ballrain.rewards import RewardConfig
    rc = RewardConfig(mode="sr", **json.loads(a.reward))
    if getattr(a, "collect_invisible", False):
        rc.pending_followers_as_points = True
    fl = lambda x: tuple(float(v) for v in x.split(",") if v.strip()) if x else ()  # noqa: E731
    from ballrain.path import asset_path, file_sha256, portable_path_dir, resolve_path_dir
    # repo-relative, so remote workers on another machine resolve it in their own checkout, plus the asset's sha256
    # (a worker whose copy of the line differs refuses to run: ballrain.path.RouteError)
    path_dir = portable_path_dir(a.path_dir)
    asset = asset_path(a.level, resolve_path_dir(path_dir))
    if path_dir is not None and not asset.is_file():
        raise SystemExit(f"--path-dir {a.path_dir}: no reference line {asset}")
    main_sha = file_sha256(asset) if asset.is_file() else None
    saved = (ck or {}).get("branch_assets")
    old = (ck or {}).get("env_config", {}).get("features", {})
    if saved is None and (old.get("branch_sha256") or (old.get("branch_dir") and not a.branch_dir)):
        raise RouteError("checkpoint lacks branch assets (legacy runs require explicit --branch-dir)")
    bundle = read_bundle(a.level, a.branch_dir) if a.branch_dir else saved
    if ck is None and init is not None and init.get("branch_assets") is not None and not a.branch_dir:
        # --init-from a branch run: the new run follows the same bundle (before, it silently dropped the branch)
        bundle = init["branch_assets"]
        want = ((init.get("env_config") or {}).get("features") or {}).get("branch_sha256")
        if validate(bundle, a.level, main_sha) != want:
            raise RouteError("--init-from checkpoint: its branch assets do not match its own pin")
    pin = validate(bundle, a.level, main_sha) if bundle is not None else None
    if getattr(a, "pool_ingest", False) and uses_entry_context(bundle):
        raise RouteError("contextual branch entrances are Python-only; disable --pool-ingest")
    update = getattr(a, "branch_update", False)
    if update and (not a.branch_dir or saved is None):
        raise RouteError("--branch-update needs --branch-dir and an existing checkpoint bundle")
    if saved is not None and (old.get("branch_sha256") != pin or bundle != saved):
        if not update or validate(saved, a.level, main_sha) != old.get("branch_sha256"):
            raise RouteError("branch assets differ from checkpoint pin")
        print(f"branch-update: {old['branch_sha256']} -> {pin}", flush=True)
    from ballrain.features import CONTACT_FEATURE_VERSION, FEATURE_VERSION
    fc = FeatureConfig(hs_block=a.hs_block, camera="world" if a.world_actions else "orient_ref",
                       far_waypoints=fl(a.far_waypoints), ref_speed_at=fl(a.ref_speed_at), path_dir=path_dir,
                       branch_sha256=pin, path_sha256=main_sha, reach=bool(getattr(a, "reach", False)),
                       version=CONTACT_FEATURE_VERSION if getattr(a, "contacts", False) else FEATURE_VERSION,
                       pickups=bool(getattr(a, "pickups", False)), spin=bool(getattr(a, "spin", False)), orient=bool(getattr(a, "orient", False)),
                       pressure=bool(getattr(a, "pressure", False)),
                       score_counters=not bool(getattr(a, "no_score_counters", False)))
    from ballrain.reach_features import is_mechanism_version, reach_version
    old_reach = old.get("reach_version")
    saved_mechanisms = is_mechanism_version(old_reach)
    if getattr(a, "reach_mechanisms", False) or saved_mechanisms:
        if not fc.reach:
            raise RouteError("--reach-mechanisms requires --reach")
        if getattr(a, "pool_ingest", False):
            raise RouteError("reach mechanisms require Python workers; disable --pool-ingest")
        if not 1 <= a.level <= 13:
            raise RouteError("no retail reach mechanism asset for this level")
        fc.reach_version = reach_version(mechanisms=True)
        if saved_mechanisms and old_reach != fc.reach_version:
            raise RouteError("reach mechanism assets/code differ from the checkpoint pin")
    cu = {"start_back": a.start_back, "step": a.cu_step, "band": a.cu_band, "recent": a.cu_recent,
          "advance_at": a.advance_at, "min_episodes": a.min_episodes, "p_level_start": a.p_level_start}
    hl = None
    if a.backend == "headless" or getattr(a, "native_local", False) or getattr(a, "vecenv", False):
        hl = {k: v for k, v in (("binary", a.hl_bin), ("root", a.hl_root), ("socket", a.hl_socket),
                                ("ball_order", a.hl_ball_order)) if v} or None
    rest_starts = parse_rest_starts(a.rest_starts)
    if getattr(a, "pool_ingest", False) and any(len(e) == 3 and isinstance(e[2], dict) and e[2].get("branch_move")
                                               for e in rest_starts or ()):
        raise RouteError("moving branch starts are Python-only; disable --pool-ingest")
    if getattr(a, "fps", None):
        delta_ms = float(np.float32(1000.0 / a.fps))
    else:  # keep the frame rate the checkpoint was trained at
        delta_ms = float(((ck or init or {}).get("env_config") or {}).get("delta_ms") or EnvConfig.delta_ms)
    return EnvConfig(branch_assets=bundle, level=a.level, mode="sr", action_repeat=a.action_repeat, out_root=str(out_root),
                     delta_ms=delta_ms,
                     start_record=start_record(a),
                     backend=a.backend, headless=hl,
                     curriculum=cu, features=fc, reward=rc, max_process_frames=200000, world_actions=a.world_actions,
                     own_camera=bool(getattr(a, "own_camera", False)),
                     collect_hold_arrows=bool(getattr(a, "collect_hold_arrows", False)),
                     collect_invisible=bool(getattr(a, "collect_invisible", False)),
                     collect_points=collect_points_for(a, level=a.level, path_dir=path_dir),
                     auto_collect=a.auto_collect,
                     per_life=not a.no_respawn,
                     rest_starts=rest_starts,
                     p_rest=a.p_rest,
                     rehearse_starts=[[int(v) for v in r.split("-")] for r in a.rehearse_starts.split(",") if r.strip()] or None,
                     p_rehearse=a.p_rehearse,
                     rehearse_always=[[int(v) for v in r.split("-")] for r in a.rehearse_always.split(",") if r.strip()] or None,
                     rehearse_behind_frontier=a.rehearse_behind_frontier,
                     exclude_starts=[[int(v) for v in r.split("-")] for r in a.exclude_starts.split(",") if r.strip()] or None)


def stop_copies(names, log=None):
    """Stop every Player.exe whose image is runtime/<copy>/Bin/Player.exe of the copies this run used."""
    from ballrain import instances as I
    stopped = []
    for n in names:
        c = I.get_copy(n)
        for pid in I.running_in_copy(c):
            try:
                with I.ProcessHandle(pid, c.exe) as h:
                    h.verify()
                    h.terminate()
                    h.wait(10)
                stopped.append((n, pid))
            except Exception as e:  # noqa: BLE001
                if log:
                    log(f"could not stop {n} pid {pid}: {e}")
    return stopped


def main(argv=None) -> int:
    a = parse(argv)
    if not 0.0 <= a.p_early_respawn <= 1.0:
        raise SystemExit(f"--p-early-respawn {a.p_early_respawn}: must be in [0, 1]")
    use_native_worker = bool(a.native_local or a.vecenv)
    if a.gpusim and use_native_worker:
        raise SystemExit("cannot combine --gpusim and --native-local / --vecenv")
    if use_native_worker and a.workers <= 0:
        raise SystemExit("--native-local / --vecenv requires --workers > 0")
    import torch
    from ballrain import instances
    from ballrain.curriculum import CurriculumConfig, ReverseCurriculum, TasStarts
    from ballrain.train.nonfinite import NonFiniteError, NonFiniteGuard, nonfinite_keys
    from ballrain.train.ppo import (ActorCritic, RunningMeanStd, actor_health_metrics, explained_variance, gae,
                                    gae_batch_gpu, normalize, normalize_tensor, ppo_update, rms_stats_tensors, vtrace)
    from ballrain.train.worker import WorkerSpec, worker_main

    run_dir = instances.runtime_dir() / "m2-train" / a.run
    ckpt_path = run_dir / "latest.pt"
    if run_dir.exists() and not a.resume and (run_dir / "config.json").is_file():
        raise SystemExit(f"{run_dir} exists; use --resume or another --run")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "STOP").unlink(missing_ok=True)
    if a.resume:
        if not ckpt_path.is_file():
            raise SystemExit(f"no {ckpt_path}")
        ck = torch.load(ckpt_path, weights_only=False)
        saved = ck["args"]
        for k in ("hidden", "activation", "layer_norm", "action_repeat", "hs_block", "world_actions"):  # architecture / observation: keep
            setattr(a, k, saved.get(k, getattr(a, k)))
        a.reach = bool(a.reach or saved.get("reach"))  # on stays on (the observation never shrinks); off -> on grows it
        a.contacts = bool(a.contacts or saved.get("contacts"))  # likewise for the f8 contact blocks
        a.auto_collect = bool(a.auto_collect or saved.get("auto_collect"))  # the harness keeps collecting on resume
        a.pickups = bool(a.pickups or saved.get("pickups"))  # on stays on (the observation never shrinks)
        a.spin = bool(a.spin or saved.get("spin"))  # likewise for the spin block
        a.orient = bool(a.orient or saved.get("orient"))  # and the orientation block
        a.pressure = bool(a.pressure or saved.get("pressure"))  # and the contact-pressure block
        a.own_camera = bool(a.own_camera or saved.get("own_camera"))  # the camera inputs never go back to the TAS camera
        a.collect_hold_arrows = bool(a.collect_hold_arrows or saved.get("collect_hold_arrows"))
        a.collect_invisible = bool(a.collect_invisible or saved.get("collect_invisible"))
        a.no_score_counters = bool(a.no_score_counters or saved.get("no_score_counters"))
        if a.collect_at is None:
            a.collect_at = saved.get("collect_at") or "each"  # an explicit --collect-at wins
        from ballrain.reach_features import is_mechanism_version
        a.reach_mechanisms = a.reach_mechanisms or is_mechanism_version(saved.get("reach_version"))
    else:
        ck = None
    if a.actor_heads is None:
        a.actor_heads = (ck or {}).get("args", {}).get("actor_heads", "single")
    if a.level is None:
        a.level = (ck or {}).get("env_config", {}).get("level", 1)
    if ck and ck.get("branch_assets") and a.path_dir is None:
        a.path_dir = ck["env_config"]["features"].get("path_dir")
    # --init-from: loaded once (its branch bundle carries over into the new run's config, its policy is loaded below)
    ck0 = torch.load(a.init_from, weights_only=False) if (ck is None and a.init_from) else None
    if ck0 is not None and ck0.get("branch_assets") and a.path_dir is None and not a.branch_dir:
        a.path_dir = ck0["env_config"]["features"].get("path_dir")
    (run_dir / ("config.json" if not a.resume else f"config.resume-{time.strftime('%Y%m%d-%H%M%S')}.json")).write_text(
        json.dumps(saved_args(a), indent=1), encoding="utf-8")
    log = Logger(run_dir, a.resume)
    if a.perturb_starts:  # the perturbed starts' record (WorkerSpec.perturb_starts) in episodes.csv; off: columns unchanged
        log.cols["episodes"] = EP_COLS + ["perturb_frame", "perturb_actions"]
    if a.window_death:  # the opt-in window death (WorkerSpec.window_death); off: columns unchanged
        log.cols["episodes"] = log.cols["episodes"] + ["window_death"]
    if json.loads(a.reward).get("lane_weight"):  # the opt-in lane term (RewardConfig.lane_weight); off: columns unchanged
        log.cols["episodes"] = log.cols["episodes"] + ["r_lane"]
    if a.slow_fail:  # the opt-in slow-split failure (WorkerSpec.slow_fail); off: columns unchanged
        log.cols["episodes"] = log.cols["episodes"] + ["r_slow_fail"]
    log.tb.add_text("config", "    " + json.dumps(saved_args(a), indent=1).replace("\n", "\n    "),
                    global_step=int(ck["counters"]["steps"]) if ck is not None else 0)
    torch.set_num_threads(a.torch_threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)

    env_cfg = make_env_config(a, run_dir / "episodes", ck, init=ck0)
    if getattr(a, "branch_update", False):
        change = {"from": ck["env_config"]["features"]["branch_sha256"], "to": env_cfg.features.branch_sha256}
        with (run_dir / "branch-updates.jsonl").open("a", encoding="utf8") as audit:
            audit.write(json.dumps(change) + "\n")
    if a.fake:  # the toy level has no TAS start states: plain starts from level load
        env_cfg.start_record = None
        cu_cfg = env_cfg.curriculum
        env_cfg.curriculum = None
    starts = TasStarts(start_record(a))
    if a.exclude_starts:
        keep = np.ones(len(starts.valid), bool)
        for r in a.exclude_starts.split(","):
            lo, hi = (int(v) for v in r.split("-"))
            keep &= ~((starts.valid >= lo) & (starts.valid < hi))
        starts.restrict(keep)
    from ballrain.branch_assets import ordinary_start_frames
    ordinary_valid = ordinary_start_frames(starts, env_cfg.branch_assets)
    if len(ordinary_valid) != len(starts.valid):
        log.msg(f"ordinary branch filter: removed {len(starts.valid)-len(ordinary_valid)} prefixes; drills unchanged")
    cu = gated_curriculum(starts, CurriculumConfig(**(env_cfg.curriculum or cu_cfg), seed=a.seed), a.finish_gate,
                          valid=ordinary_valid)
    cu.floor = int(a.frontier_floor or 0)
    hidden = tuple(int(x) for x in a.hidden.split(","))
    from ballrain.env import BallanceEnv
    from ballrain.fakegame import FakeLauncher
    # the observation size from the layout alone: the learner never builds a FeatureExtractor (with the f7 block that
    # would need numba and the fields); --fake runs its toy env here (and its local workers), which does
    n_obs = obs_layout(env_cfg.features)[0]
    probe = BallanceEnv(env_cfg, launcher=FakeLauncher()) if a.fake else None
    if probe is not None and probe.observation_space.shape[0] != n_obs:
        raise SystemExit(f"layout says {n_obs} observation entries, the fake env has "
                         f"{probe.observation_space.shape[0]}")
    n_act = 9
    dev = torch.device(a.device)
    is_cuda = dev.type == "cuda"
    if is_cuda and not a.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    cuda_gen = torch.Generator(device=dev).manual_seed(a.seed) if is_cuda else None
    update_fn = ppo_update
    if a.fused_ppo:
        from ballrain.train.fused_ppo_cuda import fused_ppo_update
        update_fn = fused_ppo_update
    model = ActorCritic(n_obs, n_act, hidden, a.activation, a.actor_heads, layer_norm=a.layer_norm).to(dev)
    if a.weight_decay > 0.0:
        decay_p = [p for p in model.parameters() if p.ndim >= 2]
        nodecay_p = [p for p in model.parameters() if p.ndim < 2]
        opt_params = [{"params": decay_p, "weight_decay": a.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}]
        opt_cls = torch.optim.AdamW
    else:
        opt_params = model.parameters()
        opt_cls = torch.optim.Adam
    opt_fused_ok = False
    if is_cuda:
        try:
            opt = opt_cls(opt_params, lr=a.lr, eps=1e-5, fused=True, capturable=True)
            opt_fused_ok = True
        except (TypeError, RuntimeError):
            opt = opt_cls(opt_params, lr=a.lr, eps=1e-5)
    else:
        opt = opt_cls(opt_params, lr=a.lr, eps=1e-5)

    def sync_opt_mode():
        """Keep Adam/AdamW fused/capturable flags, weight_decay and step-tensor device aligned after checkpoint loads."""
        if hasattr(opt, "_ppo_cuda_graphs"):
            opt._ppo_cuda_graphs.clear()
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = a.lr
            g["weight_decay"] = (a.weight_decay if gi == 0 else 0.0) if a.weight_decay > 0.0 else 0.0
            if "fused" in g:
                g["fused"] = opt_fused_ok
            if "capturable" in g:
                g["capturable"] = opt_fused_ok
        step_dev = dev if opt_fused_ok else torch.device("cpu")
        for st in opt.state.values():
            if "step" in st and torch.is_tensor(st["step"]) and st["step"].device != step_dev:
                st["step"] = st["step"].to(step_dev)

    rms = RunningMeanStd(n_obs)
    counters = {"update": 0, "steps": 0, "frames": 0, "episodes": 0, "runs": 0, "wall_s": 0.0, "finish_runs": 0,
                "dropped_chunks": 0, "worker_restarts": 0, "nonfinite_skipped": 0}
    best = {"sr_ms_k0": None, "sr_ms_any": None}
    from ballrain.train.grow import GrowError, load_grown
    new_features = asdict(env_cfg)["features"]

    def load_policy(src: dict, load_opt: bool) -> bool:
        """Model, observation statistics and (load_opt) optimiser state from a checkpoint; a checkpoint with fewer
        observation entries (a block appended at the end: f6 look-ahead, f7 reach) is grown with zero input weights,
        zero Adam moments for the new columns and neutral statistics (mean 0, var 1), so the policy and value are
        unchanged at the switch (ballrain.train.grow). Returns True when it was grown."""
        try:
            grew = load_grown(model, opt, rms, src, n_obs, new_features, load_opt=load_opt, log=log.msg)
        except GrowError as e:
            raise SystemExit(str(e))
        if load_opt:
            sync_opt_mode()
        return grew

    if ck is not None:
        load_policy(ck, load_opt=True)
        rv_old = ((ck.get("env_config") or {}).get("features") or {}).get("reach_version")
        if rv_old and rv_old != env_cfg.features.reach_version:
            log.msg(f"reach block version {rv_old} -> {env_cfg.features.reach_version}: the policy continues on the "
                    "current block (FeatureConfig.reach_version pins it for every worker)")
        for g in opt.param_groups:
            g["lr"] = a.lr
        cu.load_state_dict(ck["curriculum"])
        counters.update(ck["counters"])
        best.update(ck.get("best", {}))
        log.msg(f"resumed from {ckpt_path} at update {counters['update']}, frontier {cu.frontier}")
    elif a.init_from:
        load_policy(ck0, load_opt=a.init_full)
        if a.init_full:
            for g in opt.param_groups:
                g["lr"] = a.lr
            cu.load_state_dict(ck0["curriculum"])
            counters.update(ck0["counters"])
            best.update(ck0.get("best", {}))
        log.msg(f"initialised from {a.init_from}" + (f" (full: update {counters['update']}, frontier {cu.frontier})"
                                                     if a.init_full else ""))

    def learner_state() -> dict:
        return {"model": model.state_dict(), "opt": opt.state_dict(), "rms": rms.state_dict()}

    def require_finite(what: str, state: dict):
        """The last line of defence of the non-finite guard: nothing non-finite is saved or published."""
        bad = nonfinite_keys(state)
        if bad:
            raise NonFiniteError(f"refusing to {what} non-finite parameters ({', '.join(bad[:5])}"
                                 f"{', ...' if len(bad) > 5 else ''})")

    try:  # before any worker starts: a checkpoint written by a learner without the guard may hold NaN
        require_finite("start from", learner_state())
    except NonFiniteError as e:
        raise SystemExit(f"{e}: --resume / --init-from an earlier checkpoint")
    # the command line is authoritative for the curriculum parameters (a resumed state carries the old ones)
    for k, v in (("step", a.cu_step), ("band", a.cu_band), ("recent", a.cu_recent), ("advance_at", a.advance_at),
                 ("min_episodes", a.min_episodes), ("weighted", a.cu_weighted), ("bin_floor", a.cu_bin_floor),
                 ("bin_frames", a.cu_bin_frames)):
        setattr(cu.cfg, k, v)
    cu.outcomes = deque(cu.outcomes, maxlen=max(cu.cfg.min_episodes, 1))
    cu.finishes = deque(cu.finishes, maxlen=max(cu.cfg.min_episodes, 1))
    if a.set_frontier is not None:
        old = cu.frontier
        cu.frontier = cu._snap(a.set_frontier)
        cu.outcomes.clear()
        cu.finishes.clear()
        log.msg(f"curriculum: frontier set {old} -> {cu.frontier} (--set-frontier)")
    if a.fake and not use_native_worker:
        names = [f"fake-{i:02d}" for i in range(a.workers)]
    elif a.backend == "headless" or use_native_worker:
        names = [f"hl-{a.copy_offset + i:02d}" for i in range(a.workers)]
    else:
        names = instances.training_copy_names(a.copy_offset + a.workers)[a.copy_offset:]
        for n in names:
            if instances.running_in_copy(instances.get_copy(n)):
                raise SystemExit(f"Player.exe already running in {n}")

    ctx = mp_context(log.msg, default_linux="spawn")
    data_q = ctx.Queue()  # local worker processes -> learner
    # The main loop reads in_q only: the local workers' chunks are moved over from data_q by a thread, and the remote
    # hub puts its chunks straight into in_q (before 2026-11-26 the hub put them into data_q, which pickled each
    # received chunk again in the feeder thread and unpickled it once more in the main loop).
    in_q: queue.Queue = queue.Queue()

    def _forward_local():
        while True:
            try:
                in_q.put(data_q.get())
            except (EOFError, OSError, ValueError):
                return

    import threading as _threading
    _threading.Thread(target=_forward_local, daemon=True, name="local-forward").start()
    ctrl_qs, procs, specs = [], [], []

    def spec_for(i, restart=0):
        import copy as _c
        cfg = _c.deepcopy(env_cfg)
        cfg.copy = names[i] if not a.fake else instances.TRAINING_COPY  # headless: hl-NN names the instance
        seed = a.seed * 1000 + i + 100 * restart + 7919 * counters["update"]  # a resume draws new seeds
        cfg.seed = seed
        if cfg.curriculum is not None:
            cfg.curriculum = dict(cfg.curriculum, seed=seed)
        if a.fake:
            cfg.out_root = str(run_dir / "episodes" / names[i])
        return WorkerSpec(wid=i, copy=names[i], env=cfg, seed=seed, chunk=a.chunk, hidden=hidden,
                          activation=a.activation, actor_heads=a.actor_heads, cap_mult=a.cap_mult, stall_s=a.stall_s,
                          respawn_stall_s=a.respawn_stall_s, stall_terminal=a.stall_terminal, prune=a.prune,
                          stall_extra=a.stall_extra, stall_compensate=a.stall_compensate, gamma=a.gamma,
                          stall_speed=a.stall_speed, stall_max_s=a.stall_max_s,
                          trace_sample=a.trace_sample, route_probes=json.loads(a.route_probes) if a.route_probes else {},
                          gates=json.loads(a.gates) if a.gates else {}, split_k=a.split_k,
                          split_min_ref_s=a.split_min_ref_s, split_extra=json.loads(a.split_extra) if a.split_extra else [],
                          slow_fail=json.loads(a.slow_fail) if a.slow_fail else {},
                          p_early_respawn=a.p_early_respawn, zones=json.loads(a.zones) if a.zones else {},
                          wall_push_rate=a.wall_push_rate, wall_min_rise=a.wall_min_rise,
                          wall_max_progress=a.wall_max_progress, wall_push_everywhere=a.wall_push_everywhere,
                          zone_stall_exempt=a.zone_stall_exempt, rail_gate=json.loads(a.rail_gate) if a.rail_gate else {},
                          perturb_starts=json.loads(a.perturb_starts) if a.perturb_starts else {},
                          window_death=json.loads(a.window_death) if a.window_death else {},
                          respawn_level_starts=a.respawn_level_starts,
                          counter_rand=json.loads(a.counter_rand) if a.counter_rand else {},
                          launcher_factory=FakeLauncher if a.fake else None,
                          **({"layer_norm": True} if a.layer_norm else {}),
                          **({"start_tags": True} if a.anchor_mastered else {}))

    hub = None
    cu_bins = defaultdict(lambda: deque(maxlen=100))
    by_rest = defaultdict(lambda: deque(maxlen=200))  # at-rest starts by start sector  # curriculum bin -> recent LevelFinish outcomes (failure-weighted starts)

    def broadcast(qs=None, with_model=True):
        if cu.cfg.weighted:
            cu.set_bin_fail({b: 1.0 - float(np.mean(v)) for b, v in cu_bins.items() if len(v) >= 10})
        if gpusim_env is not None and qs is None:
            if hasattr(gpusim_env, "set_policy"):
                gpusim_env.set_policy(model if with_model else None, rms.state_dict(), cu.state_dict(),
                                      counters["update"])
                return
        msg = build_broadcast_msg(counters["update"], rms, cu, model if with_model else None)
        require_finite("publish", {k: msg[k] for k in ("model", "rms") if k in msg})
        if vecenv_pool is not None and qs is None and hasattr(vecenv_pool, "broadcast"):
            vecenv_pool.broadcast(msg)
        for q in (qs or ctrl_qs):
            q.put(msg)
        if hub is not None and qs is None and with_model:
            hub.publish(msg)

    native_starts_pack = (None, "")
    if use_native_worker and not a.fake and starts is not None and (starts.dir / "raw.npz").is_file():
        try:
            from ballrain.pool.task import export_starts_pack
            starts.camera()
            sp_sha, sp_path = export_starts_pack(starts.dir, run_dir / "starts_pack")
            native_starts_pack = (str(sp_path), sp_sha)
        except Exception as exc:  # noqa: BLE001
            log.msg(f"native starts pack skipped: {exc}")

    def native_spec_for(restart=0):
        s = spec_for(0, restart)
        s.copy = f"native-{a.copy_offset:02d}"
        if not a.fake:
            s.env.backend = "headless"
        aff_env = os.environ.get("BALLRAIN_AFFINITY_MASK")
        s.extra.update({
            "native_vecenv": True,
            "strict_native": True,
            "n_envs": int(a.workers),
            "copy_names": list(names),
            "use_shm": True,
            "run_root": str(run_dir / "episodes" / "native"),
            "hl_binary": a.hl_bin or os.environ.get("BALLRAIN_HL_BIN"),
            "hl_root": a.hl_root or os.environ.get("BALLRAIN_HL_ROOT"),
            "ball_order": a.hl_ball_order,
            "policy_device": "cuda:0" if is_cuda else str(dev),
            "affinity_mask": int(aff_env, 0) if aff_env else None,
            "version": int(counters["update"]),
            "starts_pack_path": native_starts_pack[0],
            "starts_pack_sha256": native_starts_pack[1],
        })
        return s

    def start_worker(i, restart=0):
        if use_native_worker:
            s = native_spec_for(restart)
            q = ctx.Queue()
            p = ctx.Process(target=worker_main, args=(s, q, data_q), daemon=True, name="ballrain-native0")
            p.start()
            return s, q, p
        s = spec_for(i, restart)
        q = ctx.Queue()
        p = ctx.Process(target=worker_main, args=(s, q, data_q), daemon=True, name=f"ballrain-w{i}")
        p.start()
        return s, q, p

    if a.remote_listen:
        import copy as _c
        from ballrain.train.remote import RemoteHub, parse_addr
        key = (a.remote_key or os.environ.get("BALLRAIN_REMOTE_KEY") or "").encode()
        if not key:
            raise SystemExit("--remote-listen needs --remote-key or $BALLRAIN_REMOTE_KEY")
        tcfg = _c.deepcopy(env_cfg)
        tcfg.backend, tcfg.headless, tcfg.out_root = a.remote_backend, None, None
        # pool_ingest: the pool's learner link connects only to a learner that advertises pool support (older code
        # would train pool chunks as plain remote chunks) and sends chunks only when it is true
        template = {"env": tcfg, "seed": a.seed, "run": a.run, "pool_ingest": bool(a.pool_ingest),
                    "pool_max_lag": int(a.pool_max_lag),
                    "worker": {"chunk": a.chunk, "hidden": hidden, "activation": a.activation, "cap_mult": a.cap_mult,
                               "stall_s": a.stall_s, "respawn_stall_s": a.respawn_stall_s,
                               "stall_terminal": a.stall_terminal, "stall_extra": a.stall_extra,
                               "stall_compensate": a.stall_compensate, "gamma": a.gamma, "prune": a.prune,
                               "stall_speed": a.stall_speed, "stall_max_s": a.stall_max_s,
                               "trace_sample": a.trace_sample,
                               "route_probes": json.loads(a.route_probes) if a.route_probes else {},
                               "gates": json.loads(a.gates) if a.gates else {}, "split_k": a.split_k,
                               "split_min_ref_s": a.split_min_ref_s,
                               "split_extra": json.loads(a.split_extra) if a.split_extra else [],
                               "p_early_respawn": a.p_early_respawn,
                               "zones": json.loads(a.zones) if a.zones else {}, "wall_push_rate": a.wall_push_rate,
                               "wall_min_rise": a.wall_min_rise, "wall_max_progress": a.wall_max_progress,
                               "wall_push_everywhere": a.wall_push_everywhere, "zone_stall_exempt": a.zone_stall_exempt,
                               "rail_gate": json.loads(a.rail_gate) if a.rail_gate else {},
                               "perturb_starts": json.loads(a.perturb_starts) if a.perturb_starts else {},
                               "respawn_level_starts": a.respawn_level_starts,
                               "counter_rand": json.loads(a.counter_rand) if a.counter_rand else {}}}
        if a.actor_heads != "single":
            template["worker"]["actor_heads"] = a.actor_heads
        if a.slow_fail:  # (only then: the template, and its id, stay as before with it off)
            template["worker"]["slow_fail"] = json.loads(a.slow_fail)
        if a.window_death:  # (only then: the template, and its id, stay as before with it off)
            template["worker"]["window_death"] = json.loads(a.window_death)
        if a.layer_norm:  # (only then: the template, and its id, stay as before with it off)
            template["worker"]["layer_norm"] = True
        if a.anchor_mastered:  # (only then: the template, and its id, stay as before with the anchor off)
            template["worker"]["start_tags"] = True
        if getattr(env_cfg, "branch_assets", None):
            # the same raw bytes the checkpoint holds ({level, line_npz, desc_json, drive_npz, sha256}); the pool's
            # learner link carries them into the exported policy state
            template["branch_assets"] = env_cfg.branch_assets
        hub = RemoteHub(parse_addr(a.remote_listen), key, in_q, template, log=log.msg)
        log.msg(f"remote hub listening on {a.remote_listen} (remote backend {a.remote_backend})")
    gpusim_env = None
    vecenv_pool = None
    if a.gpusim:
        from ballrain.gpusim import GPUSimConfig, GPUSimVecEnv
        from ballrain.path import resolve_path_dir

        gpusim_envs = min(8192, max(1, a.batch_steps // 4))
        gpusim_T = max(1, a.batch_steps // gpusim_envs)
        rew_src = env_cfg.reward or {}
        rw = (lambda k, d: rew_src.get(k, d) if isinstance(rew_src, dict) else getattr(rew_src, k, d))
        gcfg = GPUSimConfig(
            num_envs=gpusim_envs,
            action_repeat=a.action_repeat,
            seed=a.seed,
            device=str(dev),
            time_weight=float(rw("time_weight", GPUSimConfig.time_weight)),
            finish_bonus=float(rw("finish_bonus", GPUSimConfig.finish_bonus)),
            death_penalty=float(rw("death_penalty", GPUSimConfig.death_penalty)),
            death_refund=float(rw("death_refund", GPUSimConfig.death_refund)),
            pickup_weight=float(rw("pickup_weight", GPUSimConfig.pickup_weight)),
        )
        g_path_dir = str(resolve_path_dir(env_cfg.features.path_dir)) if env_cfg.features.path_dir else None
        gpusim_env = GPUSimVecEnv(gcfg, path_dir=g_path_dir)
        log.msg(f"run {a.run}: gpusim Track B engine ({gpusim_envs} envs x {gpusim_T} steps), obs {n_obs}, "
                f"seed {a.seed}, frontier {cu.frontier}, device {a.device}")
    elif use_native_worker:
        s, q, p = start_worker(0)
        specs.append(s), ctrl_qs.append(q), procs.append(p)
        (run_dir / "pids.json").write_text(
            json.dumps({"learner": os.getpid(), "workers": [p.pid for p in procs],
                        "copies": names, "native_local": True}),
            encoding="utf-8",
        )
        log.msg(f"run {a.run}: native-local SHM worker ({a.workers} envs on {names[0]}..{names[-1]}), "
                f"obs {n_obs}, seed {a.seed}, frontier {cu.frontier}, policy_device {s.extra['policy_device']}")
    else:
        for i in range(a.workers):
            s, q, p = start_worker(i)
            specs.append(s), ctrl_qs.append(q), procs.append(p)
        (run_dir / "pids.json").write_text(json.dumps({"learner": os.getpid(), "workers": [p.pid for p in procs],
                                                       "copies": names}), encoding="utf-8")
        log.msg(f"run {a.run}: {a.workers} workers on {names[0] if names else '-'}..{names[-1] if names else '-'}, obs {n_obs}, seed {a.seed}, "
                f"frontier {cu.frontier}, device {a.device}")
    broadcast()

    # rolling statistics
    win_eps: list = []
    win_runs: list = []
    by_bin = defaultdict(lambda: deque(maxlen=200))  # start-frame bin -> (success_cp, finish)
    by_sector = defaultdict(lambda: deque(maxlen=200))
    by_rsp_sector = defaultdict(lambda: deque(maxlen=200))  # respawn lives (at rest at the checkpoint): reached the next one
    restarts = Counter()
    t_start = time.time()
    t_last_log = time.time()
    steps_last_log = counters["steps"]
    frames_last_log = counters["frames"]
    stop = False
    updates_this_process = 0  # --value-warmup counts these
    update_times = deque(maxlen=50)
    remote_last = [time.time()]  # last remote chunk (watchdog)
    remote_chunks = [0]
    remote_warned = [False]
    last_be_steps: dict = {}
    collect_times = deque(maxlen=50)
    reset_frac = deque(maxlen=200)

    def handle_episode(e):
        e["update"], e["t"] = counters["update"], round(time.time() - t_start + counters["wall_s"], 1)
        e["agent_s"] = (e["sr_ms_end"] - e["start_sr_ms"]) / 1000.0
        if e["s_start"] is not None and e["s_end"] is not None and e["agent_s"] > 0:
            e["speed"] = (e["s_end"] - e["s_start"]) / e["agent_s"]
        for k in TERMS:
            e[f"r_{k}"] = e["terms"].get(k, 0.0)
        e["r_lane"] = e["terms"].get("lane", 0.0)  # written only when the lane term is on (log.cols)
        e["r_slow_fail"] = e["terms"].get("slow_fail", 0.0)  # written only with --slow-fail (log.cols)
        counters["episodes"] += 1
        win_eps.append(e)
        log.row("episodes", e)
        if e["kind"] in ("branch_moving", "branch_moving_fallback"):
            log.row("branch-moving", e, cols=["update", "wid", "kind", "start_frame", "branch_move_member",
                    "branch_move_station", "branch_move_offset", "branch_move_phase", "branch_rest_failures",
                    "branch_rest_error", "success_cp", "finish"])
        if e["kind"] == "respawn":
            by_rsp_sector[e["start_sector"]].append((e["success_cp"], e["finish"]))
        if e["kind"] == "tas_rest":
            by_rest[e["start_sector"]].append((e["success_cp"], e["finish"]))
        if guard is not None:
            guard.add(e["kind"], e["start_frame"], e.get("version_start"), e["success_cp"])
        if anchor is not None and e.get("start_tag") is not None and e.get("end") not in AN.INVALID_ENDS:
            fam = anchor_key(e["start_tag"])  # lives of workers without start tags (older code) are not counted
            if fam is not None:
                anchor.add_life(fam, bool(e["finish"] if a.success == "finish" else e["success_cp"]),
                                e.get("version_start"), counters["update"])
        if e["kind"] == "tas":
            k = e["start_frame"]
            succ = e["finish"] if a.success == "finish" else e["success_cp"]
            moved = cu.update_gated(k, bool(succ), bool(e["finish"]))
            if moved:
                log.msg(f"curriculum: frontier -> {cu.frontier} (sector {int(starts.sector[starts.index_of(cu.frontier)])})"
                        f" after rate {cu.history[-1][1]:.2f}")
            if cu.at_start and cu.cfg.p_level_start != a.p_level_start:
                cu.cfg.p_level_start = a.p_level_start
            b = 0 if k == 0 else 1 + (k - 936) // 2000
            by_bin[b].append((e["success_cp"], e["finish"]))
            if k:
                # a finish that left a score / life ball behind counts as a failure of its bin (HS: failure-weighted
                # starts then go where balls are missed, not only where lives end)
                cu_bins[cu.bin_of(k)].append(bool(e["finish"]) and not (a.pickups_success and e.get("pickups_missed")))
            by_sector[e["start_sector"]].append((e["success_cp"], e["finish"]))

    def handle_run(r):
        r["update"], r["t"] = counters["update"], round(time.time() - t_start + counters["wall_s"], 1)
        counters["runs"] += 1
        log.row("runs", r)
        if r.get("invalid"):  # e.g. camera_off_quarter: never a result
            counters["invalid_runs"] = counters.get("invalid_runs", 0) + 1
            log.msg(f"invalid run ({r['invalid']}): {r['dir']}")
            return
        win_runs.append(r)
        if r["end_reason"] == "LevelFinish" and r["sr_ms"] is not None:
            counters["finish_runs"] += 1
            key = "sr_ms_k0" if not r["start_frame"] else "sr_ms_any"
            if best[key] is None or r["sr_ms"] < best[key]:
                best[key] = r["sr_ms"]
                if key == "sr_ms_k0":
                    log.msg(f"new best k=0 finish: SR {r['sr_ms']} ms, deaths {r['deaths']}, {r['dir']}")
            if not r["start_frame"] and counters.get("first_k0_finish") is None:
                counters["first_k0_finish"] = counters["update"]
                log.msg(f"MILESTONE first closed-loop finish from level load: SR {r['sr_ms']} ms ({r['dir']})")
        if counters.get("first_finish") is None and r["end_reason"] == "LevelFinish":
            counters["first_finish"] = counters["update"]
            log.msg(f"MILESTONE first finish: start frame {r['start_frame']}, SR {r['sr_ms']}")

    _ckpt_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-save")
    _ckpt_future: concurrent.futures.Future | None = None

    def flush_ckpt():
        nonlocal _ckpt_future
        if _ckpt_future is not None:
            fut = _ckpt_future
            _ckpt_future = None
            fut.result()

    def _clone_cpu_tree(tree):
        if torch.is_tensor(tree):
            return tree.detach().cpu().clone() if tree.device.type == "cpu" else tree.detach().cpu()
        if isinstance(tree, dict):
            return {k: _clone_cpu_tree(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_clone_cpu_tree(v) for v in tree]
        if isinstance(tree, tuple):
            return tuple(_clone_cpu_tree(v) for v in tree)
        return copy.deepcopy(tree)

    def _replace_retry(src_path: Path, dst_path: Path, warn_prefix: str) -> bool:
        for attempt in range(12):
            try:
                os.replace(src_path, dst_path)
                return True
            except PermissionError as e:
                if attempt == 11:
                    log.msg(f"WARNING: {warn_prefix} replace skipped after 12 retries (file busy: {e})")
                    return False
                time.sleep(min(0.5, 0.05 * (attempt + 1)))
        return False

    def _write_ckpt_task(state: dict, u_ckpt: int) -> None:
        f = run_dir / f"ckpt_{u_ckpt:06d}.pt"
        f_tmp = run_dir / f"ckpt_{u_ckpt:06d}.pt.tmp"
        torch.save(state, f_tmp)
        _replace_retry(f_tmp, f, f.name)
        tmp = run_dir / "latest.pt.tmp"
        torch.save(state, tmp)
        if not _replace_retry(tmp, ckpt_path, "latest.pt"):
            log.msg(f"WARNING: {f.name} saved while latest.pt was busy")
        old = sorted(run_dir.glob("ckpt_*.pt"))
        for o in old[:-5]:
            u_old = int(o.stem.split("_")[1])
            if u_old % a.ckpt_keep_every != 0:
                try:
                    o.unlink(missing_ok=True)
                except PermissionError:
                    pass

    def save_ckpt(sync: bool = False):
        nonlocal _ckpt_future
        model_cpu = {k: (v.detach().cpu().clone() if v.device.type == "cpu" else v.detach().cpu())
                     for k, v in model.state_dict().items()}
        opt_cpu = _clone_cpu_tree(opt.state_dict())
        rms_cpu = rms.state_dict()
        require_finite("save", {"model": model_cpu, "opt": opt_cpu, "rms": rms_cpu})  # latest.pt stays finite
        u_ckpt = int(counters["update"])
        state = {"model": model_cpu, "opt": opt_cpu, "rms": rms_cpu,
                 "curriculum": copy.deepcopy(cu.state_dict()),
                 "counters": dict(counters, wall_s=counters["wall_s"] + time.time() - t_start),
                 "best": dict(best), "args": saved_args(a), "n_obs": n_obs, "n_act": n_act, **checkpoint_config(env_cfg)}
        if anchor is not None:  # family statistics and teacher snapshots (--resume continues them)
            state["anchor"] = copy.deepcopy(anchor.state_dict())
        flush_ckpt()
        if sync:
            _write_ckpt_task(state, u_ckpt)
        else:
            _ckpt_future = _ckpt_executor.submit(_write_ckpt_task, state, u_ckpt)

    guard = None
    if a.auto_rollback:
        from ballrain.train.guard import ReachGuard
        guard = ReachGuard.from_config(json.loads(a.auto_rollback))
        if guard.bin % a.ckpt_every or a.ckpt_keep_every % a.ckpt_every or guard.bin % a.ckpt_keep_every:
            raise SystemExit("--auto-rollback: bin must be a multiple of --ckpt-keep-every (and both of --ckpt-every)")
        guard.rolled_back(counters["update"])  # bins of a previous process are not in this one's statistics
        log.msg(f"auto-rollback guard: TAS starts {guard.lo}-{guard.hi}, bins of {guard.bin} versions (>= {guard.min_n} "
                f"episodes), roll back after {guard.consecutive} bins < {guard.low} to the newest bin >= {guard.good}")

    pool_lags: list = []
    pool_warned = [False]
    pool_rho: list = []
    nf_guard = NonFiniteGuard(run_dir, log.msg, counters)

    def pool_correction(chunks, obs_n) -> dict:
        """--pool-correction vtrace: chunk index -> (adv, ret, logp_prox, v_prox) for the pool chunks of the batch: the
        current policy / critic (before this update) on their normalised observations, V-trace targets and advantages
        (ppo.vtrace), and the current log-probs as the batch's "old" log-probs (PPO clips around the current policy;
        the behaviour policy enters through vtrace's truncated weights)."""
        out, off = {}, 0
        idx = []
        for i, c in enumerate(chunks):
            T = len(c["rewards"])
            if c.get("pool"):
                idx.append((i, off, T))
            off += T
        if not idx:
            return out
        rs = rms.state_dict()
        with torch.no_grad():
            for i, o0, T in idx:
                c = chunks[i]
                x = torch.as_tensor(obs_n[o0:o0 + T], device=a.device)
                xl = torch.as_tensor(normalize(c["raw_last"][None].astype(np.float32), rs), device=a.device)
                logits, v = model(x)
                _, vl = model(xl)
                lp = torch.log_softmax(logits, -1).gather(-1, torch.as_tensor(c["actions"], device=a.device)[:, None])
                lp = lp.squeeze(-1).cpu().numpy().astype(np.float32)
                v = v.cpu().numpy().astype(np.float32)
                adv, ret, rho = vtrace(c, lp, v, float(vl.cpu().numpy()[0]), a.gamma, a.lam, a.reward_scale,
                                       a.pool_rho_bar, a.pool_c_bar)
                pool_rho.append(rho)
                out[i] = (adv, ret, lp, v)
        return out

    def pool_stats(chunks) -> dict:
        n = sum(len(c["rewards"]) for c in chunks if c.get("pool"))
        if not n:
            return {}
        st = {"pool_steps": float(n), "pool_frac": n / max(sum(len(c["rewards"]) for c in chunks), 1)}
        if pool_lags:
            st["pool_lag"] = float(np.mean(pool_lags))
            pool_lags.clear()
        if pool_rho:
            r = np.concatenate(pool_rho)
            st["pool_rho"] = float(r.mean())
            st["pool_rho_clip"] = float(np.mean(r >= a.pool_rho_bar - 1e-6))
            pool_rho.clear()
        return st

    watch = None
    if a.watch_s:
        from ballrain.path import ReferencePath, asset_path, resolve_path_dir
        lo_s, hi_s = (float(v) for v in a.watch_s.split(","))
        sl = obs_layout(env_cfg.features)[1].get("path_progress")
        asset = asset_path(env_cfg.level, resolve_path_dir(env_cfg.features.path_dir)) if env_cfg.features.path_dir else None
        if sl is None or asset is None or not asset.is_file():
            raise SystemExit("--watch-s needs the path_progress feature and a reference line asset (--path-dir)")
        length = ReferencePath.load(asset).length
        watch = (sl.start, lo_s / length, hi_s / length)
        log.msg(f"watch entropy on route s {lo_s:g}-{hi_s:g} (line length {length:.1f})")

    def branch_append_ignore(tck, what, s_min=None):
        """frozenset({"branch_sha256"}) when a teacher checkpoint's branch pin differs from this run's only by an
        append-only, context-gated member and/or additive moving metadata, both checked by contextual_append_end;
        with s_min (the position-based --teacher) the teacher's route mask must also start above the appended span."""
        mine, theirs = asdict(env_cfg)["features"], tck["env_config"]["features"]
        if not a.teacher_allow_context_append or mine.get("branch_sha256") == theirs.get("branch_sha256"):
            return frozenset()
        from ballrain.branch_assets import contextual_append_end
        from ballrain.path import RouteError
        try:
            end = contextual_append_end(tck.get("branch_assets"), env_cfg.branch_assets, env_cfg.level,
                                        mine.get("path_sha256"), theirs.get("branch_sha256"), mine.get("branch_sha256"))
            if end is not None and s_min is not None and not s_min > end:
                raise RouteError(f"teacher s-min must be above the appended main span ({end:.6f})")
        except RouteError as exc:
            raise SystemExit(f"{what} contextual append refused: {exc}") from None
        if end is None:
            log.msg(f"{what} branch compatibility: added moving metadata only; guidance unchanged")
        else:
            log.msg(f"{what} branch append: appended span ends at {end:.6f}"
                    + (f"; teacher s >= {s_min:g}" if s_min is not None else ""))
        return frozenset({"branch_sha256"})

    demo = None
    if a.demo:
        z = np.load(a.demo)
        raw_demo = z["obs"]
        from ballrain.features import make_layout
        dfc = json.loads(str(z["features"]))
        from dataclasses import fields as dc_fields
        known = {f.name for f in dc_fields(type(env_cfg.features))}
        dfc_cfg = type(env_cfg.features)(**{k: v for k, v in dfc.items() if k in known})
        if raw_demo.shape[1] > n_obs:
            from ballrain.train.grow import GrowError, prune_keep_indices
            try:
                keep_idx, dropped = prune_keep_indices(asdict(dfc_cfg), asdict(env_cfg)["features"], raw_demo.shape[1], n_obs)
            except GrowError as exc:
                raise SystemExit(f"--demo {a.demo}: {exc}") from None
            raw_demo = raw_demo[:, keep_idx]
            log.msg(f"--demo {a.demo}: pruned {z['obs'].shape[1]} -> {n_obs} observation entries (dropped {', '.join(dropped)})")
        elif raw_demo.shape[1] != n_obs:
            raise SystemExit(f"--demo {a.demo}: {raw_demo.shape[1]} observation entries, the run has {n_obs}")
        elif make_layout(dfc_cfg) != make_layout(env_cfg.features):
            raise SystemExit(f"--demo {a.demo}: built with another observation layout")
        # a demo built at another frame rate labels the states with actions that do something else here
        d_ms = float(z["delta_ms"]) if "delta_ms" in z.files else float(np.float32(1000 / 132))
        if abs(d_ms - env_cfg.delta_ms) > 1e-4:
            raise SystemExit(f"--demo {a.demo}: built at delta_ms {d_ms:.4f}, the run steps {env_cfg.delta_ms:.4f}")
        demo = {"raw": raw_demo.astype(np.float32), "act": z["act"].astype(np.int64)}
        if env_cfg.own_camera:  # the demonstrated states as the agent sees them: its own camera
            from ballrain import own_camera as OC
            from ballrain.curriculum import TasStarts
            OC.write(demo["raw"], obs_layout(env_cfg.features)[1],
                     OC.spawn_quarter(TasStarts(env_cfg.start_record, camera_tol=None)))
        if a.device != "cpu":
            demo["raw_t"] = torch.as_tensor(demo["raw"], dtype=torch.float32, device=a.device)
            demo["act_t"] = torch.as_tensor(demo["act"], dtype=torch.long, device=a.device)
        log.msg(f"imitation: {len(demo['act'])} demonstrated states from {a.demo} (ranges {z['ranges']}), coef "
                f"{a.demo_coef} -> {a.demo_coef_floor} over {a.demo_decay_updates} updates")

    sil, last_sil = None, {}
    if a.sil_coef > 0:
        from ballrain.train.sil import SILBuffer, value_fn as sil_value_fn
        sil_h = int(round(a.sil_horizon_s * 1000.0 / (env_cfg.delta_ms * a.action_repeat)))
        sil_col = None
        if a.sil_confirm == "fast-clean-birth":
            if a.sil_finish_max_ms is None or not a.sil_finish_max_ms > 0:
                raise SystemExit("--sil-confirm fast-clean-birth requires --sil-finish-max-ms > 0")
            confirm_desc = (
                f"the birth life finishes (start_frame==0, pickups_missed==0, 0 < sr_ms <= {a.sil_finish_max_ms:.0f}"
                + (f", lives >= {a.sil_lives_min}" if a.sil_lives_min is not None else "")
                + ")"
            )
        elif a.sil_confirm == "checkpoint":
            from ballrain.features import make_layout
            o = 0
            for name, size in make_layout(env_cfg.features):
                if name == "sector":
                    sil_col = o
                    break
                o += size
            if sil_col is None:
                raise SystemExit("--sil-confirm checkpoint: the observation has no sector entry")
            confirm_desc = f"the same life reaches the next checkpoint or finishes (sector column {sil_col})"
        else:
            confirm_desc = f"the same life goes on {a.sil_horizon_s} s = {sil_h} steps without a death / stall / cut-off"
        sil_sector_max = None
        if a.sil_score in ("finish-speed", "sector-speed"):
            if a.sil_confirm != "fast-clean-birth":
                raise SystemExit(f"--sil-score {a.sil_score} requires --sil-confirm fast-clean-birth")
            if not a.sil_speed_scale_ms > 0:
                raise SystemExit(f"--sil-score {a.sil_score} requires --sil-speed-scale-ms > 0")
        if a.sil_score == "sector-speed":
            if not a.sil_sector_max_s:
                raise SystemExit("--sil-score sector-speed requires --sil-sector-max-s")
            raw_sm = json.loads(a.sil_sector_max_s)
            if not isinstance(raw_sm, dict) or not raw_sm:
                raise SystemExit("--sil-sector-max-s must be a non-empty JSON object")
            sil_sector_max = {int(k): float(v) for k, v in raw_sm.items()}
            from ballrain.features import make_layout
            o = 0
            for name, size in make_layout(env_cfg.features):
                if name == "sector":
                    sil_col = o
                    break
                o += size
            if sil_col is None:
                raise SystemExit("--sil-score sector-speed: the observation has no sector entry")
        sil = SILBuffer(
            a.sil_capacity, a.sil_adv_min, a.sil_keep_min, horizon=sil_h, sector_col=sil_col,
            confirm_mode=a.sil_confirm, finish_max_ms=a.sil_finish_max_ms, finish_lives_min=a.sil_lives_min,
            score_mode=a.sil_score, speed_scale_ms=a.sil_speed_scale_ms, sector_max_s=sil_sector_max,
        )
        if a.sil_score == "sector-speed":
            score_desc = f"sector-speed max={sil_sector_max} scale={a.sil_speed_scale_ms:g}ms (sector col {sil_col})"
        elif a.sil_score == "finish-speed":
            score_desc = f"finish-speed (scale {a.sil_speed_scale_ms:g} ms)"
        else:
            score_desc = f"advantage > {a.sil_adv_min} std in, kept while (R - V) / std > {a.sil_keep_min}"
        log.msg(f"self-imitation: coef {a.sil_coef}, buffer {a.sil_capacity} rows ({score_desc}; "
                f"confirmed when {confirm_desc}), {a.sil_batch} rows per minibatch, w <= {a.sil_wmax}")

    def demo_coef_now() -> float:
        if not a.demo_decay_updates:
            return a.demo_coef
        f = min(1.0, updates_this_process / a.demo_decay_updates)
        return a.demo_coef + (a.demo_coef_floor - a.demo_coef) * f

    def prune_teacher_ckpt(tck, what):
        t_obs = int(tck["n_obs"])
        t_sd = tck["model"]
        t_rms = tck["rms"]
        if t_obs > n_obs:
            from ballrain.train.grow import prune_keep_indices, prune_model_state, prune_rms_state
            keep_idx, dropped = prune_keep_indices(tck["env_config"]["features"], asdict(env_cfg)["features"], t_obs, n_obs)
            t_sd = prune_model_state(t_sd, t_obs, keep_idx)
            t_rms = prune_rms_state(t_rms, keep_idx)
            log.msg(f"{what}: pruned teacher {t_obs} -> {n_obs} observation entries (dropped {', '.join(dropped)})")
            t_obs = n_obs
        return t_obs, t_sd, t_rms

    teacher = None
    if a.teacher:
        from ballrain.path import ReferencePath, asset_path, resolve_path_dir
        from ballrain.train.anchor import teacher_layout_error
        tck = torch.load(a.teacher, weights_only=False)
        # the teacher reads the first n_obs entries: a teacher without the f7 reach block / the f8 contact blocks
        # (appended at the end) or on the plain reach block under --reach-mechanisms is allowed (teacher_layout_error);
        # an append-only branch repin is allowed with --teacher-allow-context-append (branch_append_ignore)
        t_ignore = branch_append_ignore(tck, "--teacher", a.teacher_s_min)
        t_obs = int(tck["n_obs"])
        err = teacher_layout_error(asdict(env_cfg)["features"], tck["env_config"]["features"], t_obs, n_obs,
                                   int(tck["n_act"]), n_act, t_ignore)
        if err:
            raise SystemExit(f"--teacher {a.teacher}: {err}")
        t_obs, t_sd, t_rms = prune_teacher_ckpt(tck, f"--teacher {a.teacher}")
        ta = tck["args"]
        tmodel = ActorCritic(t_obs, n_act, tuple(int(x) for x in ta["hidden"].split(",")), ta["activation"],
                             ta.get("actor_heads", "single"), layer_norm=bool(ta.get("layer_norm", False))).to(a.device)
        tmodel.load_state_dict(t_sd)
        tmodel.eval()
        sl = obs_layout(env_cfg.features)[1]["path_progress"]
        length = ReferencePath.load(asset_path(env_cfg.level, resolve_path_dir(env_cfg.features.path_dir))).length
        if a.teacher_s_max is not None and not a.teacher_s_min < a.teacher_s_max <= length:
            raise SystemExit(f"--teacher-s-max {a.teacher_s_max}: must be above --teacher-s-min and within the line ({length:.1f})")
        teacher = {"model": tmodel, "rms": t_rms, "col": sl.start, "lo": a.teacher_s_min / length,
                   "hi": None if a.teacher_s_max is None else a.teacher_s_max / length,
                   "u0": counters["update"], "n_obs": t_obs,
                   "rms_gpu": rms_stats_tensors(t_rms, dev) if is_cuda else None}
        log.msg(f"teacher {a.teacher} (update {tck['counters']['update']}): KL coef {a.teacher_coef}"
                + (f" -> {a.teacher_coef_floor} over {a.teacher_decay_updates} updates" if a.teacher_decay_updates else "")
                + f" on route s >= {a.teacher_s_min:g}"
                + (f" and <= {a.teacher_s_max:g}" if a.teacher_s_max is not None else "") + f" (line length {length:.1f})")
        # --teacher-extra: more frozen teachers, each on its own route s window, same coefficient; on a batch state
        # inside an extra window the extra teacher's log-probabilities replace the main one's (later entries win)
        extras = json.loads(a.teacher_extra) if a.teacher_extra else []
        teacher["extra"] = []
        for e in extras:
            eck = torch.load(e["ckpt"], weights_only=False, map_location="cpu")
            e_obs = int(eck["n_obs"])
            err = teacher_layout_error(asdict(env_cfg)["features"], eck["env_config"]["features"], e_obs, n_obs,
                                       int(eck["n_act"]), n_act, branch_append_ignore(eck, "--teacher-extra"))
            if err:
                raise SystemExit(f"--teacher-extra {e['ckpt']}: {err}")
            e_obs, e_sd, e_rms = prune_teacher_ckpt(eck, f"--teacher-extra {e['ckpt']}")
            lo, hi = float(e["s_min"]), float(e["s_max"])
            if not 0 <= lo < hi <= length:
                raise SystemExit(f"--teacher-extra {e['ckpt']}: s window {lo}-{hi} not within the line ({length:.1f})")
            ea = eck["args"]
            emodel = ActorCritic(e_obs, n_act, tuple(int(x) for x in ea["hidden"].split(",")), ea["activation"],
                                 ea.get("actor_heads", "single"), layer_norm=bool(ea.get("layer_norm", False))).to(a.device)
            emodel.load_state_dict(e_sd)
            emodel.eval()
            if e.get("camera", "tas") not in ("tas", "own"):
                raise SystemExit(f"--teacher-extra {e['ckpt']}: camera {e.get('camera')!r} is not tas / own")
            ew = float(e.get("weight", 1.0))
            if not ew >= 0:
                raise SystemExit(f"--teacher-extra {e['ckpt']}: weight {e.get('weight')!r} is not >= 0")
            teacher["extra"].append({"model": emodel, "rms": e_rms, "lo": lo / length, "hi": hi / length,
                                     "n_obs": e_obs, "camera": e.get("camera", "tas"), "weight": ew,
                                     "rms_gpu": rms_stats_tensors(e_rms, dev) if is_cuda else None})
            log.msg(f"teacher-extra {e['ckpt']} (update {eck.get('counters', {}).get('update')}): "
                    + ("same KL coef" if ew == 1.0 else f"KL coef x {ew:g}") + f" on route s {lo:g}-{hi:g}")

    anchor, anchor_teachers, AN = None, {}, None
    if a.anchor_mastered:
        from ballrain.train import anchor as AN
        kinds = tuple(k.strip() for k in a.anchor_families.split(",") if k.strip())
        if not kinds or set(kinds) - set(AN.KINDS):
            raise SystemExit(f"--anchor-families {a.anchor_families}: kinds from {','.join(AN.KINDS)}")
        band_frames, base_frame = int(a.anchor_band_frames or a.cu_bin_frames), int(starts.valid[0])
        mine = asdict(env_cfg)["features"]
        arch = {"hidden": a.hidden, "activation": a.activation, "actor_heads": a.actor_heads}

        def anchor_key(tag):
            return AN.family_key(tag, band_frames=band_frames, base_frame=base_frame, kinds=kinds)

        anchor_only = {k.strip() for k in a.anchor_only.split(",") if k.strip()}
        anchor_max_s = AN.parse_max_s(a.anchor_max_s)
        anchor_s_col = anchor_s_len = None
        if anchor_max_s:
            from ballrain.path import ReferencePath, asset_path, resolve_path_dir
            sl_pp = obs_layout(env_cfg.features)[1].get("path_progress")
            asset = asset_path(env_cfg.level, resolve_path_dir(env_cfg.features.path_dir)) if env_cfg.features.path_dir else None
            if sl_pp is None or asset is None or not asset.is_file():
                raise SystemExit("--anchor-max-s needs the path_progress feature and a reference line asset (--path-dir)")
            anchor_s_col, anchor_s_len = sl_pp.start, ReferencePath.load(asset).length
            log.msg(f"anchor row cutoff (route s): {anchor_max_s} (line length {anchor_s_len:.1f})")

        anchor = AN.MasteredAnchor(window=a.anchor_window, min_lives=a.anchor_min_lives, threshold=a.anchor_threshold,
                                   grace=a.anchor_grace, drop_scale=a.anchor_drop_scale,
                                   max_teachers=a.anchor_max_teachers, explicit=bool(a.anchor_teacher),
                                   ratchet=a.anchor_ratchet)
        snapshot_sources = {}
        if ck is not None and ck.get("branch_assets") is not None:
            snapshot_sources[ck["env_config"]["features"].get("branch_sha256")] = ck["branch_assets"]
        if a.anchor_teacher:
            tck = torch.load(a.anchor_teacher, weights_only=False)
            if tck.get("branch_assets") is not None:
                snapshot_sources[tck["env_config"]["features"].get("branch_sha256")] = tck["branch_assets"]
            err = AN.teacher_layout_error(mine, tck["env_config"]["features"], int(tck["n_obs"]), n_obs,
                                          int(tck["n_act"]), n_act, branch_append_ignore(tck, "--anchor-teacher"))
            if err:
                raise SystemExit(f"--anchor-teacher {a.anchor_teacher}: {err}")
            ta = tck["args"]
            at_obs, at_sd, at_rms = prune_teacher_ckpt(tck, f"--anchor-teacher {a.anchor_teacher}")
            anchor_teachers["explicit"] = AN.build_teacher(
                {"actor": at_sd, "rms": at_rms, "n_obs": at_obs,
                 "arch": {"hidden": ta["hidden"], "activation": ta["activation"],
                          "actor_heads": ta.get("actor_heads", "single")}}, n_act, a.device)
        if ck is not None and ck.get("anchor"):
            anchor.load_state_dict(ck["anchor"])
            for sid, pay in list(anchor.snapshots.items()):  # a later observation growth: the --teacher layout rules
                from ballrain.path import RouteError
                try:
                    ign = AN.snapshot_branch_ignore(pay, snapshot_sources, env_cfg.branch_assets, env_cfg.level,
                                                    mine, a.teacher_allow_context_append)
                except RouteError as exc:
                    anchor.drop_snapshot(sid, f"branch compatibility: {exc}")
                    log.msg(f"anchor snapshot {sid} refused: branch compatibility: {exc}")
                    continue
                if ign:
                    log.msg(f"anchor snapshot {sid}: validated branch compatibility")
                err = AN.teacher_layout_error(mine, pay["features"], int(pay["n_obs"]), n_obs, n_act, n_act, ign)
                if err:
                    anchor.drop_snapshot(sid, f"layout: {err}")
        sm = anchor.summary()
        log.msg(f"mastered-state anchor: coef {a.anchor_coef}, families {','.join(kinds)} (bands of {band_frames} "
                f"frames), mastered at >= {a.anchor_threshold:g} over {a.anchor_min_lives} of the last "
                f"{a.anchor_window} lives, grace {a.anchor_grace} lives, teacher "
                + (a.anchor_teacher if a.anchor_teacher else f"per-family snapshots (<= {a.anchor_max_teachers})")
                + (f", only {','.join(sorted(anchor_only))}" if anchor_only else "")
                + (f"; resumed: {sm['families']} families, {sm['mastered']} mastered, {sm['teachers']} snapshots"
                   if ck is not None and ck.get("anchor") else ""))
    elif ck is not None and ck.get("anchor"):
        log.msg("the checkpoint holds mastered-anchor state; --anchor-mastered is off: it is not carried on")

    def anchor_terms(chunks, raw, obs_n, rms_before) -> tuple:
        """(teacher log-probs, row weights, stats) of the mastered-state anchor on this batch; (None, None, stats) when
        no anchored family has rows in it. New masteries get their teacher snapshot here (the current policy)."""
        u = counters["update"]
        def snapshot():
            payload = AN.actor_payload(model, rms_before, n_obs, mine, arch, u)
            if env_cfg.branch_assets is not None:
                payload["branch_assets"] = env_cfg.branch_assets
            return payload
        anchor.refresh(u, snapshot)
        if not anchor.explicit:
            for sid in [t for t in anchor_teachers if t not in anchor.snapshots]:
                del anchor_teachers[sid]
            for sid, pay in anchor.snapshots.items():
                if sid not in anchor_teachers:
                    anchor_teachers[sid] = AN.build_teacher(pay, n_act, a.device)
        for what, who, detail in anchor.drain_events():
            log.msg(f"anchor: {what} {who} ({detail})")
        anchored = anchor.anchored()
        if anchor_only:
            anchored = {k: v for k, v in anchored.items() if k in anchor_only}
        keys = AN.row_families(chunks, anchor_key, past_cp_counts=a.anchor_rows == "life" or a.success == "finish")
        if anchor_max_s:
            keys = AN.cut_rows_by_s(keys, raw[:, anchor_s_col] * anchor_s_len, anchor_max_s)
        w, groups = AN.row_weights(keys, anchored, anchor.weight, a.anchor_min_rows)
        st = {**anchor.summary(), "batch_families": len(groups), "rows": int(sum(len(g) for g in groups.values())),
              "tagged_rows": sum(k is not None for k in keys)}
        if not groups:
            return None, None, st
        lt = AN.teacher_logp(anchor_teachers, groups, anchored, anchor_view(raw, groups) if cam_view is not None and anchor.explicit else raw, n_act, a.device)
        if (u + 1) % a.log_every == 0:  # per-family KL before the update (logging only: on the logged updates)
            fk = AN.family_kl(model, obs_n, lt, groups, a.device)
            st["kl_pre"] = float(np.mean(list(fk.values())))
            st["top"] = sorted(((v, k, len(groups[k])) for k, v in fk.items()), reverse=True)[:5]
        return lt, w, st

    cam_view = None
    cam_view_tensor = None
    if env_cfg.own_camera and (a.teacher or a.anchor_mastered):
        # frozen teachers (--teacher / --teacher-extra / --anchor-teacher) were trained on TAS hand-overs with the TAS
        # camera, not the agent's own camera: teachers by route s (--teacher-camera / "camera" "tas"), an explicit
        # --anchor-teacher per family by its first start frame; automatic snapshots of this run read the rows as they are
        from ballrain import own_camera as OC
        from ballrain.curriculum import TasStarts
        from ballrain.path import ReferencePath, asset_path, resolve_path_dir
        _lay = obs_layout(env_cfg.features)[1]
        _line = ReferencePath.load(asset_path(env_cfg.level, resolve_path_dir(env_cfg.features.path_dir)))
        _st = TasStarts(env_cfg.start_record, camera_tol=None)
        _pts = OC.turn_points(_st, _line)
        _q = np.asarray(_st.camera_quarters())
        log.msg("own camera: TAS camera by route s " + ", ".join(f"s>={s0:.1f}: quarter {q}" for s0, q in _pts)
                + f"; --teacher reads {a.teacher_camera}"
                + "".join(f", extra {Path(e['ckpt']).name} reads {e.get('camera', 'tas')}"
                          for e in (json.loads(a.teacher_extra) if a.teacher_extra else [])))
        def cam_view(raw):
            return OC.view(raw, _lay, _lay["path_progress"].start, _line.length, _pts)

        _cv_s_col = _lay["path_progress"].start
        _cv_len = float(_line.length)
        _cv_yr = _lay["cam_yaw_ref"].start
        _cv_y = _lay["cam_yaw"].start
        _cv_rot = _lay["cam_rotating"].start
        _cv_segs = [
            (float(s0), float(_pts[k + 1][0]) if k + 1 < len(_pts) else float("inf"), OC.quarter_vec(q))
            for k, (s0, q) in enumerate(_pts)
        ]

        def cam_view_tensor(raw_t: torch.Tensor) -> torch.Tensor:
            """GPU-equivalent of own_camera.view(): writes TAS camera columns into a cloned device tensor (sync-free)."""
            out = raw_t.clone()
            s = out[:, _cv_s_col].to(torch.float64) * _cv_len
            for s0, s1, (cv, sv) in _cv_segs:
                m = (s >= s0) & (s < s1)
                out[:, _cv_yr] = torch.where(m, cv, out[:, _cv_yr])
                out[:, _cv_yr + 1] = torch.where(m, sv, out[:, _cv_yr + 1])
                out[:, _cv_y] = torch.where(m, cv, out[:, _cv_y])
                out[:, _cv_y + 1] = torch.where(m, sv, out[:, _cv_y + 1])
                out[:, _cv_rot] = torch.where(m, 0.0, out[:, _cv_rot])
            return out

        def anchor_view(raw, groups):
            """Rows of each anchored family with the TAS camera at the family's first start frame ("rehearse:lo-hi",
            "band:lo-hi"; other keys: the rows as they are): what the anchor teacher saw on those lives."""
            out = np.array(raw, copy=True)
            for k, idx in groups.items():
                try:
                    lo = int(str(k).split(":", 1)[1].split("-")[0])
                except (IndexError, ValueError):
                    continue
                qk = int(_q[min(max(lo, 0), len(_q) - 1)])
                if qk >= 0:
                    out[idx] = OC.write(out[idx], _lay, qk)
            return out

    teacher_needs_tas_cam = (
        cam_view is not None and teacher is not None
        and (a.teacher_camera == "tas" or any(e.get("camera", "tas") == "tas" for e in (teacher.get("extra") or ())))
    )

    teacher_eval = (
        TeacherEvaluator(teacher, teacher_needs_tas_cam, a.teacher_camera, cam_view, cam_view_tensor, n_obs, n_act, dev)
        if teacher is not None else None
    )

    def teacher_terms(raw, raw_t=None):
        """Teacher log-probabilities on the batch (the teacher's own observation statistics), the route mask, the
        coefficient of this update, per-state KL multipliers (None when every --teacher-extra weight is 1).
        """
        coef = a.teacher_coef
        if a.teacher_decay_updates and a.teacher_coef_floor is not None:
            f = min(1.0, (counters["update"] - teacher["u0"]) / a.teacher_decay_updates)
            coef = a.teacher_coef + (a.teacher_coef_floor - a.teacher_coef) * f
        if raw_t is not None:
            lt_t, mask_t, w_t = teacher_eval.eval_gpu(raw_t, use_cuda_graph=(dev.type == "cuda"))
            return lt_t, mask_t, coef, w_t
        lt, mask, w = teacher_eval.eval_cpu(raw)
        return lt, mask, coef, w

    def watch_entropy(obs_n, raw, obs_n_t=None, raw_t=None):
        """Entropy of the current (behaviour) policy on the batch states inside the watched route window."""
        if obs_n_t is not None and raw_t is not None:
            m_t = (raw_t[:, watch[0]] >= watch[1]) & (raw_t[:, watch[0]] <= watch[2])
            idx_t = torch.nonzero(m_t, as_tuple=False).squeeze(-1)
            n_w = int(idx_t.numel())
            if n_w == 0:
                return {"watch_entropy": float("nan"), "watch_n": 0.0}
            with torch.no_grad():
                x = obs_n_t.index_select(0, idx_t)
                lp = torch.log_softmax(model.actor_logits(x), -1)
                ent = float(-(lp.exp() * lp).sum(-1).mean())
            return {"watch_entropy": ent, "watch_n": float(n_w)}
        m = (raw[:, watch[0]] >= watch[1]) & (raw[:, watch[0]] <= watch[2])
        n = int(m.sum())
        if n == 0:
            return {"watch_entropy": float("nan"), "watch_n": 0.0}
        with torch.no_grad():
            if obs_n_t is not None:
                x = obs_n_t.index_select(0, torch.as_tensor(np.flatnonzero(m), dtype=torch.long, device=dev))
            else:
                x = torch.as_tensor(obs_n[m], device=a.device)
            lp = torch.log_softmax(model.actor_logits(x), -1)
            ent = float(-(lp.exp() * lp).sum(-1).mean())
        return {"watch_entropy": ent, "watch_n": float(n)}

    def auto_rollback():
        """--auto-rollback: reload the newest good bin's checkpoint (policy, optimiser, observation statistics,
        curriculum; counters / best continue) and write ALERT_auto_rollback.txt."""
        u = counters["update"]
        if not guard.triggered(u):
            return
        cands = guard.targets(u)
        f = next((run_dir / f"ckpt_{v:06d}.pt" for v in cands if (run_dir / f"ckpt_{v:06d}.pt").is_file()), None)
        msg = (f"AUTO-ROLLBACK at u{u}: TAS starts {guard.lo}-{guard.hi} reach < {guard.low} in {guard.consecutive} bins "
               f"({guard.summary(u)})")
        if f is None:
            log.msg(msg + f"; no checkpoint of a bin with reach >= {guard.good} (candidates {cands[:5]}), not rolled back")
            guard.rolled_back(u)
        else:
            flush_ckpt()
            src = torch.load(f, weights_only=False)
            load_policy(src, load_opt=True)  # a checkpoint from before a growth is grown again (optimiser included)
            for g in opt.param_groups:
                g["lr"] = a.lr
            cu.load_state_dict(src["curriculum"])
            guard.rolled_back(u)
            msg += f" -> reloaded {f.name} (policy, optimiser, rms, curriculum; frontier {cu.frontier})"
            # a weight swap can change behaviour far from the guarded band (L1: the section-4 ramp was lost in a rollback)
            msg += "; check the section-4 ramp share of the reloaded policy (runtime/analysis/alt3/ramp.py on an eval)"
            log.msg(msg)
            broadcast()
        with open(run_dir / "ALERT_auto_rollback.txt", "a", encoding="utf-8") as fh:
            fh.write(clock.stamp() + " " + msg + "\n")

    if a.profile_sample > 0:
        from ballrain.train.stack_sampler import StackSampler
        StackSampler(run_dir / "profile.json", duration=a.profile_sample).start()
        log.msg(f"stack sampler: {a.profile_sample} s, every 10 ms, -> profile.json")
    try:
        first = ck is None and a.init_from is None
        drop_hist: dict = {}  # "local|remote:lag" -> dropped chunks since the last log line
        wait_hist: list = []  # seconds blocked waiting for data per batch, since the last log line
        sil_gpu = {"rev": -1, "raw_t": None, "act_t": None, "ret_t": None}
        pinned_buf = PinnedBatchBuffer(dev, n_obs) if (is_cuda and gpusim_env is None) else None

        def sync_sil_gpu():
            """Keep GPU copies of SILBuffer arrays synced only when the buffer's revision advances."""
            if sil._rev != sil_gpu["rev"]:
                if len(sil):
                    sil_gpu["raw_t"] = torch.as_tensor(sil.raw, dtype=torch.float32, device=dev)
                    sil_gpu["act_t"] = torch.as_tensor(sil.act, dtype=torch.long, device=dev)
                    sil_gpu["ret_t"] = torch.as_tensor(sil.ret, dtype=torch.float32, device=dev)
                else:
                    sil_gpu["raw_t"] = sil_gpu["act_t"] = sil_gpu["ret_t"] = None
                sil_gpu["rev"] = sil._rev

        while counters["steps"] < a.total_steps and not stop:
            chunks = []
            n = 0
            tc = time.perf_counter()
            t_wait = 0.0  # time blocked in data_q.get this batch (data arriving slower than the learner takes it)
            vec_batch = None
            gpu_rollout = None
            if gpusim_env is not None:
                if (run_dir / "STOP").is_file():
                    stop = True
                    break
                gpu_rollout = (gpusim_env.rollout(model, gpusim_T, rms=rms.state_dict())
                               if hasattr(gpusim_env, "rollout") else gpusim_env.collect(a.batch_steps))
                for e in gpu_rollout.get("episodes", ()):
                    handle_episode(e)
                for r in gpu_rollout.get("runs", ()):
                    handle_run(r)
                counters["frames"] += int(gpu_rollout.get("frames", int(gpu_rollout["actions"].numel()) * int(a.action_repeat)))
                n = int(gpu_rollout["actions"].numel())
            elif vecenv_pool is not None:
                if (run_dir / "STOP").is_file():
                    stop = True
                    break
                vec_batch = vecenv_pool.collect(a.batch_steps)
                for e in vec_batch.get("episodes", ()):
                    handle_episode(e)
                for r in vec_batch.get("runs", ()):
                    handle_run(r)
                counters["frames"] += int(vec_batch.get("frames", 0))
                chunks = vec_batch.get("chunks") or []
                n = int(len(vec_batch["actions"]))
            else:
                idle_checks = 0
                while n < a.batch_steps:
                    if (run_dir / "STOP").is_file():
                        stop = True
                        break
                    try:
                        tw0 = time.perf_counter()
                        m = in_q.get(timeout=2.0)
                        t_wait += time.perf_counter() - tw0
                        idle_checks = 0
                    except queue.Empty:
                        idle_checks += 1
                        if idle_checks % 15 == 0:
                            dead = [i for i, p in enumerate(procs) if not p.is_alive()]
                            if dead:
                                log.msg(f"workers not alive: {dead}")
                        continue
                    if "fatal" in m and m.get("remote"):
                        if sil is not None:
                            sil.drop_worker(m["wid"])
                        log.msg(f"remote worker {m['wid']} fatal: {m['fatal'][-800:]}")
                        continue
                    if "fatal" in m:
                        i = m["wid"]
                        if sil is not None:
                            sil.drop_worker(i, None if use_native_worker else names[i])
                        restarts[i] += 1
                        counters["worker_restarts"] += 1
                        log.msg(f"worker {i} fatal (restart {restarts[i]}): {m['fatal'][-1500:]}")
                        procs[i].join(timeout=30)
                        if not a.fake and not use_native_worker and a.backend == "retail":
                            stop_copies([names[i]], log.msg)
                        if restarts[i] > 20:
                            raise RuntimeError(f"worker {i} keeps failing")
                        s, q, p = start_worker(i, restarts[i])
                        specs[i], ctrl_qs[i], procs[i] = s, q, p
                        broadcast([q])
                        continue
                    for e in m.get("errors", []):
                        log.msg(f"worker {m['wid']} error: {e[-800:]}")
                    for r in m.get("runs", []):
                        handle_run(r)
                    if "obs" not in m and "raw" not in m:
                        continue
                    be = m.get("backend", a.backend)
                    if m.get("pool"):  # volunteer-pool data (ballrain.pool.learner_link): its own flag and lag bound; nothing
                        # of a refused / dropped pool chunk reaches the statistics (frames, reset_frac, the remote watchdog)
                        lag = counters["update"] - int(m["version"])
                        if not a.pool_ingest:
                            counters["pool_refused"] = counters.get("pool_refused", 0) + 1
                            if not pool_warned[0]:
                                log.msg("pool chunks arrive but --pool-ingest is off: dropped (counted in pool_refused)")
                                pool_warned[0] = True
                            continue
                        if m["raw"].shape[1] != n_obs or lag > a.pool_max_lag or lag < 0:
                            counters["pool_dropped"] = counters.get("pool_dropped", 0) + 1
                            counters["pool_dropped_steps"] = counters.get("pool_dropped_steps", 0) + len(m["rewards"])
                            continue
                        counters["steps_pool"] = counters.get("steps_pool", 0) + len(m["rewards"])
                        counters["frames"] += int(m.get("frames", 0))
                        pool_lags.append(lag)
                        chunks.append(m)
                        n += len(m["rewards"])
                        continue
                    is_multi_env = "chunk_lens" in m
                    for e in m.get("episodes") or ():
                        if m.get("remote"):
                            e["wid"] = m["wid"]
                            e["backend"] = be
                        else:
                            _normalize_episode_record(e, m.get("wid", 0), be, m.get("copy", ""), m.get("version", 0))
                        handle_episode(e)
                    n_m = len(m["rewards"])
                    counters[f"steps_{be}"] = counters.get(f"steps_{be}", 0) + n_m
                    if m.get("remote"):
                        remote_last[0] = time.time()
                        remote_chunks[0] += 1
                    counters["frames"] += int(m.get("frames", 0))
                    reset_frac.append(m.get("t_reset", 0.0) / max(m.get("t_chunk", 1e-9), 1e-9))
                    if m["raw"].shape[1] != n_obs:  # a worker still on an older observation layout (remote, before its restart)
                        if sil is not None:
                            sil.drop_worker(m.get("wid"), None if is_multi_env else m.get("copy"))
                        counters["dropped_chunks"] += 1
                        continue
                    if counters["update"] - m["version"] > (a.max_stale_remote if m.get("remote") else a.max_stale):
                        # by source and lag (versions behind), for the log line: are drops a backlog or late arrivals?
                        if sil is not None:
                            sil.drop_worker(m.get("wid"), None if is_multi_env else m.get("copy"))
                        dk = f"{'remote' if m.get('remote') else 'local'}:{min(counters['update'] - m['version'], 9)}"
                        drop_hist[dk] = drop_hist.get(dk, 0) + 1
                        counters["dropped_chunks"] += 1
                        counters[f"dropped_{be}"] = counters.get(f"dropped_{be}", 0) + 1
                        counters[f"dropped_steps_{be}"] = counters.get(f"dropped_steps_{be}", 0) + n_m
                        continue
                    if is_multi_env:
                        chunks.extend(unpack_vecenv_batch(m))
                    else:
                        chunks.append(m)
                    n += n_m
            if stop or n == 0 or (gpu_rollout is None and vec_batch is None and not chunks):
                break
            collect_times.append(time.perf_counter() - tc)
            wait_hist.append(t_wait)

            # Non-finite guard (ballrain.train.nonfinite): a batch with a non-finite value, or an update whose loss /
            # gradient turns non-finite, is skipped: model, optimiser and observation statistics stay as before it. It
            # still counts as an update, like the first batch (version, broadcast, log / checkpoint cadence unchanged).
            u_next = counters["update"] + 1
            rms_prev = rms.state_dict()
            raw_t = None
            raw = None
            pin_slot = None
            if gpu_rollout is not None:
                raw_t = gpu_rollout["raw"].reshape(-1, n_obs)
                if bool(torch.isfinite(raw_t).all()):
                    skipped = False
                    rms.update_tensor(raw_t)
                else:
                    skipped = True
                    counters["nonfinite_skipped"] += 1
                    nf_guard.consecutive += 1
                    if nf_guard.consecutive > nf_guard.max_consecutive:
                        raise NonFiniteError("non-finite raw observations from gpusim")
            elif vec_batch is not None:
                if is_cuda:
                    clens = np.asarray(vec_batch["chunk_lens"], dtype=np.int64)
                    pin_slot = pinned_buf.upload_flat(vec_batch, n, len(clens))
                    raw_t = pin_slot["gpu_raw"][:n]
                    raw = pin_slot["pin_raw_np"][:n]
                    if bool(torch.isfinite(raw_t).all()):
                        skipped = False
                        rms.update_tensor(raw_t)
                    else:
                        nf_guard.check(u_next, chunks, {"raw": np.asarray(raw, dtype=np.float32)}, model, opt)
                        skipped = True
                else:
                    raw = np.asarray(vec_batch["raw"], dtype=np.float32).reshape(-1, n_obs)
                    skipped = nf_guard.check(u_next, chunks, {"raw": raw}, model, opt)
                    if not skipped:
                        rms.update(raw)
            elif is_cuda:
                pin_slot = pinned_buf.upload_chunks(chunks, n)
                raw_t = pin_slot["gpu_raw"][:n]
                raw = pin_slot["pin_raw_np"][:n]
                if bool(torch.isfinite(raw_t).all()):
                    skipped = False
                else:
                    # Pass float32-cast array so float64->float32 overflow is still logged/dumped by nf_guard.
                    nf_guard.check(u_next, chunks, {"raw": np.asarray(raw, dtype=np.float32)}, model, opt)
                    skipped = True
                if not skipped:
                    rms.update_tensor(raw_t)
            else:
                raw = np.concatenate([c["raw"] for c in chunks])
                skipped = nf_guard.check(u_next, chunks, {"raw": raw}, model, opt)  # before it reaches the statistics
                if not skipped:
                    rms.update(raw)
            counters["steps"] += n
            tu = time.perf_counter()
            ustats, astats = {}, {}
            health_obs = None
            if skipped:
                if sil is not None:
                    for c in chunks:
                        sil.drop_worker(c.get("wid"), c.get("copy"))
            elif first:  # the first batch only fits the observation statistics
                first = False
            else:
                rms_sd = rms.state_dict()
                rms_gpu = rms_stats_tensors(rms_sd, dev) if is_cuda else None
                if is_cuda:
                    obs_n_t = normalize_tensor(raw_t, rms_sd, stats=rms_gpu)
                    obs_n = None
                    pool_terms = pool_correction(chunks, obs_n_t) if (chunks and a.pool_correction == "vtrace") else {}
                else:
                    obs_n_t = None
                    obs_n = normalize(raw, rms_sd)
                    pool_terms = pool_correction(chunks, obs_n) if (chunks and a.pool_correction == "vtrace") else {}
                health_obs = obs_n_t[:2048] if is_cuda else obs_n[:2048]

                act_t = logp_t = adv_t = ret_t = vals_t = None
                act_np = logp_np = adv_np = ret_np = vals_np = None

                if gpu_rollout is not None:
                    r_g = gpu_rollout["rewards"]
                    v_g = gpu_rollout["values"]
                    term_g = gpu_rollout["terminated"]
                    trunc_g = gpu_rollout["truncated"]
                    tv_g = gpu_rollout["trunc_values"]
                    lv_g = gpu_rollout.get("last_values", gpu_rollout.get("last_value"))
                    if r_g.dim() == 1:
                        B_g = int(lv_g.numel())
                        T_g = int(r_g.numel()) // B_g
                        r_g, v_g = r_g.view(B_g, T_g), v_g.view(B_g, T_g)
                        term_g, trunc_g = term_g.view(B_g, T_g), trunc_g.view(B_g, T_g)
                        tv_g = tv_g.view(B_g, T_g)
                    adv_t, ret_t = gae_batch_gpu(r_g, v_g, term_g, trunc_g, tv_g, lv_g,
                                                 a.gamma, a.lam, a.reward_scale)
                    adv_t = adv_t.reshape(-1)
                    ret_t = ret_t.reshape(-1)
                    act_t = gpu_rollout["actions"].reshape(-1)
                    logp_t = gpu_rollout["logp"].reshape(-1)
                    vals_t = gpu_rollout["values"].reshape(-1)
                elif is_cuda and not pool_terms:
                    if vec_batch is not None:
                        clens = np.asarray(vec_batch["chunk_lens"], dtype=np.int64)
                        c_cnt = len(clens)
                        uniform_len = int(clens[0]) if c_cnt > 0 and bool((clens == clens[0]).all()) else 0
                    else:
                        c_cnt = len(chunks)
                        t0_len = len(chunks[0]["rewards"]) if chunks else 0
                        uniform_len = t0_len if (t0_len > 0 and all(len(c["rewards"]) == t0_len for c in chunks)) else 0
                    if uniform_len > 0:
                        adv_2d, ret_2d = gae_batch_gpu(
                            pin_slot["gpu_rew"][:n].view(c_cnt, uniform_len),
                            pin_slot["gpu_val"][:n].view(c_cnt, uniform_len),
                            pin_slot["gpu_term"][:n].view(c_cnt, uniform_len),
                            pin_slot["gpu_trunc"][:n].view(c_cnt, uniform_len),
                            pin_slot["gpu_tval"][:n].view(c_cnt, uniform_len),
                            pin_slot["gpu_lval"][:c_cnt],
                            a.gamma, a.lam, a.reward_scale,
                        )
                        adv_t = adv_2d.reshape(-1)
                        ret_t = ret_2d.reshape(-1)
                        act_t = pin_slot["gpu_act"][:n]
                        logp_t = pin_slot["gpu_logp"][:n]
                        vals_t = pin_slot["gpu_val"][:n]
                        act_np = pin_slot["pin_act_np"][:n]
                        logp_np = pin_slot["pin_logp_np"][:n]
                        vals_np = pin_slot["pin_val_np"][:n]

                if adv_t is None and adv_np is None:
                    advs, rets, logps, vals = [], [], [], []
                    for i, c in enumerate(chunks):
                        if i in pool_terms:
                            adv_i, ret_i, lp_i, v_i = pool_terms[i]
                        else:
                            adv_i, ret_i = gae(c, a.gamma, a.lam, a.reward_scale)
                            lp_i, v_i = c["logp"], c["values"]
                        advs.append(adv_i), rets.append(ret_i), logps.append(lp_i), vals.append(v_i)
                    act_np = pin_slot["pin_act_np"][:n] if pin_slot is not None else np.concatenate([c["actions"] for c in chunks])
                    logp_np = np.concatenate(logps).astype(np.float32)
                    adv_np = np.concatenate(advs)
                    ret_np = np.concatenate(rets)
                    vals_np = np.concatenate(vals)
                    if is_cuda:
                        act_t = pin_slot["gpu_act"][:n]
                        pin_slot["pin_logp_np"][:n] = logp_np
                        pin_slot["pin_adv_np"][:n] = adv_np
                        pin_slot["pin_ret_np"][:n] = ret_np
                        pin_slot["pin_val_np"][:n] = vals_np
                        pin_slot["gpu_logp"][:n].copy_(pin_slot["pin_logp"][:n], non_blocking=True)
                        pin_slot["gpu_adv"][:n].copy_(pin_slot["pin_adv"][:n], non_blocking=True)
                        pin_slot["gpu_ret"][:n].copy_(pin_slot["pin_ret"][:n], non_blocking=True)
                        pin_slot["gpu_val"][:n].copy_(pin_slot["pin_val"][:n], non_blocking=True)
                        logp_t = pin_slot["gpu_logp"][:n]
                        adv_t = pin_slot["gpu_adv"][:n]
                        ret_t = pin_slot["gpu_ret"][:n]
                        vals_t = pin_slot["gpu_val"][:n]

                batch = {"obs": obs_n_t if is_cuda else obs_n, "actions": act_np,
                         "logp": logp_np, "adv": adv_np, "ret": ret_np}
                skw, sstats = {}, {}
                if gpu_rollout is not None and "sil_obs" in gpu_rollout and updates_this_process >= a.value_warmup:
                    adv_std = float(adv_t.std(correction=0))
                    if len(gpu_rollout["sil_act"]) > 0:
                        skw = {"sil_obs": normalize_tensor(gpu_rollout["sil_obs"], rms_sd, stats=rms_gpu),
                               "sil_act": gpu_rollout["sil_act"], "sil_ret": gpu_rollout["sil_ret"],
                               "sil_coef": a.sil_coef, "sil_scale": adv_std, "sil_batch": a.sil_batch,
                               "sil_vcoef": a.sil_vcoef, "sil_wmax": a.sil_wmax}
                elif sil is not None and updates_this_process >= a.value_warmup and (chunks or raw is not None):
                    if adv_np is None:
                        adv_np = adv_t.cpu().numpy()
                        ret_np = ret_t.cpu().numpy()
                    adv_std = float(adv_np.std())
                    if is_cuda:
                        sync_sil_gpu()
                        sil_obs_t = normalize_tensor(sil_gpu["raw_t"], rms_sd, stats=rms_gpu) if len(sil) else None
                        rev_before = sil._rev
                        sstats["sil_dropped"] = sil.refresh(sil_value_fn(model, a.device), sil_obs_t, adv_std)
                        sstats["sil_added"] = sil.offer(chunks, raw, act_np, ret_np, adv_np, adv_std)
                        sstats["sil_confirmed"], sstats["sil_discarded"] = sil.confirmed, sil.discarded
                        sstats["sil_pending"] = sil.pending_count()
                        if len(sil):
                            if sil._rev != rev_before or sil_obs_t is None:
                                sync_sil_gpu()
                                sil_obs_t = normalize_tensor(sil_gpu["raw_t"], rms_sd, stats=rms_gpu)
                            skw = {"sil_obs": sil_obs_t, "sil_act": sil_gpu["act_t"], "sil_ret": sil_gpu["ret_t"],
                                   "sil_coef": a.sil_coef, "sil_scale": adv_std, "sil_batch": a.sil_batch,
                                   "sil_vcoef": a.sil_vcoef, "sil_wmax": a.sil_wmax,
                                   "sil_fixed_weight": (a.sil_score in ("finish-speed", "sector-speed"))}
                    else:
                        sstats["sil_dropped"] = sil.refresh(sil_value_fn(model, a.device),
                                                            normalize(sil.raw, rms_sd) if len(sil) else None, adv_std)
                        sstats["sil_added"] = sil.offer(chunks, raw, act_np, ret_np, adv_np, adv_std)
                        sstats["sil_confirmed"], sstats["sil_discarded"] = sil.confirmed, sil.discarded
                        sstats["sil_pending"] = sil.pending_count()
                        if len(sil):
                            skw = {"sil_obs": normalize(sil.raw, rms_sd), "sil_act": sil.act, "sil_ret": sil.ret,
                                   "sil_coef": a.sil_coef, "sil_scale": adv_std, "sil_batch": a.sil_batch,
                                   "sil_vcoef": a.sil_vcoef, "sil_wmax": a.sil_wmax,
                                   "sil_fixed_weight": (a.sil_score in ("finish-speed", "sector-speed"))}
                    sstats["sil_size"] = len(sil)
                wstats = watch_entropy(obs_n, raw, obs_n_t=obs_n_t, raw_t=raw_t) if watch is not None else {}
                model.train()
                value_only = updates_this_process < a.value_warmup
                tl, tm, tc, tw = (teacher_terms(raw, raw_t=raw_t)
                                  if (teacher is not None and not value_only) else (None, None, 0.0, None))
                akw = {}
                if anchor is not None:
                    ta0 = time.perf_counter()
                    obs_n_anchor = obs_n_t.cpu().numpy() if is_cuda else obs_n
                    raw_anchor = raw if raw is not None else raw_t.cpu().numpy()
                    al, aw, astats = anchor_terms(chunks, raw_anchor, obs_n_anchor, rms_prev)
                    astats["terms_s"] = time.perf_counter() - ta0
                    if al is not None:
                        akw = {"anchor_logp": al, "anchor_weight": aw, "anchor_coef": a.anchor_coef}
                tu_ppo = time.perf_counter()
                dkw = {}
                if demo is not None and not value_only:
                    dkw = subsample_demo(demo, rms_sd, rms_gpu, sample_n=16384, gen=cuda_gen, dev=dev)
                    dkw["demo_coef"] = demo_coef_now()
                if is_cuda:
                    # Single GPU finiteness pre-check avoids scanning 23 MiB arrays on CPU and avoids copying obs_n_t
                    # back to host unless a non-finite batch/update actually occurs.
                    fin_checks = [torch.isfinite(obs_n_t).all(), torch.isfinite(logp_t).all(),
                                  torch.isfinite(adv_t).all(), torch.isfinite(ret_t).all(),
                                  torch.isfinite(vals_t).all()]
                    if tl is not None:
                        fin_checks.append(torch.isfinite(tl).all())
                    if akw:
                        fin_checks.append(torch.isfinite(torch.as_tensor(akw["anchor_logp"], device=dev)).all())
                        fin_checks.append(torch.isfinite(torch.as_tensor(akw["anchor_weight"], device=dev)).all())
                    if not bool(torch.stack(fin_checks).all()):
                        if adv_np is None:
                            adv_np = adv_t.cpu().numpy()
                            ret_np = ret_t.cpu().numpy()
                        if act_np is None:
                            act_np = act_t.cpu().numpy()
                            logp_np = logp_t.cpu().numpy()
                            vals_np = vals_t.cpu().numpy()
                        cpu_batch = {"obs": obs_n_t.cpu().numpy(), "actions": act_np,
                                     "logp": logp_np, "adv": adv_np, "ret": ret_np}
                        tl_cpu = tl.cpu().numpy() if torch.is_tensor(tl) else tl
                        tm_cpu = tm.cpu().numpy() if torch.is_tensor(tm) else tm
                        tw_cpu = tw.cpu().numpy() if torch.is_tensor(tw) else tw
                        ustats = nf_guard.update(u_next, chunks, {"values": vals_np}, model, opt, cpu_batch, a.epochs,
                                                 a.minibatch, a.clip, a.vf_coef, a.ent_coef, a.max_grad_norm, a.device,
                                                 gen, a.target_kl, teacher_logp=tl_cpu, teacher_mask=tm_cpu,
                                                 teacher_coef=tc, teacher_weight=tw_cpu, value_only=value_only,
                                                 **dkw, **akw, **skw)
                    else:
                        gpu_batch = {"obs": obs_n_t, "actions": act_t, "logp": logp_t, "adv": adv_t, "ret": ret_t}
                        ustats = update_fn(model, opt, gpu_batch, a.epochs, a.minibatch, a.clip, a.vf_coef, a.ent_coef,
                                           a.max_grad_norm, a.device, cuda_gen, a.target_kl, teacher_logp=tl,
                                           teacher_mask=tm, teacher_coef=tc, teacher_weight=tw,
                                           value_only=value_only, **dkw, **akw, **skw)
                        nf = ustats.pop("nonfinite", None)
                        if nf is None:
                            nf_guard.consecutive = 0
                        else:
                            # Materialize CPU arrays only on rare non-finite update so NonFiniteGuard writes exact dump.
                            if adv_np is None:
                                adv_np = adv_t.cpu().numpy()
                                ret_np = ret_t.cpu().numpy()
                            if act_np is None:
                                act_np = act_t.cpu().numpy()
                                logp_np = logp_t.cpu().numpy()
                                vals_np = vals_t.cpu().numpy()
                            cpu_arrays = {"obs": obs_n_t.cpu().numpy(), "actions": act_np, "logp": logp_np,
                                          "adv": adv_np, "ret": ret_np, "values": vals_np}
                            if tl is not None:
                                cpu_arrays["teacher_logp"] = tl.cpu().numpy() if torch.is_tensor(tl) else tl
                            if tm is not None:
                                cpu_arrays["teacher_mask"] = tm.cpu().numpy() if torch.is_tensor(tm) else tm
                            if akw:
                                cpu_arrays["anchor_logp"] = akw["anchor_logp"]
                                cpu_arrays["anchor_weight"] = akw["anchor_weight"]
                            rows = nf.pop("rows")
                            detail = {"epoch": nf.pop("epoch"), "minibatch": nf.pop("minibatch"),
                                      **({} if rows is None else {"minibatch_rows": rows}),
                                      **{f"term_{k}": v for k, v in nf.items() if k != "term"}}
                            if chunks:
                                nf_guard._skip(u_next, "update", nf["term"], chunks, cpu_arrays, detail, model, opt)
                            else:
                                nf_guard.consecutive += 1
                            ustats = None
                else:
                    ustats = nf_guard.update(u_next, chunks, {"values": vals_np}, model, opt, batch, a.epochs,
                                             a.minibatch, a.clip, a.vf_coef, a.ent_coef, a.max_grad_norm, a.device, gen,
                                             a.target_kl, teacher_logp=tl, teacher_mask=tm, teacher_coef=tc,
                                             teacher_weight=tw, value_only=value_only, **dkw, **akw, **skw)
                if demo is not None and ustats is not None:
                    ustats["demo_coef"] = demo_coef_now()
                if ustats is not None:  # TensorBoard only (a new updates.csv column would start updates.<i>.csv)
                    sstats.update({k: ustats.pop(k) for k in [k for k in ustats if k.startswith("sil_")]})
                    for k, v in sstats.items():
                        if isinstance(v, (int, float)) and np.isfinite(v):
                            log.tb.add_scalar(f"sil/{k.removeprefix('sil_')}", v, counters["steps"])
                    last_sil = sstats
                updates_this_process += 1
                if anchor is not None:
                    astats["ppo_s"] = time.perf_counter() - tu_ppo
                    for k in [k for k in (ustats or {}) if k.startswith("anchor_")]:  # not in updates.csv (new columns
                        astats[k.removeprefix("anchor_")] = ustats.pop(k)  # would start updates.<i>.csv): anchor.csv
                model.eval()
                if ustats is None:  # skipped (logged, dumped): model and optimiser are the pre-update ones
                    skipped, ustats = True, {}
                    rms.load_state_dict(rms_prev)
                else:
                    if is_cuda and adv_np is None:
                        vt = torch.var(ret_t, correction=0)
                        ustats["explained_var"] = float("nan") if float(vt) == 0.0 else float(
                            1.0 - torch.var(ret_t - vals_t, correction=0) / vt)
                        ustats["adv_std"] = float(adv_t.std(correction=0))
                        ustats["ret_mean"] = float(ret_t.mean())
                    else:
                        ustats["explained_var"] = explained_variance(vals_np, ret_np)
                        ustats["adv_std"] = float(adv_np.std())
                        ustats["ret_mean"] = float(ret_np.mean())
                    for k, v in pool_stats(chunks).items():  # TensorBoard only: updates.csv keeps its columns
                        log.tb.add_scalar(f"pool/{k}", v, counters["steps"])
                    ustats.update(wstats)
            if pin_slot is not None:
                pinned_buf.mark_done(pin_slot)
            if skipped:  # counted in counters["nonfinite_skipped"] by the guard
                pool_lags.clear()  # the skipped batch's pool statistics do not enter the next update's
                pool_rho.clear()
            update_times.append(time.perf_counter() - tu)
            counters["update"] += 1
            broadcast()
            u = counters["update"]
            for k, v in ustats.items():
                log.tb.add_scalar(f"loss/{k}", v, counters["steps"])
            if a.health_every > 0 and u % a.health_every == 0 and health_obs is not None and not skipped and ustats:
                for hk, hv in actor_health_metrics(model, health_obs).items():
                    log.tb.add_scalar(f"health/{hk}", hv, counters["steps"])
            if anchor is not None and astats:
                for k, v in astats.items():
                    if isinstance(v, (int, float)) and np.isfinite(v):
                        log.tb.add_scalar(f"anchor/{k}", v, counters["steps"])
                top = astats.get("top") or []
                log.row("anchor", {**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in astats.items()
                                      if k != "top"}, "update": u, "steps": counters["steps"], "coef": a.anchor_coef,
                                   "top": "; ".join(f"{k}={v:.4f}/{n}" for v, k, n in top)}, cols=ANCHOR_COLS)
                if u % a.log_every == 0:
                    log.msg(f"anchor u{u}: mastered {astats['mastered']}/{astats['families']} (grace "
                            f"{astats['in_grace']}), teachers {astats['teachers']}, batch families "
                            f"{astats['batch_families']} rows {astats['rows']}/{astats['tagged_rows']}, kl_pre "
                            f"{astats.get('kl_pre', float('nan')):.4f} kl {astats.get('kl', float('nan')):.4f} coef "
                            f"{a.anchor_coef}" + (" top " + ", ".join(f"{k} {v:.4f} ({n})" for v, k, n in top[:3])
                                                  if top else ""))
            if u % a.log_every == 0:
                now = time.time()
                dt = now - t_last_log
                sps = (counters["steps"] - steps_last_log) / dt
                fps = (counters["frames"] - frames_last_log) / dt
                t_last_log, steps_last_log, frames_last_log = now, counters["steps"], counters["frames"]
                eps = win_eps
                tas_eps = [e for e in eps if e["kind"] == "tas"]
                row = {"update": u, "steps": counters["steps"], "frames": counters["frames"],
                       "wall_s": round(counters["wall_s"] + now - t_start, 1), "steps_per_s": round(sps, 1),
                       "frames_per_s": round(fps, 1), "frontier": cu.frontier,
                       "frontier_sector": int(starts.sector[starts.index_of(cu.frontier)]),
                       "band_success": float(np.mean(cu.outcomes)) if cu.outcomes else float("nan"),
                       "band_n": len(cu.outcomes), "episodes": len(eps),
                       "band_finish": float(np.mean(cu.finishes)) if cu.finishes else float("nan"),
                       "gate_blocked": cu.gate_blocked,
                       "ret_mean": float(np.mean([e["ret"] for e in eps])) if eps else float("nan"),
                       "ret_tas": float(np.mean([e["ret"] for e in tas_eps])) if tas_eps else float("nan"),
                       "ret_respawn": float(np.mean([e["ret"] for e in eps if e["kind"] == "respawn"])) if any(e["kind"] == "respawn" for e in eps) else float("nan"),
                       "success_cp_tas": float(np.mean([e["success_cp"] for e in tas_eps])) if tas_eps else float("nan"),
                       "finish_tas": float(np.mean([e["finish"] for e in tas_eps])) if tas_eps else float("nan"),
                       "deaths": sum(e["end"] == "BallOff" for e in eps), "finishes": sum(e["finish"] for e in eps),
                       "stalls": sum(e["end"] == "stall" for e in eps), "caps": sum(e["end"] == "cap" for e in eps),
                       "camera_off_quarter": sum(e["end"] == "camera_off_quarter" for e in eps),
                       "invalid_runs": counters.get("invalid_runs", 0),
                       "speed_mean": float(np.nanmean([e.get("speed", np.nan) for e in eps])) if eps else float("nan"),
                       "runs": len(win_runs), "finish_runs": sum(r["end_reason"] == "LevelFinish" for r in win_runs),
                       "sr_ms_min": min([r["sr_ms"] for r in win_runs if r["end_reason"] == "LevelFinish" and r["sr_ms"]], default=None),
                       "sr_ms_k0_min": min([r["sr_ms"] for r in win_runs if r["end_reason"] == "LevelFinish" and r["sr_ms"] and not r["start_frame"]], default=None),
                       "k_p10": float(np.percentile([e["start_frame"] for e in tas_eps], 10)) if tas_eps else None,
                       "k_p50": float(np.percentile([e["start_frame"] for e in tas_eps], 50)) if tas_eps else None,
                       "k0_eps": sum(e["start_frame"] == 0 for e in tas_eps),
                       "update_s": round(float(np.mean(update_times)), 3), "collect_s": round(float(np.mean(collect_times)), 3),
                       "reset_frac": round(float(np.mean(reset_frac)), 3) if reset_frac else None,
                       "dropped_chunks": counters["dropped_chunks"], "worker_restarts": counters["worker_restarts"],
                       "nonfinite_skipped": counters["nonfinite_skipped"],
                       "best_sr_k0": best["sr_ms_k0"], "best_sr_any": best["sr_ms_any"]}
                for s in range(1, 5):
                    d = [e for e in eps if e["end"] == "BallOff" and e["end_sector"] == s]
                    row[f"deaths_s{s}"] = len(d)
                for b in range(0, 12):
                    if by_bin.get(b):
                        row[f"cp_bin{b}"] = round(float(np.mean([x[0] for x in by_bin[b]])), 3)
                        row[f"fin_bin{b}"] = round(float(np.mean([x[1] for x in by_bin[b]])), 3)
                for s in range(1, 5):
                    if by_sector.get(s):
                        row[f"cp_sec{s}"] = round(float(np.mean([x[0] for x in by_sector[s]])), 3)
                        row[f"fin_sec{s}"] = round(float(np.mean([x[1] for x in by_sector[s]])), 3)
                for s in range(1, 5):
                    if by_rest.get(s):
                        row[f"rest_cp_sec{s}"] = round(float(np.mean([x[0] for x in by_rest[s]])), 3)
                        row[f"rest_n_sec{s}"] = len(by_rest[s])
                    if by_rsp_sector.get(s):
                        row[f"rsp_cp_sec{s}"] = round(float(np.mean([x[0] for x in by_rsp_sector[s]])), 3)
                        row[f"rsp_n_sec{s}"] = len(by_rsp_sector[s])
                row.update({f"u_{k}": round(v, 5) for k, v in ustats.items()})
                log.row("updates", row, cols=UPDATE_COLS + [c for c in row if c not in UPDATE_COLS])
                for k, v in row.items():
                    if isinstance(v, (int, float)) and v is not None and np.isfinite(v):
                        log.tb.add_scalar(f"train/{k}", v, counters["steps"])
                n_skip = sum(bool(e.get("respawn_skipped")) for e in eps)
                log.tb.add_scalar("train/respawn_skipped", n_skip, counters["steps"])
                for be in sorted({e.get("backend", a.backend) for e in eps}):
                    be_eps = [e for e in eps if e.get("backend", a.backend) == be]
                    be_tas = [e for e in be_eps if e["kind"] == "tas"]
                    sk = f"steps_{be}"
                    be_sps = (counters.get(sk, 0) - last_be_steps.get(be, 0)) / dt
                    last_be_steps[be] = counters.get(sk, 0)
                    log.tb.add_scalar(f"train_{be}/steps_per_s", be_sps, counters["steps"])
                    log.tb.add_scalar(f"train_{be}/episodes", len(be_eps), counters["steps"])
                    log.tb.add_scalar(f"train_{be}/ret_mean", float(np.mean([e["ret"] for e in be_eps])), counters["steps"])
                    if be_tas:
                        log.tb.add_scalar(f"train_{be}/success_cp_tas", float(np.mean([e["success_cp"] for e in be_tas])),
                                          counters["steps"])
                        log.tb.add_scalar(f"train_{be}/finish_tas", float(np.mean([e["finish"] for e in be_tas])),
                                          counters["steps"])
                    log.tb.add_scalar(f"train_{be}/deaths", sum(e["end"] == "BallOff" for e in be_eps), counters["steps"])
                    log.tb.add_scalar(f"train_{be}/dropped_chunks", counters.get(f"dropped_{be}", 0), counters["steps"])
                    log.tb.add_scalar(f"train_{be}/dropped_step_frac",
                                      counters.get(f"dropped_steps_{be}", 0) / max(counters.get(sk, 0), 1), counters["steps"])
                if a.split_k:
                    sp_rows = [x for e in eps for x in (e.get("splits") or [])]
                    if sp_rows:
                        log.tb.add_scalar("split/ratio_mean", float(np.mean([x[1] / max(x[2], 1e-3) for x in sp_rows])),
                                          counters["steps"])
                        log.tb.add_scalar("split/bonus_mean", float(np.mean([x[3] for x in sp_rows])), counters["steps"])
                if a.gates:
                    for name in json.loads(a.gates):
                        hits = sum(f"gate:{name}" in (e.get("probes") or []) for e in eps)
                        log.tb.add_scalar(f"gate/{name}_hits", hits, counters["steps"])
                        log.tb.add_scalar(f"gate/{name}_hit_rate", hits / max(len(eps), 1), counters["steps"])
                if a.zones or a.wall_push_rate:
                    # TensorBoard only (a new updates.csv column would start updates.<i>.csv); per episode in episodes*.csv
                    n_zone = sum(int(e.get("zone_entries") or 0) for e in eps)
                    log.tb.add_scalar("zone/entries", n_zone, counters["steps"])
                    log.tb.add_scalar("zone/entries_per_episode", n_zone / max(len(eps), 1), counters["steps"])
                    log.tb.add_scalar("zone/wall_push", float(sum((e.get("terms") or {}).get("wall_push", 0.0) for e in eps)),
                                      counters["steps"])
                if a.route_probes:
                    for name in json.loads(a.route_probes):
                        vis = [e for e in eps if name in (e.get("probes") or [])]
                        log.tb.add_scalar(f"route/{name}_visits", len(vis), counters["steps"])
                        log.tb.add_scalar(f"route/{name}_deaths", sum(e.get("death_probe") == name for e in eps),
                                          counters["steps"])
                        row[f"route_{name}_visits"] = len(vis)
                        row[f"route_{name}_deaths"] = sum(e.get("death_probe") == name for e in eps)
                if a.pool_ingest or counters.get("pool_refused"):
                    for k in ("pool_refused", "pool_dropped", "pool_dropped_steps"):
                        log.tb.add_scalar(f"pool/{k}", counters.get(k, 0), counters["steps"])
                if hub is not None:
                    idle = time.time() - remote_last[0]
                    log.tb.add_scalar("remote/alive", float(idle < 600), counters["steps"])
                    log.tb.add_scalar("remote/chunks_per_min", remote_chunks[0] * 60.0 / max(dt, 1e-9), counters["steps"])
                    remote_chunks[0] = 0
                    if idle >= 600 and not remote_warned[0]:
                        log.msg(f"WARNING remote: no remote chunks for {idle / 60:.0f} min (bridge down?)")
                        remote_warned[0] = True
                    elif idle < 600 and remote_warned[0]:
                        log.msg("remote: chunks arriving again")
                        remote_warned[0] = False
                    log.tb.add_scalar("remote/connections", len([c for c in hub.conns.values()]), counters["steps"])
                    log.tb.add_scalar("remote/chunks", hub.stats["chunks"], counters["steps"])
                    log.tb.add_scalar("remote/disconnects", hub.stats["disconnects"], counters["steps"])
                if tas_eps:
                    log.tb.add_histogram("curriculum/start_frame", np.array([e["start_frame"] for e in tas_eps]),
                                         counters["steps"])
                log.msg(f"u{u} steps {counters['steps']} sps {sps:.0f} frontier {cu.frontier} band {row['band_success']:.2f}"
                        f"/{row['band_n']} eps {len(eps)} cp {row['success_cp_tas']:.2f} fin {row['finish_tas']:.2f} "
                        f"ret {row['ret_mean']:.2f} deaths {row['deaths']} stalls {row['stalls']} fin_runs {row['finish_runs']} "
                        f"sr_min {row['sr_ms_min']} ent {ustats.get('entropy', float('nan')):.3f} "
                        f"kl {ustats.get('approx_kl', float('nan')):.4f} ev {ustats.get('explained_var', float('nan')):.2f} "
                        f"upd {row['update_s']}s reset {row['reset_frac']} rsp_skip {n_skip}"
                        + (f" demo_acc {ustats['demo_acc']:.2f}" if "demo_acc" in ustats else "")
                        + (f" sil {last_sil.get('sil_size', 0)} +{last_sil.get('sil_added', 0)} w {last_sil.get('sil_w', float('nan')):.2f}"
                           if sil is not None and last_sil else "")
                        + (f" wait {np.mean(wait_hist):.2f}s" if wait_hist else "")
                        + (" drops " + ",".join(f"{k}={v}" for k, v in sorted(drop_hist.items())) if drop_hist else "")
                        + (f" nonfinite_skipped {row['nonfinite_skipped']}" if row["nonfinite_skipped"] else ""))
                if wait_hist:
                    log.tb.add_scalar("train/collect_wait_s", float(np.mean(wait_hist)), counters["steps"])
                drop_hist.clear()
                wait_hist.clear()
                log.flush()
                win_eps, win_runs = [], []
            if u % a.ckpt_every == 0:
                save_ckpt()
            if guard is not None and u % 5 == 0:
                auto_rollback()
    except NonFiniteError as e:
        log.msg(f"STOPPED by the non-finite guard: {e}")
        raise
    finally:
        log.msg("stopping workers")
        if gpusim_env is not None and hasattr(gpusim_env, "close"):
            gpusim_env.close()
        if vecenv_pool is not None and hasattr(vecenv_pool, "close"):
            vecenv_pool.close()
        if hub is not None:
            hub.close()
        for q in ctrl_qs:
            try:
                q.put({"cmd": "stop"})
            except Exception:  # noqa: BLE001
                pass
        deadline = time.time() + 120
        closed = set()
        while time.time() < deadline and len(closed) < len(procs):
            try:
                m = in_q.get(timeout=5)
            except queue.Empty:
                if all(not p.is_alive() for p in procs):
                    break
                continue
            for r in m.get("runs", []):
                try:
                    handle_run(r)
                except Exception:  # noqa: BLE001
                    pass
            if m.get("closed") or "fatal" in m:
                closed.add(m["wid"])
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        if not a.fake and not use_native_worker and a.backend == "retail":
            st = stop_copies(names, log.msg)
            if st:
                log.msg(f"stopped leftover game processes: {st}")
        try:
            save_ckpt(sync=True)
        except Exception as e:  # noqa: BLE001
            log.msg(f"final checkpoint failed: {e}")
        _ckpt_executor.shutdown(wait=True)
        log.msg(f"stopped at update {counters['update']}, steps {counters['steps']}")
        log.flush()
        for q in ctrl_qs + [data_q]:  # unread messages (e.g. to dead workers) must not block the exit
            q.cancel_join_thread()
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit as e:  # a refusal after the hub / workers started must not leave a learner hanging
        import os as _os
        print(e, file=sys.stderr, flush=True) if e.code not in (None, 0) and not isinstance(e.code, int) else None
        sys.stdout.flush()
        _os._exit(e.code if isinstance(e.code, int) else 1)
    raise SystemExit(rc)
