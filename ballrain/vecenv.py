"""Vector environments over N game copies (runtime/train-00 .. train-(N-1)), one copy per sub-env.

make_vec_env(config, n) returns a gymnasium.vector env (async: one worker process per copy, so
feature computation runs in parallel; sync: everything in this process). make_sb3_vec_env returns a
stable-baselines3 SubprocVecEnv / DummyVecEnv. Copies must exist (instances.create_training_copies).

With config.warm_pool every sub-env owns two copies (train-2i, train-2i+1) and pre-launches its next game
process on the idle one (ballrain.env), so n envs need 2n copies (8 copies: n = 4).
TAS start states / curriculum (ballrain.curriculum): the trainer keeps one ReverseCurriculum, feeds it the
outcomes (curriculum.episode_outcome(info) of every finished episode) and pushes its state to the envs:
venv.call("set_start_state", state) (gymnasium) or venv.env_method("set_start_state", state) (SB3).
"""
from __future__ import annotations

import copy as _copy
import ctypes
from dataclasses import asdict, is_dataclass
from functools import partial
import json
import os
from pathlib import Path
import time
import uuid

import gymnasium as gym
import numpy as np

from . import instances
from .env import BallanceEnv, EnvConfig


def _make(config: EnvConfig, copy_name, launcher_factory=None, seed=None):
    cfg = _copy.deepcopy(config)
    if isinstance(copy_name, tuple):  # warm pool: (copy, warm_copy)
        cfg.copy, cfg.warm_copy = copy_name
    else:
        cfg.copy = copy_name
    if seed is not None and cfg.curriculum is not None:
        cfg.curriculum = dict(cfg.curriculum, seed=seed)
    if seed is not None:
        cfg.seed = seed
    launcher = launcher_factory() if launcher_factory is not None else None
    return BallanceEnv(cfg, launcher=launcher)


def env_fns(config: EnvConfig, n: int, copies=None, launcher_factory=None, seed: int | None = None):
    per = 2 if config.warm_pool else 1
    names = list(copies) if copies is not None else instances.training_copy_names(per * n)
    if len(names) != per * n or len(set(names)) != per * n:
        raise ValueError(f"need {per * n} distinct copies, got {names}")
    if per == 2:
        names = [(names[2 * i], names[2 * i + 1]) for i in range(n)]
    return [partial(_make, config, name, launcher_factory, None if seed is None else seed + i)
            for i, name in enumerate(names)]


def make_vec_env(config: EnvConfig, n: int = 8, copies=None, backend: str = "async", launcher_factory=None,
                 seed: int | None = None, **native_kwargs):
    if backend in ("native", "shm"):
        use_shm = bool(native_kwargs.pop("use_shm", True))
        if native_available():
            try:
                return NativeVecEnv(config, n=n, copies=copies, use_shm=use_shm, seed=seed, **native_kwargs)
            except Exception:
                if native_kwargs.get("strict_native"):
                    raise
        backend = "async"
    fns = env_fns(config, n, copies, launcher_factory, seed)
    if backend == "sync":
        return gym.vector.SyncVectorEnv(fns)
    if backend == "async":
        return gym.vector.AsyncVectorEnv(fns, context="spawn")
    raise ValueError(f"unknown backend {backend!r}")


def make_sb3_vec_env(config: EnvConfig, n: int = 8, copies=None, subproc: bool = True, launcher_factory=None,
                     seed: int | None = None):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    fns = env_fns(config, n, copies, launcher_factory, seed)
    return SubprocVecEnv(fns, start_method="spawn") if subproc else DummyVecEnv(fns)


# ----------------------------------------------------------------------------
# Native C++ library (ballrain_vecenv) + SHM VectorEnv + Batched GPU Policy
# ----------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_NATIVE_LIB = None
_NATIVE_LOAD_ERR: Exception | None = None

_C_VOID_P = ctypes.c_void_p
_C_CHAR_P = ctypes.c_char_p
_C_F64_P = ctypes.POINTER(ctypes.c_double)
_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U32_P = ctypes.POINTER(ctypes.c_uint32)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)


def _find_native_lib_path() -> Path | None:
    env_p = os.environ.get("BALLRAIN_VECENV_LIB")
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p
    ext = ".dll" if os.name == "nt" else ".so"
    for build_sub in ("native-Release", "native-RelWithDebInfo", "native-Debug", "native"):
        p = _REPO_ROOT / "build" / build_sub / f"ballrain_vecenv{ext}"
        if p.is_file():
            return p
    return None


def _load_native_dll():
    global _NATIVE_LIB, _NATIVE_LOAD_ERR
    if _NATIVE_LIB is not None:
        return _NATIVE_LIB
    if _NATIVE_LOAD_ERR is not None:
        raise _NATIVE_LOAD_ERR
    path = _find_native_lib_path()
    if path is None:
        _NATIVE_LOAD_ERR = RuntimeError("ballrain_vecenv shared library not found; build native/ first")
        raise _NATIVE_LOAD_ERR
    try:
        lib = ctypes.CDLL(str(path))
        lib.br_last_error.argtypes = []
        lib.br_last_error.restype = _C_CHAR_P

        lib.br_fx_create.argtypes = [_C_CHAR_P, ctypes.c_int32]
        lib.br_fx_create.restype = _C_VOID_P
        lib.br_fx_destroy.argtypes = [_C_VOID_P]
        lib.br_fx_destroy.restype = None
        lib.br_fx_size.argtypes = [_C_VOID_P]
        lib.br_fx_size.restype = ctypes.c_int32
        lib.br_fx_offset.argtypes = [_C_VOID_P, _C_CHAR_P]
        lib.br_fx_offset.restype = ctypes.c_int32
        lib.br_fx_reset_episode.argtypes = [_C_VOID_P, ctypes.c_int32]
        lib.br_fx_reset_episode.restype = ctypes.c_int32
        lib.br_fx_enable_pickups.argtypes = [_C_VOID_P, ctypes.c_int32, _C_CHAR_P]
        lib.br_fx_enable_pickups.restype = ctypes.c_int32
        lib.br_fx_set_conformal.argtypes = [
            _C_VOID_P,
            _C_F64_P, _C_F64_P, _C_F64_P, _C_I64_P, ctypes.c_uint64,
            _C_F64_P, _C_F64_P, _C_F64_P, _C_I64_P, ctypes.c_uint64,
            _C_F64_P, _C_F64_P, ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.br_fx_set_conformal.restype = ctypes.c_int32
        lib.br_fx_merge_level_stream.argtypes = [_C_VOID_P, _C_U8_P, ctypes.c_uint64]
        lib.br_fx_merge_level_stream.restype = ctypes.c_int32
        lib.br_fx_update_obs.argtypes = [_C_VOID_P, _C_U8_P, ctypes.c_uint64]
        lib.br_fx_update_obs.restype = ctypes.c_int32
        lib.br_fx_compute.argtypes = [_C_VOID_P, _C_F32_P, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32]
        lib.br_fx_compute.restype = ctypes.c_int32

        lib.br_shm_create.argtypes = [_C_CHAR_P, ctypes.c_uint32, ctypes.c_uint32]
        lib.br_shm_create.restype = _C_VOID_P
        lib.br_shm_destroy.argtypes = [_C_VOID_P]
        lib.br_shm_destroy.restype = None
        lib.br_shm_slot_name.argtypes = [_C_VOID_P, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]
        lib.br_shm_slot_name.restype = ctypes.c_int32
        lib.br_shm_channel_open.argtypes = [_C_VOID_P, ctypes.c_uint32]
        lib.br_shm_channel_open.restype = _C_VOID_P
        lib.br_shm_channel_close.argtypes = [_C_VOID_P]
        lib.br_shm_channel_close.restype = None
        lib.br_shm_channel_wait_hello.argtypes = [_C_VOID_P, ctypes.c_double, _C_U32_P, _C_U32_P]
        lib.br_shm_channel_wait_hello.restype = ctypes.c_int32
        lib.br_shm_channel_wait_obs.argtypes = [_C_VOID_P, ctypes.c_double, _C_U8_P, ctypes.c_uint32, _C_U32_P]
        lib.br_shm_channel_wait_obs.restype = ctypes.c_int32
        lib.br_shm_channel_send_act.argtypes = [
            _C_VOID_P, _C_F32_P, _C_U32_P, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint16, ctypes.c_uint32,
        ]
        lib.br_shm_channel_send_act.restype = ctypes.c_int32

        lib.br_vecenv_create.argtypes = [_C_CHAR_P]
        lib.br_vecenv_create.restype = _C_VOID_P
        lib.br_vecenv_destroy.argtypes = [_C_VOID_P]
        lib.br_vecenv_destroy.restype = None
        lib.br_vecenv_n_envs.argtypes = [_C_VOID_P]
        lib.br_vecenv_n_envs.restype = ctypes.c_int32
        lib.br_vecenv_obs_size.argtypes = [_C_VOID_P]
        lib.br_vecenv_obs_size.restype = ctypes.c_int32
        lib.br_vecenv_shm_active.argtypes = [_C_VOID_P]
        lib.br_vecenv_shm_active.restype = ctypes.c_int32
        lib.br_vecenv_shm_name.argtypes = [_C_VOID_P, ctypes.c_char_p, ctypes.c_uint32]
        lib.br_vecenv_shm_name.restype = ctypes.c_int32
        lib.br_vecenv_set_conformal.argtypes = [
            _C_VOID_P,
            _C_F64_P, _C_F64_P, _C_F64_P, _C_I64_P, ctypes.c_uint64,
            _C_F64_P, _C_F64_P, _C_F64_P, _C_I64_P, ctypes.c_uint64,
            _C_F64_P, _C_F64_P, ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.br_vecenv_set_conformal.restype = ctypes.c_int32
        lib.br_vecenv_set_start_frames.argtypes = [_C_VOID_P, _C_I64_P, ctypes.c_uint64]
        lib.br_vecenv_set_start_frames.restype = ctypes.c_int32
        lib.br_vecenv_set_curriculum.argtypes = [_C_VOID_P, _C_CHAR_P]
        lib.br_vecenv_set_curriculum.restype = ctypes.c_int32
        lib.br_vecenv_set_version.argtypes = [_C_VOID_P, ctypes.c_int32]
        lib.br_vecenv_set_version.restype = ctypes.c_int32
        lib.br_vecenv_reset.argtypes = [
            _C_VOID_P, _C_F32_P, _C_I32_P, _C_I32_P, _C_I64_P, _C_U8_P, _C_U8_P, ctypes.c_int32,
        ]
        lib.br_vecenv_reset.restype = ctypes.c_int32
        lib.br_vecenv_reset_ex.argtypes = [
            _C_VOID_P, _C_F32_P, _C_I32_P, _C_I32_P, _C_I64_P, _C_U8_P, _C_U8_P, _C_I64_P, ctypes.c_int32,
        ]
        lib.br_vecenv_reset_ex.restype = ctypes.c_int32
        lib.br_vecenv_step.argtypes = [
            _C_VOID_P, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P, _C_U8_P,
            _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P, _C_I64_P, _C_F64_P, _C_I32_P, _C_U8_P, _C_U8_P,
        ]
        lib.br_vecenv_step.restype = ctypes.c_int32
        lib.br_vecenv_step_ex.argtypes = [
            _C_VOID_P, _C_I32_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P, _C_U8_P,
            _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P, _C_I64_P, _C_F64_P, _C_I32_P, _C_U8_P, _C_U8_P,
            _C_I64_P, _C_U8_P, _C_I64_P,
        ]
        lib.br_vecenv_step_ex.restype = ctypes.c_int32
        lib.br_vecenv_async_start.argtypes = [_C_VOID_P, ctypes.c_int32]
        lib.br_vecenv_async_start.restype = ctypes.c_int32
        lib.br_vecenv_async_poll.argtypes = [
            _C_VOID_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            _C_I32_P, _C_U8_P, _C_U8_P, _C_F32_P, _C_F32_P, _C_F32_P, _C_U8_P, _C_U8_P,
            _C_F32_P, _C_F32_P, _C_I32_P, _C_I32_P, _C_I64_P, _C_F64_P, _C_I32_P, _C_U8_P,
            _C_U8_P, _C_I64_P, _C_I64_P, _C_U8_P, _C_I64_P,
        ]
        lib.br_vecenv_async_poll.restype = ctypes.c_int32
        lib.br_vecenv_async_submit.argtypes = [_C_VOID_P, ctypes.c_int32, _C_I32_P, _C_I32_P]
        lib.br_vecenv_async_submit.restype = ctypes.c_int32
        lib.br_vecenv_drain_events.argtypes = [_C_VOID_P, _C_U32_P]
        lib.br_vecenv_drain_events.restype = _C_VOID_P
        lib.br_vecenv_close.argtypes = [_C_VOID_P]
        lib.br_vecenv_close.restype = None
        _NATIVE_LIB = lib
        return lib
    except Exception as exc:
        _NATIVE_LOAD_ERR = exc
        raise


def native_available() -> bool:
    try:
        _load_native_dll()
        return True
    except Exception:
        return False


def _native_error(lib) -> str:
    msg = lib.br_last_error()
    return msg.decode("utf-8", "replace") if msg else "native call failed"


def _serialize_feature_config(cfg) -> dict:
    d = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    for k in ("far_waypoints", "ref_speed_at"):
        if k in d and isinstance(d[k], tuple):
            d[k] = list(d[k])
    if d.get("path_source", "tas") == "tas":
        if not d.get("path_dir"):
            rp = _REPO_ROOT / "benchmarks" / "refpaths"
            if rp.is_dir():
                d["path_dir"] = str(rp)
        else:
            from .path import resolve_path_dir
            d["path_dir"] = str(resolve_path_dir(d["path_dir"]))
    if d.get("pickups") and not d.get("placements_dir"):
        pl = _REPO_ROOT / "benchmarks" / "placements"
        if pl.is_dir():
            d["placements_dir"] = str(pl)
    if d.get("reach"):
        if not d.get("reach_mech_dir"):
            rm = _REPO_ROOT / "ballrain" / "reach_mechanism_levels"
            if rm.is_dir():
                d["reach_mech_dir"] = str(rm)
        if not d.get("reach_dir"):
            fr = os.environ.get("BALLRAIN_FASTREACH_DIR")
            if fr and Path(fr).is_dir():
                d["reach_dir"] = fr
            else:
                for cand in (instances.runtime_dir() / "fastreach", _REPO_ROOT / "runtime" / "fastreach"):
                    if cand.is_dir():
                        d["reach_dir"] = str(cand)
                        break
    # Remove any keys unknown to C++ FeatureConfig::from_json cleanly.
    allowed = {
        "version", "camera", "pos_scale", "vel_scale", "angvel_scale", "absolute_position",
        "height_grid", "height_spacing", "height_clip", "height_up", "fan_dirs", "fan_step",
        "fan_max", "fan_rule", "fan_step_drop", "fan_drop", "fan_up", "mesh_edge", "rail_radius",
        "path_source", "path_dir", "path_sha256", "branch_dir", "branch_sha256",
        "path_lateral_scale", "path_back", "path_ahead", "path_margin", "path_reacquire",
        "waypoints", "waypoint_spacing", "far_waypoints", "ref_speed_at", "bodies", "body_radius",
        "dynamic_geometry", "counters", "score_counters", "hs_block", "follower_sources", "checkpoint_frames_scale",
        "clip", "reach", "reach_version", "reach_dir", "reach_mech_dir", "pickups", "pickup_scale",
        "placements_dir", "spin", "spin_vel_fade", "orient", "pressure", "pressure_scale",
    }
    if d.get("score_counters", True) is True:
        d.pop("score_counters", None)
    return {k: v for k, v in d.items() if k in allowed}


def _conformal_arrays_from_geo(geo):
    """Extract contiguous float64 arrays from LevelGeometry (preferring conformal_arrays() if present)."""
    if hasattr(geo, "conformal_arrays"):
        arrs = geo.conformal_arrays(dtype=np.float64)
        tri_a = np.ascontiguousarray(arrs["tris_A"], dtype=np.float64)
        tri_b = np.ascontiguousarray(arrs["tris_B"], dtype=np.float64)
        tri_c = np.ascontiguousarray(arrs["tris_C"], dtype=np.float64)
        tri_owner = np.ascontiguousarray(arrs["tris_owner"], dtype=np.int64)
        rail_a = np.ascontiguousarray(arrs["rails_A"], dtype=np.float64)
        rail_b = np.ascontiguousarray(arrs["rails_B"], dtype=np.float64)
        rail_c = np.ascontiguousarray(arrs["rails_C"], dtype=np.float64)
        rail_owner = np.ascontiguousarray(arrs["rails_owner"], dtype=np.int64)
        edge_s0 = np.ascontiguousarray(arrs["edges_S0"], dtype=np.float64)
        edge_s1 = np.ascontiguousarray(arrs["edges_S1"], dtype=np.float64)
    else:
        t = geo.tris
        r = geo.rails
        e = geo.edges
        tri_a = np.ascontiguousarray(t.A, dtype=np.float64)
        tri_b = np.ascontiguousarray(t.B, dtype=np.float64)
        tri_c = np.ascontiguousarray(t.C, dtype=np.float64)
        tri_owner = np.ascontiguousarray(t.owner, dtype=np.int64)
        rail_a = np.ascontiguousarray(r.A, dtype=np.float64)
        rail_b = np.ascontiguousarray(r.B, dtype=np.float64)
        rail_c = np.ascontiguousarray(r.C, dtype=np.float64)
        rail_owner = np.ascontiguousarray(r.owner, dtype=np.int64)
        edge_s0 = np.ascontiguousarray(e.S0, dtype=np.float64)
        edge_s1 = np.ascontiguousarray(e.S1, dtype=np.float64)
    key = 0
    return (tri_a, tri_b, tri_c, tri_owner, rail_a, rail_b, rail_c, rail_owner, edge_s0, edge_s1, key)


def _as_ptr(arr: np.ndarray, ptr_type):
    return arr.ctypes.data_as(ptr_type) if len(arr) > 0 else None


class NativeFeatureExtractor:
    """Thin ctypes wrapper around C++ FeatureExtractor (f6/f7/f8) for parity and direct extraction."""

    def __init__(self, cfg, level: int = 1, placements_dir: str | None = None):
        self._lib = _load_native_dll()
        fdict = _serialize_feature_config(cfg)
        if placements_dir:
            fdict["placements_dir"] = placements_dir
        self._handle = self._lib.br_fx_create(json.dumps(fdict).encode("utf-8"), int(level))
        if not self._handle:
            raise RuntimeError(_native_error(self._lib))
        self.size = int(self._lib.br_fx_size(self._handle))
        self._out = np.zeros(self.size, dtype=np.float32)

    def __del__(self):
        self.close()

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            self._handle = None
            self._lib.br_fx_destroy(h)

    def offset(self, block_name: str) -> int:
        return int(self._lib.br_fx_offset(self._handle, block_name.encode("utf-8")))

    def reset_episode(self, respawn: bool = False) -> None:
        if self._lib.br_fx_reset_episode(self._handle, 1 if respawn else 0) < 0:
            raise RuntimeError(_native_error(self._lib))

    def enable_pickups(self, level: int, placements_dir: str | None = None) -> None:
        pdir = placements_dir or str(_REPO_ROOT / "benchmarks" / "placements")
        if self._lib.br_fx_enable_pickups(self._handle, int(level), pdir.encode("utf-8")) < 0:
            raise RuntimeError(_native_error(self._lib))

    def set_conformal(self, geo) -> None:
        ta, tb, tc, to, ra, rb, rc, ro, es0, es1, key = _conformal_arrays_from_geo(geo)
        rc_val = self._lib.br_fx_set_conformal(
            self._handle,
            _as_ptr(ta, _C_F64_P), _as_ptr(tb, _C_F64_P), _as_ptr(tc, _C_F64_P), _as_ptr(to, _C_I64_P), len(to),
            _as_ptr(ra, _C_F64_P), _as_ptr(rb, _C_F64_P), _as_ptr(rc, _C_F64_P), _as_ptr(ro, _C_I64_P), len(ro),
            _as_ptr(es0, _C_F64_P), _as_ptr(es1, _C_F64_P), len(es0),
            key,
        )
        if rc_val < 0:
            raise RuntimeError(_native_error(self._lib))

    def merge_level_stream(self, lvl_bytes: bytes) -> int:
        buf = np.frombuffer(lvl_bytes, dtype=np.uint8)
        n = self._lib.br_fx_merge_level_stream(self._handle, _as_ptr(buf, _C_U8_P), len(buf))
        if n < 0:
            raise RuntimeError(_native_error(self._lib))
        return int(n)

    def update_obs(self, obs_bytes: bytes) -> None:
        buf = np.frombuffer(obs_bytes, dtype=np.uint8)
        if self._lib.br_fx_update_obs(self._handle, _as_ptr(buf, _C_U8_P), len(buf)) < 0:
            raise RuntimeError(_native_error(self._lib))

    def compute(self, own_cam_quarter: int = -1, collect_invisible: bool = False,
                out: np.ndarray | None = None) -> np.ndarray:
        dst = self._out if out is None else out
        if dst.dtype != np.float32 or not dst.flags["C_CONTIGUOUS"] or len(dst) < self.size:
            raise ValueError(f"out must be contiguous float32 of length >= {self.size}")
        rc = self._lib.br_fx_compute(
            self._handle, dst.ctypes.data_as(_C_F32_P), len(dst),
            int(own_cam_quarter), 1 if collect_invisible else 0,
        )
        if rc < 0:
            raise RuntimeError(_native_error(self._lib))
        return dst.copy() if out is None else dst


_EP_END_NAMES = {
    1: "BallOff",
    2: "LevelFinish",
    3: "GameOver",
    4: "truncated",
    5: "camera_off_quarter",
    6: "stall",
    7: "cap",
    8: "zone_terminal",
    9: "slow_fail",
    10: "gate_truncate",
    11: "error",
}


def _resolve_starts_pack(config: EnvConfig, starts_pack_path: str | None, starts_pack_sha256: str,
                         want_pickups: bool) -> tuple[str, str, list]:
    """Ensure a starts pack exists when config.start_record is set, and return (path, sha256, record_pickups)."""
    import hashlib
    record_pickups_list: list = []
    if starts_pack_path:
        p = Path(starts_pack_path)
        sha = starts_pack_sha256 or hashlib.sha256(p.read_bytes()).hexdigest()
        return str(p), sha, record_pickups_list
    if not getattr(config, "start_record", None):
        return "", "", record_pickups_list
    from .curriculum import TasStarts
    from .pool.task import export_starts_pack
    ts = TasStarts(config.start_record, camera_tol=None)
    ts.camera()
    cache_dir = instances.runtime_dir() / "cache" / "starts_packs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rec_sha = str(ts.meta.get("record_sha256") or "")
    idx_file = cache_dir / f"{ts.record}.json"
    pack_path = None
    pack_sha = ""
    if idx_file.is_file():
        try:
            meta = json.loads(idx_file.read_text(encoding="utf-8"))
            cand = Path(meta.get("path", ""))
            if meta.get("record_sha256") == rec_sha and cand.is_file():
                pack_path = cand
                pack_sha = str(meta["sha256"])
        except Exception:
            pack_path = None
    if pack_path is None:
        pack_sha, pack_path = export_starts_pack(ts.dir, cache_dir)
        idx_file.write_text(json.dumps({"record_sha256": rec_sha, "sha256": pack_sha, "path": str(pack_path)}),
                            encoding="utf-8")
    if want_pickups:
        from .pickups import record_pickups
        record_pickups_list = [[int(f), str(n)] for f, n in record_pickups(ts.dir, int(config.level))]
    return str(pack_path), pack_sha, record_pickups_list


def _extract_worker_cfg(worker_spec, extra_cfg: dict) -> dict:
    """Build the C++ WorkerRolloutCfg JSON dict from a WorkerSpec / dict and keyword overrides."""
    w: dict = {}
    keys = (
        "wid", "cap_mult", "cap_extra_s", "stall_s", "respawn_stall_s", "stall_progress",
        "stall_terminal", "stall_extra", "stall_compensate", "stall_speed", "stall_max_s",
        "gamma", "zone_stall_exempt", "gates", "zones", "zone_rearm", "wall_push_rate",
        "wall_push_everywhere", "wall_gap", "wall_max_ny", "wall_min_rise", "wall_push_cos",
        "wall_max_progress", "route_probes", "split_k", "split_min_ref_s", "split_rest_allow_s",
        "split_extra", "slow_fail", "rail_gate", "p_early_respawn", "respawn_level_starts",
        "skip_respawn_from_sector", "counter_rand", "prune", "trace_sample", "start_tags",
        "copy_names", "version",
    )
    if worker_spec is not None:
        src = worker_spec if isinstance(worker_spec, dict) else {
            k: getattr(worker_spec, k) for k in keys if hasattr(worker_spec, k)
        }
        for k in keys:
            if k in src and src[k] is not None:
                w[k] = src[k]
    for k in keys:
        if k in extra_cfg and extra_cfg[k] is not None:
            w[k] = extra_cfg[k]
    return w


class NativeVecEnv:
    """Multi-worker C++ SHM VectorEnv pool writing directly into pinned contiguous rollout buffers."""

    def __init__(
        self,
        config: EnvConfig,
        n: int = 8,
        copies=None,
        use_shm: bool = True,
        seed: int | None = None,
        run_root: str | None = None,
        hl_binary: str | None = None,
        hl_root: str | None = None,
        affinity_mask: int | None = None,
        starts_pack_path: str | None = None,
        starts_pack_sha256: str = "",
        start_frames: list[int] | None = None,
        reward_config=None,
        zone_wall: dict | None = None,
        stall_hard_limit: int = 0,
        stall_window: int = 0,
        stall_progress: float = 1.0,
        own_cam_quarter: int = -1,
        conformal_geo=None,
        use_pinned: bool = True,
        worker_spec=None,
        **extra_cfg,
    ):
        self._lib = _load_native_dll()
        self.num_envs = int(n)
        self.config = config
        if run_root is None:
            run_root = str(instances.runtime_dir() / "native_vecenv" / f"p{os.getpid()}")

        hl_cfg = getattr(config, "headless", None) or {}
        if not isinstance(hl_cfg, dict):
            hl_cfg = asdict(hl_cfg) if is_dataclass(hl_cfg) else dict(hl_cfg)
        if hl_binary is None:
            hl_binary = hl_cfg.get("binary") or os.environ.get("BALLRAIN_HL_BIN", "")
        if hl_root is None:
            hl_root = hl_cfg.get("root") or os.environ.get("BALLRAIN_HL_ROOT", "")
        if not hl_binary:
            raise RuntimeError("BALLRAIN_HL_BIN or hl_binary must point to the headless binary")
        if not hl_root:
            hl_root = str(Path(hl_binary).resolve().parent)

        env_roots = []
        if copies:
            for c in copies:
                if os.path.isdir(str(c)):
                    env_roots.append(str(c))
                else:
                    cand = instances.runtime_dir() / str(c)
                    if cand.is_dir():
                        env_roots.append(str(cand))

        if affinity_mask is None:
            env_mask = os.environ.get("BALLRAIN_AFFINITY_MASK")
            affinity_mask = int(env_mask, 0) if env_mask else 0

        rew = reward_config if reward_config is not None else getattr(config, "reward", None)
        rew_dict = (asdict(rew) if is_dataclass(rew) else dict(rew)) if rew is not None else {"mode": config.mode}
        want_pickups = bool(getattr(config.features, "pickups", False) or rew_dict.get("pickup_shaping", 0.0))

        sp_path, sp_sha, rec_pickups = _resolve_starts_pack(
            config, starts_pack_path, starts_pack_sha256, want_pickups
        )

        worker_dict = _extract_worker_cfg(worker_spec, extra_cfg)
        if "copy_names" not in worker_dict:
            if copies and all(isinstance(c, str) for c in copies):
                worker_dict["copy_names"] = [str(c) for c in copies]
            else:
                worker_dict["copy_names"] = [f"hl-{i:02d}" for i in range(self.num_envs)]
        self._copy_names = list(worker_dict["copy_names"])
        while len(self._copy_names) < self.num_envs:
            self._copy_names.append(f"hl-{len(self._copy_names):02d}")
        self._wid = int(worker_dict.get("wid", 0))
        self._start_tags_enabled = bool(worker_dict.get("start_tags", False))
        self._pool_uid = uuid.uuid4().hex[:16]
        self._chunk_seq = 0
        self._closed = False
        self._closed_events: tuple[list[dict], list[dict]] = ([], [])
        self._ep_start_tags: dict[tuple[int, int], dict] = {}

        env_dict = {
            "level": int(config.level),
            "delta_ms": float(config.delta_ms),
            "action_repeat": int(config.action_repeat),
            "start_check": bool(extra_cfg.get("start_check", getattr(config, "start_check", True))),
            "world_actions": bool(config.world_actions),
            "repress_stale_keys": config.repress_stale_keys,
            "camera_quarter_tol": float(config.camera_quarter_tol),
            "camera_turn_grace_ms": float(config.camera_turn_grace_ms),
            "esc_frames": int(config.esc_frames),
            "mask_keys_while_paused": bool(config.mask_keys_while_paused),
            "pause_keys": int(config.pause_keys),
            "max_pause_frames": config.max_pause_frames,
            "max_episode_pause_frames": config.max_episode_pause_frames,
            "per_life": bool(extra_cfg.get("per_life", config.per_life)),
            "max_episode_frames": extra_cfg.get("max_episode_frames", config.max_episode_frames),
            "max_process_frames": extra_cfg.get("max_process_frames", config.max_process_frames),
            "idle_keys": int(config.idle_keys),
            "skip_tutorial": bool(config.skip_tutorial),
            "own_camera": bool(getattr(config, "own_camera", False)),
            "own_cam_quarter": int(own_cam_quarter),
            "collect_invisible": bool(getattr(config, "collect_invisible", False)),
            "auto_collect": bool(getattr(config, "auto_collect", False)),
            "collect_hold_arrows": bool(getattr(config, "collect_hold_arrows", False)),
            "collect_max_frames": int(getattr(config, "collect_max_frames", 1200)),
            "collect_chunk": int(getattr(config, "collect_chunk", 8)),
            "collect_margin_frames": int(getattr(config, "collect_margin_frames", 16)),
            "esc_requires_control": bool(getattr(config, "esc_requires_control", True)),
            "stall_hard_limit": int(stall_hard_limit),
            "stall_window": int(stall_window),
            "stall_progress": float(stall_progress),
        }
        if getattr(config, "collect_points", None) is not None:
            env_dict["collect_points"] = [[int(p[0]), float(p[1])] for p in config.collect_points]
        if getattr(config, "exclude_starts", None):
            env_dict["exclude_starts"] = [[int(r[0]), int(r[1])] for r in config.exclude_starts]
        if want_pickups:
            env_dict["pickups_dir"] = str(_REPO_ROOT / "benchmarks" / "placements")
        if zone_wall is not None:
            env_dict["zone_wall"] = zone_wall

        starts_cfg = {
            "curriculum": getattr(config, "curriculum", None),
            "rehearse_starts": getattr(config, "rehearse_starts", None),
            "rehearse_always": getattr(config, "rehearse_always", None),
            "p_rehearse": float(getattr(config, "p_rehearse", 0.0)),
            "rehearse_behind_frontier": bool(getattr(config, "rehearse_behind_frontier", False)),
            "rest_starts": getattr(config, "rest_starts", None),
            "p_rest": float(getattr(config, "p_rest", 0.0)),
            "record_pickups": rec_pickups,
        }

        eng_dict = {
            "binary": str(hl_binary),
            "root": str(hl_root),
            "ball_order": str(extra_cfg.get("ball_order") or hl_cfg.get("ball_order") or "ckid"),
            "log": bool(extra_cfg.get("log", hl_cfg.get("log", False))),
        }
        for hk in ("boot_ticks", "hidden_ticks", "reset_nmc", "reset_seed", "reset_frame",
                   "legacy_edit", "reset_precision", "orig_random"):
            if hk in hl_cfg and hl_cfg[hk] is not None:
                eng_dict[hk] = hl_cfg[hk]
        if "extra_env" in extra_cfg and extra_cfg["extra_env"]:
            eng_dict["extra_env"] = dict(extra_cfg["extra_env"])
        elif hl_cfg.get("extra_env"):
            eng_dict["extra_env"] = dict(hl_cfg["extra_env"])

        payload = {
            "n_envs": self.num_envs,
            "run_root": str(run_root),
            "env_roots": env_roots,
            "use_shm": bool(use_shm),
            "affinity_mask": int(affinity_mask),
            "auto_reset": bool(extra_cfg.get("auto_reset", True)),
            "seed": int(seed or 0),
            "starts_pack_path": sp_path,
            "starts_pack_sha256": sp_sha,
            "start_frames": [int(f) for f in (start_frames or [])],
            "starts_cfg": starts_cfg,
            "worker": worker_dict,
            "engine": eng_dict,
            "env": env_dict,
            "features": _serialize_feature_config(config.features),
            "reward": rew_dict,
        }

        self._handle = self._lib.br_vecenv_create(json.dumps(payload).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(_native_error(self._lib))

        self.obs_size = int(self._lib.br_vecenv_obs_size(self._handle))
        self.shm_active = bool(self._lib.br_vecenv_shm_active(self._handle))
        self.backend = "shm" if self.shm_active else "native-tcp"
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Discrete(9)

        if conformal_geo is not None:
            self.set_conformal_geometry(conformal_geo)

        self._use_pinned = bool(use_pinned)
        self._alloc_buffers()

    def _alloc_buffers(self) -> None:
        N, D = self.num_envs, self.obs_size
        torch_mod = None
        if self._use_pinned:
            try:
                import torch
                if torch.cuda.is_available():
                    torch_mod = torch
            except Exception:
                torch_mod = None
        self._torch = torch_mod

        def _buf(shape, np_dtype, torch_dtype=None):
            if torch_mod is not None and torch_dtype is not None:
                t = torch.empty(shape, dtype=torch_dtype, pin_memory=True)
                return t, t.numpy()
            arr = np.empty(shape, dtype=np_dtype)
            return None, arr

        td_f32 = torch_mod.float32 if torch_mod is not None else None
        td_f64 = torch_mod.float64 if torch_mod is not None else None
        td_i32 = torch_mod.int32 if torch_mod is not None else None
        td_i64 = torch_mod.int64 if torch_mod is not None else None
        td_u8 = torch_mod.uint8 if torch_mod is not None else None

        self.obs_tensor, self.obs_buf = _buf((N, D), np.float32, td_f32)
        self.trunc_obs_tensor, self.trunc_obs_buf = _buf((N, D), np.float32, td_f32)
        self.act_tensor, self.act_buf = _buf((N,), np.int32, td_i32)
        self.rew_tensor, self.rew_buf = _buf((N,), np.float32, td_f32)
        self.term_tensor, self.term_buf = _buf((N,), np.uint8, td_u8)
        self.trunc_tensor, self.trunc_buf = _buf((N,), np.uint8, td_u8)
        self.sr_buf = np.empty((N,), dtype=np.float32)
        self.s_buf = np.empty((N,), dtype=np.float32)
        self.sector_buf = np.empty((N,), dtype=np.int32)
        self.ball_type_buf = np.empty((N,), dtype=np.int32)
        self.frames_buf = np.empty((N,), dtype=np.int64)
        self.ep_ret_buf = np.empty((N,), dtype=np.float64)
        self.ep_steps_buf = np.empty((N,), dtype=np.int32)
        self.ep_end_buf = np.empty((N,), dtype=np.uint8)
        self.new_proc_buf = np.empty((N,), dtype=np.uint8)
        self.ok_buf = np.empty((N,), dtype=np.uint8)
        self.ep_id_buf = np.empty((N,), dtype=np.int64)
        self.past_cp_buf = np.empty((N,), dtype=np.uint8)
        self.step_frames_buf = np.empty((N,), dtype=np.int64)
        self.async_slot_ids_buf = np.empty((N,), dtype=np.int32)
        self.async_has_step_buf = np.empty((N,), dtype=np.uint8)
        self.async_has_obs_buf = np.empty((N,), dtype=np.uint8)
        self.async_next_ep_id_buf = np.empty((N,), dtype=np.int64)
        self.async_actions_buf = np.empty((N,), dtype=np.int32)
        self.obs_buf.fill(0.0)
        self.trunc_obs_buf.fill(0.0)

    def set_conformal_geometry(self, geo) -> None:
        ta, tb, tc, to, ra, rb, rc, ro, es0, es1, key = _conformal_arrays_from_geo(geo)
        res = self._lib.br_vecenv_set_conformal(
            self._handle,
            _as_ptr(ta, _C_F64_P), _as_ptr(tb, _C_F64_P), _as_ptr(tc, _C_F64_P), _as_ptr(to, _C_I64_P), len(to),
            _as_ptr(ra, _C_F64_P), _as_ptr(rb, _C_F64_P), _as_ptr(rc, _C_F64_P), _as_ptr(ro, _C_I64_P), len(ro),
            _as_ptr(es0, _C_F64_P), _as_ptr(es1, _C_F64_P), len(es0),
            key,
        )
        if res < 0:
            raise RuntimeError(_native_error(self._lib))

    def set_start_frames(self, frames: list[int]) -> None:
        arr = np.ascontiguousarray(frames, dtype=np.int64)
        if self._lib.br_vecenv_set_start_frames(self._handle, _as_ptr(arr, _C_I64_P), len(arr)) < 0:
            raise RuntimeError(_native_error(self._lib))

    def set_start_state(self, state: dict) -> None:
        """Push ReverseCurriculum.state_dict() + optional rehearse/rest overrides to C++ StartSampler."""
        payload = {}
        for k, v in state.items():
            if k == "bin_fail" and isinstance(v, dict):
                payload["bin_fail"] = {str(int(bk)): float(bv) for bk, bv in v.items()}
            elif k in ("frontier", "config", "rehearse_starts", "rehearse_always", "p_rehearse",
                       "rehearse_behind_frontier", "rest_starts", "p_rest", "p_level_start",
                       "weighted", "bin_frames", "bin_floor", "band", "recent", "step",
                       "advance_at", "min_episodes"):
                payload[k] = v
        if self._lib.br_vecenv_set_curriculum(self._handle, json.dumps(payload).encode("utf-8")) < 0:
            raise RuntimeError(_native_error(self._lib))

    set_curriculum = set_start_state

    def set_bin_fail(self, fail: dict) -> None:
        self.set_start_state({"bin_fail": fail})

    def set_version(self, version: int) -> None:
        if self._lib.br_vecenv_set_version(self._handle, int(version)) < 0:
            raise RuntimeError(_native_error(self._lib))

    def _drain_handle_events(self, h) -> tuple[list[dict], list[dict]]:
        n = ctypes.c_uint32(0)
        ptr = self._lib.br_vecenv_drain_events(h, ctypes.byref(n))
        if not ptr:
            raise RuntimeError(_native_error(self._lib))
        raw = ctypes.string_at(ptr, n.value).decode("utf-8")
        doc = json.loads(raw) if raw else {}
        for item in doc.get("start_tags") or ():
            if isinstance(item, (list, tuple)) and len(item) == 3:
                self._ep_start_tags[(int(item[0]), int(item[1]))] = item[2]
        return list(doc.get("episodes") or ()), list(doc.get("runs") or ())

    def drain_events(self) -> tuple[list[dict], list[dict]]:
        eps_pre, runs_pre = self._closed_events
        self._closed_events = ([], [])
        h = getattr(self, "_handle", None)
        if not h:
            return eps_pre, runs_pre
        eps, runs = self._drain_handle_events(h)
        if eps_pre:
            eps = eps_pre + eps
        if runs_pre:
            runs = runs_pre + runs
        return eps, runs

    def stop(self) -> None:
        """Stop workers and flush final run/episode events while keeping the handle drainable."""
        h = getattr(self, "_handle", None)
        if h and not getattr(self, "_closed", False):
            self._lib.br_vecenv_close(h)
            self._closed = True

    def reset_into(self, obs_out: np.ndarray | None = None, relaunch: bool = True):
        dst = self.obs_buf if obs_out is None else obs_out
        rc = self._lib.br_vecenv_reset_ex(
            self._handle,
            dst.ctypes.data_as(_C_F32_P),
            self.sector_buf.ctypes.data_as(_C_I32_P),
            self.ball_type_buf.ctypes.data_as(_C_I32_P),
            self.frames_buf.ctypes.data_as(_C_I64_P),
            self.ok_buf.ctypes.data_as(_C_U8_P),
            self.new_proc_buf.ctypes.data_as(_C_U8_P),
            self.ep_id_buf.ctypes.data_as(_C_I64_P),
            1 if relaunch else 0,
        )
        if rc < 0:
            raise RuntimeError(_native_error(self._lib))
        return dst, {
            "sector": self.sector_buf.copy(),
            "ball_type": self.ball_type_buf.copy(),
            "frames_done": self.frames_buf.copy(),
            "new_process": self.new_proc_buf.astype(bool),
            "episode_id": self.ep_id_buf.copy(),
        }

    def reset(self, *, seed: int | None = None, options=None):
        obs, info = self.reset_into()
        return obs.copy(), info

    def step_into(self, actions: np.ndarray, obs_out: np.ndarray | None = None,
                  trunc_obs_out: np.ndarray | None = None):
        if actions is not self.act_buf:
            np.copyto(self.act_buf, actions, casting="unsafe")
        dst_obs = self.obs_buf if obs_out is None else obs_out
        dst_tobs = self.trunc_obs_buf if trunc_obs_out is None else trunc_obs_out
        rc = self._lib.br_vecenv_step_ex(
            self._handle,
            self.act_buf.ctypes.data_as(_C_I32_P),
            dst_obs.ctypes.data_as(_C_F32_P),
            dst_tobs.ctypes.data_as(_C_F32_P),
            self.rew_buf.ctypes.data_as(_C_F32_P),
            self.term_buf.ctypes.data_as(_C_U8_P),
            self.trunc_buf.ctypes.data_as(_C_U8_P),
            self.sr_buf.ctypes.data_as(_C_F32_P),
            self.s_buf.ctypes.data_as(_C_F32_P),
            self.sector_buf.ctypes.data_as(_C_I32_P),
            self.ball_type_buf.ctypes.data_as(_C_I32_P),
            self.frames_buf.ctypes.data_as(_C_I64_P),
            self.ep_ret_buf.ctypes.data_as(_C_F64_P),
            self.ep_steps_buf.ctypes.data_as(_C_I32_P),
            self.ep_end_buf.ctypes.data_as(_C_U8_P),
            self.new_proc_buf.ctypes.data_as(_C_U8_P),
            self.ep_id_buf.ctypes.data_as(_C_I64_P),
            self.past_cp_buf.ctypes.data_as(_C_U8_P),
            self.step_frames_buf.ctypes.data_as(_C_I64_P),
        )
        if rc < 0:
            raise RuntimeError(_native_error(self._lib))
        return (
            dst_obs,
            self.rew_buf,
            self.term_buf.view(bool),
            self.trunc_buf.view(bool),
        )

    def step(self, actions):
        obs, rew, term, trunc = self.step_into(np.asarray(actions, dtype=np.int32))
        return obs.copy(), rew.copy(), term.copy(), trunc.copy(), {
            "sr_ms": self.sr_buf.copy(),
            "s": self.s_buf.copy(),
            "sector": self.sector_buf.copy(),
            "ball_type": self.ball_type_buf.copy(),
            "frames_done": self.frames_buf.copy(),
            "ep_ret": self.ep_ret_buf.copy(),
            "ep_steps": self.ep_steps_buf.copy(),
            "ep_end_code": self.ep_end_buf.copy(),
            "episode_id": self.ep_id_buf.copy(),
            "past_cp": self.past_cp_buf.astype(bool),
            "step_frames": self.step_frames_buf.copy(),
            "new_process": self.new_proc_buf.astype(bool),
            "final_observation": self.trunc_obs_buf.copy(),
        }

    def async_start(self, relaunch: bool = True) -> None:
        if self._lib.br_vecenv_async_start(self._handle, 1 if relaunch else 0) < 0:
            raise RuntimeError(_native_error(self._lib))

    def async_poll(self, min_ready: int = 1, coalesce_us: int = 400, timeout_ms: int = 50) -> int:
        rc = self._lib.br_vecenv_async_poll(
            self._handle,
            int(min_ready),
            int(coalesce_us),
            int(timeout_ms),
            self.async_slot_ids_buf.ctypes.data_as(_C_I32_P),
            self.async_has_step_buf.ctypes.data_as(_C_U8_P),
            self.async_has_obs_buf.ctypes.data_as(_C_U8_P),
            self.obs_buf.ctypes.data_as(_C_F32_P),
            self.trunc_obs_buf.ctypes.data_as(_C_F32_P),
            self.rew_buf.ctypes.data_as(_C_F32_P),
            self.term_buf.ctypes.data_as(_C_U8_P),
            self.trunc_buf.ctypes.data_as(_C_U8_P),
            self.sr_buf.ctypes.data_as(_C_F32_P),
            self.s_buf.ctypes.data_as(_C_F32_P),
            self.sector_buf.ctypes.data_as(_C_I32_P),
            self.ball_type_buf.ctypes.data_as(_C_I32_P),
            self.frames_buf.ctypes.data_as(_C_I64_P),
            self.ep_ret_buf.ctypes.data_as(_C_F64_P),
            self.ep_steps_buf.ctypes.data_as(_C_I32_P),
            self.ep_end_buf.ctypes.data_as(_C_U8_P),
            self.new_proc_buf.ctypes.data_as(_C_U8_P),
            self.ep_id_buf.ctypes.data_as(_C_I64_P),
            self.async_next_ep_id_buf.ctypes.data_as(_C_I64_P),
            self.past_cp_buf.ctypes.data_as(_C_U8_P),
            self.step_frames_buf.ctypes.data_as(_C_I64_P),
        )
        if rc < 0:
            raise RuntimeError(_native_error(self._lib))
        return int(rc)

    def async_submit(self, slot_ids, actions) -> None:
        k = len(slot_ids)
        if k <= 0:
            return
        s_arr = np.ascontiguousarray(slot_ids, dtype=np.int32)
        a_arr = np.ascontiguousarray(actions, dtype=np.int32)
        rc = self._lib.br_vecenv_async_submit(
            self._handle,
            int(k),
            s_arr.ctypes.data_as(_C_I32_P),
            a_arr.ctypes.data_as(_C_I32_P),
        )
        if rc < 0:
            raise RuntimeError(_native_error(self._lib))

    def close(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            try:
                if not getattr(self, "_closed", False):
                    self._lib.br_vecenv_close(h)
                    self._closed = True
                    eps, runs = self._drain_handle_events(h)
                    self._closed_events[0].extend(eps)
                    self._closed_events[1].extend(runs)
            finally:
                self._handle = None
                self._lib.br_vecenv_destroy(h)

    def __del__(self):
        self.close()


class BatchedCudaPolicy:
    """Batched CUDA CUDAGraph actor+critic inference with exact ppo.normalize_tensor parity & CPU fallback."""

    def __init__(self, model, rms: dict | None = None, device: str | None = None,
                 clip: float = 10.0, use_cudagraph: bool = True, exact_fp32: bool = True):
        import torch

        self.torch = torch
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.use_cudagraph = bool(use_cudagraph and self.is_cuda)
        self.clip = float(clip)
        if self.is_cuda and exact_fp32:
            torch.backends.cuda.matmul.allow_tf32 = False

        # Keep an isolated inference copy on self.device so learner updates never race.
        self.model = _copy.deepcopy(model).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.n_obs = int(self.model.pi[0].in_features)
        self._stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self._graphs = {}

        # Static GPU RMS normalization buffers updated in-place so captured CUDAGraphs stay valid.
        self._dm = torch.zeros(self.n_obs, dtype=torch.float32, device=self.device)
        self._di = torch.ones(self.n_obs, dtype=torch.float32, device=self.device)
        k = min(4, self.n_obs)
        self._dm4 = torch.zeros(k, dtype=torch.float64, device=self.device)
        self._di4 = torch.ones(k, dtype=torch.float64, device=self.device)
        if rms is not None:
            self.set_rms(rms)

    def set_rms(self, rms: dict) -> None:
        from .train.ppo import _rms_stats_device

        dm, di, dm4, di4, _, _ = _rms_stats_device(rms, self.device)
        with self.torch.no_grad():
            self._dm.copy_(dm)
            self._di.copy_(di)
            if self._dm4.numel() > 0:
                self._dm4.copy_(dm4)
                self._di4.copy_(di4)
        if self.is_cuda:
            self.torch.cuda.synchronize(self.device)

    def load_state_dict(self, state_dict: dict) -> None:
        with self.torch.no_grad():
            own = self.model.state_dict()
            for k, v in state_dict.items():
                own[k].copy_(v)
        if self.is_cuda:
            self.torch.cuda.synchronize(self.device)

    def _normalize_gpu(self, x):
        torch = self.torch
        out = (x.to(dtype=torch.float32) - self._dm).mul_(self._di).clamp_(-self.clip, self.clip)
        if self.n_obs > 0:
            k = min(4, self.n_obs)
            out[..., :k] = (
                x[..., :k].to(dtype=torch.float64).sub_(self._dm4).mul_(self._di4)
                .clamp_(-self.clip, self.clip).to(dtype=torch.float32)
            )
        return out

    def _get_graph(self, batch_size: int, greedy: bool, inv_temp: float):
        key = (int(batch_size), bool(greedy), float(inv_temp))
        entry = self._graphs.get(key)
        if entry is not None:
            return entry
        torch = self.torch
        B, D = int(batch_size), self.n_obs
        n_act = self.model.pi[-1].out_features
        pin = self.is_cuda
        x_pin = torch.empty((B, D), dtype=torch.float32, pin_memory=pin)
        x_gpu = torch.empty((B, D), dtype=torch.float32, device=self.device)
        out_gpu = torch.empty((3, B), dtype=torch.float32, device=self.device)
        out_pin = torch.empty((3, B), dtype=torch.float32, pin_memory=pin)
        logits_gpu = torch.empty((B, n_act), dtype=torch.float32, device=self.device)
        logits_pin = torch.empty((B, n_act), dtype=torch.float32, pin_memory=pin)

        def _forward_gpu():
            norm = self._normalize_gpu(x_gpu)
            logits = self.model.actor_logits(norm)
            val = self.model.v(norm).squeeze(-1)
            log_probs_t1 = torch.log_softmax(logits, dim=-1)
            if greedy:
                act = logits.argmax(dim=-1)
            else:
                scaled = logits if inv_temp == 1.0 else logits * inv_temp
                probs = torch.softmax(scaled, dim=-1)
                act = torch.multinomial(probs, 1).squeeze(-1)
            logp = log_probs_t1.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            out_gpu[0].copy_(act.to(torch.float32))
            out_gpu[1].copy_(logp)
            out_gpu[2].copy_(val)
            logits_gpu.copy_(logits)

        with torch.no_grad():
            with torch.cuda.stream(self._stream):
                for _ in range(3):
                    _forward_gpu()
            self._stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=self._stream):
                _forward_gpu()
            self._stream.synchronize()

        entry = {
            "graph": g,
            "event": torch.cuda.Event(),
            "x_pin": x_pin,
            "x_gpu": x_gpu,
            "out_gpu": out_gpu,
            "out_pin": out_pin,
            "out_pin_np": out_pin.numpy(),
            "logits_gpu": logits_gpu,
            "logits_pin": logits_pin,
        }
        self._graphs[key] = entry
        return entry

    def _run_batch(self, raw_obs, temperature: float = 1.0, greedy: bool = False):
        torch = self.torch
        is_t = isinstance(raw_obs, torch.Tensor)
        B = raw_obs.shape[0]
        inv_temp = 1.0 / float(temperature) if float(temperature) > 0.0 else 1.0

        if self.use_cudagraph:
            g = self._get_graph(B, greedy, inv_temp)
            if is_t and raw_obs.is_pinned():
                g["x_gpu"].copy_(raw_obs, non_blocking=True)
            else:
                if is_t:
                    g["x_pin"].copy_(raw_obs)
                else:
                    np.copyto(g["x_pin"].numpy(), np.asarray(raw_obs, dtype=np.float32))
                g["x_gpu"].copy_(g["x_pin"], non_blocking=True)
            g["graph"].replay()
            g["out_pin"].copy_(g["out_gpu"], non_blocking=True)
            if greedy:
                g["logits_pin"].copy_(g["logits_gpu"], non_blocking=True)
            ev = g["event"]
            ev.record()
            ev.synchronize()
            return g["out_pin_np"], g["logits_pin"]

        with torch.no_grad():
            x = raw_obs.to(device=self.device) if is_t else torch.as_tensor(
                np.asarray(raw_obs, dtype=np.float32), device=self.device
            )
            norm = self._normalize_gpu(x)
            logits = self.model.actor_logits(norm)
            val = self.model.v(norm).squeeze(-1)
            log_probs_t1 = torch.log_softmax(logits, dim=-1)
            if greedy:
                act = logits.argmax(dim=-1)
            else:
                probs = torch.softmax(logits if inv_temp == 1.0 else logits * inv_temp, dim=-1)
                act = torch.multinomial(probs, 1).squeeze(-1)
            logp = log_probs_t1.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            out_np = np.stack([act.cpu().numpy().astype(np.float32), logp.cpu().numpy(), val.cpu().numpy()], axis=0)
            return out_np, logits.cpu()

    def act_batch(self, raw_obs, temperature: float = 1.0, greedy: bool = False):
        out_np, _ = self._run_batch(raw_obs, temperature=temperature, greedy=greedy)
        return out_np[0].astype(np.int64), out_np[1].copy(), out_np[2].copy()

    def eval_logits_values(self, raw_obs):
        out_np, logits = self._run_batch(raw_obs, temperature=1.0, greedy=True)
        return logits.numpy().copy(), out_np[2].copy()

    def value_batch(self, raw_obs) -> np.ndarray:
        out_np, _ = self._run_batch(raw_obs, temperature=1.0, greedy=True)
        return out_np[2].copy()

    def act_padded(self, raw_obs, k: int, temperature: float = 1.0, greedy: bool = False):
        if not self.use_cudagraph:
            return self.act_batch(raw_obs[:k], temperature=temperature, greedy=greedy)
        out_np, _ = self._run_batch(raw_obs, temperature=temperature, greedy=greedy)
        return out_np[0, :k].astype(np.int64), out_np[1, :k].copy(), out_np[2, :k].copy()

    def value_padded(self, raw_obs, k: int) -> np.ndarray:
        if not self.use_cudagraph:
            return self.value_batch(raw_obs[:k])
        out_np, _ = self._run_batch(raw_obs, temperature=1.0, greedy=True)
        return out_np[2, :k].copy()


def collect_rollout(
    venv: NativeVecEnv,
    policy: BatchedCudaPolicy,
    steps: int,
    *,
    obs0: np.ndarray | None = None,
    temperature: float = 1.0,
    greedy: bool = False,
    wid: int | None = None,
    version: int | None = None,
) -> tuple[dict, np.ndarray]:
    """Collect `steps` transitions across `venv.num_envs` into pinned learner-ready arrays (#231 schema)."""
    import torch

    if version is not None:
        venv.set_version(int(version))
    N, T, D = venv.num_envs, int(steps), venv.obs_size
    if obs0 is None:
        obs_cur, _ = venv.reset_into()
    else:
        obs_cur = obs0
        np.copyto(venv.obs_buf, obs_cur)

    # Accumulate step-major in pinned memory, then permute to env-major contiguous (N*T, ...).
    raw_st = torch.empty((T, N, D), dtype=torch.float32, pin_memory=torch.cuda.is_available())
    act_st = np.empty((T, N), dtype=np.int64)
    logp_st = np.empty((T, N), dtype=np.float32)
    val_st = np.empty((T, N), dtype=np.float32)
    rew_st = np.empty((T, N), dtype=np.float32)
    term_st = np.empty((T, N), dtype=bool)
    trunc_st = np.empty((T, N), dtype=bool)
    tval_st = np.zeros((T, N), dtype=np.float32)
    ep_id_st = np.empty((T, N), dtype=np.int64)
    sector_st = np.empty((T, N), dtype=np.int32)
    ep_end_st = np.zeros((T, N), dtype=np.uint8)
    past_cp_st = np.zeros((T, N), dtype=bool)

    raw_st_np = raw_st.numpy()
    total_frames = 0

    obs_in = venv.obs_tensor if venv.obs_tensor is not None else venv.obs_buf
    for t in range(T):
        np.copyto(raw_st_np[t], venv.obs_buf)
        acts, logp, vals = policy.act_batch(obs_in, temperature=temperature, greedy=greedy)
        act_st[t] = acts
        logp_st[t] = logp
        val_st[t] = vals

        _, rew, term, trunc = venv.step_into(acts.astype(np.int32, copy=False))
        rew_st[t] = rew
        term_st[t] = term
        trunc_st[t] = trunc
        ep_end_st[t] = venv.ep_end_buf
        ep_id_st[t] = venv.ep_id_buf
        sector_st[t] = venv.sector_buf
        past_cp_st[t] = venv.past_cp_buf != 0
        total_frames += int(venv.step_frames_buf.sum())

        if np.any(trunc):
            tv = policy.value_batch(venv.trunc_obs_buf)
            tval_st[t, trunc] = tv[trunc]

    last_values = policy.value_batch(venv.obs_buf).astype(np.float32, copy=False)
    last_values = np.where(term_st[-1], np.float32(0.0), last_values)

    episodes, runs = venv.drain_events()
    use_wid = int(venv._wid if wid is None else wid)
    for e in episodes:
        e["wid"] = use_wid
        e["backend"] = venv.backend

    pin = torch.cuda.is_available()

    def _to_pinned_flat(arr_tn, dtype):
        t = torch.empty((N * T, *arr_tn.shape[2:]), dtype=dtype, pin_memory=pin)
        np.copyto(t.numpy().reshape(N, T, *arr_tn.shape[2:]), np.swapaxes(arr_tn, 0, 1))
        return t

    ep_id_nt = np.ascontiguousarray(np.swapaxes(ep_id_st, 0, 1))
    term_nt = np.ascontiguousarray(np.swapaxes(term_st, 0, 1))
    trunc_nt = np.ascontiguousarray(np.swapaxes(trunc_st, 0, 1))
    ep_end_nt = np.ascontiguousarray(np.swapaxes(ep_end_st, 0, 1))
    sector_nt = np.ascontiguousarray(np.swapaxes(sector_st, 0, 1))
    past_cp_nt = np.ascontiguousarray(np.swapaxes(past_cp_st, 0, 1))

    ep_tag_cache = getattr(venv, "_ep_start_tags", None)
    if ep_tag_cache is None:
        ep_tag_cache = {}
    if venv._start_tags_enabled:
        copy_to_slot = {name: idx for idx, name in enumerate(venv._copy_names)}
        for e in episodes:
            tag = e.get("start_tag")
            eid = e.get("episode_id")
            if tag is not None and eid is not None:
                s_idx = copy_to_slot.get(e.get("copy"))
                if s_idx is not None:
                    ep_tag_cache.setdefault((s_idx, int(eid)), tag)

    cseq = venv._chunk_seq
    venv._chunk_seq += 1
    chunks = []
    for i in range(N):
        end_idx = np.flatnonzero(term_nt[i] | trunc_nt[i])
        end_reasons = {
            int(idx): _EP_END_NAMES.get(int(ep_end_nt[i, idx]), "truncated")
            for idx in end_idx
        }
        c = {
            "len": T,
            "wid": use_wid,
            "copy": venv._copy_names[i],
            "worker_uid": f"{venv._pool_uid}-{i}",
            "chunk_seq": cseq,
            "episode_id": ep_id_nt[i],
            "terminated": term_nt[i],
            "truncated": trunc_nt[i],
            "end_reasons": end_reasons,
        }
        if venv._start_tags_enabled:
            tags_i = []
            ref_map = {}
            start_ref = np.full(T, -1, dtype=np.int16)
            for t_i in range(T):
                eid = int(ep_id_nt[i, t_i])
                tag = ep_tag_cache.get((i, eid))
                if tag is not None:
                    r_idx = ref_map.get(eid)
                    if r_idx is None:
                        r_idx = len(tags_i)
                        tags_i.append(tag)
                        ref_map[eid] = r_idx
                    start_ref[t_i] = r_idx
            c["start_tags"] = tags_i
            c["start_ref"] = start_ref
            c["past_cp"] = past_cp_nt[i]
            if T > 0:
                last_eid = int(ep_id_nt[i, T - 1])
                still_alive = not bool(term_nt[i, T - 1] or trunc_nt[i, T - 1])
                stale = [
                    k for k in ep_tag_cache
                    if k[0] == i and (k[1] < last_eid or (not still_alive and k[1] == last_eid))
                ]
                for k in stale:
                    ep_tag_cache.pop(k, None)
        chunks.append(c)

    batch = {
        "obs": None,
        "raw": _to_pinned_flat(raw_st_np, torch.float32),
        "actions": _to_pinned_flat(act_st, torch.int64),
        "logp": _to_pinned_flat(logp_st, torch.float32),
        "values": _to_pinned_flat(val_st, torch.float32),
        "rewards": _to_pinned_flat(rew_st, torch.float32),
        "terminated": _to_pinned_flat(term_st, torch.bool),
        "truncated": _to_pinned_flat(trunc_st, torch.bool),
        "trunc_values": _to_pinned_flat(tval_st, torch.float32),
        "last_values": torch.as_tensor(last_values, dtype=torch.float32),
        "chunk_lens": torch.full((N,), T, dtype=torch.int64),
        "episode_id": ep_id_nt.reshape(-1),
        "sector": sector_nt.reshape(-1),
        "finished": (ep_end_nt == 2).reshape(-1),
        "frames": int(total_frames),
        "chunks": chunks,
        "episodes": episodes,
        "runs": runs,
    }
    return batch, venv.obs_buf.copy()


class SHMVecEnv:
    """Adapter around NativeVecEnv + BatchedCudaPolicy matching train_m2.py --vecenv."""

    def __init__(
        self,
        env_cfg: EnvConfig,
        *,
        n_workers: int,
        copy_offset: int = 0,
        seed: int = 0,
        chunk: int = 256,
        hidden=(256, 256),
        activation: str = "tanh",
        actor_heads: str = "single",
        device: str = "cuda",
        use_shm: bool = True,
        **kwargs,
    ):
        from .train.ppo import ActorCritic

        self.venv = NativeVecEnv(env_cfg, n=int(n_workers), seed=int(seed), use_shm=use_shm, **kwargs)
        self.model = ActorCritic(self.venv.obs_size, 9, tuple(hidden), activation, actor_heads)
        use_cg = str(device).startswith("cuda")
        self.policy = BatchedCudaPolicy(self.model, device=device, use_cudagraph=use_cg)
        self._obs0 = None

    def broadcast(self, msg: dict) -> None:
        if "model" in msg and msg["model"] is not None:
            import torch
            sd = {k: (v if torch.is_tensor(v) else torch.as_tensor(v, device=self.policy.device))
                  for k, v in msg["model"].items()}
            self.policy.load_state_dict(sd)
        if "rms" in msg and msg["rms"] is not None:
            self.policy.set_rms(msg["rms"])
        if "version" in msg and msg["version"] is not None:
            self.venv.set_version(int(msg["version"]))
        if "curriculum" in msg and msg["curriculum"] is not None:
            self.venv.set_start_state(msg["curriculum"])

    def collect(self, batch_steps: int) -> dict:
        steps_per_env = max(1, (int(batch_steps) + self.venv.num_envs - 1) // self.venv.num_envs)
        batch, self._obs0 = collect_rollout(self.venv, self.policy, steps_per_env, obs0=self._obs0)
        return batch

    def close(self) -> None:
        self.venv.close()
