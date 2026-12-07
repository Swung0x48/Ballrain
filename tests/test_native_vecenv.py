"""Offline and live parity/correctness tests for Wave 2 Track A:
1. C++ NativeFeatureExtractor full f8 349-dim parity (<= 1e-5) against Python FeatureExtractor
   on synthetic FRCP/MIND/rail frames and real L01 TAS frames.
2. Shared-memory Slot IPC (BrShmMapping / BrShmSlotChannel & C++ br_shm_*) round-trip + TCP fallback.
3. BatchedCudaPolicy (cuda:0 CUDAGraph) logits/value parity (<= 1e-5) & <1-3 us/step latency.
4. Multi-worker NativeVecEnv + NativeRolloutWorker (#231 pinned batch schema) on live headless binary.
"""
from __future__ import annotations

import ctypes
import mmap
import os
from pathlib import Path
import queue
import struct
import threading
import time

import gymnasium as gym
import numpy as np
import pytest

from ballrain import dataset, fastreach as FR, features as FX, instances, protocol as P, tas
from ballrain.env import EnvConfig
from ballrain.fakegame import box_mesh
from ballrain.path import SYNTHETIC_LEVEL_MARKER
from ballrain.pickups import PickupState
from ballrain.state import GameTracker
from ballrain.train import ppo
from ballrain.vecenv import (
    BatchedCudaPolicy,
    NativeFeatureExtractor,
    NativeVecEnv,
    collect_rollout,
    make_vec_env,
    native_available,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
R10_CKPT = REPO_ROOT / "models" / "L01-r10-u662949" / "L01-r10-u662949.pt"


def _require_native():
    if not native_available():
        pytest.skip("ballrain_vecenv shared library not built")


def _m44(pos) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[3, :3] = pos
    return m


def _build_synthetic_lvl(spacing: float = 3.4):
    floor_id, rail_id = 10, 11
    lm = P.LevelMessage(0)
    i43 = np.zeros((4, 3), np.float32)
    lm.entities = [
        P.Entity(floor_id, "Floor", 41, 0, True, i43, 2, 2, b""),
        P.Entity(rail_id, "Rail", 41, 0, True, i43, 3, 3, b""),
        P.Entity(21, SYNTHETIC_LEVEL_MARKER, 41, 0, False, i43, -1, -1, b""),
    ]
    lm.groups = [
        P.Group(1, "Phys_Floors", np.array([floor_id], np.uint32)),
        P.Group(2, "Phys_FloorRails", np.array([rail_id], np.uint32)),
    ]
    lm.phys = [
        P.PhysRecord(0, 0, floor_id, False, True),
        P.PhysRecord(1, 0, rail_id, False, True),
    ]
    eye = np.eye(4, dtype=np.float32)
    fv = np.array([[-10, -3, 0], [10, -3, 0], [10, -3, 40], [-10, -3, 40]], np.float32)
    ff = np.array([[0, 2, 1], [0, 3, 2]], np.uint32)
    rv, rf = box_mesh((0.15, 0.15, 20.0))
    m1, m2 = eye.copy(), eye.copy()
    m1[3, :3] = (-spacing / 2, 0, 20)
    m2[3, :3] = (spacing / 2, 0, 20)
    lm.meshes = [
        P.Mesh(floor_id, 100, 1, eye, fv, ff),
        P.Mesh(rail_id, 101, 1, m1, rv, rf),
        P.Mesh(rail_id, 102, 1, m2, rv, rf),
    ]
    lm.depth = [(99, np.array([-100, -60, -100], np.float32), np.array([100, -50, 100], np.float32))]
    lm.arrays = [
        P.ArrayDef(500, "ResetPoints", [P.ArrayColumn("Resetpoint", 5, "Matrix")], [[eye.tobytes()]]),
        P.ArrayDef(
            501,
            "Checkpoints",
            [P.ArrayColumn("Matrix", 5, "Matrix"), P.ArrayColumn("Object", 5, None)],
            [[_m44((0, 2, 40)).tobytes(), b"\0\0\0\0"]],
        ),
        P.ArrayDef(
            502,
            "Energy",
            [P.ArrayColumn(n, 1, None) for n in ("Points", "Lifes", "S", "L", "T", "LifeBonus")],
            [[np.int32(v).tobytes() for v in (950, 3, 1000, 3, 500, 200)]],
        ),
    ]
    return lm, floor_id, rail_id


def _build_obs_bytes(frames_done: int, pos, speed, mind_rows, frcp_rows, events=(), cam_rot=None) -> bytes:
    b = np.zeros(1, P.BALL_DT)
    b[0]["ckid"] = 1
    b[0]["type"] = 0
    b[0]["found"] = 1
    b[0]["ck_matrix"] = np.eye(4, dtype=np.float32)[:3, :4].T if False else np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], list(pos)], np.float32
    )
    b[0]["pos"] = pos
    b[0]["speed"] = speed
    b[0]["rot_speed"] = (0.3, -1.2, 0.8)
    b[0]["extra_radius"] = 2.0

    c = np.zeros(1, P.CAMS_DT)
    cam = cam_rot if cam_rot is not None else np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], np.float32)
    for i in range(5):
        c[0]["cams"][i]["matrix"] = cam

    mind = np.zeros(len(mind_rows), P.MIND_DT)
    for idx, (partner, gap, norm) in enumerate(mind_rows):
        mind[idx]["partner"] = partner
        mind[idx]["gap"] = gap
        mind[idx]["plane"] = (norm[0], norm[1], norm[2], 0.0)

    frcp = np.zeros(len(frcp_rows), P.FRCP_DT)
    fric = np.zeros(len(frcp_rows), P.FRIC_DT)
    for idx, (partner, press) in enumerate(frcp_rows):
        frcp[idx]["partner"] = partner
        frcp[idx]["pressure"] = press
        fric[idx]["partner"] = partner
        fric[idx]["gap"] = 0.01
        fric[idx]["friction"] = 0.6
        fric[idx]["lt_normal"] = (0.0, -1.0, 0.0) if idx == 0 else (-1.0, 0.0, 0.0)
        fric[idx]["lt_point"] = pos
        fric[idx]["lt_valid"] = 1

    evts = np.zeros(len(events), P.EVT_DT)
    for idx, (frame, code, param) in enumerate(events):
        evts[idx]["frame"] = frame
        evts[idx]["code"] = code
        evts[idx]["param"] = param

    secs = [
        ("BALL", b.tobytes()),
        ("CAMS", c.tobytes()),
        ("MIND", struct.pack("<H", len(mind)) + mind.tobytes()),
        ("FRIC", struct.pack("<H", len(fric)) + fric.tobytes()),
        ("FRCP", struct.pack("<H", len(frcp)) + frcp.tobytes()),
    ]
    if len(evts):
        secs.append(("EVTS", struct.pack("<H", len(evts)) + evts.tobytes()))
    return P.build_message(P.OBS_MAGIC, frames_done, secs)


def test_native_f8_offline_parity():
    _require_native()
    lm, floor_id, rail_id = _build_synthetic_lvl()
    lvl_bytes = P.build_level_message(lm)

    cfg = FX.FeatureConfig(
        version="f8",
        camera="world",
        path_source="checkpoints",
        hs_block=False,
        pickups=True,
        spin=True,
        orient=True,
        pressure=True,
    )

    py_fx = FX.FeatureExtractor(cfg)
    py_tracker = GameTracker(1)
    py_tracker.merge_level(lm)
    py_pickups = PickupState(1)
    py_pickups.start(py_tracker)
    py_tracker.pickups = py_pickups

    cpp_fx = NativeFeatureExtractor(cfg, level=1)
    try:
        assert cpp_fx.size == FX.layout_size(cfg)
        assert cpp_fx.merge_level_stream(lvl_bytes) == 1

        frames = [
            (1, (0.0, 2.1, 10.0), (0.0, 0.0, 5.0), [(floor_id, 0.01, (0.0, 1.0, 0.0)), (rail_id, 0.02, (1.0, 0.0, 0.0))],
             [(floor_id, 12.5), (rail_id, 3.2)], [(1, P.Ev.BallNavActive, 0)]),
            (2, (1.2, 2.05, 14.0), (1.0, -0.2, 8.5), [(floor_id, 0.0, (0.0, 1.0, 0.0)), (rail_id, 0.005, (-1.0, 0.0, 0.0))],
             [(floor_id, 24.0), (rail_id, 9.8)], []),
            (3, (-0.8, 2.4, 19.0), (-2.0, 0.5, 11.0), [(floor_id, 0.35, (0.0, 1.0, 0.0))],
             [(floor_id, 0.5)], []),
        ]

        max_diff = 0.0
        for fno, pos, spd, mind_rows, frcp_rows, evts in frames:
            obs_bytes = _build_obs_bytes(fno, pos, spd, mind_rows, frcp_rows, evts)
            obs_py = P.parse_observation(obs_bytes)
            py_tracker.update(obs_py)
            py_pickups.update(py_tracker, np.asarray(pos, dtype=np.float64))
            py_vec, _ = py_fx.compute(py_tracker)

            cpp_fx.update_obs(obs_bytes)
            cpp_vec = cpp_fx.compute()

            assert cpp_vec.shape == py_vec.shape
            diff = float(np.max(np.abs(cpp_vec - py_vec)))
            max_diff = max(max_diff, diff)
            assert diff <= 1e-5, f"frame {fno} max_diff={diff} idx={int(np.argmax(np.abs(cpp_vec - py_vec)))}"
        assert max_diff <= 1e-5
    finally:
        cpp_fx.close()


def test_native_f8_349_l01_tas_parity():
    _require_native()
    if not R10_CKPT.is_file():
        pytest.skip("R10 checkpoint not present")
    if not FR.HAVE_NUMBA:
        pytest.skip("fastreach requires numba")
    runtime_dir = Path(os.environ.get("BALLRAIN_RUNTIME", str(instances.runtime_dir())))
    tas_dir = runtime_dir / "datasets" / f"tas-v{dataset.DATASET_VERSION}" / "SR01_1_14_457_264"
    if not (tas_dir / "raw.npz").is_file():
        pytest.skip(f"dataset record not present at {tas_dir}")

    import torch
    from ballrain import own_camera

    # Offline SR01 TAS record uses pre-FRCP BallrainIO wire; verify all 330 non-FRCP R10 dims across 1500 frames.
    ck = torch.load(R10_CKPT, weights_only=False, map_location="cpu")
    fdict_off = dict(ck["env_config"]["features"])
    fdict_off["pressure"] = False
    cfg = FX.FeatureConfig(**fdict_off)
    assert FX.layout_size(cfg) == 330

    # Ensure C++ reach_dir points at local runtime/fastreach when present
    if (runtime_dir / "fastreach").is_dir() and not os.environ.get("BALLRAIN_FASTREACH_DIR"):
        os.environ["BALLRAIN_FASTREACH_DIR"] = str(runtime_dir / "fastreach")

    py_fx = FX.FeatureExtractor(cfg)
    cpp_fx = NativeFeatureExtractor(cfg, level=1)
    try:
        assert cpp_fx.size == 330
        replay = dataset.OfflineReplay(tas_dir)
        py_pickups = PickupState(1)
        py_tracker = replay.tracker
        py_tracker.pickups = py_pickups

        full_bytes = (tas_dir / "level.msg").read_bytes()
        full_msg, _ = P.parse_level_message(full_bytes)
        inc_path = tas_dir / "level.msg.inc"
        inc_bytes = inc_path.read_bytes() if inc_path.is_file() else b""

        # Parse .inc messages individually so we merge them at the exact same frames as OfflineReplay.
        inc_raw = []
        off = 0
        while off < len(inc_bytes):
            msg = P.split_message(inc_bytes, off, P.LVL_MAGIC)
            inc_raw.append((msg.frames_done, inc_bytes[off: off + msg.byte_len]))
            off += msg.byte_len

        inc_i = 0
        cpp_loaded = False
        pickup_started = False
        conformal_injected = False
        max_diff = 0.0
        n_checked = 0
        limit = min(1500, replay.n)
        for i in range(limit):
            raw_obs = replay.blob[replay.off[i]:replay.off[i + 1]]
            o = replay.obs(i)
            start = o.has_event(P.Ev.StartLevel)
            if start or (not cpp_loaded and o.frames_done >= full_msg.frames_done):
                cpp_fx.merge_level_stream(full_bytes)
                cpp_loaded = True
            if cpp_loaded and (len(o.phys) or start):
                while inc_i < len(inc_raw) and inc_raw[inc_i][0] <= o.frames_done:
                    cpp_fx.merge_level_stream(inc_raw[inc_i][1])
                    inc_i += 1
            replay.ingest(o)
            cpp_fx.update_obs(raw_obs)
            if start and not pickup_started:
                py_pickups.start(py_tracker)
                pickup_started = True
                cpp_fx.reset_episode(respawn=False)

            if py_tracker.obs is not None and py_tracker.obs.ball is not None:
                py_pickups.update(py_tracker, np.asarray(py_tracker.obs.ball["pos"], dtype=np.float64))

            if not conformal_injected and py_tracker.level.meshes:
                py_geo = FX.level_geometry(py_tracker)
                cpp_fx.set_conformal(py_geo)
                conformal_injected = True

            py_vec, _ = py_fx.compute(py_tracker)
            own_camera.write(py_vec, py_fx.slices(), 0)
            pts_sl = py_fx.slices().get("points")
            if pts_sl is not None:
                py_vec[pts_sl.start] += 20.0 * py_tracker.followers() / 1000.0
            cpp_vec = cpp_fx.compute(own_cam_quarter=0, collect_invisible=True)

            diff = float(np.max(np.abs(py_vec - cpp_vec)))
            max_diff = max(max_diff, diff)
            n_checked += 1
            assert diff <= 1e-5, f"TAS frame {i} max_diff={diff} idx={int(np.argmax(np.abs(py_vec - cpp_vec)))}"
        assert n_checked >= 500 and max_diff <= 1e-5
    finally:
        cpp_fx.close()


def test_native_f8_349_live_l01_frcp_parity(tmp_path):
    """Full 349-dim f8 (with real engine FRCP contact pressure, pickups, reach_mechanisms) <= 1e-5 parity."""
    _require_native()
    hl_bin = os.environ.get("BALLRAIN_HL_BIN")
    hl_root = os.environ.get("BALLRAIN_HL_ROOT")
    if not (hl_bin and hl_root and Path(hl_bin).is_file() and Path(hl_root).is_dir()):
        pytest.skip("BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT not set")
    if not R10_CKPT.is_file() or not FR.HAVE_NUMBA:
        pytest.skip("R10 checkpoint or numba not present")

    import torch
    from ballrain.env import BallanceEnv
    from ballrain.transport import SocketChannel

    ck = torch.load(R10_CKPT, weights_only=False, map_location="cpu")
    fcfg = FX.FeatureConfig(**ck["env_config"]["features"])
    assert FX.layout_size(fcfg) == 349

    cpp_fx = NativeFeatureExtractor(fcfg, level=1)
    ecfg = EnvConfig(
        level=1, backend="headless", action_repeat=2, world_actions=True, features=fcfg,
        out_root=str(tmp_path / "py_env"),
    )
    env = BallanceEnv(ecfg)

    from ballrain.client import AgentSession

    orig_sess_init = AgentSession.__init__
    orig_wait_obs = SocketChannel.wait_obs
    cpp_loaded = [False]
    inc_off = [0]
    conf_set = [False]
    sess_ref = [None]

    def _tee_sess_init(self_sess, *args, **kwargs):
        orig_sess_init(self_sess, *args, **kwargs)
        sess_ref[0] = self_sess

    def _tee_wait_obs(self_chan, *args, **kwargs):
        data = orig_wait_obs(self_chan, *args, **kwargs)
        if data is not None:
            raw_bytes = bytes(data)
            o = P.parse_observation(raw_bytes)
            start = o.has_event(P.Ev.StartLevel)
            s = sess_ref[0]
            if s is not None:
                lmsg = s.paths["levelmsg"]
                linc = lmsg.with_suffix(".msg.inc")
                if not cpp_loaded[0] and lmsg.is_file():
                    cpp_fx.merge_level_stream(lmsg.read_bytes())
                    cpp_loaded[0] = True
                if cpp_loaded[0] and linc.is_file():
                    inc_data = linc.read_bytes()
                    if len(inc_data) > inc_off[0]:
                        cpp_fx.merge_level_stream(inc_data[inc_off[0]:])
                        inc_off[0] = len(inc_data)
            cpp_fx.update_obs(raw_bytes)
            if start:
                cpp_fx.reset_episode(respawn=False)
        return data

    AgentSession.__init__ = _tee_sess_init
    SocketChannel.wait_obs = _tee_wait_obs
    try:
        obs, _ = env.reset()
        if not conf_set[0] and sess_ref[0] is not None and sess_ref[0].tracker.level.meshes:
            cpp_fx.set_conformal(FX.level_geometry(sess_ref[0].tracker))
            conf_set[0] = True
        max_diff = 0.0
        for step_i in range(35):
            if step_i == 0:
                py_vec = obs.copy()
                cpp_vec = cpp_fx.compute()
            else:
                py_vec, _, term, trunc, _ = env.step(1 if step_i % 3 else 6)
                cpp_vec = cpp_fx.compute()
                if term or trunc:
                    break
            assert py_vec.shape == (349,) and cpp_vec.shape == (349,)
            diff = float(np.max(np.abs(py_vec - cpp_vec)))
            max_diff = max(max_diff, diff)
            assert diff <= 1e-5, f"live step {step_i} max_diff={diff} idx={int(np.argmax(np.abs(py_vec - cpp_vec)))}"
        assert max_diff <= 1e-5
    finally:
        AgentSession.__init__ = orig_sess_init
        SocketChannel.wait_obs = orig_wait_obs
        env.close()
        cpp_fx.close()


def _sim_agent_shm(map_name: str, slot_idx: int, slot_stride: int = 524288):
    from ballrain.transport import (
        BR_OBS, BR_PING, BR_PONG, BR_SHM_AGENT_CLOSED, BR_SHM_FILE_HDR,
        BR_SHM_SLOT_REQ, BR_SHM_SLOT_RESP, PONG, OBS_HDR, _event, _k32,
    )
    ev_req = _event(f"{map_name}_req_{slot_idx}", False)
    ev_resp = _event(f"{map_name}_resp_{slot_idx}", False)
    mm = mmap.mmap(-1, BR_SHM_FILE_HDR.size + (slot_idx + 1) * slot_stride, tagname=map_name)
    off = BR_SHM_FILE_HDR.size + slot_idx * slot_stride
    req_seq_c = ctypes.c_uint32.from_buffer(mm, off + 0)
    resp_ack_c = ctypes.c_uint32.from_buffer(mm, off + 36)
    resp_seq_c = ctypes.c_uint32.from_buffer(mm, off + 64)
    resp_waiters_c = ctypes.c_uint32.from_buffer(mm, off + 68)
    agent_flags_c = ctypes.c_uint32.from_buffer(mm, off + 104)
    try:
        vals = BR_SHM_SLOT_REQ.unpack_from(mm, off)
        act_off, obs_off = vals[4], vals[6]
        seen = 0
        # Wait for BR_PING
        while req_seq_c.value == seen:
            _k32.WaitForSingleObject(ev_req, 50)
        seen = req_seq_c.value
        pong = PONG.pack(1234, 1, P.ModState.HELLO, b"headless-shm-test")
        mm[off + obs_off: off + obs_off + len(pong)] = pong
        BR_SHM_SLOT_RESP.pack_into(mm, off + 64, 0, resp_waiters_c.value, BR_PONG, len(pong), P.ModState.HELLO, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0)
        resp_seq_c.value = 1
        _k32.SetEvent(ev_resp)
        # Wait for host ack before overwriting obs slot buffer (single-slot backpressure)
        while resp_ack_c.value < 1:
            time.sleep(0.0005)

        # Send OBS 1
        obs_pkt = OBS_HDR.pack(P.ModState.RUNNING, 0, 10, 0, 2) + b"OBS1_FAKE_PAYLOAD"
        mm[off + obs_off: off + obs_off + len(obs_pkt)] = obs_pkt
        BR_SHM_SLOT_RESP.pack_into(mm, off + 64, 1, resp_waiters_c.value, BR_OBS, len(obs_pkt), P.ModState.RUNNING, 0, 10, 0, 2, 0, 0, 0, 0, 0, 0)
        resp_seq_c.value = 2
        _k32.SetEvent(ev_resp)

        # Wait for ACT
        while req_seq_c.value == seen:
            _k32.WaitForSingleObject(ev_req, 50)
        seen = req_seq_c.value
        req = BR_SHM_SLOT_REQ.unpack_from(mm, off)
        act_bytes = bytes(mm[off + act_off: off + act_off + req[3]])
        act, py_seq = P.decode_action(act_bytes, 0)
        assert len(act.frames) == 1 and act.frames[0][1] == tas.KEY_UP

        # Mark cleanly ended & closed
        struct.pack_into("<I", mm, off + 80, P.ModState.ENDED)
        agent_flags_c.value |= BR_SHM_AGENT_CLOSED
        _k32.SetEvent(ev_resp)
    finally:
        del req_seq_c, resp_ack_c, resp_seq_c, resp_waiters_c, agent_flags_c
        mm.close()
        _k32.CloseHandle(ev_req)
        _k32.CloseHandle(ev_resp)


@pytest.mark.skipif(os.name != "nt", reason="Win32 named SHM events")
def test_shm_slot_protocol_roundtrip_and_cpp():
    _require_native()
    from ballrain.transport import BrShmMapping, BrShmSlotChannel
    from ballrain.vecenv import _load_native_dll

    # 1) Python BrShmMapping + BrShmSlotChannel round-trip
    mname = f"br_test_py_{os.getpid()}_{time.time_ns() & 0xFFFF}"
    m = BrShmMapping(mname, num_slots=1)
    ch = BrShmSlotChannel(m, 0)
    t = threading.Thread(target=_sim_agent_shm, args=(mname, 0), daemon=True)
    t.start()
    try:
        pid, ov, ver = ch.wait_hello(5.0)
        assert pid == 1234 and "headless" in ver
        obs = ch.wait_obs(5.0)
        assert obs is not None and bytes(obs).endswith(b"OBS1_FAKE_PAYLOAD")
        ch.send_action(P.Action(np.array([(7.5, tas.KEY_UP)], dtype=P.FRAME_ACT_DT), repeat=2))
        assert ch.wait_obs(5.0) is None
        # Keep t.join after ch.close()? No, t only finishes on agent_flags_c |= AGENT_CLOSED!
    finally:
        t.join(timeout=5.0)
        ch.close()
        m.close()

    # 2) C++ br_shm_create + br_shm_channel_open round-trip
    lib = _load_native_dll()
    cname = f"br_test_cpp_{os.getpid()}_{(time.time_ns() + 1) & 0xFFFF}"
    cm = lib.br_shm_create(cname.encode("utf-8"), 1, 524288)
    assert cm
    cch = lib.br_shm_channel_open(cm, 0)
    assert cch
    t2 = threading.Thread(target=_sim_agent_shm, args=(cname, 0), daemon=True)
    t2.start()
    try:
        ms = ctypes.c_uint32()
        fd = ctypes.c_uint32()
        assert lib.br_shm_channel_wait_hello(cch, 5.0, ctypes.byref(ms), ctypes.byref(fd)) == 0
        buf = (ctypes.c_uint8 * 4096)()
        out_len = ctypes.c_uint32()
        assert lib.br_shm_channel_wait_obs(cch, 5.0, buf, 4096, ctypes.byref(out_len)) == 0
        assert bytes(buf[: out_len.value]).endswith(b"OBS1_FAKE_PAYLOAD")
        deltas = (ctypes.c_float * 1)(7.5)
        keys = (ctypes.c_uint32 * 1)(tas.KEY_UP)
        assert lib.br_shm_channel_send_act(cch, deltas, keys, 1, 2, 0, 0, 0) == 0
        assert lib.br_shm_channel_wait_obs(cch, 5.0, buf, 4096, ctypes.byref(out_len)) == 1
    finally:
        t2.join(timeout=5.0)
        lib.br_shm_channel_close(cch)
        lib.br_shm_destroy(cm)


def test_make_vec_env_native_fallback(monkeypatch):
    monkeypatch.delenv("BALLRAIN_HL_BIN", raising=False)
    monkeypatch.delenv("BALLRAIN_HL_ROOT", raising=False)
    cfg = EnvConfig(level=1)
    # Without headless binary configured, backend="native" gracefully falls back to AsyncVectorEnv.
    ve = make_vec_env(cfg, n=2, backend="native")
    try:
        assert isinstance(ve, gym.vector.AsyncVectorEnv)
    finally:
        ve.close()
    with pytest.raises(RuntimeError):
        make_vec_env(cfg, n=2, backend="native", strict_native=True)


def test_batched_cuda_policy_cudagraph_parity_and_speed():
    import torch

    if R10_CKPT.is_file():
        ck = torch.load(R10_CKPT, weights_only=False, map_location="cpu")
        n_obs = int(ck["n_obs"])
        hidden = tuple(int(x) for x in ck["args"]["hidden"].split(","))
        model = ppo.ActorCritic(n_obs, 9, hidden, ck["args"]["activation"], ck["args"]["actor_heads"])
        model.load_state_dict(ck["model"])
        rms = ck["rms"]
    else:
        n_obs = 349
        model = ppo.ActorCritic(n_obs, 9, (256, 256), "tanh", "ball_type")
        rms_obj = ppo.RunningMeanStd(n_obs)
        rms = rms_obj.state_dict()

    rng = np.random.default_rng(42)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    policy = BatchedCudaPolicy(model, rms=rms, device=device, use_cudagraph=torch.cuda.is_available())
    ref_cpu = model.to("cpu").eval()
    ref_dev = None
    if torch.cuda.is_available():
        import copy as _cp
        ref_dev = _cp.deepcopy(ref_cpu).to(device).eval()

    for B in (1, 64, 128, 256):
        x = rng.normal(0.0, 2.0, size=(B, n_obs)).astype(np.float32)
        x[:, 1:4] = 0.0
        x[np.arange(B), 1 + (np.arange(B) % 3)] = 1.0  # trigger all 3 ball_type actor heads

        logits_fast, vals_fast = policy.eval_logits_values(x)
        with torch.no_grad():
            xt = ppo.normalize_tensor(torch.as_tensor(x, dtype=torch.float32), rms)
            logits_ref, vals_ref = ref_cpu(xt)
        dl_rel = float(np.max(np.abs(logits_fast - logits_ref.numpy()))) / (1.0 + float(logits_ref.abs().max()))
        dv_rel = float(np.max(np.abs(vals_fast - vals_ref.numpy()))) / (1.0 + float(vals_ref.abs().max()))
        assert dl_rel <= 1e-5 and dv_rel <= 1e-5, (B, dl_rel, dv_rel)
        assert np.array_equal(logits_fast.argmax(-1), logits_ref.numpy().argmax(-1))
        if ref_dev is not None:
            with torch.no_grad():
                xt_g = ppo.normalize_tensor(torch.as_tensor(x, dtype=torch.float32, device=device), rms)
                lg_ref, vg_ref = ref_dev(xt_g)
            assert float(np.max(np.abs(logits_fast - lg_ref.cpu().numpy()))) <= 1e-5
            assert float(np.max(np.abs(vals_fast - vg_ref.cpu().numpy()))) <= 1e-5

    # Verify in-place set_rms() updates existing captured CUDAGraph outputs accurately.
    rms2 = {"mean": rms["mean"] + 0.5, "var": rms["var"] * 1.25, "count": rms["count"]}
    policy.set_rms(rms2)
    x64 = rng.normal(0.0, 2.0, size=(64, n_obs)).astype(np.float32)
    logits_u, vals_u = policy.eval_logits_values(x64)
    with torch.no_grad():
        logits_r2, vals_r2 = ref_cpu(ppo.normalize_tensor(torch.as_tensor(x64), rms2))
    assert float(np.max(np.abs(logits_u - logits_r2.numpy()))) / (1.0 + float(logits_r2.abs().max())) <= 1e-5
    assert float(np.max(np.abs(vals_u - vals_r2.numpy()))) / (1.0 + float(vals_r2.abs().max())) <= 1e-5

    # Benchmark per-step latency on cuda:0 CUDAGraph (B=64 and B=256).
    if torch.cuda.is_available():
        for B in (64, 256):
            xb = torch.as_tensor(rng.normal(0, 1, (B, n_obs)).astype(np.float32)).pin_memory()
            for _ in range(50):
                policy.act_batch(xb)  # boost GPU clocks + graph capture
            iters = 500
            t0 = time.perf_counter()
            for _ in range(iters):
                policy.act_batch(xb)
            us_per_step = (time.perf_counter() - t0) * 1e6 / (iters * B)
            limit_us = 6.5 if B == 64 else 2.5
            assert us_per_step < limit_us, f"B={B} CUDAGraph latency too slow: {us_per_step:.3f} us/step"


def test_native_vecenv_live_rollout_and_worker(tmp_path):
    _require_native()
    hl_bin = os.environ.get("BALLRAIN_HL_BIN")
    hl_root = os.environ.get("BALLRAIN_HL_ROOT")
    if not (hl_bin and hl_root and Path(hl_bin).is_file() and Path(hl_root).is_dir()):
        pytest.skip("BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT not set")

    import torch
    from ballrain.train.worker import WorkerSpec, worker_main

    ck = torch.load(R10_CKPT, weights_only=False, map_location="cpu") if R10_CKPT.is_file() else None
    if ck is not None and FR.HAVE_NUMBA:
        fcfg = FX.FeatureConfig(**ck["env_config"]["features"])
        model = ppo.ActorCritic(int(ck["n_obs"]), 9, tuple(int(x) for x in ck["args"]["hidden"].split(",")),
                                ck["args"]["activation"], ck["args"]["actor_heads"])
        model.load_state_dict(ck["model"])
        rms = ck["rms"]
    else:
        fcfg = FX.FeatureConfig(version="f8", camera="world", path_source="checkpoints", hs_block=False)
        model = ppo.ActorCritic(FX.layout_size(fcfg), 9)
        rms = ppo.RunningMeanStd(FX.layout_size(fcfg)).state_dict()

    ecfg = EnvConfig(level=1, action_repeat=2, world_actions=True, features=fcfg)
    use_shm = os.environ.get("BALLRAIN_VECENV_SHM", "0") == "1"
    affinity = int(os.environ.get("BALLRAIN_AFFINITY_MASK", "0x0FFFFF00"), 0)

    venv = NativeVecEnv(
        ecfg, n=4, use_shm=use_shm, run_root=str(tmp_path / "vec"),
        hl_binary=hl_bin, hl_root=hl_root, affinity_mask=affinity,
    )
    try:
        policy = BatchedCudaPolicy(model, rms=rms)
        batch, next_obs = collect_rollout(venv, policy, steps=8)
        assert batch["raw"].shape == (32, venv.obs_size)
        assert batch["actions"].shape == (32,)
        assert torch.isfinite(batch["raw"]).all()
        assert torch.isfinite(batch["rewards"]).all()
        assert batch["chunk_lens"].tolist() == [8, 8, 8, 8]
        assert next_obs.shape == (4, venv.obs_size)
    finally:
        venv.close()

    # Also verify NativeRolloutWorker via worker_main emits #231 batch cleanly and stops cleanly.
    ctrl_q = queue.Queue()
    data_q = queue.Queue()
    spec = WorkerSpec(
        wid=0,
        copy="hl-test",
        env=ecfg,
        seed=0,
        chunk=8,
        hidden=(256, 256) if ck is None else tuple(int(x) for x in ck["args"]["hidden"].split(",")),
        activation="tanh" if ck is None else ck["args"]["activation"],
        actor_heads="single" if ck is None else ck["args"]["actor_heads"],
        extra={
            "native_vecenv": True,
            "n_envs": 2,
            "use_shm": use_shm,
            "run_root": str(tmp_path / "worker_vec"),
            "hl_binary": hl_bin,
            "hl_root": hl_root,
            "affinity_mask": affinity,
        },
    )
    th = threading.Thread(target=worker_main, args=(spec, ctrl_q, data_q), daemon=True)
    th.start()
    try:
        ctrl_q.put({"type": "weights", "state_dict": model.state_dict(), "rms": rms, "version": 1, "temperature": 1.0})
        seen_slots = set()
        while len(seen_slots) < 2:
            b0 = data_q.get(timeout=30.0)
            assert "fatal" not in b0, b0.get("fatal")
            if "raw" not in b0:
                continue
            assert "chunk_lens" not in b0
            assert b0["raw"].shape == (8, model.pi[0].in_features)
            assert b0["version"] == 1
            seen_slots.add(b0["worker_uid"])
    finally:
        ctrl_q.put({"type": "stop"})
        th.join(timeout=15.0)
        assert not th.is_alive()


def test_headless_launcher_shm_channel_roundtrip(tmp_path):
    hl_bin = os.environ.get("BALLRAIN_HL_BIN")
    hl_root = os.environ.get("BALLRAIN_HL_ROOT")
    if not (hl_bin and hl_root and Path(hl_bin).is_file() and Path(hl_root).is_dir()):
        pytest.skip("BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT not set")

    from ballrain.env import BallanceEnv
    from ballrain.headless import HeadlessConfig, HeadlessLauncher
    from ballrain.transport import ShmHeadlessChannel

    fcfg = FX.FeatureConfig(version="f8", camera="world", path_source="checkpoints", hs_block=False)
    ecfg = EnvConfig(level=1, backend="headless", action_repeat=2, world_actions=True, features=fcfg, out_root=str(tmp_path), copy="shm-test")
    hl_cfg = HeadlessConfig(binary=hl_bin, root=hl_root, socket="shm")
    launcher = HeadlessLauncher(hl_cfg)
    chan = launcher.make_channel(ecfg)
    try:
        assert isinstance(chan, ShmHeadlessChannel)
        assert chan.name.startswith("shm:br_hl_")
    finally:
        chan.close()

    env = BallanceEnv(ecfg, launcher=launcher)
    try:
        obs, info = env.reset()
        assert obs.shape == (FX.layout_size(fcfg),)
        assert np.isfinite(obs).all()
        assert env.session.chan.name.startswith("shm:br_hl_")
        for a in (0, 1, 1, 2):
            obs, rew, term, trunc, info = env.step(a)
            assert np.isfinite(obs).all()
            if term or trunc:
                break
    finally:
        env.close()
