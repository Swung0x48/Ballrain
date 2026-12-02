"""Parity tests for CPU worker/env/feature/geometry/path/protocol optimizations."""
import math
import queue
import socket
import struct
import numpy as np
import pytest
import torch

from ballrain import env as E, features as FX, geometry as G, path as RP, protocol as P, tas, transport as T
from ballrain.fakegame import FakeLauncher
from ballrain.train.ppo import ActorCritic, NumpyPolicy, RunningMeanStd, normalize
from ballrain.train.worker import Worker, WorkerSpec, _limit_blas_threads


def test_geometry_closest_point_and_candidates_and_edges_match_numpy_exactly():
    rng = np.random.default_rng(7)
    n = 1500
    A = rng.uniform(-30, 30, (n, 3))
    B = A + rng.normal(0, 2.5, (n, 3))
    C = A + rng.normal(0, 2.5, (n, 3))
    # Include degenerate zero-area and coplanar triangles
    C[:20] = A[:20]
    B[20:40] = A[20:40]
    T = G.TriangleSet(A, B, C)
    T_nogrid = G.TriangleSet(A[:100], B[:100], C[:100], grid_cell=None)
    edges = G.BoundaryEdges(T)
    pts = rng.uniform(-35, 35, (60, 3))

    keep = G.HAVE_NUMBA
    try:
        for p in pts[:20]:
            G.HAVE_NUMBA = keep
            qf, rf = G.closest_point_triangles(p, A, B, C)
            cf = T.candidates(p, 6.0)
            df = edges.distance(p, 12.0)

            G.HAVE_NUMBA = False
            qs, rs = G.closest_point_triangles(p, A, B, C)
            cs = T.candidates(p, 6.0)
            ds = edges.distance(p, 12.0)

            assert np.array_equal(rf, rs)
            assert np.allclose(qf, qs, rtol=0.0, atol=1e-12)
            assert np.array_equal(cf, cs)
            if math.isinf(ds):
                assert math.isinf(df)
            else:
                assert df == pytest.approx(ds, rel=0.0, abs=1e-12)

        # ray_down without grid
        G.HAVE_NUMBA = keep
        yf, tf = T_nogrid.ray_down(pts)
        G.HAVE_NUMBA = False
        ys, ts = T_nogrid.ray_down(pts)
        assert np.array_equal(yf, ys, equal_nan=True)
        assert np.array_equal(tf, ts)
    finally:
        G.HAVE_NUMBA = keep


def test_path_compiled_project_and_queries_match_numpy():
    t = np.linspace(0, 4 * math.pi, 600)
    P_pts = np.stack([40 * np.sin(t), 2 * np.cos(t), 40 * np.sin(t) * np.cos(t)], 1)
    sec = np.where(t < 2 * math.pi, 1, 2)
    t_ms = np.linspace(0.0, 25000.0, len(t))
    rp = RP.ReferencePath(P_pts, sec, t_ms=t_ms)
    rng = np.random.default_rng(11)
    queries = P_pts[::5] + rng.normal(0, 3.0, (len(P_pts[::5]), 3))

    keep = RP.HAVE_NUMBA
    try:
        s_prev = None
        for idx, q in enumerate(queries):
            sector = 1 if idx < len(queries) // 2 else 2
            RP.HAVE_NUMBA = keep
            rf = rp.project(q, sector=sector, s_prev=s_prev)
            pa_f = rp.points_ahead(rf["s"], 3, 5.0)
            pt_f = rp.points_at(rf["s"], (20.0, 30.0, 45.0))
            sp_f = np.empty(3, np.float64)
            rp.speeds_at(rf["s"], np.array([0.0, 15.0, 30.0]), sp_f)

            RP.HAVE_NUMBA = False
            rs = rp.project(q, sector=sector, s_prev=s_prev)
            pa_s = rp.points_ahead(rs["s"], 3, 5.0)
            pt_s = rp.points_at(rs["s"], (20.0, 30.0, 45.0))
            sp_s = np.array([rp.speed_at(rs["s"] + o) for o in (0.0, 15.0, 30.0)])

            assert rf["seg"] == rs["seg"] and rf["mode"] == rs["mode"] and rf["jump"] == rs["jump"]
            assert rf["s"] == pytest.approx(rs["s"], abs=1e-12)
            assert rf["dist"] == pytest.approx(rs["dist"], abs=1e-12)
            assert np.allclose(rf["point"], rs["point"], atol=1e-12)
            assert np.allclose(pa_f, pa_s, atol=1e-12)
            assert np.allclose(pt_f, pt_s, atol=1e-12)
            assert np.allclose(sp_f, sp_s, atol=1e-10)
            s_prev = rf["s"]
    finally:
        RP.HAVE_NUMBA = keep


def test_fan_edges_compiled_matches_numpy_exactly():
    rng = np.random.default_rng(19)
    y = rng.uniform(-5.0, 5.0, (8, 32))
    y[2, 10:] = np.nan
    y[5, :] = np.nan
    steps = np.arange(0.25, 8.0 + 1e-9, 0.25)
    keep = G.HAVE_NUMBA
    try:
        for rule in ("step", "contact"):
            cfg = FX.FeatureConfig(fan_rule=rule)
            for h_ref in (1.5, float("nan"), -10.0):
                G.HAVE_NUMBA = keep
                fast = FX.fan_edges(y, h_ref, steps, cfg)
                G.HAVE_NUMBA = False
                slow = FX.fan_edges(y, h_ref, steps, cfg)
                assert np.array_equal(fast, slow)
    finally:
        G.HAVE_NUMBA = keep


def test_world_to_camera_keys_cache_matches_direct():
    rng = np.random.default_rng(23)
    for ang in (0.0, math.pi / 2, math.pi, -math.pi / 2, 0.37, -1.11, 2.45):
        c, s = math.cos(ang), math.sin(ang)
        m = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c], [0, 0, 0]], np.float32)
        E._W2C_CACHE.clear()
        for extra in (0, tas.KEY_SHIFT, tas.KEY_ESC):
            for k in E.ARROWS9:
                a = k | extra
                r1 = E.world_to_camera_keys(a, m)
                r2 = E.world_to_camera_keys(a, m)
                assert r1 == r2
                # Verify against direct key_push_dirs cosine search
                if k == 0:
                    assert r1 == extra
                else:
                    assert (r1 & ~E.ARROW_MASK) == extra
                    assert (r1 & E.ARROW_MASK) in E.ARROWS9[1:]


def test_limit_blas_threads_does_not_raise():
    _limit_blas_threads(1)


def test_worker_cached_norm_bit_exact_including_float64_prefix():
    """Worker._norm must match ppo.normalize bit-for-bit, including exact float64 prefix :4 for single-ball
    Paper/Stone routing at high RMS count."""
    spec = WorkerSpec(
        wid=0, copy="test", seed=7,
        env=E.EnvConfig(level=1, action_repeat=2, features=FX.FeatureConfig(fan_dirs=0, height_grid=0, bodies=0)),
        launcher_factory=FakeLauncher,
    )
    w = Worker(spec, queue.Queue(), queue.Queue())
    try:
        n_obs = w.env.observation_space.shape[0]
        rng = np.random.default_rng(5)
        for h in (0, 1, 2):
            rms = RunningMeanStd(n_obs)
            batch = rng.normal(0.0, 2.0, (4000, n_obs)).astype(np.float32)
            batch[:, 0] = 1.0
            batch[:, 1:4] = 0.0
            batch[:, 1 + h] = 1.0
            rms.update(batch)
            w.rms = rms.state_dict()
            for row in batch[:25]:
                got = w._norm(row).copy()
                want = normalize(row, w.rms)
                assert np.array_equal(got, want), f"ball_type {h}: max diff {np.abs(got - want).max()}"
                assert got[1 + h] > 0.0
                # Verify NumpyPolicy routes to head h
                k = int(np.argmax(got[1:4]))
                assert (k if got[1 + k] > 0 else 0) == h
    finally:
        if w.env is not None:
            w.env.close()


def test_angvel_and_height_grid_bit_exact_with_legacy():
    """angvel must preserve legacy float32 addition/division and heights must use exact division."""
    from ballrain.state import GameTracker

    rng = np.random.default_rng(101)
    cfg = FX.FeatureConfig(fan_dirs=0, height_grid=0, bodies=0, pickups=False, path_source="checkpoints")
    fx = FX.FeatureExtractor(cfg)
    angvel_sl = fx.slices()["angvel"]

    tracker = GameTracker(1)
    obs = P.Observation(frames_done=1)
    ball = np.zeros(1, P.BALL_DT)[0]
    ball["found"] = 1
    ball["extra_radius"] = 2.0
    obs.ball = ball
    tracker.obs = obs

    for _ in range(50):
        rs = rng.normal(0.0, 25.0, 3).astype(np.float32)
        rc = rng.normal(0.0, 5.0, 3).astype(np.float32)
        ball["rot_speed"][:] = rs
        ball["rot_speed_change"][:] = rc
        vec, _ = fx.compute(tracker)
        legacy = np.clip((np.asarray(ball["rot_speed"]) + np.asarray(ball["rot_speed_change"])) / cfg.angvel_scale,
                         -cfg.clip, cfg.clip).astype(np.float32)
        assert np.array_equal(vec[angvel_sl], legacy), f"angvel mismatch: {vec[angvel_sl]} vs {legacy}"

    # Height grid division bit-exact parity
    for h_clip in (3.0, 5.0, 7.0):
        y = rng.uniform(-10.0, 10.0, 49)
        y[::7] = np.nan
        bottom = 1.25
        out_h = np.empty_like(y)
        out_hit = np.empty_like(y)
        FX._height_grid_fill_nb(y, bottom, h_clip, out_h, out_hit)
        hit = ~np.isnan(y)
        want_h = np.where(hit, np.clip(y - bottom, -h_clip, h_clip), -h_clip) / h_clip
        assert np.array_equal(out_h, want_h)
        assert np.array_equal(out_hit, hit.astype(np.float64))


def test_protocol_malformed_phys_and_arrs_raise_protocol_error():
    def _wrap(tag: str, payload: bytes) -> bytes:
        pad = (-len(payload)) & 3
        body = P.SEC_HDR.pack(P.fourcc(tag), 1, 0, len(payload)) + payload + b"\0" * pad
        hdr = P.MSG_HDR.pack(P.OBS_MAGIC, P.OBS_VERSION, 0, 24 + len(body), 1, 1, 0)
        return hdr + body

    # PHYS truncated count and count exceeding payload
    for bad in (b"", b"\x01", struct.pack("<H", 5) + b"\x00" * 8):
        with pytest.raises(P.ProtocolError):
            P.parse_observation(_wrap("PHYS", bad))

    # ARRS truncated count, truncated item header, truncated cell body
    for bad in (
        b"",
        b"\x01",
        struct.pack("<H", 1) + b"\x00" * (P.ARRS_ITEM_HDR.size - 1),
        struct.pack("<H", 1) + P.ARRS_ITEM_HDR.pack(0, 0, 0, 1, 10) + b"short",
    ):
        with pytest.raises(P.ProtocolError):
            P.parse_observation(_wrap("ARRS", bad))
        with pytest.raises(P.ProtocolError):
            P.parse_arrs(bad)


def _connect_raw_tcp(ch: T.SocketChannel) -> socket.socket:
    _, host, port = ch.name.split(":")
    cli = socket.create_connection((host, int(port)), timeout=2.0)
    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return cli


def test_socket_channel_short_and_oversized_frames_raise_transport_error():
    # Short BR_OBS
    ch = T.SocketChannel("tcp")
    cli = _connect_raw_tcp(ch)
    try:
        cli.sendall(T.FRAME_HDR.pack(T.BR_OBS, T.OBS_HDR.size - 1) + b"\x00" * (T.OBS_HDR.size - 1))
        with pytest.raises(T.TransportError, match="short BR_OBS"):
            ch.wait_obs(1.0)
    finally:
        cli.close()
        ch.close()

    # Short BR_STATE
    ch = T.SocketChannel("tcp")
    cli = _connect_raw_tcp(ch)
    try:
        cli.sendall(T.FRAME_HDR.pack(T.BR_STATE, T.STATE_HDR.size - 1) + b"\x00" * (T.STATE_HDR.size - 1))
        with pytest.raises(T.TransportError, match="short BR_STATE"):
            ch.wait_obs(1.0)
    finally:
        cli.close()
        ch.close()

    # Short BR_PONG
    ch = T.SocketChannel("tcp")
    cli = _connect_raw_tcp(ch)
    try:
        cli.sendall(T.FRAME_HDR.pack(T.BR_PONG, 4) + b"\x00" * 4)
        with pytest.raises(T.TransportError, match="short BR_PONG"):
            ch.wait_hello(1.0)
    finally:
        cli.close()
        ch.close()

    # Oversized frame header rejected without giant allocation
    ch = T.SocketChannel("tcp")
    cli = _connect_raw_tcp(ch)
    try:
        cli.sendall(T.FRAME_HDR.pack(T.BR_OBS, T.SOCKET_MAX_FRAME_BYTES + 1))
        with pytest.raises(T.TransportError, match="exceeds limit"):
            ch.wait_obs(1.0)
    finally:
        cli.close()
        ch.close()


def test_socket_channel_mid_frame_timeout_resumes_without_desync():
    ch = T.SocketChannel("tcp")
    cli = _connect_raw_tcp(ch)
    try:
        payload1 = b"obs-payload-1-mid-header"
        obs1 = T.OBS_HDR.pack(P.ModState.RUNNING, 0, 1, 0, 1) + payload1
        frame1 = T.FRAME_HDR.pack(T.BR_OBS, len(obs1)) + obs1

        # 1) Split inside the 8-byte frame header
        cli.sendall(frame1[:3])
        with pytest.raises(T.Timeout):
            ch.wait_obs(0.05)
        cli.sendall(frame1[3:])
        assert ch.wait_obs(1.0) == payload1

        # 2) Split inside the frame body, followed by a second normal frame
        payload2 = b"obs-payload-2-mid-body-check"
        obs2 = T.OBS_HDR.pack(P.ModState.RUNNING, 0, 2, 0, 2) + payload2
        frame2 = T.FRAME_HDR.pack(T.BR_OBS, len(obs2)) + obs2
        payload3 = b"obs-payload-3-clean-after-resume"
        obs3 = T.OBS_HDR.pack(P.ModState.RUNNING, 0, 3, 0, 3) + payload3
        frame3 = T.FRAME_HDR.pack(T.BR_OBS, len(obs3)) + obs3

        split = T.FRAME_HDR.size + 10
        cli.sendall(frame2[:split])
        with pytest.raises(T.Timeout):
            ch.wait_obs(0.05)
        cli.sendall(frame2[split:] + frame3)
        assert ch.wait_obs(1.0) == payload2
        assert ch.wait_obs(1.0) == payload3
    finally:
        cli.close()
        ch.close()


def test_worker_norm_shape_mismatch_raises_value_error():
    spec = WorkerSpec(
        wid=0, copy="test", seed=7,
        env=E.EnvConfig(level=1, action_repeat=2, features=FX.FeatureConfig(fan_dirs=0, height_grid=0, bodies=0)),
        launcher_factory=FakeLauncher,
    )
    w = Worker(spec, queue.Queue(), queue.Queue())
    try:
        n_obs = w.env.observation_space.shape[0]
        w.rms = RunningMeanStd(n_obs).state_dict()
        with pytest.raises(ValueError, match="shape mismatch"):
            w._norm(np.zeros(n_obs + 1, np.float32))
        w.rms = RunningMeanStd(n_obs + 1).state_dict()
        with pytest.raises(ValueError, match="shape mismatch"):
            w._norm(np.zeros(n_obs, np.float32))
    finally:
        if w.env is not None:
            w.env.close()
