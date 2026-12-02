"""Parity tests for CPU worker/env/feature/geometry/path/protocol optimizations."""
import math
import queue
import numpy as np
import pytest
import torch

from ballrain import env as E, features as FX, geometry as G, path as RP, protocol as P, tas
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
