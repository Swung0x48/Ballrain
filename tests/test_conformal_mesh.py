"""Tests for conformal coplanar triangle merging, LevelGeometry integration, ray_down optimization, and rail_query dedup."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from ballrain import conformal as CM
from ballrain import dataset
from ballrain import features as FX
from ballrain import geometry as G
from ballrain import instances
from ballrain import protocol as BP
from ballrain.state import G_RAILS, GameTracker, LevelData


def _grid_quads(nx: int, nz: int, x0: float, x1: float, z0: float, z1: float, y_fn, owner: int = 1,
                skip_rect=None):
    """Build a subdivided grid of triangles with optional rectangular cutout."""
    xs = np.linspace(x0, x1, nx + 1)
    zs = np.linspace(z0, z1, nz + 1)
    A, B, C, ow = [], [], [], []
    for i in range(nx):
        for j in range(nz):
            cx, cz = 0.5 * (xs[i] + xs[i + 1]), 0.5 * (zs[j] + zs[j + 1])
            if skip_rect is not None:
                rx0, rx1, rz0, rz1 = skip_rect
                if rx0 <= cx <= rx1 and rz0 <= cz <= rz1:
                    continue
            p00 = np.array([xs[i], y_fn(xs[i], zs[j]), zs[j]])
            p10 = np.array([xs[i + 1], y_fn(xs[i + 1], zs[j]), zs[j]])
            p11 = np.array([xs[i + 1], y_fn(xs[i + 1], zs[j + 1]), zs[j + 1]])
            p01 = np.array([xs[i], y_fn(xs[i], zs[j + 1]), zs[j + 1]])
            A.extend([p00, p00])
            B.extend([p10, p11])
            C.extend([p11, p01])
            ow.extend([owner, owner])
    return np.asarray(A, np.float64), np.asarray(B, np.float64), np.asarray(C, np.float64), np.asarray(ow, np.int64)


def test_conformal_merge_synthetic_floor_ramp_hole_and_rail():
    # Subdivided 20x20 flat floor with a 4x4 interior cutout (hole)
    A1, B1, C1, O1 = _grid_quads(20, 20, -10.0, 10.0, -10.0, 10.0, lambda x, z: 0.0, owner=1,
                                 skip_rect=(-2.0, 2.0, -2.0, 2.0))
    # Subdivided 20x6 sloped ramp attaching conformally along z = 10
    A2, B2, C2, O2 = _grid_quads(20, 6, -10.0, 10.0, 10.0, 20.0, lambda x, z: 0.25 * (z - 10.0), owner=2)
    # Straight 8-sided rail subdivided into 12 rings along z = -10..10
    n_seg = 12
    zs = np.linspace(-10.0, 10.0, n_seg + 1)
    ang = np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
    rx = 5.0 + 0.25 * np.cos(ang)
    ry = 0.6 + 0.25 * np.sin(ang)
    Ar, Br, Cr, Or = [], [], [], []
    for k in range(n_seg):
        for s in range(8):
            sn = (s + 1) % 8
            p00 = np.array([rx[s], ry[s], zs[k]])
            p10 = np.array([rx[sn], ry[sn], zs[k]])
            p11 = np.array([rx[sn], ry[sn], zs[k + 1]])
            p01 = np.array([rx[s], ry[s], zs[k + 1]])
            Ar.extend([p00, p00])
            Br.extend([p10, p11])
            Cr.extend([p11, p01])
            Or.extend([3, 3])
    A = np.concatenate([A1, A2, np.asarray(Ar, np.float64)])
    B = np.concatenate([B1, B2, np.asarray(Br, np.float64)])
    C = np.concatenate([C1, C2, np.asarray(Cr, np.float64)])
    ow = np.concatenate([O1, O2, np.asarray(Or, np.int64)])
    grp = (ow == 3).astype(np.int64)

    ts_raw = G.TriangleSet(A, B, C, ow)
    cm = CM.conformal_merge_mesh(ts_raw, group_ids=grp)
    ts_conf = G.TriangleSet(cm.A, cm.B, cm.C, cm.owner)

    # 768 floor + 240 ramp + 192 rail = 1200 -> 8 (holed floor) + 2 (ramp) + 16 (8-sided straight rail) = 26
    assert cm.stats["in_tris"] == 1200
    assert cm.stats["out_tris"] <= 28
    assert cm.stats["reduction"] >= 40.0
    assert cm.stats["fallback_patches"] == 0

    # Exact ray parity across 6,000 rays (including hole, floor, ramp, and rail)
    rng = np.random.default_rng(11)
    P = np.column_stack([rng.uniform(-11.0, 11.0, 6000), np.full(6000, 10.0), rng.uniform(-11.0, 21.0, 6000)])
    yr, _ = ts_raw.ray_down(P)
    yc, _ = ts_conf.ray_down(P)
    assert np.array_equal(np.isfinite(yr), np.isfinite(yc))
    both = np.isfinite(yr)
    assert np.max(np.abs(yr[both] - yc[both])) <= 1e-6

    # Walkable BoundaryEdges parity (within BoundaryEdges' G.WELD=1e-3 quantization; no fake interior edges)
    e_raw = G.BoundaryEdges(ts_raw, owner_filter=lambda o: o != 3)
    e_conf = G.BoundaryEdges(ts_conf, owner_filter=lambda o: o != 3)
    assert len(e_conf.S0) < len(e_raw.S0)
    Q = np.column_stack([rng.uniform(-12.0, 12.0, 1000), np.zeros(1000), rng.uniform(-12.0, 22.0, 1000)])
    dr = np.array([e_raw.distance(q, 12.0) for q in Q])
    dc = np.array([e_conf.distance(q, 12.0) for q in Q])
    assert np.max(np.abs(dr - dc)) <= G.WELD


def test_conformal_preserves_nonmanifold_creases_and_owners():
    # Two coplanar floor quads on owner 1 meeting a vertical wall on owner 1 along the shared seam x = 0
    A = np.array([
        [-2.0, 0.0, 0.0], [-2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
    ], np.float64)
    B = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.0, 2.0],
        [2.0, 0.0, 0.0], [2.0, 0.0, 2.0],
        [0.0, 0.0, 2.0], [0.0, 2.0, 2.0],
    ], np.float64)
    C = np.array([
        [0.0, 0.0, 2.0], [-2.0, 0.0, 2.0],
        [2.0, 0.0, 2.0], [0.0, 0.0, 2.0],
        [0.0, 2.0, 2.0], [0.0, 2.0, 0.0],
    ], np.float64)
    ow = np.array([1, 1, 1, 1, 1, 1], np.int64)
    cm = CM.conformal_merge_mesh((A, B, C), owner=ow)
    # Left floor merges (2->2), right floor merges (2->2), wall merges (2->2), seam at x=0 stays conformal
    ts_raw = G.TriangleSet(A, B, C, ow)
    ts_conf = G.TriangleSet(cm.A, cm.B, cm.C, cm.owner)
    P = np.array([[-1.0, 5.0, 1.0], [1.0, 5.0, 1.0], [-0.5, 5.0, 0.5], [0.5, 5.0, 1.5]])
    assert np.allclose(ts_raw.ray_down(P)[0], ts_conf.ray_down(P)[0], atol=1e-9)
    # Different owners never merge even if coplanar
    ow_diff = np.array([1, 1, 2, 2, 1, 1], np.int64)
    cm2 = CM.conformal_merge_mesh((A[:4], B[:4], C[:4]), owner=ow_diff[:4])
    assert set(cm2.owner.tolist()) == {1, 2}


def test_level_geometry_kill_switch_mmap_v2_and_conformal_arrays(tmp_path, monkeypatch):
    from tests.test_mmap_cache import _build_rich_tracker

    tr = _build_rich_tracker(160, with_rails=True)
    FX._GEOM_CACHE.clear()
    FX._KEY_OF.clear()

    monkeypatch.setenv("BALLRAIN_NO_CONFORMAL", "1")
    g_raw = FX.level_geometry(tr, cache_dir=tmp_path)
    assert not g_raw.conformal
    assert len(g_raw.tris) == 648
    assert g_raw._mmap is not None
    assert "conformal=0" not in g_raw.key  # static_key unchanged

    monkeypatch.setenv("BALLRAIN_NO_CONFORMAL", "0")
    g_conf = FX.level_geometry(tr, cache_dir=tmp_path)
    assert g_conf is not g_raw
    assert g_conf.conformal
    assert len(g_conf.tris) < 30
    assert g_conf._mmap is not None
    assert FX.GEOM_CACHE_VERSION == 2
    assert list(tmp_path.glob("geom-v2-*.mmap.bin"))

    # Reloading from mmap preserves conformal metadata and conformal_arrays() schema
    FX._GEOM_CACHE.clear()
    g_reload = FX.level_geometry(tr, cache_dir=tmp_path)
    assert g_reload._mmap is not None
    assert g_reload.conformal is True
    assert g_reload._raw_tri_count == 648

    for dt, np_dt in ((np.float64, np.float64), (np.float32, np.float32)):
        arrs = g_reload.conformal_arrays(dtype=dt)
        assert arrs["conformal"] is True
        assert arrs["raw_tri_count"] == 648
        assert arrs["conformal_tri_count"] == len(g_reload.tris)
        for key in ("tris_A", "tris_B", "tris_C", "tris_N", "tris_lo", "tris_hi", "tris_rc_R",
                    "rails_A", "rails_B", "rails_C", "edges_S0", "edges_S1"):
            assert arrs[key].dtype == np_dt
            assert arrs[key].flags.c_contiguous
        assert arrs["tris_rc_R"].shape == (len(g_reload.tris), 16)
        assert arrs["tris_is_rail"].dtype == bool
        assert int(arrs["tris_is_rail"].sum()) == len(g_reload.rails)
        assert arrs["tris_grid_cell"] == G.RAY_CELL


def test_double_rail_query_bug_fixed(monkeypatch):
    from tests.test_features import make_tracker, obs_at

    tr = make_tracker()
    fx = FX.FeatureExtractor(FX.FeatureConfig(version="f8", fan_dirs=4, height_grid=3, bodies=0))
    # Ball far from rails (z=10, rail is around x=6 -> place ball at x=-20 far outside rail_radius=6)
    obs_at(tr, (-20.0, 2.01, 10.0), vel=(0.0, 0.0, 5.0), gap=0.01, fric=True)

    calls = 0
    orig_rq = FX.rail_query

    def counted_rq(rails, pos, r):
        nonlocal calls
        calls += 1
        return orig_rq(rails, pos, r)

    monkeypatch.setattr(FX, "rail_query", counted_rq)
    v, info = fx.compute(tr)
    assert calls == 1, f"expected 1 rail_query call when no rails nearby, got {calls}"
    assert v[fx.slices()["rail_dist"]][0] == 1.0
    assert np.all(v[fx.slices()["rails_lr"]] == 0.0)
    assert info["rails_lr"] == [None, None]


def _find_l01_level_msg() -> Path | None:
    rt = instances.runtime_dir()
    candidates = [
        rt / "datasets" / f"tas-v{dataset.DATASET_VERSION}" / "SR01_1_14_457_264" / "level.msg",
        instances.REPO_ROOT / "runtime" / "datasets" / f"tas-v{dataset.DATASET_VERSION}" / "SR01_1_14_457_264" / "level.msg",
    ]
    return next((p for p in candidates if p.is_file()), None)


def test_l01_conformal_reduction_ray_parity_and_speedup(monkeypatch):
    lvl_msg = _find_l01_level_msg()
    if lvl_msg is None:
        pytest.skip("Real L01 level.msg not present in runtime")

    tr = GameTracker(LevelData())
    tr.level_no = 1
    tr.merge_level(BP.parse_level_message(lvl_msg.read_bytes())[0])
    inc = lvl_msg.with_name("level.msg.inc")
    if inc.is_file():
        for m in BP.parse_level_stream(inc.read_bytes())[0]:
            tr.merge_level(m)

    FX._GEOM_CACHE.clear()
    FX._KEY_OF.clear()
    monkeypatch.setenv("BALLRAIN_NO_CONFORMAL", "1")
    g_raw = FX.LevelGeometry(tr)
    monkeypatch.delenv("BALLRAIN_NO_CONFORMAL", raising=False)
    g_conf = FX.LevelGeometry(tr)

    n_raw = len(g_raw.tris)
    n_conf = len(g_conf.tris)
    assert n_conf < n_raw
    assert g_conf.conformal_stats["fallback_patches"] == 0
    reduction = n_raw / n_conf

    # 12,000+ surface-vicinity + offset rays across L01
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, n_raw, 12000)
    P_q = (g_raw.tris.A[idx] + g_raw.tris.B[idx] + g_raw.tris.C[idx]) / 3.0 + rng.normal(0.0, 0.35, (12000, 3))
    P_q[:, 1] += 3.0
    yr, _ = g_raw.tris.ray_down(P_q)
    yc, _ = g_conf.tris.ray_down(P_q)
    both = np.isfinite(yr) & np.isfinite(yc)
    assert both.sum() > 8000
    assert int(np.sum(np.isfinite(yr) != np.isfinite(yc))) == 0
    max_err = float(np.max(np.abs(yr[both] - yc[both])))
    assert max_err <= 1e-5

    # Benchmark Numba ray_down speedup (raw cell=4.0 baseline vs conformal cell=G.RAY_CELL + descending hi_y)
    if G.HAVE_NUMBA:
        ts_raw_c4 = G.TriangleSet(g_raw.tris.A, g_raw.tris.B, g_raw.tris.C, g_raw.tris.owner, grid_cell=4.0)
        centers = g_raw.tris.A[rng.integers(0, n_raw, 64)]
        batches = []
        for c in centers:
            q = c + rng.uniform(-8.0, 8.0, (305, 3))
            q[:, 1] = c[1] + 5.0
            batches.append(q)
        ts_raw_c4.ray_down(batches[0])
        g_conf.tris.ray_down(batches[0])
        t0 = time.perf_counter()
        for i in range(400):
            ts_raw_c4.ray_down(batches[i % 64])
        raw_us = (time.perf_counter() - t0) / 400 * 1e6
        t0 = time.perf_counter()
        for i in range(400):
            g_conf.tris.ray_down(batches[i % 64])
        conf_us = (time.perf_counter() - t0) / 400 * 1e6
        assert conf_us < raw_us
        print(f"L01 tris {n_raw}->{n_conf} ({reduction:.2f}x), 12k ray max_err={max_err:.2e}, "
              f"305-ray {raw_us:.1f}us->{conf_us:.1f}us ({raw_us/conf_us:.2f}x)")
