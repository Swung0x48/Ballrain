"""Tests for cross-platform read-only MAP_SHARED mmap caching (ballrain.mmapcache, FastReach, LevelGeometry)."""
from __future__ import annotations

import gc
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from ballrain import fastreach as FR
from ballrain import features as FX
from ballrain import instances
from ballrain import mmapcache as MC
from ballrain import protocol as BP
from ballrain import reach_features as RF
from ballrain.state import G_RAILS, GameTracker


def _build_rich_tracker(
    n_strips: int = 160,
    with_rails: bool = True,
    road_ckid: int = 100,
    z_eps_f64: float = 0.0,
) -> GameTracker:
    """Build a synthetic GameTracker with >300 triangles (walkable road, walls, optional rails)."""
    verts = []
    faces = []
    for i in range(n_strips):
        z0 = -2.0 * i + (z_eps_f64 if i == 1 else 0.0)
        z1 = -2.0 * (i + 1)
        b = len(verts)
        verts.extend([
            [-6.0, 0.0, z0], [6.0, 0.0, z0], [6.0, 0.0, z1], [-6.0, 0.0, z1],
            [-6.0, 2.0, z0], [-6.0, 2.0, z1],
        ])
        faces.extend([
            [b + 0, b + 1, b + 2], [b + 0, b + 2, b + 3],  # floor
            [b + 0, b + 3, b + 5], [b + 0, b + 5, b + 4],  # left wall
        ])
    road_v = np.asarray(verts, np.float64 if z_eps_f64 else np.float32)
    road_f = np.asarray(faces, np.uint32)

    rv = np.array([
        [5.5, 0.5, 0.0], [5.7, 0.5, 0.0], [5.7, 0.7, 0.0], [5.5, 0.7, 0.0],
        [5.5, 0.5, -20.0], [5.7, 0.5, -20.0], [5.7, 0.7, -20.0], [5.5, 0.7, -20.0],
    ], np.float32)
    rf = np.array([
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], np.uint32)

    eye4 = np.eye(4, dtype=np.float32)
    eye43 = eye4[:, :3].copy()
    groups = [BP.Group(ckid=200, name=G_RAILS, members=np.array([101], dtype=np.uint32))] if with_rails else []
    msg = BP.LevelMessage(
        frames_done=0,
        entities=[
            BP.Entity(ckid=road_ckid, name="Road_01", class_id=0, parent=0, visible=True,
                      matrix=eye43, contact_id=-1, coll_id=-1, floor=b""),
            BP.Entity(ckid=101, name="Rail_01", class_id=0, parent=0, visible=True,
                      matrix=eye43, contact_id=-1, coll_id=-1, floor=b""),
        ],
        groups=groups,
        meshes=[
            BP.Mesh(ckid=road_ckid, mesh=1, kind=1, matrix=eye4, vertices=road_v, faces=road_f),
            BP.Mesh(ckid=101, mesh=2, kind=1, matrix=eye4, vertices=rv, faces=rf),
        ],
        phys=[
            BP.PhysRecord(seq=1, frame=0, ckid=road_ckid, unphysicalize=False, fixed=True),
            BP.PhysRecord(seq=2, frame=0, ckid=101, unphysicalize=False, fixed=True),
        ],
        depth=[(0, np.array([-50.0, -30.0, -400.0]), np.array([50.0, -20.0, 20.0]))],
    )
    tr = GameTracker(1)
    tr.level_no = 1
    tr.merge_level(msg)
    return tr


def test_mmapcache_roundtrip_alignment_readonly_and_safe_close():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bundle.mmap.bin"
        arrs = {
            "f32": np.arange(1024, dtype=np.float32).reshape(32, 32),
            "empty": np.zeros((0, 3), dtype=np.int64),
            "scalar": np.array(3.25, dtype=np.float64),
            "u8": np.arange(19, dtype=np.uint8),
            "fortran": np.asfortranarray(np.arange(24, dtype=np.int32).reshape(4, 6)),
        }
        assert MC.write_mmap(p, "k-roundtrip", arrs, meta={"n": np.int64(7), "tag": "ok"})
        b = MC.load_mmap(p, expected_key="k-roundtrip")
        assert b is not None
        assert b.key == "k-roundtrip"
        assert b.meta == {"n": 7, "tag": "ok"}
        assert b.inode is not None
        for k, orig in arrs.items():
            v = b.arrays[k]
            assert v.dtype == orig.dtype and v.shape == orig.shape
            assert not v.flags.writeable
            assert v.flags.c_contiguous
            assert np.array_equal(v, orig)
            if v.nbytes > 0:
                assert v.base is b._mm
                assert (v.ctypes.data % MC.ALIGN) == 0
                with pytest.raises(ValueError):
                    v.reshape(-1)[0] = 0
        # Live view must remain valid & readable after bundle.close() (no use-after-unmap)
        live_view = b.arrays["f32"]
        b.close()
        assert np.array_equal(live_view, arrs["f32"])
        del live_view, v, b
        gc.collect()


def test_mmapcache_kill_switch_corrupt_spans_and_unwritable(monkeypatch):
    # Kill-switch parsing: 0/false/"" keep mmap enabled; 1/true/yes/on disable
    for enabled_val in ("", "0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("BALLRAIN_NO_MMAP", enabled_val)
        assert not MC.mmap_disabled(), enabled_val
    for disabled_val in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("BALLRAIN_NO_MMAP", disabled_val)
        assert MC.mmap_disabled(), disabled_val
    monkeypatch.delenv("BALLRAIN_NO_MMAP", raising=False)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ok.mmap.bin"
        arrs = {"x": np.arange(64, dtype=np.float64), "y": np.arange(64, dtype=np.float64)}
        assert MC.write_mmap(p, "k1", arrs, meta={"a": 1})
        raw = p.read_bytes()

        assert MC.load_mmap(p, expected_key="k2") is None

        # Truncated file
        trunc = Path(td) / "trunc.mmap.bin"
        trunc.write_bytes(raw[:-16])
        assert MC.load_mmap(trunc, expected_key="k1") is None

        # Bad magic
        bad_magic = Path(td) / "bad_magic.mmap.bin"
        bad_magic.write_bytes(b"NOPE0000" + raw[8:])
        assert MC.load_mmap(bad_magic, expected_key="k1") is None

        # Craft overlapping spans + bool version headers
        def _write_crafted(dst: Path, hdr_obj: dict, payload_len: int = 512):
            hb = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
            ds = MC._align_up(MC._HDR_PREFIX.size + len(hb))
            hdr_obj["total_bytes"] = ds + payload_len
            hb = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
            ds = MC._align_up(MC._HDR_PREFIX.size + len(hb))
            hdr_obj["total_bytes"] = ds + payload_len
            hb = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
            with open(dst, "wb") as f:
                f.write(MC._HDR_PREFIX.pack(MC.MAGIC, len(hb)))
                f.write(hb)
                f.write(b"\x00" * (ds - MC._HDR_PREFIX.size - len(hb)))
                f.write(b"\x00" * payload_len)

        overlap = Path(td) / "overlap.mmap.bin"
        _write_crafted(overlap, {
            "version": 1, "key": "k1", "meta": {}, "total_bytes": 0,
            "arrays": [
                ["a", "<f8", [16], 256, 128],
                ["b", "<f8", [16], 320, 128],  # overlaps [256, 384)
            ],
        })
        assert MC.load_mmap(overlap, expected_key="k1") is None

        bool_ver = Path(td) / "boolver.mmap.bin"
        _write_crafted(bool_ver, {
            "version": True, "key": "k1", "meta": {}, "total_bytes": 0,
            "arrays": [["a", "<f8", [8], 256, 64]],
        })
        assert MC.load_mmap(bool_ver, expected_key="k1") is None

        # Unwritable parent
        blocker = Path(td) / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        assert not MC.write_mmap(blocker / "sub" / "x.mmap.bin", "k1", arrs)
        assert MC.ensure_mmap(blocker / "sub" / "x.mmap.bin", "k1", arrs) is None

        monkeypatch.setenv("BALLRAIN_NO_MMAP", "1")
        assert MC.ensure_mmap(p, "k1", arrs) is None


@pytest.mark.skipif(not FR.HAVE_NUMBA, reason="fastreach requires numba")
def test_fastreach_mmap_parity_rebuild_inplace_and_corrupt_recovery(tmp_path, monkeypatch):
    from tests.test_reach_obs import fake_tracker

    tr = fake_tracker()
    c_nommap = tmp_path / "nommap"
    c_mmap = tmp_path / "mmap"

    monkeypatch.setenv("BALLRAIN_NO_MMAP", "1")
    fr_ref = FR.FastReach.fields_for_tracker(tr, cache_dir=c_nommap)
    assert fr_ref._mmap is None

    monkeypatch.delenv("BALLRAIN_NO_MMAP", raising=False)
    fr_m1 = FR.FastReach.fields_for_tracker(tr, cache_dir=c_mmap)
    assert fr_m1._mmap is not None
    fr_m2 = FR.FastReach.fields_for_tracker(tr, cache_dir=c_mmap)
    assert fr_m2._mmap is not None
    assert fr_m1._mmap.inode == fr_m2._mmap.inode

    for k in FR.FastReach.ARRAYS:
        a_ref = getattr(fr_ref, k)
        a_m = getattr(fr_m2, k)
        assert np.array_equal(a_ref, a_m, equal_nan=True), k
        assert not a_m.flags.writeable, k
        if a_m.nbytes > 0:
            assert a_m.base is fr_m2._mmap._mm, k

    states = [
        ([0.0, 0.7, -5.0], [0.0, 0.0, -5.0], 0, 0),
        ([1.5, 0.7, -20.0], [3.0, 0.0, -10.0], 1, 2),
        ([0.0, 4.0, -15.0], [1.0, 2.0, -8.0], 2, 1),
        ([4.8, 0.7, -30.0], [6.0, 0.0, 0.0], 0, 3),
    ]
    for pos, vel, bt, q in states:
        v_ref, i_ref = fr_ref.perceive(pos, vel, bt, q, debug=True)
        v_m, i_m = fr_m2.perceive(pos, vel, bt, q, debug=True)
        assert np.array_equal(v_ref, v_m)
        assert np.array_equal(
            np.array(list(i_ref["dbg"].values()), np.float64),
            np.array(list(i_m["dbg"].values()), np.float64),
            equal_nan=True,
        )
        assert np.array_equal(fr_ref.support(pos)[0], fr_m2.support(pos)[0], equal_nan=True)
        assert fr_ref.sdf(pos) == fr_m2.sdf(pos)
        assert fr_ref.rail_dist(pos) == fr_m2.rail_dist(pos)
        assert fr_ref.landing_reachable(pos, vel, (pos[0], pos[2] - 5.0), ball_type=bt) == \
               fr_m2.landing_reachable(pos, vel, (pos[0], pos[2] - 5.0), ball_type=bt)

    # set_unknown_boxes + _thread_view + close() safety while live view still runs Numba perceive
    fr_m2.set_unknown_boxes([([0.0, 0.0, -10.0], [2.0, 2.0, -8.0])])
    tv = RF._thread_view(fr_m2)
    fr_m2.close()
    v_tv, _ = tv.perceive([0.0, 0.7, -5.0], [0.0, 0.0, -5.0], 0, 0)
    assert np.isfinite(v_tv).all()

    # for_tracker(rebuild=True) with same logical key must return NEW arrays, never stale mmap
    c_ft = tmp_path / "ft"
    ft1 = FR.FastReach.for_tracker(tr, cache_dir=c_ft, name="L01")
    assert ft1._mmap is not None
    orig_build = FR.FastReach.build

    def _patched_build(*a, **kw):
        built = orig_build(*a, **kw)
        built.Hh = built.Hh.copy()
        built.Hh[0, 0, 0, 0] = 123.5
        return built

    monkeypatch.setattr(FR.FastReach, "build", classmethod(lambda cls, *a, **kw: _patched_build(*a, **kw)))
    ft2 = FR.FastReach.for_tracker(tr, cache_dir=c_ft, name="L01", rebuild=True)
    assert ft2._mmap is not None
    assert float(ft2.Hh[0, 0, 0, 0]) == 123.5
    assert float(ft1.Hh[0, 0, 0, 0]) != 123.5
    # Reloading without rebuild must also hit the NEW rebuilt arrays
    ft3 = FR.FastReach.for_tracker(tr, cache_dir=c_ft, name="L01", rebuild=False)
    assert float(ft3.Hh[0, 0, 0, 0]) == 123.5
    monkeypatch.setattr(FR.FastReach, "build", orig_build)

    # Same-key in-place .npz overwrite must never return stale mmap arrays
    ip_npz = tmp_path / "inplace.npz"
    fr_ref.save(ip_npz)
    ip1 = FR.FastReach.load(ip_npz)
    assert ip1._mmap is not None
    hh_mod = fr_ref.Hh.copy()
    hh_mod[0, 0, 0, 0] = -77.25
    np.savez(ip_npz, info=np.array(json.dumps(fr_ref.info, default=float)),
             **{k: (hh_mod if k == "Hh" else getattr(fr_ref, k)) for k in FR.FastReach.ARRAYS})
    ip2 = FR.FastReach.load(ip_npz)
    assert ip2._mmap is not None
    assert float(ip2.Hh[0, 0, 0, 0]) == -77.25

    # Corrupt-but-valid-format .mmap.bin (bad CSR rstart length) is rejected and overwritten cleanly
    bad_dir = tmp_path / "corrupt_fr"
    bad_dir.mkdir()
    bad_npz = bad_dir / "f.npz"
    fr_ref.save(bad_npz)
    sha = FR.FastReach._sha256_file(bad_npz)
    bad_mpath = FR.FastReach._mmap_path_for_sha(bad_npz, sha)
    bad_arrays = {k: getattr(fr_ref, k) for k in FR.FastReach.ARRAYS}
    bad_arrays["rstart"] = np.zeros(3, dtype=np.int32)  # invalid CSR length
    assert MC.write_mmap(bad_mpath, f"npz-sha256:{sha}", bad_arrays, meta={"info": fr_ref.info})
    repaired = FR.FastReach.load(bad_npz)
    assert repaired._mmap is not None
    assert len(repaired.rstart) == len(fr_ref.rstart)
    assert np.array_equal(repaired.Hh, fr_ref.Hh, equal_nan=True)

    # Unwritable cache_dir fallback on FastReach.load()
    ro_npz = next(c_nommap.glob("*.npz"))
    orig_write = MC.write_mmap
    monkeypatch.setattr(MC, "write_mmap", lambda *a, **kw: False)
    fr_fb = FR.FastReach.load(ro_npz)
    assert fr_fb._mmap is None
    assert np.array_equal(fr_fb.Hh, fr_ref.Hh, equal_nan=True)
    monkeypatch.setattr(MC, "write_mmap", orig_write)


def test_level_geometry_mmap_parity_exact_key_and_corrupt_recovery(tmp_path, monkeypatch):
    tr = _build_rich_tracker(160, with_rails=True)
    FX._GEOM_CACHE.clear()
    FX._KEY_OF.clear()

    # Toggling BALLRAIN_NO_MMAP must isolate _GEOM_CACHE without manual clear
    monkeypatch.setenv("BALLRAIN_NO_MMAP", "1")
    g_ref = FX.level_geometry(tr, cache_dir=tmp_path)
    assert g_ref._mmap is None
    assert g_ref.tris.A.flags.writeable

    monkeypatch.setenv("BALLRAIN_NO_MMAP", "0")  # "0" means enabled
    g_m1 = FX.level_geometry(tr, cache_dir=tmp_path)
    assert g_m1._mmap is not None
    assert g_m1 is not g_ref

    # Second load after clearing in-process cache hits existing mmap inode directly
    FX._GEOM_CACHE.clear()
    g_m2 = FX.level_geometry(tr, cache_dir=tmp_path)
    assert g_m2._mmap is not None
    assert g_m2._mmap.inode == g_m1._mmap.inode
    assert not g_m2.tris.A.flags.writeable
    assert g_m2.tris.A.base is g_m2._mmap._mm
    assert g_m2.tris._rcache is not None
    assert not g_m2.tris._rcache[2].flags.writeable
    assert g_m2.tris._rcache[2].base is g_m2._mmap._mm
    assert not g_m2.edges.S0.flags.writeable
    assert g_m2.edges.S0.base is g_m2._mmap._mm

    rng = np.random.default_rng(123)
    P = np.column_stack([rng.uniform(-7.0, 7.0, 64), rng.uniform(-1.0, 5.0, 64), rng.uniform(-310.0, 5.0, 64)])
    y_ref, t_ref = g_ref.tris.ray_down(P)
    y_m, t_m = g_m2.tris.ray_down(P)
    assert np.array_equal(y_ref, y_m, equal_nan=True)
    assert np.array_equal(t_ref, t_m)

    for q in P[:16]:
        assert np.array_equal(g_ref.tris.candidates(q, 3.0), g_m2.tris.candidates(q, 3.0))
        c_ref = g_ref.tris.closest(q, 4.0)
        c_m = g_m2.tris.closest(q, 4.0)
        if c_ref is None:
            assert c_m is None
        else:
            assert c_m is not None
            assert c_ref["d"] == c_m["d"] and c_ref["tri"] == c_m["tri"] and c_ref["owner"] == c_m["owner"]
            assert np.array_equal(c_ref["q"], c_m["q"])
            assert np.array_equal(c_ref["face_normal"], c_m["face_normal"])
        assert g_ref.edges.distance(q, 12.0) == g_m2.edges.distance(q, 12.0)
        rc_ref = g_ref.rails.closest(q, 6.0)
        rc_m = g_m2.rails.closest(q, 6.0)
        assert (rc_ref is None) == (rc_m is None)
        if rc_ref is not None:
            assert rc_ref["d"] == rc_m["d"] and rc_ref["tri"] == rc_m["tri"]

    # close() safety while live geometry arrays still queried
    g_m2.close()
    y_after, _ = g_m2.tris.ray_down(P[:4])
    assert np.array_equal(y_after, y_ref[:4], equal_nan=True)

    # Cache key MUST distinguish rail membership, owner CK ID, and float64 precision
    tr_norail = _build_rich_tracker(160, with_rails=False)
    tr_other_ck = _build_rich_tracker(160, with_rails=True, road_ckid=105)
    tr_f64_shift = _build_rich_tracker(160, with_rails=True, z_eps_f64=1e-9)
    k_base = FX._geom_cache_key(tr)
    assert FX._geom_cache_key(tr_norail) != k_base
    assert FX._geom_cache_key(tr_other_ck) != k_base
    assert FX._geom_cache_key(tr_f64_shift) != k_base

    g_norail = FX.level_geometry(tr_norail, cache_dir=tmp_path)
    assert len(g_norail.rails) == 0 and len(g_m1.rails) == 8
    assert len(g_norail.edges.S0) != len(g_m1.edges.S0)

    g_other_ck = FX.level_geometry(tr_other_ck, cache_dir=tmp_path)
    assert 105 in set(g_other_ck.tris.owner.tolist()) and 100 not in set(g_other_ck.tris.owner.tolist())

    # Corrupt-but-valid-format geometry .mmap.bin (bad CSR start length & OverflowError cell) is rejected & overwritten
    corrupt_dir = tmp_path / "corrupt_geom"
    g_key = FX._geom_cache_key(tr)
    bad_mpath = corrupt_dir / f"geom-v{FX.GEOM_CACHE_VERSION}-{g_key.rsplit(':', 1)[-1][:16]}.mmap.bin"
    arrs, meta = g_ref.to_mmap_payload(precompute_rcache=True)
    arrs["tris_g_start"] = np.zeros(2, dtype=np.int64)  # invalid CSR length
    assert MC.write_mmap(bad_mpath, g_key, arrs, meta=meta)
    FX._GEOM_CACHE.clear()
    g_repaired = FX.level_geometry(tr, cache_dir=corrupt_dir)
    assert g_repaired._mmap is not None
    assert len(g_repaired.tris.grid.start) == len(g_ref.tris.grid.start)

    # Validator OverflowError on huge JSON integer in grid.cell must also trigger clean rebuild
    overflow_dir = tmp_path / "overflow_geom"
    ov_mpath = overflow_dir / f"geom-v{FX.GEOM_CACHE_VERSION}-{g_key.rsplit(':', 1)[-1][:16]}.mmap.bin"
    arrs2, meta2 = g_ref.to_mmap_payload(precompute_rcache=True)
    meta2["tris_grid"]["cell"] = 10**400
    assert MC.write_mmap(ov_mpath, g_key, arrs2, meta=meta2)
    FX._GEOM_CACHE.clear()
    g_ov = FX.level_geometry(tr, cache_dir=overflow_dir)
    assert g_ov._mmap is not None
    assert g_ov.tris.grid.cell == g_ref.tris.grid.cell

    # Tiny synthetic level (<256 tris) stays writeable and does not write a geom mmap
    tiny = _build_rich_tracker(4)
    tiny_dir = tmp_path / "tiny"
    FX._GEOM_CACHE.clear()
    g_tiny = FX.level_geometry(tiny, cache_dir=tiny_dir)
    assert g_tiny._mmap is None
    assert g_tiny.tris.A.flags.writeable
    g_tiny.tris.A[0, 1] += 1e-6
    assert not tiny_dir.exists() or not [f for f in tiny_dir.iterdir() if f.name.endswith(".mmap.bin")]
    FX._GEOM_CACHE.clear()


_RACE_SUB = r"""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
from ballrain import fastreach as FR, features as FX, mmapcache as MC
from test_reach_obs import fake_tracker
from test_mmap_cache import _build_rich_tracker

base = Path(sys.argv[3])
idx = int(sys.argv[4])
ready_dir = base / "ready"
go_file = base / "go"

# Pre-build inputs before start barrier so all 8 processes hit cold mmap caches simultaneously
tr = fake_tracker()
tr_rich = _build_rich_tracker(160)
raw_arr = {"a": np.arange(4096, dtype=np.float32).reshape(64, 64)}

(ready_dir / f"{idx}.ready").write_text("1", encoding="utf-8")
while not go_file.exists():
    time.sleep(0.01)

# 1) raw mmapcache get_or_build_mmap race
b = MC.get_or_build_mmap(base / "raw.mmap.bin", "race-k", lambda: (raw_arr, {"v": 1}))
assert b is not None and not b.arrays["a"].flags.writeable and b.arrays["a"].base is b._mm
raw_sum = float(b.arrays["a"].sum())

# 2) FastReach.fields_for_tracker race
fr = FR.FastReach.fields_for_tracker(tr, cache_dir=base / "fr")
assert fr._mmap is not None and not fr.Hh.flags.writeable and fr.Hh.base is fr._mmap._mm
vec, _ = fr.perceive([0.0, 0.7, -5.0], [0.0, 0.0, -5.0], 0, 0)

# 3) LevelGeometry race
FX._GEOM_CACHE.clear()
geo = FX.level_geometry(tr_rich, cache_dir=base / "geom")
assert geo._mmap is not None and not geo.tris.A.flags.writeable and geo.tris.A.base is geo._mmap._mm
y, _ = geo.tris.ray_down(np.array([[0.0, 2.0, -10.0], [1.0, 2.0, -50.0]]))

print(json.dumps({
    "raw_sum": raw_sum,
    "raw_ino": list(b.inode),
    "built_by": fr.info.get("built_by"),
    "fr_ino": list(fr._mmap.inode),
    "vec_sum": float(vec.sum()),
    "geo_ino": list(geo._mmap.inode),
    "ray_sum": float(np.nansum(y)),
}))
"""


@pytest.mark.skipif(not FR.HAVE_NUMBA, reason="fastreach requires numba")
def test_concurrent_cold_start_race_8_processes(tmp_path):
    root = str(Path(__file__).resolve().parents[1])
    here = str(Path(__file__).resolve().parent)
    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()
    go_file = tmp_path / "go"

    child_env = os.environ.copy()
    child_env.pop("BALLRAIN_NO_MMAP", None)

    procs: list[subprocess.Popen] = []
    outs = []
    try:
        for i in range(8):
            procs.append(subprocess.Popen(
                [sys.executable, "-I", "-c", _RACE_SUB, root, here, str(tmp_path), str(i)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=child_env,
            ))
        deadline = time.monotonic() + 120.0
        while len(list(ready_dir.glob("*.ready"))) < 8:
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for 8 race workers to reach start barrier")
            for p in procs:
                if p.poll() is not None:
                    _, err = p.communicate(timeout=5)
                    raise AssertionError(f"Worker exited before barrier ({p.returncode}): {err[-2000:]}")
            time.sleep(0.02)
        go_file.write_text("go", encoding="utf-8")

        for p in procs:
            out, err = p.communicate(timeout=600)
            assert p.returncode == 0, err[-3000:]
            outs.append(json.loads(out.strip().splitlines()[-1]))
    finally:
        try:
            go_file.write_text("go", encoding="utf-8")
        except OSError:
            pass
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)

    assert len({o["raw_sum"] for o in outs}) == 1
    assert len({o["built_by"] for o in outs}) == 1
    assert len({o["vec_sum"] for o in outs}) == 1
    assert len({o["ray_sum"] for o in outs}) == 1
    # All 8 concurrent workers must share ONE physical (st_dev, st_ino) inode per cache file!
    assert len({tuple(o["raw_ino"]) for o in outs}) == 1, [o["raw_ino"] for o in outs]
    assert len({tuple(o["fr_ino"]) for o in outs}) == 1, [o["fr_ino"] for o in outs]
    assert len({tuple(o["geo_ino"]) for o in outs}) == 1, [o["geo_ino"] for o in outs]
    # Verify no leftover temp or lock files
    for sub in (tmp_path, tmp_path / "fr", tmp_path / "geom"):
        for f in sub.iterdir():
            if f.is_file():
                assert not f.name.endswith(".tmp") and not f.name.endswith(".lock"), f


_RSS_SUB = r"""
import ctypes, gc, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
from ballrain import fastreach as FR, features as FX, protocol as BP
from ballrain.state import GameTracker

npz_path = Path(sys.argv[2])
lvl_msg_path = Path(sys.argv[3])
geom_dir = Path(sys.argv[4])

fr = FR.FastReach.load(npz_path)
full, _ = BP.parse_level_message(lvl_msg_path.read_bytes())
tr = GameTracker(1)
tr.level_no = 1
tr.merge_level(full)
FX._GEOM_CACHE.clear()
geo = FX.level_geometry(tr, cache_dir=geom_dir)
v, _ = fr.perceive([0.0, 2.0, -5.0], [1.0, 0.0, -4.0], 0, 0)
y, _ = geo.tris.ray_down(np.array([[0.0, 5.0, -5.0], [1.0, 5.0, -10.0]]))
del full
gc.collect()

def private_bytes():
    if sys.platform == "win32":
        class PMC_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]
        pmc = PMC_EX()
        pmc.cb = ctypes.sizeof(PMC_EX)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        h = k32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        assert ok
        return int(pmc.PrivateUsage)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("Private_Dirty:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return None
    return None

print(json.dumps({
    "private_bytes": private_bytes(),
    "fr_mmap": fr._mmap is not None,
    "geo_mmap": geo._mmap is not None,
    "vec": v.tolist(),
    "ray": [None if np.isnan(x) else float(x) for x in y],
}))
"""


@pytest.mark.skipif(not FR.HAVE_NUMBA, reason="fastreach requires numba")
def test_real_l1_mmap_bit_exact_and_private_memory_drop(tmp_path):
    from ballrain import dataset
    rt = instances.runtime_dir()
    fr_candidates = sorted((rt / "fastreach").glob("L01-*.npz"))
    lvl_candidates = [
        rt / "datasets" / f"tas-v{dataset.DATASET_VERSION}" / "SR01_1_14_457_264" / "level.msg",
        rt / "verify_runs" / "NEW_2002" / "level.msg",
        instances.REPO_ROOT / "runtime" / "datasets" / f"tas-v{dataset.DATASET_VERSION}" / "SR01_1_14_457_264" / "level.msg",
    ]
    lvl_msg = next((p for p in lvl_candidates if p.is_file()), None)
    if not fr_candidates or lvl_msg is None:
        pytest.skip("Real L1 fastreach .npz or level.msg not present in runtime")

    fr_dir = tmp_path / "fr"
    fr_dir.mkdir()
    npz_copy = fr_dir / fr_candidates[0].name
    shutil.copy2(fr_candidates[0], npz_copy)
    geom_dir = tmp_path / "geom"
    root = str(Path(__file__).resolve().parents[1])

    # Warm the mmap files once so steady-state worker load is measured
    FR.FastReach.load(npz_copy).close()
    full, _ = BP.parse_level_message(lvl_msg.read_bytes())
    tr = GameTracker(1)
    tr.level_no = 1
    tr.merge_level(full)
    FX._GEOM_CACHE.clear()
    g_warm = FX.level_geometry(tr, cache_dir=geom_dir)
    g_warm.close()
    FX._GEOM_CACHE.clear()

    def _run_child(no_mmap: bool) -> dict:
        env = os.environ.copy()
        if no_mmap:
            env["BALLRAIN_NO_MMAP"] = "1"
        else:
            env.pop("BALLRAIN_NO_MMAP", None)
        r = subprocess.run(
            [sys.executable, "-I", "-c", _RSS_SUB, root, str(npz_copy), str(lvl_msg), str(geom_dir)],
            capture_output=True, text=True, env=env, timeout=180,
        )
        assert r.returncode == 0, r.stderr[-3000:]
        return json.loads(r.stdout.strip().splitlines()[-1])

    res_nommap = _run_child(no_mmap=True)
    res_mmap = _run_child(no_mmap=False)

    assert not res_nommap["fr_mmap"] and not res_nommap["geo_mmap"]
    assert res_mmap["fr_mmap"] and res_mmap["geo_mmap"]
    assert res_nommap["vec"] == res_mmap["vec"]
    assert res_nommap["ray"] == res_mmap["ray"]

    if res_nommap["private_bytes"] is not None and res_mmap["private_bytes"] is not None:
        saved_mb = (res_nommap["private_bytes"] - res_mmap["private_bytes"]) / (1024 * 1024)
        assert saved_mb >= 35.0, (
            f"Expected >= 35 MB private memory drop, got {saved_mb:.2f} MB "
            f"(nommap={res_nommap['private_bytes']/1e6:.1f} MB, mmap={res_mmap['private_bytes']/1e6:.1f} MB)"
        )
