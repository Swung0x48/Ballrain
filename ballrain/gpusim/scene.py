"""Static and initial dynamic scene loader for L01 GPU simulation."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .. import fastreach as FR
from ..dataset import OfflineReplay
from ..features import FeatureConfig, level_geometry
from ..path import ReferencePath, load_tas_path
from ..pickups import load as load_placements
from ..reach import BALLS
from ..reach_features import fields_for
from ..state import G_RAILS, GameTracker

REPO_ROOT = Path(__file__).resolve().parents[2]

# Fallback L01 placements when running from a synthetic level or minimal bundle
_L01_TRAFOS = (
    ((-153.793, 16.590, -272.917), 0),
    ((-191.520, 12.885, -224.550), 2),
    ((147.232, -4.043, -533.231), 2),
    ((302.035, -9.748, -830.547), 0),
)
_L01_PUSHERS = (
    (262.770, -4.680, -795.214),
    (272.770, -4.680, -795.214),
)
_L01_MODUL34_POS = (147.232, -1.842, -563.027)


def find_runtime_dir() -> Path:
    """Resolve runtime directory via BALLRAIN_RUNTIME, repo runtime/, or git-common-dir/../runtime."""
    env_rt = os.environ.get("BALLRAIN_RUNTIME")
    if env_rt:
        return Path(env_rt)
    local_rt = REPO_ROOT / "runtime"
    if (local_rt / "datasets").is_dir():
        return local_rt
    git_ptr = REPO_ROOT / ".git"
    if git_ptr.is_file():
        try:
            txt = git_ptr.read_text(encoding="utf-8").strip()
            if txt.startswith("gitdir:"):
                gd = Path(txt.split(":", 1)[1].strip())
                if not gd.is_absolute():
                    gd = (REPO_ROOT / gd).resolve()
                # Worktree gitdir is <main>/.git/worktrees/<name>
                if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                    main_rt = gd.parent.parent.parent / "runtime"
                    if main_rt.is_dir():
                        return main_rt
        except OSError:
            pass
    return local_rt


def find_l01_record_dir(runtime_dir: Path | None = None) -> Path | None:
    """Locate an L01 TAS dataset directory containing level.msg under runtime/datasets/tas-v1."""
    rt = runtime_dir or find_runtime_dir()
    ds = rt / "datasets" / "tas-v1"
    for name in ("HS01_4740_1_30_344", "HS01_4741_1_29_696", "SR01_1_14_457_264", "HS01_4738_1_31_317"):
        cand = ds / name
        if (cand / "level.msg").is_file():
            return cand
    return None


def _to_gpu(arr: np.ndarray, dtype, device: torch.device) -> torch.Tensor:
    a = np.ascontiguousarray(arr, dtype=dtype)
    if not a.flags.writeable:
        a = a.copy()
    return torch.from_numpy(a).to(device=device)


def _surf_slot(cid: int) -> int:
    return {1: 1, 2: 2, 3: 3}.get(int(cid), 4)


@dataclass
class L01Scene:
    device: torch.device
    tensors: dict[str, torch.Tensor]
    scalars: dict[str, int | float]
    spawn_pos: torch.Tensor
    spawn_vel: torch.Tensor
    spawn_sec: torch.Tensor
    spawn_bt: torch.Tensor
    path: ReferencePath
    conformal: bool
    raw_tri_count: int
    conformal_tri_count: int
    n_rails: int
    n_edges: int
    static_bytes: int

    def to_c_dict(self) -> dict:
        d = dict(self.tensors)
        d.update(self.scalars)
        return d


def _extract_geo_arrays(tracker: GameTracker, geo):
    """Consume LevelGeometry.conformal_arrays(dtype=np.float32) if present, else fallback to raw LevelGeometry."""
    lvl = tracker.level
    if hasattr(geo, "conformal_arrays"):
        ca = geo.conformal_arrays(dtype=np.float32)
        tri_A = ca["tris_A"]
        tri_B = ca["tris_B"]
        tri_C = ca["tris_C"]
        tri_N = ca["tris_N"]
        tri_owner = ca["tris_owner"].astype(np.int32, copy=False)
        tri_is_rail = ca["tris_is_rail"].astype(np.uint8, copy=False)
        tri_g_ox, tri_g_oz = float(ca["tris_grid_origin"][0]), float(ca["tris_grid_origin"][1])
        tri_g_cell = float(ca["tris_grid_cell"])
        tri_g_nx, tri_g_nz = int(ca["tris_grid_shape"][0]), int(ca["tris_grid_shape"][1])
        tri_g_start = ca["tris_grid_start"].astype(np.int32, copy=False)
        tri_g_items = ca["tris_grid_items"].astype(np.int32, copy=False)

        rail_A = ca["rails_A"]
        rail_B = ca["rails_B"]
        rail_C = ca["rails_C"]
        rail_owner = ca["rails_owner"].astype(np.int32, copy=False)
        if ca.get("rails_grid_start") is not None:
            rail_g_ox, rail_g_oz = float(ca["rails_grid_origin"][0]), float(ca["rails_grid_origin"][1])
            rail_g_cell = float(ca["rails_grid_cell"])
            rail_g_nx, rail_g_nz = int(ca["rails_grid_shape"][0]), int(ca["rails_grid_shape"][1])
            rail_g_start = ca["rails_grid_start"].astype(np.int32, copy=False)
            rail_g_items = ca["rails_grid_items"].astype(np.int32, copy=False)
        else:
            rail_g_ox = rail_g_oz = 0.0
            rail_g_cell = 4.0
            rail_g_nx = rail_g_nz = 1
            rail_g_start = np.zeros(2, np.int32)
            rail_g_items = np.zeros(0, np.int32)

        edge_S0 = ca["edges_S0"]
        edge_S1 = ca["edges_S1"]
        if ca.get("edges_grid_start") is not None:
            edge_g_ox, edge_g_oz = float(ca["edges_grid_origin"][0]), float(ca["edges_grid_origin"][1])
            edge_g_cell = float(ca["edges_grid_cell"])
            edge_g_nx, edge_g_nz = int(ca["edges_grid_shape"][0]), int(ca["edges_grid_shape"][1])
            edge_g_start = ca["edges_grid_start"].astype(np.int32, copy=False)
            edge_g_items = ca["edges_grid_items"].astype(np.int32, copy=False)
        else:
            edge_g_ox = edge_g_oz = 0.0
            edge_g_cell = 4.0
            edge_g_nx = edge_g_nz = 1
            edge_g_start = np.zeros(2, np.int32)
            edge_g_items = np.zeros(0, np.int32)

        conformal = bool(ca.get("conformal", True))
        raw_cnt = int(ca.get("raw_tri_count", len(tri_A)))
        conf_cnt = int(ca.get("conformal_tri_count", len(tri_A)))
    else:
        ts = geo.tris
        tri_A = ts.A.astype(np.float32)
        tri_B = ts.B.astype(np.float32)
        tri_C = ts.C.astype(np.float32)
        tri_N = ts.N.astype(np.float32)
        tri_owner = ts.owner.astype(np.int32)
        tri_is_rail = np.array([1 if lvl.in_group(int(ck), G_RAILS) else 0 for ck in tri_owner], dtype=np.uint8)
        tg = ts.grid
        if tg is not None:
            tri_g_ox, tri_g_oz = float(tg.origin[0]), float(tg.origin[1])
            tri_g_cell = float(tg.cell)
            tri_g_nx, tri_g_nz = int(tg.shape[0]), int(tg.shape[1])
            tri_g_start = tg._start64().astype(np.int32)
            tri_g_items = tg._items64().astype(np.int32)
        else:
            tri_g_ox = tri_g_oz = 0.0
            tri_g_cell = 4.0
            tri_g_nx = tri_g_nz = 1
            tri_g_start = np.zeros(2, np.int32)
            tri_g_items = np.zeros(0, np.int32)

        rs = geo.rails
        rail_A = rs.A.astype(np.float32)
        rail_B = rs.B.astype(np.float32)
        rail_C = rs.C.astype(np.float32)
        rail_owner = rs.owner.astype(np.int32)
        rg = rs.grid
        if rg is not None:
            rail_g_ox, rail_g_oz = float(rg.origin[0]), float(rg.origin[1])
            rail_g_cell = float(rg.cell)
            rail_g_nx, rail_g_nz = int(rg.shape[0]), int(rg.shape[1])
            rail_g_start = rg._start64().astype(np.int32)
            rail_g_items = rg._items64().astype(np.int32)
        else:
            rail_g_ox = rail_g_oz = 0.0
            rail_g_cell = 4.0
            rail_g_nx = rail_g_nz = 1
            rail_g_start = np.zeros(2, np.int32)
            rail_g_items = np.zeros(0, np.int32)

        es = geo.edges
        edge_S0 = es.S0.astype(np.float32)
        edge_S1 = es.S1.astype(np.float32)
        eg = es.grid
        if eg is not None:
            edge_g_ox, edge_g_oz = float(eg.origin[0]), float(eg.origin[1])
            edge_g_cell = float(eg.cell)
            edge_g_nx, edge_g_nz = int(eg.shape[0]), int(eg.shape[1])
            edge_g_start = eg._start64().astype(np.int32)
            edge_g_items = eg._items64().astype(np.int32)
        else:
            edge_g_ox = edge_g_oz = 0.0
            edge_g_cell = 4.0
            edge_g_nx = edge_g_nz = 1
            edge_g_start = np.zeros(2, np.int32)
            edge_g_items = np.zeros(0, np.int32)

        conformal = False
        raw_cnt = len(tri_A)
        conf_cnt = len(tri_A)

    # Map owner CKID -> surface slot (1=stone, 2=wood, 3=metal, 4=other)
    unique_owners = np.unique(tri_owner)
    surf_lut = {int(ck): _surf_slot(lvl.contact_id(int(ck))) for ck in unique_owners}
    tri_surf = np.array([surf_lut[int(ck)] for ck in tri_owner], dtype=np.uint8)

    return {
        "tri_A": tri_A, "tri_B": tri_B, "tri_C": tri_C, "tri_N": tri_N,
        "tri_owner": tri_owner, "tri_surf": tri_surf, "tri_is_rail": tri_is_rail,
        "tri_g_ox": tri_g_ox, "tri_g_oz": tri_g_oz, "tri_g_inv_cell": 1.0 / tri_g_cell,
        "tri_g_nx": tri_g_nx, "tri_g_nz": tri_g_nz,
        "tri_g_start": tri_g_start, "tri_g_items": tri_g_items,
        "rail_A": rail_A, "rail_B": rail_B, "rail_C": rail_C, "rail_owner": rail_owner,
        "rail_g_ox": rail_g_ox, "rail_g_oz": rail_g_oz, "rail_g_inv_cell": 1.0 / rail_g_cell,
        "rail_g_nx": rail_g_nx, "rail_g_nz": rail_g_nz,
        "rail_g_start": rail_g_start, "rail_g_items": rail_g_items,
        "edge_S0": edge_S0, "edge_S1": edge_S1,
        "edge_g_ox": edge_g_ox, "edge_g_oz": edge_g_oz, "edge_g_inv_cell": 1.0 / edge_g_cell,
        "edge_g_nx": edge_g_nx, "edge_g_nz": edge_g_nz,
        "edge_g_start": edge_g_start, "edge_g_items": edge_g_items,
        "conformal": conformal, "raw_tri_count": raw_cnt, "conformal_tri_count": conf_cnt,
    }


def load_scene_from_tracker(
    tracker: GameTracker,
    *,
    path: ReferencePath | None = None,
    path_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cuda",
    cam_quarter: int = 2,
) -> L01Scene:
    """Build an L01Scene on GPU from an initialized GameTracker."""
    dev = torch.device(device)
    rt = find_runtime_dir()
    if cache_dir is None and rt.is_dir():
        cache_dir = rt

    geom_cdir = (Path(cache_dir) / "geom-cache") if cache_dir else None
    fr_cdir = (Path(cache_dir) / "fastreach") if cache_dir else None
    geo = level_geometry(tracker, cache_dir=geom_cdir)
    g = _extract_geo_arrays(tracker, geo)

    fr, _ = fields_for(tracker, cache_dir=fr_cdir)
    if path is None:
        if path_dir is None:
            r10_ref = REPO_ROOT / "models" / "L01-r10-u662949" / "refpaths"
            path_dir = r10_ref if (r10_ref / f"L{tracker.level_no:02d}.npz").is_file() else (REPO_ROOT / "benchmarks" / "refpaths")
        path = load_tas_path(tracker.level_no, tracker, root=str(path_dir), strict=False)
        if path is None:
            path = ReferencePath.from_tracker(tracker)

    # Air tables (3 ball types x 397)
    s1_all = np.zeros((3, 397), dtype=np.float32)
    s2_all = np.zeros((3, 397), dtype=np.float32)
    for bt in (0, 1, 2):
        s1, s2 = FR.air_tables(BALLS[bt], FR.N_PSI)
        s1_all[bt] = s1.astype(np.float32)
        s2_all[bt] = s2.astype(np.float32)

    # Reference path sector bounds
    sec_lo = np.zeros(4, dtype=np.float32)
    sec_hi = np.full(4, float(path.length), dtype=np.float32)
    for k in range(4):
        sr = path.sector_range.get(k + 1)
        if sr is not None:
            sec_lo[k], sec_hi[k] = float(sr[0]), float(sr[1])

    # Depth boxes (DeathTestCubes with horizontal extent >= 20, else fr.boxes)
    dboxes = np.asarray(fr.boxes, dtype=np.float32).reshape(-1, 6)
    if len(dboxes) == 0:
        dboxes = np.zeros((0, 6), dtype=np.float32)

    # Checkpoints (3)
    cp_list = []
    for r in range(min(3, tracker.arrays.rows("Checkpoints"))):
        m = tracker.arrays.get("Checkpoints", r, 0)
        if m is not None:
            cp_list.append(np.asarray(m[3, :3], dtype=np.float32))
    while len(cp_list) < 3:
        cp_list.append(np.array([1e6, 1e6, 1e6], dtype=np.float32))
    cp_pos = np.stack(cp_list).astype(np.float32)

    # Spawn position (ResetPoints[0] or path.P[0])
    rp0 = tracker.arrays.get("ResetPoints", 0, 0) if tracker.arrays.rows("ResetPoints") > 0 else None
    if rp0 is not None:
        sp0 = np.asarray(rp0[3, :3], dtype=np.float32)
    else:
        sp0 = np.asarray(path.P[0], dtype=np.float32)

    # Pickups & mechanism placements from benchmarks/placements/L01.json (fallback to synthetic empty)
    placements_raw = load_placements(tracker.level_no)
    pk_pos = np.zeros((15, 3), dtype=np.float32)
    pk_sec = np.zeros(15, dtype=np.int32)
    pk_life = np.zeros(15, dtype=np.uint8)
    n_pk = min(15, len(placements_raw))
    for i in range(n_pk):
        _, kind, sec, p = placements_raw[i]
        pk_pos[i] = p
        pk_sec[i] = int(sec)
        pk_life[i] = 1 if kind == "life" else 0

    # Dynamic boxes (6 P_Box + 1 P_Modul_34) & prop balls (19 P_Ball_*)
    box_pos = np.zeros((7, 3), dtype=np.float32)
    box_half = np.full((7, 3), 2.5, dtype=np.float32)
    box_mass = np.full(7, 4.0, dtype=np.float32)
    box_sec = np.zeros(7, dtype=np.int32)
    prop_pos = np.zeros((19, 3), dtype=np.float32)
    prop_sec = np.zeros(19, dtype=np.int32)
    prop_type = np.zeros(19, dtype=np.uint8)

    pfile = REPO_ROOT / "benchmarks" / "placements" / f"L{tracker.level_no:02d}.json"
    if pfile.is_file():
        doc = json.loads(pfile.read_text(encoding="utf-8"))
        bi = 0
        pi = 0
        for it in doc.get("items", []):
            if it.get("type") == "P_Box" and bi < 6:
                box_pos[bi] = it["position"]
                box_sec[bi] = int(it["sector"])
                box_mass[bi] = 4.0
                bi += 1
            elif it.get("kind") == "ball" and pi < 19:
                prop_pos[pi] = it["position"]
                prop_sec[pi] = int(it["sector"])
                t_str = it.get("type", "")
                prop_type[pi] = 1 if "Paper" in t_str else (2 if "Stone" in t_str else 0)
                pi += 1
        # Slot 6: P_Modul_34 heavy stone-only block in S2
        if tracker.level_no == 1:
            box_pos[6] = _L01_MODUL34_POS
            box_sec[6] = 2
            box_mass[6] = 25.0

    trafo_pos = np.array([t[0] for t in _L01_TRAFOS], dtype=np.float32) if tracker.level_no == 1 else np.zeros((0, 3), dtype=np.float32)
    trafo_target = np.array([t[1] for t in _L01_TRAFOS], dtype=np.int32) if tracker.level_no == 1 else np.zeros(0, dtype=np.int32)
    pusher_pos = np.array(_L01_PUSHERS, dtype=np.float32)

    airship = tracker.level.physical_position("PE_Balloon_Platform")
    if airship is None:
        airship = np.asarray(path.P[-1], dtype=np.float64)

    yaw = (int(cam_quarter) % 4) * (math.pi * 0.5)
    cam_cos = float(round(math.cos(yaw)))
    cam_sin = float(round(math.sin(yaw)))

    t_ms = np.asarray(path.t_ms, dtype=np.float32) if path.t_ms is not None else np.zeros(len(path.P), dtype=np.float32)
    uzones = np.asarray(fr.uzones, dtype=np.float32).reshape(-1, 6)

    tensors = {
        "tri_A": _to_gpu(g["tri_A"], np.float32, dev),
        "tri_B": _to_gpu(g["tri_B"], np.float32, dev),
        "tri_C": _to_gpu(g["tri_C"], np.float32, dev),
        "tri_N": _to_gpu(g["tri_N"], np.float32, dev),
        "tri_owner": _to_gpu(g["tri_owner"], np.int32, dev),
        "tri_surf": _to_gpu(g["tri_surf"], np.uint8, dev),
        "tri_is_rail": _to_gpu(g["tri_is_rail"], np.uint8, dev),
        "tri_g_start": _to_gpu(g["tri_g_start"], np.int32, dev),
        "tri_g_items": _to_gpu(g["tri_g_items"], np.int32, dev),

        "rail_A": _to_gpu(g["rail_A"], np.float32, dev),
        "rail_B": _to_gpu(g["rail_B"], np.float32, dev),
        "rail_C": _to_gpu(g["rail_C"], np.float32, dev),
        "rail_owner": _to_gpu(g["rail_owner"], np.int32, dev),
        "rail_g_start": _to_gpu(g["rail_g_start"], np.int32, dev),
        "rail_g_items": _to_gpu(g["rail_g_items"], np.int32, dev),

        "edge_S0": _to_gpu(g["edge_S0"], np.float32, dev),
        "edge_S1": _to_gpu(g["edge_S1"], np.float32, dev),
        "edge_g_start": _to_gpu(g["edge_g_start"], np.int32, dev),
        "edge_g_items": _to_gpu(g["edge_g_items"], np.int32, dev),

        "fr_tiles": _to_gpu(fr.tiles, np.int32, dev),
        "fr_Hh": _to_gpu(fr.Hh, np.float32, dev),
        "fr_P1": _to_gpu(fr.P1, np.float32, dev),
        "fr_P2": _to_gpu(fr.P2, np.float32, dev),
        "fr_Pd": _to_gpu(fr.Pd, np.float32, dev),
        "fr_Poff": _to_gpu(fr.Poff, np.int32, dev),
        "fr_Pdim": _to_gpu(fr.Pdim, np.int32, dev),
        "fr_Rr": _to_gpu(fr.Rr, np.float32, dev),
        "fr_Rl": _to_gpu(fr.Rl, np.float32, dev),
        "fr_Rn": _to_gpu(fr.Rn, np.int8, dev),
        "fr_Rf": _to_gpu(fr.Rf, np.uint8, dev),
        "fr_bidx": _to_gpu(fr.bidx, np.int32, dev),
        "fr_bricks": _to_gpu(fr.bricks, np.int16, dev),
        "fr_seg": _to_gpu(fr.seg, np.float32, dev),
        "fr_rstart": _to_gpu(fr.rstart, np.int32, dev),
        "fr_ritems": _to_gpu(fr.ritems, np.int32, dev),
        "fr_uzones": _to_gpu(uzones, np.float32, dev),
        "fr_S1": _to_gpu(s1_all, np.float32, dev),
        "fr_S2": _to_gpu(s2_all, np.float32, dev),

        "path_P": _to_gpu(path.P, np.float32, dev),
        "path_seg": _to_gpu(path.seg, np.float32, dev),
        "path_tan": _to_gpu(path._tan, np.float32, dev),
        "path_seg_len": _to_gpu(path.seg_len, np.float32, dev),
        "path_L2": _to_gpu(path.L2, np.float32, dev),
        "path_cum": _to_gpu(path.cum, np.float32, dev),
        "path_t_ms": _to_gpu(t_ms, np.float32, dev),
        "path_sec_lo": _to_gpu(sec_lo, np.float32, dev),
        "path_sec_hi": _to_gpu(sec_hi, np.float32, dev),

        "depth_boxes": _to_gpu(dboxes, np.float32, dev),
        "cp_pos": _to_gpu(cp_pos, np.float32, dev),
        "trafo_pos": _to_gpu(trafo_pos, np.float32, dev),
        "trafo_target": _to_gpu(trafo_target, np.int32, dev),
        "pickup_pos": _to_gpu(pk_pos, np.float32, dev),
        "pickup_sec": _to_gpu(pk_sec, np.int32, dev),
        "pickup_is_life": _to_gpu(pk_life, np.uint8, dev),

        "init_box_pos": _to_gpu(box_pos, np.float32, dev),
        "init_box_half": _to_gpu(box_half, np.float32, dev),
        "init_box_mass": _to_gpu(box_mass, np.float32, dev),
        "init_box_sec": _to_gpu(box_sec, np.int32, dev),
        "init_prop_pos": _to_gpu(prop_pos, np.float32, dev),
        "init_prop_sec": _to_gpu(prop_sec, np.int32, dev),
        "init_prop_type": _to_gpu(prop_type, np.uint8, dev),
        "pusher_pos": _to_gpu(pusher_pos, np.float32, dev),
    }

    scalars: dict[str, int | float] = {
        "tri_g_ox": g["tri_g_ox"], "tri_g_oz": g["tri_g_oz"], "tri_g_inv_cell": g["tri_g_inv_cell"],
        "tri_g_nx": g["tri_g_nx"], "tri_g_nz": g["tri_g_nz"], "n_tris": len(g["tri_A"]),
        "rail_g_ox": g["rail_g_ox"], "rail_g_oz": g["rail_g_oz"], "rail_g_inv_cell": g["rail_g_inv_cell"],
        "rail_g_nx": g["rail_g_nx"], "rail_g_nz": g["rail_g_nz"], "n_rails": len(g["rail_A"]),
        "edge_g_ox": g["edge_g_ox"], "edge_g_oz": g["edge_g_oz"], "edge_g_inv_cell": g["edge_g_inv_cell"],
        "edge_g_nx": g["edge_g_nx"], "edge_g_nz": g["edge_g_nz"], "n_edges": len(g["edge_S0"]),

        "fr_n_plev": int(len(fr.Pdim)),
        "fr_ntx": int(fr.tiles.shape[0]), "fr_ntz": int(fr.tiles.shape[1]),
        "fr_nbx": int(fr.bidx.shape[0]), "fr_nby": int(fr.bidx.shape[1]), "fr_nbz": int(fr.bidx.shape[2]),
        "fr_n_seg": int(len(fr.seg)), "fr_n_uz": int(len(uzones)),
        "fr_ox": float(fr.ox), "fr_oz": float(fr.oz),
        "fr_sx0": float(fr.sx0), "fr_sy0": float(fr.sy0), "fr_sz0": float(fr.sz0),
        "fr_void_y": float(fr.void_y),

        "path_n_pts": int(len(path.P)), "path_length": float(path.length),
        "n_depth": int(len(dboxes)),
        "n_trafo": int(len(trafo_pos)),
        "n_pickups": int(n_pk),
        "balloon_init_x": float(airship[0]),
        "balloon_init_y": float(airship[1]),
        "balloon_init_z": float(airship[2]),
        "cam_cos": cam_cos, "cam_sin": cam_sin,
    }

    static_bytes = sum(int(t.numel() * t.element_size()) for t in tensors.values())

    spawn_pos = torch.tensor([sp0.tolist()], dtype=torch.float32, device=dev)
    spawn_vel = torch.zeros((1, 3), dtype=torch.float32, device=dev)
    spawn_sec = torch.tensor([1], dtype=torch.int32, device=dev)
    spawn_bt = torch.tensor([0], dtype=torch.int32, device=dev)

    return L01Scene(
        device=dev, tensors=tensors, scalars=scalars,
        spawn_pos=spawn_pos, spawn_vel=spawn_vel, spawn_sec=spawn_sec, spawn_bt=spawn_bt,
        path=path,
        conformal=g["conformal"],
        raw_tri_count=g["raw_tri_count"],
        conformal_tri_count=g["conformal_tri_count"],
        n_rails=len(g["rail_A"]),
        n_edges=len(g["edge_S0"]),
        static_bytes=static_bytes,
    )


def load_l01_scene(
    record_dir: str | Path | None = None,
    *,
    path_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    device: str | torch.device = "cuda",
) -> L01Scene:
    """Load the full L01 scene from a TAS dataset record (containing level.msg + raw.npz)."""
    rt = find_runtime_dir()
    rdir = Path(record_dir) if record_dir is not None else find_l01_record_dir(rt)
    if rdir is None or not (rdir / "level.msg").is_file():
        raise FileNotFoundError(
            "L01 level.msg not found; pass record_dir or set BALLRAIN_RUNTIME to runtime directory"
        )
    rep = OfflineReplay(rdir, level=1)
    # Ingest start + incremental level messages up to completion so all L01 mechanisms/sectors are present
    for i, o, tr in rep:
        pass
    return load_scene_from_tracker(rep.tracker, path_dir=path_dir, cache_dir=cache_dir or rt, device=device)
