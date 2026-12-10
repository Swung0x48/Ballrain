"""Observation features, computed entirely in Python from the raw state (docs/observations.md).

FeatureExtractor(config).compute(tracker) -> (vector float32, info dict). The layout (name, size)
of the vector is fixed by the config and returned by layout(); every block is documented in
docs/observations.md. FEATURE_VERSION changes whenever the meaning of an existing entry changes.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import asdict, dataclass, field

import numpy as np

from . import geometry as G
from .path import PathFollower, ReferencePath, RouteError, is_synthetic_level, load_tas_path
from .state import G_RAILS, G_STOPPER, GameTracker

FEATURE_VERSION = "f6"  # f6: optional look-ahead block (far_waypoints, ref_speed_at; off by default = the f5 layout)
REACH_FEATURE_VERSION = "f7"  # f7 = f6 + the fastreach "reach" block at the end (FeatureConfig.reach; ballrain.reach_features)
# f8 = f7 + the contact / rail blocks after the reach block (FeatureConfig(version="f8"), FeatureConfig.contacts): no new
# config field, so f6 / f7 configurations serialize exactly as before; the label pins the block definition (CONTACT_*
# below): any change to the blocks' meaning takes a new label
CONTACT_FEATURE_VERSION = "f8"
PICKUP_SLOTS = 2  # FeatureConfig.pickups: nearest score / life balls still present in the sector
# f5: edge fan referenced to the floor under the ball when airborne / in side contact
# f4: TAS reference line + continuity projection, arc waypoints, slope-robust edge fan
# f3: transforming from the ball (un)physicalize events; HS block (followers, pause)

GEOM_EPS = 0.05  # state-spec.md 3.5: geometric contact threshold on the gap
NO_CONTACT_GAP = 2.0  # value used for "no mindist"
SUPPORT_GAP = 1.0  # a floor-facing mindist within this gap is the ball's support (edge-fan reference)
SURFACE_SLOTS = ("none", "stone", "wood", "metal", "other")
_SURFACE_IDX = {s: i for i, s in enumerate(SURFACE_SLOTS)}
_EMPTY_TRIS = G.TriangleSet(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int64), grid_cell=None)
_EMPTY_RAIL_QUERY = (np.zeros(0, np.int64), np.zeros((0, 3), np.float64), np.zeros(0, np.float64))
_MESHES_BY_CK: dict = {}  # (id(LevelData), version) -> (LevelData, {ckid: [Mesh, ...]})


def _meshes_map(lvl) -> dict:
    vk = (id(lvl), lvl.version)
    hit = _MESHES_BY_CK.get(vk)
    if hit is not None and hit[0] is lvl:
        return hit[1]
    mp: dict = {}
    for (c, _), m in lvl.meshes.items():
        mp.setdefault(c, []).append(m)
    if len(_MESHES_BY_CK) > 16:
        _MESHES_BY_CK.clear()
    _MESHES_BY_CK[vk] = (lvl, mp)
    return mp


def _fan_edges_nb(y, h_ref, steps, fan_max, is_step, thresh):
    n_dirs = y.shape[0]
    n_steps = y.shape[1]
    out = np.empty(n_dirs, np.float64)
    for d in range(n_dirs):
        found = fan_max
        if is_step:
            prev = h_ref
            for s in range(n_steps):
                v = y[d, s]
                if v != v or (prev - v) > thresh:
                    found = steps[s]
                    break
                prev = v
        else:
            lim = h_ref - thresh
            for s in range(n_steps):
                v = y[d, s]
                if v != v or v < lim:
                    found = steps[s]
                    break
        out[d] = found
    return out


def _height_grid_fill_nb(y, bottom, h_clip, out_h, out_hit):
    neg = -h_clip
    for i in range(y.shape[0]):
        v = y[i]
        if v == v:
            d = v - bottom
            if d < neg:
                d = neg
            elif d > h_clip:
                d = h_clip
            out_h[i] = d / h_clip
            out_hit[i] = 1.0
        else:
            out_h[i] = -1.0
            out_hit[i] = 0.0


def _finalize_vec_nb(buf, clip_val):
    n = buf.shape[0]
    out = np.empty(n, np.float32)
    c32 = np.float32(clip_val)
    nc32 = np.float32(-clip_val)
    z32 = np.float32(0.0)
    for i in range(n):
        v = np.float32(buf[i])
        if v != v:
            out[i] = z32
        elif v > c32:
            out[i] = c32
        elif v < nc32:
            out[i] = nc32
        else:
            out[i] = v
    return out


def _fill_rays_world_nb(P, n_hg, hg_off, px, py_hg, pz, n_fan, fan_off, bx, py_fan, bz, add_center, py_c):
    for i in range(n_hg):
        P[i, 0] = px + hg_off[i, 0]
        P[i, 1] = py_hg
        P[i, 2] = pz + hg_off[i, 2]
    off = n_hg
    for i in range(n_fan):
        P[off + i, 0] = bx + fan_off[i, 0]
        P[off + i, 1] = py_fan
        P[off + i, 2] = bz + fan_off[i, 2]
    if add_center:
        P[off + n_fan, 0] = px
        P[off + n_fan, 1] = py_c
        P[off + n_fan, 2] = pz


def _pts_to_frame_nb(pts, px, py, pz, r0, r2, f0, f2, scale, out):
    for i in range(pts.shape[0]):
        dx = pts[i, 0] - px
        dy = pts[i, 1] - py
        dz = pts[i, 2] - pz
        o = 3 * i
        out[o] = (dx * r0 + dz * r2) / scale
        out[o + 1] = dy / scale
        out[o + 2] = (dx * f0 + dz * f2) / scale


def _mind_min_and_support_nb(gaps, ny, up_walkable):
    """(argmin gap, argmin gap among ny >= up_walkable or -1); ties keep first index like np.argmin."""
    n = gaps.shape[0]
    best_k = 0
    best_g = float(gaps[0])
    sup_j = -1
    sup_g = 0.0
    if ny[0] >= up_walkable:
        sup_j = 0
        sup_g = best_g
    for i in range(1, n):
        g = float(gaps[i])
        if g < best_g:
            best_g = g
            best_k = i
        if ny[i] >= up_walkable:
            if sup_j < 0 or g < sup_g:
                sup_j = i
                sup_g = g
    return best_k, best_g, sup_j, sup_g


if G.HAVE_NUMBA:
    import numba as _numba
    _fan_edges_nb = _numba.njit(cache=True, nogil=True)(_fan_edges_nb)
    _height_grid_fill_nb = _numba.njit(cache=True, nogil=True)(_height_grid_fill_nb)
    _finalize_vec_nb = _numba.njit(cache=True, nogil=True)(_finalize_vec_nb)
    _fill_rays_world_nb = _numba.njit(cache=True, nogil=True)(_fill_rays_world_nb)
    _pts_to_frame_nb = _numba.njit(cache=True, nogil=True)(_pts_to_frame_nb)
    _mind_min_and_support_nb = _numba.njit(cache=True, nogil=True)(_mind_min_and_support_nb)
# f8 contact block (docs/observations.md, f8). MIND entries come one per ledge / triangle pair: a single rail touch is
# 5-15 entries (the tube's facets around the contact, shared edges twice), so entries are first merged into contacts:
# same partner and normals within CONTACT_MERGE_COS (~32 degrees; a double rail's two tubes are one entity, with
# normals ~90 degrees apart). Up to 4 contacts within NO_CONTACT_GAP per frame cover 99.9% of the L1 / L2 TAS frames.
# The 4 slots are directions (contact_sector): right of the route, below, left, other; each holds its nearest contact.
CONTACT_SLOTS = 4
CONTACT_SLOT_FIELDS = ("present", "proximity", "n_x", "n_y", "n_z", "n_lat", "rail", "moving")
CONTACT_MERGE_COS = 0.85
CONTACT_GAP_BUCKET = 0.05  # contact order: gap bucket of this width, then partner id (merge_contacts)
CONTACT_SIDE_LAT = 0.4  # a normal with more than this along the route's right axis is a side contact (contact_sector)
CONTACT_TOUCH_GAP = 0.1  # touching for the aggregates (touching entries are 0.01-0.04; the next facets 0.05+)
CONTACT_AGG_FIELDS = ("support_n_x", "support_n_y", "support_n_z", "n_touch", "n_rail_touch")
RAIL_SIDE_FIELDS = ("present", "proximity", "off_x", "off_y", "off_z", "off_lat")
# FeatureConfig.pressure: the PRESSURE_SLOTS friction contacts with the largest pressure (FRCP), each (present, squashed
# pressure, contact normal in the directional frame (3, oriented towards the ball centre), normal along the route's
# right axis, partner is a rail); aggregate (squashed total pressure, support-force direction x squashed magnitude (3),
# friction contacts / 4). A contact without an engine normal (lt_valid 0) only counts in the total and the contact count
PRESSURE_SLOTS = 2
PRESSURE_SLOT_FIELDS = ("present", "pressure", "n_x", "n_y", "n_z", "n_lat", "rail")
PRESSURE_AGG_FIELDS = ("total", "force_x", "force_y", "force_z", "n_contacts")


@dataclass
class FeatureConfig:
    version: str = FEATURE_VERSION
    camera: str = "orient_ref"  # frame for directional features: "orient_ref" | "orient" | "world"
    pos_scale: float = 50.0  # positions are divided by this
    vel_scale: float = 20.0
    angvel_scale: float = 20.0
    absolute_position: bool = False  # include the ball's world position (level-specific policies)
    height_grid: int = 7  # G x G vertical rays around the ball (0 = off)
    height_spacing: float = 1.0
    height_clip: float = 5.0
    height_up: float = 3.0  # rays start this far above the ball centre
    fan_dirs: int = 8  # edge distance per direction (ray fan, 0 = off)
    fan_step: float = 0.25
    fan_max: float = 8.0
    fan_rule: str = "step"  # "step" (f4): drop between consecutive samples | "contact" (f3): below the contact
    fan_step_drop: float = 0.75  # "step": a sample lower than the previous one (the contact for the first) by more
    #                              than this (per fan_step; 0.75 per 0.25 = a 72 degree descent) is the edge
    fan_drop: float = 1.0  # "contact": a sample lower than the contact height by this is "off the road"
    fan_up: float = 1.0  # fan rays start this far above the ball centre
    mesh_edge: bool = True  # distance from the contact point to the walkable boundary (mesh method)
    rail_radius: float = 6.0
    path_source: str = "tas"  # "tas" (TAS line; the polyline only for levels without an asset) | "checkpoints"
    path_dir: str | None = None  # directory of the L<nn>.npz assets, repo-relative (default benchmarks/refpaths)
    path_sha256: str | None = None  # sha256 the level's asset must have (set by the learner; None = unchecked)
    branch_dir: str | None = None  # legacy checkpoint marker only; never opened
    path_lateral_scale: float = 10.0  # path_lateral = distance to the line / this
    path_back: float = 10.0  # projection window behind the previous arc length
    path_ahead: float = 30.0  # ... and ahead of it
    path_margin: float = 20.0  # the window may leave the current sector's arc range by this much
    path_reacquire: float = 5.0  # switch to the sector-wide nearest point when it is closer by more than this
    waypoints: int = 3
    waypoint_spacing: float = 5.0  # waypoint j (1..waypoints) is the line point j * spacing units of arc ahead
    # f6 look-ahead (appended at the end of the vector, so a policy can be extended with zero weights):
    # far_waypoints: line points this many units of arc ahead, relative to the ball (frame of the directional features);
    # ref_speed_at: the reference trajectory's speed along the line at arc s + offset (units / s / vel_scale; 0 without
    # reference times, e.g. the checkpoint polyline)
    far_waypoints: tuple = ()
    ref_speed_at: tuple = ()
    bodies: int = 4
    body_radius: float = 60.0
    dynamic_geometry: bool = True  # include moving bodies in the height grid / fan
    counters: bool = True
    hs_block: bool = True  # small score balls following, pause, frames since the last checkpoint
    follower_sources: int = 4  # per-instance follower counts (largest first)
    checkpoint_frames_scale: float = 10000.0
    clip: float = 10.0  # final clip of every entry
    # f7: the fastreach block (ballrain.reach_features, 59 entries scaled to [-1, 1]) appended after every other entry,
    # so an f6 policy is extended with zero input weights; version becomes "f7". Needs numba (refused without)
    reach: bool = False
    # f7 pin: what defines the block's values (reach_features.reach_version(): fastreach BUILD_VERSION and
    # QUERY_VERSION, reach_features.BLOCK_VERSION). Filled with this code's version when reach is on and none is given
    # (the learner's config then pins it for every worker); a worker whose fastreach computes another version refuses
    # to build the extractor (as path_sha256 for the reference line). None without the block.
    reach_version: str | None = None
    def __post_init__(self):
        if self.reach:
            if self.version != CONTACT_FEATURE_VERSION:  # f8 keeps its label (contacts on top of the reach block)
                self.version = REACH_FEATURE_VERSION
            if self.reach_version is None:
                from .reach_features import reach_version
                self.reach_version = reach_version()
        else:
            self.reach_version = None
            if self.version == REACH_FEATURE_VERSION:  # an f7 label without the block: the f6 layout
                self.version = FEATURE_VERSION

    @property
    def contacts(self) -> bool:
        """f8: the contact / rail blocks (top-K merged contacts, aggregates, left / right rails) after every other
        entry. Set by the label: FeatureConfig(version="f8")."""
        return self.version == CONTACT_FEATURE_VERSION

    def __reduce_ex__(self, protocol):
        # an f8 configuration unpickles only where this code exists: a worker on older code (which would build the f7
        # layout from the same fields) fails on the learner's template instead of running with the wrong layout
        if self.contacts:
            fields = dict(vars(self))
            if self.score_counters:
                fields.pop("score_counters", None)  # preserve f8 pickle compatibility when score_counters is at default True
            return _restore_features_f8, (fields,)
        return super().__reduce_ex__(protocol)

    branch_sha256: str | None = None  # digest of the complete learner-distributed bundle
    # the pickup block, after every other entry (an f8 policy grows with zero input weights): the PICKUP_SLOTS nearest
    # score / life balls still present in the current sector (ballrain.pickups, tracker.pickups set by the env):
    # present, is_life, offset in the action frame / pickup_scale (3), distance / pickup_scale; then how many are left
    # in the sector / 5 and in the level / 15. Needs benchmarks/placements/L<nn>.json for the level.
    pickups: bool = False
    pickup_scale: float = 20.0
    # the spin blocks, after every other entry (a policy grows with zero input weights). The "angvel" entries are the
    # ball's angular velocity in its own body frame (IVP rot_speed + rot_speed_change), which turns with the ball, so they
    # give the spin rate but not its direction relative to the motion. Here it is rotated to the world by the ball's
    # quaternion q_next (geometry.quat_matrix, column-vector, x y z w): "spin" = that vector in the frame of the
    # directional features (world with camera "world", else the camera yaw frame) / angvel_scale; "spin_vel" = the same
    # vector split along the ball's own horizontal velocity (roll: + = rolling forward, - = backspin; side: about the
    # direction of travel; yaw: about the vertical) / angvel_scale, faded smoothly to 0 as the horizontal speed goes to 0
    # (weight h^2 / (h^2 + spin_vel_fade^2), where the direction of travel is undefined). Needs no reference line.
    spin: bool = False
    spin_vel_fade: float = 1.0
    # the orientation block, after the spin blocks (a policy grows with zero input weights): the ball's body x and y axes
    # (the first two columns of R(q_next)) in the directional features' frame, 6 entries in [-1, 1]. A continuous
    # rotation representation (unlike the quaternion, no q / -q sign flip). Matters for a ball whose collision shape is
    # not a sphere (the paper ball); a sphere's dynamics do not depend on it.
    orient: bool = False
    # the contact-pressure block, after the orientation block (a policy grows with zero input weights): the ball's
    # friction contacts as the physics engine keeps them (headless contact-pressure builds only; the feature refuses
    # observations without the FRCP section): per contact the normal force IVP holds on the point
    # (now_friction_pressure, FRCP) and the engine's contact normal (FRIC lt_normal), plus their sum as one support
    # force. Zero without a friction contact (airborne, impact frames). pressure_scale: the force that maps to 0.5
    # (p / (p + scale)); 38 = the wood ball's weight (mass 1.9 x gravity 20), measured: median 38.0 over the L1 TAS
    # contacts, 37.9 at rest on the start floor.
    pressure: bool = False
    pressure_scale: float = 38.0
    score_counters: bool = True  # lives, points, sr_s in c.counters; False drops them while keeping sector..depth_margin

    def to_dict(self):
        d = asdict(self)
        if self.branch_dir is None:
            del d["branch_dir"]  # preserve serialized configurations when off
        if self.branch_sha256 is None:
            del d["branch_sha256"]
        if not self.pickups:  # preserve serialized configurations when off
            del d["pickups"], d["pickup_scale"]
        if not self.spin:
            del d["spin"], d["spin_vel_fade"]
        if not self.orient:
            del d["orient"]
        if not self.pressure:
            del d["pressure"], d["pressure_scale"]
        if self.score_counters:
            del d["score_counters"]  # preserve serialized configurations at default True
        return d


def _restore_features_f8(fields: dict) -> FeatureConfig:
    return FeatureConfig(**fields)


# ------------------------------------------------------------------------------- geometry cache

GEOM_CACHE_VERSION = 2
_GEOM_MMAP_MIN_TRIS = 256


def conformal_disabled() -> bool:
    """Return True when BALLRAIN_NO_CONFORMAL is set to a truthy toggle (1/true/yes/on)."""
    val = os.environ.get("BALLRAIN_NO_CONFORMAL", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _geom_cache_key(tracker: GameTracker, *, conformal: bool | None = None) -> str:
    """Exact content key for LevelGeometry: hashes GEOM_CACHE_VERSION, walkable/weld/grid/conformal constants,
    and every static entity's owner CK ID, rail membership, and float64 meshes in builder order."""
    import hashlib
    import struct
    lvl = tracker.level
    h = hashlib.sha256()
    use_conf = (not conformal_disabled()) if conformal is None else bool(conformal)
    conf_flag = 1 if use_conf else 0
    h.update(f"geom-v{GEOM_CACHE_VERSION}|up={G.UP_WALKABLE!r}|weld={G.WELD!r}|cell={G.RAY_CELL!r}|conformal={conf_flag}|".encode())
    for ck in lvl.static_entities():
        is_rail = 1 if lvl.in_group(ck, G_RAILS) else 0
        meshes = lvl.meshes_of(ck)
        h.update(struct.pack("<qBI", int(ck), is_rail, len(meshes)))
        for m in meshes:
            v64 = np.ascontiguousarray(m.vertices, dtype="<f8")
            m64 = np.ascontiguousarray(m.matrix, dtype="<f8")
            f64 = np.ascontiguousarray(m.faces, dtype="<i8").reshape(-1, 3)
            h.update(struct.pack("<IIIII", v64.shape[0], v64.shape[1] if v64.ndim > 1 else 0,
                                 f64.shape[0], m64.shape[0], m64.shape[1] if m64.ndim > 1 else 0))
            h.update(m64.tobytes())
            h.update(v64.tobytes())
            h.update(f64.tobytes())
    return f"geom-v{GEOM_CACHE_VERSION}:{h.hexdigest()}"


class LevelGeometry:
    """Static collision triangles (stoppers excluded), walkable boundary edges, rail triangles."""

    def __init__(self, tracker: GameTracker, *, conformal: bool | None = None):
        use_conf = (not conformal_disabled()) if conformal is None else bool(conformal)
        lvl = tracker.level
        items, rail_items = [], []
        for ck in lvl.static_entities():
            for m in lvl.meshes_of(ck):
                V = G.ck_to_world(m.vertices, m.matrix)
                items.append((ck, V, m.faces))
                if lvl.in_group(ck, G_RAILS):
                    rail_items.append((ck, V, m.faces))
        raw_tris = G.TriangleSet.from_meshes(items, grid_cell=None)
        raw_count = len(raw_tris)
        rail_owners = sorted({int(ck) for ck, _, _ in rail_items})
        self._rail_owners = np.asarray(rail_owners, np.int64)
        self._raw_tri_count = raw_count

        if use_conf and raw_count > 0:
            from .conformal import conformal_merge_mesh
            is_rail = np.isin(raw_tris.owner, self._rail_owners) if len(self._rail_owners) else np.zeros(raw_count, bool)
            cm = conformal_merge_mesh(raw_tris, group_ids=is_rail)
            self.tris = G.TriangleSet(cm.A, cm.B, cm.C, cm.owner, grid_cell=G.RAY_CELL)
            r_mask = np.isin(cm.owner, self._rail_owners) if len(self._rail_owners) else np.zeros(len(cm.A), bool)
            self.rails = G.TriangleSet(cm.A[r_mask], cm.B[r_mask], cm.C[r_mask], cm.owner[r_mask])
            self.conformal = True
            self.conformal_stats = dict(cm.stats)
        else:
            self.tris = G.TriangleSet(raw_tris.A, raw_tris.B, raw_tris.C, raw_tris.owner, grid_cell=G.RAY_CELL)
            self.rails = G.TriangleSet.from_meshes(rail_items)
            self.conformal = False
            self.conformal_stats = {
                "in_tris": raw_count,
                "out_tris": raw_count,
                "reduction": 1.0,
                "patches": raw_count,
                "merged_patches": 0,
                "collapsed_vertices": 0,
                "fallback_patches": 0,
            }
        self.edges = G.BoundaryEdges(self.tris, owner_filter=lambda o: ~np.isin(o, rail_owners))
        self.key = lvl.static_key()
        self._mmap = None

    def conformal_arrays(self, dtype=np.float64) -> dict:
        """Export lightweight contiguous static arrays (triangles, Grid2D CSR, packed ray cache,
        rails, walkable BoundaryEdges, and conformal metadata) for native C++ and GPU consumers."""
        dt = np.dtype(dtype)
        if dt not in (np.dtype(np.float64), np.dtype(np.float32)):
            raise TypeError(f"conformal_arrays dtype must be float64 or float32, got {dtype!r}")

        def _f(arr):
            return np.ascontiguousarray(arr, dtype=dt)

        def _export_grid(pfx: str, g: G.Grid2D | None, out: dict) -> None:
            if g is None:
                out[f"{pfx}_grid_origin"] = np.zeros(2, dtype=dt)
                out[f"{pfx}_grid_cell"] = 4.0
                out[f"{pfx}_grid_shape"] = np.array([1, 1], dtype=np.int64)
                out[f"{pfx}_grid_start"] = np.zeros(2, dtype=np.int64)
                out[f"{pfx}_grid_items"] = np.zeros(0, dtype=np.int64)
            else:
                out[f"{pfx}_grid_origin"] = _f(g.origin)
                out[f"{pfx}_grid_cell"] = float(g.cell)
                out[f"{pfx}_grid_shape"] = np.array([int(g.shape[0]), int(g.shape[1])], dtype=np.int64)
                out[f"{pfx}_grid_start"] = np.ascontiguousarray(g._start64(), dtype=np.int64)
                out[f"{pfx}_grid_items"] = np.ascontiguousarray(g._items64(), dtype=np.int64)

        def _export_triset(pfx: str, ts: G.TriangleSet, out: dict, include_rcache: bool) -> None:
            out[f"{pfx}_A"] = _f(ts.A)
            out[f"{pfx}_B"] = _f(ts.B)
            out[f"{pfx}_C"] = _f(ts.C)
            out[f"{pfx}_N"] = _f(ts.N)
            out[f"{pfx}_lo"] = _f(ts.lo)
            out[f"{pfx}_hi"] = _f(ts.hi)
            out[f"{pfx}_owner"] = np.ascontiguousarray(ts.owner, dtype=np.int64)
            _export_grid(pfx, ts.grid, out)
            if include_rcache:
                if ts.grid is not None and len(ts):
                    rs, rit, R = ts._ray_cache()
                    out[f"{pfx}_rc_start"] = np.ascontiguousarray(rs, dtype=np.int64)
                    out[f"{pfx}_rc_items"] = np.ascontiguousarray(rit, dtype=np.int64)
                    out[f"{pfx}_rc_R"] = _f(R)
                else:
                    out[f"{pfx}_rc_start"] = np.zeros(2, dtype=np.int64)
                    out[f"{pfx}_rc_items"] = np.zeros(0, dtype=np.int64)
                    out[f"{pfx}_rc_R"] = np.zeros((0, 16), dtype=dt)

        out: dict = {}
        _export_triset("tris", self.tris, out, include_rcache=True)
        ro = getattr(self, "_rail_owners", None)
        if ro is None:
            ro = np.unique(self.rails.owner) if len(self.rails) else np.zeros(0, np.int64)
        out["tris_is_rail"] = np.ascontiguousarray(
            np.isin(self.tris.owner, ro) if len(ro) and len(self.tris) else np.zeros(len(self.tris), bool),
            dtype=bool,
        )
        _export_triset("rails", self.rails, out, include_rcache=False)
        out["edges_S0"] = _f(self.edges.S0)
        out["edges_S1"] = _f(self.edges.S1)
        _export_grid("edges", self.edges.grid, out)
        out["conformal"] = bool(getattr(self, "conformal", False))
        out["raw_tri_count"] = int(getattr(self, "_raw_tri_count", len(self.tris)))
        out["conformal_tri_count"] = int(len(self.tris))
        return out

    def close(self) -> None:
        """Drop references to any backing shared read-only mmap bundle."""
        mm = getattr(self, "_mmap", None)
        self._mmap = None
        if mm is not None:
            mm.close()

    def to_mmap_payload(self, precompute_rcache: bool = True) -> tuple[dict[str, np.ndarray], dict]:
        """Serialize static geometry arrays + grid/rcache metadata for read-only shared mmap caching."""
        arrays: dict[str, np.ndarray] = {}
        meta: dict = {
            "geom_version": GEOM_CACHE_VERSION,
            "conformal": bool(getattr(self, "conformal", False)),
            "raw_tri_count": int(getattr(self, "_raw_tri_count", len(self.tris))),
            "conformal_stats": dict(getattr(self, "conformal_stats", {})),
            "rail_owners": [int(x) for x in getattr(self, "_rail_owners", ())],
        }

        def _pack_triset(pfx: str, ts: G.TriangleSet, pack_rcache: bool) -> None:
            arrays[f"{pfx}_A"] = ts.A
            arrays[f"{pfx}_B"] = ts.B
            arrays[f"{pfx}_C"] = ts.C
            arrays[f"{pfx}_owner"] = ts.owner
            arrays[f"{pfx}_N"] = ts.N
            arrays[f"{pfx}_lo"] = ts.lo
            arrays[f"{pfx}_hi"] = ts.hi
            g = ts.grid
            if g is not None:
                s64 = g._start64()
                i64 = g._items64()
                meta[f"{pfx}_grid"] = {"cell": float(g.cell), "shape": [int(g.shape[0]), int(g.shape[1])]}
                arrays[f"{pfx}_g_origin"] = np.asarray(g.origin, np.float64)
                arrays[f"{pfx}_g_start"] = s64
                arrays[f"{pfx}_g_items"] = i64
                if pack_rcache:
                    rs, rit, R = ts._ray_cache()
                    arrays[f"{pfx}_rc_R"] = R
                    if rs is s64 and rit is i64:
                        meta[f"{pfx}_rcache"] = "grid"
                    else:
                        meta[f"{pfx}_rcache"] = "own"
                        arrays[f"{pfx}_rc_start"] = rs
                        arrays[f"{pfx}_rc_items"] = rit
                else:
                    meta[f"{pfx}_rcache"] = None
            else:
                meta[f"{pfx}_grid"] = None
                meta[f"{pfx}_rcache"] = None

        _pack_triset("tris", self.tris, precompute_rcache)
        _pack_triset("rails", self.rails, False)
        arrays["edges_S0"] = self.edges.S0
        arrays["edges_S1"] = self.edges.S1
        eg = self.edges.grid
        if eg is not None:
            meta["edges_grid"] = {"cell": float(eg.cell), "shape": [int(eg.shape[0]), int(eg.shape[1])]}
            arrays["edges_g_origin"] = np.asarray(eg.origin, np.float64)
            arrays["edges_g_start"] = eg._start64()
            arrays["edges_g_items"] = eg._items64()
        else:
            meta["edges_grid"] = None
        return arrays, meta

    @classmethod
    def _validate_mmap_bundle(cls, bundle) -> bool:
        """O(1) structural check on a mapped LevelGeometry bundle before exposing arrays to Numba."""
        meta = bundle.meta
        arrs = bundle.arrays
        if not isinstance(meta, dict):
            return False
        gv = meta.get("geom_version")
        if isinstance(gv, bool) or gv != GEOM_CACHE_VERSION:
            return False

        def _valid_grid(pfx: str, n_objs: int) -> tuple[bool, int]:
            gm = meta.get(f"{pfx}_grid")
            if gm is None:
                return n_objs == 0, 0
            if not isinstance(gm, dict):
                return False, 0
            cell = gm.get("cell")
            shape = gm.get("shape")
            if (isinstance(cell, bool) or not isinstance(cell, (int, float))
                    or not math.isfinite(cell) or cell <= 0.0
                    or not isinstance(shape, list) or len(shape) != 2
                    or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)):
                return False, 0
            ncells = shape[0] * shape[1]
            for req in (f"{pfx}_g_origin", f"{pfx}_g_start", f"{pfx}_g_items"):
                if req not in arrs:
                    return False, 0
            org, st, it = arrs[f"{pfx}_g_origin"], arrs[f"{pfx}_g_start"], arrs[f"{pfx}_g_items"]
            if (org.dtype != np.float64 or org.shape != (2,)
                    or st.dtype != np.int64 or st.shape != (ncells + 1,)
                    or it.dtype != np.int64 or it.ndim != 1
                    or int(st[0]) != 0 or int(st[-1]) != len(it)):
                return False, 0
            return True, ncells

        def _valid_triset(pfx: str) -> bool:
            for req in (f"{pfx}_A", f"{pfx}_B", f"{pfx}_C", f"{pfx}_owner", f"{pfx}_N", f"{pfx}_lo", f"{pfx}_hi"):
                if req not in arrs:
                    return False
            A = arrs[f"{pfx}_A"]
            if A.ndim != 2 or A.dtype != np.float64 or A.shape[1] != 3:
                return False
            n = int(A.shape[0])
            for fld in ("B", "C", "N", "lo", "hi"):
                a = arrs[f"{pfx}_{fld}"]
                if a.dtype != np.float64 or a.shape != (n, 3):
                    return False
            own = arrs[f"{pfx}_owner"]
            if own.dtype != np.int64 or own.shape != (n,):
                return False
            ok_g, ncells = _valid_grid(pfx, n)
            if not ok_g:
                return False
            rc_mode = meta.get(f"{pfx}_rcache")
            if rc_mode is None:
                return True
            if rc_mode not in ("grid", "own") or meta.get(f"{pfx}_grid") is None:
                return False
            if f"{pfx}_rc_R" not in arrs:
                return False
            R = arrs[f"{pfx}_rc_R"]
            if R.dtype != np.float64 or R.shape != (n, 16):
                return False
            if rc_mode == "own":
                if f"{pfx}_rc_start" not in arrs or f"{pfx}_rc_items" not in arrs:
                    return False
                rs, rit = arrs[f"{pfx}_rc_start"], arrs[f"{pfx}_rc_items"]
                if (rs.dtype != np.int64 or rs.shape != (ncells + 1,)
                        or rit.dtype != np.int64 or rit.ndim != 1
                        or int(rs[0]) != 0 or int(rs[-1]) != len(rit)):
                    return False
            return True

        if not _valid_triset("tris") or not _valid_triset("rails"):
            return False
        if "edges_S0" not in arrs or "edges_S1" not in arrs:
            return False
        S0, S1 = arrs["edges_S0"], arrs["edges_S1"]
        if (S0.ndim != 2 or S0.dtype != np.float64 or S0.shape[1] != 3
                or S1.dtype != np.float64 or S1.shape != S0.shape):
            return False
        ok_eg, _ = _valid_grid("edges", int(S0.shape[0]))
        return ok_eg

    @classmethod
    def from_mmap_bundle(cls, bundle, key: str) -> "LevelGeometry | None":
        """Reconstruct a zero-copy read-only LevelGeometry from an MmapBundle, or None if invalid."""
        if not cls._validate_mmap_bundle(bundle):
            return None
        meta = bundle.meta
        arrs = bundle.arrays
        try:
            def _unpack_grid(pfx: str) -> G.Grid2D | None:
                gm = meta.get(f"{pfx}_grid")
                if gm is None:
                    return None
                return G.Grid2D.from_arrays(
                    arrs[f"{pfx}_g_origin"], float(gm["cell"]),
                    (int(gm["shape"][0]), int(gm["shape"][1])),
                    arrs[f"{pfx}_g_start"], arrs[f"{pfx}_g_items"],
                )

            def _unpack_triset(pfx: str) -> G.TriangleSet:
                grid = _unpack_grid(pfx)
                rc_mode = meta.get(f"{pfx}_rcache")
                rcache = None
                if rc_mode == "grid" and grid is not None:
                    rcache = (grid._start64(), grid._items64(), arrs[f"{pfx}_rc_R"])
                elif rc_mode == "own" and grid is not None:
                    rcache = (arrs[f"{pfx}_rc_start"], arrs[f"{pfx}_rc_items"], arrs[f"{pfx}_rc_R"])
                return G.TriangleSet.from_arrays(
                    arrs[f"{pfx}_A"], arrs[f"{pfx}_B"], arrs[f"{pfx}_C"],
                    arrs[f"{pfx}_owner"], arrs[f"{pfx}_N"], arrs[f"{pfx}_lo"], arrs[f"{pfx}_hi"],
                    grid=grid, rcache=rcache,
                )

            g = cls.__new__(cls)
            g.tris = _unpack_triset("tris")
            g.rails = _unpack_triset("rails")
            g.edges = G.BoundaryEdges.from_arrays(arrs["edges_S0"], arrs["edges_S1"], grid=_unpack_grid("edges"))
            g.key = key
            g._mmap = bundle
            g.conformal = bool(meta.get("conformal", False))
            g._raw_tri_count = int(meta.get("raw_tri_count", len(g.tris)))
            g.conformal_stats = dict(meta.get("conformal_stats") or {})
            g._rail_owners = np.asarray(meta.get("rail_owners") or (), dtype=np.int64)
            return g
        except (KeyError, TypeError, ValueError):
            return None


_GEOM_CACHE: "OrderedDict[tuple, LevelGeometry]" = OrderedDict()
_KEY_OF: dict = {}  # (id(LevelData), version) -> (LevelData, geom_cache_key, static_key)


def level_geometry(tracker: GameTracker, cache_size: int = 4, cache_dir=None,
                   min_tris: int = _GEOM_MMAP_MIN_TRIS, *, conformal: bool | None = None) -> LevelGeometry:
    import os
    from pathlib import Path
    from .mmapcache import get_or_build_mmap, mmap_disabled

    lvl = tracker.level
    use_conf = (not conformal_disabled()) if conformal is None else bool(conformal)
    vk = (id(lvl), lvl.version, use_conf)
    hit = _KEY_OF.get(vk)
    # the entry holds the object itself: a freed LevelData's id can be reused by a new one with the same version,
    # and an id-only key would then hand back the old level's content key (and its geometry)
    if hit is not None and hit[0] is lvl:
        gkey, skey = hit[1], hit[2]
    else:
        gkey = _geom_cache_key(tracker, conformal=use_conf)
        skey = lvl.static_key()
        if len(_KEY_OF) > 16:
            _KEY_OF.clear()
        _KEY_OF[vk] = (lvl, gkey, skey)

    use_mmap = not mmap_disabled() and (cache_dir is not None or not is_synthetic_level(tracker))
    cdir_key = os.path.abspath(os.fspath(cache_dir)) if cache_dir is not None else (os.environ.get("BALLRAIN_RUNTIME") or "")
    ck = (gkey, use_mmap, cdir_key, int(min_tris))
    g = _GEOM_CACHE.get(ck)
    if g is None:
        if use_mmap:
            if cache_dir is None:
                from . import instances
                cdir = instances.runtime_dir() / "geom-cache"
            else:
                cdir = Path(cache_dir)
            mpath = cdir / f"geom-v{GEOM_CACHE_VERSION}-{gkey.rsplit(':', 1)[-1][:16]}.mmap.bin"
            stashed: list[LevelGeometry] = []

            def _builder():
                built = LevelGeometry(tracker, conformal=use_conf)
                stashed.append(built)
                if built._raw_tri_count < min_tris:
                    return None, None  # tiny level: keep writeable in-memory, skip disk cache
                return built.to_mmap_payload(precompute_rcache=True)

            bundle = get_or_build_mmap(mpath, gkey, _builder, validator=LevelGeometry._validate_mmap_bundle)
            if bundle is not None:
                g = LevelGeometry.from_mmap_bundle(bundle, skey)
                if g is None:
                    bundle.close()
            if g is None:
                g = stashed[-1] if stashed else LevelGeometry(tracker, conformal=use_conf)
        else:
            g = LevelGeometry(tracker, conformal=use_conf)
        _GEOM_CACHE[ck] = g
        while len(_GEOM_CACHE) > cache_size:
            _GEOM_CACHE.popitem(last=False)
    else:
        _GEOM_CACHE.move_to_end(ck)
    return g


_MESH_BOUND: dict = {}  # id(mesh) -> (mesh, max |local vertex|)


def _mesh_bound(m) -> float:
    e = _MESH_BOUND.get(id(m))
    if e is None or e[0] is not m:
        if len(_MESH_BOUND) > 4096:
            _MESH_BOUND.clear()
        v = np.asarray(m.vertices, np.float64)
        e = (m, float(np.sqrt((v * v).sum(1).max())) if len(v) else 0.0)
        _MESH_BOUND[id(m)] = e
    return e[1]


def dynamic_triangles(tracker: GameTracker, center, radius: float, xz_box=None) -> G.TriangleSet:
    """Moving bodies of the BODY section near center (body position within radius), posed at the last PSI.
    xz_box = (lo (2,), hi (2,)): keep only what can be hit by a vertical ray inside that (x, z) box (the footprint
    of the terrain rays): a mesh is skipped when its bounding sphere (|local vertex| + |shift| around the body
    position; rotations keep lengths) misses the box, a triangle when its (x, z) bounds miss it. Exact for rays
    inside the box; brute-force ray casts against ~1000 triangles of nearby platforms cost 10-35 ms per frame."""
    obs = tracker.obs
    if obs is None or len(obs.body) == 0:
        return _EMPTY_TRIS
    items = []
    if xz_box is not None:
        blo0 = float(xz_box[0][0]) - 1e-6
        blo1 = float(xz_box[0][1]) - 1e-6
        bhi0 = float(xz_box[1][0]) + 1e-6
        bhi1 = float(xz_box[1][1]) + 1e-6
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    r2 = float(radius) * float(radius)
    lvl = tracker.level
    mmap = _meshes_map(lvl)
    for b in obs.body:
        ck = int(b["ckid"])
        if lvl.in_group(ck, G_STOPPER) or not lvl.is_physicalized(ck):
            continue
        bp = b["pos"]
        dx = float(bp[0]) - cx
        dy = float(bp[1]) - cy
        dz = float(bp[2]) - cz
        if dx * dx + dy * dy + dz * dz > r2:
            continue
        ms = mmap.get(ck)
        if not ms:
            continue
        bpx, bpz = float(bp[0]), float(bp[2])
        sh = b["shift"]
        sh_norm = math.sqrt(float(sh[0]) ** 2 + float(sh[1]) ** 2 + float(sh[2]) ** 2) if xz_box is not None else 0.0
        for m in ms:
            if xz_box is not None:
                r = _mesh_bound(m) + sh_norm
                if bpx + r < blo0 or bpx - r > bhi0 or bpz + r < blo1 or bpz - r > bhi1:
                    continue
            V = G.body_to_world(m.vertices, b["pos"], b["q"], b["q_cfo"], b["shift"])
            F = np.asarray(m.faces, np.int64).reshape(-1, 3)
            if xz_box is not None and len(F):
                X, Z = V[F, 0], V[F, 2]
                keep = ((X.max(1) >= blo0) & (X.min(1) <= bhi0) & (Z.max(1) >= blo1) & (Z.min(1) <= bhi1))
                F = F[keep]
            if len(F):
                items.append((ck, V, F))
    return G.TriangleSet.from_meshes(items, grid_cell=None) if items else _EMPTY_TRIS


IVP_ST_BALL = 3  # synapse status of a sphere (IVP_ST_POINT 0, EDGE 1, TRIANGLE 2, BALL 3)


def _closest_on(tracker: GameTracker, ck: int, p, r: float):
    """Closest point to p on the collision mesh of entity ck (static: the level geometry; moving: its BODY pose),
    or None when nothing is within r."""
    lvl = tracker.level
    if lvl.is_fixed(ck):
        geo = level_geometry(tracker)
        idx = geo.tris.candidates(p, r)
        idx = idx[geo.tris.owner[idx] == ck] if len(idx) else idx
        if not len(idx):
            return None
        A, B, C = geo.tris.A[idx], geo.tris.B[idx], geo.tris.C[idx]
    else:
        body = next((b for b in tracker.obs.body if int(b["ckid"]) == ck), None) if tracker.obs is not None else None
        if body is None:
            return None
        items = [(ck, G.body_to_world(m.vertices, body["pos"], body["q"], body["q_cfo"], body["shift"]), m.faces)
                 for m in lvl.meshes_of(ck)]
        ts = G.TriangleSet.from_meshes(items, grid_cell=None)
        if not len(ts):
            return None
        A, B, C = ts.A, ts.B, ts.C
    Q, _ = G.closest_point_triangles(p, A, B, C)
    d = np.linalg.norm(Q - p, axis=1)
    k = int(np.argmin(d))
    return Q[k] if d[k] <= r else None


def mind_normals(tracker: GameTracker, pos, mind) -> np.ndarray:
    """Contact normals of the MIND entries (n, 3), oriented from the partner's surface towards the ball.
    The mindist plane has that orientation whenever the ball's synapse is a sphere (self_status 3: wood and stone
    balls). For the paper ball (a polyhedron: point / edge / triangle synapses) the plane's sign depends on the
    synapse order inside the mindist and is reversed in most of its entries (checked against the geometry: SR11 351 of 481, SR06 107 of 188);
    those normals are oriented with the geometry: n . (ball centre - closest point of the partner) > 0."""
    N = np.array(mind["plane"][:, :3], np.float64)
    fix = np.flatnonzero(mind["self_status"] != IVP_ST_BALL)
    if not len(fix):
        return N
    p = np.asarray(pos, np.float64)
    near: dict = {}
    for j in fix:
        ck = int(mind["partner"][j])
        if ck not in near:
            near[ck] = _closest_on(tracker, ck, p, float(mind["gap"][j]) + 4.0)
        q = near[ck]
        if q is not None and float(N[j] @ (p - q)) < 0:
            N[j] = -N[j]
    return N


# ------------------------------------------------------------------------------------- frames

def yaw_basis(matrix43) -> tuple[np.ndarray, np.ndarray]:
    """(right, forward) horizontal unit vectors of a CK matrix (rows: x axis, y axis, z axis, pos)."""
    m = np.asarray(matrix43, np.float64)
    f = m[2].copy()
    f[1] = 0
    n = np.linalg.norm(f)
    f = f / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    r = np.array([f[2], 0.0, -f[0]])
    return r, f


def spin_world(ball) -> np.ndarray:
    """The ball's angular velocity in the world: IVP rot_speed + rot_speed_change (body frame) rotated by its quaternion
    q_next (geometry.quat_matrix: column-vector, x y z w)."""
    w_body = np.asarray(ball["rot_speed"], np.float64) + np.asarray(ball["rot_speed_change"], np.float64)
    return G.quat_matrix(ball["q_next"]) @ w_body


def orientation_6d(ball, right, fwd) -> np.ndarray:
    """FeatureConfig.orient: the ball's body x and y axes (columns 0 and 1 of R(q_next), geometry.quat_matrix) in the
    directional features' frame (to_frame), concatenated (6 entries)."""
    R = G.quat_matrix(ball["q_next"])
    return np.concatenate([to_frame(R[:, 0], right, fwd), to_frame(R[:, 1], right, fwd)])


def spin_vector(ball, right, fwd) -> np.ndarray:
    """FeatureConfig.spin "spin" (before scaling): the world angular velocity in the directional features' frame."""
    return to_frame(spin_world(ball), right, fwd)


def spin_along_velocity(w, vel, fade: float = 1.0) -> np.ndarray:
    """FeatureConfig.spin "spin_vel" (before scaling): world angular velocity w split along the horizontal velocity:
    (roll, side, yaw) with roll = w . (up x f) (+ when rolling forward: w = (up x v) / r for a rolling ball), side =
    w . f, yaw = w_y, f the unit horizontal velocity; all times h^2 / (h^2 + fade^2), h the horizontal speed (0 at rest,
    where f is undefined, and continuous through it)."""
    w = np.asarray(w, np.float64)
    vx, vz = float(vel[0]), float(vel[2])
    h2 = vx * vx + vz * vz
    if h2 <= 0.0:
        return np.zeros(3)
    h = math.sqrt(h2)
    fx, fz = vx / h, vz / h  # f = (fx, 0, fz); up x f = (fz, 0, -fx)
    g = h2 / (h2 + fade * fade)
    return g * np.array([w[0] * fz - w[2] * fx, w[0] * fx + w[2] * fz, w[1]])


def to_frame(v, right, fwd) -> np.ndarray:
    if isinstance(v, np.ndarray) and v.ndim == 1 and v.shape[0] == 3:
        v0, v1, v2 = float(v[0]), float(v[1]), float(v[2])
        return np.array([v0 * float(right[0]) + v2 * float(right[2]), v1,
                         v0 * float(fwd[0]) + v2 * float(fwd[2])])
    v = np.asarray(v, np.float64)
    if v.shape == (3,):  # the common single vector: the same float64 operations without np.stack's overhead
        v0, v1, v2 = float(v[0]), float(v[1]), float(v[2])
        return np.array([v0 * float(right[0]) + v2 * float(right[2]), v1,
                         v0 * float(fwd[0]) + v2 * float(fwd[2])])
    return np.stack([v[..., 0] * right[0] + v[..., 2] * right[2], v[..., 1],
                     v[..., 0] * fwd[0] + v[..., 2] * fwd[2]], -1)


def yaw_of(matrix43) -> float:
    return math.atan2(float(matrix43[2, 0]), float(matrix43[2, 2]))


# --------------------------------------------------------------------------------- extractor

def make_layout(c: FeatureConfig) -> list:
    """(name, size) of every block of the vector under config c (no fields, no numba: for the learner's checks)."""
    L = [("valid", 1), ("ball_type", 3), ("vel_cam", 3), ("vel_path", 3), ("speed", 1), ("angvel", 3),
         ("cam_yaw_ref", 2), ("cam_yaw", 2), ("cam_rotating", 1)]
    if c.absolute_position:
        L.append(("pos_world", 3))
    L += [("geom_contact", 1), ("fric_contact", 1), ("n_fric", 1), ("n_mind", 1), ("min_gap", 1),
          ("normal_cam", 3), ("surface", len(SURFACE_SLOTS)), ("partner_moving", 1), ("partner_rail", 1),
          ("rel_vel_partner", 3)]
    if c.mesh_edge:
        L.append(("edge_mesh", 1))
    if c.fan_dirs:
        L.append(("edge_fan", c.fan_dirs))
    L += [("rail_dist", 1), ("rail_dir", 2)]
    if c.height_grid:
        L += [("heights", c.height_grid ** 2), ("height_hit", c.height_grid ** 2)]
    L += [("path_progress", 1), ("path_remaining", 1), ("path_lateral", 1), ("path_tangent_cam", 2),
          ("waypoints", 3 * c.waypoints)]
    if c.bodies:
        L += [("bodies", 7 * c.bodies)]
    if c.counters:
        if c.score_counters:
            L += [("lives", 1), ("points", 1), ("sr_s", 1)]
        L += [("sector", 1), ("transforming", 1), ("ball_nav", 1), ("depth_margin", 1)]
    if c.hs_block:
        L += [("followers", 1), ("follower_sources", c.follower_sources), ("follower_near", 1), ("paused", 1),
              ("since_checkpoint", 1)]
    if c.far_waypoints:
        L.append(("far_waypoints", 3 * len(c.far_waypoints)))
    if c.ref_speed_at:
        L.append(("ref_speed", len(c.ref_speed_at)))
    if c.reach:  # f7: after every f6 entry
        from .fastreach import N_FEATURES
        L.append(("reach", N_FEATURES))
    if c.contacts:  # f8: after the reach block, so an f7 policy grows with zero input weights
        L += [("contacts", CONTACT_SLOTS * len(CONTACT_SLOT_FIELDS)), ("contact_agg", len(CONTACT_AGG_FIELDS)),
              ("rails_lr", 2 * len(RAIL_SIDE_FIELDS))]
    if c.pickups:  # after everything else, so an f8 policy grows with zero input weights
        L += [("pickups", PICKUP_SLOTS * 6), ("pickups_left", 2)]
    if c.spin:  # after everything else, so a policy without them grows with zero input weights
        L += [("spin", 3), ("spin_vel", 3)]
    if c.orient:  # after everything else
        L.append(("orient", 6))
    if c.pressure:  # after everything else
        L += [("pressure", PRESSURE_SLOTS * len(PRESSURE_SLOT_FIELDS)), ("pressure_agg", len(PRESSURE_AGG_FIELDS))]
    return L


def layout_slices(c: FeatureConfig) -> dict:
    """{block name: slice} of the vector under config c, from make_layout only (no extractor: the learner never needs
    numba or the fields, also with the f7 block)."""
    out, o = {}, 0
    for n, k in make_layout(c):
        out[n] = slice(o, o + k)
        o += k
    return out


def layout_size(c: FeatureConfig) -> int:
    return sum(k for _, k in make_layout(c))


class FeatureExtractor:
    def __init__(self, config: FeatureConfig | None = None, *, branch_root=None):
        self.cfg = config or FeatureConfig()
        if self.cfg.branch_dir:
            raise ValueError("legacy branch_dir needs learner-distributed branch assets")
        self.branch_root = branch_root
        self._layout = self._make_layout()
        self.size = sum(n for _, n in self._layout)
        self._slices = {}
        o = 0
        for n, k in self._layout:
            self._slices[n] = slice(o, o + k)
            o += k
        # pre-allocated flat float64 work buffer + persistent block views (zeroed per compute)
        self._buf = np.zeros(self.size, np.float64)
        self._F = OrderedDict((n, self._buf[sl]) for n, sl in self._slices.items())
        self._world_right = np.array([1.0, 0.0, 0.0])
        self._world_fwd = np.array([0.0, 0.0, 1.0])
        self._is_world = self.cfg.camera == "world"
        # precompute static terrain ray offsets and reusable ray coordinate buffer
        c = self.cfg
        self._hg_n = 0
        if c.height_grid:
            g = c.height_grid
            og = (np.arange(g) - (g - 1) / 2) * c.height_spacing
            gx, gz = np.meshgrid(og, og, indexing="ij")
            self._hg_gx = gx
            self._hg_gz = gz
            self._hg_n = g * g
            self._hg_world_off = np.ascontiguousarray(
                (gx[..., None] * self._world_right + gz[..., None] * self._world_fwd).reshape(-1, 3), np.float64)
            self._hg_half = 0.5 * (g - 1) * c.height_spacing
        self._fan_n = 0
        self._fan_n_steps = 0
        if c.fan_dirs:
            ang = np.arange(c.fan_dirs) * (2 * math.pi / c.fan_dirs)
            self._fan_cos = np.cos(ang)
            self._fan_sin = np.sin(ang)
            self._fan_steps = np.ascontiguousarray(np.arange(c.fan_step, c.fan_max + 1e-9, c.fan_step), np.float64)
            self._fan_n_steps = len(self._fan_steps)
            self._fan_n = c.fan_dirs * self._fan_n_steps
            dirs_w = self._fan_cos[:, None] * self._world_fwd + self._fan_sin[:, None] * self._world_right
            self._fan_world_off = np.ascontiguousarray(
                (self._fan_steps[None, :, None] * dirs_w[:, None, :]).reshape(-1, 3), np.float64)
        self._P_rays = np.empty((self._hg_n + self._fan_n + 1, 3), np.float64)
        self._far_wp_arr = np.ascontiguousarray(c.far_waypoints, np.float64) if c.far_waypoints else None
        self._ref_spd_arr = np.ascontiguousarray(c.ref_speed_at, np.float64) if c.ref_speed_at else None
        self._ref_spd_buf = np.empty(len(c.ref_speed_at), np.float64) if c.ref_speed_at else None
        self.path: ReferencePath | None = None
        self.follower: PathFollower | None = None
        self.branch = None
        self.branch_entry_context = "ordinary"
        self._path_key = None
        self.reach = None
        if self.cfg.reach:  # cheap: the numba check only; the fields are loaded at the first state with a ball
            from .reach_features import ReachBlock
            self.reach = ReachBlock(body_radius=self.cfg.body_radius, expect_version=self.cfg.reach_version)

    # layout -------------------------------------------------------------------------------
    def _make_layout(self):
        return make_layout(self.cfg)

    def layout(self) -> list:
        return list(self._layout)

    def slices(self) -> dict:
        return dict(self._slices)

    # helpers ------------------------------------------------------------------------------
    def reference_path(self, tracker: GameTracker) -> ReferencePath | None:
        """TAS line of the level when path_source is "tas" and the asset matches the level (start and
        checkpoint positions), else the checkpoint polyline. Re-chosen when the level data changes; the
        follower (projection state) is reset when the path object changes."""
        key = (id(tracker), tracker.level.version, tracker.arrays.rows("Checkpoints"))
        if key != self._path_key:
            path = None
            tas_pending = False
            if self.cfg.path_source == "tas" and not is_synthetic_level(tracker):
                path = load_tas_path(tracker.level_no, tracker, self.cfg.path_dir, strict=True,
                                     sha256=self.cfg.path_sha256)
                # the level has an asset but its data is still incomplete: no line yet (never the polyline)
                tas_pending = path is None and self._needs_asset(tracker)
            if path is None and not tas_pending:
                if self.cfg.branch_sha256:
                    from .path import RouteError
                    raise RouteError("distributed branch requires its paired TAS main line")
                path = ReferencePath.from_tracker(tracker)
            new_tracker = self._path_key is None or key[0] != self._path_key[0]
            same_line = (path is not None and self.path is not None and path.source == self.path.source
                         and path.P.shape == self.path.P.shape and np.array_equal(path.P, self.path.P))
            if new_tracker or not same_line:  # keep the projection state when only the level data version moved
                self.follower = None if path is None else PathFollower(
                    path, back=self.cfg.path_back, ahead=self.cfg.path_ahead, margin=self.cfg.path_margin,
                    reacquire=self.cfg.path_reacquire)
                self.branch = None
                if self.cfg.branch_sha256 and path is not None and path.source == "tas":
                    if self.branch_root is None:
                        raise ValueError("missing installed branch assets")
                    from .branch import load_branch
                    self.branch = load_branch(path, tracker.level_no, self.branch_root, self.cfg.path_dir,
                                              **self.follower.kw)
                    self.set_branch_entry_context(self.branch_entry_context)
            self.path = path
            self._path_key = key
        return self.path

    def _has_asset(self, level) -> bool:
        from .path import asset_path, resolve_path_dir
        return asset_path(level, resolve_path_dir(self.cfg.path_dir)).is_file()

    def _needs_asset(self, tracker: GameTracker) -> bool:
        return self.cfg.path_source == "tas" and not is_synthetic_level(tracker) and self._has_asset(tracker.level_no)

    def check_route(self, tracker: GameTracker) -> None:
        """RouteError when the ball is in play while the line a "tas" configuration needs is not loaded."""
        if (self.path is None or self.path.source != "tas") and self._needs_asset(tracker):
            raise RouteError(f"level {tracker.level_no}: ball in play without its reference line "
                             f"(path_dir {self.cfg.path_dir!r}); refusing to run without the route")

    def set_branch_entry_context(self, context: str) -> None:
        """Keep the same sampler context across route reloads and episode resets."""
        self.branch_entry_context = context
        if hasattr(self.branch, "by_id"):
            self.branch.entry_context = context

    def reset_episode(self) -> None:
        """Forget the projection state (call at every episode start: new process, respawn, TAS hand-over)."""
        if self.follower is not None:
            self.follower.reset()
        if self.branch is not None:
            self.branch.reset()

    def frame(self, tracker: GameTracker):
        if self._is_world:
            return self._world_right, self._world_fwd
        obs = tracker.obs
        cams = obs.cams if obs is not None else None
        if cams is None:
            return self._world_right, self._world_fwd
        k = 0 if self.cfg.camera == "orient_ref" else 1
        return yaw_basis(cams["cams"][k]["matrix"])

    def action_quarter(self, tracker: GameTracker) -> int:
        """Camera quarter of the arrow keys (reach block, fastreach.perceive): 0 in the world frame (world actions:
        UP = +z, RIGHT = +x = the keys at quarter 0); otherwise the Cam_OrientRef quarter turn the keys push under
        (env._cam_quarter; also with camera "orient", whose frame turns with Cam_Orient during a camera turn)."""
        if self._is_world:
            return 0
        obs = tracker.obs
        cams = obs.cams if obs is not None else None
        if cams is None:
            return 0
        return int(round(yaw_of(cams["cams"][0]["matrix"]) / (math.pi / 2))) % 4

    # main ---------------------------------------------------------------------------------
    def compute(self, tracker: GameTracker):
        c = self.cfg
        obs = tracker.obs
        self._buf.fill(0.0)
        F = self._F
        info = {}
        right, fwd = self.frame(tracker)
        r0, r2 = float(right[0]), float(right[2])
        f0, f2 = float(fwd[0]), float(fwd[2])
        ball = obs.ball if obs is not None else None
        have_ball = ball is not None and bool(ball["found"]) and int(ball["type"]) in (0, 1, 2)
        valid = have_ball and not tracker.transforming
        F["valid"][0] = 1.0 if valid else 0.0
        bt = tracker.ball_type()
        if bt in (0, 1, 2):
            F["ball_type"][bt] = 1.0
        cams = obs.cams if obs is not None else None
        if cams is not None:
            cc = cams["cams"]
            y0, y1 = yaw_of(cc[0]["matrix"]), yaw_of(cc[1]["matrix"])
            cy = F["cam_yaw_ref"]
            cy[0], cy[1] = math.cos(y0), math.sin(y0)
            cy = F["cam_yaw"]
            cy[0], cy[1] = math.cos(y1), math.sin(y1)
            F["cam_rotating"][0] = 1.0 if abs(math.remainder(y0 - y1, 2 * math.pi)) > 1e-3 else 0.0
        path = self.reference_path(tracker)
        if valid:
            self.check_route(tracker)
        if have_ball:
            pos = np.asarray(ball["pos"], np.float64)
            sp = ball["speed"]
            sc = ball["speed_change"]
            vx = float(sp[0]) + float(sc[0])
            vy = float(sp[1]) + float(sc[1])
            vz = float(sp[2]) + float(sc[2])
            vel = np.array([vx, vy, vz], np.float64)
            info["pos"], info["vel"] = pos, vel
            vs = c.vel_scale
            vc = F["vel_cam"]
            vc[0] = (vx * r0 + vz * r2) / vs
            vc[1] = vy / vs
            vc[2] = (vx * f0 + vz * f2) / vs
            F["speed"][0] = math.sqrt(vx * vx + vy * vy + vz * vz) / vs
            avs = c.angvel_scale
            F["angvel"][:] = (np.asarray(ball["rot_speed"]) + np.asarray(ball["rot_speed_change"])) / avs
            if c.spin:
                w_world = spin_world(ball)
                F["spin"][:] = to_frame(w_world, right, fwd) / avs
                F["spin_vel"][:] = spin_along_velocity(w_world, vel, c.spin_vel_fade) / avs
            if c.orient:
                F["orient"][:] = orientation_6d(ball, right, fwd)
            if c.absolute_position:
                ps = c.pos_scale
                pw = F["pos_world"]
                pw[0], pw[1], pw[2] = float(pos[0]) / ps, float(pos[1]) / ps, float(pos[2]) / ps
            radius = float(ball["extra_radius"]) or 2.0
            self._contacts(tracker, F, info, pos, vel, radius, right, fwd)
            if c.pressure:
                self._pressure(tracker, F, info, pos, right, fwd)
            info["supported"] = "support_point" in info  # floor-facing contact within SUPPORT_GAP (SR reward hold)
            self._terrain(tracker, F, info, pos, radius, right, fwd)
            if path is not None and (self.branch is None or valid):
                if self.branch is None:
                    pr = self.follower.update(pos, tracker.sector)
                    local_s = pr["s"]
                else:
                    path, pr = self.branch.update(pos, tracker.sector, bt)
                    local_s = pr["local_s"]
                info["path"] = pr
                info["path_source"] = "branch" if pr.get("branch") else path.source
                F["path_progress"][0] = pr["s"] / max(self.path.length, 1e-9)
                F["path_remaining"][0] = (path.length - local_s) / (20 * c.pos_scale)
                F["path_lateral"][0] = pr["dist"] / c.path_lateral_scale
                tan = pr["tangent"]
                tx, tz = float(tan[0]), float(tan[2])
                ptc = F["path_tangent_cam"]
                ptc[0] = tx * r0 + tz * r2
                ptc[1] = tx * f0 + tz * f2
                vp = F["vel_path"]
                vp[0] = (vx * tz + vz * (-tx)) / vs
                vp[1] = vy / vs
                vp[2] = (vx * tx + vz * tz) / vs
                if c.waypoints:
                    pts_w = path.points_ahead(local_s, c.waypoints, c.waypoint_spacing)
                    if G.HAVE_NUMBA:
                        _pts_to_frame_nb(pts_w, float(pos[0]), float(pos[1]), float(pos[2]),
                                         r0, r2, f0, f2, c.pos_scale, F["waypoints"])
                    else:
                        F["waypoints"][:] = (to_frame(pts_w - pos, right, fwd) / c.pos_scale).ravel()
                if c.far_waypoints:
                    pts_f = path.points_at(local_s, self._far_wp_arr)
                    if G.HAVE_NUMBA:
                        _pts_to_frame_nb(pts_f, float(pos[0]), float(pos[1]), float(pos[2]),
                                         r0, r2, f0, f2, c.pos_scale, F["far_waypoints"])
                    else:
                        F["far_waypoints"][:] = (to_frame(pts_f - pos, right, fwd) / c.pos_scale).ravel()
                if c.ref_speed_at:
                    path.speeds_at(local_s, self._ref_spd_arr, self._ref_spd_buf)
                    F["ref_speed"][:] = self._ref_spd_buf / vs
            if c.bodies:
                self._bodies(tracker, F, pos, vel, right, fwd)
            if self.reach is not None and valid:
                q = self.action_quarter(tracker)
                F["reach"][:], raw, key = self.reach.compute(tracker, pos, vel, q, bt)
                info["reach_raw"], info["reach_quarter"], info["reach_key"] = raw, q, key
            if c.contacts:
                self._contact_block(tracker, F, info, pos, radius, right, fwd)
        if c.pickups:
            self._pickup_block(tracker, F, info, info.get("pos") if have_ball else None, right, fwd)
        if c.counters:
            if c.score_counters:
                F["lives"][0] = tracker.lives / 10
                F["points"][0] = tracker.points / 1000
                sr = tracker.sr_ms
                F["sr_s"][0] = (sr or 0.0) / 100000.0
            npath = path.n_sectors if path is not None else 1
            F["sector"][0] = tracker.sector / max(npath, 1)
            F["transforming"][0] = 1.0 if tracker.transforming else 0.0
            F["ball_nav"][0] = 1.0 if tracker.flags.ball_nav else 0.0
            if have_ball:
                F["depth_margin"][0] = self._depth_margin(tracker, info["pos"]) / c.pos_scale
        if c.hs_block:
            n = tracker.followers()
            info["followers"] = n
            F["followers"][0] = n / 6
            st = tracker.follower_state()
            per = sorted(st["per_source"].values(), reverse=True)[:c.follower_sources]
            F["follower_sources"][:len(per)] = np.asarray(per, np.float64) / 6
            if have_ball and st["positions"]:
                d = tracker.nearest_follower(info["pos"])
                info["follower_near"] = d
                F["follower_near"][0] = min(d, c.pos_scale) / c.pos_scale
            F["paused"][0] = 1.0 if tracker.flags.paused else 0.0
            F["since_checkpoint"][0] = tracker.frames_since_checkpoint() / c.checkpoint_frames_scale
        if G.HAVE_NUMBA:
            return _finalize_vec_nb(self._buf, float(c.clip)), info
        vec = self._buf.astype(np.float32)
        np.clip(vec, -c.clip, c.clip, out=vec)
        np.nan_to_num(vec, copy=False, nan=0.0, posinf=c.clip, neginf=-c.clip)
        return vec, info

    # blocks -------------------------------------------------------------------------------
    def _contacts(self, tracker, F, info, pos, vel, radius, right, fwd):
        obs, lvl = tracker.obs, tracker.level
        mind, fric = obs.mind, obs.fric
        n_mind = len(mind)
        n_fric = len(fric)
        F["n_mind"][0] = n_mind / 10.0
        F["n_fric"][0] = n_fric / 4.0
        F["fric_contact"][0] = 1.0 if n_fric > 0 else 0.0
        partner = None
        r0, r2 = float(right[0]), float(right[2])
        f0, f2 = float(fwd[0]), float(fwd[2])
        if n_mind:
            N = mind_normals(tracker, pos, mind)
            info["mind_normals"] = N
            if G.HAVE_NUMBA:
                k, gap, j, gj = _mind_min_and_support_nb(mind["gap"], N[:, 1], G.UP_WALKABLE)
            else:
                k = int(np.argmin(mind["gap"]))
                gap = float(mind["gap"][k])
                up = np.flatnonzero(N[:, 1] >= G.UP_WALKABLE)
                if len(up):
                    j = int(up[np.argmin(mind["gap"][up])])
                    gj = float(mind["gap"][j])
                else:
                    j, gj = -1, 0.0
            normal = N[k]
            F["min_gap"][0] = gap if gap < NO_CONTACT_GAP else NO_CONTACT_GAP
            F["geom_contact"][0] = 1.0 if gap <= GEOM_EPS else 0.0
            n0, n1, n2 = float(normal[0]), float(normal[1]), float(normal[2])
            nc = F["normal_cam"]
            nc[0] = n0 * r0 + n2 * r2
            nc[1] = n1
            nc[2] = n0 * f0 + n2 * f2
            partner = int(mind["partner"][k])
            rg = radius + gap
            info["gap"] = gap
            info["normal"] = normal
            info["contact_point"] = np.array([float(pos[0]) - n0 * rg, float(pos[1]) - n1 * rg, float(pos[2]) - n2 * rg])
            if j >= 0 and gj <= SUPPORT_GAP:
                sn = N[j]
                sg = radius + gj
                info["support_gap"] = gj
                info["support_point"] = np.array([float(pos[0]) - float(sn[0]) * sg,
                                                  float(pos[1]) - float(sn[1]) * sg,
                                                  float(pos[2]) - float(sn[2]) * sg])
        else:
            F["min_gap"][0] = NO_CONTACT_GAP
        if n_fric:
            if n_fric == 1:
                partner = int(fric["partner"][0])
            else:
                partner = int(fric["partner"][int(np.argmin(fric["gap"]))])
        info["partner"] = partner
        slot = "none"
        if partner is not None:
            cid = lvl.contact_id(partner)
            slot = {1: "stone", 2: "wood", 3: "metal"}.get(cid, "other")
            moving = not lvl.is_fixed(partner)
            F["partner_moving"][0] = 1.0 if moving else 0.0
            F["partner_rail"][0] = 1.0 if lvl.in_group(partner, G_RAILS) else 0.0
            if moving:
                vs = self.cfg.vel_scale
                for b in obs.body:
                    if int(b["ckid"]) == partner:
                        bs = b["speed"]
                        rv0 = float(vel[0]) - float(bs[0])
                        rv1 = float(vel[1]) - float(bs[1])
                        rv2 = float(vel[2]) - float(bs[2])
                        rvp = F["rel_vel_partner"]
                        rvp[0] = (rv0 * r0 + rv2 * r2) / vs
                        rvp[1] = rv1 / vs
                        rvp[2] = (rv0 * f0 + rv2 * f2) / vs
                        break
        F["surface"][_SURFACE_IDX[slot]] = 1.0
        info["surface"] = slot

    def _terrain(self, tracker, F, info, pos, radius, right, fwd):
        c = self.cfg
        geo = level_geometry(tracker)
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        bottom = py - radius
        contact = info.get("contact_point")
        support = info.get("support_point")
        n_hg = self._hg_n
        n_fan = self._fan_n
        need_center = bool(n_fan and support is None)
        n_tot = n_hg + n_fan + (1 if need_center else 0)
        P_all = self._P_rays[:n_tot]
        if n_tot:
            if self._is_world and G.HAVE_NUMBA:
                bx, bz = (float(support[0]), float(support[2])) if support is not None else (px, pz)
                hg_off = self._hg_world_off if n_hg else self._P_rays[:0]
                fan_off = self._fan_world_off if n_fan else self._P_rays[:0]
                _fill_rays_world_nb(P_all, n_hg, hg_off, px, py + c.height_up, pz,
                                    n_fan, fan_off, bx, py + c.fan_up, bz, need_center, py + c.fan_up)
            else:
                off = 0
                if n_hg:
                    if self._is_world:
                        P_all[:n_hg] = pos + self._hg_world_off
                    else:
                        P_all[:n_hg] = (pos + (self._hg_gx[..., None] * right + self._hg_gz[..., None] * fwd)).reshape(-1, 3)
                    P_all[:n_hg, 1] = py + c.height_up
                    off = n_hg
                if n_fan:
                    base = support if support is not None else pos
                    if self._is_world:
                        P_all[off:off + n_fan] = base + self._fan_world_off
                    else:
                        dirs = self._fan_cos[:, None] * fwd + self._fan_sin[:, None] * right
                        P_all[off:off + n_fan] = (base + self._fan_steps[None, :, None] * dirs[:, None, :]).reshape(-1, 3)
                    P_all[off:off + n_fan, 1] = py + c.fan_up
                    off += n_fan
                if need_center:
                    P_all[off, 0] = px
                    P_all[off, 1] = py + c.fan_up
                    P_all[off, 2] = pz
            dyn = None
            obs = tracker.obs
            if c.dynamic_geometry and obs is not None and len(obs.body):
                xcol = P_all[:, 0]
                zcol = P_all[:, 2]
                lo_x = min(float(xcol.min()), px)
                hi_x = max(float(xcol.max()), px)
                lo_z = min(float(zcol.min()), pz)
                hi_z = max(float(zcol.max()), pz)
                dyn = dynamic_triangles(tracker, pos, c.body_radius, ((lo_x, lo_z), (hi_x, hi_z)))
            y_all, t_all = geo.tris.ray_down(P_all)
            if dyn is not None and len(dyn):
                y2, t2 = dyn.ray_down(P_all)
                y_all, _, _ = G.merge_ray(y_all, t_all, y2, t2)
            if n_hg:
                y_hg = y_all[:n_hg]
                if G.HAVE_NUMBA:
                    _height_grid_fill_nb(y_hg, bottom, c.height_clip, F["heights"], F["height_hit"])
                else:
                    hit = ~np.isnan(y_hg)
                    F["heights"][:] = np.where(hit, np.clip(y_hg - bottom, -c.height_clip, c.height_clip),
                                               -c.height_clip) / c.height_clip
                    F["height_hit"][:] = hit
            if n_fan:
                if support is not None:
                    h_ref, info["fan_ref"] = float(support[1]), "support"
                else:
                    yc = float(y_all[n_hg + n_fan])
                    h_ref, info["fan_ref"] = (yc, "below") if yc == yc else (float("nan"), "none")
                y_fan = y_all[n_hg:n_hg + n_fan].reshape(c.fan_dirs, self._fan_n_steps)
                first = fan_edges(y_fan, h_ref, self._fan_steps, c)
                F["edge_fan"][:] = first / c.fan_max
                info["edge_fan"] = first
        if c.mesh_edge:
            q = contact if contact is not None else np.array([px, py - radius, pz], np.float64)
            d = geo.edges.distance(q, 12.0)
            F["edge_mesh"][0] = (d if d < 12.0 else 12.0) / 12.0
            info["edge_mesh"] = d
        if c.contacts:  # f8: one rail query for rail_dist and rails_lr (the same nearest point as rails.closest)
            rq = rail_query(geo.rails, pos, c.rail_radius)
            info["rail_query"] = _EMPTY_RAIL_QUERY if rq is None else rq
            k = int(np.argmin(rq[2])) if rq is not None else -1
            rc = {"d": float(rq[2][k]), "q": rq[1][k]} if k >= 0 and rq[2][k] <= c.rail_radius else None
        else:
            rc = geo.rails.closest(pos, c.rail_radius) if len(geo.rails) else None
        if rc is not None:
            F["rail_dist"][0] = (rc["d"] - radius) / c.rail_radius
            rq_p = rc["q"]
            dx, dz = float(rq_p[0]) - px, float(rq_p[2]) - pz
            dv0 = dx * float(right[0]) + dz * float(right[2])
            dv2 = dx * float(fwd[0]) + dz * float(fwd[2])
            h = math.hypot(dv0, dv2)
            if h > 1e-9:
                rd = F["rail_dir"]
                rd[0], rd[1] = dv0 / h, dv2 / h
        else:
            F["rail_dist"][0] = 1.0

    def _pressure(self, tracker, F, info, pos, right, fwd):
        """FeatureConfig.pressure: per friction contact the engine's normal force (FRCP pressure) and the engine's
        contact normal (FRIC lt_normal, IVP_Impact_Solver_Long_Term of the contact; oriented here towards the ball
        centre). A missing FRCP section is an error (the engine does not export the force). A friction contact without
        an engine normal (FRIC lt_valid 0: rare, e.g. a contact point the engine has not solved yet) takes no slot and
        no part in the force direction; its force counts in the total and the contact in n_contacts (so n_contacts
        above the filled slots shows it). Nothing is substituted: every value is the engine's (docs/headless.md, FRCP)."""
        obs = tracker.obs
        frcp, fric = obs.frcp, obs.fric
        if frcp is None:
            raise RuntimeError("FeatureConfig.pressure needs the FRCP section (a headless contact-pressure build; "
                               "BallrainIO and older headless builds do not send it)")
        if len(frcp) != len(fric):
            raise RuntimeError(f"FRCP has {len(frcp)} items, FRIC {len(fric)}: they must match item by item")
        c, lvl = self.cfg, tracker.level
        lat = info["lateral_axis"] if "lateral_axis" in info else self._lateral_axis(info, right)
        out = F["pressure"].reshape(PRESSURE_SLOTS, len(PRESSURE_SLOT_FIELDS))
        agg = F["pressure_agg"]
        n_fric = len(frcp)
        if n_fric == 0:
            info["pressure_contacts"], info["pressure_no_normal"] = [], []
            return
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        r0, r2 = float(right[0]), float(right[2])
        f0, f2 = float(fwd[0]), float(fwd[2])
        lx, ly, lz = float(lat[0]), float(lat[1]), float(lat[2])
        items, no_normal = [], []
        fx_sum = fy_sum = fz_sum = p_tot = 0.0
        for j in range(n_fric):
            it = frcp[j]
            fc = fric[j]
            p = float(it["pressure"])
            if p < 0.0:
                p = 0.0
            p_tot += p
            if not fc["lt_valid"]:
                no_normal.append((p, int(fc["partner"])))
                continue
            ltn = fc["lt_normal"]
            nx, ny, nz = float(ltn[0]), float(ltn[1]), float(ltn[2])
            h = math.sqrt(nx * nx + ny * ny + nz * nz)
            if h < 1e-6:
                no_normal.append((p, int(fc["partner"])))
                continue
            nx /= h
            ny /= h
            nz /= h
            ltp = fc["lt_point"]
            if nx * (px - float(ltp[0])) + ny * (py - float(ltp[1])) + nz * (pz - float(ltp[2])) < 0.0:
                nx, ny, nz = -nx, -ny, -nz
            fx_sum += p * nx
            fy_sum += p * ny
            fz_sum += p * nz
            items.append((p, np.array([nx, ny, nz], np.float64), 1.0 if lvl.in_group(int(it["partner"]), G_RAILS) else 0.0))
        info["pressure_contacts"], info["pressure_no_normal"] = items, no_normal
        if len(items) > 1:
            items.sort(key=lambda e: -e[0])
        pscale = c.pressure_scale
        for i, (p, n, rail) in enumerate(items[:PRESSURE_SLOTS]):
            nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
            row = out[i]
            row[0] = 1.0
            row[1] = p / (p + pscale)
            row[2] = nx * r0 + nz * r2
            row[3] = ny
            row[4] = nx * f0 + nz * f2
            row[5] = nx * lx + ny * ly + nz * lz
            row[6] = rail
        if items:
            m = math.sqrt(fx_sum * fx_sum + fy_sum * fy_sum + fz_sum * fz_sum)
            if m > 1e-9:
                sc = (m / (m + pscale)) / m
                agg[1] = (fx_sum * r0 + fz_sum * r2) * sc
                agg[2] = fy_sum * sc
                agg[3] = (fx_sum * f0 + fz_sum * f2) * sc
        if items or no_normal:
            agg[0] = p_tot / (p_tot + pscale)
            tot_n = len(items) + len(no_normal)
            agg[4] = (tot_n if tot_n < 4 else 4) / 4.0

    def _lateral_axis(self, info, right) -> np.ndarray:
        """Horizontal unit vector to the right of the route (the reference line's tangent at the ball, as vel_path);
        the frame's right axis without a line. The f8 blocks split left / right with it: in the world frame (r8)
        the frame's right axis is world +x, which cannot tell the two rails of a double rail along x apart."""
        pr = info.get("path")
        if pr is not None:
            t = np.asarray(pr["tangent"], np.float64)
            h = math.hypot(t[0], t[2])
            if h > 1e-9:
                return np.array([t[2] / h, 0.0, -t[0] / h])
        return np.asarray(right, np.float64)

    def _pickup_block(self, tracker, F, info, pos, right, fwd):
        pk = getattr(tracker, "pickups", None)
        info["pickup_dist"] = None
        if not pk:
            return
        sc = self.cfg.pickup_scale
        if hasattr(pk, "items") and hasattr(pk, "collected"):
            sec = tracker.sector
            collected = pk.collected
            n_all = 0
            n_sec = 0
            near = []
            has_pos = pos is not None
            if has_pos:
                px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            for name, kind, it_sec, it_pos in pk.items:
                if name in collected:
                    continue
                n_all += 1
                if it_sec == sec:
                    n_sec += 1
                    if has_pos:
                        dx = it_pos[0] - px
                        dy = it_pos[1] - py
                        dz = it_pos[2] - pz
                        near.append((math.sqrt(dx * dx + dy * dy + dz * dz), kind, it_pos))
            F["pickups_left"][0] = n_sec / 5.0
            F["pickups_left"][1] = n_all / 15.0
            if not has_pos or not near:
                return
            if len(near) > 1:
                near.sort()
            out = F["pickups"].reshape(PICKUP_SLOTS, 6)
            r0, r2 = float(right[0]), float(right[2])
            f0, f2 = float(fwd[0]), float(fwd[2])
            for j, (d, kind, p) in enumerate(near[:PICKUP_SLOTS]):
                dx = p[0] - px
                dy = p[1] - py
                dz = p[2] - pz
                o0 = (dx * r0 + dz * r2) / sc
                o1 = dy / sc
                o2 = (dx * f0 + dz * f2) / sc
                out[j, 0] = 1.0
                out[j, 1] = 1.0 if kind == "life" else 0.0
                out[j, 2] = -3.0 if o0 < -3.0 else (3.0 if o0 > 3.0 else o0)
                out[j, 3] = -3.0 if o1 < -3.0 else (3.0 if o1 > 3.0 else o1)
                out[j, 4] = -3.0 if o2 < -3.0 else (3.0 if o2 > 3.0 else o2)
                ds = d / sc
                out[j, 5] = 3.0 if ds > 3.0 else ds
            info["pickup_dist"] = near[0][0]
            return
        F["pickups_left"][0] = len(pk.present(tracker.sector)) / 5
        F["pickups_left"][1] = len(pk.present()) / 15
        if pos is None:
            return
        out = F["pickups"].reshape(PICKUP_SLOTS, 6)
        near = pk.nearest(pos, tracker.sector, PICKUP_SLOTS)
        for j, (d, kind, p) in enumerate(near):
            out[j, 0] = 1.0
            out[j, 1] = float(kind == "life")
            out[j, 2:5] = np.clip(to_frame(np.asarray(p, np.float64) - pos, right, fwd) / sc, -3, 3)
            out[j, 5] = min(d / sc, 3.0)
        if near:
            info["pickup_dist"] = near[0][0]

    def _contact_block(self, tracker, F, info, pos, radius, right, fwd):
        """f8: "contacts" (CONTACT_SLOTS x CONTACT_SLOT_FIELDS), "contact_agg", "rails_lr" (left, right x
        RAIL_SIDE_FIELDS); every entry in [-1, 1], empty slots zero (docs/observations.md, f8)."""
        c = self.cfg
        lvl = tracker.level
        mind = tracker.obs.mind
        lat = self._lateral_axis(info, right)
        info["lateral_axis"] = lat
        cl = []
        if len(mind):
            N = info.get("mind_normals")
            cl = merge_contacts(mind, N if N is not None else mind_normals(tracker, pos, mind))
        slots = contact_slots(cl, lat)
        info["contacts"], info["contact_slots"] = cl, slots
        out = F["contacts"].reshape(CONTACT_SLOTS, len(CONTACT_SLOT_FIELDS))
        rail = {p: float(lvl.in_group(p, G_RAILS)) for _, p, _ in cl}
        for i, e in enumerate(slots):
            if e is None:
                continue
            g, p, n = e
            nf = to_frame(n, right, fwd)
            out[i] = (1.0, 1.0 - min(max(g, 0.0), NO_CONTACT_GAP) / NO_CONTACT_GAP, nf[0], nf[1], nf[2],
                      float(n @ lat), rail[p], float(not lvl.is_fixed(p)))
        touch = [(p, n) for g, p, n in cl if g <= CONTACT_TOUCH_GAP]
        up = [n for _, n in touch if n[1] >= G.UP_WALKABLE]
        agg = F["contact_agg"]
        if up:
            s = np.sum(up, 0)
            h = np.linalg.norm(s)
            if h > 1e-9:
                agg[0:3] = to_frame(s / h, right, fwd)
        agg[3] = min(len(touch), 4) / 4
        agg[4] = min(sum(rail[p] > 0 for p, _ in touch), 2) / 2
        rails = level_geometry(tracker).rails
        q = info["rail_query"] if "rail_query" in info else rail_query(rails, pos, c.rail_radius)
        F["rails_lr"][:], info["rails_lr"] = rail_sides(rails, pos, radius, lat, right, fwd, c.rail_radius, q)

    def _bodies(self, tracker, F, pos, vel, right, fwd):
        body = tracker.obs.body
        if len(body) == 0:
            return
        c = self.cfg
        lvl = tracker.level
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        r2 = c.body_radius * c.body_radius
        rows = []
        for b in body:
            ck = int(b["ckid"])
            if lvl.in_group(ck, G_STOPPER):
                continue
            bp = b["pos"]
            dx = float(bp[0]) - px
            dy = float(bp[1]) - py
            dz = float(bp[2]) - pz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 <= r2:
                bs = b["speed"]
                rows.append((math.sqrt(d2), dx, dy, dz, float(bs[0]) - vx, float(bs[1]) - vy, float(bs[2]) - vz))
        if not rows:
            return
        if len(rows) > 1:
            rows.sort(key=lambda r: r[0])
        out = F["bodies"].reshape(c.bodies, 7)
        r0, r2_ = float(right[0]), float(right[2])
        f0, f2 = float(fwd[0]), float(fwd[2])
        ps, vs = c.pos_scale, c.vel_scale
        for i, (_, dx, dy, dz, rvx, rvy, rvz) in enumerate(rows[:c.bodies]):
            row = out[i]
            row[0] = 1.0
            row[1] = (dx * r0 + dz * r2_) / ps
            row[2] = dy / ps
            row[3] = (dx * f0 + dz * f2) / ps
            row[4] = (rvx * r0 + rvz * r2_) / vs
            row[5] = rvy / vs
            row[6] = (rvx * f0 + rvz * f2) / vs

    def _depth_margin(self, tracker, pos) -> float:
        """Height of the ball centre above the highest death box under it (state-spec.md 2.7)."""
        best = None
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        for _ck, lo, hi in tracker.level.depth:
            if lo[0] <= px <= hi[0] and lo[2] <= pz <= hi[2]:
                m = py - float(hi[1])
                if best is None or m < best:
                    best = m
        return best if best is not None else 20 * self.cfg.pos_scale


def merge_contacts(mind, N) -> list:
    """f8 contacts [(gap, partner, world normal)] from the MIND entries (normals N oriented as mind_normals), nearest
    first. In gap order (ties: partner id, then entry order), an entry within NO_CONTACT_GAP joins an earlier contact
    of the same partner whose normal is within CONTACT_MERGE_COS; a contact keeps its nearest entry's gap and normal.
    The order is then gap bucket (CONTACT_GAP_BUCKET), then partner id."""
    gap = np.asarray(mind["gap"], np.float64)
    part = np.asarray(mind["partner"], np.int64)
    cl = []
    for j in np.lexsort((np.arange(len(gap)), part, gap)):
        g = float(gap[j])
        if not g < NO_CONTACT_GAP:  # sorted: the rest is farther (or nan)
            break
        p, n = int(part[j]), np.asarray(N[j], np.float64)
        if not any(cp == p and float(cn @ n) > CONTACT_MERGE_COS for _, cp, cn in cl):
            cl.append((g, p, n))
    cl.sort(key=lambda e: (int(max(e[0], 0.0) // CONTACT_GAP_BUCKET), e[1]))
    return cl


def contact_sector(n, lat) -> int:
    """Slot of a contact normal n (from the surface to the ball) by direction, the route's right axis lat:
    0 a surface on the ball's right (n . lat < -CONTACT_SIDE_LAT), 1 below (a floor or a crown: n_y >= UP_WALKABLE
    otherwise), 2 a surface on the left (n . lat > CONTACT_SIDE_LAT), 3 anything else (ahead, behind, above)."""
    s = float(n @ lat)
    if s < -CONTACT_SIDE_LAT:
        return 0
    if s > CONTACT_SIDE_LAT:
        return 2
    return 1 if n[1] >= G.UP_WALKABLE else 3


def contact_slots(cl, lat) -> list:
    """The nearest contact of each sector (contact_sector) from merge_contacts' list, or None. Slots by direction,
    not by rank: in a gap order (or any sorted list) the two tubes of a double rail (one entity: partner ids cannot
    break the tie) swap slots whenever the ball shifts its weight or a third contact comes or goes; here the right
    tube is always slot 0 and the left one slot 2."""
    out = [None] * CONTACT_SLOTS
    for e in cl:
        k = contact_sector(e[2], lat)
        if out[k] is None:
            out[k] = e
    return out


def contact_definition() -> dict:
    """Everything that defines the f8 blocks' values besides the code of merge_contacts, contact_sector,
    contact_slots, rail_query, rail_sides, FeatureExtractor._lateral_axis and _contact_block (tests/test_contact_obs.py
    pins a digest of both to the label CONTACT_FEATURE_VERSION: a change takes a new label)."""
    return {"version": CONTACT_FEATURE_VERSION, "slots": CONTACT_SLOTS, "slot_fields": list(CONTACT_SLOT_FIELDS),
            "merge_cos": CONTACT_MERGE_COS, "gap_bucket": CONTACT_GAP_BUCKET, "side_lat": CONTACT_SIDE_LAT,
            "touch_gap": CONTACT_TOUCH_GAP, "agg_fields": list(CONTACT_AGG_FIELDS),
            "rail_side_fields": list(RAIL_SIDE_FIELDS), "no_contact_gap": NO_CONTACT_GAP, "up": G.UP_WALKABLE,
            "rails_group": G_RAILS, "ball_status": IVP_ST_BALL}


def rail_query(rails: G.TriangleSet, pos, r: float):
    """(candidate triangles, their closest points to pos, distances) of the rail triangles within r of pos (the
    computation of TriangleSet.closest, kept for rail_sides), or None without candidates."""
    idx = rails.candidates(pos, r) if len(rails) else ()
    if not len(idx):
        return None
    Q, _ = G.closest_point_triangles(pos, rails.A[idx], rails.B[idx], rails.C[idx])
    return idx, Q, np.linalg.norm(np.asarray(pos) - Q, axis=1)


def rail_sides(rails: G.TriangleSet, pos, radius: float, lat, right, fwd, rail_radius: float, query=None):
    """f8 "rails_lr": the nearest rail surface point on each side of the ball (left: offset along lat < 0, right:
    >= 0) within rail_radius of the centre, from the rail triangles rail_dist uses. Per side RAIL_SIDE_FIELDS:
    present, proximity 1 - clip((distance - radius) / rail_radius, 0, 1), the offset point - centre in the frame
    (right, fwd) / rail_radius, and its component along lat / rail_radius. 3D offsets, not a normalised direction:
    a rail under the ball (crown ride) has no horizontal direction. A crown rail shows on both sides (its two
    flanks) and moves continuously between them. query: rail_query(rails, pos, rail_radius) when already made.
    Returns (12 values, [(gap, point, owner) or None] x 2)."""
    out = np.zeros((2, len(RAIL_SIDE_FIELDS)))
    sides = [None, None]
    if query is None:
        query = rail_query(rails, pos, rail_radius)
    if query is not None:
        idx, Q, d = query
        D = Q - pos
        lo = D @ lat
        for s, m in enumerate((lo < 0, lo >= 0)):
            m &= d <= rail_radius
            if m.any():
                k = int(np.flatnonzero(m)[np.argmin(d[m])])
                off = to_frame(D[k], right, fwd) / rail_radius
                out[s] = (1.0, 1.0 - min(max((d[k] - radius) / rail_radius, 0.0), 1.0), off[0], off[1], off[2],
                          lo[k] / rail_radius)
                sides[s] = (float(d[k] - radius), Q[k], int(rails.owner[idx[k]]))
    return out.ravel(), sides


def fan_edges(y, h_ref: float, steps, cfg: FeatureConfig) -> np.ndarray:
    """Edge distance per fan direction from the sampled heights y (dirs x steps, nan = no hit).
    "step" (f4): the first sample with no hit, or lower than the previous sample (the reference height h_ref for
    the first: the support height, or the floor under the ball centre; nan = no reference, only misses count) by
    more than fan_step_drop. Slope-robust: a slope descends by tan(angle) * fan_step per sample
    (0.08 per 0.25 at 18 degrees), a cliff by >= 1 at once (docs/observations.md, edge fan histogram).
    "contact" (f3): no hit, or lower than h_ref by more than fan_drop (reads long gentle descents as edges).
    Directions without an edge get fan_max."""
    y = np.asarray(y, np.float64)
    if cfg.fan_rule == "step":
        if G.HAVE_NUMBA:
            st = steps if isinstance(steps, np.ndarray) and steps.dtype == np.float64 else np.asarray(steps, np.float64)
            return _fan_edges_nb(y, float(h_ref), st, float(cfg.fan_max), True, float(cfg.fan_step_drop))
        prev = np.concatenate([np.full((len(y), 1), h_ref), y[:, :-1]], 1)
        with np.errstate(invalid="ignore"):
            drop = np.isnan(y) | (prev - y > cfg.fan_step_drop)
    elif cfg.fan_rule == "contact":
        if G.HAVE_NUMBA:
            st = steps if isinstance(steps, np.ndarray) and steps.dtype == np.float64 else np.asarray(steps, np.float64)
            return _fan_edges_nb(y, float(h_ref), st, float(cfg.fan_max), False, float(cfg.fan_drop))
        drop = np.isnan(y) | (y < h_ref - cfg.fan_drop)
    else:
        raise ValueError(f"unknown fan_rule {cfg.fan_rule!r}")
    return np.where(drop.any(1), np.asarray(steps)[np.argmax(drop, 1)], cfg.fan_max)


def feature_names(extractor: FeatureExtractor) -> list:
    names = []
    for n, k in extractor.layout():
        names += [n] if k == 1 else [f"{n}[{i}]" for i in range(k)]
    return names
