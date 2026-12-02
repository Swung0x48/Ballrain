"""Reference paths for progress features and SR rewards (docs/observations.md, "参考路径").

Two sources, one class (ReferencePath: points P[i] with a sector label per point, arc length cum[i]):
  tas         a TAS trajectory of the level (the fastest completing record of the dataset), resampled by arc
              length; a small committed asset benchmarks/refpaths/L<nn>.npz built by
              scripts/build_refpaths.py (build_tas_path). The default (FeatureConfig.path_source="tas").
  checkpoints the polyline start -> checkpoints -> airship (the "sector line"), from the level message:
              start      ResetPoints[0] position (fallback: PS_FourFlames_MF)
              checkpoint Checkpoints[k] matrix position, k = 0..n-1 (sector k+1 ends there)
              end        the airship platform (LevelData.physical_position("PE_Balloon_Platform"): world bbox
                         centre of its collision meshes; the ENTS matrix has it parked at the origin)
A TAS asset must match the running level (stored start and checkpoint positions): a level that has an asset
(or an explicit FeatureConfig.path_dir) but whose asset is missing, of another sha256 than
FeatureConfig.path_sha256 or not matching the level raises RouteError instead of quietly using another line
(r6: an absolute path_dir of the learner machine did not exist on the retail machine, and the retail workers
ran on the checkpoint polyline). Levels without a completing TAS record (9, 13 in tas-v1) have no asset and use
the polyline; so does path_source="checkpoints" (e.g. the toy level of ballrain.fakegame).
path_dir is stored repo-relative (resolve_path_dir resolves it against the repo root of this checkout); an
absolute path_dir that does not exist here is refused.

Projection (PathFollower) keeps continuity: it searches a window [s_prev - back, s_prev + ahead] of arc
length around the previous projection, restricted to the arc range of the current sector (plus a margin).
Fallback ("reacquire"): when the best point of the whole sector range is closer than the windowed best by
more than reacquire units (the ball left the line, e.g. fell to a lower part of the route), or when there is
no previous projection (episode start, respawn, TAS hand-over) or the window is empty, the sector-range best
is used and the result is flagged jump=True (the SR progress reward pays the jump like any step by default,
RewardConfig.pay_jumps; with pay_jumps=False it pays nothing for that step).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

try:
    if os.environ.get("BALLRAIN_NO_NUMBA"):
        raise ImportError("disabled")
    import numba
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - depends on the environment
    numba = None
    HAVE_NUMBA = False


def _ss_right(a, v):
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        m = (lo + hi) >> 1
        if a[m] <= v:
            lo = m + 1
        else:
            hi = m
    return lo


def _ss_left(a, v):
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        m = (lo + hi) >> 1
        if a[m] < v:
            lo = m + 1
        else:
            hi = m
    return lo


def _nearest_slice_nb(px, py, pz, P, seg, L2, i0, i1):
    best_d2 = math.inf
    best_i = i0
    best_t = 0.0
    best_qx = P[i0, 0]
    best_qy = P[i0, 1]
    best_qz = P[i0, 2]
    for i in range(i0, i1):
        ax = P[i, 0]
        ay = P[i, 1]
        az = P[i, 2]
        dx = seg[i, 0]
        dy = seg[i, 1]
        dz = seg[i, 2]
        dot = ((px - ax) * dx + (py - ay) * dy) + (pz - az) * dz
        t = dot / L2[i]
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        qx = ax + dx * t
        qy = ay + dy * t
        qz = az + dz * t
        ex = px - qx
        ey = py - qy
        ez = pz - qz
        d2 = (ex * ex + ey * ey) + ez * ez
        if d2 < best_d2:
            best_d2 = d2
            best_i = i
            best_t = t
            best_qx = qx
            best_qy = qy
            best_qz = qz
    return best_i, best_t, best_qx, best_qy, best_qz, math.sqrt(best_d2)


def _seg_bounds_nb(cum, n_seg, s_lo, s_hi):
    i0 = _ss_right(cum, s_lo) - 1
    if i0 < 0:
        i0 = 0
    elif i0 > n_seg - 1:
        i0 = n_seg - 1
    i1 = _ss_left(cum, s_hi)
    if i1 < i0 + 1:
        i1 = i0 + 1
    elif i1 > n_seg:
        i1 = n_seg
    return i0, i1


def _project_nb(px, py, pz, P, seg, seg_len, L2, cum, lo, hi, has_prev, s_prev, back, ahead, reacquire):
    """Compiled ReferencePath.project returning (s, seg_i, t, qx, qy, qz, dist, mode_code).
    mode_code: 0=init, 1=window_empty, 2=window, 3=reacquire."""
    n_seg = seg.shape[0]
    if not has_prev:
        i0, i1 = _seg_bounds_nb(cum, n_seg, lo, hi)
        bi, bt, qx, qy, qz, dist = _nearest_slice_nb(px, py, pz, P, seg, L2, i0, i1)
        return cum[bi] + bt * seg_len[bi], bi, bt, qx, qy, qz, dist, 0
    wlo = lo if lo > s_prev - back else s_prev - back
    whi = hi if hi < s_prev + ahead else s_prev + ahead
    if whi <= wlo:
        i0, i1 = _seg_bounds_nb(cum, n_seg, lo, hi)
        bi, bt, qx, qy, qz, dist = _nearest_slice_nb(px, py, pz, P, seg, L2, i0, i1)
        return cum[bi] + bt * seg_len[bi], bi, bt, qx, qy, qz, dist, 1
    wi0, wi1 = _seg_bounds_nb(cum, n_seg, wlo, whi)
    wi, wt, wqx, wqy, wqz, wdist = _nearest_slice_nb(px, py, pz, P, seg, L2, wi0, wi1)
    if wdist <= reacquire:
        return cum[wi] + wt * seg_len[wi], wi, wt, wqx, wqy, wqz, wdist, 2
    gi0, gi1 = _seg_bounds_nb(cum, n_seg, lo, hi)
    gi, gt, gqx, gqy, gqz, gdist = _nearest_slice_nb(px, py, pz, P, seg, L2, gi0, gi1)
    if wdist <= gdist + reacquire:
        return cum[wi] + wt * seg_len[wi], wi, wt, wqx, wqy, wqz, wdist, 2
    return cum[gi] + gt * seg_len[gi], gi, gt, gqx, gqy, gqz, gdist, 3


def _points_at_nb(cum, P, seg, seg_len, length, s_vals):
    n = s_vals.shape[0]
    n_seg = seg.shape[0]
    out = np.empty((n, 3), np.float64)
    for k in range(n):
        s = s_vals[k]
        if s < 0.0:
            s = 0.0
        elif s > length:
            s = length
        i = _ss_right(cum, s) - 1
        if i < 0:
            i = 0
        elif i > n_seg - 1:
            i = n_seg - 1
        sl = seg_len[i]
        t = (s - cum[i]) / sl if sl > 0.0 else 0.0
        out[k, 0] = P[i, 0] + seg[i, 0] * t
        out[k, 1] = P[i, 1] + seg[i, 1] * t
        out[k, 2] = P[i, 2] + seg[i, 2] * t
    return out


def _points_ahead_nb(cum, P, seg, seg_len, length, s0, k_cnt, spacing):
    n_seg = seg.shape[0]
    out = np.empty((k_cnt, 3), np.float64)
    for j in range(k_cnt):
        s = s0 + spacing * (j + 1)
        if s < 0.0:
            s = 0.0
        elif s > length:
            s = length
        i = _ss_right(cum, s) - 1
        if i < 0:
            i = 0
        elif i > n_seg - 1:
            i = n_seg - 1
        sl = seg_len[i]
        t = (s - cum[i]) / sl if sl > 0.0 else 0.0
        out[j, 0] = P[i, 0] + seg[i, 0] * t
        out[j, 1] = P[i, 1] + seg[i, 1] * t
        out[j, 2] = P[i, 2] + seg[i, 2] * t
    return out


def _interp1_nb(x, xp, fp):
    n = xp.shape[0]
    if x <= xp[0]:
        return fp[0]
    if x >= xp[n - 1]:
        return fp[n - 1]
    i = _ss_right(xp, x) - 1
    if i < 0:
        i = 0
    elif i > n - 2:
        i = n - 2
    dx = xp[i + 1] - xp[i]
    if dx == 0.0:
        return fp[i]
    slope = (fp[i + 1] - fp[i]) / dx
    return slope * (x - xp[i]) + fp[i]


def _speed_at_nb(cum, t_ms, length, s, half):
    a = 0.0 if s - half < 0.0 else s - half
    b = length if s + half > length else s + half
    ta = _interp1_nb(a, cum, t_ms)
    tb = _interp1_nb(b, cum, t_ms)
    dt = tb - ta
    if dt < 1e-6:
        dt = 1e-6
    return (b - a) / dt * 1000.0


def _speeds_at_nb(cum, t_ms, length, s, offsets, half, out):
    for j in range(offsets.shape[0]):
        out[j] = _speed_at_nb(cum, t_ms, length, s + offsets[j], half)


if HAVE_NUMBA:
    _ss_right = numba.njit(cache=True, nogil=True)(_ss_right)
    _ss_left = numba.njit(cache=True, nogil=True)(_ss_left)
    _nearest_slice_nb = numba.njit(cache=True, nogil=True)(_nearest_slice_nb)
    _seg_bounds_nb = numba.njit(cache=True, nogil=True)(_seg_bounds_nb)
    _project_nb = numba.njit(cache=True, nogil=True)(_project_nb)
    _points_at_nb = numba.njit(cache=True, nogil=True)(_points_at_nb)
    _points_ahead_nb = numba.njit(cache=True, nogil=True)(_points_ahead_nb)
    _interp1_nb = numba.njit(cache=True, nogil=True)(_interp1_nb)
    _speed_at_nb = numba.njit(cache=True, nogil=True)(_speed_at_nb)
    _speeds_at_nb = numba.njit(cache=True, nogil=True)(_speeds_at_nb)

_PROJECT_MODES = ("init", "window_empty", "window", "reacquire")

START_NAMES = ("PS_FourFlames_MF",)
AIRSHIP_NAMES = ("PE_Balloon_Platform", "PE_Balloon_MF")
REPO_ROOT = Path(__file__).resolve().parents[1]
REFPATH_DIR = REPO_ROOT / "benchmarks" / "refpaths"
REFPATH_VERSION = 1
MATCH_TOL = 1.0  # stored start / checkpoint positions must match the level within this (units)


# entity name a synthetic level (ballrain.fakegame's toy road) carries: such a level has no reference asset even
# when its level number has one, and uses the checkpoint polyline (real levels never carry it)
SYNTHETIC_LEVEL_MARKER = "Ballrain_SyntheticLevel"


def is_synthetic_level(tracker) -> bool:
    return SYNTHETIC_LEVEL_MARKER in getattr(tracker.level, "by_name", {})


class RouteError(RuntimeError):
    """The reference line a configuration asks for cannot be used (it is never replaced by another line)."""


def _is_abs(path_dir) -> bool:
    """Absolute on any platform (a Mac path is absolute on Windows too: it must never be joined to the repo root)."""
    from pathlib import PurePosixPath, PureWindowsPath
    t = str(path_dir)
    return PurePosixPath(t).is_absolute() or PureWindowsPath(t).is_absolute() or t.startswith(("/", "\\"))


def resolve_path_dir(path_dir) -> Path:
    """FeatureConfig.path_dir -> directory: None = benchmarks/refpaths, relative = against the repo root of this
    checkout, absolute = as is (must exist: another machine's absolute path is refused)."""
    if path_dir is None or str(path_dir) == "":
        return REFPATH_DIR
    p = Path(str(path_dir))
    if not _is_abs(path_dir):
        return REPO_ROOT / p
    if not p.is_dir():
        raise RouteError(f"path_dir {str(path_dir)!r} does not exist on this machine (absolute paths do not travel "
                         f"between machines: store it repo-relative, e.g. runtime/refpaths-alt)")
    return p


def portable_path_dir(path_dir) -> str | None:
    """path_dir as a configuration should store it: repo-relative with forward slashes (an absolute directory
    inside this checkout is converted; one outside it is refused)."""
    if path_dir is None or str(path_dir) == "":
        return None
    p = Path(str(path_dir))
    if not _is_abs(path_dir):
        return p.as_posix()
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        raise RouteError(f"path_dir {str(path_dir)!r} is outside the repo; other machines could not resolve it") from None


def migrate_path_dir(path_dir):
    """Configurations from before the fix (r5, r6) stored the learner machine's absolute path_dir: a path that does
    not exist here and whose tail is runtime/... or benchmarks/... maps to that repo-relative place (the asset's
    sha256 is checked when the configuration has one). Anything else is returned unchanged."""
    import re
    if path_dir is None or not _is_abs(path_dir) or Path(str(path_dir)).is_dir():
        return path_dir
    m = re.search(r"[\\/]((?:runtime|benchmarks)[\\/].+)$", str(path_dir))
    return m.group(1).replace("\\", "/") if m else path_dir


def _matrix_pos(v):
    if isinstance(v, np.ndarray) and v.shape == (4, 4):
        return v[3, :3].astype(np.float64)
    return None


def level_anchors(tracker) -> dict:
    """Start, checkpoint and airship positions of the running level (None where unknown)."""
    arr, lvl = tracker.arrays, tracker.level
    start = _matrix_pos(arr.get("ResetPoints", 0, 0))
    if start is None:
        for n in START_NAMES:
            start = lvl.entity_position(n)
            if start is not None:
                break
    cps = []
    for r in range(arr.rows("Checkpoints")):
        p = None
        for c in range(2):
            p = _matrix_pos(arr.get("Checkpoints", r, c))
            if p is not None:
                break
        if p is not None:
            cps.append(p)
    end = None
    for n in AIRSHIP_NAMES:
        end = lvl.physical_position(n)
        if end is not None:
            break
    return {"start": start, "checkpoints": cps, "airship": end}


class ReferencePath:
    """Polyline P (n,3) with a sector label per point. Segment i (P[i] -> P[i+1]) belongs to sector
    seg_sector[i] = point_sector[i+1]."""

    def __init__(self, points, point_sector=None, source: str = "custom", meta: dict | None = None, t_ms=None):
        self.P = np.asarray(points, np.float64).reshape(-1, 3)
        # game time (ms from the first control frame) at which the source trajectory passed each point (TAS lines,
        # f6 reference speed); None for polylines and assets built before it
        self.t_ms = None if t_ms is None else np.asarray(t_ms, np.float64).reshape(-1)
        self._speed = None
        if len(self.P) < 2:
            raise ValueError("a reference path needs at least two points")
        self.point_sector = (np.r_[1, np.arange(1, len(self.P))] if point_sector is None
                             else np.asarray(point_sector, np.int64))
        self.seg = self.P[1:] - self.P[:-1]
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.L2 = np.where(self.seg_len == 0, 1.0, self.seg_len ** 2)
        self.cum = np.r_[0.0, np.cumsum(self.seg_len)]
        self.length = float(self.cum[-1])
        self.seg_sector = self.point_sector[1:]
        self.n_sectors = int(self.point_sector.max())
        self.source = source
        self.meta = dict(meta or {})
        # arc range of every sector: from the start of its first segment to the end of its last segment
        self.sector_range = {}
        for s in np.unique(self.seg_sector):
            idx = np.flatnonzero(self.seg_sector == s)
            self.sector_range[int(s)] = (float(self.cum[idx[0]]), float(self.cum[idx[-1] + 1]))
        self._min_sec = min(self.sector_range) if self.sector_range else 0
        self._max_sec = max(self.sector_range) if self.sector_range else 0
        # horizontal tangent per segment, smoothed over +-tangent_span of arc length
        self._tan = self._tangents(self.meta.get("tangent_span", 0.0))

    # construction ---------------------------------------------------------------------------
    @classmethod
    def from_tracker(cls, tracker):
        """The checkpoint polyline (start -> checkpoints -> airship)."""
        a = level_anchors(tracker)
        if a["start"] is None:
            return None
        pts = [a["start"]] + list(a["checkpoints"])
        if a["airship"] is not None:
            pts.append(a["airship"])
        if len(pts) < 2:
            return None
        return cls(pts, np.r_[1, np.arange(1, len(pts))], source="checkpoints")

    @classmethod
    def load(cls, path) -> "ReferencePath":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        t = z["t_ms"].astype(np.float64) if "t_ms" in z.files else None
        return cls(z["points"].astype(np.float64), z["sector"].astype(np.int64), source="tas", meta=meta, t_ms=t)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.t_ms is None else {"t_ms": self.t_ms.astype(np.float64)}
        np.savez_compressed(path, points=self.P.astype(np.float32), sector=self.point_sector.astype(np.uint8),
                            meta=np.array(json.dumps(self.meta, sort_keys=True)), **extra)

    def _tangents(self, span: float) -> np.ndarray:
        n = len(self.seg)
        mid = 0.5 * (self.cum[:-1] + self.cum[1:])
        if span > 0:
            a = np.array([self.point_at(s) for s in np.clip(mid - span, 0, self.length)])
            b = np.array([self.point_at(s) for s in np.clip(mid + span, 0, self.length)])
            d = b - a
        else:
            d = self.seg.copy()
        d[:, 1] = 0
        ln = np.linalg.norm(d, axis=1)
        out = np.zeros((n, 3))
        last = np.array([0.0, 0.0, 1.0])
        for i in range(n):  # carry the last good direction over vertical / zero-length parts
            if ln[i] > 1e-6:
                last = d[i] / ln[i]
            out[i] = last
        return out

    # queries ----------------------------------------------------------------------------------
    def arc_window(self, sector: int | None, margin: float) -> tuple[float, float]:
        if sector is None or not self.sector_range:
            return 0.0, self.length
        s = int(sector)
        if s < self._min_sec:
            s = self._min_sec
        elif s > self._max_sec:
            s = self._max_sec
        r = self.sector_range.get(s)
        if r is None:
            return 0.0, self.length
        lo, hi = r
        a = lo - margin
        b = hi + margin
        return (0.0 if a < 0.0 else a), (self.length if b > self.length else b)

    def _segment_bounds(self, s_lo: float, s_hi: float) -> tuple[int, int]:
        if HAVE_NUMBA:
            return _seg_bounds_nb(self.cum, len(self.seg), float(s_lo), float(s_hi))
        i0 = int(np.clip(np.searchsorted(self.cum, s_lo, side="right") - 1, 0, len(self.seg) - 1))
        i1 = int(np.clip(np.searchsorted(self.cum, s_hi, side="left"), i0 + 1, len(self.seg)))
        return i0, i1

    def _segments(self, s_lo: float, s_hi: float) -> np.ndarray:
        i0, i1 = self._segment_bounds(s_lo, s_hi)
        return np.arange(i0, i1)

    def _nearest_slice(self, p: np.ndarray, i0: int, i1: int) -> dict:
        if HAVE_NUMBA:
            bi, bt, qx, qy, qz, dist = _nearest_slice_nb(
                float(p[0]), float(p[1]), float(p[2]), self.P, self.seg, self.L2, i0, i1)
            return {"s": float(self.cum[bi] + bt * self.seg_len[bi]), "seg": int(bi), "t": float(bt),
                    "point": np.array([qx, qy, qz], np.float64), "tangent": self._tan[bi], "dist": float(dist),
                    "sector": int(self.seg_sector[bi])}
        A = self.P[i0:i1]
        d = self.seg[i0:i1]
        t = np.clip(((p - A) * d).sum(1) / self.L2[i0:i1], 0.0, 1.0)
        diff = p - (A + d * t[:, None])
        dist2 = (diff * diff).sum(1)
        k = int(np.argmin(dist2))
        i = i0 + k
        return {"s": float(self.cum[i] + t[k] * self.seg_len[i]), "seg": i, "t": float(t[k]),
                "point": A[k] + d[k] * t[k], "tangent": self._tan[i], "dist": float(math.sqrt(dist2[k])),
                "sector": int(self.seg_sector[i])}

    def nearest(self, p, cand: np.ndarray) -> dict:
        p = np.asarray(p, np.float64)
        A = self.P[cand]
        d = self.seg[cand]
        t = np.clip(((p - A) * d).sum(1) / self.L2[cand], 0, 1)
        Q = A + d * t[:, None]
        dist = np.linalg.norm(p - Q, axis=1)
        k = int(np.argmin(dist))
        i = int(cand[k])
        return {"s": float(self.cum[i] + t[k] * self.seg_len[i]), "seg": i, "t": float(t[k]), "point": Q[k],
                "tangent": self._tan[i], "dist": float(dist[k]), "sector": int(self.seg_sector[i])}

    def project(self, p, sector: int | None = None, s_prev: float | None = None, back: float = 10.0,
                ahead: float = 30.0, margin: float = 20.0, reacquire: float = 5.0) -> dict:
        """Projection of p with continuity (see the module docstring). Returns dict(s, seg, t, point,
        tangent (horizontal unit), dist, sector, jump, mode)."""
        lo, hi = self.arc_window(sector, margin)
        if HAVE_NUMBA:
            s_val, bi, bt, qx, qy, qz, dist, mc = _project_nb(
                float(p[0]), float(p[1]), float(p[2]), self.P, self.seg, self.seg_len, self.L2, self.cum,
                lo, hi, s_prev is not None, 0.0 if s_prev is None else float(s_prev),
                float(back), float(ahead), float(reacquire))
            bi = int(bi)
            return {"s": float(s_val), "seg": bi, "t": float(bt),
                    "point": np.array([qx, qy, qz], np.float64), "tangent": self._tan[bi], "dist": float(dist),
                    "sector": int(self.seg_sector[bi]), "jump": mc != 2, "mode": _PROJECT_MODES[mc]}
        p = np.asarray(p, np.float64)
        if s_prev is None:
            glob = self._nearest_slice(p, *self._segment_bounds(lo, hi))
            glob.update(jump=True, mode="init")
            return glob
        wlo, whi = max(lo, s_prev - back), min(hi, s_prev + ahead)
        if whi <= wlo:
            glob = self._nearest_slice(p, *self._segment_bounds(lo, hi))
            glob.update(jump=True, mode="window_empty")
            return glob
        win = self._nearest_slice(p, *self._segment_bounds(wlo, whi))
        # Since glob["dist"] >= 0, win["dist"] <= reacquire guarantees win["dist"] <= glob["dist"] + reacquire.
        if win["dist"] <= reacquire:
            win.update(jump=False, mode="window")
            return win
        glob = self._nearest_slice(p, *self._segment_bounds(lo, hi))
        if win["dist"] <= glob["dist"] + reacquire:
            win.update(jump=False, mode="window")
            return win
        glob.update(jump=True, mode="reacquire")
        return glob

    def point_at(self, s: float) -> np.ndarray:
        s = float(s)
        s = 0.0 if s < 0 else (float(self.length) if s > self.length else s)  # np.clip without the call (nan stays nan)
        i = min(max(int(np.searchsorted(self.cum, s, side="right")) - 1, 0), len(self.seg) - 1)
        t = (s - self.cum[i]) / self.seg_len[i] if self.seg_len[i] > 0 else 0.0
        return self.P[i] + self.seg[i] * t

    def speed_at(self, s: float, half: float = 2.5) -> float | None:
        """Speed (units / s) of the source trajectory along the line at arc s: arc over game time across
        [s - half, s + half]. None without t_ms."""
        if self.t_ms is None:
            return None
        if HAVE_NUMBA:
            return float(_speed_at_nb(self.cum, self.t_ms, self.length, float(s), float(half)))
        a, b = max(0.0, s - half), min(self.length, s + half)
        ta, tb = np.interp([a, b], self.cum, self.t_ms)
        return float((b - a) / max(tb - ta, 1e-6) * 1000.0)

    def speeds_at(self, s: float, offsets: np.ndarray, out: np.ndarray, half: float = 2.5) -> None:
        """Fill out[j] = speed_at(s + offsets[j]) / 1.0 (0 when t_ms is None)."""
        if self.t_ms is None:
            out[:] = 0.0
            return
        if HAVE_NUMBA:
            _speeds_at_nb(self.cum, self.t_ms, self.length, float(s), offsets, float(half), out)
            return
        for j in range(len(offsets)):
            out[j] = self.speed_at(s + float(offsets[j]), half) or 0.0

    def points_at(self, s: float, offsets) -> np.ndarray:
        """Points at arc s + offset for each offset (clamped to the line)."""
        if HAVE_NUMBA:
            off = offsets if isinstance(offsets, np.ndarray) and offsets.dtype == np.float64 else np.asarray(offsets, np.float64)
            return _points_at_nb(self.cum, self.P, self.seg, self.seg_len, self.length, float(s) + off)
        return np.array([self.point_at(s + float(o)) for o in offsets]).reshape(-1, 3)

    def points_ahead(self, s: float, k: int, spacing: float) -> np.ndarray:
        """k points at arc length s + spacing, s + 2 spacing, ... (the end point repeated past the end)."""
        if HAVE_NUMBA:
            return _points_ahead_nb(self.cum, self.P, self.seg, self.seg_len, self.length, float(s), int(k), float(spacing))
        return np.array([self.point_at(s + spacing * (j + 1)) for j in range(k)]).reshape(k, 3)

    def next_nodes(self, seg: int, k: int) -> np.ndarray:
        """The next k path points after segment seg (the end point repeated past the end)."""
        idx = np.minimum(np.arange(seg + 1, seg + 1 + k), len(self.P) - 1)
        return self.P[idx]


class PathFollower:
    """Stateful projection along one ReferencePath (one per episode; reset() at every episode start,
    respawn and hand-over)."""

    def __init__(self, path: ReferencePath, **kw):
        self.path = path
        self.kw = kw
        self.s_prev: float | None = None

    def reset(self) -> None:
        self.s_prev = None

    def update(self, p, sector: int | None) -> dict:
        r = self.path.project(p, sector, self.s_prev, **self.kw)
        self.s_prev = r["s"]
        return r


# ------------------------------------------------------------------------------- TAS reference lines

def asset_path(level: int, root=None) -> Path:
    return Path(root or REFPATH_DIR) / f"L{int(level):02d}.npz"


def anchors_match(meta: dict, anchors: dict, tol: float = MATCH_TOL) -> bool:
    if anchors["start"] is None or meta.get("start") is None:
        return False
    if np.linalg.norm(np.asarray(meta["start"]) - anchors["start"]) > tol:
        return False
    cps = meta.get("checkpoints", [])
    if len(cps) != len(anchors["checkpoints"]):
        return False
    return all(np.linalg.norm(np.asarray(a) - b) <= tol for a, b in zip(cps, anchors["checkpoints"]))


_ASSET_CACHE: dict = {}


def file_sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def anchors_ready(meta: dict, anchors: dict) -> bool:
    """The level data has a start and at least as many checkpoints as the asset (before that, nothing to compare)."""
    return anchors["start"] is not None and len(anchors["checkpoints"]) >= len(meta.get("checkpoints", []))


def load_tas_path(level: int, tracker=None, root=None, strict: bool = False, sha256: str | None = None):
    """The TAS reference line of a level from <root>/L<nn>.npz (root: FeatureConfig.path_dir, see
    resolve_path_dir), or None (no asset, or the tracker's level does not match the stored start / checkpoints).
    strict: a missing asset raises RouteError when root was given explicitly, a level whose data is complete but
    does not match the asset raises (None only while the level data is incomplete). A sha256 other than `sha256`
    always raises."""
    p = asset_path(level, resolve_path_dir(root))
    if not p.is_file():
        if strict and root not in (None, ""):
            raise RouteError(f"reference line {p} missing (path_dir {root!r})")
        return None
    key = (str(p), p.stat().st_mtime_ns)
    hit = _ASSET_CACHE.get(key)
    if hit is None:
        hit = (ReferencePath.load(p), file_sha256(p))
        _ASSET_CACHE[key] = hit
    path, sha = hit
    if sha256 and sha != sha256:
        raise RouteError(f"reference line {p} has sha256 {sha[:12]}..., the configuration expects {sha256[:12]}...")
    if tracker is not None:
        anchors = level_anchors(tracker)
        if not anchors_match(path.meta, anchors):
            if strict and anchors_ready(path.meta, anchors):
                raise RouteError(f"reference line {p} does not match the running level {level} (start / checkpoints)")
            return None
    return path


def build_tas_path(pos, sector, delta_ms, spacing: float = 0.5, time_sigma_ms: float = 40.0,
                   tangent_span: float = 2.0, meta: dict | None = None) -> ReferencePath:
    """Reference line from a trajectory: per-frame ball positions (frames with control only; nan rows are
    bridged), sector per frame and frame deltas. The positions are smoothed in time (Gaussian, sigma
    time_sigma_ms; removes bounce jitter so that a bouncing ball does not add arc length), then resampled at
    `spacing` units of arc length. The sector of a resampled point is the sector of the frame it came from."""
    pos = np.asarray(pos, np.float64)
    sector = np.asarray(sector, np.int64)
    ok = ~np.isnan(pos).any(1)
    pos, sector = pos[ok], sector[ok]
    t = np.cumsum(np.asarray(delta_ms, np.float64)[ok])
    if time_sigma_ms > 0:
        # Gaussian in time (frames may have different deltas): weights on the time axis
        sm = np.empty_like(pos)
        w = 4 * time_sigma_ms
        j0 = np.searchsorted(t, t - w)
        j1 = np.searchsorted(t, t + w, side="right")
        for i in range(len(t)):
            a, b = j0[i], j1[i]
            g = np.exp(-0.5 * ((t[a:b] - t[i]) / time_sigma_ms) ** 2)
            sm[i] = (g[:, None] * pos[a:b]).sum(0) / g.sum()
        sm[0], sm[-1] = pos[0], pos[-1]
        pos = sm
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(d)]
    keep = np.r_[True, d > 1e-9]
    cum, pos, sector = cum[keep], pos[keep], sector[keep]
    s_new = np.arange(0.0, cum[-1], spacing)
    if cum[-1] - s_new[-1] > 1e-6:
        s_new = np.r_[s_new, cum[-1]]
    P = np.stack([np.interp(s_new, cum, pos[:, k]) for k in range(3)], 1)
    t_new = np.interp(s_new, cum, t[keep] - t[0])  # game time at each resampled point (f6 reference speed)
    idx = np.clip(np.searchsorted(cum, s_new, side="right") - 1, 0, len(cum) - 1)
    sec = np.maximum.accumulate(sector[idx])  # sectors never go back along the line
    m = dict(meta or {})
    m.update(version=REFPATH_VERSION, spacing=spacing, time_sigma_ms=time_sigma_ms, tangent_span=tangent_span)
    return ReferencePath(P, sec, source="tas", meta=m, t_ms=t_new)


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
