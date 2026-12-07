"""Conformal coplanar triangle merging and boundary simplification.

Fuses Ballistics' coplanar patch flood-filling and boundary preservation into a
pure-NumPy conformal mesh simplifier:

1. Exact-tolerance vertex welding (two-pass spatial grid + union-find).
2. Coplanar connected-component flood fill across manifold (degree-2) interior
   edges within the same owner/group, enforcing normal alignment, plane
   distance, and vertical-error bounds.
3. Directed boundary-loop extraction (outer boundaries + holes) preserving exact
   non-manifold creases, sharp edges, and T-junctions.
4. Global conformal collinear boundary simplification: only vertices of degree 2
   in the global crease/boundary skeleton graph are collapsed, updating all
   incident patches simultaneously so zero T-junctions are introduced and
   walkable BoundaryEdges remain intact.
5. Exact 2D hole bridging and quality-scored ear-clipping triangulation, with
   per-patch area/orientation validation and fallback to raw triangles.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConformalMesh:
    """Result of conformal_merge_mesh."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    owner: np.ndarray
    N: np.ndarray
    stats: dict = field(default_factory=dict)


def _weld_vertices(pts: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Weld 3D points within `tol` using a two-pass spatial hash + union-find.

    Pass 1 deduplicates tightly clustered vertices (within < 0.25 * tol) via
    vectorized integer quantization so Pass 2 only checks ~1/4 as many unique
    representatives across spatial grid neighbor cells. Representative
    coordinates keep an exact original vertex position (no averaging drift).
    """
    n = len(pts)
    if n == 0:
        return np.zeros((0, 3), np.float64), np.zeros(0, np.int64)
    if tol <= 0.0:
        uniq, idx, inv = np.unique(pts, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(idx)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return np.ascontiguousarray(pts[idx[order]], np.float64), np.ascontiguousarray(rank[inv], np.int64)

    # Pass 1: fast tight quantization (< 0.25 * tol)
    q_step = tol * 0.25
    qkey = np.round(pts / q_step).astype(np.int64)
    _, first_idx, inv1 = np.unique(qkey, axis=0, return_index=True, return_inverse=True)
    # Sort representatives by original vertex index for deterministic selection
    order = np.argsort(first_idx)
    rank1 = np.empty_like(order)
    rank1[order] = np.arange(len(order), dtype=np.int64)
    inv1 = rank1[inv1]
    rep_pts = pts[first_idx[order]]
    m = len(rep_pts)

    # Pass 2: spatial grid hash on representatives with cell = tol (check +half neighbors)
    cell = tol
    g = np.floor(rep_pts / cell).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    gx_arr, gy_arr, gz_arr = g[:, 0].tolist(), g[:, 1].tolist(), g[:, 2].tolist()
    for i in range(m):
        buckets[(gx_arr[i], gy_arr[i], gz_arr[i])].append(i)

    par = list(range(m))

    def find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    tol2 = tol * tol
    rx, ry, rz = rep_pts[:, 0].tolist(), rep_pts[:, 1].tolist(), rep_pts[:, 2].tolist()
    half_offsets = (
        (0, 0, 1), (0, 1, -1), (0, 1, 0), (0, 1, 1),
        (1, -1, -1), (1, -1, 0), (1, -1, 1),
        (1, 0, -1), (1, 0, 0), (1, 0, 1),
        (1, 1, -1), (1, 1, 0), (1, 1, 1),
    )

    for (cx, cy, cz), idxs in buckets.items():
        k_len = len(idxs)
        if k_len > 1:
            for a_i in range(k_len):
                ia = idxs[a_i]
                ax, ay, az = rx[ia], ry[ia], rz[ia]
                for b_i in range(a_i + 1, k_len):
                    ib = idxs[b_i]
                    ra, rb = find(ia), find(ib)
                    if ra == rb:
                        continue
                    dx = rx[ib] - ax
                    dy = ry[ib] - ay
                    dz = rz[ib] - az
                    if dx * dx + dy * dy + dz * dz <= tol2:
                        if ra < rb:
                            par[rb] = ra
                        else:
                            par[ra] = rb
        for ox, oy, oz in half_offsets:
            nbr = buckets.get((cx + ox, cy + oy, cz + oz))
            if nbr is None:
                continue
            for ia in idxs:
                ax, ay, az = rx[ia], ry[ia], rz[ia]
                for ib in nbr:
                    ra, rb = find(ia), find(ib)
                    if ra == rb:
                        continue
                    dx = rx[ib] - ax
                    dy = ry[ib] - ay
                    dz = rz[ib] - az
                    if dx * dx + dy * dy + dz * dz <= tol2:
                        if ra < rb:
                            par[rb] = ra
                        else:
                            par[ra] = rb

    roots: dict[int, int] = {}
    out_V = []
    inv2 = np.empty(m, np.int64)
    for i in range(m):
        r = find(i)
        vid = roots.get(r)
        if vid is None:
            vid = len(out_V)
            roots[r] = vid
            out_V.append(rep_pts[r])
        inv2[i] = vid

    return np.ascontiguousarray(out_V, np.float64), np.ascontiguousarray(inv2[inv1], np.int64)


def _plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal right-handed 2D basis (u, v) in the plane with normal n (u x v = n)."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v


def _poly_area2(pts2: np.ndarray, loop: list[int]) -> float:
    p = pts2[loop]
    x, y = p[:, 0], p[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_tri2(px: float, py: float, ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    c1 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    c2 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
    c3 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
    return (c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12) or (c1 <= 1e-12 and c2 <= 1e-12 and c3 <= 1e-12)


def _point_in_poly2(px: float, py: float, pts2: np.ndarray, loop: list[int]) -> bool:
    inside = False
    n = len(loop)
    for i in range(n):
        ax, ay = float(pts2[loop[i], 0]), float(pts2[loop[i], 1])
        bx, by = float(pts2[loop[(i + 1) % n], 0]), float(pts2[loop[(i + 1) % n], 1])
        if ((ay > py) != (by > py)) and (px < (bx - ax) * (py - ay) / (by - ay) + ax):
            inside = not inside
    return inside


def _bridge_holes(pts2: np.ndarray, outer: list[int], holes: list[list[int]]) -> list[int] | None:
    """Splice CW holes into a CCW outer loop using mutually visible bridges."""
    if not holes:
        return list(outer)
    poly = list(outer)
    hole_order = sorted(holes, key=lambda h: max(float(pts2[vid, 0]) for vid in h), reverse=True)
    for h in hole_order:
        m_idx = max(range(len(h)), key=lambda k: (float(pts2[h[k], 0]), float(pts2[h[k], 1])))
        mx, my = float(pts2[h[m_idx], 0]), float(pts2[h[m_idx], 1])
        best_x = float("inf")
        best_edge = -1
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            ax, ay = float(pts2[a, 0]), float(pts2[a, 1])
            bx, by = float(pts2[b, 0]), float(pts2[b, 1])
            if (ay <= my <= by or by <= my <= ay) and abs(by - ay) > 1e-12:
                t = (my - ay) / (by - ay)
                ix = ax + t * (bx - ax)
                if ix >= mx - 1e-12 and ix < best_x:
                    best_x = ix
                    best_edge = i
            elif abs(ay - my) <= 1e-12 and ax >= mx - 1e-12 and ax < best_x:
                best_x = ax
                best_edge = i
        if best_edge < 0:
            return None
        ea = poly[best_edge]
        eb = poly[(best_edge + 1) % n]
        p_idx = best_edge if pts2[ea, 0] >= pts2[eb, 0] else (best_edge + 1) % n
        pv = poly[p_idx]
        px, py = float(pts2[pv, 0]), float(pts2[pv, 1])
        best_dist2 = (px - mx) ** 2 + (py - my) ** 2
        chosen_idx = p_idx
        for i in range(n):
            vi = poly[i]
            if vi == pv:
                continue
            vx, vy = float(pts2[vi, 0]), float(pts2[vi, 1])
            if _point_in_tri2(vx, vy, mx, my, best_x, my, px, py):
                d2 = (vx - mx) ** 2 + (vy - my) ** 2
                if d2 < best_dist2 - 1e-12:
                    best_dist2 = d2
                    chosen_idx = i
        h_rot = h[m_idx:] + h[:m_idx] + [h[m_idx]]
        poly = poly[: chosen_idx + 1] + h_rot + [poly[chosen_idx]] + poly[chosen_idx + 1 :]
    return poly


def _ear_clip(pts2: np.ndarray, loop: list[int]) -> list[tuple[int, int, int]] | None:
    """Quality-scored ear-clipping triangulation of a simple 2D CCW polygon."""
    if len(loop) < 3:
        return None
    if len(loop) == 3:
        return [(loop[0], loop[1], loop[2])]
    px = pts2[:, 0].tolist()
    py = pts2[:, 1].tolist()
    idx = list(loop)
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_guard = len(idx) * len(idx) + 10
    while len(idx) > 3 and guard < max_guard:
        guard += 1
        m = len(idx)
        best_k = -1
        best_score = -1.0
        for k in range(m):
            a = idx[(k - 1) % m]
            b = idx[k]
            c = idx[(k + 1) % m]
            ax, ay = px[a], py[a]
            bx, by = px[b], py[b]
            cx, cy = px[c], py[c]
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1e-12:
                continue
            inside = False
            for j in range(m):
                v = idx[j]
                if v == a or v == b or v == c:
                    continue
                vx, vy = px[v], py[v]
                if ((abs(vx - ax) < 1e-12 and abs(vy - ay) < 1e-12)
                        or (abs(vx - bx) < 1e-12 and abs(vy - by) < 1e-12)
                        or (abs(vx - cx) < 1e-12 and abs(vy - cy) < 1e-12)):
                    continue
                if _point_in_tri2(vx, vy, ax, ay, bx, by, cx, cy):
                    inside = True
                    break
            if inside:
                continue
            l1 = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
            l2 = ((cx - bx) ** 2 + (cy - by) ** 2) ** 0.5
            l3 = ((ax - cx) ** 2 + (ay - cy) ** 2) ** 0.5
            per = l1 + l2 + l3
            score = cross / (per * per + 1e-18)
            if score > best_score:
                best_score = score
                best_k = k
        if best_k < 0:
            return None
        a = idx[(best_k - 1) % m]
        b = idx[best_k]
        c = idx[(best_k + 1) % m]
        tris.append((a, b, c))
        idx.pop(best_k)
    if len(idx) == 3:
        ax, ay = px[idx[0]], py[idx[0]]
        bx, by = px[idx[1]], py[idx[1]]
        cx, cy = px[idx[2]], py[idx[2]]
        if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) > 1e-12:
            tris.append((idx[0], idx[1], idx[2]))
        elif not tris:
            return None
    return tris


def _triangulate_patch(P3: np.ndarray, n0: np.ndarray, tu: np.ndarray, tv: np.ndarray,
                       loops_local: list[list[int]]) -> list[tuple[int, int, int]] | None:
    """Triangulate one planar patch (handling single or multiple outer loops with holes)."""
    P2 = np.column_stack([(P3 - P3[0]) @ tu, (P3 - P3[0]) @ tv])
    areas = [_poly_area2(P2, lp) for lp in loops_local]
    outers = [(i, lp, a) for i, (lp, a) in enumerate(zip(loops_local, areas)) if a > 1e-12]
    holes = [(i, lp, a) for i, (lp, a) in enumerate(zip(loops_local, areas)) if a < -1e-12]
    if not outers:
        return None
    if len(outers) == 1:
        merged = _bridge_holes(P2, outers[0][1], [h[1] for h in holes])
        if merged is None:
            return None
        tris = _ear_clip(P2, merged)
        exp_area = sum(areas)
    else:
        # Nested outer islands: assign each hole to its smallest enclosing outer loop
        outers_sorted = sorted(outers, key=lambda item: item[2])  # smallest outer first
        assigned: dict[int, list[list[int]]] = {idx: [] for idx, _, _ in outers_sorted}
        for _, hlp, _ in holes:
            hx, hy = float(P2[hlp[0], 0]), float(P2[hlp[0], 1])
            placed = False
            for oidx, olp, _ in outers_sorted:
                if _point_in_poly2(hx, hy, P2, olp):
                    assigned[oidx].append(hlp)
                    placed = True
                    break
            if not placed:
                return None
        tris = []
        exp_area = sum(areas)
        for oidx, olp, _ in outers_sorted:
            merged = _bridge_holes(P2, olp, assigned[oidx])
            if merged is None:
                return None
            sub = _ear_clip(P2, merged)
            if sub is None:
                return None
            tris.extend(sub)

    if not tris:
        return None
    got_area = 0.0
    for ia, ib, ic in tris:
        ax, ay = float(P2[ia, 0]), float(P2[ia, 1])
        bx, by = float(P2[ib, 0]), float(P2[ib, 1])
        cx, cy = float(P2[ic, 0]), float(P2[ic, 1])
        got_area += (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(got_area - exp_area) > 1e-4 * max(1.0, abs(exp_area)):
        return None
    return tris


def _unpack_tris(tris, normals, owner) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(tris, "A") and hasattr(tris, "B") and hasattr(tris, "C"):
        A = np.asarray(tris.A, np.float64).reshape(-1, 3)
        B = np.asarray(tris.B, np.float64).reshape(-1, 3)
        C = np.asarray(tris.C, np.float64).reshape(-1, 3)
        if owner is None and hasattr(tris, "owner"):
            owner = tris.owner
        if normals is None and hasattr(tris, "N"):
            normals = tris.N
    elif isinstance(tris, tuple) and len(tris) == 3:
        A = np.asarray(tris[0], np.float64).reshape(-1, 3)
        B = np.asarray(tris[1], np.float64).reshape(-1, 3)
        C = np.asarray(tris[2], np.float64).reshape(-1, 3)
    else:
        arr = np.asarray(tris, np.float64).reshape(-1, 3, 3)
        A, B, C = arr[:, 0], arr[:, 1], arr[:, 2]

    n_in = len(A)
    if owner is None:
        ow = np.zeros(n_in, np.int64)
    else:
        ow = np.asarray(owner, np.int64).reshape(n_in)

    if normals is None:
        raw_n = np.cross(B - A, C - A)
        ln = np.linalg.norm(raw_n, axis=1)
        N = raw_n / np.where(ln > 0.0, ln, 1.0)[:, None]
    else:
        N = np.asarray(normals, np.float64).reshape(n_in, 3)
    return A, B, C, N, ow


def conformal_merge_mesh(
    tris,
    normals=None,
    *,
    owner=None,
    group_ids=None,
    weld_tol: float = 1e-5,
    cos_tol: float = 0.9995,
    plane_tol: float = 1.5e-5,
    edge_tol: float = 1e-5,
) -> ConformalMesh:
    """Merge coplanar connected triangles into minimal conformal polygons and re-triangulate.

    Parameters
    ----------
    tris:
        Either a `TriangleSet`-like object (`.A`, `.B`, `.C`), a `(A, B, C)` tuple,
        or an `(N, 3, 3)` float array of triangle vertices.
    normals:
        Optional `(N, 3)` unit face normals (computed if omitted).
    owner:
        Optional `(N,)` int64 entity owner IDs. Triangles with different owners
        are never merged.
    group_ids:
        Optional `(N,)` int/bool group tags (e.g., rail vs non-rail). Triangles
        with different group tags are never merged.
    weld_tol:
        Spatial welding tolerance for matching shared vertices.
    cos_tol:
        Minimum dot product between face normals in the same coplanar patch.
    plane_tol:
        Maximum perpendicular (and vertical, when `|n_y| > 1e-3`) deviation of any
        vertex in a patch from the seed triangle's plane.
    edge_tol:
        Maximum 3D point-to-segment deviation allowed when collapsing a degree-2
        collinear vertex along a patch boundary or crease.
    """
    t0 = time.perf_counter()
    A, B, C, N_in, ow = _unpack_tris(tris, normals, owner)
    n_in = len(A)
    if n_in == 0:
        z3 = np.zeros((0, 3), np.float64)
        z1 = np.zeros(0, np.int64)
        return ConformalMesh(z3, z3, z3, z1, z3, {
            "in_tris": 0, "out_tris": 0, "reduction": 1.0, "patches": 0,
            "merged_patches": 0, "collapsed_vertices": 0, "fallback_patches": 0,
            "degenerate_dropped": 0, "duplicate_dropped": 0, "time_s": 0.0,
        })

    grp = np.zeros(n_in, np.int64) if group_ids is None else np.asarray(group_ids, np.int64).reshape(n_in)

    # Filter geometrically degenerate triangles before welding
    cross_raw = np.cross(B - A, C - A)
    area2 = np.linalg.norm(cross_raw, axis=1)
    valid = area2 > 1e-12
    # Ensure unit normals from actual winding
    N = np.zeros_like(N_in)
    N[valid] = cross_raw[valid] / area2[valid, None]
    # Keep caller's normal orientation if provided (in case winding differs)
    if normals is not None:
        dot_n = np.einsum("ij,ij->i", N, N_in)
        flip_n = valid & (dot_n < 0.0)
        N[flip_n] = -N[flip_n]

    P_all = np.concatenate([A, B, C], axis=0)
    V, inv = _weld_vertices(P_all, float(weld_tol))
    F = inv.reshape(3, n_in).T

    # Drop welded-degenerate and exact-duplicate triangles (same welded vertices + owner + group)
    degen_dropped = 0
    dup_dropped = 0
    seen_tris: set[tuple[int, int, int, int, int]] = set()
    keep_tri = np.zeros(n_in, bool)
    for t in range(n_in):
        if not valid[t]:
            degen_dropped += 1
            continue
        a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
        if a == b or b == c or c == a:
            degen_dropped += 1
            continue
        s0, s1, s2 = sorted((a, b, c))
        tkey = (s0, s1, s2, int(ow[t]), int(grp[t]))
        if tkey in seen_tris:
            dup_dropped += 1
            continue
        seen_tris.add(tkey)
        keep_tri[t] = True

    # Build edge -> incident triangle list (manifold degree-2 edges only for merging)
    edge_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for t in range(n_in):
        if not keep_tri[t]:
            continue
        a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris[(u, v) if u < v else (v, u)].append(t)

    adj: dict[int, list[int]] = defaultdict(list)
    for tl in edge_tris.values():
        if len(tl) == 2:
            t0_i, t1_i = tl
            if ow[t0_i] == ow[t1_i] and grp[t0_i] == grp[t1_i]:
                adj[t0_i].append(t1_i)
                adj[t1_i].append(t0_i)

    # Coplanar flood-fill
    seen = np.zeros(n_in, bool)
    patches: list[list[int]] = []
    Ax, Ay, Az = A[:, 0].tolist(), A[:, 1].tolist(), A[:, 2].tolist()
    Bx, By, Bz = B[:, 0].tolist(), B[:, 1].tolist(), B[:, 2].tolist()
    Cx, Cy, Cz = C[:, 0].tolist(), C[:, 1].tolist(), C[:, 2].tolist()
    Nx, Ny, Nz = N[:, 0].tolist(), N[:, 1].tolist(), N[:, 2].tolist()

    for seed in range(n_in):
        if seen[seed] or not keep_tri[seed]:
            continue
        n0x, n0y, n0z = Nx[seed], Ny[seed], Nz[seed]
        ox, oy, oz = Ax[seed], Ay[seed], Az[seed]
        ny0 = abs(n0y)
        q = deque([seed])
        seen[seed] = True
        comp = [seed]
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if seen[v]:
                    continue
                if Nx[v] * n0x + Ny[v] * n0y + Nz[v] * n0z < cos_tol:
                    continue
                da = abs((Ax[v] - ox) * n0x + (Ay[v] - oy) * n0y + (Az[v] - oz) * n0z)
                db = abs((Bx[v] - ox) * n0x + (By[v] - oy) * n0y + (Bz[v] - oz) * n0z)
                dc = abs((Cx[v] - ox) * n0x + (Cy[v] - oy) * n0y + (Cz[v] - oz) * n0z)
                dmax = da if da >= db else db
                if dc > dmax:
                    dmax = dc
                if dmax > plane_tol:
                    continue
                if ny0 > 1e-3 and dmax / ny0 > plane_tol:
                    continue
                seen[v] = True
                q.append(v)
                comp.append(v)
        patches.append(comp)

    # Extract boundary loops for multi-triangle patches and register global crease edges
    patch_loops: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]]] | None] = []
    crease_edges: dict[tuple[int, int], set[int]] = defaultdict(set)
    merged_patches = 0

    for pid, comp in enumerate(patches):
        if len(comp) == 1:
            t = comp[0]
            a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                crease_edges[(u, v) if u < v else (v, u)].add(pid)
            patch_loops.append(None)
            continue

        n0 = N[comp[0]]
        dir_edges: set[tuple[int, int]] = set()
        bad = False
        for t in comp:
            a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
            if np.cross(V[b] - V[a], V[c] - V[a]) @ n0 < 0.0:
                b, c = c, b
            for u, v in ((a, b), (b, c), (c, a)):
                if (v, u) in dir_edges:
                    dir_edges.remove((v, u))
                elif (u, v) in dir_edges:
                    bad = True
                    break
                else:
                    dir_edges.add((u, v))
            if bad:
                break

        if not bad and dir_edges:
            nxt: dict[int, int] = {}
            in_cnt: dict[int, int] = defaultdict(int)
            for u, v in dir_edges:
                if u in nxt:
                    bad = True
                    break
                nxt[u] = v
                in_cnt[v] += 1
            if not bad and any(in_cnt[u] != 1 for u in nxt):
                bad = True
        else:
            bad = True

        if bad:
            for t in comp:
                a, b, c = int(F[t, 0]), int(F[t, 1]), int(F[t, 2])
                for u, v in ((a, b), (b, c), (c, a)):
                    crease_edges[(u, v) if u < v else (v, u)].add(pid)
            patch_loops.append(None)
            continue

        vis_v: set[int] = set()
        loops: list[list[int]] = []
        for u in nxt:
            if u in vis_v:
                continue
            lp = []
            cur = u
            while cur not in vis_v:
                vis_v.add(cur)
                lp.append(cur)
                cur = nxt[cur]
            loops.append(lp)

        tu, tv = _plane_basis(n0)
        for lp in loops:
            ln_lp = len(lp)
            for k in range(ln_lp):
                u, v = lp[k], lp[(k + 1) % ln_lp]
                crease_edges[(u, v) if u < v else (v, u)].add(pid)
        patch_loops.append((n0, tu, tv, loops))
        merged_patches += 1

    # Global conformal collinear simplification on degree-2 vertices in crease_edges
    v_nbrs: dict[int, set[int]] = defaultdict(set)
    for u, v in crease_edges:
        v_nbrs[u].add(v)
        v_nbrs[v].add(u)

    locked: set[int] = set()
    v_patches: dict[int, set[int]] = defaultdict(set)
    for pid, pl in enumerate(patch_loops):
        if pl is None:
            for t in patches[pid]:
                locked.add(int(F[t, 0]))
                locked.add(int(F[t, 1]))
                locked.add(int(F[t, 2]))
        else:
            for lp in pl[3]:
                for v in lp:
                    v_patches[v].add(pid)

    Vx, Vy, Vz = V[:, 0].tolist(), V[:, 1].tolist(), V[:, 2].tolist()
    q_cand = deque([v for v, nbrs in v_nbrs.items() if len(nbrs) == 2 and v not in locked])
    collapsed: set[int] = set()

    while q_cand:
        v = q_cand.popleft()
        if v in collapsed or v in locked:
            continue
        nbrs = v_nbrs[v]
        if len(nbrs) != 2:
            continue
        u, w = tuple(nbrs)
        if u == w or u in collapsed or w in collapsed:
            continue
        ek_uw = (u, w) if u < w else (w, u)
        if ek_uw in crease_edges:
            continue
        pids = v_patches.get(v)
        if not pids:
            continue
        can_all = True
        for pid in pids:
            for lp in patch_loops[pid][3]:  # type: ignore[index]
                if v in lp and len(lp) <= 3:
                    can_all = False
                    break
            if not can_all:
                break
        if not can_all:
            continue

        duwx = Vx[w] - Vx[u]
        duwy = Vy[w] - Vy[u]
        duwz = Vz[w] - Vz[u]
        luw2 = duwx * duwx + duwy * duwy + duwz * duwz
        if luw2 <= 1e-24:
            continue
        duvx = Vx[v] - Vx[u]
        duvy = Vy[v] - Vy[u]
        duvz = Vz[v] - Vz[u]
        t_proj = (duvx * duwx + duvy * duwy + duvz * duwz) / luw2
        if not (0.0 < t_proj < 1.0):
            continue
        cx_ = duvy * duwz - duvz * duwy
        cy_ = duvz * duwx - duvx * duwz
        cz_ = duvx * duwy - duvy * duwx
        perp2 = (cx_ * cx_ + cy_ * cy_ + cz_ * cz_) / luw2
        if perp2 > edge_tol * edge_tol:
            continue

        collapsed.add(v)
        ek_uv = (u, v) if u < v else (v, u)
        ek_vw = (v, w) if v < w else (w, v)
        p_set = crease_edges.pop(ek_uv, set()) | crease_edges.pop(ek_vw, set())
        crease_edges[ek_uw] = p_set
        v_nbrs[u].discard(v)
        v_nbrs[u].add(w)
        v_nbrs[w].discard(v)
        v_nbrs[w].add(u)
        v_nbrs[v].clear()
        for pid in pids:
            for lp in patch_loops[pid][3]:  # type: ignore[index]
                if v in lp:
                    lp.remove(v)
        for nv in (u, w):
            if len(v_nbrs[nv]) == 2 and nv not in locked:
                q_cand.append(nv)

    # Triangulate each patch (falling back to raw triangles if anything fails validation)
    out_A: list[np.ndarray] = []
    out_B: list[np.ndarray] = []
    out_C: list[np.ndarray] = []
    out_owner: list[int] = []
    fallback_patches = 0

    for pid, comp in enumerate(patches):
        ow_id = int(ow[comp[0]])
        pl = patch_loops[pid]
        if pl is None:
            for t in comp:
                out_A.append(A[t])
                out_B.append(B[t])
                out_C.append(C[t])
                out_owner.append(ow_id)
            continue

        n0, tu, tv, loops = pl
        all_v = sorted({v for lp in loops for v in lp})
        vmap = {v: i for i, v in enumerate(all_v)}
        P3 = V[all_v]
        loops_local = [[vmap[v] for v in lp] for lp in loops]
        tris_local = _triangulate_patch(P3, n0, tu, tv, loops_local)

        if tris_local is None:
            fallback_patches += 1
            for t in comp:
                out_A.append(A[t])
                out_B.append(B[t])
                out_C.append(C[t])
                out_owner.append(ow_id)
            continue

        if len(tris_local) >= len(comp):
            # Keep original triangulation when merging achieves no triangle-count reduction
            for t in comp:
                out_A.append(A[t])
                out_B.append(B[t])
                out_C.append(C[t])
                out_owner.append(ow_id)
            continue

        # Emit oriented 3D triangles preserving original normal direction
        for ia, ib, ic in tris_local:
            pa, pb, pc = P3[ia], P3[ib], P3[ic]
            if float(np.cross(pb - pa, pc - pa) @ n0) < 0.0:
                pb, pc = pc, pb
            out_A.append(pa)
            out_B.append(pb)
            out_C.append(pc)
            out_owner.append(ow_id)

    A_out = np.ascontiguousarray(out_A, np.float64).reshape(-1, 3)
    B_out = np.ascontiguousarray(out_B, np.float64).reshape(-1, 3)
    C_out = np.ascontiguousarray(out_C, np.float64).reshape(-1, 3)
    ow_out = np.ascontiguousarray(out_owner, np.int64)
    n_out_raw = np.cross(B_out - A_out, C_out - A_out)
    ln_out = np.linalg.norm(n_out_raw, axis=1)
    N_out = np.ascontiguousarray(n_out_raw / np.where(ln_out > 0.0, ln_out, 1.0)[:, None], np.float64)

    n_out = len(A_out)
    dt = time.perf_counter() - t0
    stats = {
        "in_tris": n_in,
        "out_tris": n_out,
        "reduction": float(n_in / n_out) if n_out > 0 else 1.0,
        "patches": len(patches),
        "merged_patches": merged_patches,
        "collapsed_vertices": len(collapsed),
        "fallback_patches": fallback_patches,
        "degenerate_dropped": degen_dropped,
        "duplicate_dropped": dup_dropped,
        "time_s": float(dt),
    }
    return ConformalMesh(A=A_out, B=B_out, C=C_out, owner=ow_out, N=N_out, stats=stats)
