#pragma once
#include "gpusim_types.h"

#define GS_INF 1e30f
#define GS_NAN __int_as_float(0x7fc00000)
#define GS_ISNAN(x) ((x) != (x))
#define GS_PI 3.14159265358979323846f

// FastReach constants (must match ballrain/fastreach.py)
#define FR_RES 0.5f
#define FR_TL 8
#define FR_KH 3
#define FR_KR 4
#define FR_VRES 0.5f
#define FR_BRICK 8
#define FR_SDF_BAND 3.0f
#define FR_SDF_SCALE 4096.0f
#define FR_N_PSI 396
#define FR_PSI_HZ 66.0f
#define FR_GRAVITY 20.0f
#define FR_GPSI (20.0f / 66.0f)
#define FR_ROLL_INERTIA 1.4f
#define FR_UP_FACE 0.5f
#define FR_MOUNT_CAP 1.95f
#define FR_MOUNT_FREE 0.1f
#define FR_DEATH_MARGIN 2.0f
#define FR_GROUND_TOL 0.3f
#define FR_DROP_TOL 1.0f
#define FR_UP_TOL 0.15f
#define FR_PEN_TOL 0.2f
#define FR_DS 0.5f
#define FR_L_MAX 20.0f
#define FR_GAP_MAX 40.0f
#define FR_GAP_DROP 40.0f
#define FR_CONTACT_TOL 0.1f
#define FR_V_MAX 60.0f
#define FR_CLIP_V 20.0f
#define FR_FALL_TOL 3.0f
#define FR_UNKNOWN_R 8.0f
#define FR_EXCL_R 2.5f

// Feature constants (must match ballrain/features.py)
#define FT_GEOM_EPS 0.05f
#define FT_NO_CONTACT_GAP 2.0f
#define FT_SUPPORT_GAP 1.0f
#define FT_CONTACT_MERGE_COS 0.85f
#define FT_CONTACT_GAP_BUCKET 0.05f
#define FT_CONTACT_SIDE_LAT 0.4f
#define FT_CONTACT_TOUCH_GAP 0.1f
#define FT_POS_SCALE 50.0f
#define FT_VEL_SCALE 20.0f
#define FT_ANGVEL_SCALE 20.0f
#define FT_HEIGHT_CLIP 5.0f
#define FT_HEIGHT_UP 3.0f
#define FT_FAN_STEP 0.25f
#define FT_FAN_MAX 8.0f
#define FT_FAN_STEP_DROP 0.75f
#define FT_FAN_UP 1.0f
#define FT_RAIL_RADIUS 6.0f
#define FT_PICKUP_SCALE 20.0f
#define FT_PRESSURE_SCALE 38.0f
#define FT_CLIP 10.0f

struct BallSpec {
    float mass;
    float force;
    float lin_damp;
    float rot_damp;
    float radius;
    float friction;
    float elasticity;
};

__device__ __forceinline__ BallSpec get_ball_spec(int32_t bt) {
    if (bt == 1) return {0.2f, 0.065f, 1.5f, 0.1f, 2.004f, 0.5f, 0.4f};   // paper
    if (bt == 2) return {10.0f, 0.92f, 0.3f, 0.1f, 2.0f, 0.5f, 0.1f};     // stone
    return {1.9f, 0.43f, 0.9f, 0.1f, 2.0f, 0.8f, 0.2f};                   // wood (0)
}

__device__ __forceinline__ uint64_t xorshift64(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

__device__ __forceinline__ float rand_uniform01(uint64_t& s) {
    uint64_t r = xorshift64(s);
    return (float)(r >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rand_normal(uint64_t& s) {
    float u1 = fmaxf(rand_uniform01(s), 1e-7f);
    float u2 = rand_uniform01(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * GS_PI * u2);
}

// Rotate world vector v into body frame using conjugate of quat (x, y, z, w)
__device__ __forceinline__ void quat_rot_inv(
    float qx, float qy, float qz, float qw,
    float vx, float vy, float vz,
    float& ox, float& oy, float& oz
) {
    // R^T v = q^-1 * v * q
    float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
    float r01 = 2.0f * (qx * qy - qz * qw);
    float r02 = 2.0f * (qx * qz + qy * qw);
    float r10 = 2.0f * (qx * qy + qz * qw);
    float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
    float r12 = 2.0f * (qy * qz - qx * qw);
    float r20 = 2.0f * (qx * qz - qy * qw);
    float r21 = 2.0f * (qy * qz + qx * qw);
    float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
    ox = r00 * vx + r10 * vy + r20 * vz;
    oy = r01 * vx + r11 * vy + r21 * vz;
    oz = r02 * vx + r12 * vy + r22 * vz;
}

__device__ __forceinline__ void integrate_quat(
    float& qx, float& qy, float& qz, float& qw,
    float wx, float wy, float wz, float dt
) {
    float h = 0.5f * dt;
    float dqx = h * (wx * qw + wy * qz - wz * qy);
    float dqy = h * (-wx * qz + wy * qw + wz * qx);
    float dqz = h * (wx * qy - wy * qx + wz * qw);
    float dqw = h * (-wx * qx - wy * qy - wz * qz);
    qx += dqx; qy += dqy; qz += dqz; qw += dqw;
    float inv = rsqrtf(qx * qx + qy * qy + qz * qz + qw * qw + 1e-20f);
    qx *= inv; qy *= inv; qz *= inv; qw *= inv;
}

// Ericson 5.1.5 closest point on triangle ABC to point P
__device__ __forceinline__ void closest_point_tri(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float cx, float cy, float cz,
    float& qx, float& qy, float& qz
) {
    float abx = bx - ax, aby = by - ay, abz = bz - az;
    float acx = cx - ax, acy = cy - ay, acz = cz - az;
    float apx = px - ax, apy = py - ay, apz = pz - az;
    float d1 = abx * apx + aby * apy + abz * apz;
    float d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0f && d2 <= 0.0f) { qx = ax; qy = ay; qz = az; return; }

    float bpx = px - bx, bpy = py - by, bpz = pz - bz;
    float d3 = abx * bpx + aby * bpy + abz * bpz;
    float d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0f && d4 <= d3) { qx = bx; qy = by; qz = bz; return; }

    float cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    float d5 = abx * cpx + aby * cpy + abz * cpz;
    float d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0f && d5 <= d6) { qx = cx; qy = cy; qz = cz; return; }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float den = d1 - d3;
        float t = (den == 0.0f) ? 0.0f : d1 / den;
        qx = ax + abx * t; qy = ay + aby * t; qz = az + abz * t;
        return;
    }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float den = d2 - d6;
        float t = (den == 0.0f) ? 0.0f : d2 / den;
        qx = ax + acx * t; qy = ay + acy * t; qz = az + acz * t;
        return;
    }

    float va = d3 * d6 - d5 * d4;
    float d43 = d4 - d3, d56 = d5 - d6;
    if (va <= 0.0f && d43 >= 0.0f && d56 >= 0.0f) {
        float den = d43 + d56;
        float t = (den == 0.0f) ? 0.0f : d43 / den;
        qx = bx + (cx - bx) * t; qy = by + (cy - by) * t; qz = bz + (cz - bz) * t;
        return;
    }

    float den = va + vb + vc;
    if (fabsf(den) < 1e-30f) den = (den >= 0.0f) ? 1e-30f : -1e-30f;
    float v = vb / den;
    float w = vc / den;
    qx = ax + abx * v + acx * w;
    qy = ay + aby * v + acy * w;
    qz = az + abz * v + acz * w;
}

__device__ __forceinline__ float ray_down_static(const SceneData& sc, float x, float py_lim, float z) {
    int cx = (int)floorf((x - sc.tri_g_ox) * sc.tri_g_inv_cell);
    int cz = (int)floorf((z - sc.tri_g_oz) * sc.tri_g_inv_cell);
    if (cx < 0 || cx >= sc.tri_g_nx || cz < 0 || cz >= sc.tri_g_nz) return GS_NAN;
    int cell = cx * sc.tri_g_nz + cz;
    int s0 = sc.tri_g_start[cell];
    int s1 = sc.tri_g_start[cell + 1];
    float best = GS_NAN;
    bool hit_any = false;
    float lim = py_lim + 1e-5f;
    for (int j = s0; j < s1; ++j) {
        int t = sc.tri_g_items[j];
        int o3 = t * 3;
        float ax = sc.tri_A[o3], ay = sc.tri_A[o3 + 1], az = sc.tri_A[o3 + 2];
        float bx = sc.tri_B[o3], by = sc.tri_B[o3 + 1], bz = sc.tri_B[o3 + 2];
        float cxp = sc.tri_C[o3], cyp = sc.tri_C[o3 + 1], czp = sc.tri_C[o3 + 2];
        float e1x = bx - ax, e1z = bz - az;
        float e2x = cxp - ax, e2z = czp - az;
        float det = e1x * e2z - e2x * e1z;
        if (fabsf(det) <= 1e-8f) continue;
        float px = x - ax, pz = z - az;
        float inv_det = 1.0f / det;
        float u = (px * e2z - e2x * pz) * inv_det;
        if (u < -1e-5f) continue;
        float v = (e1x * pz - px * e1z) * inv_det;
        if (v < -1e-5f || u + v > 1.0f + 1e-5f) continue;
        float hy = ay + u * (by - ay) + v * (cyp - ay);
        if (hy <= lim && (!hit_any || hy >= best)) {
            best = hy;
            hit_any = true;
        }
    }
    return best;
}

__device__ __forceinline__ int ss_right_f(const float* a, int n, float v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = (lo + hi) >> 1;
        if (a[m] <= v) lo = m + 1;
        else hi = m;
    }
    return lo;
}

__device__ __forceinline__ int ss_left_f(const float* a, int n, float v) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = (lo + hi) >> 1;
        if (a[m] < v) lo = m + 1;
        else hi = m;
    }
    return lo;
}

__device__ __forceinline__ void seg_bounds(const float* cum, int n_pts, int n_seg, float s_lo, float s_hi, int& i0, int& i1) {
    i0 = ss_right_f(cum, n_pts, s_lo) - 1;
    if (i0 < 0) i0 = 0;
    else if (i0 > n_seg - 1) i0 = n_seg - 1;
    i1 = ss_left_f(cum, n_pts, s_hi);
    if (i1 < i0 + 1) i1 = i0 + 1;
    else if (i1 > n_seg) i1 = n_seg;
}

__device__ __forceinline__ void nearest_path_slice(
    const SceneData& sc, float px, float py, float pz, int i0, int i1,
    int& best_i, float& best_t, float& best_qx, float& best_qy, float& best_qz, float& best_dist
) {
    float best_d2 = GS_INF;
    best_i = i0;
    best_t = 0.0f;
    best_qx = sc.path_P[i0 * 3];
    best_qy = sc.path_P[i0 * 3 + 1];
    best_qz = sc.path_P[i0 * 3 + 2];
    for (int i = i0; i < i1; ++i) {
        int o3 = i * 3;
        float ax = sc.path_P[o3], ay = sc.path_P[o3 + 1], az = sc.path_P[o3 + 2];
        float dx = sc.path_seg[o3], dy = sc.path_seg[o3 + 1], dz = sc.path_seg[o3 + 2];
        float dot = (px - ax) * dx + (py - ay) * dy + (pz - az) * dz;
        float t = dot / fmaxf(sc.path_L2[i], 1e-12f);
        t = fminf(fmaxf(t, 0.0f), 1.0f);
        float qx = ax + dx * t, qy = ay + dy * t, qz = az + dz * t;
        float ex = px - qx, ey = py - qy, ez = pz - qz;
        float d2 = ex * ex + ey * ey + ez * ez;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_i = i;
            best_t = t;
            best_qx = qx; best_qy = qy; best_qz = qz;
        }
    }
    best_dist = sqrtf(best_d2);
}

__device__ __forceinline__ void path_project(
    const SceneData& sc, float px, float py, float pz, int sector,
    bool has_prev, float s_prev, float back, float ahead, float margin, float reacquire,
    float& out_s, float& out_dist, float& out_tx, float& out_tz,
    float& out_qx, float& out_qy, float& out_qz, bool& out_jump
) {
    int sec_idx = sector - 1;
    if (sec_idx < 0) sec_idx = 0;
    if (sec_idx > 3) sec_idx = 3;
    float lo = fmaxf(0.0f, sc.path_sec_lo[sec_idx] - margin);
    float hi = fminf(sc.path_length, sc.path_sec_hi[sec_idx] + margin);
    int n_pts = sc.path_n_pts;
    int n_seg = n_pts - 1;

    int bi; float bt, qx, qy, qz, dist;
    if (!has_prev) {
        int i0, i1;
        seg_bounds(sc.path_cum, n_pts, n_seg, lo, hi, i0, i1);
        nearest_path_slice(sc, px, py, pz, i0, i1, bi, bt, qx, qy, qz, dist);
        out_jump = true;
    } else {
        float wlo = fmaxf(lo, s_prev - back);
        float whi = fminf(hi, s_prev + ahead);
        if (whi <= wlo) {
            int i0, i1;
            seg_bounds(sc.path_cum, n_pts, n_seg, lo, hi, i0, i1);
            nearest_path_slice(sc, px, py, pz, i0, i1, bi, bt, qx, qy, qz, dist);
            out_jump = true;
        } else {
            int wi0, wi1;
            seg_bounds(sc.path_cum, n_pts, n_seg, wlo, whi, wi0, wi1);
            int wi; float wt, wqx, wqy, wqz, wdist;
            nearest_path_slice(sc, px, py, pz, wi0, wi1, wi, wt, wqx, wqy, wqz, wdist);
            if (wdist <= reacquire) {
                bi = wi; bt = wt; qx = wqx; qy = wqy; qz = wqz; dist = wdist;
                out_jump = false;
            } else {
                int gi0, gi1;
                seg_bounds(sc.path_cum, n_pts, n_seg, lo, hi, gi0, gi1);
                int gi; float gt, gqx, gqy, gqz, gdist;
                nearest_path_slice(sc, px, py, pz, gi0, gi1, gi, gt, gqx, gqy, gqz, gdist);
                if (wdist <= gdist + reacquire) {
                    bi = wi; bt = wt; qx = wqx; qy = wqy; qz = wqz; dist = wdist;
                    out_jump = false;
                } else {
                    bi = gi; bt = gt; qx = gqx; qy = gqy; qz = gqz; dist = gdist;
                    out_jump = true;
                }
            }
        }
    }
    out_s = sc.path_cum[bi] + bt * sc.path_seg_len[bi];
    out_dist = dist;
    out_qx = qx; out_qy = qy; out_qz = qz;
    // Smoothed horizontal unit tangent along path (matching ballrain/path.py ReferencePath._tan)
    float tx = sc.path_tan[bi * 3], tz = sc.path_tan[bi * 3 + 2];
    float hn = hypotf(tx, tz);
    if (hn > 1e-9f) { out_tx = tx / hn; out_tz = tz / hn; }
    else { out_tx = 0.0f; out_tz = 1.0f; }
}

__device__ __forceinline__ void path_point_at(const SceneData& sc, float s, float& px, float& py, float& pz) {
    s = fminf(fmaxf(s, 0.0f), sc.path_length);
    int n_seg = sc.path_n_pts - 1;
    int i = ss_right_f(sc.path_cum, sc.path_n_pts, s) - 1;
    if (i < 0) i = 0;
    else if (i > n_seg - 1) i = n_seg - 1;
    float sl = sc.path_seg_len[i];
    float t = (sl > 0.0f) ? ((s - sc.path_cum[i]) / sl) : 0.0f;
    int o3 = i * 3;
    px = sc.path_P[o3] + sc.path_seg[o3] * t;
    py = sc.path_P[o3 + 1] + sc.path_seg[o3 + 1] * t;
    pz = sc.path_P[o3 + 2] + sc.path_seg[o3 + 2] * t;
}

__device__ __forceinline__ float interp1_f(const float* xp, const float* fp, int n, float x) {
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    int i = ss_right_f(xp, n, x) - 1;
    if (i < 0) i = 0;
    else if (i > n - 2) i = n - 2;
    float dx = xp[i + 1] - xp[i];
    if (dx == 0.0f) return fp[i];
    return ((fp[i + 1] - fp[i]) / dx) * (x - xp[i]) + fp[i];
}

__device__ __forceinline__ float path_speed_at(const SceneData& sc, float s, float half) {
    float a = fmaxf(0.0f, s - half);
    float b = fminf(sc.path_length, s + half);
    float ta = interp1_f(sc.path_cum, sc.path_t_ms, sc.path_n_pts, a);
    float tb = interp1_f(sc.path_cum, sc.path_t_ms, sc.path_n_pts, b);
    float dt = fmaxf(tb - ta, 1e-6f);
    return (b - a) / dt * 1000.0f;
}
