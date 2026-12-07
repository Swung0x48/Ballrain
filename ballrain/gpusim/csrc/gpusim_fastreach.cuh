#pragma once
#include "gpusim_common.cuh"

__device__ __forceinline__ int fr_cidx(float x, float o) {
    return (int)floorf((x - o) / FR_RES + 0.5f);
}

__device__ __forceinline__ int fr_tile_of(const SceneData& sc, int i, int j) {
    if (i < 0 || j < 0) return -1;
    int ti = i >> 3, tj = j >> 3;
    if (ti >= sc.fr_ntx || tj >= sc.fr_ntz) return -1;
    return sc.fr_tiles[ti * sc.fr_ntz + tj];
}

__device__ __forceinline__ float fr_mount_speed(float h, float r) {
    if (h <= FR_MOUNT_FREE) return 0.0f;
    if (h >= FR_MOUNT_CAP || h >= r) return GS_INF;
    float f = fmaxf(1.0f - 5.0f * h / (7.0f * r), 1e-6f);
    return sqrtf(FR_GRAVITY * h / (0.7f * f * f));
}

__device__ __forceinline__ float fr_h_top(const SceneData& sc, float x, float z, float lo, float hi) {
    int i = fr_cidx(x, sc.fr_ox), j = fr_cidx(z, sc.fr_oz);
    int t = fr_tile_of(sc, i, j);
    if (t < 0) return GS_NAN;
    int li = i & 7, lj = j & 7;
    int base = ((t * 8 + li) * 8 + lj) * FR_KH;
    for (int k = 0; k < FR_KH; ++k) {
        float h = sc.fr_Hh[base + k];
        if (GS_ISNAN(h)) break;
        if (lo <= h && h <= hi) return h;
    }
    return GS_NAN;
}

__device__ __forceinline__ void fr_rail_axis_near(
    const SceneData& sc, float x, float y, float z,
    float& best, float& bx, float& by, float& bz, float& br
) {
    int ti = (int)floorf((x - sc.fr_ox + 0.5f * FR_RES) / (FR_RES * FR_TL));
    int tj = (int)floorf((z - sc.fr_oz + 0.5f * FR_RES) / (FR_RES * FR_TL));
    best = GS_INF; bx = 0.0f; by = 0.0f; bz = 0.0f; br = 0.0f;
    if (ti < 0 || tj < 0 || ti >= sc.fr_ntx || tj >= sc.fr_ntz) return;
    int c = ti * sc.fr_ntz + tj;
    int s0 = sc.fr_rstart[c], s1 = sc.fr_rstart[c + 1];
    for (int q = s0; q < s1; ++q) {
        int s = sc.fr_ritems[q];
        int o = s * 7;
        float ax = sc.fr_seg[o], ay = sc.fr_seg[o + 1], az = sc.fr_seg[o + 2];
        float dx = sc.fr_seg[o + 3] - ax, dy = sc.fr_seg[o + 4] - ay, dz = sc.fr_seg[o + 5] - az;
        float L2 = dx * dx + dy * dy + dz * dz;
        float t = 0.0f;
        if (L2 > 1e-12f) {
            t = fminf(fmaxf(((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / L2, 0.0f), 1.0f);
        }
        float px = ax + t * dx, py = ay + t * dy, pz = az + t * dz;
        float d = sqrtf((x - px) * (x - px) + (y - py) * (y - py) + (z - pz) * (z - pz));
        if (d < best) {
            best = d; bx = px; by = py; bz = pz; br = sc.fr_seg[o + 6];
        }
    }
}

__device__ __forceinline__ float fr_rail_top_near(
    const SceneData& sc, float x, float z, float rad, float lo, float hi
) {
    int ti = (int)floorf((x - sc.fr_ox + 0.5f * FR_RES) / (FR_RES * FR_TL));
    int tj = (int)floorf((z - sc.fr_oz + 0.5f * FR_RES) / (FR_RES * FR_TL));
    float best = GS_NAN;
    if (ti < 0 || tj < 0 || ti >= sc.fr_ntx || tj >= sc.fr_ntz) return best;
    int c = ti * sc.fr_ntz + tj;
    float rad2 = rad * rad;
    for (int q = sc.fr_rstart[c]; q < sc.fr_rstart[c + 1]; ++q) {
        int s = sc.fr_ritems[q];
        int o = s * 7;
        float ax = sc.fr_seg[o], az = sc.fr_seg[o + 2];
        float dx = sc.fr_seg[o + 3] - ax, dz = sc.fr_seg[o + 5] - az;
        float L2 = dx * dx + dz * dz;
        float t = (L2 > 1e-12f) ? fminf(fmaxf(((x - ax) * dx + (z - az) * dz) / L2, 0.0f), 1.0f) : 0.0f;
        float px = ax + t * dx, pz = az + t * dz;
        if ((x - px) * (x - px) + (z - pz) * (z - pz) <= rad2) {
            float top = sc.fr_seg[o + 1] + t * (sc.fr_seg[o + 4] - sc.fr_seg[o + 1]) + sc.fr_seg[o + 6];
            if (lo <= top && top <= hi && (GS_ISNAN(best) || top > best)) best = top;
        }
    }
    return best;
}

__device__ __forceinline__ void fr_rail_dist(
    const SceneData& sc, float x, float y, float z,
    float& out_d, float& out_nx, float& out_ny, float& out_nz
) {
    float d, px, py, pz, rr;
    fr_rail_axis_near(sc, x, y, z, d, px, py, pz, rr);
    if (d >= GS_INF * 0.5f) { out_d = GS_INF; out_nx = 0.0f; out_ny = 1.0f; out_nz = 0.0f; return; }
    float nx = x - px, ny = y - py, nz = z - pz;
    float ln = sqrtf(nx * nx + ny * ny + nz * nz);
    if (ln < 1e-9f) { out_d = d - rr; out_nx = 0.0f; out_ny = 1.0f; out_nz = 0.0f; return; }
    float inv = 1.0f / ln;
    out_d = d - rr; out_nx = nx * inv; out_ny = ny * inv; out_nz = nz * inv;
}

__device__ __forceinline__ void fr_udist(
    const SceneData& sc, float x, float y, float z,
    float& out_d, float& out_gx, float& out_gy, float& out_gz
) {
    float fx = (x - sc.fr_sx0) / FR_VRES;
    float fy = (y - sc.fr_sy0) / FR_VRES;
    float fz = (z - sc.fr_sz0) / FR_VRES;
    int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
    int bx = ix >> 3, by = iy >> 3, bz = iz >> 3;
    if (bx < 0 || by < 0 || bz < 0 || bx >= sc.fr_nbx || by >= sc.fr_nby || bz >= sc.fr_nbz) {
        out_d = FR_SDF_BAND; out_gx = 0.0f; out_gy = 0.0f; out_gz = 0.0f; return;
    }
    int b = sc.fr_bidx[(bx * sc.fr_nby + by) * sc.fr_nbz + bz];
    if (b < 0) {
        out_d = FR_SDF_BAND; out_gx = 0.0f; out_gy = 0.0f; out_gz = 0.0f; return;
    }
    int lx = ix - (bx << 3), ly = iy - (by << 3), lz = iz - (bz << 3);
    float tx = fx - (float)ix, ty = fy - (float)iy, tz = fz - (float)iz;
    const float inv_s = 1.0f / FR_SDF_SCALE;
    int base = b * 729 + (lx * 9 + ly) * 9 + lz; // [b, 9, 9, 9]
    float c000 = (float)sc.fr_bricks[base] * inv_s;
    float c001 = (float)sc.fr_bricks[base + 1] * inv_s;
    float c010 = (float)sc.fr_bricks[base + 9] * inv_s;
    float c011 = (float)sc.fr_bricks[base + 10] * inv_s;
    float c100 = (float)sc.fr_bricks[base + 81] * inv_s;
    float c101 = (float)sc.fr_bricks[base + 82] * inv_s;
    float c110 = (float)sc.fr_bricks[base + 90] * inv_s;
    float c111 = (float)sc.fr_bricks[base + 91] * inv_s;
    float c00 = c000 + (c100 - c000) * tx;
    float c10 = c010 + (c110 - c010) * tx;
    float c01 = c001 + (c101 - c001) * tx;
    float c11 = c011 + (c111 - c011) * tx;
    float c0 = c00 + (c10 - c00) * ty;
    float c1 = c01 + (c11 - c01) * ty;
    float d = c0 + (c1 - c0) * tz;
    float gx = (c100 - c000) * (1.0f - ty) * (1.0f - tz) + (c110 - c010) * ty * (1.0f - tz)
             + (c101 - c001) * (1.0f - ty) * tz + (c111 - c011) * ty * tz;
    float gy = (c010 - c000) * (1.0f - tx) * (1.0f - tz) + (c110 - c100) * tx * (1.0f - tz)
             + (c011 - c001) * (1.0f - tx) * tz + (c111 - c101) * tx * tz;
    float gz = c1 - c0;
    float ln = sqrtf(gx * gx + gy * gy + gz * gz);
    if (ln > 1e-12f) {
        float inv = 1.0f / ln;
        gx *= inv; gy *= inv; gz *= inv;
    }
    if (d < 0.0f) { out_d = -d; out_gx = -gx; out_gy = -gy; out_gz = -gz; }
    else { out_d = d; out_gx = gx; out_gy = gy; out_gz = gz; }
}

__device__ __forceinline__ void fr_r_read(
    const SceneData& sc, int t, int li, int lj, int k,
    float& rest, float& low, float& nx, float& ny, float& nz, int& fl, uint8_t& rf
) {
    int idx = ((t * 8 + li) * 8 + lj) * FR_KR + k;
    rest = sc.fr_Rr[idx];
    low = sc.fr_Rl[idx];
    nx = (float)sc.fr_Rn[idx * 2] / 127.0f;
    nz = (float)sc.fr_Rn[idx * 2 + 1] / 127.0f;
    ny = sqrtf(fmaxf(0.0f, 1.0f - nx * nx - nz * nz));
    rf = sc.fr_Rf[idx];
    fl = (int)(rf & 3);
}

__device__ __forceinline__ void fr_r_ground(
    const SceneData& sc, float x, float z, float y, float tol,
    float& o_rest, float& o_nx, float& o_ny, float& o_nz, int& o_fl
) {
    int i = fr_cidx(x, sc.fr_ox), j = fr_cidx(z, sc.fr_oz);
    int t = fr_tile_of(sc, i, j);
    if (t < 0) { o_rest = GS_NAN; o_nx = 0.0f; o_ny = 1.0f; o_nz = 0.0f; o_fl = -1; return; }
    int li = i & 7, lj = j & 7;
    for (int k = 0; k < FR_KR; ++k) {
        float rest, low, nx, ny, nz; int fl; uint8_t rf;
        fr_r_read(sc, t, li, lj, k, rest, low, nx, ny, nz, fl, rf);
        if (GS_ISNAN(rest)) break;
        if (fabsf(rest - y) <= tol) {
            o_rest = rest; o_nx = nx; o_ny = ny; o_nz = nz; o_fl = fl; return;
        }
    }
    o_rest = GS_NAN; o_nx = 0.0f; o_ny = 1.0f; o_nz = 0.0f; o_fl = -1;
}

__device__ __forceinline__ float fr_r_below(const SceneData& sc, float x, float z, float y) {
    int i = fr_cidx(x, sc.fr_ox), j = fr_cidx(z, sc.fr_oz);
    int t = fr_tile_of(sc, i, j);
    if (t < 0) return GS_NAN;
    int li = i & 7, lj = j & 7;
    int base = ((t * 8 + li) * 8 + lj) * FR_KR;
    for (int k = 0; k < FR_KR; ++k) {
        float rest = sc.fr_Rr[base + k];
        if (GS_ISNAN(rest)) break;
        if (rest <= y + FR_GROUND_TOL) return rest;
    }
    return GS_NAN;
}

__device__ __forceinline__ void fr_r_hold(
    const SceneData& sc, float x, float z, float y, float drop_tol, float ux, float uz, float step,
    float& hold, float& hnx, float& hny, float& hnz, int& hfl, float& block, bool& hwall
) {
    int i = fr_cidx(x, sc.fr_ox), j = fr_cidx(z, sc.fr_oz);
    int t = fr_tile_of(sc, i, j);
    hold = GS_NAN; hnx = 0.0f; hny = 1.0f; hnz = 0.0f; hfl = -1; block = GS_NAN; hwall = false;
    if (t < 0) return;
    int li = i & 7, lj = j & 7;
    for (int k = 0; k < FR_KR; ++k) {
        float rest, low, nx, ny, nz; int fl; uint8_t rf;
        fr_r_read(sc, t, li, lj, k, rest, low, nx, ny, nz, fl, rf);
        if (GS_ISNAN(rest)) break;
        float allow = FR_UP_TOL;
        if (fl == 1) allow += step * fmaxf(0.0f, -(nx * ux + nz * uz)) / fmaxf(ny, 0.2f);
        else if (fl == 2) allow += 0.5f * step;
        if (y - drop_tol <= rest && rest <= y + allow) {
            if (GS_ISNAN(hold) || rest > hold) {
                hold = rest; hnx = nx; hny = ny; hnz = nz; hfl = fl;
                hwall = (rf & 4) != 0;
            }
        }
    }
    float ynew = GS_ISNAN(hold) ? y : hold;
    for (int k = 0; k < FR_KR; ++k) {
        float rest, low, nx, ny, nz; int fl; uint8_t rf;
        fr_r_read(sc, t, li, lj, k, rest, low, nx, ny, nz, fl, rf);
        if (GS_ISNAN(rest)) break;
        float allow = FR_UP_TOL;
        if (fl == 1) allow += step * fmaxf(0.0f, -(nx * ux + nz * uz)) / fmaxf(ny, 0.2f);
        else if (fl == 2) allow += 0.5f * step;
        if (rest > ynew + allow && low < ynew - 1e-3f) {
            if (GS_ISNAN(block) || rest < block) block = rest;
        }
    }
}

__device__ __forceinline__ float fr_h_top_disc(
    const SceneData& sc, float x, float z, float rad, float lo, float hi
) {
    int m = (int)ceilf(rad / FR_RES);
    int i0 = fr_cidx(x, sc.fr_ox), j0 = fr_cidx(z, sc.fr_oz);
    float best = GS_NAN;
    float rlim = rad * rad + 1e-6f;
    for (int di = -m; di <= m; ++di) {
        for (int dj = -m; dj <= m; ++dj) {
            if ((float)(di * di + dj * dj) * (FR_RES * FR_RES) > rlim) continue;
            int ii = i0 + di, jj = j0 + dj;
            int t = fr_tile_of(sc, ii, jj);
            if (t < 0) continue;
            int base = ((t * 8 + (ii & 7)) * 8 + (jj & 7)) * FR_KH;
            for (int k = 0; k < FR_KH; ++k) {
                float h = sc.fr_Hh[base + k];
                if (GS_ISNAN(h)) break;
                if (lo <= h && h <= hi && (GS_ISNAN(best) || h > best)) best = h;
            }
        }
    }
    float rt = fr_rail_top_near(sc, x, z, rad, lo, hi);
    if (!GS_ISNAN(rt) && (GS_ISNAN(best) || rt > best)) best = rt;
    return best;
}

__device__ __forceinline__ float fr_death_y(const SceneData& sc, float x, float z) {
    float d = sc.fr_void_y;
    for (int b = 0; b < sc.n_depth; ++b) {
        int o = b * 6;
        if (sc.depth_boxes[o] <= x && x <= sc.depth_boxes[o + 3] &&
            sc.depth_boxes[o + 2] <= z && z <= sc.depth_boxes[o + 5]) {
            d = fmaxf(d, sc.depth_boxes[o + 4] + FR_DEATH_MARGIN);
        }
    }
    return d;
}

__device__ __forceinline__ float fr_death_floor_box(
    const SceneData& sc, float x0, float x1, float z0, float z1
) {
    float d = GS_INF;
    bool inside = false;
    for (int b = 0; b < sc.n_depth; ++b) {
        int o = b * 6;
        float bx0 = sc.depth_boxes[o], bz0 = sc.depth_boxes[o + 2];
        float bx1 = sc.depth_boxes[o + 3], by1 = sc.depth_boxes[o + 4], bz1 = sc.depth_boxes[o + 5];
        if (x1 >= bx0 && x0 <= bx1 && z1 >= bz0 && z0 <= bz1) {
            d = fminf(d, by1 + FR_DEATH_MARGIN);
            if (x0 >= bx0 && x1 <= bx1 && z0 >= bz0 && z1 <= bz1) inside = true;
        }
    }
    if (!inside) d = fminf(d, sc.fr_void_y);
    return d;
}

__device__ __forceinline__ void fr_brake_axis(
    float v0, float g_t, float a_g, float lam, float t,
    float& out_d, float& out_v, float& out_kstop
) {
    if (fabsf(v0) < 1e-7f) { out_d = 0.0f; out_v = 0.0f; out_kstop = 0.0f; return; }
    float s = (v0 > 0.0f) ? 1.0f : -1.0f;
    float a = -s * a_g + g_t;
    float one = 1.0f - lam;
    float k, kstop;
    if (a * s >= 0.0f) {
        k = t; kstop = GS_INF;
    } else {
        float A = a / one;
        kstop = logf(-A / (v0 - A)) / logf(lam);
        k = fminf(t, kstop);
    }
    float lk = powf(lam, k);
    float geo = (1.0f - lk) / one;
    out_d = (v0 * geo + a * (k - geo) / one) / FR_PSI_HZ;
    out_v = lk * v0 + a * geo;
    if (k >= kstop) out_v = 0.0f;
    out_kstop = kstop;
}

__device__ __forceinline__ void fr_disp1(float v0, float a, float lam, float k, float& d, float& v) {
    float one = 1.0f - lam;
    float lk = powf(lam, k);
    float geo = (1.0f - lk) / one;
    d = (v0 * geo + a * (k - geo) / one) / FR_PSI_HZ;
    v = lk * v0 + a * geo;
}

__device__ __forceinline__ float fr_v_reach(float v0, float a, float lam, float L) {
    if (L <= 0.0f) return fmaxf(v0, 0.0f);
    float one = 1.0f - lam;
    float lo, hi;
    if (a < 0.0f || (a == 0.0f && v0 > 0.0f)) {
        if (v0 <= 0.0f) return 0.0f;
        float ks = (a < 0.0f) ? (logf(-(a / one) / (v0 - a / one)) / logf(lam)) : 1e6f;
        float dmax, vmax;
        fr_disp1(v0, a, lam, ks, dmax, vmax);
        if (dmax < L) return 0.0f;
        lo = 0.0f; hi = ks;
    } else if (a == 0.0f) {
        return 0.0f;
    } else {
        hi = 1.0f;
        while (true) {
            float d, v;
            fr_disp1(v0, a, lam, hi, d, v);
            if (d >= L) break;
            hi *= 2.0f;
            if (hi > 1e6f) return 0.0f;
        }
        lo = (hi > 1.0f) ? (0.5f * hi) : 0.0f;
    }
    float k = hi;
    for (int it = 0; it < 32; ++it) {
        float d, v;
        fr_disp1(v0, a, lam, k, d, v);
        float f = d - L;
        if (fabsf(f) < 1e-6f) break;
        if (f > 0.0f) hi = k; else lo = k;
        float kn = (v > 1e-7f) ? (k - f * FR_PSI_HZ / v) : -1.0f;
        if (!(lo < kn && kn < hi)) kn = 0.5f * (lo + hi);
        k = kn;
    }
    float d, v;
    fr_disp1(v0, a, lam, k, d, v);
    return v;
}

__device__ __forceinline__ bool fr_clear_ok(
    const float* S1, const float* S2, int N, float v, float k, float vy_abs, float a_p, float x_need, float dy_t
) {
    if (v * S1[N] + a_p * S2[N] < x_need) return false;
    int lo = 0, hi = N;
    while (lo < hi) {
        int m = (lo + hi) >> 1;
        if (v * S1[m] + a_p * S2[m] >= x_need) hi = m;
        else lo = m + 1;
    }
    float yv = (k * v + vy_abs) * S1[lo] - FR_GPSI * S2[lo];
    return yv >= dy_t;
}

__device__ __forceinline__ float fr_v_need(
    const float* S1, const float* S2, int N, float k, float vy_abs, float a_p, float x_need, float dy_t
) {
    if (fr_clear_ok(S1, S2, N, 0.0f, k, vy_abs, a_p, x_need, dy_t)) return 0.0f;
    if (!fr_clear_ok(S1, S2, N, FR_V_MAX, k, vy_abs, a_p, x_need, dy_t)) return GS_INF;
    float lo = 0.0f, hi = FR_V_MAX;
    for (int it = 0; it < 26; ++it) {
        float m = 0.5f * (lo + hi);
        if (fr_clear_ok(S1, S2, N, m, k, vy_abs, a_p, x_need, dy_t)) hi = m;
        else lo = m;
    }
    return hi;
}

__device__ __forceinline__ void fr_march(
    const SceneData& sc, float r, float x0, float y0, float z0, float ux, float uz, float lmax, bool want_far, float k0,
    float& out_edge_s, float& out_y_edge, float& out_k_edge, float& out_obst_s, float& out_obst_h,
    float& out_s_near, float& out_s_far, float& out_h_far, float& out_y_last
) {
    float y = y0, edge_s = GS_INF, y_edge = GS_NAN, k_edge = 0.0f;
    float cur_k = GS_ISNAN(k0) ? 0.0f : k0, y_face = y0;
    float obst_s = GS_INF, obst_h = GS_NAN, s_near = GS_NAN, s_far = GS_INF, h_far = GS_NAN;
    int nsteps = (int)(lmax / FR_DS + 1e-6f);
    for (int st = 1; st <= nsteps; ++st) {
        float s = (float)st * FR_DS;
        float x = x0 + ux * s, z = z0 + uz * s;
        float hold, nx, ny, nz, block; int fl; bool wall;
        fr_r_hold(sc, x, z, y, FR_DROP_TOL, ux, uz, FR_DS, hold, nx, ny, nz, fl, block, wall);
        float ynew = GS_ISNAN(hold) ? y : hold;
        bool obst = !GS_ISNAN(block);
        if (!obst && wall) {
            float d, gx, gy, gz;
            fr_udist(sc, x, ynew, z, d, gx, gy, gz);
            if (d < r - FR_PEN_TOL && (gx * ux + gz * uz) < -0.3f) obst = true;
        }
        if (obst) {
            obst_s = s - FR_DS;
            float ht = fr_h_top_disc(sc, x, z, r, y - r + 0.05f, y - r + 8.0f);
            obst_h = GS_ISNAN(ht) ? GS_INF : (ht - (y - r));
            break;
        }
        if (GS_ISNAN(hold)) {
            edge_s = s; y_edge = y_face; k_edge = cur_k; break;
        }
        y = hold;
        if (fl != 0) y_face = y;
        if (fl == 1) cur_k = -(nx * ux + nz * uz) / fmaxf(ny, 0.2f);
        else if (fl == 2) cur_k = 0.0f;
    }
    out_edge_s = edge_s; out_y_edge = y_edge; out_k_edge = k_edge;
    out_obst_s = obst_s; out_obst_h = obst_h; out_y_last = y;
    if (want_far && edge_s < GS_INF * 0.5f) {
        float hb = y_edge - r;
        s_near = edge_s - 1.73f;
        float sb = edge_s;
        float slim = fmaxf(0.0f, edge_s - 3.0f);
        while (sb >= slim) {
            float h = fr_h_top(sc, x0 + ux * sb, z0 + uz * sb, hb - 0.8f, hb + 0.8f);
            if (!GS_ISNAN(h)) { s_near = sb; break; }
            sb -= FR_DS;
        }
        float sf = s_near + FR_DS;
        float flim = edge_s + FR_GAP_MAX;
        while (sf <= flim) {
            float xx = x0 + ux * sf, zz = z0 + uz * sf;
            float h = fr_h_top(sc, xx, zz, hb - FR_GAP_DROP, hb + 4.5f);
            float rt = fr_rail_top_near(sc, xx, zz, FR_DS + 0.05f, hb - FR_GAP_DROP, hb + 4.5f);
            if (!GS_ISNAN(rt) && (GS_ISNAN(h) || rt > h)) h = rt;
            if (!GS_ISNAN(h)) { s_far = sf; h_far = h; break; }
            sf += 2.0f * FR_DS;
        }
    }
    out_s_near = s_near; out_s_far = s_far; out_h_far = h_far;
}

__device__ __forceinline__ void fr_pyr_node(const SceneData& sc, int lev, int a, int b, float& hmin, float& hmax) {
    if (lev >= 3) {
        int L = lev - 3;
        int dim0 = sc.fr_Pdim[L * 2], dim1 = sc.fr_Pdim[L * 2 + 1];
        if (a < 0 || b < 0 || a >= dim0 || b >= dim1) { hmin = GS_INF; hmax = -GS_INF; return; }
        int o = sc.fr_Poff[L] + a * dim1 + b;
        hmin = sc.fr_Pd[o * 2]; hmax = sc.fr_Pd[o * 2 + 1]; return;
    }
    int sh = 3 - lev;
    int ti = a >> sh, tj = b >> sh;
    if (ti < 0 || tj < 0 || ti >= sc.fr_ntx || tj >= sc.fr_ntz) { hmin = GS_INF; hmax = -GS_INF; return; }
    int t = sc.fr_tiles[ti * sc.fr_ntz + tj];
    if (t < 0) { hmin = GS_INF; hmax = -GS_INF; return; }
    int la = a - (ti << sh), lb = b - (tj << sh);
    if (lev == 2) {
        int o = ((t * 2 + la) * 2 + lb) * 2;
        hmin = sc.fr_P2[o]; hmax = sc.fr_P2[o + 1]; return;
    }
    if (lev == 1) {
        int o = ((t * 4 + la) * 4 + lb) * 2;
        hmin = sc.fr_P1[o]; hmax = sc.fr_P1[o + 1]; return;
    }
    hmin = GS_INF; hmax = -GS_INF;
    int base = ((t * 8 + la) * 8 + lb) * FR_KH;
    for (int k = 0; k < FR_KH; ++k) {
        float h = sc.fr_Hh[base + k];
        if (GS_ISNAN(h)) break;
        hmin = fminf(hmin, h); hmax = fmaxf(hmax, h);
    }
}

__device__ __forceinline__ int fr_first_le(
    float y0, float vy, const float* S1, const float* S2, int a, int b, float v
) {
    if (a > b || (y0 + vy * S1[b] - FR_GPSI * S2[b]) > v) return b + 1;
    int lo = a, hi = b;
    while (lo < hi) {
        int m = (lo + hi) >> 1;
        if ((y0 + vy * S1[m] - FR_GPSI * S2[m]) <= v) hi = m;
        else lo = m + 1;
    }
    return lo;
}

__device__ __forceinline__ int fr_last_ge(
    float y0, float vy, const float* S1, const float* S2, int a, int b, float v
) {
    if (a > b || (y0 + vy * S1[a] - FR_GPSI * S2[a]) < v) return a - 1;
    int lo = a, hi = b;
    while (lo < hi) {
        int m = (lo + hi + 1) >> 1;
        if ((y0 + vy * S1[m] - FR_GPSI * S2[m]) >= v) lo = m;
        else hi = m - 1;
    }
    return lo;
}

__device__ __forceinline__ void fr_contact_window(
    float x0, float y0, float z0, float vx, float vy, float vz, float a_air,
    const float* S1, const float* S2, int na, int ns,
    float cx, float cz, float h, float rc, float hc,
    int& first, float& emin, int& ne
) {
    int n0 = fr_first_le(y0, vy, S1, S2, na, ns, h + rc);
    int n1 = fr_last_ge(y0, vy, S1, S2, na, ns, h);
    first = -1; emin = GS_INF; ne = -1;
    float rc2 = rc * rc;
    for (int n = n0; n <= n1; ++n) {
        float yyn = y0 + vy * S1[n] - FR_GPSI * S2[n];
        float dy = yyn - h;
        float rho2 = rc2 - dy * dy;
        if (rho2 < 0.0f) continue;
        float xfn = x0 + vx * S1[n];
        float zfn = z0 + vz * S1[n];
        float Dn = a_air * S2[n];
        float ddx = fmaxf(fabsf(cx - xfn) - Dn - hc, 0.0f);
        float ddz = fmaxf(fabsf(cz - zfn) - Dn - hc, 0.0f);
        if (ddx * ddx + ddz * ddz > rho2) continue;
        if (first < 0) first = n;
        float e = fmaxf(0.0f, hypotf(cx - xfn, cz - zfn) - sqrtf(rho2));
        if (e < emin) { emin = e; ne = n; }
    }
}

__device__ __forceinline__ void fr_air_scan(
    const SceneData& sc, const float* S1, const float* S2,
    float x0, float y0, float z0, float vx, float vy, float vz, float a_air, float r,
    bool use_x, float excl_x, float excl_z, float excl_r2, int mode,
    uint32_t* stack, // 256 entries in shared mem
    float* res       // [16]
) {
    const int N = FR_N_PSI;
    int na = 0;
    while (na < N) {
        float yy_cur = y0 + vy * S1[na] - FR_GPSI * S2[na];
        float yy_nxt = y0 + vy * S1[na + 1] - FR_GPSI * S2[na + 1];
        if (yy_nxt < yy_cur) break;
        ++na;
    }
    if (na < 1) na = 1;

    int ns = N;
    bool crossed = false;
    for (int n = na; n <= N; ++n) {
        float yyn = y0 + vy * S1[n] - FR_GPSI * S2[n];
        float xfn = x0 + vx * S1[n], zfn = z0 + vz * S1[n], Dn = a_air * S2[n];
        float dfl = fr_death_floor_box(sc, xfn - Dn - r, xfn + Dn + r, zfn - Dn - r, zfn + Dn + r);
        if (yyn < dfl) { ns = n - 1; crossed = true; break; }
    }

    int best_n = N + 1;
    float best_e = GS_INF;
    float fx = GS_NAN, fh = GS_NAN, fz = GS_NAN;
    float ex_ = GS_NAN, eh_ = GS_NAN, ez_ = GS_NAN;
    int en_ = -1;
    float erc_ = GS_NAN, eyc_ = GS_NAN;
    int visited = 0;
    float rc = r + FR_CONTACT_TOL, hc = 0.5f * FR_RES;
    bool done = false;

    if (ns >= na) {
        int top = (sc.fr_n_plev - 1) + 3;
        int sp = 0;
        int top_d0 = sc.fr_Pdim[(sc.fr_n_plev - 1) * 2];
        int top_d1 = sc.fr_Pdim[(sc.fr_n_plev - 1) * 2 + 1];
        for (int a = 0; a < top_d0; ++a) {
            for (int b = 0; b < top_d1; ++b) {
                if (sp < 256) stack[sp++] = ((uint32_t)top << 28) | ((uint32_t)a << 14) | (uint32_t)b;
            }
        }
        while (sp > 0 && !done) {
            uint32_t code = stack[--sp];
            int lev = (int)(code >> 28);
            int a = (int)((code >> 14) & 0x3FFF);
            int b = (int)(code & 0x3FFF);
            ++visited;
            float hmin, hmax;
            fr_pyr_node(sc, lev, a, b, hmin, hmax);
            if (hmin > hmax) continue;
            float span = (float)(1 << lev);
            float bx0 = sc.fr_ox + ((float)a * span - 0.5f) * FR_RES;
            float bx1 = sc.fr_ox + ((float)(a + 1) * span - 0.5f) * FR_RES;
            float bz0 = sc.fr_oz + ((float)b * span - 0.5f) * FR_RES;
            float bz1 = sc.fr_oz + ((float)(b + 1) * span - 0.5f) * FR_RES;
            int n_lo = fr_first_le(y0, vy, S1, S2, na, ns, hmax + rc);
            int n_hi = fr_last_ge(y0, vy, S1, S2, na, ns, hmin);
            if (n_lo > n_hi) continue;
            float Dm = a_air * S2[n_hi] + rc + hc;
            float xflo = x0 + vx * S1[n_lo], xfhi = x0 + vx * S1[n_hi];
            float zflo = z0 + vz * S1[n_lo], zfhi = z0 + vz * S1[n_hi];
            float xl = fminf(xflo, xfhi), xh = fmaxf(xflo, xfhi);
            float zl = fminf(zflo, zfhi), zh = fmaxf(zflo, zfhi);
            if (xh + Dm < bx0 || xl - Dm > bx1 || zh + Dm < bz0 || zl - Dm > bz1) continue;
            if (mode == 0) {
                float gx = fmaxf(0.0f, fmaxf(bx0 - xh, xl - bx1));
                float gz = fmaxf(0.0f, fmaxf(bz0 - zh, zl - bz1));
                float e_lb = fmaxf(0.0f, hypotf(gx, gz) - rc - hc);
                if (n_lo >= best_n && en_ >= 0 && (e_lb > best_e || (e_lb == best_e && n_lo >= en_))) continue;
            }
            if (lev > 0) {
                for (int ca = 0; ca < 2; ++ca) {
                    for (int cb = 0; cb < 2; ++cb) {
                        if (sp < 256) {
                            stack[sp++] = ((uint32_t)(lev - 1) << 28) | ((uint32_t)(2 * a + ca) << 14) | (uint32_t)(2 * b + cb);
                        }
                    }
                }
                continue;
            }
            int t = fr_tile_of(sc, a, b);
            float cx = sc.fr_ox + (float)a * FR_RES;
            float cz = sc.fr_oz + (float)b * FR_RES;
            if (use_x && ((cx - excl_x) * (cx - excl_x) + (cz - excl_z) * (cz - excl_z)) <= excl_r2) continue;
            int base = ((t * 8 + (a & 7)) * 8 + (b & 7)) * FR_KH;
            for (int k = 0; k < FR_KH; ++k) {
                float h = sc.fr_Hh[base + k];
                if (GS_ISNAN(h)) break;
                int n1, ne1; float e1;
                fr_contact_window(x0, y0, z0, vx, vy, vz, a_air, S1, S2, na, ns, cx, cz, h, rc, hc, n1, e1, ne1);
                if (n1 < 0) continue;
                float yyn1 = y0 + vy * S1[n1] - FR_GPSI * S2[n1];
                if (yyn1 < fr_death_y(sc, cx, cz)) continue;
                if (n1 < best_n) { best_n = n1; fx = cx; fh = h; fz = cz; }
                if (e1 < best_e || (e1 == best_e && ne1 < en_)) {
                    best_e = e1; ex_ = cx; eh_ = h; ez_ = cz; en_ = ne1; erc_ = rc; eyc_ = h;
                }
                if (mode == 1) { done = true; break; }
            }
        }
        // Rails
        if (!done && sc.fr_n_seg > 0) {
            float Dm = a_air * S2[ns] + r + 1.0f;
            float xfa = x0 + vx * S1[na], xfs = x0 + vx * S1[ns];
            float zfa = z0 + vz * S1[na], zfs = z0 + vz * S1[ns];
            float xl = fminf(xfa, xfs) - Dm, xh = fmaxf(xfa, xfs) + Dm;
            float zl = fminf(zfa, zfs) - Dm, zh = fmaxf(zfa, zfs) + Dm;
            int ti0 = max((int)floorf((xl - sc.fr_ox + 0.5f * FR_RES) / (FR_RES * FR_TL)), 0);
            int ti1 = min((int)floorf((xh - sc.fr_ox + 0.5f * FR_RES) / (FR_RES * FR_TL)), sc.fr_ntx - 1);
            int tj0 = max((int)floorf((zl - sc.fr_oz + 0.5f * FR_RES) / (FR_RES * FR_TL)), 0);
            int tj1 = min((int)floorf((zh - sc.fr_oz + 0.5f * FR_RES) / (FR_RES * FR_TL)), sc.fr_ntz - 1);
            const float inv_tile = 1.0f / (FR_RES * FR_TL);
            for (int ti = ti0; ti <= ti1 && !done; ++ti) {
                for (int tj = tj0; tj <= tj1 && !done; ++tj) {
                    int c = ti * sc.fr_ntz + tj;
                    for (int q = sc.fr_rstart[c]; q < sc.fr_rstart[c + 1]; ++q) {
                        int s = sc.fr_ritems[q];
                        int o = s * 7;
                        float ax = sc.fr_seg[o], ay = sc.fr_seg[o + 1], az = sc.fr_seg[o + 2];
                        float bx = sc.fr_seg[o + 3], by = sc.fr_seg[o + 4], bz = sc.fr_seg[o + 5];
                        float seg_r = sc.fr_seg[o + 6];
                        int sti0 = max(ti0, (int)floorf((fminf(ax, bx) - sc.fr_ox + 0.5f * FR_RES) * inv_tile));
                        int stj0 = max(tj0, (int)floorf((fminf(az, bz) - sc.fr_oz + 0.5f * FR_RES) * inv_tile));
                        if (ti != sti0 || tj != stj0) continue; // deduplicate across tiles without stamp array
                        float L = sqrtf((bx - ax) * (bx - ax) + (by - ay) * (by - ay) + (bz - az) * (bz - az));
                        int m = max(1, (int)ceilf(L / FR_RES));
                        float rcr = r + seg_r + FR_CONTACT_TOL;
                        for (int u = 0; u <= m; ++u) {
                            float f = (float)u / (float)m;
                            float px = ax + f * (bx - ax), py = ay + f * (by - ay), pz = az + f * (bz - az);
                            if (use_x && ((px - excl_x) * (px - excl_x) + (pz - excl_z) * (pz - excl_z)) <= excl_r2) continue;
                            int n1, ne1; float e1;
                            fr_contact_window(x0, y0, z0, vx, vy, vz, a_air, S1, S2, na, ns, px, pz, py, rcr, 0.0f, n1, e1, ne1);
                            if (n1 < 0) continue;
                            float yyn1 = y0 + vy * S1[n1] - FR_GPSI * S2[n1];
                            if (yyn1 < fr_death_y(sc, px, pz)) continue;
                            if (n1 < best_n) { best_n = n1; fx = px; fh = py + seg_r; fz = pz; }
                            if (e1 < best_e || (e1 == best_e && ne1 < en_)) {
                                best_e = e1; ex_ = px; eh_ = py + seg_r; ez_ = pz; en_ = ne1; erc_ = rcr; eyc_ = py;
                            }
                            if (mode == 1) { done = true; break; }
                        }
                        if (done) break;
                    }
                }
            }
        }
    }
    bool found = best_n <= N;
    res[0] = found ? 1.0f : 0.0f;
    res[1] = found ? (float)best_n : -1.0f;
    res[2] = fx; res[3] = fh; res[4] = fz;
    res[5] = (float)en_; res[6] = ex_; res[7] = eh_; res[8] = ez_; res[9] = best_e;
    res[10] = (float)na; res[11] = (float)ns; res[12] = (float)visited;
    res[13] = erc_; res[14] = eyc_; res[15] = crossed ? 1.0f : 0.0f;
}
