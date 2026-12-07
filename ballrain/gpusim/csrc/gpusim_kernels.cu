#include "gpusim_fastreach.cuh"

// ============================================================================
// Warp reductions
// ============================================================================
__device__ __forceinline__ float warp_min_f(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffffu, val, mask));
    }
    return val;
}

__device__ __forceinline__ void warp_argmin_q(
    float& d, float& qx, float& qy, float& qz, float& lo
) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        float od = __shfl_xor_sync(0xffffffffu, d, mask);
        float oqx = __shfl_xor_sync(0xffffffffu, qx, mask);
        float oqy = __shfl_xor_sync(0xffffffffu, qy, mask);
        float oqz = __shfl_xor_sync(0xffffffffu, qz, mask);
        float olo = __shfl_xor_sync(0xffffffffu, lo, mask);
        if (od < d) {
            d = od; qx = oqx; qy = oqy; qz = oqz; lo = olo;
        }
    }
}

// ============================================================================
// Helper: add/merge contact into per-env mind list (max 8 merged contacts)
// ============================================================================
__device__ __forceinline__ void insert_mind_contact(
    int& count, float* gaps, float* norms, int32_t* surfs, int32_t* flags,
    int32_t* partners, float* pvels,
    float gap, float nx, float ny, float nz,
    int32_t surf, int32_t flg, int32_t partner, float pvx, float pvy, float pvz
) {
    if (gap >= FT_NO_CONTACT_GAP) return;
    // Merge with existing contact of same partner & similar normal (cos > 0.85)
    for (int i = 0; i < count; ++i) {
        if (partners[i] == partner) {
            float dot = norms[i * 3] * nx + norms[i * 3 + 1] * ny + norms[i * 3 + 2] * nz;
            if (dot > FT_CONTACT_MERGE_COS) {
                if (gap < gaps[i]) {
                    gaps[i] = gap;
                    norms[i * 3] = nx; norms[i * 3 + 1] = ny; norms[i * 3 + 2] = nz;
                    surfs[i] = surf; flags[i] = flg;
                    pvels[i * 3] = pvx; pvels[i * 3 + 1] = pvy; pvels[i * 3 + 2] = pvz;
                }
                return;
            }
        }
    }
    if (count < GPUSIM_MAX_MIND) {
        int i = count++;
        gaps[i] = gap;
        norms[i * 3] = nx; norms[i * 3 + 1] = ny; norms[i * 3 + 2] = nz;
        surfs[i] = surf; flags[i] = flg; partners[i] = partner;
        pvels[i * 3] = pvx; pvels[i * 3 + 1] = pvy; pvels[i * 3 + 2] = pvz;
    } else {
        int worst = 0;
        for (int i = 1; i < GPUSIM_MAX_MIND; ++i) {
            if (gaps[i] > gaps[worst]) worst = i;
        }
        if (gap < gaps[worst]) {
            gaps[worst] = gap;
            norms[worst * 3] = nx; norms[worst * 3 + 1] = ny; norms[worst * 3 + 2] = nz;
            surfs[worst] = surf; flags[worst] = flg; partners[worst] = partner;
            pvels[worst * 3] = pvx; pvels[worst * 3 + 1] = pvy; pvels[worst * 3 + 2] = pvz;
        }
    }
}

// ============================================================================
// Helper: reset one environment in-place
// ============================================================================
__device__ __forceinline__ void reset_single_env(
    int b, const SceneData& sc, const SimParams& prm, EnvStatePtrs& st,
    const float* spawn_pos, const float* spawn_vel, const int32_t* spawn_sec, const int32_t* spawn_bt
) {
    uint64_t rng = st.rng_state[b];
    if (rng == 0ULL) rng = (uint64_t)(b + 1) * 0x9E3779B97F4A7C15ULL;

    int sp_idx = 0;
    if (prm.n_spawns > 1) {
        sp_idx = (int)(xorshift64(rng) % (uint64_t)prm.n_spawns);
    }

    float px = spawn_pos[sp_idx * 3];
    float py = spawn_pos[sp_idx * 3 + 1];
    float pz = spawn_pos[sp_idx * 3 + 2];
    float vx = spawn_vel[sp_idx * 3];
    float vy = spawn_vel[sp_idx * 3 + 1];
    float vz = spawn_vel[sp_idx * 3 + 2];
    int32_t sec = spawn_sec[sp_idx];
    int32_t bt = spawn_bt[sp_idx];

    st.pos[b * 3] = px; st.pos[b * 3 + 1] = py; st.pos[b * 3 + 2] = pz;
    st.vel[b * 3] = vx; st.vel[b * 3 + 1] = vy; st.vel[b * 3 + 2] = vz;
    st.omega[b * 3] = 0.0f; st.omega[b * 3 + 1] = 0.0f; st.omega[b * 3 + 2] = 0.0f;
    st.quat[b * 4] = 0.0f; st.quat[b * 4 + 1] = 0.0f; st.quat[b * 4 + 2] = 0.0f; st.quat[b * 4 + 3] = 1.0f;
    st.ball_type[b] = bt;
    st.sector[b] = sec;
    st.checkpoints[b] = max(0, sec - 1);
    st.lives[b] = 3;
    st.points[b] = 1000.0f;
    st.sr_ms[b] = 0.0f;
    st.frames_since_cp[b] = 0;
    st.ep_steps[b] = 0;
    st.ep_id[b] += (int64_t)prm.B;
    st.trafo_timer[b] = 0;
    st.trafo_target[b] = bt;
    st.trafo_cooldown[b] = 0;
    st.keeper_age[b] = 0;
    st.air_streak[b] = 0;
    st.pickup_mask[b] = 0;

    // Reset dynamic boxes
    for (int i = 0; i < GPUSIM_N_BOX; ++i) {
        int o = (b * GPUSIM_N_BOX + i) * 3;
        st.box_pos[o] = sc.init_box_pos[i * 3];
        st.box_pos[o + 1] = sc.init_box_pos[i * 3 + 1];
        st.box_pos[o + 2] = sc.init_box_pos[i * 3 + 2];
        st.box_vel[o] = 0.0f; st.box_vel[o + 1] = 0.0f; st.box_vel[o + 2] = 0.0f;
    }
    // Reset dynamic prop spheres
    for (int i = 0; i < GPUSIM_N_PROP; ++i) {
        int o = (b * GPUSIM_N_PROP + i) * 3;
        st.prop_pos[o] = sc.init_prop_pos[i * 3];
        st.prop_pos[o + 1] = sc.init_prop_pos[i * 3 + 1];
        st.prop_pos[o + 2] = sc.init_prop_pos[i * 3 + 2];
        st.prop_vel[o] = 0.0f; st.prop_vel[o + 1] = 0.0f; st.prop_vel[o + 2] = 0.0f;
    }
    st.balloon_pos[b * 3] = sc.balloon_init_x;
    st.balloon_pos[b * 3 + 1] = sc.balloon_init_y;
    st.balloon_pos[b * 3 + 2] = sc.balloon_init_z;
    st.balloon_vel[b * 3] = 0.0f; st.balloon_vel[b * 3 + 1] = 0.0f; st.balloon_vel[b * 3 + 2] = 0.0f;

    // Sample domain randomization parameters
    float f_sc = 1.0f + prm.dr_friction_std * rand_normal(rng);
    float e_sc = 1.0f + prm.dr_restitution_std * rand_normal(rng);
    float d_sc = 1.0f + prm.dr_damping_std * rand_normal(rng);
    int k_steps = 20;
    if (prm.dr_keeper_jitter > 0) {
        int span = 2 * prm.dr_keeper_jitter + 1;
        k_steps = max(4, 20 - prm.dr_keeper_jitter + (int)(xorshift64(rng) % (uint64_t)span));
    }
    st.dr_params[b * 4 + 0] = fminf(fmaxf(f_sc, 0.7f), 1.3f);
    st.dr_params[b * 4 + 1] = fminf(fmaxf(e_sc, 0.7f), 1.3f);
    st.dr_params[b * 4 + 2] = fminf(fmaxf(d_sc, 0.7f), 1.3f);
    st.dr_params[b * 4 + 3] = (float)k_steps;
    st.rng_state[b] = rng;

    // Initial path projection & reward baseline
    float ps, pd, ptx, ptz, pqx, pqy, pqz; bool pjump;
    path_project(sc, px, py, pz, sec, false, 0.0f,
                 prm.path_back, prm.path_ahead, prm.path_margin, prm.path_reacquire,
                 ps, pd, ptx, ptz, pqx, pqy, pqz, pjump);
    st.path_s[b] = ps;
    st.path_dist[b] = pd;
    st.path_tx[b] = ptx;
    st.path_tz[b] = ptz;
    st.rew_s[b] = ps;
    st.rew_held[b] = 0.0f;
    st.rew_sec_paid[b] = 0.0f;
    st.rew_sr[b] = 0.0f;
    st.rew_pts[b] = 1000.0f;
    st.rew_lives[b] = 3;
    st.rew_cp[b] = max(0, sec - 1);

    // Clear contacts for reset frame (or probe initial contacts)
    st.mind_count[b] = 0;
    st.fric_count[b] = 0;
    st.supported[b] = 0;
    st.contact_pt[b * 3] = px;
    st.contact_pt[b * 3 + 1] = py - get_ball_spec(bt).radius;
    st.contact_pt[b * 3 + 2] = pz;
    st.step_term[b] = 0;
    st.step_trunc[b] = 0;
    st.step_finish[b] = 0;
    st.step_reward[b] = 0.0f;
}

// ============================================================================
// Kernel 1: k_physics_step (1 thread per env)
// ============================================================================
extern "C" __global__ void k_physics_step(
    SceneData sc, SimParams prm, EnvStatePtrs st, const int64_t* actions
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= prm.B) return;

    int act = (int)actions[b];
    if (act < 0 || act >= GPUSIM_N_ACT) act = 0;

    // ARROWS9 world push (ux, uz): 1=U(+z), 2=D(-z), 3=L(-x), 4=R(+x), 5=UL, 6=UR, 7=DL, 8=DR
    static const float k_ux[9] = {0.f, 0.f, 0.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f};
    static const float k_uz[9] = {0.f, 1.f, -1.f, 0.f, 0.f, 1.f, 1.f, -1.f, -1.f};
    float ux = k_ux[act];
    float uz = k_uz[act];

    float px = st.pos[b * 3], py = st.pos[b * 3 + 1], pz = st.pos[b * 3 + 2];
    float vx = st.vel[b * 3], vy = st.vel[b * 3 + 1], vz = st.vel[b * 3 + 2];
    float wx = st.omega[b * 3], wy = st.omega[b * 3 + 1], wz = st.omega[b * 3 + 2];
    float qx = st.quat[b * 4], qy = st.quat[b * 4 + 1], qz = st.quat[b * 4 + 2], qw = st.quat[b * 4 + 3];

    int32_t bt = st.ball_type[b];
    int32_t sec = st.sector[b];
    int32_t cp = st.checkpoints[b];
    int32_t lives = st.lives[b];
    float pts = st.points[b];
    float sr_ms = st.sr_ms[b];
    int32_t t_timer = st.trafo_timer[b];
    int32_t t_target = st.trafo_target[b];
    int32_t t_cool = st.trafo_cooldown[b];
    int32_t k_age = st.keeper_age[b];
    int32_t a_streak = st.air_streak[b];
    int32_t pk_mask = st.pickup_mask[b];

    float dr_f = st.dr_params[b * 4 + 0];
    float dr_e = st.dr_params[b * 4 + 1];
    float dr_d = st.dr_params[b * 4 + 2];
    int keeper_max = max(1, (int)st.dr_params[b * 4 + 3]);

    // Local contact storage
    int m_cnt = 0;
    float m_gap[GPUSIM_MAX_MIND];
    float m_norm[GPUSIM_MAX_MIND * 3];
    int32_t m_surf[GPUSIM_MAX_MIND];
    int32_t m_flg[GPUSIM_MAX_MIND];
    int32_t m_part[GPUSIM_MAX_MIND];
    float m_pvel[GPUSIM_MAX_MIND * 3];

    int f_cnt = 0;
    float f_press[GPUSIM_MAX_FRIC];
    float f_norm[GPUSIM_MAX_FRIC * 3];
    int32_t f_rail[GPUSIM_MAX_FRIC];

    bool died = false;
    bool finished = false;
    const float dt = 1.0f / 66.0f;
    const float dt_game_ms = (1000.0f / 264.0f) * (float)prm.action_repeat;
    int n_psi = max(1, prm.action_repeat / 2);

    // Update PE_Balloon_Platform gentle harmonic motion (active in S4)
    float t_game_s = (sr_ms + dt_game_ms) * 0.001f;
    float b_x = sc.balloon_init_x + 0.8f * sinf(t_game_s * 0.9f);
    float b_y = sc.balloon_init_y + 1.0f * sinf(t_game_s * 1.1f);
    float b_z = sc.balloon_init_z + 0.1f * cosf(t_game_s * 0.7f);
    float b_vx = 0.5f * 0.8f * 0.9f * cosf(t_game_s * 0.9f);
    float b_vy = 0.5f * 1.0f * 1.1f * cosf(t_game_s * 1.1f);
    float b_vz = -0.5f * 0.1f * 0.7f * sinf(t_game_s * 0.7f);
    st.balloon_pos[b * 3] = b_x; st.balloon_pos[b * 3 + 1] = b_y; st.balloon_pos[b * 3 + 2] = b_z;
    st.balloon_vel[b * 3] = b_vx; st.balloon_vel[b * 3 + 1] = b_vy; st.balloon_vel[b * 3 + 2] = b_vz;

    if (t_timer > 0) {
        t_timer -= 1;
        vx = 0.0f; vy = 0.0f; vz = 0.0f;
        wx = 0.0f; wy = 0.0f; wz = 0.0f;
        if (t_timer == 0) {
            bt = t_target;
            t_cool = 30;
        }
    } else {
        if (t_cool > 0) --t_cool;
        BallSpec sp = get_ball_spec(bt);
        float r = sp.radius;
        float inv_m = 1.0f / sp.mass;
        float I_ball = 0.4f * sp.mass * r * r;
        float inv_I = 1.0f / I_ball;
        float m_eff_t = sp.mass / 3.5f; // 1 / (1/m + r^2 / I) = m / 3.5

        for (int sub = 0; sub < n_psi; ++sub) {
            float lam_lin = 1.0f - (sp.lin_damp * dr_d) * dt;
            float lam_rot = 1.0f - (sp.rot_damp * dr_d) * dt;
            float accel_k = sp.force * inv_m;
            vx = vx * lam_lin + accel_k * ux;
            vy = vy * lam_lin - FR_GRAVITY * dt;
            vz = vz * lam_lin + accel_k * uz;
            wx *= lam_rot; wy *= lam_rot; wz *= lam_rot;

            m_cnt = 0;
            // 1. Static Grid2D triangle broadphase (radius + NO_CONTACT_GAP)
            float q_rad = r + FT_NO_CONTACT_GAP;
            int c0x = max((int)floorf((px - q_rad - sc.tri_g_ox) * sc.tri_g_inv_cell), 0);
            int c1x = min((int)floorf((px + q_rad - sc.tri_g_ox) * sc.tri_g_inv_cell), sc.tri_g_nx - 1);
            int c0z = max((int)floorf((pz - q_rad - sc.tri_g_oz) * sc.tri_g_inv_cell), 0);
            int c1z = min((int)floorf((pz + q_rad - sc.tri_g_oz) * sc.tri_g_inv_cell), sc.tri_g_nz - 1);
            float q_rad2 = q_rad * q_rad;

            for (int cx = c0x; cx <= c1x; ++cx) {
                for (int cz = c0z; cz <= c1z; ++cz) {
                    int cell = cx * sc.tri_g_nz + cz;
                    int s0 = sc.tri_g_start[cell], s1 = sc.tri_g_start[cell + 1];
                    for (int j = s0; j < s1; ++j) {
                        int t = sc.tri_g_items[j];
                        int o3 = t * 3;
                        float ax = sc.tri_A[o3], ay = sc.tri_A[o3 + 1], az = sc.tri_A[o3 + 2];
                        float bx = sc.tri_B[o3], by = sc.tri_B[o3 + 1], bz = sc.tri_B[o3 + 2];
                        float ccx = sc.tri_C[o3], ccy = sc.tri_C[o3 + 1], ccz = sc.tri_C[o3 + 2];
                        // Quick Y AABB reject
                        float miny = fminf(ay, fminf(by, ccy));
                        float maxy = fmaxf(ay, fmaxf(by, ccy));
                        if (py + q_rad < miny || py - q_rad > maxy) continue;
                        float qx_c, qy_c, qz_c;
                        closest_point_tri(px, py, pz, ax, ay, az, bx, by, bz, ccx, ccy, ccz, qx_c, qy_c, qz_c);
                        float dx = px - qx_c, dy = py - qy_c, dz = pz - qz_c;
                        float d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 >= q_rad2) continue;
                        float d = sqrtf(d2);
                        float nx, ny, nz;
                        if (d > 1e-6f) {
                            float inv_d = 1.0f / d;
                            nx = dx * inv_d; ny = dy * inv_d; nz = dz * inv_d;
                        } else {
                            nx = sc.tri_N[o3]; ny = sc.tri_N[o3 + 1]; nz = sc.tri_N[o3 + 2];
                        }
                        float gap = d - r;
                        int32_t flg = sc.tri_is_rail[t] ? 1 : 0;
                        insert_mind_contact(m_cnt, m_gap, m_norm, m_surf, m_flg, m_part, m_pvel,
                                            gap, nx, ny, nz, (int32_t)sc.tri_surf[t], flg, sc.tri_owner[t], 0.f, 0.f, 0.f);
                    }
                }
            }

            // 2. Dynamic Boxes (P_Box x6 + P_Modul_34 x1)
            for (int i = 0; i < GPUSIM_N_BOX; ++i) {
                if (sc.init_box_sec[i] != sec) continue;
                int o = (b * GPUSIM_N_BOX + i) * 3;
                float bx = st.box_pos[o], by = st.box_pos[o + 1], bz = st.box_pos[o + 2];
                float hx = sc.init_box_half[i * 3], hy = sc.init_box_half[i * 3 + 1], hz = sc.init_box_half[i * 3 + 2];
                float qx_b = fminf(fmaxf(px, bx - hx), bx + hx);
                float qy_b = fminf(fmaxf(py, by - hy), by + hy);
                float qz_b = fminf(fmaxf(pz, bz - hz), bz + hz);
                float dx = px - qx_b, dy = py - qy_b, dz = pz - qz_b;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 >= q_rad2) continue;
                float d = sqrtf(d2);
                float nx = 0.f, ny = 1.f, nz = 0.f;
                if (d > 1e-6f) {
                    float inv_d = 1.0f / d;
                    nx = dx * inv_d; ny = dy * inv_d; nz = dz * inv_d;
                }
                float bvx = st.box_vel[o], bvy = st.box_vel[o + 1], bvz = st.box_vel[o + 2];
                insert_mind_contact(m_cnt, m_gap, m_norm, m_surf, m_flg, m_part, m_pvel,
                                    d - r, nx, ny, nz, 4, 2, 100000 + i, bvx, bvy, bvz);
            }

            // 3. P_Modul_01 pushers (S3)
            if (sec == 3) {
                for (int i = 0; i < GPUSIM_N_PUSHER; ++i) {
                    float ppx = sc.pusher_pos[i * 3], ppy = sc.pusher_pos[i * 3 + 1], ppz = sc.pusher_pos[i * 3 + 2];
                    // Pusher trough + swinging arm (kicks ball if inside trough)
                    float qx_p = fminf(fmaxf(px, ppx - 2.0f), ppx + 2.0f);
                    float qy_p = fminf(fmaxf(py, ppy - 1.5f), ppy + 2.5f);
                    float qz_p = fminf(fmaxf(pz, ppz - 3.5f), ppz + 3.5f);
                    float dx = px - qx_p, dy = py - qy_p, dz = pz - qz_p;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < q_rad2) {
                        float d = sqrtf(d2);
                        float nx = (d > 1e-6f) ? (dx / d) : 0.f;
                        float ny = (d > 1e-6f) ? (dy / d) : 1.f;
                        float nz = (d > 1e-6f) ? (dz / d) : 0.f;
                        // Periodic pusher motion along -z / +y in trough
                        float cyc = sinf(t_game_s * 3.0f + (float)i * 1.57f);
                        float pvz = (cyc > 0.3f) ? -6.0f : 0.0f;
                        insert_mind_contact(m_cnt, m_gap, m_norm, m_surf, m_flg, m_part, m_pvel,
                                            d - r, nx, ny, nz, 2, 2, 100200 + i, 0.f, 0.f, pvz);
                    }
                }
            }

            // 4. Prop spheres (P_Ball_*)
            for (int i = 0; i < GPUSIM_N_PROP; ++i) {
                if (sc.init_prop_sec[i] != sec) continue;
                int o = (b * GPUSIM_N_PROP + i) * 3;
                float sbx = st.prop_pos[o], sby = st.prop_pos[o + 1], sbz = st.prop_pos[o + 2];
                float dx = px - sbx, dy = py - sby, dz = pz - sbz;
                float d2 = dx * dx + dy * dy + dz * dz;
                float pr = 2.0f;
                if (d2 >= (q_rad + pr) * (q_rad + pr)) continue;
                float d = sqrtf(d2);
                float nx = (d > 1e-6f) ? (dx / d) : 0.f;
                float ny = (d > 1e-6f) ? (dy / d) : 1.f;
                float nz = (d > 1e-6f) ? (dz / d) : 0.f;
                float gap = d - (r + pr);
                float pvx = st.prop_vel[o], pvy = st.prop_vel[o + 1], pvz = st.prop_vel[o + 2];
                insert_mind_contact(m_cnt, m_gap, m_norm, m_surf, m_flg, m_part, m_pvel,
                                    gap, nx, ny, nz, 4, 2, 100100 + i, pvx, pvy, pvz);
            }

            // 5. PE_Balloon_Platform (S4)
            if (sec == 4) {
                float qx_l = fminf(fmaxf(px, b_x - 6.4f), b_x + 6.4f);
                float qy_l = fminf(fmaxf(py, b_y - 2.1f), b_y + 2.1f);
                float qz_l = fminf(fmaxf(pz, b_z - 4.35f), b_z + 4.35f);
                float dx = px - qx_l, dy = py - qy_l, dz = pz - qz_l;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < q_rad2) {
                    float d = sqrtf(d2);
                    float nx = (d > 1e-6f) ? (dx / d) : 0.f;
                    float ny = (d > 1e-6f) ? (dy / d) : 1.f;
                    float nz = (d > 1e-6f) ? (dz / d) : 0.f;
                    insert_mind_contact(m_cnt, m_gap, m_norm, m_surf, m_flg, m_part, m_pvel,
                                        d - r, nx, ny, nz, 2, 2, 100300, b_vx, b_vy, b_vz);
                }
            }

            // Sort mind contacts by gap (insertion sort on <= 8 entries)
            for (int i = 1; i < m_cnt; ++i) {
                float g = m_gap[i];
                float n0 = m_norm[i * 3], n1 = m_norm[i * 3 + 1], n2 = m_norm[i * 3 + 2];
                int32_t s = m_surf[i], fl = m_flg[i], pt = m_part[i];
                float pv0 = m_pvel[i * 3], pv1 = m_pvel[i * 3 + 1], pv2 = m_pvel[i * 3 + 2];
                int j = i - 1;
                while (j >= 0 && m_gap[j] > g) {
                    m_gap[j + 1] = m_gap[j];
                    m_norm[(j + 1) * 3] = m_norm[j * 3]; m_norm[(j + 1) * 3 + 1] = m_norm[j * 3 + 1]; m_norm[(j + 1) * 3 + 2] = m_norm[j * 3 + 2];
                    m_surf[j + 1] = m_surf[j]; m_flg[j + 1] = m_flg[j]; m_part[j + 1] = m_part[j];
                    m_pvel[(j + 1) * 3] = m_pvel[j * 3]; m_pvel[(j + 1) * 3 + 1] = m_pvel[j * 3 + 1]; m_pvel[(j + 1) * 3 + 2] = m_pvel[j * 3 + 2];
                    --j;
                }
                m_gap[j + 1] = g;
                m_norm[(j + 1) * 3] = n0; m_norm[(j + 1) * 3 + 1] = n1; m_norm[(j + 1) * 3 + 2] = n2;
                m_surf[j + 1] = s; m_flg[j + 1] = fl; m_part[j + 1] = pt;
                m_pvel[(j + 1) * 3] = pv0; m_pvel[(j + 1) * 3 + 1] = pv1; m_pvel[(j + 1) * 3 + 2] = pv2;
            }

            // 6. PGS Rigid-Body Rolling Solver + keeper ramp
            int act_idx[GPUSIM_MAX_FRIC];
            int n_act = 0;
            for (int i = 0; i < m_cnt && n_act < GPUSIM_MAX_FRIC; ++i) {
                if (m_gap[i] < FT_GEOM_EPS) act_idx[n_act++] = i;
            }
            if (n_act > 0) {
                k_age = min(keeper_max, k_age + 1);
                a_streak = 0;
            } else {
                ++a_streak;
                if (a_streak > 2) k_age = 0;
            }
            float k_ramp = fminf(1.0f, (float)(k_age + 1) / (float)keeper_max);

            float jn_acc[GPUSIM_MAX_FRIC] = {0.f, 0.f, 0.f, 0.f};
            float jtx_acc[GPUSIM_MAX_FRIC] = {0.f, 0.f, 0.f, 0.f};
            float jty_acc[GPUSIM_MAX_FRIC] = {0.f, 0.f, 0.f, 0.f};
            float jtz_acc[GPUSIM_MAX_FRIC] = {0.f, 0.f, 0.f, 0.f};

            float mu_eff = sp.friction * 0.7f * dr_f;
            float e_eff = fminf(fmaxf(sp.elasticity * 0.3f * dr_e, 0.0f), 0.9f);
            if (n_act > 0) {
                float vn_init[GPUSIM_MAX_FRIC];
                for (int c = 0; c < n_act; ++c) {
                    int i = act_idx[c];
                    float rvx = vx - m_pvel[i * 3], rvy = vy - m_pvel[i * 3 + 1], rvz = vz - m_pvel[i * 3 + 2];
                    vn_init[c] = rvx * m_norm[i * 3] + rvy * m_norm[i * 3 + 1] + rvz * m_norm[i * 3 + 2];
                }
                for (int it = 0; it < 3; ++it) {
                    for (int c = 0; c < n_act; ++c) {
                        int i = act_idx[c];
                        float nx = m_norm[i * 3], ny = m_norm[i * 3 + 1], nz = m_norm[i * 3 + 2];
                        float pvx = m_pvel[i * 3], pvy = m_pvel[i * 3 + 1], pvz = m_pvel[i * 3 + 2];
                        float vn = (vx - pvx) * nx + (vy - pvy) * ny + (vz - pvz) * nz;
                        float pen = fmaxf(0.0f, -m_gap[i] - 0.004f);
                        float bounce = (vn_init[c] < -1.5f) ? (-e_eff * vn_init[c]) : 0.0f;
                        float baumgarte = (0.25f * pen / dt) * k_ramp;
                        float dvn = fmaxf(bounce, baumgarte) - vn;
                        float jn_old = jn_acc[c];
                        float jn_new = fmaxf(0.0f, jn_old + sp.mass * dvn);
                        float djn = jn_new - jn_old;
                        jn_acc[c] = jn_new;
                        vx += (djn * inv_m) * nx;
                        vy += (djn * inv_m) * ny;
                        vz += (djn * inv_m) * nz;

                        // Rolling contact point velocity: (v - v_p) + omega x (-r * n)
                        float rx = -r * nx, ry = -r * ny, rz = -r * nz;
                        float cx_v = (vx - pvx) + (wy * rz - wz * ry);
                        float cy_v = (vy - pvy) + (wz * rx - wx * rz);
                        float cz_v = (vz - pvz) + (wx * ry - wy * rx);
                        float c_n = cx_v * nx + cy_v * ny + cz_v * nz;
                        float vtx = cx_v - c_n * nx, vty = cy_v - c_n * ny, vtz = cz_v - c_n * nz;

                        float jtx_old = jtx_acc[c], jty_old = jty_acc[c], jtz_old = jtz_acc[c];
                        float jtx_try = jtx_old - m_eff_t * vtx;
                        float jty_try = jty_old - m_eff_t * vty;
                        float jtz_try = jtz_old - m_eff_t * vtz;
                        float max_jt = mu_eff * jn_new;
                        float jt_mag = sqrtf(jtx_try * jtx_try + jty_try * jty_try + jtz_try * jtz_try);
                        if (jt_mag > max_jt && jt_mag > 1e-12f) {
                            float sc_f = max_jt / jt_mag;
                            jtx_try *= sc_f; jty_try *= sc_f; jtz_try *= sc_f;
                        }
                        float djtx = jtx_try - jtx_old, djty = jty_try - jty_old, djtz = jtz_try - jtz_old;
                        jtx_acc[c] = jtx_try; jty_acc[c] = jty_try; jtz_acc[c] = jtz_try;
                        vx += djtx * inv_m; vy += djty * inv_m; vz += djtz * inv_m;
                        wx += (ry * djtz - rz * djty) * inv_I;
                        wy += (rz * djtx - rx * djtz) * inv_I;
                        wz += (rx * djty - ry * djtx) * inv_I;
                    }
                }
                // Apply impulse reactions to dynamic boxes / prop spheres on last iteration
                f_cnt = n_act;
                for (int c = 0; c < n_act; ++c) {
                    int i = act_idx[c];
                    f_press[c] = jn_acc[c] / dt;
                    f_norm[c * 3] = m_norm[i * 3]; f_norm[c * 3 + 1] = m_norm[i * 3 + 1]; f_norm[c * 3 + 2] = m_norm[i * 3 + 2];
                    f_rail[c] = (m_flg[i] & 1);

                    int32_t part = m_part[i];
                    if (part >= 100000 && part < 100000 + GPUSIM_N_BOX) {
                        int bi = part - 100000;
                        float bm = sc.init_box_mass[bi];
                        int bo = (b * GPUSIM_N_BOX + bi) * 3;
                        // Slot 6 is P_Modul_34: Stone-only pushable heavy cube
                        float inv_bm = (bm > 0.f && !(bi == 6 && bt != 2)) ? (1.0f / bm) : 0.f;
                        st.box_vel[bo]     -= (jn_acc[c] * m_norm[i * 3]     + jtx_acc[c]) * inv_bm;
                        st.box_vel[bo + 1] -= (jn_acc[c] * m_norm[i * 3 + 1] + jty_acc[c]) * inv_bm;
                        st.box_vel[bo + 2] -= (jn_acc[c] * m_norm[i * 3 + 2] + jtz_acc[c]) * inv_bm;
                    } else if (part >= 100100 && part < 100100 + GPUSIM_N_PROP) {
                        int pi = part - 100100;
                        BallSpec psp = get_ball_spec((int32_t)sc.init_prop_type[pi]);
                        int po = (b * GPUSIM_N_PROP + pi) * 3;
                        float inv_pm = 1.0f / psp.mass;
                        st.prop_vel[po]     -= (jn_acc[c] * m_norm[i * 3]     + jtx_acc[c]) * inv_pm;
                        st.prop_vel[po + 1] -= (jn_acc[c] * m_norm[i * 3 + 1] + jty_acc[c]) * inv_pm;
                        st.prop_vel[po + 2] -= (jn_acc[c] * m_norm[i * 3 + 2] + jtz_acc[c]) * inv_pm;
                    }
                }
            } else {
                f_cnt = 0;
            }

            // Integrate ball position & quaternion
            px += vx * dt;
            py += vy * dt;
            pz += vz * dt;
            // Positional depenetration guard
            for (int c = 0; c < n_act; ++c) {
                int i = act_idx[c];
                if (m_gap[i] < -0.01f) {
                    float push = 0.5f * (-m_gap[i] - 0.01f) * k_ramp;
                    px += m_norm[i * 3] * push;
                    py += m_norm[i * 3 + 1] * push;
                    pz += m_norm[i * 3 + 2] * push;
                }
            }
            integrate_quat(qx, qy, qz, qw, wx, wy, wz, dt);

            // Step active dynamic boxes (gravity + damping + static floor clamping)
            for (int i = 0; i < GPUSIM_N_BOX; ++i) {
                if (sc.init_box_sec[i] != sec) continue;
                int o = (b * GPUSIM_N_BOX + i) * 3;
                float bvx = st.box_vel[o], bvy = st.box_vel[o + 1], bvz = st.box_vel[o + 2];
                if (fabsf(bvx) + fabsf(bvy) + fabsf(bvz) < 1e-4f) continue;
                bvx *= 0.92f; bvz *= 0.92f;
                bvy = bvy * 0.98f - FR_GRAVITY * dt;
                float bx = st.box_pos[o] + bvx * dt;
                float by = st.box_pos[o + 1] + bvy * dt;
                float bz = st.box_pos[o + 2] + bvz * dt;
                float hy = sc.init_box_half[i * 3 + 1];
                float fy = ray_down_static(sc, bx, by + 1.0f, bz);
                if (!GS_ISNAN(fy) && by - hy < fy) {
                    by = fy + hy;
                    if (bvy < 0.0f) bvy = 0.0f;
                }
                st.box_pos[o] = bx; st.box_pos[o + 1] = by; st.box_pos[o + 2] = bz;
                st.box_vel[o] = bvx; st.box_vel[o + 1] = bvy; st.box_vel[o + 2] = bvz;
            }

            // Step active prop spheres
            for (int i = 0; i < GPUSIM_N_PROP; ++i) {
                if (sc.init_prop_sec[i] != sec) continue;
                int o = (b * GPUSIM_N_PROP + i) * 3;
                float pvx = st.prop_vel[o], pvy = st.prop_vel[o + 1], pvz = st.prop_vel[o + 2];
                if (fabsf(pvx) + fabsf(pvy) + fabsf(pvz) < 1e-4f) continue;
                pvx *= 0.97f; pvz *= 0.97f;
                pvy = pvy * 0.98f - FR_GRAVITY * dt;
                float sx = st.prop_pos[o] + pvx * dt;
                float sy = st.prop_pos[o + 1] + pvy * dt;
                float sz = st.prop_pos[o + 2] + pvz * dt;
                float fy = ray_down_static(sc, sx, sy + 1.0f, sz);
                if (!GS_ISNAN(fy) && sy - 2.0f < fy) {
                    sy = fy + 2.0f;
                    if (pvy < 0.0f) pvy = 0.0f;
                }
                st.prop_pos[o] = sx; st.prop_pos[o + 1] = sy; st.prop_pos[o + 2] = sz;
                st.prop_vel[o] = pvx; st.prop_vel[o + 1] = pvy; st.prop_vel[o + 2] = pvz;
            }
        } // substeps

        // 7. Check P_Trafo_* triggers
        if (t_cool == 0) {
            for (int i = 0; i < sc.n_trafo; ++i) {
                int32_t targ = sc.trafo_target[i];
                if (targ == bt) continue;
                float tx = sc.trafo_pos[i * 3], ty = sc.trafo_pos[i * 3 + 1], tz = sc.trafo_pos[i * 3 + 2];
                float dx = px - tx, dz = pz - tz;
                if (dx * dx + dz * dz < 4.84f && fabsf(py - (ty + 2.0f)) < 3.0f) {
                    t_timer = prm.trafo_freeze_steps;
                    t_target = targ;
                    px = tx; py = ty + 2.0f; pz = tz;
                    vx = 0.f; vy = 0.f; vz = 0.f;
                    wx = 0.f; wy = 0.f; wz = 0.f;
                    break;
                }
            }
        }

        // 8. Check 15 Pickups
        for (int i = 0; i < sc.n_pickups; ++i) {
            if ((pk_mask & (1 << i)) != 0) continue;
            if (sc.pickup_sec[i] != sec) continue;
            float kx = sc.pickup_pos[i * 3], ky = sc.pickup_pos[i * 3 + 1], kz = sc.pickup_pos[i * 3 + 2];
            float dx = px - kx, dy = py - ky, dz = pz - kz;
            float pr_rad = sc.pickup_is_life[i] ? 4.5f : 3.0f;
            if (dx * dx + dy * dy + dz * dz <= pr_rad * pr_rad) {
                pk_mask |= (1 << i);
                if (sc.pickup_is_life[i]) {
                    lives += 1;
                } else {
                    pts += prm.pending_followers_as_points ? 220.0f : 100.0f;
                }
            }
        }

        // 9. Check 3 Checkpoints
        if (cp < GPUSIM_N_CP) {
            float cx = sc.cp_pos[cp * 3], cy = sc.cp_pos[cp * 3 + 1], cz = sc.cp_pos[cp * 3 + 2];
            float dx = px - cx, dz = pz - cz;
            if (dx * dx + dz * dz < 25.0f && fabsf(py - cy) < 5.0f) {
                ++cp;
                sec = cp + 1;
                st.frames_since_cp[b] = 0;
            }
        }

        // 10. Check LevelFinish (PE_Balloon_Platform in S4)
        if (sec == 4) {
            if (fabsf(px - b_x) < 5.5f && fabsf(pz - b_z) < 4.5f && py >= b_y - 3.0f && py <= b_y + 4.5f) {
                finished = true;
            }
        }

        // 11. Check BallOff (DepthTestCubes + void_y)
        if (!finished) {
            if (py < sc.fr_void_y) {
                died = true;
            } else {
                for (int d = 0; d < sc.n_depth; ++d) {
                    int o = d * 6;
                    if (sc.depth_boxes[o] <= px && px <= sc.depth_boxes[o + 3] &&
                        sc.depth_boxes[o + 2] <= pz && pz <= sc.depth_boxes[o + 5] &&
                        py <= sc.depth_boxes[o + 4] + FR_DEATH_MARGIN) {
                        died = true;
                        break;
                    }
                }
            }
        }
    } // end normal step

    // Clocks & counters
    sr_ms += dt_game_ms;
    pts -= 2.0f * (dt_game_ms * 0.001f);
    st.ep_steps[b] += 1;
    st.frames_since_cp[b] += prm.action_repeat;
    bool truncated = (!died && !finished && prm.max_ep_steps > 0 && st.ep_steps[b] >= prm.max_ep_steps);
    bool terminated = (died || finished);

    // Persist ball & contact state
    st.pos[b * 3] = px; st.pos[b * 3 + 1] = py; st.pos[b * 3 + 2] = pz;
    st.vel[b * 3] = vx; st.vel[b * 3 + 1] = vy; st.vel[b * 3 + 2] = vz;
    st.omega[b * 3] = wx; st.omega[b * 3 + 1] = wy; st.omega[b * 3 + 2] = wz;
    st.quat[b * 4] = qx; st.quat[b * 4 + 1] = qy; st.quat[b * 4 + 2] = qz; st.quat[b * 4 + 3] = qw;
    st.ball_type[b] = bt;
    st.sector[b] = sec;
    st.checkpoints[b] = cp;
    st.lives[b] = lives;
    st.points[b] = pts;
    st.sr_ms[b] = sr_ms;
    st.trafo_timer[b] = t_timer;
    st.trafo_target[b] = t_target;
    st.trafo_cooldown[b] = t_cool;
    st.keeper_age[b] = k_age;
    st.air_streak[b] = a_streak;
    st.pickup_mask[b] = pk_mask;

    // Write mind & fric buffers for k_obs_*
    st.mind_count[b] = m_cnt;
    float r_cur = get_ball_spec(bt).radius;
    int sup_j = -1;
    for (int i = 0; i < m_cnt; ++i) {
        int io = b * GPUSIM_MAX_MIND + i;
        st.mind_gap[io] = m_gap[i];
        st.mind_norm[io * 3] = m_norm[i * 3]; st.mind_norm[io * 3 + 1] = m_norm[i * 3 + 1]; st.mind_norm[io * 3 + 2] = m_norm[i * 3 + 2];
        st.mind_surf[io] = m_surf[i];
        st.mind_flags[io] = m_flg[i];
        st.mind_partner[io] = m_part[i];
        st.mind_partner_vel[io * 3] = m_pvel[i * 3]; st.mind_partner_vel[io * 3 + 1] = m_pvel[i * 3 + 1]; st.mind_partner_vel[io * 3 + 2] = m_pvel[i * 3 + 2];
        if (sup_j < 0 && m_norm[i * 3 + 1] >= 0.5f) sup_j = i;
    }
    if (m_cnt > 0) {
        float rg = r_cur + m_gap[0];
        st.contact_pt[b * 3]     = px - m_norm[0] * rg;
        st.contact_pt[b * 3 + 1] = py - m_norm[1] * rg;
        st.contact_pt[b * 3 + 2] = pz - m_norm[2] * rg;
    } else {
        st.contact_pt[b * 3] = px; st.contact_pt[b * 3 + 1] = py - r_cur; st.contact_pt[b * 3 + 2] = pz;
    }
    bool is_sup = (sup_j >= 0 && m_gap[sup_j] <= FT_SUPPORT_GAP);
    st.supported[b] = is_sup ? 1 : 0;
    if (is_sup) {
        float sg = r_cur + m_gap[sup_j];
        st.support_pt[b * 3]     = px - m_norm[sup_j * 3]     * sg;
        st.support_pt[b * 3 + 1] = py - m_norm[sup_j * 3 + 1] * sg;
        st.support_pt[b * 3 + 2] = pz - m_norm[sup_j * 3 + 2] * sg;
    }

    st.fric_count[b] = f_cnt;
    for (int c = 0; c < f_cnt; ++c) {
        int fo = b * GPUSIM_MAX_FRIC + c;
        st.fric_press[fo] = f_press[c];
        st.fric_norm[fo * 3] = f_norm[c * 3]; st.fric_norm[fo * 3 + 1] = f_norm[c * 3 + 1]; st.fric_norm[fo * 3 + 2] = f_norm[c * 3 + 2];
        st.fric_rail[fo] = f_rail[c];
    }

    // Reference path projection & Reward
    float s_prev = st.path_s[b];
    bool has_prev = (s_prev >= 0.0f);
    float ps, pd, ptx, ptz, pqx, pqy, pqz; bool pjump;
    path_project(sc, px, py, pz, sec, has_prev, s_prev,
                 prm.path_back, prm.path_ahead, prm.path_margin, prm.path_reacquire,
                 ps, pd, ptx, ptz, pqx, pqy, pqz, pjump);
    st.path_s[b] = ps;
    st.path_dist[b] = pd;
    st.path_tx[b] = ptx;
    st.path_tz[b] = ptz;

    float dt_s = (sr_ms - st.rew_sr[b]) * 0.001f;
    float ds = ps - st.rew_s[b];
    if (cp > st.rew_cp[b]) st.rew_sec_paid[b] = 0.0f;
    float pay = ds;
    if (prm.hold_unsupported) {
        st.rew_held[b] += ds;
        pay = 0.0f;
        if (died) {
            pay = fminf(st.rew_held[b], 0.0f);
            st.rew_held[b] = 0.0f;
        } else if (finished || is_sup) {
            pay = st.rew_held[b];
            st.rew_held[b] = 0.0f;
        }
    }
    float r_prog = prm.progress_weight * pay;
    st.rew_sec_paid[b] += r_prog;
    float rew = r_prog - prm.time_weight * dt_s;
    if (finished) rew += prm.finish_bonus;
    if (died) rew -= prm.death_penalty + prm.death_refund * fmaxf(st.rew_sec_paid[b], 0.0f);
    if (prm.pickup_weight > 0.0f) {
        float dp = pts - st.rew_pts[b];
        float picked = (dp > 0.0f) ? (20.0f * ceilf(dp / 20.0f)) : 0.0f;
        float dl = (float)max(0, lives - st.rew_lives[b]) * 200.0f;
        rew += prm.pickup_weight * (picked + dl);
        if (died && prm.pickup_death_life) rew -= prm.pickup_weight * 200.0f;
    }
    st.rew_sr[b] = sr_ms;
    st.rew_s[b] = ps;
    st.rew_pts[b] = pts;
    st.rew_lives[b] = lives;
    st.rew_cp[b] = cp;

    st.step_reward[b] = rew;
    st.step_term[b] = terminated ? 1 : 0;
    st.step_trunc[b] = truncated ? 1 : 0;
    st.step_finish[b] = finished ? 1 : 0;
}

// ============================================================================
// Kernel 2: k_obs_rays (1 warp = 32 threads per env, 4 warps = 128 threads/block)
// ============================================================================
extern "C" __global__ void k_obs_rays(SceneData sc, SimParams prm, EnvStatePtrs st) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int local_warp = threadIdx.x >> 5;
    if (warp_id >= prm.B) return;
    int b = warp_id;
    if (st.active_mask != nullptr && st.active_mask[b] == 0) return;

    __shared__ float smem_y[4][307];
    float* y_buf = smem_y[local_warp];

    float px = st.pos[b * 3], py = st.pos[b * 3 + 1], pz = st.pos[b * 3 + 2];
    int32_t bt = st.ball_type[b];
    int32_t sec = st.sector[b];
    float rad = get_ball_spec(bt).radius;
    bool is_sup = (st.supported[b] != 0);
    float bx = is_sup ? st.support_pt[b * 3] : px;
    float bz = is_sup ? st.support_pt[b * 3 + 2] : pz;
    int n_tot = is_sup ? 305 : 306;

    // 305 or 306 vertical rays distributed across 32 warp lanes
    float py_hg = py + FT_HEIGHT_UP;
    float py_fan = py + FT_FAN_UP;
    float b_x = st.balloon_pos[b * 3], b_y = st.balloon_pos[b * 3 + 1], b_z = st.balloon_pos[b * 3 + 2];

    for (int idx = lane; idx < n_tot; idx += 32) {
        float rx, ry, rz;
        if (idx < 49) {
            int ix = idx / 7, iz = idx - ix * 7;
            rx = px + (float)(ix - 3);
            rz = pz + (float)(iz - 3);
            ry = py_hg;
        } else if (idx < 305) {
            int fi = idx - 49;
            int dir = fi >> 5;
            int step = fi & 31;
            float ang = (float)dir * (2.0f * GS_PI / 8.0f);
            float dist = (float)(step + 1) * FT_FAN_STEP;
            rx = bx + dist * sinf(ang);
            rz = bz + dist * cosf(ang);
            ry = py_fan;
        } else {
            rx = px; ry = py_fan; rz = pz;
        }

        float yh = ray_down_static(sc, rx, ry, rz);
        // Dynamic boxes ray_down check
        for (int i = 0; i < GPUSIM_N_BOX; ++i) {
            if (sc.init_box_sec[i] != sec) continue;
            int o = (b * GPUSIM_N_BOX + i) * 3;
            float box_x = st.box_pos[o], box_y = st.box_pos[o + 1], box_z = st.box_pos[o + 2];
            float hx = sc.init_box_half[i * 3], hy = sc.init_box_half[i * 3 + 1], hz = sc.init_box_half[i * 3 + 2];
            if (fabsf(rx - box_x) <= hx + 1e-5f && fabsf(rz - box_z) <= hz + 1e-5f) {
                float top = box_y + hy;
                if (top <= ry + 1e-5f && (GS_ISNAN(yh) || top > yh)) yh = top;
            }
        }
        if (sec == 4) {
            if (fabsf(rx - b_x) <= 6.4f && fabsf(rz - b_z) <= 4.35f) {
                float top = b_y + 2.1f;
                if (top <= ry + 1e-5f && (GS_ISNAN(yh) || top > yh)) yh = top;
            }
        }
        y_buf[idx] = yh;
    }
    __syncwarp();

    // Store height grid results (49)
    for (int idx = lane; idx < 49; idx += 32) {
        st.ray_hg_y[b * 49 + idx] = y_buf[idx];
    }

    // Fan edges (lanes 0..7 compute 1 direction each)
    if (lane < 8) {
        float h_ref = is_sup ? st.support_pt[b * 3 + 1] : y_buf[305];
        float prev = h_ref;
        float found = FT_FAN_MAX;
        int base = 49 + lane * 32;
        for (int s = 0; s < 32; ++s) {
            float v = y_buf[base + s];
            if (GS_ISNAN(v) || (prev - v) > FT_FAN_STEP_DROP) {
                found = (float)(s + 1) * FT_FAN_STEP;
                break;
            }
            prev = v;
        }
        st.ray_edge_fan[b * 8 + lane] = found;
    }

    // BoundaryEdges distance(contact_pt, 12.0) across warp lanes
    float qx = st.contact_pt[b * 3], qy = st.contact_pt[b * 3 + 1], qz = st.contact_pt[b * 3 + 2];
    float best_ed2 = 144.0f; // 12^2
    if (sc.n_edges > 0) {
        int e0x = max((int)floorf((qx - 12.0f - sc.edge_g_ox) * sc.edge_g_inv_cell), 0);
        int e1x = min((int)floorf((qx + 12.0f - sc.edge_g_ox) * sc.edge_g_inv_cell), sc.edge_g_nx - 1);
        int e0z = max((int)floorf((qz - 12.0f - sc.edge_g_oz) * sc.edge_g_inv_cell), 0);
        int e1z = min((int)floorf((qz + 12.0f - sc.edge_g_oz) * sc.edge_g_inv_cell), sc.edge_g_nz - 1);
        for (int ex = e0x; ex <= e1x; ++ex) {
            for (int ez = e0z; ez <= e1z; ++ez) {
                int cell = ex * sc.edge_g_nz + ez;
                int s0 = sc.edge_g_start[cell], s1 = sc.edge_g_start[cell + 1];
                for (int j = s0 + lane; j < s1; j += 32) {
                    int e = sc.edge_g_items[j] * 3;
                    float ax = sc.edge_S0[e], ay = sc.edge_S0[e + 1], az = sc.edge_S0[e + 2];
                    float dx = sc.edge_S1[e] - ax, dy = sc.edge_S1[e + 1] - ay, dz = sc.edge_S1[e + 2] - az;
                    float L2 = dx * dx + dy * dy + dz * dz;
                    float t = (L2 > 1e-12f) ? fminf(fmaxf(((qx - ax) * dx + (qy - ay) * dy + (qz - az) * dz) / L2, 0.0f), 1.0f) : 0.0f;
                    float cx = qx - (ax + dx * t), cy = qy - (ay + dy * t), cz = qz - (az + dz * t);
                    best_ed2 = fminf(best_ed2, cx * cx + cy * cy + cz * cz);
                }
            }
        }
    }
    best_ed2 = warp_min_f(best_ed2);
    if (lane == 0) {
        float d = sqrtf(best_ed2);
        st.ray_edge_mesh[b] = (d < 12.0f) ? (d / 12.0f) : 1.0f;
    }

    // Rails closest + rails_lr (left lat<0, right lat>=0) in single pass
    float lat_x = st.path_tz[b], lat_z = -st.path_tx[b];
    float gd = GS_INF, gqx = 0.f, gqy = 0.f, gqz = 0.f, glo = 0.f;
    float ld = GS_INF, lqx = 0.f, lqy = 0.f, lqz = 0.f, llo = 0.f;
    float rd = GS_INF, rqx = 0.f, rqy = 0.f, rqz = 0.f, rlo = 0.f;
    if (sc.n_rails > 0) {
        int r0x = max((int)floorf((px - FT_RAIL_RADIUS - sc.rail_g_ox) * sc.rail_g_inv_cell), 0);
        int r1x = min((int)floorf((px + FT_RAIL_RADIUS - sc.rail_g_ox) * sc.rail_g_inv_cell), sc.rail_g_nx - 1);
        int r0z = max((int)floorf((pz - FT_RAIL_RADIUS - sc.rail_g_oz) * sc.rail_g_inv_cell), 0);
        int r1z = min((int)floorf((pz + FT_RAIL_RADIUS - sc.rail_g_oz) * sc.rail_g_inv_cell), sc.rail_g_nz - 1);
        for (int rx = r0x; rx <= r1x; ++rx) {
            for (int rz = r0z; rz <= r1z; ++rz) {
                int cell = rx * sc.rail_g_nz + rz;
                int s0 = sc.rail_g_start[cell], s1 = sc.rail_g_start[cell + 1];
                for (int j = s0 + lane; j < s1; j += 32) {
                    int t = sc.rail_g_items[j] * 3;
                    float qcx, qcy, qcz;
                    closest_point_tri(px, py, pz,
                                      sc.rail_A[t], sc.rail_A[t + 1], sc.rail_A[t + 2],
                                      sc.rail_B[t], sc.rail_B[t + 1], sc.rail_B[t + 2],
                                      sc.rail_C[t], sc.rail_C[t + 1], sc.rail_C[t + 2],
                                      qcx, qcy, qcz);
                    float dx = qcx - px, dy = qcy - py, dz = qcz - pz;
                    float d = sqrtf(dx * dx + dy * dy + dz * dz);
                    if (d <= FT_RAIL_RADIUS) {
                        float lo = dx * lat_x + dz * lat_z;
                        if (d < gd) { gd = d; gqx = qcx; gqy = qcy; gqz = qcz; glo = lo; }
                        if (lo < 0.0f) {
                            if (d < ld) { ld = d; lqx = qcx; lqy = qcy; lqz = qcz; llo = lo; }
                        } else {
                            if (d < rd) { rd = d; rqx = qcx; rqy = qcy; rqz = qcz; rlo = lo; }
                        }
                    }
                }
            }
        }
    }
    warp_argmin_q(gd, gqx, gqy, gqz, glo);
    warp_argmin_q(ld, lqx, lqy, lqz, llo);
    warp_argmin_q(rd, rqx, rqy, rqz, rlo);

    if (lane == 0) {
        if (gd <= FT_RAIL_RADIUS) {
            st.ray_rail_dist[b] = (gd - rad) / FT_RAIL_RADIUS;
            float dx = gqx - px, dz = gqz - pz;
            float h = hypotf(dx, dz);
            if (h > 1e-9f) {
                st.ray_rail_dir[b * 2] = dx / h;
                st.ray_rail_dir[b * 2 + 1] = dz / h;
            } else {
                st.ray_rail_dir[b * 2] = 0.0f; st.ray_rail_dir[b * 2 + 1] = 0.0f;
            }
        } else {
            st.ray_rail_dist[b] = 1.0f;
            st.ray_rail_dir[b * 2] = 0.0f; st.ray_rail_dir[b * 2 + 1] = 0.0f;
        }
        float* lr = &st.ray_rails_lr[b * 12];
        if (ld <= FT_RAIL_RADIUS) {
            lr[0] = 1.0f;
            lr[1] = 1.0f - fminf(fmaxf((ld - rad) / FT_RAIL_RADIUS, 0.0f), 1.0f);
            lr[2] = (lqx - px) / FT_RAIL_RADIUS;
            lr[3] = (lqy - py) / FT_RAIL_RADIUS;
            lr[4] = (lqz - pz) / FT_RAIL_RADIUS;
            lr[5] = llo / FT_RAIL_RADIUS;
        } else {
            for (int k = 0; k < 6; ++k) lr[k] = 0.0f;
        }
        if (rd <= FT_RAIL_RADIUS) {
            lr[6] = 1.0f;
            lr[7] = 1.0f - fminf(fmaxf((rd - rad) / FT_RAIL_RADIUS, 0.0f), 1.0f);
            lr[8] = (rqx - px) / FT_RAIL_RADIUS;
            lr[9] = (rqy - py) / FT_RAIL_RADIUS;
            lr[10] = (rqz - pz) / FT_RAIL_RADIUS;
            lr[11] = rlo / FT_RAIL_RADIUS;
        } else {
            for (int k = 6; k < 12; ++k) lr[k] = 0.0f;
        }
    }
}

// ============================================================================
// Kernel 3: k_obs_fastreach_pack (1 warp = 32 threads per env, 4 warps/block)
// ============================================================================
extern "C" __global__ void k_obs_fastreach_pack(SceneData sc, SimParams prm, EnvStatePtrs st) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int local_warp = threadIdx.x >> 5;
    if (warp_id >= prm.B) return;
    int b = warp_id;
    if (st.active_mask != nullptr && st.active_mask[b] == 0) return;

    __shared__ uint32_t smem_stack[4][256];
    __shared__ float smem_raw[4][GPUSIM_N_OBS];
    __shared__ float smem_fr[4][59];
    __shared__ float smem_sup[4][8]; // rest, snx, sny, snz, sfl, grounded, kbx, kbz

    float* raw = smem_raw[local_warp];
    float* fr_out = smem_fr[local_warp];

    for (int i = lane; i < GPUSIM_N_OBS; i += 32) raw[i] = 0.0f;
    if (lane < 59) fr_out[lane] = 0.0f;
    __syncwarp();

    float px = st.pos[b * 3], py = st.pos[b * 3 + 1], pz = st.pos[b * 3 + 2];
    float vx = st.vel[b * 3], vy = st.vel[b * 3 + 1], vz = st.vel[b * 3 + 2];
    float wx = st.omega[b * 3], wy = st.omega[b * 3 + 1], wz = st.omega[b * 3 + 2];
    float qx = st.quat[b * 4], qy = st.quat[b * 4 + 1], qz = st.quat[b * 4 + 2], qw = st.quat[b * 4 + 3];
    int32_t bt = st.ball_type[b];
    int32_t sec = st.sector[b];
    bool transforming = (st.trafo_timer[b] > 0);
    bool valid = !transforming && (bt >= 0 && bt <= 2);

    BallSpec sp = get_ball_spec(bt);
    float rad = sp.radius;

    // ------------------------------------------------------------------------
    // Part A: FastReach perceive (59 features)
    // ------------------------------------------------------------------------
    if (prm.fastreach_enabled && valid) {
        const float* S1 = sc.fr_S1 + bt * 397;
        const float* S2 = sc.fr_S2 + bt * 397;
        float a_air = sp.force / sp.mass;
        float lam_a = 1.0f - sp.lin_damp / FR_PSI_HZ;
        float a_g = sp.force / (FR_ROLL_INERTIA * sp.mass);
        float lam_g = 1.0f - (sp.lin_damp + (FR_ROLL_INERTIA - 1.0f) * sp.rot_damp) / FR_ROLL_INERTIA / FR_PSI_HZ;

        // Lanes 0..7 probe SDF side contact in parallel
        float side_d = GS_INF, side_nx = 0.f, side_ny = 0.f, side_nz = 0.f;
        if (lane < 8) {
            float ang = (float)lane * (GS_PI * 0.25f);
            float qxp = px + 1.2f * cosf(ang);
            float qzp = pz + 1.2f * sinf(ang);
            float d, gx, gy, gz;
            fr_udist(sc, qxp, py, qzp, d, gx, gy, gz);
            float gap = d - (rad - 1.2f);
            if (gap < 0.15f && fabsf(gy) < FR_UP_FACE) {
                side_d = gap; side_nx = gx; side_ny = gy; side_nz = gz;
            }
        }
        float dummy_lo = 0.f;
        warp_argmin_q(side_d, side_nx, side_ny, side_nz, dummy_lo);

        if (lane == 0) {
            float unk = 0.0f;
            for (int u = 0; u < sc.fr_n_uz; ++u) {
                int o = u * 6;
                if (sc.fr_uzones[o] <= px && px <= sc.fr_uzones[o + 3] &&
                    sc.fr_uzones[o + 1] <= py && py <= sc.fr_uzones[o + 4] &&
                    sc.fr_uzones[o + 2] <= pz && pz <= sc.fr_uzones[o + 5]) {
                    unk = 1.0f;
                }
            }
            // Moving bodies within UNKNOWN_R (8.0)
            for (int i = 0; i < GPUSIM_N_BOX; ++i) {
                if (sc.init_box_sec[i] != sec) continue;
                int o = (b * GPUSIM_N_BOX + i) * 3;
                float dx = st.box_pos[o] - px, dy = st.box_pos[o + 1] - py, dz = st.box_pos[o + 2] - pz;
                if (dx * dx + dy * dy + dz * dz <= FR_UNKNOWN_R * FR_UNKNOWN_R) unk = 1.0f;
            }
            fr_out[2] = unk;

            // Side contact rail check
            float dr, rnx, rny, rnz;
            fr_rail_dist(sc, px, py, pz, dr, rnx, rny, rnz);
            if (dr - rad < 0.15f && rny < FR_UP_FACE && (dr - rad) < side_d) {
                side_d = dr - rad; side_nx = rnx; side_ny = rny; side_nz = rnz;
            }
            if (side_d < GS_INF * 0.5f) {
                float hn = sqrtf(side_nx * side_nx + side_ny * side_ny + side_nz * side_nz);
                if (hn > 1e-9f) {
                    fr_out[16] = side_nx / hn;
                    fr_out[17] = side_ny / hn;
                    fr_out[18] = side_nz / hn;
                }
            }

            // Ground support test
            float rest, snx, sny, snz; int sfl;
            fr_r_ground(sc, px, pz, py, FR_GROUND_TOL, rest, snx, sny, snz, sfl);
            bool grounded = !GS_ISNAN(rest);
            if (grounded) {
                float vy_plane = -(snx * vx + snz * vz) / fmaxf(sny, 0.2f);
                if (vy < vy_plane - FR_FALL_TOL) { grounded = false; rest = GS_NAN; }
            }
            fr_out[0] = grounded ? 1.0f : 0.0f;
            fr_out[4] = (float)FR_N_PSI / 132.0f;
            if (grounded) {
                fr_out[13] = snx; fr_out[14] = sny; fr_out[15] = snz;
            }

            // Initialize 8-dir default outputs
            for (int q = 0; q < 8; ++q) {
                int base = 19 + q * 5;
                fr_out[base + 0] = FR_L_MAX;
                fr_out[base + 1] = FR_L_MAX;
                fr_out[base + 2] = -FR_CLIP_V;
                fr_out[base + 3] = FR_L_MAX;
                fr_out[base + 4] = -FR_CLIP_V;
            }

            smem_sup[local_warp][0] = rest;
            smem_sup[local_warp][1] = snx;
            smem_sup[local_warp][2] = sny;
            smem_sup[local_warp][3] = snz;
            smem_sup[local_warp][4] = (float)sfl;
            smem_sup[local_warp][5] = grounded ? 1.0f : 0.0f;
        }
        __syncwarp();

        bool grounded = (smem_sup[local_warp][5] > 0.5f);
        float rest = smem_sup[local_warp][0];
        float snx = smem_sup[local_warp][1], sny = smem_sup[local_warp][2], snz = smem_sup[local_warp][3];
        int sfl = (int)smem_sup[local_warp][4];

        if (!grounded) {
            if (lane == 0) {
                float res[16];
                fr_air_scan(sc, S1, S2, px, py, pz, vx, vy, vz, a_air, rad,
                            false, 0.f, 0.f, 0.f, 0, smem_stack[local_warp], res);
                if (res[0] > 0.0f) {
                    fr_out[3] = 1.0f;
                    int nf = (int)res[1];
                    float yy_nf = py + vy * S1[nf] - FR_GPSI * S2[nf];
                    fr_out[4] = (float)nf / 132.0f;
                    fr_out[5] = yy_nf - py;
                    int nn = (int)res[5];
                    float cx = res[6], cz = res[8];
                    float yy_nn = py + vy * S1[nn] - FR_GPSI * S2[nn];
                    float xf_nn = px + vx * S1[nn], zf_nn = pz + vz * S1[nn];
                    float D_nn = a_air * S2[nn];
                    float rho = sqrtf(fmaxf(res[13] * res[13] - (yy_nn - res[14]) * (yy_nn - res[14]), 0.0f));
                    float ddx = cx - xf_nn, ddz = cz - zf_nn;
                    float dd = hypotf(ddx, ddz);
                    float need = fmaxf(0.0f, dd - rho);
                    float ofx = (dd > 1e-9f) ? (ddx / dd * need) : 0.0f;
                    float ofz = (dd > 1e-9f) ? (ddz / dd * need) : 0.0f;
                    float tx = xf_nn + fminf(fmaxf(ofx, -D_nn), D_nn);
                    float tz = zf_nn + fminf(fmaxf(ofz, -D_nn), D_nn);
                    float ux_ = (D_nn > 1e-9f) ? ((tx - xf_nn) / D_nn) : 0.0f;
                    float uz_ = (D_nn > 1e-9f) ? ((tz - zf_nn) / D_nn) : 0.0f;
                    fr_out[6] = tx - px;
                    fr_out[7] = tz - pz;
                    fr_out[8] = yy_nn - py;
                    fr_out[9] = (float)nn / 132.0f;
                    fr_out[10] = fmaxf(fabsf(ux_), fabsf(uz_));

                    float g66 = FR_PSI_HZ * S1[nn];
                    float lamn = 1.0f - (1.0f - lam_a) * g66;
                    float lvx = lamn * vx + a_air * ux_ * g66;
                    float lvz = lamn * vz + a_air * uz_ * g66;
                    float lsp = hypotf(lvx, lvz);
                    float sx_, sz_, dv_, dk_;
                    fr_brake_axis(lvx, 0.0f, a_g, lam_g, 1e9f, sx_, dv_, dk_);
                    fr_brake_axis(lvz, 0.0f, a_g, lam_g, 1e9f, sz_, dv_, dk_);
                    float bl = hypotf(sx_, sz_);
                    float can_stop = 1.0f;
                    if (lsp > 0.05f) {
                        float ysup = fr_r_below(sc, tx, tz, yy_nn + 1.0f);
                        if (GS_ISNAN(ysup)) ysup = yy_nn;
                        float es, ye, ke, os, oh, sn, sf, hf, yl_;
                        fr_march(sc, rad, tx, ysup, tz, sx_ / fmaxf(bl, 1e-9f), sz_ / fmaxf(bl, 1e-9f),
                                 fminf(bl + 2.0f, 40.0f), false, GS_NAN, es, ye, ke, os, oh, sn, sf, hf, yl_);
                        if (es < GS_INF * 0.5f && es < bl && !(os < es)) can_stop = 0.0f;
                    }
                    fr_out[11] = can_stop;

                    float cmin = GS_INF;
                    for (int j = 1; j <= 10; ++j) {
                        int k = (int)roundf((float)j * (float)(nn - 2) / 10.0f);
                        if (k < 1) continue;
                        float qxk = px + vx * S1[k] + ux_ * (a_air * S2[k]);
                        float qzk = pz + vz * S1[k] + uz_ * (a_air * S2[k]);
                        float yyk = py + vy * S1[k] - FR_GPSI * S2[k];
                        float d1, gx1, gy1, gz1, d2, rx2, ry2, rz2;
                        fr_udist(sc, qxk, yyk, qzk, d1, gx1, gy1, gz1);
                        fr_rail_dist(sc, qxk, yyk, qzk, d2, rx2, ry2, rz2);
                        cmin = fminf(cmin, fminf(d1, d2));
                    }
                    fr_out[12] = (cmin >= rad - 0.15f) ? 1.0f : 0.0f;
                } else if (res[15] > 0.0f) {
                    fr_out[1] = 1.0f;
                } else {
                    fr_out[2] = 1.0f;
                }
            }
        } else {
            // Grounded: lanes 0..7 run the 8 directions in parallel!
            float gtx = (FR_GPSI / FR_ROLL_INERTIA) * sny * snx;
            float gtz = (FR_GPSI / FR_ROLL_INERTIA) * sny * snz;
            if (lane == 0) {
                float bxd, bzd, dv, kbx, kbz;
                fr_brake_axis(vx, gtx, a_g, lam_g, 1e9f, bxd, dv, kbx);
                fr_brake_axis(vz, gtz, a_g, lam_g, 1e9f, bzd, dv, kbz);
                smem_sup[local_warp][0] = bxd;
                smem_sup[local_warp][1] = bzd;
                smem_sup[local_warp][2] = kbx;
                smem_sup[local_warp][3] = kbz;
            }
            __syncwarp();
            float bxd = smem_sup[local_warp][0], bzd = smem_sup[local_warp][1];
            float kbx = smem_sup[local_warp][2], kbz = smem_sup[local_warp][3];

            if (lane < 8) {
                // KEY_COMBOS order: U, D, L, R, UL, UR, DL, DR
                static const float d_ux[8] = {0.f, 0.f, -1.f, 1.f, -0.70710678f, 0.70710678f, -0.70710678f, 0.70710678f};
                static const float d_uz[8] = {1.f, -1.f, 0.f, 0.f, 0.70710678f, 0.70710678f, -0.70710678f, -0.70710678f};
                static const float d_pm[8] = {1.f, 1.f, 1.f, 1.f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f};
                float ux = d_ux[lane], uz = d_uz[lane], pmag = d_pm[lane];
                int base = 19 + lane * 5;
                float k_sup = (sfl == 1) ? (-(snx * ux + snz * uz) / fmaxf(sny, 0.2f)) : 0.0f;
                float edge_s, y_edge, k_edge, obst_s, obst_h, s_near, s_far, h_far, y_last;
                fr_march(sc, rad, px, rest, pz, ux, uz, FR_L_MAX, true, k_sup,
                         edge_s, y_edge, k_edge, obst_s, obst_h, s_near, s_far, h_far, y_last);
                float brake_along = (kbx >= GS_INF * 0.5f || kbz >= GS_INF * 0.5f) ? GS_INF : fmaxf(0.0f, bxd * ux + bzd * uz);
                float v0d = vx * ux + vz * uz;
                float a_eff = a_g * pmag + gtx * ux + gtz * uz;
                if (edge_s < GS_INF * 0.5f) {
                    fr_out[base + 0] = fminf(edge_s, FR_L_MAX);
                    fr_out[base + 1] = fmaxf(-FR_L_MAX, fminf(FR_L_MAX, edge_s - brake_along));
                    float vcan = fr_v_reach(v0d, a_eff, lam_g, fmaxf(s_near, 0.0f));
                    if (s_far < GS_INF * 0.5f) {
                        float x_need = s_far - s_near;
                        float dy_t = h_far - y_edge;
                        float vn = fr_v_need(S1, S2, FR_N_PSI, k_edge, 0.0f, a_air * pmag, x_need, dy_t);
                        fr_out[base + 2] = (vn >= GS_INF * 0.5f) ? FR_CLIP_V : fmaxf(-FR_CLIP_V, fminf(FR_CLIP_V, vn - vcan));
                    } else {
                        fr_out[base + 2] = FR_CLIP_V;
                    }
                } else if (brake_along >= GS_INF * 0.5f) {
                    fr_out[base + 1] = -FR_L_MAX;
                }
                if (obst_s < GS_INF * 0.5f) {
                    fr_out[base + 3] = fminf(obst_s, FR_L_MAX);
                    float mv = GS_ISNAN(obst_h) ? GS_INF : fr_mount_speed(obst_h, rad);
                    float vco = fr_v_reach(v0d, a_eff, lam_g, fmaxf(obst_s, 0.0f));
                    fr_out[base + 4] = (mv >= GS_INF * 0.5f) ? FR_CLIP_V : fmaxf(-FR_CLIP_V, fminf(FR_CLIP_V, mv - vco));
                }
            }
            __syncwarp();
            if (lane == 0) {
                // Grounded doomed check
                float speed = hypotf(vx, vz);
                if (sfl != 2 && speed > 0.5f) {
                    bool safe = false;
                    if (kbx < GS_INF * 0.5f && kbz < GS_INF * 0.5f) {
                        float kmax = fminf(fmaxf(kbx, kbz), 1320.0f);
                        float yb = rest, lx = px, lz = pz, lvx_ = vx, lvz_ = vz;
                        bool ok = true;
                        for (int j = 1; j <= 12; ++j) {
                            float t = kmax * (float)j / 12.0f;
                            float dxj, vxj, dk1, dzj, vzj, dk2;
                            fr_brake_axis(vx, gtx, a_g, lam_g, t, dxj, vxj, dk1);
                            fr_brake_axis(vz, gtz, a_g, lam_g, t, dzj, vzj, dk2);
                            float qx_ = px + dxj, qz_ = pz + dzj;
                            float stl = hypotf(qx_ - lx, qz_ - lz);
                            float mx = (qx_ - lx) / fmaxf(stl, 1e-9f), mz = (qz_ - lz) / fmaxf(stl, 1e-9f);
                            float hold, hnx, hny, hnz, block; int hfl; bool hwall;
                            fr_r_hold(sc, qx_, qz_, yb, FR_DROP_TOL, mx, mz, stl, hold, hnx, hny, hnz, hfl, block, hwall);
                            if (!GS_ISNAN(block)) break;
                            if (GS_ISNAN(hold)) { ok = false; lx = qx_; lz = qz_; lvx_ = vxj; lvz_ = vzj; break; }
                            yb = hold; lx = qx_; lz = qz_;
                        }
                        if (ok) { safe = true; }
                        else {
                            float sp_ = hypotf(lvx_, lvz_);
                            if (sp_ < 0.05f) safe = true;
                            else {
                                float res[16];
                                fr_air_scan(sc, S1, S2, lx, yb, lz, lvx_, 0.0f, lvz_, a_air, rad,
                                            true, lx, lz, FR_EXCL_R * FR_EXCL_R, 1, smem_stack[local_warp], res);
                                if (res[0] > 0.0f || res[15] == 0.0f) safe = true;
                            }
                        }
                    }
                    if (!safe) {
                        float ux = vx / speed, uz = vz / speed;
                        float k_sup = (sfl == 1) ? (-(snx * ux + snz * uz) / fmaxf(sny, 0.2f)) : 0.0f;
                        float es, ye, ke, os, oh, sn, sf, hf, yl_;
                        fr_march(sc, rad, px, rest, pz, ux, uz, 40.0f, false, k_sup,
                                 es, ye, ke, os, oh, sn, sf, hf, yl_);
                        if (es >= GS_INF * 0.5f || os < es) {
                            safe = true;
                        } else {
                            float pm = fabsf(ux) + fabsf(uz);
                            float a_eff = a_g * pm + gtx * ux + gtz * uz;
                            float s_to = fmaxf(es - FR_DS, 0.0f);
                            float vc = fr_v_reach(speed, a_eff, lam_g, s_to);
                            float ex_x = px + ux * s_to, ex_z = pz + uz * s_to;
                            float res[16];
                            fr_air_scan(sc, S1, S2, ex_x, ye, ex_z, vc * ux, vc * ke, vc * uz, a_air, rad,
                                        true, ex_x, ex_z, FR_EXCL_R * FR_EXCL_R, 1, smem_stack[local_warp], res);
                            if (res[0] > 0.0f || res[15] == 0.0f) safe = true;
                        }
                    }
                    if (!safe) fr_out[1] = 1.0f;
                }
            }
        }
        __syncwarp();
        // Scale FastReach 59 features into raw[208..266]
        for (int k = lane; k < 59; k += 32) {
            float sc_f = 1.0f;
            if (k == 4 || k == 9) sc_f = 1.0f / 3.0f;
            else if (k == 5 || k == 6 || k == 7 || k == 8 || k >= 19) sc_f = 0.05f;
            float val = fr_out[k] * sc_f;
            if (GS_ISNAN(val)) val = 0.0f;
            raw[208 + k] = fminf(fmaxf(val, -1.0f), 1.0f);
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Pack all remaining f8 features (0..207, 267..348)
    // ------------------------------------------------------------------------
    // Height grid (49..146) parallel across 32 lanes
    float bottom = py - rad;
    for (int i = lane; i < 49; i += 32) {
        float yh = st.ray_hg_y[b * 49 + i];
        if (!GS_ISNAN(yh)) {
            float d = fminf(fmaxf(yh - bottom, -FT_HEIGHT_CLIP), FT_HEIGHT_CLIP);
            raw[49 + i] = d / FT_HEIGHT_CLIP;
            raw[98 + i] = 1.0f;
        } else {
            raw[49 + i] = -1.0f;
            raw[98 + i] = 0.0f;
        }
    }
    if (lane < 8) {
        raw[38 + lane] = st.ray_edge_fan[b * 8 + lane] / FT_FAN_MAX;
    }
    if (lane < 12) {
        raw[304 + lane] = st.ray_rails_lr[b * 12 + lane];
    }

    if (lane == 0) {
        raw[0] = valid ? 1.0f : 0.0f;
        if (bt >= 0 && bt <= 2) raw[1 + bt] = 1.0f;

        // vel_cam, speed, angvel (body frame)
        raw[4] = vx / FT_VEL_SCALE; raw[5] = vy / FT_VEL_SCALE; raw[6] = vz / FT_VEL_SCALE;
        raw[10] = sqrtf(vx * vx + vy * vy + vz * vz) / FT_VEL_SCALE;
        float bx_w, by_w, bz_w;
        quat_rot_inv(qx, qy, qz, qw, wx, wy, wz, bx_w, by_w, bz_w);
        raw[11] = bx_w / FT_ANGVEL_SCALE; raw[12] = by_w / FT_ANGVEL_SCALE; raw[13] = bz_w / FT_ANGVEL_SCALE;

        // Camera (own_camera or override)
        if (st.cam_override != nullptr) {
            const float* co = st.cam_override + b * 5;
            raw[14] = co[0]; raw[15] = co[1];
            raw[16] = co[2]; raw[17] = co[3];
            raw[18] = co[4];
        } else {
            raw[14] = sc.cam_cos; raw[15] = sc.cam_sin;
            raw[16] = sc.cam_cos; raw[17] = sc.cam_sin;
            raw[18] = 0.0f;
        }

        // Contacts (19..36) + f8 contacts (267..303)
        int m_cnt = st.mind_count[b];
        int f_cnt = st.fric_count[b];
        raw[20] = (f_cnt > 0) ? 1.0f : 0.0f;
        raw[21] = (float)f_cnt / 4.0f;
        raw[22] = (float)m_cnt / 10.0f;

        float ptx = st.path_tx[b], ptz = st.path_tz[b];
        float lat_x = ptz, lat_z = -ptx;

        if (m_cnt > 0) {
            int io = b * GPUSIM_MAX_MIND;
            float mg = st.mind_gap[io];
            raw[19] = (mg <= FT_GEOM_EPS) ? 1.0f : 0.0f;
            raw[23] = (mg < FT_NO_CONTACT_GAP) ? mg : FT_NO_CONTACT_GAP;
            raw[24] = st.mind_norm[io * 3];
            raw[25] = st.mind_norm[io * 3 + 1];
            raw[26] = st.mind_norm[io * 3 + 2];
            int s_idx = st.mind_surf[io];
            if (s_idx < 0 || s_idx > 4) s_idx = 4;
            raw[27 + s_idx] = 1.0f;
            bool mov = (st.mind_flags[io] & 2) != 0;
            raw[32] = mov ? 1.0f : 0.0f;
            raw[33] = (st.mind_flags[io] & 1) ? 1.0f : 0.0f;
            if (mov) {
                raw[34] = (vx - st.mind_partner_vel[io * 3]) / FT_VEL_SCALE;
                raw[35] = (vy - st.mind_partner_vel[io * 3 + 1]) / FT_VEL_SCALE;
                raw[36] = (vz - st.mind_partner_vel[io * 3 + 2]) / FT_VEL_SCALE;
            }
        } else {
            raw[23] = FT_NO_CONTACT_GAP;
            raw[27] = 1.0f; // surface = "none"
        }

        // f8 contact slots (267..298) + contact_agg (299..303)
        bool slot_filled[4] = {false, false, false, false};
        float up_nx = 0.f, up_ny = 0.f, up_nz = 0.f;
        int n_touch = 0, n_rail_touch = 0;
        for (int i = 0; i < m_cnt; ++i) {
            int io = b * GPUSIM_MAX_MIND + i;
            float g = st.mind_gap[io];
            if (g >= FT_NO_CONTACT_GAP) continue;
            float nx = st.mind_norm[io * 3], ny = st.mind_norm[io * 3 + 1], nz = st.mind_norm[io * 3 + 2];
            float nlat = nx * lat_x + nz * lat_z;
            int sec_slot = 3;
            if (nlat < -FT_CONTACT_SIDE_LAT) sec_slot = 0;
            else if (nlat > FT_CONTACT_SIDE_LAT) sec_slot = 2;
            else if (ny >= FR_UP_FACE) sec_slot = 1;
            if (!slot_filled[sec_slot]) {
                slot_filled[sec_slot] = true;
                int o = 267 + sec_slot * 8;
                raw[o + 0] = 1.0f;
                raw[o + 1] = 1.0f - fminf(fmaxf(g, 0.0f), FT_NO_CONTACT_GAP) / FT_NO_CONTACT_GAP;
                raw[o + 2] = nx; raw[o + 3] = ny; raw[o + 4] = nz;
                raw[o + 5] = nlat;
                raw[o + 6] = (st.mind_flags[io] & 1) ? 1.0f : 0.0f;
                raw[o + 7] = (st.mind_flags[io] & 2) ? 1.0f : 0.0f;
            }
            if (g <= FT_CONTACT_TOUCH_GAP) {
                ++n_touch;
                if (st.mind_flags[io] & 1) ++n_rail_touch;
                if (ny >= FR_UP_FACE) { up_nx += nx; up_ny += ny; up_nz += nz; }
            }
        }
        float uh = sqrtf(up_nx * up_nx + up_ny * up_ny + up_nz * up_nz);
        if (uh > 1e-9f) {
            raw[299] = up_nx / uh; raw[300] = up_ny / uh; raw[301] = up_nz / uh;
        }
        raw[302] = (float)min(n_touch, 4) / 4.0f;
        raw[303] = (float)min(n_rail_touch, 2) / 2.0f;

        // edge_mesh & rail_dist / rail_dir
        raw[37] = st.ray_edge_mesh[b];
        raw[46] = st.ray_rail_dist[b];
        raw[47] = st.ray_rail_dir[b * 2];
        raw[48] = st.ray_rail_dir[b * 2 + 1];

        // Path features (7..9, 147..160, 196..207)
        float ps = st.path_s[b];
        raw[7] = (vx * ptz - vz * ptx) / FT_VEL_SCALE;
        raw[8] = vy / FT_VEL_SCALE;
        raw[9] = (vx * ptx + vz * ptz) / FT_VEL_SCALE;
        raw[147] = ps / fmaxf(sc.path_length, 1e-9f);
        raw[148] = (sc.path_length - ps) / (20.0f * FT_POS_SCALE);
        raw[149] = st.path_dist[b] / 10.0f;
        raw[150] = ptx; raw[151] = ptz;
        for (int w = 0; w < 3; ++w) {
            float wxp, wyp, wzp;
            path_point_at(sc, ps + 5.0f * (float)(w + 1), wxp, wyp, wzp);
            raw[152 + w * 3 + 0] = (wxp - px) / FT_POS_SCALE;
            raw[152 + w * 3 + 1] = (wyp - py) / FT_POS_SCALE;
            raw[152 + w * 3 + 2] = (wzp - pz) / FT_POS_SCALE;
        }
        static const float far_offs[3] = {20.0f, 30.0f, 45.0f};
        static const float spd_offs[3] = {0.0f, 15.0f, 30.0f};
        for (int w = 0; w < 3; ++w) {
            float wxp, wyp, wzp;
            path_point_at(sc, ps + far_offs[w], wxp, wyp, wzp);
            raw[196 + w * 3 + 0] = (wxp - px) / FT_POS_SCALE;
            raw[196 + w * 3 + 1] = (wyp - py) / FT_POS_SCALE;
            raw[196 + w * 3 + 2] = (wzp - pz) / FT_POS_SCALE;
            raw[205 + w] = path_speed_at(sc, ps + spd_offs[w], 2.5f) / FT_VEL_SCALE;
        }

        // Nearest 4 moving bodies within body_radius=60 (161..188)
        float b_d[4] = {GS_INF, GS_INF, GS_INF, GS_INF};
        float b_vec[4][6];
        auto try_body = [&](float bpx, float bpy, float bpz, float bvx, float bvy, float bvz) {
            float dx = bpx - px, dy = bpy - py, dz = bpz - pz;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > 3600.0f) return;
            float d = sqrtf(d2);
            int pos_i = -1;
            for (int k = 0; k < 4; ++k) {
                if (d < b_d[k]) { pos_i = k; break; }
            }
            if (pos_i < 0) return;
            for (int k = 3; k > pos_i; --k) {
                b_d[k] = b_d[k - 1];
                for (int m = 0; m < 6; ++m) b_vec[k][m] = b_vec[k - 1][m];
            }
            b_d[pos_i] = d;
            b_vec[pos_i][0] = dx / FT_POS_SCALE; b_vec[pos_i][1] = dy / FT_POS_SCALE; b_vec[pos_i][2] = dz / FT_POS_SCALE;
            b_vec[pos_i][3] = (bvx - vx) / FT_VEL_SCALE; b_vec[pos_i][4] = (bvy - vy) / FT_VEL_SCALE; b_vec[pos_i][5] = (bvz - vz) / FT_VEL_SCALE;
        };
        for (int i = 0; i < GPUSIM_N_BOX; ++i) {
            if (sc.init_box_sec[i] != sec) continue;
            int o = (b * GPUSIM_N_BOX + i) * 3;
            try_body(st.box_pos[o], st.box_pos[o + 1], st.box_pos[o + 2], st.box_vel[o], st.box_vel[o + 1], st.box_vel[o + 2]);
        }
        for (int i = 0; i < GPUSIM_N_PROP; ++i) {
            if (sc.init_prop_sec[i] != sec) continue;
            int o = (b * GPUSIM_N_PROP + i) * 3;
            try_body(st.prop_pos[o], st.prop_pos[o + 1], st.prop_pos[o + 2], st.prop_vel[o], st.prop_vel[o + 1], st.prop_vel[o + 2]);
        }
        if (sec == 4) {
            try_body(st.balloon_pos[b * 3], st.balloon_pos[b * 3 + 1], st.balloon_pos[b * 3 + 2],
                     st.balloon_vel[b * 3], st.balloon_vel[b * 3 + 1], st.balloon_vel[b * 3 + 2]);
        }
        for (int k = 0; k < 4; ++k) {
            if (b_d[k] <= 60.0f) {
                int o = 161 + k * 7;
                raw[o] = 1.0f;
                for (int m = 0; m < 6; ++m) raw[o + 1 + m] = b_vec[k][m];
            }
        }

        // Counters (189..195)
        raw[189] = (float)st.lives[b] / 10.0f;
        raw[190] = st.points[b] / 1000.0f;
        raw[191] = st.sr_ms[b] / 100000.0f;
        raw[192] = (float)sec / 4.0f;
        raw[193] = transforming ? 1.0f : 0.0f;
        raw[194] = transforming ? 0.0f : 1.0f;
        float dm = GS_INF;
        bool dm_hit = false;
        for (int d = 0; d < sc.n_depth; ++d) {
            int o = d * 6;
            if (sc.depth_boxes[o] <= px && px <= sc.depth_boxes[o + 3] &&
                sc.depth_boxes[o + 2] <= pz && pz <= sc.depth_boxes[o + 5]) {
                float m = py - sc.depth_boxes[o + 4];
                if (!dm_hit || m < dm) { dm = m; dm_hit = true; }
            }
        }
        raw[195] = dm_hit ? (dm / FT_POS_SCALE) : 20.0f;

        // Pickups (316..329)
        int32_t pk_mask = st.pickup_mask[b];
        int n_all = 0, n_sec = 0;
        float pk_d[2] = {GS_INF, GS_INF};
        int pk_idx[2] = {-1, -1};
        for (int i = 0; i < sc.n_pickups; ++i) {
            if ((pk_mask & (1 << i)) != 0) continue;
            ++n_all;
            if (sc.pickup_sec[i] == sec) {
                ++n_sec;
                float dx = sc.pickup_pos[i * 3] - px, dy = sc.pickup_pos[i * 3 + 1] - py, dz = sc.pickup_pos[i * 3 + 2] - pz;
                float d = sqrtf(dx * dx + dy * dy + dz * dz);
                if (d < pk_d[0]) {
                    pk_d[1] = pk_d[0]; pk_idx[1] = pk_idx[0];
                    pk_d[0] = d; pk_idx[0] = i;
                } else if (d < pk_d[1]) {
                    pk_d[1] = d; pk_idx[1] = i;
                }
            }
        }
        raw[328] = (float)n_sec / 5.0f;
        raw[329] = (float)n_all / 15.0f;
        for (int j = 0; j < 2; ++j) {
            if (pk_idx[j] < 0) continue;
            int pi = pk_idx[j];
            int o = 316 + j * 6;
            raw[o + 0] = 1.0f;
            raw[o + 1] = sc.pickup_is_life[pi] ? 1.0f : 0.0f;
            raw[o + 2] = fminf(fmaxf((sc.pickup_pos[pi * 3]     - px) / FT_PICKUP_SCALE, -3.0f), 3.0f);
            raw[o + 3] = fminf(fmaxf((sc.pickup_pos[pi * 3 + 1] - py) / FT_PICKUP_SCALE, -3.0f), 3.0f);
            raw[o + 4] = fminf(fmaxf((sc.pickup_pos[pi * 3 + 2] - pz) / FT_PICKUP_SCALE, -3.0f), 3.0f);
            raw[o + 5] = fminf(pk_d[j] / FT_PICKUP_SCALE, 3.0f);
        }

        // Pressure (330..348)
        if (f_cnt > 0) {
            // Top-2 by pressure
            int p_ord[GPUSIM_MAX_FRIC] = {0, 1, 2, 3};
            for (int i = 0; i < f_cnt; ++i) {
                for (int j = i + 1; j < f_cnt; ++j) {
                    if (st.fric_press[b * GPUSIM_MAX_FRIC + p_ord[j]] > st.fric_press[b * GPUSIM_MAX_FRIC + p_ord[i]]) {
                        int tmp = p_ord[i]; p_ord[i] = p_ord[j]; p_ord[j] = tmp;
                    }
                }
            }
            float p_tot = 0.0f, fx_s = 0.0f, fy_s = 0.0f, fz_s = 0.0f;
            for (int i = 0; i < f_cnt; ++i) {
                int fo = b * GPUSIM_MAX_FRIC + i;
                float p = fmaxf(0.0f, st.fric_press[fo]);
                p_tot += p;
                fx_s += p * st.fric_norm[fo * 3];
                fy_s += p * st.fric_norm[fo * 3 + 1];
                fz_s += p * st.fric_norm[fo * 3 + 2];
            }
            for (int s = 0; s < 2 && s < f_cnt; ++s) {
                int fo = b * GPUSIM_MAX_FRIC + p_ord[s];
                float p = fmaxf(0.0f, st.fric_press[fo]);
                float nx = st.fric_norm[fo * 3], ny = st.fric_norm[fo * 3 + 1], nz = st.fric_norm[fo * 3 + 2];
                int o = 330 + s * 7;
                raw[o + 0] = 1.0f;
                raw[o + 1] = p / (p + FT_PRESSURE_SCALE);
                raw[o + 2] = nx; raw[o + 3] = ny; raw[o + 4] = nz;
                raw[o + 5] = nx; // FeatureExtractor._pressure runs before path projection, so lateral_axis falls back to frame right (+x in world frame)
                raw[o + 6] = st.fric_rail[fo] ? 1.0f : 0.0f;
            }
            float m = sqrtf(fx_s * fx_s + fy_s * fy_s + fz_s * fz_s);
            if (m > 1e-9f) {
                float sc_f = (m / (m + FT_PRESSURE_SCALE)) / m;
                raw[345] = fx_s * sc_f;
                raw[346] = fy_s * sc_f;
                raw[347] = fz_s * sc_f;
            }
            raw[344] = p_tot / (p_tot + FT_PRESSURE_SCALE);
            raw[348] = (float)min(f_cnt, 4) / 4.0f;
        }
    }
    __syncwarp();

    // Final clip + RMS normalize across all 32 lanes
    float* dst_raw = st.out_raw + b * GPUSIM_N_OBS;
    float* dst_obs = st.out_obs + b * GPUSIM_N_OBS;
    bool do_rms = (prm.use_rms != 0 && st.rms_mean != nullptr && st.rms_inv_std != nullptr);
    for (int i = lane; i < GPUSIM_N_OBS; i += 32) {
        float v = raw[i];
        if (GS_ISNAN(v)) v = 0.0f;
        else v = fminf(fmaxf(v, -FT_CLIP), FT_CLIP);
        dst_raw[i] = v;
        if (do_rms) {
            float nv;
            if (i < 4 && st.rms_mean4 != nullptr && st.rms_inv_std4 != nullptr) {
                double d = ((double)v - st.rms_mean4[i]) * st.rms_inv_std4[i];
                if (d < -(double)FT_CLIP) d = -(double)FT_CLIP;
                if (d > (double)FT_CLIP) d = (double)FT_CLIP;
                nv = (float)d;
            } else {
                nv = (v - st.rms_mean[i]) * st.rms_inv_std[i];
                nv = fminf(fmaxf(nv, -FT_CLIP), FT_CLIP);
            }
            dst_obs[i] = nv;
        } else {
            dst_obs[i] = v;
        }
    }
}

// ============================================================================
// Kernel 4: k_reset_done (1 thread per env; pass force_all=1 for initial reset)
// ============================================================================
extern "C" __global__ void k_reset_done(
    SceneData sc, SimParams prm, EnvStatePtrs st,
    const float* spawn_pos, const float* spawn_vel, const int32_t* spawn_sec, const int32_t* spawn_bt,
    int32_t force_all, uint8_t* out_reset_mask
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= prm.B) return;
    bool need = (force_all != 0) || (st.step_term[b] != 0) || (st.step_trunc[b] != 0);
    if (out_reset_mask != nullptr) out_reset_mask[b] = need ? 1 : 0;
    if (need) {
        reset_single_env(b, sc, prm, st, spawn_pos, spawn_vel, spawn_sec, spawn_bt);
    }
}

extern "C" __global__ void k_project_path(SceneData sc, SimParams prm, EnvStatePtrs st) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= prm.B) return;
    float px = st.pos[b * 3], py = st.pos[b * 3 + 1], pz = st.pos[b * 3 + 2];
    int32_t sec = st.sector[b];
    float s_prev = st.path_s[b];
    bool has_prev = (s_prev >= 0.0f);
    float ps, pd, ptx, ptz, pqx, pqy, pqz; bool pjump;
    path_project(sc, px, py, pz, sec, has_prev, s_prev,
                 prm.path_back, prm.path_ahead, prm.path_margin, prm.path_reacquire,
                 ps, pd, ptx, ptz, pqx, pqy, pqz, pjump);
    st.path_s[b] = ps;
    st.path_dist[b] = pd;
    st.path_tx[b] = ptx;
    st.path_tz[b] = ptz;
}
