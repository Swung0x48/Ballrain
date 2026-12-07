#pragma once
#ifdef __CUDACC_RTC__
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <stdint.h>
#endif

#ifdef __CUDACC__
#define GPUSIM_HD __host__ __device__
#else
#define GPUSIM_HD
#endif

static constexpr int GPUSIM_N_OBS = 349;
static constexpr int GPUSIM_N_ACT = 9;
static constexpr int GPUSIM_N_BOX = 7;        // 6 P_Box + 1 P_Modul_34_Schiebestein
static constexpr int GPUSIM_N_PROP = 19;      // 19 P_Ball_* prop spheres across L01
static constexpr int GPUSIM_N_TRAFO = 4;      // 4 unique P_Trafo_* pads in L01
static constexpr int GPUSIM_N_PUSHER = 2;     // 2 P_Modul_01 pushers in L01 S3
static constexpr int GPUSIM_N_PICKUP = 15;    // 11 point + 4 life balls in L01
static constexpr int GPUSIM_N_CP = 3;         // 3 checkpoints in L01
static constexpr int GPUSIM_N_DEPTH = 3;      // 3 DepthTestCubes in L01
static constexpr int GPUSIM_MAX_MIND = 8;
static constexpr int GPUSIM_MAX_FRIC = 4;
static constexpr int GPUSIM_N_PSI = 396;

struct SceneData {
    // Static triangles (Grid2D)
    const float* tri_A;       // [n_tris, 3]
    const float* tri_B;       // [n_tris, 3]
    const float* tri_C;       // [n_tris, 3]
    const float* tri_N;       // [n_tris, 3]
    const int32_t* tri_owner; // [n_tris]
    const uint8_t* tri_surf;  // [n_tris] surface slot 1..4 (1=stone,2=wood,3=metal,4=other)
    const uint8_t* tri_is_rail; // [n_tris] 0/1
    const int32_t* tri_g_start; // [nx*nz + 1]
    const int32_t* tri_g_items; // [n_items]
    float tri_g_ox, tri_g_oz, tri_g_inv_cell;
    int32_t tri_g_nx, tri_g_nz, n_tris;

    // Rail triangles (Grid2D)
    const float* rail_A;
    const float* rail_B;
    const float* rail_C;
    const int32_t* rail_owner;
    const int32_t* rail_g_start;
    const int32_t* rail_g_items;
    float rail_g_ox, rail_g_oz, rail_g_inv_cell;
    int32_t rail_g_nx, rail_g_nz, n_rails;

    // Walkable boundary edges (Grid2D)
    const float* edge_S0;     // [n_edges, 3]
    const float* edge_S1;     // [n_edges, 3]
    const int32_t* edge_g_start;
    const int32_t* edge_g_items;
    float edge_g_ox, edge_g_oz, edge_g_inv_cell;
    int32_t edge_g_nx, edge_g_nz, n_edges;

    // FastReach static fields
    const int32_t* fr_tiles;  // [ntx, ntz]
    const float* fr_Hh;       // [n_tiles, 8, 8, 3]
    const float* fr_P1;       // [n_tiles, 4, 4, 2]
    const float* fr_P2;       // [n_tiles, 2, 2, 2]
    const float* fr_Pd;       // [n_pd, 2]
    const int32_t* fr_Poff;   // [10]
    const int32_t* fr_Pdim;   // [9, 2]
    int32_t fr_n_plev;
    const float* fr_Rr;       // [n_tiles, 8, 8, 4]
    const float* fr_Rl;       // [n_tiles, 8, 8, 4]
    const int8_t* fr_Rn;      // [n_tiles, 8, 8, 4, 2]
    const uint8_t* fr_Rf;     // [n_tiles, 8, 8, 4]
    const int32_t* fr_bidx;   // [nbx, nby, nbz]
    const int16_t* fr_bricks; // [n_bricks, 9, 9, 9]
    const float* fr_seg;      // [n_seg, 7]
    const int32_t* fr_rstart; // [ntx*ntz + 1]
    const int32_t* fr_ritems; // [n_ritems]
    const float* fr_uzones;   // [n_uz, 6]
    int32_t fr_ntx, fr_ntz, fr_nbx, fr_nby, fr_nbz, fr_n_seg, fr_n_uz;
    float fr_ox, fr_oz, fr_sx0, fr_sy0, fr_sz0, fr_void_y;
    const float* fr_S1;       // [3, 397]
    const float* fr_S2;       // [3, 397]

    // Reference path
    const float* path_P;      // [n_pts, 3]
    const float* path_seg;    // [n_pts-1, 3]
    const float* path_tan;    // [n_pts-1, 3]
    const float* path_seg_len;// [n_pts-1]
    const float* path_L2;     // [n_pts-1]
    const float* path_cum;    // [n_pts]
    const float* path_t_ms;   // [n_pts]
    const float* path_sec_lo; // [4]
    const float* path_sec_hi; // [4]
    int32_t path_n_pts;
    float path_length;

    // Level static triggers / geometry metadata
    const float* depth_boxes; // [n_depth, 6] (lo_x, lo_y, lo_z, hi_x, hi_y, hi_z)
    int32_t n_depth;
    const float* cp_pos;      // [3, 3]
    const float* trafo_pos;   // [n_trafo, 3]
    const int32_t* trafo_target; // [n_trafo]
    int32_t n_trafo;
    const float* pickup_pos;  // [15, 3]
    const int32_t* pickup_sec;// [15]
    const uint8_t* pickup_is_life; // [15]
    int32_t n_pickups;

    // Initial dynamic body placements (for reset)
    const float* init_box_pos;  // [N_BOX, 3]
    const float* init_box_half; // [N_BOX, 3]
    const float* init_box_mass; // [N_BOX]
    const int32_t* init_box_sec;// [N_BOX]
    const float* init_prop_pos; // [N_PROP, 3]
    const int32_t* init_prop_sec;// [N_PROP]
    const uint8_t* init_prop_type;// [N_PROP] 0=wood,1=paper,2=stone
    const float* pusher_pos;    // [N_PUSHER, 3]
    float balloon_init_x, balloon_init_y, balloon_init_z;

    // Camera (own_camera quarter 2 -> yaw = pi)
    float cam_cos, cam_sin;
};

struct SimParams {
    int32_t B;
    int32_t action_repeat;
    int32_t max_ep_steps;
    int32_t trafo_freeze_steps;
    int32_t fastreach_enabled;
    int32_t use_rms;

    // RewardConfig (r10 defaults)
    float gamma;
    float progress_weight;
    float time_weight;
    float finish_bonus;
    float death_penalty;
    float death_refund;
    float pickup_weight;
    float path_back;
    float path_ahead;
    float path_margin;
    float path_reacquire;
    int32_t hold_unsupported;
    int32_t pickup_death_life;
    int32_t pending_followers_as_points;

    // Domain randomization stds (0 = deterministic)
    float dr_friction_std;
    float dr_restitution_std;
    float dr_damping_std;
    int32_t dr_keeper_jitter;
    int32_t n_spawns;
};

struct EnvStatePtrs {
    float* pos;          // [B, 3]
    float* vel;          // [B, 3]
    float* omega;        // [B, 3]
    float* quat;         // [B, 4]
    int32_t* ball_type;  // [B]
    int32_t* sector;     // [B]
    int32_t* checkpoints;// [B]
    int32_t* lives;      // [B]
    float* points;       // [B]
    float* sr_ms;        // [B]
    int32_t* frames_since_cp; // [B]
    int32_t* ep_steps;   // [B]
    int64_t* ep_id;      // [B]
    int32_t* trafo_timer;// [B]
    int32_t* trafo_target;// [B]
    int32_t* trafo_cooldown;// [B]
    int32_t* keeper_age; // [B]
    int32_t* air_streak; // [B]
    int32_t* pickup_mask;// [B]

    // Path & reward state
    float* path_s;       // [B]
    float* path_dist;    // [B]
    float* path_tx;      // [B]
    float* path_tz;      // [B]
    float* rew_s;        // [B]
    float* rew_held;     // [B]
    float* rew_sec_paid; // [B]
    float* rew_sr;       // [B]
    float* rew_pts;      // [B]
    int32_t* rew_lives;  // [B]
    int32_t* rew_cp;     // [B]

    // DR & RNG
    float* dr_params;    // [B, 4] (fric_scale, rest_scale, damp_scale, keeper_steps)
    uint64_t* rng_state; // [B]

    // Dynamic mechanisms per env
    float* box_pos;      // [B, N_BOX, 3]
    float* box_vel;      // [B, N_BOX, 3]
    float* prop_pos;     // [B, N_PROP, 3]
    float* prop_vel;     // [B, N_PROP, 3]
    float* balloon_pos;  // [B, 3]
    float* balloon_vel;  // [B, 3]

    // Contact obs intermediates (written by physics or state loader)
    int32_t* mind_count;      // [B]
    float* mind_gap;          // [B, 8]
    float* mind_norm;         // [B, 8, 3]
    int32_t* mind_surf;       // [B, 8]
    int32_t* mind_flags;      // [B, 8] (bit0: rail, bit1: moving)
    int32_t* mind_partner;    // [B, 8]
    float* mind_partner_vel;  // [B, 8, 3]

    int32_t* fric_count;      // [B]
    float* fric_press;        // [B, 4]
    float* fric_norm;         // [B, 4, 3]
    int32_t* fric_rail;       // [B, 4]

    uint8_t* supported;       // [B]
    float* support_pt;        // [B, 3]
    float* contact_pt;        // [B, 3]

    // Step outputs
    float* step_reward;       // [B]
    uint8_t* step_term;       // [B]
    uint8_t* step_trunc;      // [B]
    uint8_t* step_finish;     // [B]

    // Ray intermediates
    float* ray_hg_y;          // [B, 49]
    float* ray_edge_fan;      // [B, 8]
    float* ray_edge_mesh;     // [B]
    float* ray_rail_dist;     // [B]
    float* ray_rail_dir;      // [B, 2]
    float* ray_rails_lr;      // [B, 12]

    // Output observations
    float* out_raw;           // [B, 349]
    float* out_obs;           // [B, 349]

    // Optional RMS normalization + obs parity helpers
    const float* rms_mean;    // [349] or nullptr
    const float* rms_inv_std; // [349] or nullptr
    const double* rms_mean4;  // [4] or nullptr
    const double* rms_inv_std4; // [4] or nullptr
    const float* cam_override;// [B, 5] or nullptr (cos0, sin0, cos1, sin1, rotating)
    const uint8_t* active_mask; // [B] or nullptr (when non-null, only compute obs where active_mask[b]!=0)
};
