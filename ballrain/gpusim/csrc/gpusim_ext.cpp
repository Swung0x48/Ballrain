#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <nvrtc.h>
#include <cuda.h>

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpusim_types.h"

namespace {

CUmodule g_mod = nullptr;
CUfunction g_fn_physics = nullptr;
CUfunction g_fn_rays = nullptr;
CUfunction g_fn_fr_pack = nullptr;
CUfunction g_fn_reset = nullptr;
CUfunction g_fn_proj = nullptr;

inline void cu_check(CUresult res, const char* msg) {
    if (res != CUDA_SUCCESS) {
        const char* err = nullptr;
        cuGetErrorString(res, &err);
        throw std::runtime_error(std::string(msg) + ": " + (err ? err : "CUDA driver error"));
    }
}

inline void nvrtc_check(nvrtcResult res, const char* msg) {
    if (res != NVRTC_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": " + nvrtcGetErrorString(res));
    }
}

std::vector<char> load_or_compile_cubin(
    const std::string& cu_src,
    const std::string& arch,
    const std::string& cubin_path,
    const std::string& cuda_inc,
    const std::string& csrc_dir
) {
    {
        std::ifstream ifs(cubin_path, std::ios::binary | std::ios::ate);
        if (ifs.good()) {
            std::streamsize sz = ifs.tellg();
            if (sz > 0) {
                std::vector<char> buf((size_t)sz);
                ifs.seekg(0);
                if (ifs.read(buf.data(), sz)) {
                    return buf;
                }
            }
        }
    }

    nvrtcProgram prog = nullptr;
    nvrtc_check(nvrtcCreateProgram(&prog, cu_src.c_str(), "gpusim_kernels.cu", 0, nullptr, nullptr),
                "nvrtcCreateProgram");

    std::string opt_arch = "--gpu-architecture=" + arch;
    std::string opt_inc1 = "-I" + csrc_dir;
    std::string opt_inc2 = "-I" + cuda_inc;
    const char* opts[] = {
        opt_arch.c_str(),
        "--use_fast_math",
        "-std=c++17",
        opt_inc1.c_str(),
        opt_inc2.c_str(),
    };
    nvrtcResult comp_res = nvrtcCompileProgram(prog, 5, opts);
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(prog, &log_sz);
    if (comp_res != NVRTC_SUCCESS) {
        std::string log(log_sz, '\0');
        if (log_sz > 1) nvrtcGetProgramLog(prog, log.data());
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error("NVRTC compile failed:\n" + log);
    }
    size_t cubin_sz = 0;
    nvrtc_check(nvrtcGetCUBINSize(prog, &cubin_sz), "nvrtcGetCUBINSize");
    std::vector<char> cubin(cubin_sz);
    nvrtc_check(nvrtcGetCUBIN(prog, cubin.data()), "nvrtcGetCUBIN");
    nvrtcDestroyProgram(&prog);

    {
        std::string tmp = cubin_path + ".tmp";
        std::ofstream ofs(tmp, std::ios::binary);
        if (ofs.good()) {
            ofs.write(cubin.data(), (std::streamsize)cubin.size());
            ofs.close();
            std::rename(tmp.c_str(), cubin_path.c_str());
        }
    }
    return cubin;
}

template <typename T>
inline const T* ptr_c(const py::dict& d, const char* k) {
    auto t = d[k].cast<torch::Tensor>();
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "Tensor ", k, " must be contiguous CUDA");
    return t.data_ptr<T>();
}

template <typename T>
inline const T* ptr_opt_c(const py::dict& d, const char* k) {
    if (!d.contains(k) || d[k].is_none()) return nullptr;
    auto t = d[k].cast<torch::Tensor>();
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "Tensor ", k, " must be contiguous CUDA");
    return t.data_ptr<T>();
}

template <typename T>
inline T* ptr_m(const py::dict& d, const char* k) {
    auto t = d[k].cast<torch::Tensor>();
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "Tensor ", k, " must be contiguous CUDA");
    return t.data_ptr<T>();
}

SceneData unpack_scene(const py::dict& sc) {
    SceneData s{};
    s.tri_A = ptr_c<float>(sc, "tri_A");
    s.tri_B = ptr_c<float>(sc, "tri_B");
    s.tri_C = ptr_c<float>(sc, "tri_C");
    s.tri_N = ptr_c<float>(sc, "tri_N");
    s.tri_owner = ptr_c<int32_t>(sc, "tri_owner");
    s.tri_surf = ptr_c<uint8_t>(sc, "tri_surf");
    s.tri_is_rail = ptr_c<uint8_t>(sc, "tri_is_rail");
    s.tri_g_start = ptr_c<int32_t>(sc, "tri_g_start");
    s.tri_g_items = ptr_c<int32_t>(sc, "tri_g_items");
    s.tri_g_ox = sc["tri_g_ox"].cast<float>();
    s.tri_g_oz = sc["tri_g_oz"].cast<float>();
    s.tri_g_inv_cell = sc["tri_g_inv_cell"].cast<float>();
    s.tri_g_nx = sc["tri_g_nx"].cast<int32_t>();
    s.tri_g_nz = sc["tri_g_nz"].cast<int32_t>();
    s.n_tris = sc["n_tris"].cast<int32_t>();

    s.rail_A = ptr_c<float>(sc, "rail_A");
    s.rail_B = ptr_c<float>(sc, "rail_B");
    s.rail_C = ptr_c<float>(sc, "rail_C");
    s.rail_owner = ptr_c<int32_t>(sc, "rail_owner");
    s.rail_g_start = ptr_c<int32_t>(sc, "rail_g_start");
    s.rail_g_items = ptr_c<int32_t>(sc, "rail_g_items");
    s.rail_g_ox = sc["rail_g_ox"].cast<float>();
    s.rail_g_oz = sc["rail_g_oz"].cast<float>();
    s.rail_g_inv_cell = sc["rail_g_inv_cell"].cast<float>();
    s.rail_g_nx = sc["rail_g_nx"].cast<int32_t>();
    s.rail_g_nz = sc["rail_g_nz"].cast<int32_t>();
    s.n_rails = sc["n_rails"].cast<int32_t>();

    s.edge_S0 = ptr_c<float>(sc, "edge_S0");
    s.edge_S1 = ptr_c<float>(sc, "edge_S1");
    s.edge_g_start = ptr_c<int32_t>(sc, "edge_g_start");
    s.edge_g_items = ptr_c<int32_t>(sc, "edge_g_items");
    s.edge_g_ox = sc["edge_g_ox"].cast<float>();
    s.edge_g_oz = sc["edge_g_oz"].cast<float>();
    s.edge_g_inv_cell = sc["edge_g_inv_cell"].cast<float>();
    s.edge_g_nx = sc["edge_g_nx"].cast<int32_t>();
    s.edge_g_nz = sc["edge_g_nz"].cast<int32_t>();
    s.n_edges = sc["n_edges"].cast<int32_t>();

    s.fr_tiles = ptr_c<int32_t>(sc, "fr_tiles");
    s.fr_Hh = ptr_c<float>(sc, "fr_Hh");
    s.fr_P1 = ptr_c<float>(sc, "fr_P1");
    s.fr_P2 = ptr_c<float>(sc, "fr_P2");
    s.fr_Pd = ptr_c<float>(sc, "fr_Pd");
    s.fr_Poff = ptr_c<int32_t>(sc, "fr_Poff");
    s.fr_Pdim = ptr_c<int32_t>(sc, "fr_Pdim");
    s.fr_n_plev = sc["fr_n_plev"].cast<int32_t>();
    s.fr_Rr = ptr_c<float>(sc, "fr_Rr");
    s.fr_Rl = ptr_c<float>(sc, "fr_Rl");
    s.fr_Rn = ptr_c<int8_t>(sc, "fr_Rn");
    s.fr_Rf = ptr_c<uint8_t>(sc, "fr_Rf");
    s.fr_bidx = ptr_c<int32_t>(sc, "fr_bidx");
    s.fr_bricks = ptr_c<int16_t>(sc, "fr_bricks");
    s.fr_seg = ptr_c<float>(sc, "fr_seg");
    s.fr_rstart = ptr_c<int32_t>(sc, "fr_rstart");
    s.fr_ritems = ptr_c<int32_t>(sc, "fr_ritems");
    s.fr_uzones = ptr_c<float>(sc, "fr_uzones");
    s.fr_ntx = sc["fr_ntx"].cast<int32_t>();
    s.fr_ntz = sc["fr_ntz"].cast<int32_t>();
    s.fr_nbx = sc["fr_nbx"].cast<int32_t>();
    s.fr_nby = sc["fr_nby"].cast<int32_t>();
    s.fr_nbz = sc["fr_nbz"].cast<int32_t>();
    s.fr_n_seg = sc["fr_n_seg"].cast<int32_t>();
    s.fr_n_uz = sc["fr_n_uz"].cast<int32_t>();
    s.fr_ox = sc["fr_ox"].cast<float>();
    s.fr_oz = sc["fr_oz"].cast<float>();
    s.fr_sx0 = sc["fr_sx0"].cast<float>();
    s.fr_sy0 = sc["fr_sy0"].cast<float>();
    s.fr_sz0 = sc["fr_sz0"].cast<float>();
    s.fr_void_y = sc["fr_void_y"].cast<float>();
    s.fr_S1 = ptr_c<float>(sc, "fr_S1");
    s.fr_S2 = ptr_c<float>(sc, "fr_S2");

    s.path_P = ptr_c<float>(sc, "path_P");
    s.path_seg = ptr_c<float>(sc, "path_seg");
    s.path_tan = ptr_c<float>(sc, "path_tan");
    s.path_seg_len = ptr_c<float>(sc, "path_seg_len");
    s.path_L2 = ptr_c<float>(sc, "path_L2");
    s.path_cum = ptr_c<float>(sc, "path_cum");
    s.path_t_ms = ptr_c<float>(sc, "path_t_ms");
    s.path_sec_lo = ptr_c<float>(sc, "path_sec_lo");
    s.path_sec_hi = ptr_c<float>(sc, "path_sec_hi");
    s.path_n_pts = sc["path_n_pts"].cast<int32_t>();
    s.path_length = sc["path_length"].cast<float>();

    s.depth_boxes = ptr_c<float>(sc, "depth_boxes");
    s.n_depth = sc["n_depth"].cast<int32_t>();
    s.cp_pos = ptr_c<float>(sc, "cp_pos");
    s.trafo_pos = ptr_c<float>(sc, "trafo_pos");
    s.trafo_target = ptr_c<int32_t>(sc, "trafo_target");
    s.n_trafo = sc["n_trafo"].cast<int32_t>();
    s.pickup_pos = ptr_c<float>(sc, "pickup_pos");
    s.pickup_sec = ptr_c<int32_t>(sc, "pickup_sec");
    s.pickup_is_life = ptr_c<uint8_t>(sc, "pickup_is_life");
    s.n_pickups = sc["n_pickups"].cast<int32_t>();

    s.init_box_pos = ptr_c<float>(sc, "init_box_pos");
    s.init_box_half = ptr_c<float>(sc, "init_box_half");
    s.init_box_mass = ptr_c<float>(sc, "init_box_mass");
    s.init_box_sec = ptr_c<int32_t>(sc, "init_box_sec");
    s.init_prop_pos = ptr_c<float>(sc, "init_prop_pos");
    s.init_prop_sec = ptr_c<int32_t>(sc, "init_prop_sec");
    s.init_prop_type = ptr_c<uint8_t>(sc, "init_prop_type");
    s.pusher_pos = ptr_c<float>(sc, "pusher_pos");
    s.balloon_init_x = sc["balloon_init_x"].cast<float>();
    s.balloon_init_y = sc["balloon_init_y"].cast<float>();
    s.balloon_init_z = sc["balloon_init_z"].cast<float>();
    s.cam_cos = sc["cam_cos"].cast<float>();
    s.cam_sin = sc["cam_sin"].cast<float>();
    return s;
}

SimParams unpack_params(const py::dict& p) {
    SimParams r{};
    r.B = p["B"].cast<int32_t>();
    r.action_repeat = p["action_repeat"].cast<int32_t>();
    r.max_ep_steps = p["max_ep_steps"].cast<int32_t>();
    r.trafo_freeze_steps = p["trafo_freeze_steps"].cast<int32_t>();
    r.fastreach_enabled = p["fastreach_enabled"].cast<int32_t>();
    r.use_rms = p["use_rms"].cast<int32_t>();

    r.gamma = p["gamma"].cast<float>();
    r.progress_weight = p["progress_weight"].cast<float>();
    r.time_weight = p["time_weight"].cast<float>();
    r.finish_bonus = p["finish_bonus"].cast<float>();
    r.death_penalty = p["death_penalty"].cast<float>();
    r.death_refund = p["death_refund"].cast<float>();
    r.pickup_weight = p["pickup_weight"].cast<float>();
    r.path_back = p["path_back"].cast<float>();
    r.path_ahead = p["path_ahead"].cast<float>();
    r.path_margin = p["path_margin"].cast<float>();
    r.path_reacquire = p["path_reacquire"].cast<float>();
    r.hold_unsupported = p["hold_unsupported"].cast<int32_t>();
    r.pickup_death_life = p["pickup_death_life"].cast<int32_t>();
    r.pending_followers_as_points = p["pending_followers_as_points"].cast<int32_t>();

    r.dr_friction_std = p["dr_friction_std"].cast<float>();
    r.dr_restitution_std = p["dr_restitution_std"].cast<float>();
    r.dr_damping_std = p["dr_damping_std"].cast<float>();
    r.dr_keeper_jitter = p["dr_keeper_jitter"].cast<int32_t>();
    r.n_spawns = p["n_spawns"].cast<int32_t>();
    return r;
}

EnvStatePtrs unpack_state(const py::dict& st) {
    EnvStatePtrs e{};
    e.pos = ptr_m<float>(st, "pos");
    e.vel = ptr_m<float>(st, "vel");
    e.omega = ptr_m<float>(st, "omega");
    e.quat = ptr_m<float>(st, "quat");
    e.ball_type = ptr_m<int32_t>(st, "ball_type");
    e.sector = ptr_m<int32_t>(st, "sector");
    e.checkpoints = ptr_m<int32_t>(st, "checkpoints");
    e.lives = ptr_m<int32_t>(st, "lives");
    e.points = ptr_m<float>(st, "points");
    e.sr_ms = ptr_m<float>(st, "sr_ms");
    e.frames_since_cp = ptr_m<int32_t>(st, "frames_since_cp");
    e.ep_steps = ptr_m<int32_t>(st, "ep_steps");
    e.ep_id = ptr_m<int64_t>(st, "ep_id");
    e.trafo_timer = ptr_m<int32_t>(st, "trafo_timer");
    e.trafo_target = ptr_m<int32_t>(st, "trafo_target");
    e.trafo_cooldown = ptr_m<int32_t>(st, "trafo_cooldown");
    e.keeper_age = ptr_m<int32_t>(st, "keeper_age");
    e.air_streak = ptr_m<int32_t>(st, "air_streak");
    e.pickup_mask = ptr_m<int32_t>(st, "pickup_mask");

    e.path_s = ptr_m<float>(st, "path_s");
    e.path_dist = ptr_m<float>(st, "path_dist");
    e.path_tx = ptr_m<float>(st, "path_tx");
    e.path_tz = ptr_m<float>(st, "path_tz");
    e.rew_s = ptr_m<float>(st, "rew_s");
    e.rew_held = ptr_m<float>(st, "rew_held");
    e.rew_sec_paid = ptr_m<float>(st, "rew_sec_paid");
    e.rew_sr = ptr_m<float>(st, "rew_sr");
    e.rew_pts = ptr_m<float>(st, "rew_pts");
    e.rew_lives = ptr_m<int32_t>(st, "rew_lives");
    e.rew_cp = ptr_m<int32_t>(st, "rew_cp");

    e.dr_params = ptr_m<float>(st, "dr_params");
    e.rng_state = reinterpret_cast<uint64_t*>(ptr_m<int64_t>(st, "rng_state"));

    e.box_pos = ptr_m<float>(st, "box_pos");
    e.box_vel = ptr_m<float>(st, "box_vel");
    e.prop_pos = ptr_m<float>(st, "prop_pos");
    e.prop_vel = ptr_m<float>(st, "prop_vel");
    e.balloon_pos = ptr_m<float>(st, "balloon_pos");
    e.balloon_vel = ptr_m<float>(st, "balloon_vel");

    e.mind_count = ptr_m<int32_t>(st, "mind_count");
    e.mind_gap = ptr_m<float>(st, "mind_gap");
    e.mind_norm = ptr_m<float>(st, "mind_norm");
    e.mind_surf = ptr_m<int32_t>(st, "mind_surf");
    e.mind_flags = ptr_m<int32_t>(st, "mind_flags");
    e.mind_partner = ptr_m<int32_t>(st, "mind_partner");
    e.mind_partner_vel = ptr_m<float>(st, "mind_partner_vel");

    e.fric_count = ptr_m<int32_t>(st, "fric_count");
    e.fric_press = ptr_m<float>(st, "fric_press");
    e.fric_norm = ptr_m<float>(st, "fric_norm");
    e.fric_rail = ptr_m<int32_t>(st, "fric_rail");

    e.supported = ptr_m<uint8_t>(st, "supported");
    e.support_pt = ptr_m<float>(st, "support_pt");
    e.contact_pt = ptr_m<float>(st, "contact_pt");

    e.step_reward = ptr_m<float>(st, "step_reward");
    e.step_term = ptr_m<uint8_t>(st, "step_term");
    e.step_trunc = ptr_m<uint8_t>(st, "step_trunc");
    e.step_finish = ptr_m<uint8_t>(st, "step_finish");

    e.ray_hg_y = ptr_m<float>(st, "ray_hg_y");
    e.ray_edge_fan = ptr_m<float>(st, "ray_edge_fan");
    e.ray_edge_mesh = ptr_m<float>(st, "ray_edge_mesh");
    e.ray_rail_dist = ptr_m<float>(st, "ray_rail_dist");
    e.ray_rail_dir = ptr_m<float>(st, "ray_rail_dir");
    e.ray_rails_lr = ptr_m<float>(st, "ray_rails_lr");

    e.out_raw = ptr_m<float>(st, "out_raw");
    e.out_obs = ptr_m<float>(st, "out_obs");

    e.rms_mean = ptr_opt_c<float>(st, "rms_mean");
    e.rms_inv_std = ptr_opt_c<float>(st, "rms_inv_std");
    e.rms_mean4 = ptr_opt_c<double>(st, "rms_mean4");
    e.rms_inv_std4 = ptr_opt_c<double>(st, "rms_inv_std4");
    e.cam_override = ptr_opt_c<float>(st, "cam_override");
    e.active_mask = ptr_opt_c<uint8_t>(st, "active_mask");
    return e;
}

} // namespace

void init_kernels(
    const std::string& cu_src,
    const std::string& arch,
    const std::string& cubin_path,
    const std::string& cuda_inc
) {
    if (g_mod != nullptr) return;
    // Ensure CUDA primary context is initialized via PyTorch
    at::cuda::getCurrentCUDAStream();
    std::string csrc_dir = cubin_path;
    auto pos = cu_src.find('\n');
    (void)pos;
    // Extract csrc_dir from gpusim_ext.cpp location passed via __FILE__
    std::string self_file = __FILE__;
    auto slash = self_file.find_last_of("/\\");
    std::string dir = (slash == std::string::npos) ? "." : self_file.substr(0, slash);

    auto cubin = load_or_compile_cubin(cu_src, arch, cubin_path, cuda_inc, dir);
    cu_check(cuModuleLoadData(&g_mod, cubin.data()), "cuModuleLoadData");
    cu_check(cuModuleGetFunction(&g_fn_physics, g_mod, "k_physics_step"), "get k_physics_step");
    cu_check(cuModuleGetFunction(&g_fn_rays, g_mod, "k_obs_rays"), "get k_obs_rays");
    cu_check(cuModuleGetFunction(&g_fn_fr_pack, g_mod, "k_obs_fastreach_pack"), "get k_obs_fastreach_pack");
    cu_check(cuModuleGetFunction(&g_fn_reset, g_mod, "k_reset_done"), "get k_reset_done");
    cu_check(cuModuleGetFunction(&g_fn_proj, g_mod, "k_project_path"), "get k_project_path");
}

void step_physics(const py::dict& sc_d, const py::dict& prm_d, const py::dict& st_d, torch::Tensor actions) {
    TORCH_CHECK(g_fn_physics != nullptr, "gpusim kernels not initialized");
    TORCH_CHECK(actions.is_cuda() && actions.is_contiguous() && actions.scalar_type() == torch::kInt64,
                "actions must be contiguous int64 CUDA tensor");
    SceneData sc = unpack_scene(sc_d);
    SimParams prm = unpack_params(prm_d);
    EnvStatePtrs st = unpack_state(st_d);
    const int64_t* act_ptr = actions.data_ptr<int64_t>();

    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
    int threads = 128;
    int blocks = (prm.B + threads - 1) / threads;
    void* args[] = {&sc, &prm, &st, &act_ptr};
    cu_check(cuLaunchKernel(g_fn_physics, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr),
             "launch k_physics_step");
}

void compute_obs(const py::dict& sc_d, const py::dict& prm_d, const py::dict& st_d) {
    TORCH_CHECK(g_fn_rays != nullptr && g_fn_fr_pack != nullptr, "gpusim kernels not initialized");
    SceneData sc = unpack_scene(sc_d);
    SimParams prm = unpack_params(prm_d);
    EnvStatePtrs st = unpack_state(st_d);
    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();

    // 4 warps = 128 threads per block -> 4 envs per block
    int threads = 128;
    int blocks = (prm.B + 3) / 4;
    void* args[] = {&sc, &prm, &st};
    cu_check(cuLaunchKernel(g_fn_rays, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr),
             "launch k_obs_rays");
    cu_check(cuLaunchKernel(g_fn_fr_pack, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr),
             "launch k_obs_fastreach_pack");
}

void reset_done(
    const py::dict& sc_d,
    const py::dict& prm_d,
    const py::dict& st_d,
    torch::Tensor spawn_pos,
    torch::Tensor spawn_vel,
    torch::Tensor spawn_sec,
    torch::Tensor spawn_bt,
    int32_t force_all,
    c10::optional<torch::Tensor> reset_mask
) {
    TORCH_CHECK(g_fn_reset != nullptr, "gpusim kernels not initialized");
    SceneData sc = unpack_scene(sc_d);
    SimParams prm = unpack_params(prm_d);
    EnvStatePtrs st = unpack_state(st_d);

    const float* sp_p = spawn_pos.data_ptr<float>();
    const float* sp_v = spawn_vel.data_ptr<float>();
    const int32_t* sp_s = spawn_sec.data_ptr<int32_t>();
    const int32_t* sp_b = spawn_bt.data_ptr<int32_t>();
    uint8_t* rm_ptr = reset_mask.has_value() ? reset_mask->data_ptr<uint8_t>() : nullptr;

    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
    int threads = 128;
    int blocks = (prm.B + threads - 1) / threads;
    void* args[] = {&sc, &prm, &st, &sp_p, &sp_v, &sp_s, &sp_b, &force_all, &rm_ptr};
    cu_check(cuLaunchKernel(g_fn_reset, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr),
             "launch k_reset_done");
}

void project_path(const py::dict& sc_d, const py::dict& prm_d, const py::dict& st_d) {
    TORCH_CHECK(g_fn_proj != nullptr, "gpusim kernels not initialized");
    SceneData sc = unpack_scene(sc_d);
    SimParams prm = unpack_params(prm_d);
    EnvStatePtrs st = unpack_state(st_d);
    CUstream stream = (CUstream)at::cuda::getCurrentCUDAStream().stream();
    int threads = 128;
    int blocks = (prm.B + threads - 1) / threads;
    void* args[] = {&sc, &prm, &st};
    cu_check(cuLaunchKernel(g_fn_proj, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr),
             "launch k_project_path");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_kernels", &init_kernels);
    m.def("step_physics", &step_physics);
    m.def("compute_obs", &compute_obs);
    m.def("reset_done", &reset_done);
    m.def("project_path", &project_path);
}
