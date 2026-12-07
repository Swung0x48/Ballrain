#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cstdint>
#include <string>
#include <vector>

namespace {

#define CU_CHECK(call)                                                         \
    do {                                                                       \
        CUresult _r = (call);                                                  \
        if (_r != CUDA_SUCCESS) {                                              \
            const char* _err_str = nullptr;                                    \
            cuGetErrorString(_r, &_err_str);                                   \
            TORCH_CHECK(false, "CUDA Driver API error ", (int)_r, ": ",        \
                        _err_str ? _err_str : "unknown");                      \
        }                                                                      \
    } while (0)

constexpr int32_t kSplitKGemm = 4;
constexpr int32_t kSplitKFc3 = 8;

struct ParamDesc {
    float* param;
    const float* grad;
    float* exp_avg;
    float* exp_avg_sq;
    float* step_ptr;
    int64_t numel;
    int32_t role;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
};

struct AdamParamTable {
    ParamDesc items[20];
    int32_t count;
};

static CUmodule g_mod_tf32 = nullptr;
static CUmodule g_mod_fp32 = nullptr;

static CUfunction fn_epoch_shuffle = nullptr;
static CUfunction fn_epoch_mb_stats = nullptr;
static CUfunction fn_prep_mb = nullptr;
static CUfunction fn_fwd_linear_tanh_tf32 = nullptr;
static CUfunction fn_fwd_linear_tanh_fp32 = nullptr;
static CUfunction fn_fwd_heads_and_loss = nullptr;
static CUfunction fn_bwd_fc3_dX = nullptr;
static CUfunction fn_bwd_fc3_dW3_splitk = nullptr;
static CUfunction fn_bwd_fc2_dX_tf32 = nullptr;
static CUfunction fn_bwd_fc2_dX_fp32 = nullptr;
static CUfunction fn_bwd_dW1_dW2_tf32 = nullptr;
static CUfunction fn_bwd_dW1_dW2_fp32 = nullptr;
static CUfunction fn_reduce_splitk_and_norm = nullptr;
static CUfunction fn_adam_clip_step = nullptr;
static CUfunction fn_adam_step_inc = nullptr;
static CUfunction fn_fwd_heads_only = nullptr;
static CUfunction fn_pad_obs = nullptr;

static inline int32_t pad32(int32_t x) { return ((x + 31) / 32) * 32; }
static inline int32_t cdiv(int32_t a, int32_t b) { return (a + b - 1) / b; }

static inline void* ptr_or_null(const c10::optional<torch::Tensor>& t) {
    if (!t.has_value() || !t->defined()) return nullptr;
    return t->data_ptr();
}

static void get_fn(CUmodule mod, const char* name, CUfunction* out) {
    CU_CHECK(cuModuleGetFunction(out, mod, name));
}

} // namespace

void load_cubins(py::bytes cubin_tf32, py::bytes cubin_fp32) {
    std::string s_tf32 = cubin_tf32;
    std::string s_fp32 = cubin_fp32;
    if (g_mod_tf32) { cuModuleUnload(g_mod_tf32); g_mod_tf32 = nullptr; }
    if (g_mod_fp32) { cuModuleUnload(g_mod_fp32); g_mod_fp32 = nullptr; }

    CU_CHECK(cuModuleLoadData(&g_mod_tf32, s_tf32.data()));
    CU_CHECK(cuModuleLoadData(&g_mod_fp32, s_fp32.data()));

    get_fn(g_mod_tf32, "k_epoch_shuffle", &fn_epoch_shuffle);
    get_fn(g_mod_tf32, "k_epoch_mb_stats", &fn_epoch_mb_stats);
    get_fn(g_mod_tf32, "k_prep_mb", &fn_prep_mb);
    get_fn(g_mod_tf32, "k_fwd_linear_tanh_2stream_tf32_1", &fn_fwd_linear_tanh_tf32);
    get_fn(g_mod_fp32, "k_fwd_linear_tanh_2stream_tf32_0", &fn_fwd_linear_tanh_fp32);
    get_fn(g_mod_tf32, "k_fwd_heads_and_loss", &fn_fwd_heads_and_loss);
    get_fn(g_mod_tf32, "k_bwd_fc3_dX", &fn_bwd_fc3_dX);
    get_fn(g_mod_tf32, "k_bwd_fc3_dW3_splitk", &fn_bwd_fc3_dW3_splitk);
    get_fn(g_mod_tf32, "k_bwd_fc2_dX_2stream_tf32_1", &fn_bwd_fc2_dX_tf32);
    get_fn(g_mod_fp32, "k_bwd_fc2_dX_2stream_tf32_0", &fn_bwd_fc2_dX_fp32);
    get_fn(g_mod_tf32, "k_bwd_dW1_dW2_splitk_tf32_1", &fn_bwd_dW1_dW2_tf32);
    get_fn(g_mod_fp32, "k_bwd_dW1_dW2_splitk_tf32_0", &fn_bwd_dW1_dW2_fp32);
    get_fn(g_mod_tf32, "k_reduce_splitk_and_norm", &fn_reduce_splitk_and_norm);
    get_fn(g_mod_tf32, "k_adam_clip_step", &fn_adam_clip_step);
    get_fn(g_mod_tf32, "k_adam_step_inc_and_record", &fn_adam_step_inc);
    get_fn(g_mod_tf32, "k_fwd_heads_only", &fn_fwd_heads_only);
    get_fn(g_mod_tf32, "k_pad_obs", &fn_pad_obs);
}

void fused_forward(
    torch::Tensor obs,
    torch::Tensor obs_pad_buf,
    torch::Tensor H1_pi,
    torch::Tensor H1_v,
    torch::Tensor H2_pi,
    torch::Tensor H2_v,
    torch::Tensor out_logits,
    torch::Tensor out_v,
    torch::Tensor W_pi0, torch::Tensor b_pi0,
    torch::Tensor W_pi2, torch::Tensor b_pi2,
    torch::Tensor W_h0,  torch::Tensor b_h0,
    c10::optional<torch::Tensor> W_h1, c10::optional<torch::Tensor> b_h1,
    c10::optional<torch::Tensor> W_h2, c10::optional<torch::Tensor> b_h2,
    torch::Tensor W_v0,  torch::Tensor b_v0,
    torch::Tensor W_v2,  torch::Tensor b_v2,
    torch::Tensor W_v4,  torch::Tensor b_v4,
    int64_t n_obs64,
    int64_t h1_64,
    int64_t h2_64,
    int64_t n_act64,
    int64_t n_heads64,
    bool is_ball_type,
    bool use_tf32
) {
    TORCH_CHECK(fn_fwd_linear_tanh_tf32 != nullptr, "CUDA cubins not loaded");
    cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();

    int32_t M = (int32_t)obs.size(0);
    int32_t n_obs = (int32_t)n_obs64;
    int32_t n_obs_pad = pad32(n_obs);
    int32_t h1 = (int32_t)h1_64;
    int32_t h1_pad = pad32(h1);
    int32_t h2 = (int32_t)h2_64;
    int32_t h2_pad = pad32(h2);
    int32_t n_act = (int32_t)n_act64;
    int32_t n_heads = (int32_t)n_heads64;
    int32_t is_bt = is_ball_type ? 1 : 0;

    const void* p_obs_in = nullptr;
    if (n_obs == n_obs_pad) {
        p_obs_in = obs.data_ptr();
    } else {
        void* p_src = obs.data_ptr();
        void* p_dst = obs_pad_buf.data_ptr();
        void* pad_args[] = {&p_src, &p_dst, &M, &n_obs, &n_obs_pad};
        int32_t grid = std::min(M, 128);
        CU_CHECK(cuLaunchKernel(fn_pad_obs, std::max(1, grid), 1, 1, 256, 1, 1, 0, st, pad_args, nullptr));
        p_obs_in = p_dst;
    }

    CUfunction fn_lin = use_tf32 ? fn_fwd_linear_tanh_tf32 : fn_fwd_linear_tanh_fp32;
    int32_t apply_tanh = 1;

    {
        void* A_pi = const_cast<void*>(p_obs_in);
        void* pW_pi0 = W_pi0.data_ptr();
        void* pb_pi0 = b_pi0.data_ptr();
        void* pH1_pi = H1_pi.data_ptr();
        void* A_v = const_cast<void*>(p_obs_in);
        void* pW_v0 = W_v0.data_ptr();
        void* pb_v0 = b_v0.data_ptr();
        void* pH1_v = H1_v.data_ptr();
        void* args[] = {&A_pi, &pW_pi0, &pb_pi0, &pH1_pi, &M,
                        &A_v, &pW_v0, &pb_v0, &pH1_v, &M,
                        &h1, &h1_pad, &n_obs, &n_obs_pad, &apply_tanh};
        CU_CHECK(cuLaunchKernel(fn_lin, cdiv(M, 32), cdiv(h1_pad, 64), 2, 128, 1, 1, 0, st, args, nullptr));
    }

    {
        void* pH1_pi = H1_pi.data_ptr();
        void* pW_pi2 = W_pi2.data_ptr();
        void* pb_pi2 = b_pi2.data_ptr();
        void* pH2_pi = H2_pi.data_ptr();
        void* pH1_v = H1_v.data_ptr();
        void* pW_v2 = W_v2.data_ptr();
        void* pb_v2 = b_v2.data_ptr();
        void* pH2_v = H2_v.data_ptr();
        void* args[] = {&pH1_pi, &pW_pi2, &pb_pi2, &pH2_pi, &M,
                        &pH1_v, &pW_v2, &pb_v2, &pH2_v, &M,
                        &h2, &h2_pad, &h1, &h1_pad, &apply_tanh};
        CU_CHECK(cuLaunchKernel(fn_lin, cdiv(M, 32), cdiv(h2_pad, 64), 2, 128, 1, 1, 0, st, args, nullptr));
    }

    {
        void* pH2_pi = H2_pi.data_ptr();
        void* pH2_v = H2_v.data_ptr();
        void* pW_h0 = W_h0.data_ptr();
        void* pW_h1 = ptr_or_null(W_h1);
        void* pW_h2 = ptr_or_null(W_h2);
        void* pb_h0 = b_h0.data_ptr();
        void* pb_h1 = ptr_or_null(b_h1);
        void* pb_h2 = ptr_or_null(b_h2);
        void* pW_v4 = W_v4.data_ptr();
        void* pb_v4 = b_v4.data_ptr();
        void* p_raw = obs.data_ptr();
        void* p_out_l = out_logits.data_ptr();
        void* p_out_v = out_v.data_ptr();
        int32_t total_out = n_heads * n_act;
        size_t smem = ((size_t)total_out * h2_pad + h2_pad + total_out) * sizeof(float);
        int32_t gx = std::min(64, std::max(1, cdiv(M, 8)));
        void* args[] = {&pH2_pi, &pH2_v, &pW_h0, &pW_h1, &pW_h2,
                        &pb_h0, &pb_h1, &pb_h2, &pW_v4, &pb_v4,
                        &p_raw, &M, &n_obs, &h2, &h2_pad, &n_act, &n_heads, &is_bt,
                        &p_out_l, &p_out_v};
        CU_CHECK(cuLaunchKernel(fn_fwd_heads_only, gx, 1, 1, 256, 1, 1, (unsigned int)smem, st, args, nullptr));
    }
}

void fused_ppo_epoch(
    torch::Tensor obs_all,
    torch::Tensor act_all,
    torch::Tensor old_lp_all,
    torch::Tensor adv_all,
    torch::Tensor ret_all,
    torch::Tensor perm,
    torch::Tensor mb_offsets_t,
    torch::Tensor mb_sizes_t,
    std::vector<int64_t> mb_offsets,
    std::vector<int64_t> mb_sizes,
    // Optional teacher
    bool use_teacher, bool has_tw,
    c10::optional<torch::Tensor> tlp_all,
    c10::optional<torch::Tensor> tmask_all,
    c10::optional<torch::Tensor> tw_all,
    // Optional anchor
    bool use_anchor,
    c10::optional<torch::Tensor> alp_all,
    c10::optional<torch::Tensor> aw_all,
    // Optional SIL
    bool use_sil, int64_t SM_cap64,
    c10::optional<torch::Tensor> sobs_all,
    c10::optional<torch::Tensor> sact_all,
    c10::optional<torch::Tensor> sret_all,
    c10::optional<torch::Tensor> smask_buf,
    c10::optional<torch::Tensor> sis_all,
    // Optional Demo
    bool use_demo, int64_t DM_cap64,
    c10::optional<torch::Tensor> dobs_all,
    c10::optional<torch::Tensor> dact_all,
    c10::optional<torch::Tensor> dmask_buf,
    c10::optional<torch::Tensor> dis_all,
    // Epoch-level shuffled buffers
    torch::Tensor ep_obs_pad, torch::Tensor ep_ctx,
    torch::Tensor ep_act, torch::Tensor ep_old_lp, torch::Tensor ep_adv, torch::Tensor ep_ret,
    c10::optional<torch::Tensor> ep_tlp, c10::optional<torch::Tensor> ep_tmask, c10::optional<torch::Tensor> ep_tw,
    c10::optional<torch::Tensor> ep_alp, c10::optional<torch::Tensor> ep_aw,
    torch::Tensor ep_mb_meta, torch::Tensor ep_head_used,
    // Static aux minibatch workspace buffers
    torch::Tensor mb_obs_pad, torch::Tensor mb_ctx,
    c10::optional<torch::Tensor> mb_sact, c10::optional<torch::Tensor> mb_sret, c10::optional<torch::Tensor> mb_smask,
    c10::optional<torch::Tensor> mb_dact, c10::optional<torch::Tensor> mb_dmask,
    torch::Tensor H1_pi, torch::Tensor H1_v, torch::Tensor H2_pi, torch::Tensor H2_v,
    torch::Tensor d_logits_compact, torch::Tensor d_v_all,
    torch::Tensor d_H2_pi, torch::Tensor d_H2_v, torch::Tensor d_H1_pi, torch::Tensor d_H1_v,
    // Split-K partial buffers
    torch::Tensor gW_pi2_sp, torch::Tensor gb_pi2_sp,
    torch::Tensor gW_v2_sp,  torch::Tensor gb_v2_sp,
    torch::Tensor gW_pi0_sp, torch::Tensor gb_pi0_sp,
    torch::Tensor gW_v0_sp,  torch::Tensor gb_v0_sp,
    torch::Tensor gW3_sp,    torch::Tensor gb3_sp,
    // Final grad buffers
    torch::Tensor g_W_pi0, torch::Tensor g_b_pi0,
    torch::Tensor g_W_pi2, torch::Tensor g_b_pi2,
    torch::Tensor g_W_h0, c10::optional<torch::Tensor> g_W_h1, c10::optional<torch::Tensor> g_W_h2,
    torch::Tensor g_b_heads,
    torch::Tensor g_W_v0, torch::Tensor g_b_v0,
    torch::Tensor g_W_v2, torch::Tensor g_b_v2,
    torch::Tensor g_W_v4, torch::Tensor g_b_v4,
    torch::Tensor d_hparams, torch::Tensor d_scalars, torch::Tensor d_doubles, torch::Tensor d_ints, torch::Tensor ep_buf,
    // Model weights
    torch::Tensor W_pi0, torch::Tensor b_pi0,
    torch::Tensor W_pi2, torch::Tensor b_pi2,
    torch::Tensor W_h0,  torch::Tensor b_h0,
    c10::optional<torch::Tensor> W_h1, c10::optional<torch::Tensor> b_h1,
    c10::optional<torch::Tensor> W_h2, c10::optional<torch::Tensor> b_h2,
    torch::Tensor W_v0,  torch::Tensor b_v0,
    torch::Tensor W_v2,  torch::Tensor b_v2,
    torch::Tensor W_v4,  torch::Tensor b_v4,
    // Adam table
    std::vector<torch::Tensor> opt_params,
    std::vector<torch::Tensor> opt_grads,
    std::vector<torch::Tensor> opt_exp_avg,
    std::vector<torch::Tensor> opt_exp_avg_sq,
    std::vector<torch::Tensor> opt_steps,
    std::vector<int64_t> opt_roles,
    std::vector<double> opt_lrs,
    std::vector<double> opt_beta1s,
    std::vector<double> opt_beta2s,
    std::vector<double> opt_epss,
    std::vector<double> opt_wds,
    // Dimensions
    int64_t epochs_run64,
    int64_t n_obs64, int64_t h1_64, int64_t h2_64, int64_t n_act64, int64_t n_heads64,
    bool is_ball_type, bool value_only, bool do_step, bool use_tf32,
    int64_t n_total64
) {
    TORCH_CHECK(fn_epoch_shuffle != nullptr, "CUDA cubins not loaded");
    TORCH_CHECK(opt_params.size() <= 20, "Too many Adam parameter tensors");
    cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();

    AdamParamTable adam_table{};
    adam_table.count = (int32_t)opt_params.size();
    int64_t max_numel = 1;
    for (int i = 0; i < adam_table.count; ++i) {
        ParamDesc& pd = adam_table.items[i];
        pd.param = opt_params[i].data_ptr<float>();
        pd.grad = opt_grads[i].data_ptr<float>();
        pd.exp_avg = opt_exp_avg[i].data_ptr<float>();
        pd.exp_avg_sq = opt_exp_avg_sq[i].data_ptr<float>();
        pd.step_ptr = opt_steps[i].data_ptr<float>();
        pd.numel = opt_params[i].numel();
        if (pd.numel > max_numel) max_numel = pd.numel;
        pd.role = (int32_t)opt_roles[i];
        pd.lr = (float)opt_lrs[i];
        pd.beta1 = (float)opt_beta1s[i];
        pd.beta2 = (float)opt_beta2s[i];
        pd.eps = (float)opt_epss[i];
        pd.weight_decay = (float)opt_wds[i];
    }

    int32_t n = (int32_t)obs_all.size(0);
    int32_t n_obs = (int32_t)n_obs64;
    int32_t n_obs_pad = pad32(n_obs);
    int32_t h1 = (int32_t)h1_64;
    int32_t h1_pad = pad32(h1);
    int32_t h2 = (int32_t)h2_64;
    int32_t h2_pad = pad32(h2);
    int32_t n_act = (int32_t)n_act64;
    int32_t n_heads = (int32_t)n_heads64;
    int32_t total_out = n_heads * n_act;
    int32_t is_bt = is_ball_type ? 1 : 0;
    int32_t val_only = value_only ? 1 : 0;
    int32_t step_flag = do_step ? 1 : 0;
    int32_t use_t = (use_teacher && !value_only) ? 1 : 0;
    int32_t has_tw_i = (use_t && has_tw) ? 1 : 0;
    int32_t use_a = (use_anchor && !value_only) ? 1 : 0;
    int32_t use_s = (use_sil && !value_only) ? 1 : 0;
    int32_t use_d = (use_demo && !value_only) ? 1 : 0;
    int32_t SM = use_s ? (int32_t)SM_cap64 : 0;
    int32_t DM = use_d ? (int32_t)DM_cap64 : 0;
    bool has_aux = (SM > 0 || DM > 0);

    void* p_obs_all = obs_all.data_ptr();
    void* p_act_all = act_all.data_ptr();
    void* p_old_lp_all = old_lp_all.data_ptr();
    void* p_adv_all = adv_all.data_ptr();
    void* p_ret_all = ret_all.data_ptr();
    int32_t* perm_base = perm.data_ptr<int32_t>();
    void* p_mb_offsets_t = mb_offsets_t.data_ptr();
    void* p_mb_sizes_t = mb_sizes_t.data_ptr();

    void* p_tlp_all = ptr_or_null(tlp_all);
    void* p_tmask_all = ptr_or_null(tmask_all);
    void* p_tw_all = ptr_or_null(tw_all);
    void* p_alp_all = ptr_or_null(alp_all);
    void* p_aw_all = ptr_or_null(aw_all);

    void* p_sobs_all = ptr_or_null(sobs_all);
    void* p_sact_all = ptr_or_null(sact_all);
    void* p_sret_all = ptr_or_null(sret_all);
    void* p_smask_buf = ptr_or_null(smask_buf);

    void* p_dobs_all = ptr_or_null(dobs_all);
    void* p_dact_all = ptr_or_null(dact_all);
    void* p_dmask_buf = ptr_or_null(dmask_buf);

    float* ep_obs_base = ep_obs_pad.data_ptr<float>();
    uint8_t* ep_ctx_base = ep_ctx.data_ptr<uint8_t>();
    int32_t* ep_act_base = ep_act.data_ptr<int32_t>();
    float* ep_old_lp_base = ep_old_lp.data_ptr<float>();
    float* ep_adv_base = ep_adv.data_ptr<float>();
    float* ep_ret_base = ep_ret.data_ptr<float>();
    float* ep_tlp_base = (use_t && ep_tlp.has_value()) ? ep_tlp->data_ptr<float>() : nullptr;
    uint8_t* ep_tmask_base = (use_t && ep_tmask.has_value()) ? ep_tmask->data_ptr<uint8_t>() : nullptr;
    float* ep_tw_base = (has_tw_i && ep_tw.has_value()) ? ep_tw->data_ptr<float>() : nullptr;
    float* ep_alp_base = (use_a && ep_alp.has_value()) ? ep_alp->data_ptr<float>() : nullptr;
    float* ep_aw_base = (use_a && ep_aw.has_value()) ? ep_aw->data_ptr<float>() : nullptr;

    void* p_ep_obs_pad = ep_obs_base;
    void* p_ep_ctx = ep_ctx_base;
    void* p_ep_act = ep_act_base;
    void* p_ep_old_lp = ep_old_lp_base;
    void* p_ep_adv = ep_adv_base;
    void* p_ep_ret = ep_ret_base;
    void* p_ep_tlp = ep_tlp_base;
    void* p_ep_tmask = ep_tmask_base;
    void* p_ep_tw = ep_tw_base;
    void* p_ep_alp = ep_alp_base;
    void* p_ep_aw = ep_aw_base;
    void* p_ep_mb_meta = ep_mb_meta.data_ptr();
    void* p_ep_head_used = ep_head_used.data_ptr();

    void* p_mb_obs_pad = mb_obs_pad.data_ptr();
    void* p_mb_ctx = mb_ctx.data_ptr();
    void* p_mb_sact = ptr_or_null(mb_sact);
    void* p_mb_sret = ptr_or_null(mb_sret);
    void* p_mb_smask = ptr_or_null(mb_smask);
    void* p_mb_dact = ptr_or_null(mb_dact);
    void* p_mb_dmask = ptr_or_null(mb_dmask);

    void* p_H1_pi = H1_pi.data_ptr();
    void* p_H1_v = H1_v.data_ptr();
    void* p_H2_pi = H2_pi.data_ptr();
    void* p_H2_v = H2_v.data_ptr();
    void* p_d_logits_compact = d_logits_compact.data_ptr();
    void* p_d_v_all = d_v_all.data_ptr();
    void* p_d_H2_pi = d_H2_pi.data_ptr();
    void* p_d_H2_v = d_H2_v.data_ptr();
    void* p_d_H1_pi = d_H1_pi.data_ptr();
    void* p_d_H1_v = d_H1_v.data_ptr();

    void* p_gW_pi2_sp = gW_pi2_sp.data_ptr(); void* p_gb_pi2_sp = gb_pi2_sp.data_ptr();
    void* p_gW_v2_sp = gW_v2_sp.data_ptr();   void* p_gb_v2_sp = gb_v2_sp.data_ptr();
    void* p_gW_pi0_sp = gW_pi0_sp.data_ptr(); void* p_gb_pi0_sp = gb_pi0_sp.data_ptr();
    void* p_gW_v0_sp = gW_v0_sp.data_ptr();   void* p_gb_v0_sp = gb_v0_sp.data_ptr();
    void* p_gW3_sp = gW3_sp.data_ptr();
    void* p_gb3_sp = gb3_sp.data_ptr();

    void* p_g_W_pi0 = g_W_pi0.data_ptr();
    void* p_g_b_pi0 = g_b_pi0.data_ptr();
    void* p_g_W_pi2 = g_W_pi2.data_ptr();
    void* p_g_b_pi2 = g_b_pi2.data_ptr();
    void* p_g_W_h0 = g_W_h0.data_ptr();
    void* p_g_W_h1 = ptr_or_null(g_W_h1);
    void* p_g_W_h2 = ptr_or_null(g_W_h2);
    void* p_g_b_heads = g_b_heads.data_ptr();
    void* p_g_W_v0 = g_W_v0.data_ptr();
    void* p_g_b_v0 = g_b_v0.data_ptr();
    void* p_g_W_v2 = g_W_v2.data_ptr();
    void* p_g_b_v2 = g_b_v2.data_ptr();
    void* p_g_W_v4 = g_W_v4.data_ptr();
    void* p_g_b_v4 = g_b_v4.data_ptr();

    void* p_d_hparams = d_hparams.data_ptr();
    void* p_d_scalars = d_scalars.data_ptr();
    void* p_d_doubles = d_doubles.data_ptr();
    void* p_d_ints = d_ints.data_ptr();
    float* ep_buf_base = ep_buf.data_ptr<float>();

    void* p_W_pi0 = W_pi0.data_ptr(); void* p_b_pi0 = b_pi0.data_ptr();
    void* p_W_pi2 = W_pi2.data_ptr(); void* p_b_pi2 = b_pi2.data_ptr();
    void* p_W_h0 = W_h0.data_ptr();   void* p_b_h0 = b_h0.data_ptr();
    void* p_W_h1 = ptr_or_null(W_h1); void* p_b_h1 = ptr_or_null(b_h1);
    void* p_W_h2 = ptr_or_null(W_h2); void* p_b_h2 = ptr_or_null(b_h2);
    void* p_W_v0 = W_v0.data_ptr();   void* p_b_v0 = b_v0.data_ptr();
    void* p_W_v2 = W_v2.data_ptr();   void* p_b_v2 = b_v2.data_ptr();
    void* p_W_v4 = W_v4.data_ptr();   void* p_b_v4 = b_v4.data_ptr();

    CUfunction fn_fwd_lin = use_tf32 ? fn_fwd_linear_tanh_tf32 : fn_fwd_linear_tanh_fp32;
    CUfunction fn_bwd_fc2 = use_tf32 ? fn_bwd_fc2_dX_tf32 : fn_bwd_fc2_dX_fp32;
    CUfunction fn_bwd_dW = use_tf32 ? fn_bwd_dW1_dW2_tf32 : fn_bwd_dW1_dW2_fp32;

    int32_t epochs_run = (int32_t)epochs_run64;
    int32_t n_mb = (int32_t)mb_sizes.size();
    int32_t apply_tanh = 1;
    int32_t* sis_base = (use_s && sis_all.has_value()) ? sis_all->data_ptr<int32_t>() : nullptr;
    int32_t* dis_base = (use_d && dis_all.has_value()) ? dis_all->data_ptr<int32_t>() : nullptr;

    for (int32_t ep_idx = 0; ep_idx < epochs_run; ++ep_idx) {
    void* p_perm = (void*)(perm_base + (int64_t)ep_idx * n);
    void* p_ep_buf = (void*)(ep_buf_base + (int64_t)ep_idx * n_mb * 16);
    int32_t reset_abort = (ep_idx == 0) ? 1 : 0;

    // Epoch Shuffle
    {
        int32_t gx = std::min(512, std::max(1, n));
        void* args[] = {
            &p_obs_all, &p_act_all, &p_old_lp_all, &p_adv_all, &p_ret_all, &p_perm,
            &n, &n_obs, &n_obs_pad, &is_bt,
            &use_t, &has_tw_i, &n_act, &p_tlp_all, &p_tmask_all, &p_tw_all,
            &use_a, &p_alp_all, &p_aw_all,
            &p_ep_obs_pad, &p_ep_ctx, &p_ep_act, &p_ep_old_lp, &p_ep_adv, &p_ep_ret,
            &p_ep_tlp, &p_ep_tmask, &p_ep_tw, &p_ep_alp, &p_ep_aw,
            &reset_abort, &p_d_ints
        };
        CU_CHECK(cuLaunchKernel(fn_epoch_shuffle, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    // Epoch-parallel per-minibatch stats (adv mean/std, t_cnt, a_cnt, head_used)
    {
        void* args[] = {
            &p_ep_adv, &p_ep_ctx, &p_ep_tmask, &p_ep_aw,
            &p_mb_offsets_t, &p_mb_sizes_t,
            &use_t, &use_a, &val_only,
            &p_ep_mb_meta, &p_ep_head_used
        };
        CU_CHECK(cuLaunchKernel(fn_epoch_mb_stats, n_mb, 1, 1, 256, 1, 1, 0, st, args, nullptr));
    }

    for (int32_t mb = 0; mb < n_mb; ++mb) {
        int32_t mb_off = (int32_t)mb_offsets[mb];
        int32_t M = (int32_t)mb_sizes[mb];
        int32_t M_pi = M + SM + DM;
        int32_t M_v = M + SM;
        float ascale = (float)((double)n_total64 / (double)M);
        void* p_si_ptr = sis_base ? (void*)(sis_base + ((int64_t)ep_idx * n_mb + mb) * SM) : nullptr;
        void* p_di_ptr = dis_base ? (void*)(dis_base + ((int64_t)ep_idx * n_mb + mb) * DM) : nullptr;

        // Prep mb (zeros scalars, copies meta, and copies aux if SM+DM>0)
        {
            int32_t gx = has_aux ? std::min(128, std::max(1, M_pi)) : 1;
            int32_t bx = has_aux ? 256 : 32;
            void* args[] = {
                &mb, &mb_off, &M, &SM, &DM, &n_obs, &n_obs_pad, &is_bt, &val_only,
                &p_ep_obs_pad, &p_ep_ctx, &p_ep_mb_meta, &p_ep_head_used,
                &p_sobs_all, &p_sact_all, &p_sret_all, &p_smask_buf, &p_si_ptr,
                &p_dobs_all, &p_dact_all, &p_dmask_buf, &p_di_ptr,
                &p_mb_obs_pad, &p_mb_ctx,
                &p_mb_sact, &p_mb_sret, &p_mb_smask, &p_mb_dact, &p_mb_dmask,
                &p_g_b_heads, &p_g_b_v4, &total_out,
                &p_d_scalars, &p_d_doubles, &p_d_ints
            };
            CU_CHECK(cuLaunchKernel(fn_prep_mb, gx, 1, 1, bx, 1, 1, 0, st, args, nullptr));
        }

        void* p_X_pi = has_aux ? p_mb_obs_pad : (void*)(ep_obs_base + (int64_t)mb_off * n_obs_pad);
        void* p_X_v = p_X_pi;
        void* p_ctx_use = has_aux ? p_mb_ctx : (void*)(ep_ctx_base + mb_off);
        void* p_act_use = (void*)(ep_act_base + mb_off);
        void* p_olp_use = (void*)(ep_old_lp_base + mb_off);
        void* p_adv_use = (void*)(ep_adv_base + mb_off);
        void* p_ret_use = (void*)(ep_ret_base + mb_off);
        void* p_tlp_use = ep_tlp_base ? (void*)(ep_tlp_base + (int64_t)mb_off * n_act) : nullptr;
        void* p_tm_use = ep_tmask_base ? (void*)(ep_tmask_base + mb_off) : nullptr;
        void* p_tw_use = ep_tw_base ? (void*)(ep_tw_base + mb_off) : nullptr;
        void* p_alp_use = ep_alp_base ? (void*)(ep_alp_base + (int64_t)mb_off * n_act) : nullptr;
        void* p_aw_use = ep_aw_base ? (void*)(ep_aw_base + mb_off) : nullptr;

        // 2. FC1 Forward (32x64 tiles)
        {
            void* args[] = {&p_X_pi, &p_W_pi0, &p_b_pi0, &p_H1_pi, &M_pi,
                            &p_X_v, &p_W_v0, &p_b_v0, &p_H1_v, &M_v,
                            &h1, &h1_pad, &n_obs, &n_obs_pad, &apply_tanh};
            CU_CHECK(cuLaunchKernel(fn_fwd_lin, cdiv(M_pi, 32), cdiv(h1_pad, 64), 2, 128, 1, 1, 0, st, args, nullptr));
        }

        // 3. FC2 Forward (32x64 tiles)
        {
            void* args[] = {&p_H1_pi, &p_W_pi2, &p_b_pi2, &p_H2_pi, &M_pi,
                            &p_H1_v, &p_W_v2, &p_b_v2, &p_H2_v, &M_v,
                            &h2, &h2_pad, &h1, &h1_pad, &apply_tanh};
            CU_CHECK(cuLaunchKernel(fn_fwd_lin, cdiv(M_pi, 32), cdiv(h2_pad, 64), 2, 128, 1, 1, 0, st, args, nullptr));
        }

        // 4. Fused Layer 3 Forward + Loss + Compact d_logits
        {
            int32_t gx = std::min(256, std::max(1, cdiv(M_pi, 8)));
            void* args[] = {
                &p_H2_pi, &p_H2_v,
                &p_W_h0, &p_W_h1, &p_W_h2, &p_b_h0, &p_b_h1, &p_b_h2,
                &p_W_v4, &p_b_v4,
                &p_ctx_use, &p_act_use, &p_olp_use, &p_adv_use, &p_ret_use,
                &p_tlp_use, &p_tm_use, &p_tw_use,
                &p_alp_use, &p_aw_use,
                &p_mb_sact, &p_mb_sret, &p_mb_smask,
                &p_mb_dact, &p_mb_dmask,
                &M, &SM, &DM,
                &h2, &h2_pad, &n_act, &n_heads, &ascale,
                &use_t, &has_tw_i, &use_a, &use_s, &use_d, &val_only,
                &p_d_hparams, &p_d_scalars, &p_d_logits_compact, &p_d_v_all,
                &p_g_b_heads, &p_g_b_v4, &p_d_scalars
            };
            CU_CHECK(cuLaunchKernel(fn_fwd_heads_and_loss, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 5a. Layer 3 Backward dX
        {
            int32_t h2_v4 = h2_pad >> 2;
            int32_t gx = std::min(256, std::max(1, cdiv(M_pi * h2_v4, 256)));
            void* args[] = {
                &p_d_logits_compact, &p_d_v_all,
                &p_W_h0, &p_W_h1, &p_W_h2, &p_W_v4,
                &p_H2_pi, &p_H2_v, &p_ctx_use,
                &p_d_H2_pi, &p_d_H2_v,
                &M_pi, &M_v, &h2, &h2_pad, &n_act, &n_heads, &val_only
            };
            CU_CHECK(cuLaunchKernel(fn_bwd_fc3_dX, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 5b. Layer 3 Backward dW3 Split-K=8 + gb3_split
        {
            int32_t gx = cdiv(h2, 32);
            void* args[] = {
                &p_d_logits_compact, &p_d_v_all, &p_H2_pi, &p_H2_v, &p_ctx_use,
                &p_gW3_sp, &p_gb3_sp,
                &M_pi, &M_v, &h2, &h2_pad, &n_act, &n_heads, &val_only,
                &p_d_ints
            };
            CU_CHECK(cuLaunchKernel(fn_bwd_fc3_dW3_splitk, gx, 1, kSplitKFc3, 128, 1, 1, 0, st, args, nullptr));
        }

        // 6. Layer 2 Backward dX (32x64 tiles)
        {
            void* args[] = {
                &p_d_H2_pi, &p_W_pi2, &p_H1_pi, &p_d_H1_pi, &M_pi,
                &p_d_H2_v, &p_W_v2, &p_H1_v, &p_d_H1_v, &M_v,
                &h1, &h1_pad, &h2, &h2_pad, &val_only
            };
            CU_CHECK(cuLaunchKernel(fn_bwd_fc2, cdiv(M_pi, 32), cdiv(h1_pad, 64), 2, 128, 1, 1, 0, st, args, nullptr));
        }

        // 7a. Layer 1 & 2 Backward dW Split-K=4
        {
            int32_t max_m = std::max(h1, h2);
            int32_t max_n = std::max(n_obs, h1);
            void* args[] = {
                &p_d_H2_pi, &p_H1_pi, &p_gW_pi2_sp, &p_gb_pi2_sp,
                &p_d_H2_v,  &p_H1_v,  &p_gW_v2_sp,  &p_gb_v2_sp,
                &p_d_H1_pi, &p_X_pi,  &p_gW_pi0_sp, &p_gb_pi0_sp,
                &p_d_H1_v,  &p_X_v,   &p_gW_v0_sp,  &p_gb_v0_sp,
                &M_pi, &M_v, &n_obs, &n_obs_pad, &h1, &h1_pad, &h2, &h2_pad, &val_only
            };
            CU_CHECK(cuLaunchKernel(fn_bwd_dW, cdiv(max_m, 64), cdiv(max_n, 64), 4 * kSplitKGemm, 128, 1, 1, 0, st, args, nullptr));
        }

        // 7b. Reduce Split-K + Compute exact global grad_sq_norm
        {
            int32_t max_w = std::max(h1 * n_obs, h2 * h1);
            int32_t gx = std::min(256, std::max(1, cdiv(max_w, 256)));
            void* args[] = {
                &p_gW_pi2_sp, &p_g_W_pi2, &p_gb_pi2_sp, &p_g_b_pi2,
                &p_gW_v2_sp,  &p_g_W_v2,  &p_gb_v2_sp,  &p_g_b_v2,
                &p_gW_pi0_sp, &p_g_W_pi0, &p_gb_pi0_sp, &p_g_b_pi0,
                &p_gW_v0_sp,  &p_g_W_v0,  &p_gb_v0_sp,  &p_g_b_v0,
                &p_gW3_sp, &p_gb3_sp,
                &p_g_W_h0, &p_g_W_h1, &p_g_W_h2, &p_g_b_heads,
                &p_g_W_v4, &p_g_b_v4,
                &n_obs, &h1, &h2, &n_act, &n_heads, &val_only,
                &p_d_ints, &p_d_doubles
            };
            CU_CHECK(cuLaunchKernel(fn_reduce_splitk_and_norm, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 8. Vectorized Adam Clip + Step
        {
            int32_t gx = std::min(256, std::max(1, cdiv((int32_t)max_numel, 1024)));
            void* args[] = {
                &adam_table, &max_numel, &M, &val_only, &step_flag,
                &p_d_hparams, &p_d_scalars, &p_d_doubles, &p_d_ints
            };
            CU_CHECK(cuLaunchKernel(fn_adam_clip_step, gx, 1, 1, 256, 1, 1, 0, st, args, nullptr));
        }

        // 9. Increment step tensors + record normalized metrics in ep_buf[mb]
        {
            void* args[] = {
                &adam_table, &mb, &M, &val_only,
                &p_d_hparams, &p_d_scalars, &p_d_ints, &p_ep_buf
            };
            CU_CHECK(cuLaunchKernel(fn_adam_step_inc, 1, 1, 1, 32, 1, 1, 0, st, args, nullptr));
        }
    }
    } // end epochs_run loop
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("load_cubins", &load_cubins, "Load compiled sm_89 TF32 and FP32 CUBIN modules");
    m.def("fused_forward", &fused_forward, "Fused forward pass for ActorCritic");
    m.def("fused_ppo_epoch", &fused_ppo_epoch, "Fused PPO + Adam epoch execution");
}
