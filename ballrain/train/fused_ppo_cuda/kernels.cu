// Custom fused sm_89 CUDA kernels for Ballrain ActorCritic MLP + PPO + Adam.
// Compiled via NVRTC 13.0 for --gpu-architecture=sm_89 (TF32 Tensor Core + FP32 variants).

typedef unsigned char uint8_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#ifndef USE_TF32
#define USE_TF32 1
#endif

#define SPLIT_K_GEMM 4
#define SPLIT_K_FC3  8

__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint8_t compute_ctx(float c1, float c2, float c3) {
    float best = c1;
    uint8_t idx = 0;
    if (c2 > best) { best = c2; idx = 1; }
    if (c3 > best) { best = c3; idx = 2; }
    return (best > 0.0f) ? idx : 0;
}

__device__ __forceinline__ void cp_async16_zfill(void* smem_ptr, const void* gmem_ptr, bool pred, const void* safe_fallback) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const void* src = pred ? gmem_ptr : safe_fallback;
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(src), "r"(sz));
}

#define KERNEL_NAME(base) KERNEL_NAME_PASTE(base, USE_TF32)
#define KERNEL_NAME_PASTE(base, tf32) KERNEL_NAME_PASTE2(base, tf32)
#define KERNEL_NAME_PASTE2(base, tf32) base##_tf32_##tf32

#if USE_TF32

// Per-epoch arrays:
// ep_mb_meta: float[n_mb * 4] -> [0]=adv_mean, [1]=adv_inv_std, [2]=t_cnt, [3]=a_cnt
// ep_head_used: int32[n_mb * 4] -> [0..2]=head_used[0..2], [3]=unused
// d_ints: int32[8] -> [0..2]=cur_mb_head_used, [3]=abort_flag
// d_scalars: float[32] -> [0..15]=cur_mb_stats

// ---------------------------------------------------------------------------
// Epoch Kernel 1: Shuffle batch rows ONCE per epoch into contiguous padded buffers
// ---------------------------------------------------------------------------
extern "C" __global__ void k_epoch_shuffle(
    const float* __restrict__ obs_all,
    const int64_t* __restrict__ act_all,
    const float* __restrict__ old_lp_all,
    const float* __restrict__ adv_all,
    const float* __restrict__ ret_all,
    const int32_t* __restrict__ perm,
    int32_t n,
    int32_t n_obs,
    int32_t n_obs_pad,
    int32_t is_ball_type,
    int32_t use_teacher,
    int32_t has_tw,
    int32_t n_act,
    const float* __restrict__ tlp_all,
    const uint8_t* __restrict__ tmask_all,
    const float* __restrict__ tw_all,
    int32_t use_anchor,
    const float* __restrict__ alp_all,
    const float* __restrict__ aw_all,
    float* __restrict__ ep_obs_pad,
    uint8_t* __restrict__ ep_ctx,
    int32_t* __restrict__ ep_act,
    float* __restrict__ ep_old_lp,
    float* __restrict__ ep_adv,
    float* __restrict__ ep_ret,
    float* __restrict__ ep_tlp,
    uint8_t* __restrict__ ep_tmask,
    float* __restrict__ ep_tw,
    float* __restrict__ ep_alp,
    float* __restrict__ ep_aw,
    int32_t reset_abort,
    int32_t* __restrict__ d_ints
) {
    if (reset_abort) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            d_ints[3] = 0; // reset abort_flag at start of update
            d_ints[4] = 0; // reset param_nonfinite_flag at start of update
        }
    } else if (d_ints[3] != 0) {
        return;
    }

    for (int32_t r = blockIdx.x; r < n; r += gridDim.x) {
        int64_t src_row = (int64_t)perm[r];
        const float* src_obs = obs_all + src_row * (int64_t)n_obs;
        float* dst_obs = ep_obs_pad + (int64_t)r * (int64_t)n_obs_pad;
        for (int32_t c = threadIdx.x; c < n_obs_pad; c += blockDim.x) {
            dst_obs[c] = (c < n_obs) ? src_obs[c] : 0.0f;
        }
        if (threadIdx.x == 0) {
            uint8_t ctx = 0;
            if (is_ball_type && n_obs >= 4) {
                ctx = compute_ctx(src_obs[1], src_obs[2], src_obs[3]);
            }
            ep_ctx[r] = ctx;
            ep_act[r] = (int32_t)act_all[src_row];
            ep_old_lp[r] = old_lp_all[src_row];
            ep_adv[r] = adv_all[src_row];
            ep_ret[r] = ret_all[src_row];
            if (use_teacher) {
                uint8_t tm = tmask_all[src_row];
                ep_tmask[r] = tm;
                if (has_tw) ep_tw[r] = tm ? tw_all[src_row] : 0.0f;
            }
            if (use_anchor) {
                ep_aw[r] = aw_all[src_row];
            }
        }
        if (use_teacher) {
            const float* src_t = tlp_all + src_row * (int64_t)n_act;
            float* dst_t = ep_tlp + (int64_t)r * (int64_t)n_act;
            uint8_t tm = tmask_all[src_row];
            for (int32_t a = threadIdx.x; a < n_act; a += blockDim.x) {
                dst_t[a] = tm ? src_t[a] : 0.0f;
            }
        }
        if (use_anchor) {
            const float* src_a = alp_all + src_row * (int64_t)n_act;
            float* dst_a = ep_alp + (int64_t)r * (int64_t)n_act;
            uint8_t am = (aw_all[src_row] > 0.0f) ? 1 : 0;
            for (int32_t a = threadIdx.x; a < n_act; a += blockDim.x) {
                dst_a[a] = am ? src_a[a] : 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Epoch Kernel 2: Compute adv mean/std, t_cnt, a_cnt, head_used for ALL mbs in parallel
// Grid = (n_mb, 1, 1), block = 256 threads
// ---------------------------------------------------------------------------
extern "C" __global__ void k_epoch_mb_stats(
    const float* __restrict__ ep_adv,
    const uint8_t* __restrict__ ep_ctx,
    const uint8_t* __restrict__ ep_tmask,
    const float* __restrict__ ep_aw,
    const int32_t* __restrict__ mb_offsets,
    const int32_t* __restrict__ mb_sizes,
    int32_t use_teacher,
    int32_t use_anchor,
    int32_t value_only,
    float* __restrict__ ep_mb_meta,     // [n_mb * 4]
    int32_t* __restrict__ ep_head_used  // [n_mb * 4]
) {
    int mb = blockIdx.x;
    int32_t off = mb_offsets[mb];
    int32_t M = mb_sizes[mb];

    __shared__ double s_sum[8];
    __shared__ double s_mean;
    __shared__ int32_t s_cnt[8];
    __shared__ int32_t s_hu[3];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    if (tid < 3) s_hu[tid] = 0;
    __syncthreads();

    double local_sum = 0.0;
    int32_t local_t = 0;
    int32_t local_a = 0;
    int32_t hmask = 0;

    for (int32_t i = tid; i < M; i += blockDim.x) {
        int32_t idx = off + i;
        local_sum += (double)ep_adv[idx];
        if (use_teacher && ep_tmask[idx]) local_t += 1;
        if (use_anchor && ep_aw[idx] > 0.0f) local_a += 1;
        if (!value_only) {
            hmask |= (1 << (int)ep_ctx[idx]);
        }
    }
    for (int off_w = 16; off_w > 0; off_w >>= 1) {
        hmask |= __shfl_xor_sync(0xffffffffu, hmask, off_w);
    }
    if (lane == 0 && !value_only) {
        if (hmask & 1) atomicOr(&s_hu[0], 1);
        if (hmask & 2) atomicOr(&s_hu[1], 1);
        if (hmask & 4) atomicOr(&s_hu[2], 1);
    }

    local_sum = warp_reduce_sum_f64(local_sum);
    if (lane == 0) s_sum[wid] = local_sum;
    __syncthreads();

    if (wid == 0) {
        double bsum = (lane < 8) ? s_sum[lane] : 0.0;
        bsum = warp_reduce_sum_f64(bsum);
        if (lane == 0) {
            s_mean = (M > 0) ? (bsum / (double)M) : 0.0;
            ep_mb_meta[mb * 4 + 0] = (float)s_mean;
        }
    }
    __syncthreads();

    double mean = s_mean;
    double local_sq = 0.0;
    for (int32_t i = tid; i < M; i += blockDim.x) {
        double d = (double)ep_adv[off + i] - mean;
        local_sq += d * d;
    }
    local_sq = warp_reduce_sum_f64(local_sq);
    if (lane == 0) s_sum[wid] = local_sq;
    __syncthreads();

    if (wid == 0) {
        double bsq = (lane < 8) ? s_sum[lane] : 0.0;
        bsq = warp_reduce_sum_f64(bsq);
        if (lane == 0) {
            double var = (M > 1) ? (bsq / (double)(M - 1)) : 0.0;
            float std_val = (float)sqrt(var);
            ep_mb_meta[mb * 4 + 1] = 1.0f / (std_val + 1e-8f);
        }
        if (lane < 3) {
            ep_head_used[mb * 4 + lane] = s_hu[lane];
        }
    }

    if (use_teacher) {
        int32_t lt = local_t;
        for (int off_w = 16; off_w > 0; off_w >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, off_w);
        if (lane == 0) s_cnt[wid] = lt;
        __syncthreads();
        if (wid == 0) {
            int32_t bt = (lane < 8) ? s_cnt[lane] : 0;
            for (int off_w = 16; off_w > 0; off_w >>= 1) bt += __shfl_xor_sync(0xffffffffu, bt, off_w);
            if (lane == 0) ep_mb_meta[mb * 4 + 2] = (float)bt;
        }
        __syncthreads();
    } else if (tid == 0) {
        ep_mb_meta[mb * 4 + 2] = 0.0f;
    }

    if (use_anchor) {
        int32_t la = local_a;
        for (int off_w = 16; off_w > 0; off_w >>= 1) la += __shfl_xor_sync(0xffffffffu, la, off_w);
        if (lane == 0) s_cnt[wid] = la;
        __syncthreads();
        if (wid == 0) {
            int32_t ba = (lane < 8) ? s_cnt[lane] : 0;
            for (int off_w = 16; off_w > 0; off_w >>= 1) ba += __shfl_xor_sync(0xffffffffu, ba, off_w);
            if (lane == 0) ep_mb_meta[mb * 4 + 3] = (float)ba;
        }
    } else if (tid == 0) {
        ep_mb_meta[mb * 4 + 3] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Minibatch Prep: Zero mb scalars + (if SIL/Demo) copy PPO+Aux into mb_obs_pad & update head_used
// ---------------------------------------------------------------------------
extern "C" __global__ void k_prep_mb(
    int32_t mb,
    int32_t mb_off,
    int32_t M,
    int32_t SM,
    int32_t DM,
    int32_t n_obs,
    int32_t n_obs_pad,
    int32_t is_ball_type,
    int32_t value_only,
    const float* __restrict__ ep_obs_pad,
    const uint8_t* __restrict__ ep_ctx,
    const float* __restrict__ ep_mb_meta,
    const int32_t* __restrict__ ep_head_used,
    const float* __restrict__ sobs_all,
    const int64_t* __restrict__ sact_all,
    const float* __restrict__ sret_all,
    const uint8_t* __restrict__ smask_all,
    const int32_t* __restrict__ si_ptr,
    const float* __restrict__ dobs_all,
    const int64_t* __restrict__ dact_all,
    const uint8_t* __restrict__ dmask_all,
    const int32_t* __restrict__ di_ptr,
    float* __restrict__ mb_obs_pad,
    uint8_t* __restrict__ mb_ctx,
    int32_t* __restrict__ mb_sact,
    float* __restrict__ mb_sret,
    uint8_t* __restrict__ mb_smask,
    int32_t* __restrict__ mb_dact,
    uint8_t* __restrict__ mb_dmask,
    float* __restrict__ g_b_heads,
    float* __restrict__ g_b_v4,
    int32_t total_out,
    float* __restrict__ d_scalars,
    double* __restrict__ d_doubles,
    int32_t* __restrict__ d_ints
) {
    if (d_ints[3] != 0) return;

    if (blockIdx.x == 0) {
        if (threadIdx.x < 16) d_scalars[threadIdx.x] = 0.0f;
        if (threadIdx.x < 4) d_scalars[16 + threadIdx.x] = ep_mb_meta[mb * 4 + threadIdx.x];
        if (threadIdx.x < 4) d_doubles[threadIdx.x] = 0.0;
        if (threadIdx.x < 3) d_ints[threadIdx.x] = ep_head_used[mb * 4 + threadIdx.x];
        for (int i = threadIdx.x; i < total_out; i += blockDim.x) g_b_heads[i] = 0.0f;
        if (threadIdx.x == 0) g_b_v4[0] = 0.0f;
    }

    if (SM == 0 && DM == 0) return;

    // Copy PPO obs + ctx from ep_obs_pad[mb_off..] into mb_obs_pad[0..M), and Aux into [M..M+SM+DM)
    int32_t M_tot = M + SM + DM;
    for (int32_t r = blockIdx.x; r < M_tot; r += gridDim.x) {
        if (r < M) {
            const float* src = ep_obs_pad + (int64_t)(mb_off + r) * n_obs_pad;
            float* dst = mb_obs_pad + (int64_t)r * n_obs_pad;
            int32_t n4 = n_obs_pad >> 2;
            const float4* src4 = reinterpret_cast<const float4*>(src);
            float4* dst4 = reinterpret_cast<float4*>(dst);
            for (int32_t c4 = threadIdx.x; c4 < n4; c4 += blockDim.x) {
                dst4[c4] = src4[c4];
            }
            if (threadIdx.x == 0) mb_ctx[r] = ep_ctx[mb_off + r];
        } else {
            const float* src_obs;
            int64_t src_row;
            uint8_t active_mask;
            if (r < M + SM) {
                int32_t sr = r - M;
                src_row = (int64_t)si_ptr[sr];
                src_obs = sobs_all + src_row * n_obs;
                active_mask = smask_all[sr];
                if (threadIdx.x == 0) {
                    mb_sact[sr] = (int32_t)sact_all[src_row];
                    mb_sret[sr] = sret_all[src_row];
                    mb_smask[sr] = active_mask;
                }
            } else {
                int32_t dr = r - M - SM;
                src_row = (int64_t)di_ptr[dr];
                src_obs = dobs_all + src_row * n_obs;
                active_mask = dmask_all[dr];
                if (threadIdx.x == 0) {
                    mb_dact[dr] = (int32_t)dact_all[src_row];
                    mb_dmask[dr] = active_mask;
                }
            }
            float* dst = mb_obs_pad + (int64_t)r * n_obs_pad;
            for (int32_t c = threadIdx.x; c < n_obs_pad; c += blockDim.x) {
                dst[c] = (c < n_obs) ? src_obs[c] : 0.0f;
            }
            if (threadIdx.x == 0) {
                uint8_t ctx = (is_ball_type && n_obs >= 4) ? compute_ctx(src_obs[1], src_obs[2], src_obs[3]) : 0;
                mb_ctx[r] = ctx;
                if (!value_only && active_mask) {
                    atomicExch(&d_ints[ctx], 1);
                }
            }
        }
    }
}

#endif // USE_TF32

// ---------------------------------------------------------------------------
// Kernel 2/3: Double-Buffered cp.async 32x64x32 Tiled Linear + Tanh (2 streams)
// Higher SM occupancy (27 KB smem, 16 acc regs/thread, 256 CTAs for M=1024, N=256)
// ---------------------------------------------------------------------------
extern "C" __global__ void KERNEL_NAME(k_fwd_linear_tanh_2stream)(
    const float* __restrict__ A_pi,
    const float* __restrict__ W_pi,
    const float* __restrict__ b_pi,
    float* __restrict__ C_pi,
    int32_t M_pi,
    const float* __restrict__ A_v,
    const float* __restrict__ W_v,
    const float* __restrict__ b_v,
    float* __restrict__ C_v,
    int32_t M_v,
    int32_t N,
    int32_t N_pad,
    int32_t K,
    int32_t K_pad,
    int32_t apply_tanh
) {
    int32_t is_v = blockIdx.z;
    int32_t M = is_v ? M_v : M_pi;
    int32_t m_base = blockIdx.x * 32;
    int32_t n_base = blockIdx.y * 64;
    if (m_base >= M || n_base >= N_pad) return;

    const float* A = is_v ? A_v : A_pi;
    const float* W = is_v ? W_v : W_pi;
    const float* bias = is_v ? b_v : b_pi;
    float* C = is_v ? C_v : C_pi;

    __shared__ float sA[2][32][36];
    __shared__ float sB[2][64][36];

    int tid = threadIdx.x; // 0..127
    bool w_aligned = ((K & 3) == 0);
    int32_t k_tiles = K_pad >> 5;

#if USE_TF32
    int wid = tid >> 5;
    int lane = tid & 31;
    int warp_m = (wid >> 1) * 16;
    int warp_n = (wid & 1) * 32;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
#else
    int ty = tid >> 3; // 0..15 (2 rows/thread: ty and ty + 16)
    int tx = tid & 7;
    float acc[2][8];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;
#endif

    auto issue_tile_async = [&](int32_t kt, int stage) {
        int32_t k_base = kt << 5;
        #pragma unroll
        for (int t4 = tid; t4 < 256; t4 += 128) {
            int r_loc = t4 >> 3;         // 0..31
            int k_loc = (t4 & 7) << 2;   // 0,4,..,28
            int gm = m_base + r_loc;
            int gk = k_base + k_loc;
            cp_async16_zfill(&sA[stage][r_loc][k_loc], &A[(int64_t)gm * K_pad + gk], (gm < M && gk < K_pad), A);
        }
        if (w_aligned) {
            #pragma unroll
            for (int t4 = tid; t4 < 512; t4 += 128) {
                int r_loc = t4 >> 3;         // 0..63
                int k_loc = (t4 & 7) << 2;   // 0,4,..,28
                int gn = n_base + r_loc;
                int gk = k_base + k_loc;
                cp_async16_zfill(&sB[stage][r_loc][k_loc], &W[(int64_t)gn * K + gk], (gn < N && gk < K), W);
            }
        } else {
            #pragma unroll
            for (int t = tid; t < 64 * 32; t += 128) {
                int r_loc = t >> 5;
                int k_loc = t & 31;
                int gn = n_base + r_loc;
                int gk = k_base + k_loc;
                sB[stage][r_loc][k_loc] = (gn < N && gk < K) ? __ldg(&W[(int64_t)gn * K + gk]) : 0.0f;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (k_tiles > 0) {
        issue_tile_async(0, 0);
    }

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            issue_tile_async(kt + 1, stage ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

#if USE_TF32
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 8;
            int mr = warp_m + groupID;
            uint32_t a0 = f2tf32(sA[stage][mr][kk + tid_g]);
            uint32_t a1 = f2tf32(sA[stage][mr + 8][kk + tid_g]);
            uint32_t a2 = f2tf32(sA[stage][mr][kk + tid_g + 4]);
            uint32_t a3 = f2tf32(sA[stage][mr + 8][kk + tid_g + 4]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = warp_n + ni * 8 + groupID;
                uint32_t b0 = f2tf32(sB[stage][nr][kk + tid_g]);
                uint32_t b1 = f2tf32(sB[stage][nr][kk + tid_g + 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(acc[ni][0]), "=f"(acc[ni][1]), "=f"(acc[ni][2]), "=f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(acc[ni][0]), "f"(acc[ni][1]), "f"(acc[ni][2]), "f"(acc[ni][3])
                );
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0 = sA[stage][ty][k];
            float a1 = sA[stage][ty + 16][k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float bv = sB[stage][tx + j * 8][k];
                acc[0][j] = fmaf(a0, bv, acc[0][j]);
                acc[1][j] = fmaf(a1, bv, acc[1][j]);
            }
        }
#endif
        __syncthreads();
    }

#if USE_TF32
    int r0 = m_base + warp_m + groupID;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n_base + warp_n + ni * 8 + 2 * tid_g;
        int c1 = c0 + 1;
        float bv0 = (c0 < N) ? bias[c0] : 0.0f;
        float bv1 = (c1 < N) ? bias[c1] : 0.0f;
        if (r0 < M && c0 < N_pad) {
            float v = (c0 < N) ? (acc[ni][0] + bv0) : 0.0f;
            C[(int64_t)r0 * N_pad + c0] = (apply_tanh && c0 < N) ? tanhf(v) : v;
        }
        if (r0 < M && c1 < N_pad) {
            float v = (c1 < N) ? (acc[ni][1] + bv1) : 0.0f;
            C[(int64_t)r0 * N_pad + c1] = (apply_tanh && c1 < N) ? tanhf(v) : v;
        }
        if (r1 < M && c0 < N_pad) {
            float v = (c0 < N) ? (acc[ni][2] + bv0) : 0.0f;
            C[(int64_t)r1 * N_pad + c0] = (apply_tanh && c0 < N) ? tanhf(v) : v;
        }
        if (r1 < M && c1 < N_pad) {
            float v = (c1 < N) ? (acc[ni][3] + bv1) : 0.0f;
            C[(int64_t)r1 * N_pad + c1] = (apply_tanh && c1 < N) ? tanhf(v) : v;
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = m_base + ty + i * 16;
        if (r < M) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = n_base + tx + j * 8;
                if (c < N_pad) {
                    float v = (c < N) ? (acc[i][j] + bias[c]) : 0.0f;
                    C[(int64_t)r * N_pad + c] = (apply_tanh && c < N) ? tanhf(v) : v;
                }
            }
        }
    }
#endif
}

#if USE_TF32
// ---------------------------------------------------------------------------
// Kernel 4: Fused Layer 3 Forward + Loss + Compact d_logits_9 [M_pi, n_act] + d_v_all
// ---------------------------------------------------------------------------
extern "C" __global__ void k_fwd_heads_and_loss(
    const float* __restrict__ H2_pi,
    const float* __restrict__ H2_v,
    const float* __restrict__ W_h0,
    const float* __restrict__ W_h1,
    const float* __restrict__ W_h2,
    const float* __restrict__ b_h0,
    const float* __restrict__ b_h1,
    const float* __restrict__ b_h2,
    const float* __restrict__ W_v4,
    const float* __restrict__ b_v4,
    const uint8_t* __restrict__ mb_ctx,
    const int32_t* __restrict__ mb_act,
    const float* __restrict__ mb_old_lp,
    const float* __restrict__ mb_adv,
    const float* __restrict__ mb_ret,
    const float* __restrict__ mb_tlp,
    const uint8_t* __restrict__ mb_tmask,
    const float* __restrict__ mb_tw,
    const float* __restrict__ mb_alp,
    const float* __restrict__ mb_aw,
    const int32_t* __restrict__ mb_sact,
    const float* __restrict__ mb_sret,
    const uint8_t* __restrict__ mb_smask,
    const int32_t* __restrict__ mb_dact,
    const uint8_t* __restrict__ mb_dmask,
    int32_t M,
    int32_t SM,
    int32_t DM,
    int32_t h2,
    int32_t h2_pad,
    int32_t n_act,
    int32_t n_heads,
    float ascale,
    int32_t use_teacher,
    int32_t has_tw,
    int32_t use_anchor,
    int32_t use_sil,
    int32_t use_demo,
    int32_t value_only,
    const float* __restrict__ d_hparams,
    const float* __restrict__ d_scalars,
    float* __restrict__ d_logits_compact, // [M_pi, n_act]
    float* __restrict__ d_v_all,          // [M_v]
    float* __restrict__ g_b_heads,        // [total_out]
    float* __restrict__ g_b_v4,           // [1]
    float* __restrict__ d_scalars_out
) {
    __shared__ float s_met[16];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid < 16) s_met[tid] = 0.0f;
    __syncthreads();

    float clip = d_hparams[0];
    float vf_coef = d_hparams[1];
    float ent_coef = d_hparams[2];
    float teacher_coef = d_hparams[4];
    float anchor_coef = d_hparams[5];
    float demo_coef = d_hparams[6];
    float sil_coef = d_hparams[7];
    float sil_scale = d_hparams[8];
    float sil_vcoef = d_hparams[9];
    float sil_wmax = d_hparams[10];
    float s_cnt_f = d_hparams[11];
    float d_cnt_f = d_hparams[12];

    float adv_mean = d_scalars[16];
    float adv_inv_std = d_scalars[17];
    float t_cnt = d_scalars[18];
    float inv_t_cnt = (t_cnt > 0.0f) ? (1.0f / t_cnt) : 0.0f;
    float inv_s_cnt = (s_cnt_f > 0.0f) ? (1.0f / s_cnt_f) : 0.0f;
    float inv_d_cnt = (d_cnt_f > 0.0f) ? (1.0f / d_cnt_f) : 0.0f;
    float inv_M = (M > 0) ? (1.0f / (float)M) : 0.0f;

    int32_t M_pi = M + SM + DM;
    int32_t M_v = M + SM;
    int32_t num_warps = blockDim.x >> 5;
    bool vec4_ok = ((h2 & 3) == 0);
    int32_t h2_v4 = h2 >> 2;

    for (int32_t r = blockIdx.x * num_warps + wid; r < M_pi; r += gridDim.x * num_warps) {
        uint8_t c = mb_ctx[r];
        const float* W_src = (c == 0) ? W_h0 : ((c == 1) ? W_h1 : W_h2);
        const float* b_src = (c == 0) ? b_h0 : ((c == 1) ? b_h1 : b_h2);
        const float* h2_pi_row = H2_pi + (int64_t)r * h2_pad;
        const float* h2_v_row = (r < M_v) ? (H2_v + (int64_t)r * h2_pad) : nullptr;

        float logits[16];
        for (int a = 0; a < n_act; ++a) logits[a] = 0.0f;
        float v_acc = 0.0f;

        if (vec4_ok && W_src != nullptr) {
            const float4* x4_ptr = reinterpret_cast<const float4*>(h2_pi_row);
            const float4* wv4_ptr = reinterpret_cast<const float4*>(W_v4);
            const float4* xv4_ptr = (r < M_v) ? reinterpret_cast<const float4*>(h2_v_row) : nullptr;
            for (int k4 = lane; k4 < h2_v4; k4 += 32) {
                float4 x4 = x4_ptr[k4];
                for (int a = 0; a < n_act; ++a) {
                    float4 w4 = __ldg(&reinterpret_cast<const float4*>(W_src + (int64_t)a * h2)[k4]);
                    logits[a] = fmaf(x4.x, w4.x, logits[a]);
                    logits[a] = fmaf(x4.y, w4.y, logits[a]);
                    logits[a] = fmaf(x4.z, w4.z, logits[a]);
                    logits[a] = fmaf(x4.w, w4.w, logits[a]);
                }
                if (xv4_ptr != nullptr) {
                    float4 xv4 = xv4_ptr[k4];
                    float4 wv4 = __ldg(&wv4_ptr[k4]);
                    v_acc = fmaf(xv4.x, wv4.x, v_acc);
                    v_acc = fmaf(xv4.y, wv4.y, v_acc);
                    v_acc = fmaf(xv4.z, wv4.z, v_acc);
                    v_acc = fmaf(xv4.w, wv4.w, v_acc);
                }
            }
        } else {
            for (int k = lane; k < h2; k += 32) {
                float x_pi = h2_pi_row[k];
                if (W_src != nullptr) {
                    for (int a = 0; a < n_act; ++a) {
                        logits[a] = fmaf(x_pi, __ldg(&W_src[(int64_t)a * h2 + k]), logits[a]);
                    }
                }
                if (h2_v_row != nullptr) {
                    v_acc = fmaf(h2_v_row[k], __ldg(&W_v4[k]), v_acc);
                }
            }
        }
        for (int a = 0; a < n_act; ++a) {
            float b_a = (b_src != nullptr) ? __ldg(&b_src[a]) : 0.0f;
            logits[a] = warp_reduce_sum_f32(logits[a]) + b_a;
        }
        float v_val = (r < M_v) ? (warp_reduce_sum_f32(v_acc) + __ldg(&b_v4[0])) : 0.0f;

        if (lane == 0) {
            float max_z = logits[0];
            for (int a = 1; a < n_act; ++a) max_z = fmaxf(max_z, logits[a]);
            float sum_exp = 0.0f;
            for (int a = 0; a < n_act; ++a) sum_exp += expf(logits[a] - max_z);
            float lse = max_z + logf(sum_exp);
            float logp_all[16];
            float probs[16];
            int argmax_a = 0;
            float best_z = logits[0];
            for (int a = 0; a < n_act; ++a) {
                logp_all[a] = logits[a] - lse;
                probs[a] = expf(logp_all[a]);
                if (logits[a] > best_z) { best_z = logits[a]; argmax_a = a; }
            }

            float d_logits[16];
            for (int a = 0; a < n_act; ++a) d_logits[a] = 0.0f;
            float d_v_r = 0.0f;

            if (r < M) {
                int act = mb_act[r];
                float logp = logp_all[act];
                float ent_r = 0.0f;
                for (int a = 0; a < n_act; ++a) ent_r -= probs[a] * logp_all[a];
                float old_lp = mb_old_lp[r];
                float a_norm = (mb_adv[r] - adv_mean) * adv_inv_std;
                float lr = logp - old_lp;
                float ratio = expf(lr);
                float surr1 = ratio * a_norm;
                float c_ratio = isnan(ratio) ? ratio : fminf(fmaxf(ratio, 1.0f - clip), 1.0f + clip);
                float surr2 = c_ratio * a_norm;
                float pg_r = (isnan(surr1) || isnan(surr2)) ? (surr1 + surr2) : -fminf(surr1, surr2);
                float diff_v = v_val - mb_ret[r];
                float vl_r = 0.5f * diff_v * diff_v;
                float kl_r = (expf(lr) - 1.0f) - lr;
                float cf_r = (fabsf(ratio - 1.0f) > clip) ? 1.0f : 0.0f;

                d_v_r = (vf_coef * inv_M) * diff_v;

                atomicAdd(&s_met[2], pg_r);
                atomicAdd(&s_met[3], vl_r);
                atomicAdd(&s_met[4], ent_r);
                atomicAdd(&s_met[5], kl_r);
                atomicAdd(&s_met[6], cf_r);

                if (!value_only) {
                    float d_logp[16];
                    for (int a = 0; a < n_act; ++a) d_logp[a] = 0.0f;

                    float d_pg_lp = 0.0f;
                    if (isnan(surr1) || isnan(surr2)) {
                        d_pg_lp = surr1 + surr2;
                    } else if (surr1 < surr2) {
                        d_pg_lp = -inv_M * a_norm * ratio;
                    } else if (surr1 == surr2) {
                        bool inside = (ratio >= 1.0f - clip && ratio <= 1.0f + clip);
                        d_pg_lp = inside ? (-inv_M * a_norm * ratio) : (-0.5f * inv_M * a_norm * ratio);
                    }
                    d_logp[act] += d_pg_lp;

                    for (int a = 0; a < n_act; ++a) {
                        d_logp[a] += (ent_coef * inv_M) * probs[a] * (logp_all[a] + 1.0f);
                    }

                    if (use_teacher && mb_tmask[r]) {
                        float tw_r = has_tw ? mb_tw[r] : 1.0f;
                        float kl_t_r = 0.0f;
                        for (int a = 0; a < n_act; ++a) {
                            float lt = mb_tlp[(int64_t)r * n_act + a];
                            float pt = expf(lt);
                            kl_t_r += pt * (lt - logp_all[a]);
                            d_logp[a] -= (teacher_coef * inv_t_cnt) * tw_r * pt;
                        }
                        atomicAdd(&s_met[7], kl_t_r * tw_r);
                    }

                    if (use_anchor) {
                        float aw_r = mb_aw[r];
                        if (aw_r > 0.0f) {
                            float kl_a_r = 0.0f;
                            for (int a = 0; a < n_act; ++a) {
                                float la = mb_alp[(int64_t)r * n_act + a];
                                float pa = expf(la);
                                kl_a_r += pa * (la - logp_all[a]);
                                d_logp[a] -= (anchor_coef * ascale) * aw_r * pa;
                            }
                            atomicAdd(&s_met[13], aw_r * kl_a_r * ascale);
                        }
                    }

                    float sum_dlp = 0.0f;
                    for (int a = 0; a < n_act; ++a) sum_dlp += d_logp[a];
                    for (int a = 0; a < n_act; ++a) {
                        d_logits[a] = d_logp[a] - probs[a] * sum_dlp;
                    }
                }
            } else if (r < M + SM) {
                int32_t sr = r - M;
                if (use_sil && !value_only && mb_smask[sr]) {
                    float gap = mb_sret[sr] - v_val;
                    float w = fminf(fmaxf(gap / sil_scale, 0.0f), sil_wmax);
                    int act = mb_sact[sr];
                    float s_pg_r = -w * logp_all[act];
                    float pos_gap = fmaxf(gap, 0.0f);
                    float s_vl_r = 0.5f * pos_gap * pos_gap / (sil_scale * sil_scale);
                    d_v_r = (gap > 0.0f) ? (-sil_coef * sil_vcoef * pos_gap / (sil_scale * sil_scale) * inv_s_cnt) : 0.0f;
                    float d_lp = -sil_coef * w * inv_s_cnt;
                    for (int a = 0; a < n_act; ++a) {
                        d_logits[a] = ((a == act) ? d_lp : 0.0f) - probs[a] * d_lp;
                    }
                    atomicAdd(&s_met[10], s_pg_r);
                    atomicAdd(&s_met[11], w);
                    atomicAdd(&s_met[12], (w > 0.0f) ? 1.0f : 0.0f);
                    atomicAdd(&s_met[14], s_vl_r);
                }
            } else {
                int32_t dr = r - M - SM;
                if (use_demo && !value_only && mb_dmask[dr]) {
                    int act = mb_dact[dr];
                    float ce_r = -logp_all[act];
                    float acc_r = (argmax_a == act) ? 1.0f : 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        d_logits[a] = (demo_coef * inv_d_cnt) * (probs[a] - ((a == act) ? 1.0f : 0.0f));
                    }
                    atomicAdd(&s_met[8], ce_r);
                    atomicAdd(&s_met[9], acc_r);
                }
            }

            float* dl_row = d_logits_compact + (int64_t)r * n_act;
            for (int a = 0; a < n_act; ++a) {
                dl_row[a] = d_logits[a];
            }
            if (r < M_v) {
                d_v_all[r] = d_v_r;
            }
        }
    }

    __syncthreads();
    if (tid < 15 && tid >= 2) {
        if (s_met[tid] != 0.0f) atomicAdd(&d_scalars_out[tid], s_met[tid]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5a: Vectorized float4 Layer 3 Backward dX
// ---------------------------------------------------------------------------
extern "C" __global__ void k_bwd_fc3_dX(
    const float* __restrict__ d_logits_compact, // [M_pi, n_act]
    const float* __restrict__ d_v_all,
    const float* __restrict__ W_h0,
    const float* __restrict__ W_h1,
    const float* __restrict__ W_h2,
    const float* __restrict__ W_v4,
    const float* __restrict__ H2_pi,
    const float* __restrict__ H2_v,
    const uint8_t* __restrict__ mb_ctx,
    float* __restrict__ d_H2_pi,
    float* __restrict__ d_H2_v,
    int32_t M_pi,
    int32_t M_v,
    int32_t h2,
    int32_t h2_pad,
    int32_t n_act,
    int32_t n_heads,
    int32_t value_only
) {
    int tid = threadIdx.x;
    int32_t h2_v4 = h2_pad >> 2;
    int64_t total_v4 = (int64_t)M_pi * h2_v4;
    bool vec4_ok = ((h2 & 3) == 0);
    for (int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + tid; idx4 < total_v4; idx4 += (int64_t)gridDim.x * blockDim.x) {
        int32_t r = (int32_t)(idx4 / h2_v4);
        int32_t k = (int32_t)((idx4 % h2_v4) << 2);
        if (!value_only) {
            if (k + 3 < h2) {
                uint8_t c = mb_ctx[r];
                const float* W_src = (c == 0) ? W_h0 : ((c == 1) ? W_h1 : W_h2);
                const float* dl = d_logits_compact + (int64_t)r * n_act;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (W_src != nullptr) {
                    if (vec4_ok) {
                        for (int a = 0; a < n_act; ++a) {
                            float d = dl[a];
                            float4 w4 = __ldg(reinterpret_cast<const float4*>(W_src + (int64_t)a * h2 + k));
                            a0 = fmaf(d, w4.x, a0);
                            a1 = fmaf(d, w4.y, a1);
                            a2 = fmaf(d, w4.z, a2);
                            a3 = fmaf(d, w4.w, a3);
                        }
                    } else {
                        for (int a = 0; a < n_act; ++a) {
                            float d = dl[a];
                            const float* wrow = W_src + (int64_t)a * h2 + k;
                            a0 = fmaf(d, __ldg(&wrow[0]), a0);
                            a1 = fmaf(d, __ldg(&wrow[1]), a1);
                            a2 = fmaf(d, __ldg(&wrow[2]), a2);
                            a3 = fmaf(d, __ldg(&wrow[3]), a3);
                        }
                    }
                }
                float4 hv = reinterpret_cast<const float4*>(H2_pi)[idx4];
                float4 out;
                out.x = a0 * (1.0f - hv.x * hv.x);
                out.y = a1 * (1.0f - hv.y * hv.y);
                out.z = a2 * (1.0f - hv.z * hv.z);
                out.w = a3 * (1.0f - hv.w * hv.w);
                reinterpret_cast<float4*>(d_H2_pi)[idx4] = out;
            } else {
                uint8_t c = mb_ctx[r];
                const float* W_src = (c == 0) ? W_h0 : ((c == 1) ? W_h1 : W_h2);
                const float* dl = d_logits_compact + (int64_t)r * n_act;
                for (int kk = k; kk < k + 4; ++kk) {
                    int64_t idx = (int64_t)r * h2_pad + kk;
                    if (kk < h2) {
                        float acc = 0.0f;
                        if (W_src != nullptr) {
                            for (int a = 0; a < n_act; ++a) acc = fmaf(dl[a], __ldg(&W_src[(int64_t)a * h2 + kk]), acc);
                        }
                        float h = H2_pi[idx];
                        d_H2_pi[idx] = acc * (1.0f - h * h);
                    } else {
                        d_H2_pi[idx] = 0.0f;
                    }
                }
            }
        }
        if (r < M_v) {
            if (k + 3 < h2) {
                float dv = d_v_all[r];
                float4 wv = __ldg(reinterpret_cast<const float4*>(&W_v4[k]));
                float4 hv = reinterpret_cast<const float4*>(H2_v)[idx4];
                float4 out;
                out.x = (dv * wv.x) * (1.0f - hv.x * hv.x);
                out.y = (dv * wv.y) * (1.0f - hv.y * hv.y);
                out.z = (dv * wv.z) * (1.0f - hv.z * hv.z);
                out.w = (dv * wv.w) * (1.0f - hv.w * hv.w);
                reinterpret_cast<float4*>(d_H2_v)[idx4] = out;
            } else {
                float dv = d_v_all[r];
                for (int kk = k; kk < k + 4; ++kk) {
                    int64_t idx = (int64_t)r * h2_pad + kk;
                    if (kk < h2) {
                        float h = H2_v[idx];
                        d_H2_v[idx] = (dv * __ldg(&W_v4[kk])) * (1.0f - h * h);
                    } else {
                        d_H2_v[idx] = 0.0f;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5b: Shared-memory warp-tiled Split-K=8 Layer 3 Backward dW3 + gb3_split
// Grid = (ceil(h2/32), 1, SPLIT_K_FC3), block = 128 (4 warps)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_bwd_fc3_dW3_splitk(
    const float* __restrict__ d_logits_compact,
    const float* __restrict__ d_v_all,
    const float* __restrict__ H2_pi,
    const float* __restrict__ H2_v,
    const uint8_t* __restrict__ mb_ctx,
    float* __restrict__ gW3_split, // [SPLIT_K_FC3, (total_out + 1) * h2]
    float* __restrict__ gb3_split, // [SPLIT_K_FC3, total_out + 1]
    int32_t M_pi,
    int32_t M_v,
    int32_t h2,
    int32_t h2_pad,
    int32_t n_act,
    int32_t n_heads,
    int32_t value_only,
    const int32_t* __restrict__ d_ints
) {
    int32_t total_out = n_heads * n_act;
    int32_t col_base = blockIdx.x * 32;
    int32_t sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int32_t col = col_base + lane;

    __shared__ float sH2_pi[32][33];
    __shared__ float sH2_v[32][33];
    __shared__ float sdL[32][16];
    __shared__ float sdV[32];
    __shared__ uint8_t s_ctx[32];

    float acc[16];
    #pragma unroll
    for (int a = 0; a < 16; ++a) acc[a] = 0.0f;
    float b_acc = 0.0f;

    int32_t r0 = (M_pi * sp) / SPLIT_K_FC3;
    int32_t r1 = (M_pi * (sp + 1)) / SPLIT_K_FC3;

    for (int32_t r_chunk = r0; r_chunk < r1; r_chunk += 32) {
        int32_t chunk_len = min(32, r1 - r_chunk);
        for (int i = tid; i < chunk_len * 32; i += 128) {
            int rr = i >> 5;
            int cc = i & 31;
            int32_t gr = r_chunk + rr;
            int32_t gk = col_base + cc;
            sH2_pi[rr][cc] = (gk < h2) ? __ldg(&H2_pi[(int64_t)gr * h2_pad + gk]) : 0.0f;
            sH2_v[rr][cc] = (gr < M_v && gk < h2) ? __ldg(&H2_v[(int64_t)gr * h2_pad + gk]) : 0.0f;
        }
        for (int idx = tid; idx < chunk_len * n_act; idx += 128) {
            int rr = idx / n_act;
            int aa = idx % n_act;
            sdL[rr][aa] = __ldg(&d_logits_compact[(int64_t)(r_chunk + rr) * n_act + aa]);
        }
        if (tid < chunk_len) {
            int32_t gr = r_chunk + tid;
            s_ctx[tid] = mb_ctx[gr];
            sdV[tid] = (gr < M_v) ? __ldg(&d_v_all[gr]) : 0.0f;
        }
        __syncthreads();

        if (n_heads == 1) {
            if (wid < 3) {
                if (!value_only && d_ints[0] != 0) {
                    for (int i = wid; i < chunk_len; i += 3) {
                        float x = sH2_pi[i][lane];
                        for (int a = 0; a < n_act; ++a) {
                            acc[a] = fmaf(sdL[i][a], x, acc[a]);
                        }
                        if (blockIdx.x == 0 && lane < n_act) {
                            b_acc += sdL[i][lane];
                        }
                    }
                }
            } else {
                for (int i = 0; i < chunk_len; ++i) {
                    acc[0] = fmaf(sdV[i], sH2_v[i][lane], acc[0]);
                    if (blockIdx.x == 0 && lane == 0) {
                        b_acc += sdV[i];
                    }
                }
            }
        } else {
            if (wid < n_heads) {
                if (!value_only && d_ints[wid] != 0) {
                    for (int i = 0; i < chunk_len; ++i) {
                        if ((int32_t)s_ctx[i] == wid) {
                            float x = sH2_pi[i][lane];
                            for (int a = 0; a < n_act; ++a) {
                                acc[a] = fmaf(sdL[i][a], x, acc[a]);
                            }
                            if (blockIdx.x == 0 && lane < n_act) {
                                b_acc += sdL[i][lane];
                            }
                        }
                    }
                }
            } else if (wid == 3) {
                for (int i = 0; i < chunk_len; ++i) {
                    acc[0] = fmaf(sdV[i], sH2_v[i][lane], acc[0]);
                    if (blockIdx.x == 0 && lane == 0) {
                        b_acc += sdV[i];
                    }
                }
            }
        }
        __syncthreads();
    }

    int64_t slice_stride = (int64_t)(total_out + 1) * h2;
    float* gW_sp = gW3_split + (int64_t)sp * slice_stride;
    float* gb_sp = gb3_split + (int64_t)sp * (total_out + 1);

    if (n_heads == 1) {
        if (wid < 3) {
            for (int a = 0; a < n_act; ++a) {
                int r_buf = wid * 16 + a;
                if (r_buf < 32) sH2_pi[r_buf][lane] = acc[a];
                else sH2_v[r_buf - 32][lane] = acc[a];
            }
            if (blockIdx.x == 0 && lane < n_act) {
                sdL[wid][lane] = b_acc;
            }
        }
        __syncthreads();
        if (wid == 0) {
            bool active0 = (!value_only && d_ints[0] != 0);
            if (col < h2) {
                for (int a = 0; a < n_act; ++a) {
                    float sum = 0.0f;
                    if (active0) {
                        for (int w = 0; w < 3; ++w) {
                            int r_buf = w * 16 + a;
                            sum += (r_buf < 32) ? sH2_pi[r_buf][lane] : sH2_v[r_buf - 32][lane];
                        }
                    }
                    gW_sp[(int64_t)a * h2 + col] = sum;
                }
            }
            if (blockIdx.x == 0 && lane < n_act) {
                gb_sp[lane] = active0 ? (sdL[0][lane] + sdL[1][lane] + sdL[2][lane]) : 0.0f;
            }
        } else if (wid == 3) {
            if (col < h2) gW_sp[(int64_t)total_out * h2 + col] = acc[0];
            if (blockIdx.x == 0 && lane == 0) gb_sp[total_out] = b_acc;
        }
    } else {
        if (wid < n_heads) {
            bool active = (!value_only && d_ints[wid] != 0);
            if (col < h2) {
                int64_t row0 = (int64_t)wid * n_act;
                for (int a = 0; a < n_act; ++a) {
                    gW_sp[(row0 + a) * h2 + col] = active ? acc[a] : 0.0f;
                }
            }
            if (blockIdx.x == 0 && lane < n_act) {
                gb_sp[wid * n_act + lane] = active ? b_acc : 0.0f;
            }
        } else if (wid == 3) {
            if (col < h2) gW_sp[(int64_t)total_out * h2 + col] = acc[0];
            if (blockIdx.x == 0 && lane == 0) gb_sp[total_out] = b_acc;
        }
    }
}
#endif // USE_TF32

// ---------------------------------------------------------------------------
// Kernel 6: Register-Prefetched Double-Buffered 32x64 Layer 2 Backward dX
// ---------------------------------------------------------------------------
extern "C" __global__ void KERNEL_NAME(k_bwd_fc2_dX_2stream)(
    const float* __restrict__ dH2_pi,
    const float* __restrict__ W_pi2,
    const float* __restrict__ H1_pi,
    float* __restrict__ dH1_pi,
    int32_t M_pi,
    const float* __restrict__ dH2_v,
    const float* __restrict__ W_v2,
    const float* __restrict__ H1_v,
    float* __restrict__ dH1_v,
    int32_t M_v,
    int32_t N,
    int32_t N_pad,
    int32_t K,
    int32_t K_pad,
    int32_t value_only
) {
    int32_t is_v = blockIdx.z;
    if (!is_v && value_only) return;
    int32_t M = is_v ? M_v : M_pi;
    int32_t m_base = blockIdx.x * 32;
    int32_t n_base = blockIdx.y * 64;
    if (m_base >= M || n_base >= N_pad) return;

    const float* A = is_v ? dH2_v : dH2_pi;
    const float* W = is_v ? W_v2 : W_pi2;
    const float* H1 = is_v ? H1_v : H1_pi;
    float* C = is_v ? dH1_v : dH1_pi;

    __shared__ float sA[2][32][36];
    __shared__ float sB[2][64][36];
    int tid = threadIdx.x;
    bool w_aligned = ((N & 3) == 0);
    int32_t k_tiles = K_pad >> 5;

#if USE_TF32
    int wid = tid >> 5;
    int lane = tid & 31;
    int warp_m = (wid >> 1) * 16;
    int warp_n = (wid & 1) * 32;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
#else
    int ty = tid >> 3;
    int tx = tid & 7;
    float acc[2][8];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;
#endif

    auto load_B_regs = [&](int32_t kt, float4 rB[4]) {
        int32_t k_base = kt << 5;
        if (w_aligned) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int t4 = tid + u * 128;
                int kk_loc = t4 >> 4;
                int nn_loc = (t4 & 15) << 2;
                int gk = k_base + kk_loc;
                int gn = n_base + nn_loc;
                rB[u] = (gk < K && gn < N) ? *reinterpret_cast<const float4*>(&W[(int64_t)gk * N + gn]) : make_float4(0,0,0,0);
            }
        }
    };

    auto store_B_smem = [&](int32_t kt, int stage, const float4 rB[4]) {
        if (w_aligned) {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int t4 = tid + u * 128;
                int kk_loc = t4 >> 4;
                int nn_loc = (t4 & 15) << 2;
                sB[stage][nn_loc + 0][kk_loc] = rB[u].x;
                sB[stage][nn_loc + 1][kk_loc] = rB[u].y;
                sB[stage][nn_loc + 2][kk_loc] = rB[u].z;
                sB[stage][nn_loc + 3][kk_loc] = rB[u].w;
            }
        } else {
            int32_t k_base = kt << 5;
            #pragma unroll
            for (int t = tid; t < 64 * 32; t += 128) {
                int kk_loc = t >> 6;
                int nn_loc = t & 63;
                int gk = k_base + kk_loc;
                int gn = n_base + nn_loc;
                sB[stage][nn_loc][kk_loc] = (gk < K && gn < N) ? W[(int64_t)gk * N + gn] : 0.0f;
            }
        }
    };

    auto issue_A_async = [&](int32_t kt, int stage) {
        int32_t k_base = kt << 5;
        #pragma unroll
        for (int t4 = tid; t4 < 256; t4 += 128) {
            int r_loc = t4 >> 3;
            int k_loc = (t4 & 7) << 2;
            int gm = m_base + r_loc;
            int gk = k_base + k_loc;
            cp_async16_zfill(&sA[stage][r_loc][k_loc], &A[(int64_t)gm * K_pad + gk], (gm < M && gk < K_pad), A);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float4 rB_next[4];
    if (k_tiles > 0) {
        issue_A_async(0, 0);
        load_B_regs(0, rB_next);
        store_B_smem(0, 0, rB_next);
    }

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        int stage = kt & 1;
        if (kt + 1 < k_tiles) {
            issue_A_async(kt + 1, stage ^ 1);
            load_B_regs(kt + 1, rB_next);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

#if USE_TF32
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 8;
            int mr = warp_m + groupID;
            uint32_t a0 = f2tf32(sA[stage][mr][kk + tid_g]);
            uint32_t a1 = f2tf32(sA[stage][mr + 8][kk + tid_g]);
            uint32_t a2 = f2tf32(sA[stage][mr][kk + tid_g + 4]);
            uint32_t a3 = f2tf32(sA[stage][mr + 8][kk + tid_g + 4]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = warp_n + ni * 8 + groupID;
                uint32_t b0 = f2tf32(sB[stage][nr][kk + tid_g]);
                uint32_t b1 = f2tf32(sB[stage][nr][kk + tid_g + 4]);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(acc[ni][0]), "=f"(acc[ni][1]), "=f"(acc[ni][2]), "=f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(b0), "r"(b1),
                      "f"(acc[ni][0]), "f"(acc[ni][1]), "f"(acc[ni][2]), "f"(acc[ni][3])
                );
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a0 = sA[stage][ty][k];
            float a1 = sA[stage][ty + 16][k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float bv = sB[stage][tx + j * 8][k];
                acc[0][j] = fmaf(a0, bv, acc[0][j]);
                acc[1][j] = fmaf(a1, bv, acc[1][j]);
            }
        }
#endif
        if (kt + 1 < k_tiles) {
            store_B_smem(kt + 1, stage ^ 1, rB_next);
        }
        __syncthreads();
    }

#if USE_TF32
    int r0 = m_base + warp_m + groupID;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int c0 = n_base + warp_n + ni * 8 + 2 * tid_g;
        int c1 = c0 + 1;
        if (r0 < M && c0 < N_pad) {
            float h = H1[(int64_t)r0 * N_pad + c0];
            C[(int64_t)r0 * N_pad + c0] = (c0 < N) ? (acc[ni][0] * (1.0f - h * h)) : 0.0f;
        }
        if (r0 < M && c1 < N_pad) {
            float h = H1[(int64_t)r0 * N_pad + c1];
            C[(int64_t)r0 * N_pad + c1] = (c1 < N) ? (acc[ni][1] * (1.0f - h * h)) : 0.0f;
        }
        if (r1 < M && c0 < N_pad) {
            float h = H1[(int64_t)r1 * N_pad + c0];
            C[(int64_t)r1 * N_pad + c0] = (c0 < N) ? (acc[ni][2] * (1.0f - h * h)) : 0.0f;
        }
        if (r1 < M && c1 < N_pad) {
            float h = H1[(int64_t)r1 * N_pad + c1];
            C[(int64_t)r1 * N_pad + c1] = (c1 < N) ? (acc[ni][3] * (1.0f - h * h)) : 0.0f;
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r = m_base + ty + i * 16;
        if (r < M) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = n_base + tx + j * 8;
                if (c < N_pad) {
                    float h = H1[(int64_t)r * N_pad + c];
                    C[(int64_t)r * N_pad + c] = (c < N) ? (acc[i][j] * (1.0f - h * h)) : 0.0f;
                }
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 7: Split-K=4 Register-Prefetched Double-Buffered dW1/dW2 + db
// Grid = (ceil(max_m/64), ceil(max_n/64), 4 * SPLIT_K_GEMM) -> z = task * SPLIT_K_GEMM + sp
// ---------------------------------------------------------------------------
extern "C" __global__ void KERNEL_NAME(k_bwd_dW1_dW2_splitk)(
    const float* __restrict__ dH2_pi,
    const float* __restrict__ H1_pi,
    float* __restrict__ gW_pi2_split, // [SPLIT_K_GEMM, h2 * h1]
    float* __restrict__ gb_pi2_split, // [SPLIT_K_GEMM, h2]
    const float* __restrict__ dH2_v,
    const float* __restrict__ H1_v,
    float* __restrict__ gW_v2_split,
    float* __restrict__ gb_v2_split,
    const float* __restrict__ dH1_pi,
    const float* __restrict__ X_pi,
    float* __restrict__ gW_pi0_split, // [SPLIT_K_GEMM, h1 * n_obs]
    float* __restrict__ gb_pi0_split,
    const float* __restrict__ dH1_v,
    const float* __restrict__ X_v,
    float* __restrict__ gW_v0_split,
    float* __restrict__ gb_v0_split,
    int32_t M_pi,
    int32_t M_v,
    int32_t n_obs,
    int32_t n_obs_pad,
    int32_t h1,
    int32_t h1_pad,
    int32_t h2,
    int32_t h2_pad,
    int32_t value_only
) {
    int32_t task = blockIdx.z / SPLIT_K_GEMM;
    int32_t sp = blockIdx.z % SPLIT_K_GEMM;
    if (value_only && (task == 0 || task == 2)) return;

    const float* A_T;
    const float* B_T;
    float* gW_base;
    float* gb_base;
    int32_t K, M_out, M_out_pad, N_in, N_in_pad;

    if (task == 0) {
        A_T = dH2_pi; B_T = H1_pi; gW_base = gW_pi2_split; gb_base = gb_pi2_split;
        K = M_pi; M_out = h2; M_out_pad = h2_pad; N_in = h1; N_in_pad = h1_pad;
    } else if (task == 1) {
        A_T = dH2_v; B_T = H1_v; gW_base = gW_v2_split; gb_base = gb_v2_split;
        K = M_v; M_out = h2; M_out_pad = h2_pad; N_in = h1; N_in_pad = h1_pad;
    } else if (task == 2) {
        A_T = dH1_pi; B_T = X_pi; gW_base = gW_pi0_split; gb_base = gb_pi0_split;
        K = M_pi; M_out = h1; M_out_pad = h1_pad; N_in = n_obs; N_in_pad = n_obs_pad;
    } else {
        A_T = dH1_v; B_T = X_v; gW_base = gW_v0_split; gb_base = gb_v0_split;
        K = M_v; M_out = h1; M_out_pad = h1_pad; N_in = n_obs; N_in_pad = n_obs_pad;
    }

    int32_t m_base = blockIdx.x * 64;
    int32_t n_base = blockIdx.y * 64;
    if (m_base >= M_out || n_base >= N_in) return;

    float* gW = gW_base + (int64_t)sp * (int64_t)M_out * N_in;
    float* gb = gb_base + (int64_t)sp * (int64_t)M_out;

    int32_t k_tiles_tot = (K + 31) >> 5;
    int32_t kt_start = (k_tiles_tot * sp) / SPLIT_K_GEMM;
    int32_t kt_end = (k_tiles_tot * (sp + 1)) / SPLIT_K_GEMM;

    __shared__ float sA[2][64][36];
    __shared__ float sB[2][64][36];
    __shared__ float s_bias[64];
    int tid = threadIdx.x;
    bool do_bias = (blockIdx.y == 0);
    if (do_bias && tid < 64) s_bias[tid] = 0.0f;

#if USE_TF32
    int wid = tid >> 5;
    int lane = tid & 31;
    int warp_m = (wid >> 1) * 32;
    int warp_n = (wid & 1) * 32;
    int groupID = lane >> 2;
    int tid_g = lane & 3;
    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#else
    int ty = tid >> 3;
    int tx = tid & 7;
    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[i][j] = 0.0f;
#endif

    auto load_tile_regs = [&](int32_t kt, float4 rA[4], float4 rB[4]) {
        int32_t k_base = kt << 5;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int t4 = tid + u * 128;
            int k_loc = t4 >> 4;        // 0..31
            int rc_loc = (t4 & 15) << 2; // 0,4,..,60
            int gk = k_base + k_loc;
            int gm = m_base + rc_loc;
            int gn = n_base + rc_loc;
            rA[u] = (gk < K && gm < M_out_pad)
                ? *reinterpret_cast<const float4*>(&A_T[(int64_t)gk * M_out_pad + gm])
                : make_float4(0,0,0,0);
            rB[u] = (gk < K && gn < N_in_pad)
                ? *reinterpret_cast<const float4*>(&B_T[(int64_t)gk * N_in_pad + gn])
                : make_float4(0,0,0,0);
        }
    };

    auto store_tile_smem = [&](int stage, const float4 rA[4], const float4 rB[4]) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int t4 = tid + u * 128;
            int k_loc = t4 >> 4;
            int rc_loc = (t4 & 15) << 2;
            sA[stage][rc_loc + 0][k_loc] = rA[u].x;
            sA[stage][rc_loc + 1][k_loc] = rA[u].y;
            sA[stage][rc_loc + 2][k_loc] = rA[u].z;
            sA[stage][rc_loc + 3][k_loc] = rA[u].w;
            sB[stage][rc_loc + 0][k_loc] = rB[u].x;
            sB[stage][rc_loc + 1][k_loc] = rB[u].y;
            sB[stage][rc_loc + 2][k_loc] = rB[u].z;
            sB[stage][rc_loc + 3][k_loc] = rB[u].w;
        }
    };

    float4 rA_cur[4], rB_cur[4];
    if (kt_start < kt_end) {
        load_tile_regs(kt_start, rA_cur, rB_cur);
        store_tile_smem(0, rA_cur, rB_cur);
        __syncthreads();
    }

    for (int32_t kt = kt_start; kt < kt_end; ++kt) {
        int stage = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            load_tile_regs(kt + 1, rA_cur, rB_cur);
        }

        if (do_bias && tid < 64) {
            float b_part = 0.0f;
            #pragma unroll
            for (int k = 0; k < 32; ++k) b_part += sA[stage][tid][k];
            s_bias[tid] += b_part;
        }

#if USE_TF32
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 8;
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int nr = warp_n + ni * 8 + groupID;
                b_frag[ni][0] = f2tf32(sB[stage][nr][kk + tid_g]);
                b_frag[ni][1] = f2tf32(sB[stage][nr][kk + tid_g + 4]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr = warp_m + mi * 16 + groupID;
                uint32_t a0 = f2tf32(sA[stage][mr][kk + tid_g]);
                uint32_t a1 = f2tf32(sA[stage][mr + 8][kk + tid_g]);
                uint32_t a2 = f2tf32(sA[stage][mr][kk + tid_g + 4]);
                uint32_t a3 = f2tf32(sA[stage][mr + 8][kk + tid_g + 4]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(acc[mi][ni][0]), "=f"(acc[mi][ni][1]), "=f"(acc[mi][ni][2]), "=f"(acc[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1]),
                          "f"(acc[mi][ni][0]), "f"(acc[mi][ni][1]), "f"(acc[mi][ni][2]), "f"(acc[mi][ni][3])
                    );
                }
            }
        }
#else
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a_reg[4];
            float b_reg[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a_reg[i] = sA[stage][ty + i * 16][k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) b_reg[j] = sB[stage][tx + j * 8][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
        }
#endif
        if (kt + 1 < kt_end) {
            store_tile_smem(stage ^ 1, rA_cur, rB_cur);
        }
        __syncthreads();
    }

    if (do_bias && tid < 64) {
        int gm = m_base + tid;
        if (gm < M_out) {
            gb[gm] = s_bias[tid];
        }
    }

#if USE_TF32
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_base + warp_m + mi * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = n_base + warp_n + ni * 8 + 2 * tid_g;
            int c1 = c0 + 1;
            if (r0 < M_out && c0 < N_in) gW[(int64_t)r0 * N_in + c0] = acc[mi][ni][0];
            if (r0 < M_out && c1 < N_in) gW[(int64_t)r0 * N_in + c1] = acc[mi][ni][1];
            if (r1 < M_out && c0 < N_in) gW[(int64_t)r1 * N_in + c0] = acc[mi][ni][2];
            if (r1 < M_out && c1 < N_in) gW[(int64_t)r1 * N_in + c1] = acc[mi][ni][3];
        }
    }
#else
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = m_base + ty + i * 16;
        if (r < M_out) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = n_base + tx + j * 8;
                if (c < N_in) gW[(int64_t)r * N_in + c] = acc[i][j];
            }
        }
    }
#endif
}

#if USE_TF32

// ---------------------------------------------------------------------------
// Kernel 7b: Reduce Split-K partial grads -> final g_W/g_b AND exact grad_sq_norm
// ---------------------------------------------------------------------------
struct ParamDesc {
    float* param;
    const float* grad;
    float* exp_avg;
    float* exp_avg_sq;
    float* step_ptr;
    int64_t numel;
    int32_t role; // 0=critic, 1=actor_trunk, 2=head0, 3=head1, 4=head2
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

extern "C" __global__ void k_reduce_splitk_and_norm(
    // Split-K buffers for 8 trunk/critic matrices + 8 bias vectors
    const float* __restrict__ gW_pi2_sp, float* __restrict__ g_W_pi2,
    const float* __restrict__ gb_pi2_sp, float* __restrict__ g_b_pi2,
    const float* __restrict__ gW_v2_sp,  float* __restrict__ g_W_v2,
    const float* __restrict__ gb_v2_sp,  float* __restrict__ g_b_v2,
    const float* __restrict__ gW_pi0_sp, float* __restrict__ g_W_pi0,
    const float* __restrict__ gb_pi0_sp, float* __restrict__ g_b_pi0,
    const float* __restrict__ gW_v0_sp,  float* __restrict__ g_W_v0,
    const float* __restrict__ gb_v0_sp,  float* __restrict__ g_b_v0,
    // Split-K buffer for FC3
    const float* __restrict__ gW3_sp,
    const float* __restrict__ gb3_sp,
    float* __restrict__ g_W_h0,
    float* __restrict__ g_W_h1,
    float* __restrict__ g_W_h2,
    float* __restrict__ g_b_heads,
    float* __restrict__ g_W_v4,
    float* __restrict__ g_b_v4,
    int32_t n_obs,
    int32_t h1,
    int32_t h2,
    int32_t n_act,
    int32_t n_heads,
    int32_t value_only,
    const int32_t* __restrict__ d_ints,
    double* __restrict__ d_doubles
) {
    if (d_ints[3] != 0) return;

    int32_t tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t stride_g = gridDim.x * blockDim.x;
    double sq_local = 0.0;

    auto reduce4 = [&](const float* sp_buf, float* dst, int64_t numel, bool active) {
        if (!active) return;
        for (int64_t i = tid_g; i < numel; i += stride_g) {
            float s = sp_buf[i]
                    + sp_buf[i + numel]
                    + sp_buf[i + 2 * numel]
                    + sp_buf[i + 3 * numel];
            dst[i] = s;
            sq_local += (double)s * (double)s;
        }
    };

    reduce4(gW_v2_sp,  g_W_v2,  (int64_t)h2 * h1,    true);
    reduce4(gb_v2_sp,  g_b_v2,  (int64_t)h2,         true);
    reduce4(gW_v0_sp,  g_W_v0,  (int64_t)h1 * n_obs, true);
    reduce4(gb_v0_sp,  g_b_v0,  (int64_t)h1,         true);

    if (!value_only) {
        reduce4(gW_pi2_sp, g_W_pi2, (int64_t)h2 * h1,    true);
        reduce4(gb_pi2_sp, g_b_pi2, (int64_t)h2,         true);
        reduce4(gW_pi0_sp, g_W_pi0, (int64_t)h1 * n_obs, true);
        reduce4(gb_pi0_sp, g_b_pi0, (int64_t)h1,         true);
    }

    // Reduce FC3 Split-K=8
    int32_t total_out = n_heads * n_act;
    int64_t fc3_slice = (int64_t)(total_out + 1) * h2;
    for (int64_t idx = tid_g; idx < fc3_slice; idx += stride_g) {
        int32_t out_row = (int32_t)(idx / h2);
        int32_t col = (int32_t)(idx % h2);
        bool is_v = (out_row == total_out);
        int32_t head_idx = is_v ? -1 : (out_row / n_act);
        bool active = is_v ? true : (!value_only && d_ints[head_idx] != 0);
        if (!active) continue;

        float s = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < SPLIT_K_FC3; ++sp) {
            s += gW3_sp[(int64_t)sp * fc3_slice + idx];
        }
        if (is_v) {
            g_W_v4[col] = s;
        } else {
            int32_t ai = out_row % n_act;
            float* dst = (head_idx == 0) ? g_W_h0 : ((head_idx == 1) ? g_W_h1 : g_W_h2);
            dst[(int64_t)ai * h2 + col] = s;
        }
        sq_local += (double)s * (double)s;
    }

    // Reduce FC3 Split-K=8 biases & norms for g_b_v4 and g_b_heads
    int32_t bias_stride = total_out + 1;
    if (tid_g < bias_stride) {
        bool is_v = (tid_g == total_out);
        int32_t hi = is_v ? -1 : (tid_g / n_act);
        bool active = is_v ? true : (!value_only && d_ints[hi] != 0);
        if (active) {
            float bs = 0.0f;
            #pragma unroll
            for (int sp = 0; sp < SPLIT_K_FC3; ++sp) {
                bs += gb3_sp[(int64_t)sp * bias_stride + tid_g];
            }
            if (is_v) {
                g_b_v4[0] = bs;
            } else {
                g_b_heads[tid_g] = bs;
            }
            sq_local += (double)bs * (double)bs;
        }
    }

    sq_local = warp_reduce_sum_f64(sq_local);
    __shared__ double s_sq[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_sq[wid] = sq_local;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < (blockDim.x >> 5)) ? s_sq[lane] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (lane == 0 && v != 0.0) atomicAdd(&d_doubles[2], v);
    }
}

// ---------------------------------------------------------------------------
// Kernel 8: Vectorized Fused Global Grad Norm Clip + Non-finite Check + Adam Step
// ---------------------------------------------------------------------------
__device__ __forceinline__ float compute_total_loss_and_norm(
    int32_t M, int32_t value_only,
    const float* d_hparams, const float* d_scalars, const double* d_doubles,
    float* out_gn
) {
    float inv_M = (M > 0) ? (1.0f / (float)M) : 0.0f;
    float t_cnt = d_scalars[18];
    float s_cnt_f = d_hparams[11];
    float d_cnt_f = d_hparams[12];
    float inv_t = (t_cnt > 0.0f) ? (1.0f / t_cnt) : 0.0f;
    float inv_s = (s_cnt_f > 0.0f) ? (1.0f / s_cnt_f) : 0.0f;
    float inv_d = (d_cnt_f > 0.0f) ? (1.0f / d_cnt_f) : 0.0f;

    float vf_coef = d_hparams[1];
    float ent_coef = d_hparams[2];
    float teacher_coef = d_hparams[4];
    float anchor_coef = d_hparams[5];
    float demo_coef = d_hparams[6];
    float sil_coef = d_hparams[7];
    float sil_vcoef = d_hparams[9];

    float pg = d_scalars[2] * inv_M;
    float vl = d_scalars[3] * inv_M;
    float ent = d_scalars[4] * inv_M;
    float kl_t = d_scalars[7] * inv_t;
    float ce = d_scalars[8] * inv_d;
    float s_pg = d_scalars[10] * inv_s;
    float s_vl = d_scalars[14] * inv_s;
    float kl_a = d_scalars[13];

    float loss = vf_coef * vl;
    if (!value_only) {
        loss += pg - ent_coef * ent + teacher_coef * kl_t + demo_coef * ce
             + sil_coef * (s_pg + sil_vcoef * s_vl) + anchor_coef * kl_a;
    }
    *out_gn = (float)sqrt(d_doubles[2]);
    return loss;
}

extern "C" __global__ void k_adam_clip_step(
    AdamParamTable table,
    int64_t total_elems_max,
    int32_t M,
    int32_t value_only,
    int32_t do_step,
    const float* __restrict__ d_hparams,
    float* __restrict__ d_scalars,
    const double* __restrict__ d_doubles,
    int32_t* __restrict__ d_ints
) {
    if (d_ints[3] != 0) return;

    float total_gn = 0.0f;
    float loss = compute_total_loss_and_norm(
        M, value_only, d_hparams, d_scalars, d_doubles, &total_gn
    );

    if (!isfinite(loss) || !isfinite(total_gn)) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            d_scalars[0] = loss;
            d_scalars[1] = total_gn;
            d_ints[3] = 1;
        }
        return;
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_scalars[0] = loss;
        d_scalars[1] = total_gn;
    }
    if (!do_step) return;

    float max_grad_norm = d_hparams[3];
    float clip_coef = fminf(1.0f, max_grad_norm / (total_gn + 1e-6f));

    int32_t tid_global = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t stride_global = gridDim.x * blockDim.x;

    for (int p_idx = 0; p_idx < table.count; ++p_idx) {
        const ParamDesc& pd = table.items[p_idx];
        if (pd.role == 1 && value_only) continue;
        if (pd.role >= 2 && (value_only || d_ints[pd.role - 2] == 0)) continue;

        float step_next = (*pd.step_ptr) + 1.0f;
        float bc1 = 1.0f - powf(pd.beta1, step_next);
        float bc2 = 1.0f - powf(pd.beta2, step_next);
        float step_size = pd.lr / bc1;
        float inv_sqrt_bc2 = 1.0f / sqrtf(bc2);
        float one_m_b1 = 1.0f - pd.beta1;
        float one_m_b2 = 1.0f - pd.beta2;

        bool aligned4 = (((uint64_t)pd.param & 15u) == 0 && ((uint64_t)pd.grad & 15u) == 0
                         && ((uint64_t)pd.exp_avg & 15u) == 0 && ((uint64_t)pd.exp_avg_sq & 15u) == 0
                         && (pd.numel & 3) == 0);
        if (aligned4) {
            int64_t n4 = pd.numel >> 2;
            float4* p4 = reinterpret_cast<float4*>(pd.param);
            const float4* g4 = reinterpret_cast<const float4*>(pd.grad);
            float4* m4 = reinterpret_cast<float4*>(pd.exp_avg);
            float4* v4 = reinterpret_cast<float4*>(pd.exp_avg_sq);
            for (int64_t i = tid_global; i < n4; i += stride_global) {
                float4 pv = p4[i];
                float4 gv = g4[i];
                float4 mv = m4[i];
                float4 vv = v4[i];
                float gx = gv.x * clip_coef + pd.weight_decay * pv.x;
                float gy = gv.y * clip_coef + pd.weight_decay * pv.y;
                float gz = gv.z * clip_coef + pd.weight_decay * pv.z;
                float gw = gv.w * clip_coef + pd.weight_decay * pv.w;
                mv.x = pd.beta1 * mv.x + one_m_b1 * gx;
                mv.y = pd.beta1 * mv.y + one_m_b1 * gy;
                mv.z = pd.beta1 * mv.z + one_m_b1 * gz;
                mv.w = pd.beta1 * mv.w + one_m_b1 * gw;
                vv.x = pd.beta2 * vv.x + one_m_b2 * gx * gx;
                vv.y = pd.beta2 * vv.y + one_m_b2 * gy * gy;
                vv.z = pd.beta2 * vv.z + one_m_b2 * gz * gz;
                vv.w = pd.beta2 * vv.w + one_m_b2 * gw * gw;
                m4[i] = mv;
                v4[i] = vv;
                pv.x -= step_size * (mv.x / (sqrtf(vv.x) * inv_sqrt_bc2 + pd.eps));
                pv.y -= step_size * (mv.y / (sqrtf(vv.y) * inv_sqrt_bc2 + pd.eps));
                pv.z -= step_size * (mv.z / (sqrtf(vv.z) * inv_sqrt_bc2 + pd.eps));
                pv.w -= step_size * (mv.w / (sqrtf(vv.w) * inv_sqrt_bc2 + pd.eps));
                p4[i] = pv;
                if (!isfinite(pv.x) || !isfinite(pv.y) || !isfinite(pv.z) || !isfinite(pv.w)) {
                    d_ints[4] = 1;
                }
            }
        } else {
            for (int64_t i = tid_global; i < pd.numel; i += stride_global) {
                float p_val = pd.param[i];
                float g = pd.grad[i] * clip_coef + pd.weight_decay * p_val;
                float m = pd.beta1 * pd.exp_avg[i] + one_m_b1 * g;
                float v = pd.beta2 * pd.exp_avg_sq[i] + one_m_b2 * g * g;
                pd.exp_avg[i] = m;
                pd.exp_avg_sq[i] = v;
                float np = p_val - step_size * (m / (sqrtf(v) * inv_sqrt_bc2 + pd.eps));
                pd.param[i] = np;
                if (!isfinite(np)) d_ints[4] = 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 9: Finalize step increments + copy normalized metrics to ep_buf[mb]
// ---------------------------------------------------------------------------
extern "C" __global__ void k_adam_step_inc_and_record(
    AdamParamTable table,
    int32_t mb,
    int32_t M,
    int32_t value_only,
    const float* __restrict__ d_hparams,
    float* __restrict__ d_scalars,
    int32_t* __restrict__ d_ints,
    float* __restrict__ ep_buf
) {
    int tid = threadIdx.x;
    if (tid == 0) {
        float inv_M = (M > 0) ? (1.0f / (float)M) : 0.0f;
        float t_cnt = d_scalars[18];
        float s_cnt_f = d_hparams[11];
        float d_cnt_f = d_hparams[12];
        float inv_t = (t_cnt > 0.0f) ? (1.0f / t_cnt) : 0.0f;
        float inv_s = (s_cnt_f > 0.0f) ? (1.0f / s_cnt_f) : 0.0f;
        float inv_d = (d_cnt_f > 0.0f) ? (1.0f / d_cnt_f) : 0.0f;

        float* dst = ep_buf + (int64_t)mb * 16;
        dst[0] = d_scalars[0];
        dst[1] = d_scalars[1];
        dst[2] = d_scalars[2] * inv_M;
        dst[3] = d_scalars[3] * inv_M;
        dst[4] = d_scalars[4] * inv_M;
        dst[5] = d_scalars[5] * inv_M;
        dst[6] = d_scalars[6] * inv_M;
        dst[7] = d_scalars[7] * inv_t;
        dst[8] = d_scalars[8] * inv_d;
        dst[9] = d_scalars[9] * inv_d;
        dst[10] = d_scalars[10] * inv_s;
        dst[11] = d_scalars[11] * inv_s;
        dst[12] = d_scalars[12] * inv_s;
        dst[13] = d_scalars[13];
        dst[14] = d_scalars[18];
        dst[15] = d_scalars[19];
    }

    if (d_ints[3] == 0 && tid < table.count) {
        const ParamDesc& pd = table.items[tid];
        bool active = true;
        if (pd.role == 1 && value_only) active = false;
        if (pd.role >= 2 && (value_only || d_ints[pd.role - 2] == 0)) active = false;
        if (active) {
            *pd.step_ptr = (*pd.step_ptr) + 1.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 10: Standalone Forward Head + Critic output
// ---------------------------------------------------------------------------
extern "C" __global__ void k_fwd_heads_only(
    const float* __restrict__ H2_pi,
    const float* __restrict__ H2_v,
    const float* __restrict__ W_h0,
    const float* __restrict__ W_h1,
    const float* __restrict__ W_h2,
    const float* __restrict__ b_h0,
    const float* __restrict__ b_h1,
    const float* __restrict__ b_h2,
    const float* __restrict__ W_v4,
    const float* __restrict__ b_v4,
    const float* __restrict__ obs_raw,
    int32_t M,
    int32_t n_obs,
    int32_t h2,
    int32_t h2_pad,
    int32_t n_act,
    int32_t n_heads,
    int32_t is_ball_type,
    float* __restrict__ out_logits,
    float* __restrict__ out_v
) {
    extern __shared__ float smem[];
    int32_t total_out = n_heads * n_act;
    float* sW_heads = smem;
    float* sW_v4 = sW_heads + (int64_t)total_out * h2_pad;
    float* sb_heads = sW_v4 + h2_pad;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    for (int i = tid; i < total_out * h2_pad; i += blockDim.x) {
        int r = i / h2_pad;
        int c = i % h2_pad;
        int hi = r / n_act;
        int ai = r % n_act;
        const float* W_src = (hi == 0) ? W_h0 : ((hi == 1) ? W_h1 : W_h2);
        sW_heads[i] = (c < h2 && W_src != nullptr) ? W_src[ai * h2 + c] : 0.0f;
    }
    for (int i = tid; i < total_out; i += blockDim.x) {
        int hi = i / n_act;
        int ai = i % n_act;
        const float* b_src = (hi == 0) ? b_h0 : ((hi == 1) ? b_h1 : b_h2);
        sb_heads[i] = (b_src != nullptr) ? b_src[ai] : 0.0f;
    }
    for (int c = tid; c < h2_pad; c += blockDim.x) {
        sW_v4[c] = (c < h2) ? W_v4[c] : 0.0f;
    }
    __syncthreads();

    int32_t num_warps = blockDim.x >> 5;
    for (int32_t r = blockIdx.x * num_warps + wid; r < M; r += gridDim.x * num_warps) {
        const float* ob = obs_raw + (int64_t)r * n_obs;
        uint8_t c = (is_ball_type && n_obs >= 4) ? compute_ctx(ob[1], ob[2], ob[3]) : 0;
        int32_t h_off = (int32_t)c * n_act;
        const float* h2_pi_row = H2_pi + (int64_t)r * h2_pad;
        const float* h2_v_row = H2_v + (int64_t)r * h2_pad;

        float logits[16];
        for (int a = 0; a < n_act; ++a) logits[a] = 0.0f;
        float v_acc = 0.0f;
        for (int k = lane; k < h2_pad; k += 32) {
            float x_pi = h2_pi_row[k];
            for (int a = 0; a < n_act; ++a) {
                logits[a] = fmaf(x_pi, sW_heads[(h_off + a) * h2_pad + k], logits[a]);
            }
            v_acc = fmaf(h2_v_row[k], sW_v4[k], v_acc);
        }
        for (int a = 0; a < n_act; ++a) {
            float lv = warp_reduce_sum_f32(logits[a]) + sb_heads[h_off + a];
            if (lane == 0) out_logits[(int64_t)r * n_act + a] = lv;
        }
        float vv = warp_reduce_sum_f32(v_acc) + b_v4[0];
        if (lane == 0) out_v[r] = vv;
    }
}

extern "C" __global__ void k_pad_obs(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t M,
    int32_t n_obs,
    int32_t n_obs_pad
) {
    for (int32_t r = blockIdx.x; r < M; r += gridDim.x) {
        const float* s = src + (int64_t)r * n_obs;
        float* d = dst + (int64_t)r * n_obs_pad;
        for (int32_t c = threadIdx.x; c < n_obs_pad; c += blockDim.x) {
            d[c] = (c < n_obs) ? s[c] : 0.0f;
        }
    }
}

#endif // USE_TF32
