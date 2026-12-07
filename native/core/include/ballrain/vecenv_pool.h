// Multi-worker parallel BallanceEnv pool writing directly into contiguous caller buffers
// with shared-memory Slot IPC (falling back cleanly to SocketChannel when SHM unavailable).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ballrain/env.h"
#include "ballrain/shm_channel.h"

namespace ballrain {

enum EpEndCode : uint8_t {
    EP_NONE = 0,
    EP_BALL_OFF = 1,
    EP_LEVEL_FINISH = 2,
    EP_GAME_OVER = 3,
    EP_TRUNCATED = 4,
    EP_CAMERA_OFF_QUARTER = 5,
    EP_STALL = 6,
    EP_CAP = 7,
    EP_ZONE_TERMINAL = 8,
    EP_SLOW_FAIL = 9,
    EP_GATE_TRUNCATE = 10,
    EP_ERROR = 11,
};

struct VecEnvConfig {
    int n_envs = 8;
    EnvConfig env_cfg;
    FeatureConfig feat_cfg;
    EngineConfig eng_cfg;
    RewardConfig rew_cfg;
    std::string run_root;
    std::vector<std::string> env_roots;  // optional per-worker root override
    bool use_shm = true;
    std::string shm_prefix = "br_vec";
    uint32_t shm_slot_stride = BR_SHM_DEFAULT_SLOT_STRIDE;
    uint64_t affinity_mask = 0;  // e.g. 0x0FFFFF00 for CPUs 8..27 (0 = unpinned)
    bool auto_reset = true;
    std::string starts_pack_path;
    std::string starts_pack_sha256;
    std::vector<int64_t> start_frames;  // per-worker start frame (empty -> 0)
    uint64_t seed = 0;
    Json starts_cfg = Json::object();
    Json worker_cfg = Json::object();
};

struct VecEnvStepBuffers {
    const int32_t *actions = nullptr;  // (N,)
    float *obs_out = nullptr;          // (N, n_obs) required
    float *trunc_obs_out = nullptr;    // (N, n_obs) optional, filled on term||trunc when auto_reset
    float *rew_out = nullptr;          // (N,) optional
    uint8_t *term_out = nullptr;       // (N,) optional
    uint8_t *trunc_out = nullptr;      // (N,) optional
    float *sr_out = nullptr;           // (N,) optional
    float *s_out = nullptr;            // (N,) optional
    int32_t *sector_out = nullptr;     // (N,) optional
    int32_t *ball_type_out = nullptr;  // (N,) optional
    int64_t *frames_out = nullptr;     // (N,) optional (total frames_done)
    double *ep_ret_out = nullptr;      // (N,) optional (completed episode return if ep ended, else running)
    int32_t *ep_steps_out = nullptr;   // (N,) optional
    uint8_t *ep_end_out = nullptr;     // (N,) optional (EpEndCode)
    uint8_t *new_proc_out = nullptr;   // (N,) optional
    int64_t *ep_id_out = nullptr;      // (N,) optional (episode_id of the step just taken)
    uint8_t *past_cp_out = nullptr;    // (N,) optional (max_sector > start_sector before this step)
    int64_t *step_frames_out = nullptr; // (N,) optional (actual game frames executed on this step)
};

struct VecEnvResetBuffers {
    float *obs_out = nullptr;          // (N, n_obs) required
    int32_t *sector_out = nullptr;     // (N,) optional
    int32_t *ball_type_out = nullptr;  // (N,) optional
    int64_t *frames_out = nullptr;     // (N,) optional
    uint8_t *ok_out = nullptr;         // (N,) optional
    uint8_t *new_proc_out = nullptr;   // (N,) optional
    int64_t *ep_id_out = nullptr;      // (N,) optional
};

struct VecEnvAsyncPollBuffers {
    int32_t *slot_ids_out = nullptr;   // (N,)
    uint8_t *has_step_out = nullptr;   // (N,)
    uint8_t *has_obs_out = nullptr;    // (N,)
    float *obs_out = nullptr;          // (N, n_obs) for rows with has_obs_out
    float *trunc_obs_out = nullptr;    // (N, n_obs) for rows with has_step_out && trunc
    float *rew_out = nullptr;          // (N,)
    uint8_t *term_out = nullptr;       // (N,)
    uint8_t *trunc_out = nullptr;      // (N,)
    float *sr_out = nullptr;           // (N,)
    float *s_out = nullptr;            // (N,)
    int32_t *sector_out = nullptr;     // (N,)
    int32_t *ball_type_out = nullptr;  // (N,)
    int64_t *frames_out = nullptr;     // (N,)
    double *ep_ret_out = nullptr;      // (N,)
    int32_t *ep_steps_out = nullptr;   // (N,)
    uint8_t *ep_end_out = nullptr;     // (N,)
    uint8_t *new_proc_out = nullptr;   // (N,)
    int64_t *ep_id_out = nullptr;      // (N,) step ep_id when has_step else next obs ep_id
    int64_t *next_ep_id_out = nullptr; // (N,) next obs ep_id when has_obs
    uint8_t *past_cp_out = nullptr;    // (N,)
    int64_t *step_frames_out = nullptr; // (N,)
};

class VecEnvPool {
public:
    explicit VecEnvPool(VecEnvConfig cfg);
    ~VecEnvPool();

    VecEnvPool(const VecEnvPool &) = delete;
    VecEnvPool &operator=(const VecEnvPool &) = delete;

    int n_envs() const { return cfg_.n_envs; }
    int obs_size() const { return obs_size_; }
    bool shm_active() const { return shm_map_ != nullptr; }
    const std::string &shm_name() const;

    // Optional pre-built conformal geometry shared across all workers (call before reset_all / step_all).
    void set_conformal_geometry(std::shared_ptr<LevelGeometry> geo);
    void set_start_frames(const std::vector<int64_t> &frames);
    void set_curriculum(const Json &cu_json);
    void set_version(int32_t version);
    std::string drain_events_json();

    void reset_all(const VecEnvResetBuffers &bufs, bool relaunch = true);
    void step_all(const VecEnvStepBuffers &bufs);
    void async_start(bool relaunch = true);
    int32_t async_poll(int32_t min_ready, int32_t coalesce_us, int32_t timeout_ms, const VecEnvAsyncPollBuffers &bufs);
    void async_submit(int32_t count, const int32_t *slot_ids, const int32_t *actions);
    void close();

private:
    enum class Op : uint8_t { NONE = 0, RESET = 1, STEP = 2, STOP = 3, ASYNC_RESET = 4, ASYNC_STEP = 5 };

public:
    struct WorkerSlot;

private:
    void worker_loop(int idx);
    void run_op(Op op);
    void ensure_env(int idx);
    void worker_reset(int idx);
    void worker_step(int idx);
    void worker_async_reset(int idx);
    void worker_async_step(int idx);
    void push_env_runs(int idx);

    struct ReadyItem {
        int idx = 0;
        bool has_step = false;
        bool has_obs = false;
    };

    VecEnvConfig cfg_;
    int obs_size_ = 0;
    std::shared_ptr<ShmMapping> shm_map_;
    std::shared_ptr<TasStarts> starts_;
    StartSampler sampler_;
    std::shared_ptr<LevelGeometry> conformal_geo_;
    std::vector<std::unique_ptr<WorkerSlot>> slots_;
    std::atomic<int32_t> version_{0};

    struct ActiveTag {
        int idx = 0;
        int64_t ep_id = 0;
        Json tag;
    };

    std::mutex events_mu_;
    std::vector<Json> completed_episodes_;
    std::vector<RunSummary> completed_runs_;
    std::vector<ActiveTag> started_tags_;

    std::mutex ready_mu_;
    std::condition_variable ready_cv_;
    std::deque<ReadyItem> ready_q_;
    std::atomic<bool> has_error_{false};

    std::mutex mu_;
    std::condition_variable cv_done_;
    Op op_ = Op::NONE;
    bool reset_relaunch_ = true;
    VecEnvResetBuffers reset_bufs_{};
    VecEnvStepBuffers step_bufs_{};
    std::atomic<int> done_count_{0};
    std::atomic<bool> closed_{false};
};

}  // namespace ballrain
