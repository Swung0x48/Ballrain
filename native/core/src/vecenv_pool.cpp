#include "ballrain/vecenv_pool.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>

#include "platform.h"

namespace ballrain {

namespace {

uint8_t encode_ep_end(const std::string &s) {
    if (s.empty()) return EP_NONE;
    if (s == "BallOff") return EP_BALL_OFF;
    if (s == "LevelFinish") return EP_LEVEL_FINISH;
    if (s == "GameOver") return EP_GAME_OVER;
    if (s == "camera_off_quarter") return EP_CAMERA_OFF_QUARTER;
    return EP_TRUNCATED;
}

std::string unique_shm_name(const std::string &prefix) {
    static std::atomic<uint32_t> counter{0};
    uint32_t c = counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream os;
    os << (prefix.empty() ? "br_vec" : prefix) << "_" << platform::self_pid() << "_" << c;
    return os.str();
}

}  // namespace

const std::string &VecEnvPool::shm_name() const {
    static const std::string empty;
    return shm_map_ ? shm_map_->name() : empty;
}

VecEnvPool::VecEnvPool(VecEnvConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.n_envs <= 0) throw Error("VecEnvPool n_envs must be > 0");

    // Probe obs_size cleanly without allocating full pool yet.
    {
        FeatureExtractor probe(cfg_.feat_cfg);
        obs_size_ = probe.size();
    }

    if (!cfg_.starts_pack_path.empty()) {
        starts_ = std::make_shared<TasStarts>(TasStarts::load_pack(cfg_.starts_pack_path, cfg_.starts_pack_sha256));
    }

    if (cfg_.use_shm) {
        try {
            shm_map_ = ShmMapping::create(unique_shm_name(cfg_.shm_prefix), uint32_t(cfg_.n_envs),
                                          cfg_.shm_slot_stride);
        } catch (...) {
            // Graceful fallback to TCP SocketChannel when SHM creation fails.
            shm_map_.reset();
        }
    }

    slots_.reserve(size_t(cfg_.n_envs));
    for (int i = 0; i < cfg_.n_envs; ++i) {
        auto s = std::make_unique<WorkerSlot>();
        s->index = i;
        slots_.push_back(std::move(s));
    }
    for (int i = 0; i < cfg_.n_envs; ++i) {
        slots_[size_t(i)]->thread = std::thread(&VecEnvPool::worker_loop, this, i);
    }
}

VecEnvPool::~VecEnvPool() { close(); }

void VecEnvPool::set_conformal_geometry(std::shared_ptr<LevelGeometry> geo) {
    conformal_geo_ = std::move(geo);
    for (auto &s : slots_) {
        if (s->env && conformal_geo_) s->env->features().set_conformal_geometry(conformal_geo_);
    }
}

void VecEnvPool::set_start_frames(const std::vector<int64_t> &frames) {
    bool changed = (cfg_.start_frames != frames);
    cfg_.start_frames = frames;
    if (changed) {
        for (auto &s : slots_) {
            if (s->env) s->env->close(), s->env.reset();
        }
    }
}

void VecEnvPool::ensure_env(int idx) {
    auto &slot = *slots_[size_t(idx)];
    if (slot.env) return;

    EnvConfig ec = cfg_.env_cfg;
    ec.shm_map = shm_map_;
    ec.shm_slot = shm_map_ ? idx : -1;
    ec.affinity_mask = cfg_.affinity_mask;

    EngineConfig eng = cfg_.eng_cfg;
    if (size_t(idx) < cfg_.env_roots.size() && !cfg_.env_roots[size_t(idx)].empty()) {
        eng.root = cfg_.env_roots[size_t(idx)];
    }

    std::string root = cfg_.run_root.empty() ? "." : cfg_.run_root;
    std::string env_run_root = root + "/env_" + std::to_string(idx);
    platform::make_dirs(env_run_root);

    int64_t sf = 0;
    if (!cfg_.start_frames.empty()) sf = cfg_.start_frames[size_t(idx) % cfg_.start_frames.size()];

    auto env = std::make_unique<BallanceEnv>(ec, cfg_.feat_cfg, eng, env_run_root, nullptr,
                                             starts_ ? starts_.get() : nullptr, sf, cfg_.rew_cfg, std::nullopt);
    if (conformal_geo_) env->features().set_conformal_geometry(conformal_geo_);
    slot.env = std::move(env);
}

void VecEnvPool::worker_reset(int idx) {
    ensure_env(idx);
    BallanceEnv &env = *slots_[size_t(idx)]->env;
    float *obs = reset_bufs_.obs_out + size_t(idx) * size_t(obs_size_);
    StepInfo info;
    bool ok = env.reset_into(obs, reset_relaunch_, &info);
    if (reset_bufs_.ok_out) reset_bufs_.ok_out[idx] = ok ? 1 : 0;
    if (reset_bufs_.new_proc_out) reset_bufs_.new_proc_out[idx] = env.start_info().new_process ? 1 : 0;
    if (ok && env.session()) {
        const GameTracker &t = env.session()->tracker();
        if (reset_bufs_.sector_out) reset_bufs_.sector_out[idx] = int32_t(t.sector());
        if (reset_bufs_.ball_type_out) reset_bufs_.ball_type_out[idx] = int32_t(t.ball_type());
        if (reset_bufs_.frames_out) reset_bufs_.frames_out[idx] = int64_t(env.session()->frames_done());
    } else {
        if (reset_bufs_.sector_out) reset_bufs_.sector_out[idx] = 0;
        if (reset_bufs_.ball_type_out) reset_bufs_.ball_type_out[idx] = 0;
        if (reset_bufs_.frames_out) reset_bufs_.frames_out[idx] = 0;
    }
}

void VecEnvPool::worker_step(int idx) {
    BallanceEnv &env = *slots_[size_t(idx)]->env;
    float *obs = step_bufs_.obs_out + size_t(idx) * size_t(obs_size_);
    int action = int(step_bufs_.actions[idx]);
    bool terminated = false, truncated = false;
    StepInfo info;
    double rew = 0.0;
    env.step_into(action, obs, terminated, truncated, info, &rew);

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    if (step_bufs_.rew_out) step_bufs_.rew_out[idx] = float(rew);
    if (step_bufs_.term_out) step_bufs_.term_out[idx] = terminated ? 1 : 0;
    if (step_bufs_.trunc_out) step_bufs_.trunc_out[idx] = truncated ? 1 : 0;
    if (step_bufs_.sr_out) step_bufs_.sr_out[idx] = info.sr_ms ? float(*info.sr_ms) : nan_f;
    if (step_bufs_.s_out) step_bufs_.s_out[idx] = info.feat.path ? float(info.feat.path->s) : nan_f;
    if (step_bufs_.sector_out) step_bufs_.sector_out[idx] = int32_t(info.sector);
    if (step_bufs_.ball_type_out) {
        int bt = env.session() ? env.session()->tracker().ball_type() : 0;
        step_bufs_.ball_type_out[idx] = int32_t(bt);
    }
    if (step_bufs_.frames_out) step_bufs_.frames_out[idx] = int64_t(info.frames_done);
    if (step_bufs_.ep_ret_out) step_bufs_.ep_ret_out[idx] = env.reward().total;
    if (step_bufs_.ep_steps_out) step_bufs_.ep_steps_out[idx] = int32_t(env.ep_steps());
    if (step_bufs_.ep_end_out) step_bufs_.ep_end_out[idx] = encode_ep_end(info.episode_end);

    uint8_t new_proc = 0;
    if ((terminated || truncated) && cfg_.auto_reset) {
        if (step_bufs_.trunc_obs_out) {
            float *tobs = step_bufs_.trunc_obs_out + size_t(idx) * size_t(obs_size_);
            std::memcpy(tobs, obs, size_t(obs_size_) * sizeof(float));
        }
        StepInfo rinfo;
        env.reset_into(obs, true, &rinfo);
        new_proc = env.start_info().new_process ? 1 : 0;
        // Note: reward/term/trunc/ep_end/sr/s describe the step JUST completed;
        // obs_out holds the reset observation for the next step (standard Gym/SB3 VecEnv contract).
    }
    if (step_bufs_.new_proc_out) step_bufs_.new_proc_out[idx] = new_proc;
}

void VecEnvPool::worker_loop(int idx) {
    if (cfg_.affinity_mask != 0) platform::set_current_thread_affinity(cfg_.affinity_mask);

    uint64_t seen = 0;
    for (;;) {
        Op op = Op::NONE;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return epoch_ != seen || closed_.load(std::memory_order_acquire); });
            if (epoch_ != seen) {
                seen = epoch_;
                op = op_;
            } else {
                op = Op::STOP;
            }
        }
        if (op == Op::STOP) break;

        slots_[size_t(idx)]->error.clear();
        try {
            if (op == Op::RESET) worker_reset(idx);
            else if (op == Op::STEP) worker_step(idx);
        } catch (const std::exception &e) {
            slots_[size_t(idx)]->error = e.what();
        } catch (...) {
            slots_[size_t(idx)]->error = "unknown native VecEnvPool worker error";
        }

        if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == cfg_.n_envs) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_done_.notify_one();
        }
    }
    // Tear down worker's BallanceEnv cleanly on the worker thread before exit.
    if (slots_[size_t(idx)]->env) {
        slots_[size_t(idx)]->env->close();
        slots_[size_t(idx)]->env.reset();
    }
}

void VecEnvPool::run_op(Op op) {
    if (closed_.load(std::memory_order_acquire)) throw Error("VecEnvPool is closed");
    {
        std::lock_guard<std::mutex> lk(mu_);
        done_count_.store(0, std::memory_order_relaxed);
        op_ = op;
        ++epoch_;
    }
    cv_work_.notify_all();

    // Short pause-spin then CV wait for minimal dispatch overhead at 10-50k SPS.
    for (int i = 0; i < 400; ++i) {
        if (done_count_.load(std::memory_order_acquire) >= cfg_.n_envs) break;
        platform::cpu_pause();
    }
    if (done_count_.load(std::memory_order_acquire) < cfg_.n_envs) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return done_count_.load(std::memory_order_acquire) >= cfg_.n_envs; });
    }

    for (int i = 0; i < cfg_.n_envs; ++i) {
        if (!slots_[size_t(i)]->error.empty()) {
            throw Error("worker " + std::to_string(i) + ": " + slots_[size_t(i)]->error);
        }
    }
}

void VecEnvPool::reset_all(const VecEnvResetBuffers &bufs, bool relaunch) {
    if (!bufs.obs_out) throw Error("VecEnvPool::reset_all requires obs_out");
    reset_bufs_ = bufs;
    reset_relaunch_ = relaunch;
    run_op(Op::RESET);
}

void VecEnvPool::step_all(const VecEnvStepBuffers &bufs) {
    if (!bufs.actions || !bufs.obs_out) throw Error("VecEnvPool::step_all requires actions and obs_out");
    step_bufs_ = bufs;
    run_op(Op::STEP);
}

void VecEnvPool::close() {
    bool expected = false;
    if (!closed_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        op_ = Op::STOP;
        ++epoch_;
    }
    cv_work_.notify_all();
    for (auto &s : slots_) {
        if (s && s->thread.joinable()) s->thread.join();
    }
    if (shm_map_) shm_map_.reset();
}

}  // namespace ballrain
