// One game process as RL episodes (a port of the parts of ballrain/env.py BallanceEnv a pool task uses: SR mode,
// arrow actions, world actions, held-key re-press, the camera guard, the level-1 intro, per-life respawns).
#pragma once

#include <memory>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ballrain/engine_chain.h"
#include "ballrain/branch.h"
#include "ballrain/features.h"
#include "ballrain/json.h"
#include "ballrain/pickups.h"
#include "ballrain/reward.h"
#include "ballrain/session.h"
#include "ballrain/starts.h"

namespace ballrain {

class FeatureModule;

extern const uint32_t ARROWS9[9];

struct EnvConfig {
    int level = 1;
    float delta = float(1000.0 / 132.0);  // np.float32(delta_ms)
    int action_repeat = 1;
    bool camera_actions = false, world_actions = false;
    std::optional<bool> repress_stale_keys;
    double camera_quarter_tol = 1e-4, camera_turn_grace_ms = 400.0;
    int esc_frames = 4;
    bool mask_keys_while_paused = true;
    uint32_t pause_keys = 0;
    std::optional<int64_t> max_pause_frames = 3000, max_episode_pause_frames = 20000;
    bool per_life = true;
    std::optional<int64_t> max_episode_frames, max_process_frames;
    uint32_t idle_keys = 0;
    bool skip_tutorial = true;
    uint32_t timeout_ms = 30 * 60 * 1000;
    double obs_timeout_s = 300.0, hello_timeout_s = 120.0;
    int sr_tail = 32;
    uint32_t respawn_limit_frames = 20000;
    double body_radius = 60.0;
    bool skip_render = true;
    bool start_check = true;  // compare the hand-over state of a TAS start with the record; relaunch on a mismatch
    int start_retries = 3;
    std::vector<std::pair<int64_t, int64_t>> exclude_starts;  // record frames [lo, hi) never used as start states
    double rest_speed = 0.5;       // at-rest starts: braked until the horizontal speed is below this
    int64_t rest_max_frames = 600;  // the brake's (and by default the drive's) frame limit

    // Native VecEnv / SHM / Track A extensions (optional, backwards-compatible defaults)
    std::shared_ptr<ShmMapping> shm_map;
    int shm_slot = -1;
    uint64_t affinity_mask = 0;
    bool own_camera = false;
    int own_cam_quarter = 0;
    bool collect_invisible = false;
    std::string pickups_dir;
    ZoneWallConfig zone_wall;
    int64_t stall_hard_limit = 0;  // 0 = disabled
    int64_t stall_window = 0;
    double stall_progress = 1.0;

    // Auto-collect & run management extensions (env.py / worker.py)
    bool auto_collect = false;
    bool collect_hold_arrows = false;
    int collect_max_frames = 1200;
    int collect_chunk = 8;
    int collect_margin_frames = 16;
    bool esc_requires_control = true;
    bool has_collect_points = false;
    std::vector<std::pair<int, double>> collect_points;
    std::string copy_name = "hl-00";
    std::string prune = "finish";
    double trace_sample = 0.0;
    bool keep_run_files = false;

    // The manifest's "env" block (ballrain/pool/weights.py ENV_FIELDS). Refuses what this port does not support
    // (camera / Esc / collect actions, HS mode).
    static EnvConfig from_manifest(const Json &env);
};

// info["start"]: how the current episode started
struct StartInfo {
    std::string kind = "tas";  // "tas" (a new process: TAS start k, k = 0 from level load) | "tas_rest" | "respawn" | "level"
    int64_t frame = 0;
    int64_t process_start_frame = 0;
    bool new_process = true;
    int handover_mismatches = 0;
    int64_t drive_frames = 0, rest_frames = 0;
    std::optional<double> branch_s;
    std::string branch_id;  // wire v2: the verified member and phase (env._branch_rest)
    int branch_phase = -1;
    // env._prepare: a failed branch drive relaunches a normal TAS start at the same frame (kind "tas")
    int branch_rest_failures = 0;  // the env's running count (env.branch_rest_failures), set on a fallback start
    std::optional<double> branch_rest_target;
    std::string branch_rest_error;
    std::string source_src;
    std::string source_entry_json;
    std::string copy;
    std::string run_id;
    std::string ball_order;
};

struct LifeMeta {
    int index = 0;
    uint32_t start_frame = 0;
    std::optional<uint32_t> end_frame;
    std::string end_reason;
    std::optional<double> sr_ms_end;
    std::optional<int> points_end;
    std::optional<int> lives_end;
    int64_t steps = 0;
    double reward = 0.0;
};

struct RunSummary {
    std::string run_id;
    std::string copy;
    std::string end_reason;
    std::optional<int64_t> sr_ms;
    int64_t start_frame = 0;
    int64_t frames = 0;
    int lives = 0;
    int deaths = 0;
    std::optional<bool> framelog_match;
    int handover_mismatches = 0;
    std::string invalid;
    std::string ball_order;
    std::string dir;
};

// reward_inputs_v1 (ballrain/pool/server_rewards.py RIN_*): what the reward and its shaping read, per step, so the
// gateway recomputes the training reward with the trainer's own code (no client update for a reward change)
constexpr int RIN_COLS = 17;
enum RinCol { RIN_SR = 0, RIN_S, RIN_CHECKPOINTS, RIN_SECTOR, RIN_BALL_TYPE, RIN_FLAGS, RIN_POS, RIN_POINT = 9,
              RIN_TANGENT = 12, RIN_REF_ELAPSED = 15, RIN_STALL_WIN = 16 };
enum RinFlag : uint32_t { RIN_DIED = 1, RIN_FINISHED = 2, RIN_TERMINATED = 4, RIN_REBASE = 8, RIN_SUPPORTED = 16,
                          RIN_CAM_BAD = 32, RIN_STALL_PEN = 64, RIN_ROUTE_BRANCH = 128, RIN_LEVEL_FINISH = 256,
                          RIN_HAS_POS = 512, RIN_HAS_POINT = 1024 };

struct StepInfo {
    uint32_t frames_done = 0;
    double rin[RIN_COLS] = {};  // env.step: the reward inputs (RinCol); the task runner adds the stall and finish bits
    std::optional<double> sr_ms;
    int sector = 0;
    std::vector<GameTracker::Event> events;
    std::string episode_end;  // "" while the episode goes on
    bool camera_off_quarter = false;
    bool process_ended = false;
    // env._info with a branch: the route's branch / local_s / reference clock, else the branch's last timing
    bool has_branch = false, branch = false;
    bool has_local_s = false;  // local_s comes with a projection only (not with the branch's last timing)
    bool branch_multi = false;  // wire v2 (env._info branch_id / phase)
    std::string branch_id;
    int branch_phase = -1;
    double local_s = 0, ref_elapsed_ms = 0, ref_remaining_ms = 0;
    std::optional<std::string> error;
    FeatureInfo feat;
    double zone_penalty = 0.0;
    double wall_push = 0.0;
    double camera_off_quarter_pen = 0.0;
    std::string zone_terminal_name;
    std::optional<int> points;
    std::optional<int> lives;
};

class BallanceEnv {
public:
    // starts: the task's start record (nullptr: starts from level load without a record); start_frame: k (0 = from
    // level load), one of starts->valid when > 0 (an at-rest start with a drive target: any hand-over state, excluded
    // ranges too). reward: the manifest's reward (env.step's reward). rest: every process starts at rest after k.
    BallanceEnv(EnvConfig cfg, FeatureConfig features, EngineConfig engine, std::string run_root,
                StreamWriter *rec = nullptr, const TasStarts *starts = nullptr, int64_t start_frame = 0,
                RewardConfig reward = RewardConfig(), std::optional<RestStart> rest = std::nullopt);
    ~BallanceEnv();

    const std::vector<uint32_t> &actions() const { return actions_; }
    FeatureExtractor &features() { return fx_; }
    // feature_module_v1: the features from this module (fed the session's records; before the first start). The env
    // keeps its own extractor for the static route data (rules, the rest start's drive), not for the features
    void use_module(FeatureModule *m);
    const BranchRules &branch_rules() const { return branch_rules_; }
    Session *session() { return sess_.get(); }
    bool after_death() const { return after_death_; }
    const StartInfo &start_info() const { return start_; }
    int64_t ep_frames() const { return ep_frames_; }
    int64_t ep_steps() const { return ep_steps_; }
    Reward &reward() { return reward_; }
    const Reward &reward() const { return reward_; }
    const EnvConfig &config() const { return cfg_; }
    // pool tasks: the digest every session of this env feeds (reset at each launch)
    void set_digest(EngineDigest *d) { digest_ = d; }
    void set_sampler(const StartSampler *sampler, uint64_t seed);
    void set_start_frame(int64_t k) { start_frame_ = k; }
    const PickupState *pickups() const { return pickups_.get(); }
    const ZoneWallTracker &zone_wall() const { return zone_wall_; }
    void record_life_end(const std::string &reason, int64_t steps, double ret);
    std::vector<RunSummary> drain_runs();

    // A new process (or, after a death in a per-life run, the respawn in the same one). relaunch=false: when the
    // process ended (e.g. GameOver during the respawn), returns nullopt instead of starting another.
    std::optional<std::vector<float>> reset(bool relaunch = true, StepInfo *info = nullptr,
                                            bool force_new_process = false);
    bool reset_into(float *obs_out, bool relaunch = true, StepInfo *info = nullptr,
                    bool force_new_process = false);
    // info.reward: the env's reward of this step (rewards.Reward + the camera-guard penalty)
    std::vector<float> step(int action, bool &terminated, bool &truncated, StepInfo &info, double *reward = nullptr);
    void step_into(int action, float *obs_out, bool &terminated, bool &truncated, StepInfo &info,
                   double *reward = nullptr);
    void close();

    uint64_t processes = 0;

private:
    void start_process();
    int launch_checked(int64_t k);  // launch with the hand-over check and its retries; the mismatch count
    int branch_rest_failures_ = 0;
    bool launch(int64_t k);  // one process brought to control; false: the hand-over differs from the record
    bool handover_ok(int64_t k) const;
    void init_held(int64_t k);
    void drive(const RestStart &r, const BranchRules &rules = BranchRules());
    void brake(const BranchRules &rules = BranchRules());
    BranchRules branch_rules_;  // the installed branch's rules (env.branch_rules), the defaults without a branch
    void branch_rest(double station, const std::string &branch_id);
    const BranchRules &rest_rules(const std::string &branch_id);  // env._rules_for_rest
    std::string rest_branch_id_;  // the verified member / phase of the last branch_rest (StartInfo)
    int rest_branch_phase_ = -1;
    BranchRules rest_rules_cache_;
    void intro();
    void finish_process(const std::string &reason = "");
    std::vector<float> features(StepInfo *info);
    void features_into(float *obs_out, StepInfo *info);
    std::optional<int> cam_quarter() const;
    double camera_dev() const;
    bool camera_off_quarter() const;
    void invalidate_held();
    void set_held(uint32_t keys);
    uint32_t stale(uint32_t keys) const;
    std::string esc(uint32_t hold = 0);
    bool esc_allowed() const;
    bool collect_point_reached() const;
    std::string collect_macro(uint32_t hold = 0);
    bool pause_budget_spent() const;

    EnvConfig cfg_;
    EngineConfig eng_;
    std::string run_root_;
    StreamWriter *rec_;
    FeatureExtractor fx_;
    FeatureModule *module_ = nullptr;
    std::unique_ptr<StreamWriter> module_rec_;  // the records to the module (and on to the caller's rec_, if any)
    std::vector<uint32_t> actions_;
    std::unique_ptr<Session> sess_;
    bool repress_;
    bool after_death_ = false;
    int64_t ep_steps_ = 0, ep_frames_ = 0, ep_pause_frames_ = 0;
    uint32_t held_ = 0;
    std::optional<int> press_q_[4];  // per arrow bit: the camera quarter when it went down (nullopt = stale)
    bool press_known_[4] = {false, false, false, false};
    double ms_since_turn_;
    const TasStarts *starts_;
    const StartSampler *sampler_ = nullptr;
    std::mt19937_64 start_rng_{1};
    std::mt19937_64 trace_rng_{99992};
    int64_t start_frame_;
    std::optional<RestStart> rest_;
    Reward reward_;
    std::shared_ptr<PickupState> pickups_;
    ZoneWallTracker zone_wall_;
    StallTracker stall_;
    std::optional<double> prev_s_;
    StartInfo start_;
    EngineDigest *digest_ = nullptr;
    std::set<int> collected_sectors_;
    std::string cur_run_id_, cur_out_dir_, cur_invalid_;
    bool cur_trace_ = false;
    int cur_handover_mismatches_ = 0;
    int64_t cur_process_start_frame_ = 0;
    std::vector<LifeMeta> lives_;
    std::vector<RunSummary> finished_runs_;
};

// env.world_to_camera_keys
uint32_t world_to_camera_keys(uint32_t keys, const float cam_matrix[12]);

}  // namespace ballrain
