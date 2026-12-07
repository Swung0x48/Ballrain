// The env's reward (ballrain/rewards.py) plus worker-side zone_wall and stall tracking (ballrain/train/worker.py).
#pragma once

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "ballrain/geometry.h"
#include "ballrain/json.h"
#include "ballrain/state.h"

namespace ballrain {

struct RewardConfig {
    double gamma = 0.99, progress_weight = 0.1, time_weight = 1.0, finish_bonus = 10.0, death_penalty = 5.0;
    double shaping_weight = 0.0, backward_scale = 1.0;
    bool hold_unsupported = true;
    double death_refund = 1.0, checkpoint_bonus = 0.0;
    bool pay_jumps = true;
    // pickup / SR-with-pickups fields
    double pickup_weight = 0.0;
    bool pickup_death_life = true;
    bool pending_followers_as_points = false;
    double pickup_shaping = 0.0, pickup_shaping_range = 30.0;
    // optional lane / key_switch / s3 terms
    double s3_lane_rate = 0.0, s3_paper_cost = 0.0;
    double lane_weight = 0.0, lane_width = 0.5;
    double lane_s[2] = {0.0, 0.0};
    double key_switch_cost = 0.0;
    double key_switch_s[2] = {0.0, 0.0};
    static RewardConfig from_json(const Json &j);  // the manifest's "reward"; Error unless mode "sr"
};

class Reward {
public:
    explicit Reward(RewardConfig c) : cfg(c) {}
    void begin(const GameTracker &t, std::optional<double> s);
    void begin(const GameTracker &t, std::optional<double> s, std::optional<double> pickup_dist);
    // rewards.Reward.step: the reward of one env step (terms summed in the Python order)
    double step(const GameTracker &t, std::optional<double> s, bool died, bool finished, bool terminal, bool rebase,
                std::optional<bool> supported);
    double step(const GameTracker &t, std::optional<double> s, bool died, bool finished, bool terminal, bool rebase,
                std::optional<bool> supported, std::optional<double> pickup_dist,
                const V3 *pos = nullptr, const V3 *proj_point = nullptr, const V3 *proj_tangent = nullptr,
                bool on_branch = false, std::optional<int> action = std::nullopt);

    RewardConfig cfg;
    std::optional<double> s;
    double held = 0, sector_paid = 0, total = 0;
    std::optional<double> sr;
    int checkpoints = 0;
    int points = 0, lives = 0;
    bool have_points = false;
    double pk_phi = 0.0;
    bool s3_paper_paid = false;
    std::optional<double> lane_s_max;
    double lane_held = 0.0;
    std::optional<int> prev_action;
    std::map<std::string, double> terms;

private:
    double pk_phi_val(std::optional<double> d) const;
};

// Worker-side penalty zones & unclimbable wall push (worker.py: in_zone, _zone_wall, wall_push_hit)
struct PenaltyZone {
    std::string name;
    bool is_contact_zone = false;
    // box zone
    double box[4] = {};  // xmin, xmax, zmin, zmax
    double y_below = 0.0;
    bool has_speed_below = false;
    double speed_below = 0.0;
    // contact zone
    int rail_touches = 0;
    double s_range[2] = {};
    // shared
    double penalty = 1.5;
    bool terminal = false;
    bool wall_push = false;
    int min_steps = 1;
};

struct ZoneWallConfig {
    std::vector<PenaltyZone> zones;
    double zone_rearm = 1.0;
    double wall_push_rate = 0.0;
    bool wall_push_everywhere = false;
    double wall_gap = 0.1;
    double wall_max_ny = 0.5;
    double wall_min_rise = 2.0;
    double wall_push_cos = 0.5;
    double wall_max_progress = 2.0;
    static ZoneWallConfig from_json(const Json &j);
};

class ZoneWallTracker {
public:
    explicit ZoneWallTracker(ZoneWallConfig cfg = {}) : cfg_(std::move(cfg)) {}
    void reset();
    // Evaluate zones & wall_push for the step just taken. Sets zone_terminal if a terminal zone fired.
    double step(const GameTracker &t, const TriangleSet &static_tris, const std::vector<V3> &mind_normals,
                int n_rail_touch, std::optional<double> s_before, std::optional<double> s_after,
                uint32_t keys, bool world_actions, double dt_s, bool &zone_terminal, std::string *term_name = nullptr,
                double *zone_pen_out = nullptr, double *wall_push_out = nullptr);
    const std::map<std::string, int> &zone_counts() const { return zone_counts_; }

private:
    ZoneWallConfig cfg_;
    std::map<std::string, bool> zone_in_;
    std::map<std::string, int> zone_run_;
    std::map<std::string, int> zone_counts_;
    struct SpeedState { bool seen_out = false; int slow = 0; bool has_prev = false; V3 prev{}; };
    std::map<std::string, SpeedState> zone_speed_;
};

// Worker-side stall clock (worker.py: stall_age)
class StallTracker {
public:
    void reset(std::optional<double> s0, bool branch);
    int64_t update(int64_t frame, std::optional<double> s, bool branch, std::optional<double> speed,
                   double progress, std::optional<double> pause_speed, int64_t hard_limit, int64_t window,
                   double rules_stall_pause_speed = 3.0);

private:
    double mark_s_ = -1e18;
    int64_t mark_frame_ = 0;
    int64_t move_frame_ = 0;
    bool stall_branch_ = false;
};

}  // namespace ballrain
