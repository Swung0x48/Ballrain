// Observation features (a port of ballrain/features.py, f6 / f7 / f8), computed from the raw game state.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ballrain/reach_block.h"
#include "ballrain/branch.h"
#include "ballrain/geometry.h"
#include "ballrain/json.h"
#include "ballrain/path.h"
#include "ballrain/pickups.h"
#include "ballrain/state.h"

namespace ballrain {

constexpr int CONTACT_SLOTS = 4;
constexpr int CONTACT_SLOT_LEN = 8;
constexpr int CONTACT_AGG_LEN = 5;
constexpr int RAIL_SIDE_LEN = 6;
constexpr int PICKUP_SLOTS = 2;
constexpr int PRESSURE_SLOTS = 2;
constexpr int PRESSURE_SLOT_LEN = 7;
constexpr int PRESSURE_AGG_LEN = 5;

struct FeatureConfig {
    std::string version = "f6";
    std::string camera = "orient_ref";
    double pos_scale = 50, vel_scale = 20, angvel_scale = 20;
    bool absolute_position = false;
    int height_grid = 7;
    double height_spacing = 1, height_clip = 5, height_up = 3;
    int fan_dirs = 8;
    double fan_step = 0.25, fan_max = 8;
    std::string fan_rule = "step";
    double fan_step_drop = 0.75, fan_drop = 1, fan_up = 1;
    bool mesh_edge = true;
    double rail_radius = 6;
    std::string path_source = "tas";
    std::string path_dir;  // directory of the L<nn>.npz asset ("" = none configured)
    std::string path_sha256;
    // the learner's pin of its route branch (features.branch_sha256: ballrain.branch_assets' digest of the line, the
    // description with its rules and the drive); the client installs the task's branch pack (assets.branch) and
    // checks it against this
    std::string branch_sha256;
    bool has_branch() const { return !branch_sha256.empty(); }
    std::string branch_dir;  // the optional ball-type diversion (L<nn>.npz + L<nn>.json; "" = off: layout and values unchanged)
    double path_lateral_scale = 10, path_back = 10, path_ahead = 30, path_margin = 20, path_reacquire = 5;
    int waypoints = 3;
    double waypoint_spacing = 5;
    std::vector<double> far_waypoints, ref_speed_at;
    int bodies = 4;
    double body_radius = 60;
    bool dynamic_geometry = true, counters = true, hs_block = true;
    int follower_sources = 4;
    double checkpoint_frames_scale = 10000, clip = 10;
    // f7 (features.FeatureConfig.reach): the fastreach reach block appended after every other entry (core/reach_block)
    bool reach = false;
    std::string reach_version;  // the learner's pin (reach_features.reach_version()); another one is refused
    std::string reach_dir;      // where the fields files are (the client's install of the task's reach assets)
    std::string reach_mech_dir; // directory of reach_mechanism_levels/L<nn>.json
    // f8 & optional post-f8 blocks
    bool contacts() const { return version == "f8"; }
    bool pickups = false;
    double pickup_scale = 20.0;
    std::string placements_dir;  // directory of benchmarks/placements/L<nn>.json
    bool spin = false;
    double spin_vel_fade = 1.0;
    bool orient = false;
    bool pressure = false;
    double pressure_scale = 38.0;
    bool score_counters = true;

    static FeatureConfig from_json(const Json &j);  // the manifest's "features" (unknown keys: Error)
    // the host's view when a feature module computes the features (feature_module_v1): the fields this build knows
    // (the route, the reach fields, the paths), unknown fields and feature versions ignored (the layout is the module's)
    static FeatureConfig host_view(const Json &j);
};

// What compute() learned besides the vector (the parts of the Python info dict the env / rewards read)
struct FeatureInfo {
    bool have_ball = false;
    std::string reach_key;  // the fields key of this step's reach block ("" without one)
    V3 pos{}, vel{};
    std::optional<Projection> path;  // with a branch: path->s = the earned main-line progress
    std::string path_source;
    // the branch follower's view of this step (branch.BranchFollower: pr local_s / branch / ref_elapsed_ms / ...)
    bool has_branch = false, branch = false;
    double local_s = 0, ref_elapsed_ms = 0, ref_remaining_ms = 0;
    bool branch_multi = false;  // wire v2: branch_id ("" on main) and phase (-1 on main) are set
    std::string branch_id;
    int branch_phase = -1;
    bool supported = false;
    std::optional<double> gap;
    std::string surface = "none";
    std::optional<double> edge_fan_min;
    // the route follower's last timing (BranchTiming, when set): filled by the feature module (the env reads its own
    // follower otherwise)
    bool timing_set = false, timing_branch = false;
    double timing_elapsed_ms = 0, timing_remaining_ms = 0;
    // f8 / worker helpers
    V3 lateral_axis{1, 0, 0};
    int n_rail_touch = 0;
    std::optional<double> pickup_dist;
    std::vector<V3> mind_normals;
};

class LevelGeometry {
public:
    LevelGeometry() = default;
    explicit LevelGeometry(const GameTracker &t);
    static std::unique_ptr<LevelGeometry> from_conformal(
        const V3 *tri_A, const V3 *tri_B, const V3 *tri_C, const int64_t *tri_owner, size_t n_tris,
        const V3 *rail_A, const V3 *rail_B, const V3 *rail_C, const int64_t *rail_owner, size_t n_rails,
        const V3 *edge_S0, const V3 *edge_S1, size_t n_edges, uint64_t key);
    TriangleSet tris, rails;
    BoundaryEdges edges;
    uint64_t key = 0;
};

class FeatureExtractor {
public:
    explicit FeatureExtractor(FeatureConfig cfg);
    const FeatureConfig &config() const { return cfg_; }
    const std::vector<std::pair<std::string, int>> &layout() const { return layout_; }
    std::vector<std::string> names() const;
    int size() const { return size_; }
    int offset(const std::string &block) const;
    int try_offset(const std::string &block) const;

    void compute_into(const GameTracker &t, float *out, FeatureInfo *info = nullptr);
    std::vector<float> compute(const GameTracker &t, FeatureInfo *info = nullptr);
    // Optional post-compute adjustments matching EnvConfig.own_camera / EnvConfig.collect_invisible
    void apply_own_camera(float *obs, int quarter) const;
    void apply_collect_invisible(float *obs, int followers) const;
    void set_conformal_geometry(std::shared_ptr<LevelGeometry> geo);
    const LevelGeometry *geometry() const { return geo_.get(); }
    const std::vector<V3> &last_mind_normals() const { return mind_N_; }
    const LevelGeometry &current_geometry(const GameTracker &t) { return geometry(t); }

    void reset_episode() {
        if (follower_) follower_->reset();
        if (branch_) branch_->reset();
    }
    const RouteFollower *branch() const { return branch_.get(); }
    RouteFollower *branch_mut() { return branch_.get(); }
    // the level's reference line for this tracker (loads it and the branch; features.reference_path)
    const ReferencePath *reference_path(const GameTracker &t);

private:
    struct Slices;
    bool needs_asset(const GameTracker &t) const;
    void check_route(const GameTracker &t) const;
    LevelGeometry &geometry(const GameTracker &t);
    void contacts(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos, const V3 &vel,
                  double radius, std::optional<V3> &contact, std::optional<V3> &support,
                  std::vector<V3> &mind_N_out);
    void terrain(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos, double radius,
                 const std::optional<V3> &contact, const std::optional<V3> &support, bool &rail_queried);
    void contact_block(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos, double radius,
                       const std::vector<V3> &mind_N, bool rail_queried);
    void pressure_block(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos);
    void pickup_block(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 *pos);
    void bodies(const GameTracker &t, std::vector<double> &F, const V3 &pos, const V3 &vel);
    double depth_margin(const GameTracker &t, const V3 &pos) const;
    void mind_normals(const GameTracker &t, const V3 &pos, std::vector<V3> &out);

    FeatureConfig cfg_;
    std::vector<std::pair<std::string, int>> layout_;
    std::map<std::string, int> off_;
    int size_ = 0;
    int off_valid_ = -1, off_ball_type_ = -1, off_vel_cam_ = -1, off_vel_path_ = -1, off_speed_ = -1, off_angvel_ = -1;
    int off_cam_yaw_ref_ = -1, off_cam_yaw_ = -1, off_cam_rotating_ = -1, off_pos_world_ = -1;
    int off_geom_contact_ = -1, off_fric_contact_ = -1, off_n_fric_ = -1, off_n_mind_ = -1, off_min_gap_ = -1;
    int off_normal_cam_ = -1, off_surface_ = -1, off_partner_moving_ = -1, off_partner_rail_ = -1, off_rel_vel_partner_ = -1;
    int off_edge_mesh_ = -1, off_edge_fan_ = -1, off_rail_dist_ = -1, off_rail_dir_ = -1, off_heights_ = -1, off_height_hit_ = -1;
    int off_path_progress_ = -1, off_path_remaining_ = -1, off_path_lateral_ = -1, off_path_tangent_cam_ = -1, off_waypoints_ = -1;
    int off_bodies_ = -1, off_lives_ = -1, off_points_ = -1, off_sr_s_ = -1, off_sector_ = -1, off_transforming_ = -1;
    int off_ball_nav_ = -1, off_depth_margin_ = -1;
    int off_followers_ = -1, off_follower_sources_ = -1, off_follower_near_ = -1, off_paused_ = -1, off_since_checkpoint_ = -1;
    int off_far_waypoints_ = -1, off_ref_speed_ = -1, off_reach_ = -1;
    int off_contacts_ = -1, off_contact_agg_ = -1, off_rails_lr_ = -1;
    int off_pickups_ = -1, off_pickups_left_ = -1, off_spin_ = -1, off_spin_vel_ = -1, off_orient_ = -1;
    int off_pressure_ = -1, off_pressure_agg_ = -1;
    V3 right_{1, 0, 0}, fwd_{0, 0, 1};
    // reference path state
    std::shared_ptr<PathAsset> asset_;
    bool asset_loaded_ = false;
    std::shared_ptr<const ReferencePath> path_;
    std::unique_ptr<PathFollower> follower_;
    std::unique_ptr<RouteFollower> branch_;
    std::unique_ptr<ReachBlock> reach_;
    bool have_key_ = false;
    uint64_t key_tracker_ = 0;
    int key_version_ = -1, key_rows_ = -1;
    // geometry cache (one level geometry; rebuilt when the static content changes)
    std::shared_ptr<LevelGeometry> geo_;
    std::shared_ptr<LevelGeometry> conformal_geo_;
    uint64_t geo_tracker_ = 0;
    int geo_version_ = -1;
    // reusable per-step scratch buffers (zero heap allocation in hot path)
    std::vector<double> F_;
    std::vector<V3> Pg_, Pf_, mind_N_;
    std::vector<double> fan_steps_;
    std::vector<int64_t> rq_idx_;
    std::vector<V3> rq_Q_;
    std::vector<double> rq_d_;
    std::vector<V3> dyn_verts_;
    TriangleSet dyn_tris_;
};

}  // namespace ballrain
