// TAS start states of a pool task (ballrain/curriculum.py TasStarts, read from the pool's starts pack:
// ballrain/pool/task.py export_starts_pack / install_starts_pack).
#pragma once

#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "ballrain/json.h"
#include "ballrain/wire.h"

namespace ballrain {

// An at-rest start after the hand-over at the start frame (protocol TASK "rest"; env.py _drive / _brake): with a target,
// drive the ball to (x, z) within max_frames (default rest_max_frames), then brake it below rest_speed
struct RestStart {
    bool drive = false;
    double x = 0.0, z = 0.0;
    std::optional<int64_t> max_frames;
    // the stone branch's at-rest start (env._branch_rest): replay <branch_dir>/drive.npz's verified key stream from the
    // prefix frame through the trafo to this arc length of the branch line, drive onto it and brake
    std::optional<double> branch_s;
    std::string branch_id;  // wire v2: the member (TASK.rest.branch_id; "" = the unique legacy member)
    static std::optional<RestStart> from_json(const Json *rest);  // nullptr / null: no at-rest start
};

struct StartState {  // TasStarts.expected(k)
    int64_t frame, sector, checkpoints, points, lives;
    double sr_double;
    std::array<double, 3> pos;
};

struct RecordPickup {
    int64_t frame = 0;
    std::string name;
};

class TasStarts {
public:
    // Checks the pack as install_starts_pack does (file sha256 = expect_sha, array names / dtypes / dimensions,
    // finiteness, meta schema, version, lengths, increasing start frames); Error on any problem.
    static TasStarts load_pack(const std::string &path, const std::string &expect_sha);
    // the env's TasStarts(record, camera_tol, camera_grace_ms) then exclude(exclude_starts)
    void apply_camera_filter(double tol, double grace_ms);
    void exclude(const std::vector<std::pair<int64_t, int64_t>> &ranges);

    std::optional<size_t> index_of(int64_t k) const;
    std::optional<StartState> expected(int64_t k) const;
    std::vector<Frame> prefix(int64_t k) const;
    int64_t nearest_valid(int64_t k) const;
    int64_t nearest_any(int64_t k) const;
    int spawn_quarter() const;
    double tas_igt(int64_t k) const;
    std::optional<double> tas_cross(int sector) const;
    std::optional<int64_t> tas_cross_frame(int sector) const;

    std::string record, record_sha256;
    int level = 1;
    std::vector<Frame> frames;  // the record's frames
    // the kept start frames (after the camera filter and exclude)
    std::vector<int64_t> valid, sector, points, lives, checkpoints;
    std::vector<double> sr_double;
    std::vector<std::array<double, 3>> pos;
    std::optional<int64_t> levelfinish_frame;
    double sr_final = 0;  // NaN when unknown
    int64_t control_frame = 0;  // first valid frame before camera filter (own_camera.spawn_quarter)
    std::vector<int8_t> camera_quarter;
    std::vector<float> camera_dev;
    std::vector<RecordPickup> record_pickups;

private:
    struct Arrays {
        std::vector<int64_t> valid, sector, points, lives, checkpoints;
        std::vector<double> sr_double;
        std::vector<std::array<double, 3>> pos;
    };
    void restrict(const std::vector<bool> &mask);
    std::optional<Arrays> all_;  // before exclude (expected() knows the excluded frames' state)
};

struct CurriculumConfig {
    int64_t start_back = 1500;
    int64_t step = 1000;
    int64_t band = 1500;
    double recent = 0.7;
    double advance_at = 0.5;
    int min_episodes = 20;
    double p_level_start = 0.1;
    double weighted = 0.0;
    int64_t bin_frames = 2000;
    double bin_floor = 0.05;

    static CurriculumConfig from_json(const Json &j);
};

struct RestStartEntry {
    int64_t lo = 0, hi = 0;
    bool has_target = false;
    double x = 0.0, z = 0.0, jitter = 0.0;
    std::optional<int64_t> max_frames;
    std::optional<double> branch_s;
    std::string branch_id;
    bool branch_move = false;
    std::string entry_json;
};

struct StartDrawSpec {
    int64_t frame = 0;
    std::optional<RestStart> rest;
    std::string source_src;         // "" | "curriculum" | "rehearse" | "rest"
    std::string source_entry_json;  // JSON string of source entry (e.g. "[lo, hi]")
    std::string entry_context = "ordinary";
};

// Thread-safe ReverseCurriculum + rehearse_starts + rehearse_always + rest_starts sampler (matches
// ballrain/curriculum.py + ballrain/env.py:_draw_start).
class StartSampler {
public:
    StartSampler() = default;
    void configure(std::shared_ptr<const TasStarts> starts, const Json &cfg_json);
    void update_curriculum(const Json &cu_json);
    int64_t frontier() const;
    StartDrawSpec draw(std::mt19937_64 &rng, int64_t fixed_start_frame = 0) const;

private:
    int64_t snap(int64_t k) const;
    int64_t bin_of(int64_t k) const;
    void parse_rehearse_rest(const Json &j, bool overwrite);

    mutable std::mutex mu_;
    std::shared_ptr<const TasStarts> starts_;
    std::vector<int64_t> valid_cu_;
    bool has_curriculum_ = false;
    CurriculumConfig cu_cfg_;
    int64_t frontier_ = 0;
    std::map<int64_t, double> bin_fail_;
    std::vector<std::pair<int64_t, int64_t>> rehearse_starts_;
    std::vector<std::pair<int64_t, int64_t>> rehearse_always_;
    double p_rehearse_ = 0.0;
    bool rehearse_behind_frontier_ = false;
    std::vector<RestStartEntry> rest_starts_;
    double p_rest_ = 0.0;
};

}  // namespace ballrain
