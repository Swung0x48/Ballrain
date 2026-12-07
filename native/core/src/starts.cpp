#include "ballrain/starts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>

#include "ballrain/npz.h"
#include "ballrain/sha256.h"

namespace ballrain {

static const size_t MAX_ASSET_BYTES = 64 * 1024 * 1024;
static const int STARTS_VERSION = 1;

TasStarts TasStarts::load_pack(const std::string &path, const std::string &expect_sha) {
    Bytes file;
    if (!read_file(path, file)) throw Error("cannot read starts pack " + path);
    if (file.size() > MAX_ASSET_BYTES) throw Error("starts pack too large");
    if (Sha256::hex(file) != expect_sha) throw Error("starts pack sha256 differs from " + expect_sha.substr(0, 12));
    auto z = load_npz_bytes(file);
    // _STARTS_ARRAYS: name -> (dtype, ndim)
    static const std::map<std::string, std::pair<std::string, size_t>> spec = {
        {"record_frames", {"[('delta', '<f4'), ('keys', '<u4')]", 1}}, {"starts_version", {"<i8", 0}},
        {"starts_frames_done", {"<i8", 1}}, {"starts_sector", {"<i8", 1}}, {"starts_sr_double", {"<f8", 1}},
        {"starts_points", {"<i8", 1}}, {"starts_lives", {"<i8", 1}}, {"starts_pos", {"<f8", 2}},
        {"starts_checkpoints", {"<i8", 1}}, {"starts_levelfinish_frame", {"<i8", 0}}, {"starts_sr_final", {"<f8", 0}},
        {"camera_quarter", {"|i1", 1}}, {"camera_dev", {"<f4", 1}}, {"meta_json", {"|u1", 1}}};
    if (z.size() != spec.size()) throw Error("starts pack: unexpected / missing arrays");
    for (auto &kv : spec) {
        auto it = z.find(kv.first);
        if (it == z.end()) throw Error("starts pack: missing " + kv.first);
        if (it->second.descr != kv.second.first || it->second.shape.size() != kv.second.second)
            throw Error("starts pack: " + kv.first + " has dtype " + it->second.descr);
    }
    TasStarts s;
    Json m = Json::parse(z.at("meta_json").data, 4);
    if (m.get_string("format", "") != "ballrain-pool-starts/1") throw Error("starts pack: format");
    s.record = m.at("record").as_string();
    s.record_sha256 = m.at("record_sha256").as_string();
    s.level = int(m.at("level").as_int());
    if (z.at("starts_version").ints()[0] != STARTS_VERSION) throw Error("starts pack version");
    const NpyArray &rf = z.at("record_frames");
    size_t nf = size_t(rf.count());
    if (rf.data.size() != nf * 8) throw Error("starts pack: record frames size");
    s.frames.resize(nf);
    for (size_t i = 0; i < nf; ++i) std::memcpy(&s.frames[i].delta, rf.data.data() + 8 * i, 4), std::memcpy(&s.frames[i].keys, rf.data.data() + 8 * i + 4, 4);
    s.valid = z.at("starts_frames_done").ints();
    s.sector = z.at("starts_sector").ints();
    s.points = z.at("starts_points").ints();
    s.lives = z.at("starts_lives").ints();
    s.checkpoints = z.at("starts_checkpoints").ints();
    s.sr_double = z.at("starts_sr_double").f64();
    auto pos = z.at("starts_pos").f64();
    size_t n = s.valid.size();
    if (s.sector.size() != n || s.points.size() != n || s.lives.size() != n || s.checkpoints.size() != n ||
        s.sr_double.size() != n || z.at("starts_pos").shape != std::vector<int64_t>{int64_t(n), 3})
        throw Error("starts pack: lengths");
    for (size_t i = 0; i < n; ++i) s.pos.push_back({pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]});
    for (double v : s.sr_double)
        if (!std::isfinite(v)) throw Error("starts pack: non-finite sr_double");
    for (double v : pos)
        if (!std::isfinite(v)) throw Error("starts pack: non-finite pos");
    for (float v : z.at("camera_dev").f32())
        if (!std::isfinite(v)) throw Error("starts pack: non-finite camera_dev");
    if (n == 0 || s.valid[0] < 0 || s.valid[n - 1] > int64_t(nf)) throw Error("starts pack: start frames outside the record");
    for (size_t i = 1; i < n; ++i)
        if (s.valid[i] <= s.valid[i - 1]) throw Error("starts pack: start frames not increasing");
    int64_t lf = z.at("starts_levelfinish_frame").ints()[0];
    if (lf >= 0) s.levelfinish_frame = lf;
    s.sr_final = z.at("starts_sr_final").f64()[0];
    for (auto q : z.at("camera_quarter").ints()) s.camera_quarter.push_back(int8_t(q));
    s.camera_dev = z.at("camera_dev").f32();
    if (s.camera_quarter.size() != s.camera_dev.size()) throw Error("starts pack: camera shapes");
    s.control_frame = s.valid.empty() ? 0 : s.valid[0];
    return s;
}

void TasStarts::restrict(const std::vector<bool> &mask) {
    Arrays a;
    for (size_t i = 0; i < valid.size(); ++i)
        if (mask[i]) {
            a.valid.push_back(valid[i]), a.sector.push_back(sector[i]), a.points.push_back(points[i]);
            a.lives.push_back(lives[i]), a.checkpoints.push_back(checkpoints[i]), a.sr_double.push_back(sr_double[i]);
            a.pos.push_back(pos[i]);
        }
    valid = a.valid, sector = a.sector, points = a.points, lives = a.lives, checkpoints = a.checkpoints;
    sr_double = a.sr_double, pos = a.pos;
}

void TasStarts::apply_camera_filter(double tol, double grace_ms) {
    // ms = float(np.median(frames["delta"])) (float32 median: the mean of the two middle values in float32)
    std::vector<float> d;
    for (auto &f : frames) d.push_back(f.delta);
    float ms = 1000.0f / 264.0f;
    if (!d.empty()) {
        std::sort(d.begin(), d.end());
        size_t n = d.size();
        ms = n % 2 ? d[n / 2] : (d[n / 2 - 1] + d[n / 2]) / 2.0f;
    }
    double msd = d.empty() ? 1000.0 / 264.0 : double(ms);
    int64_t grace_frames = int64_t(grace_ms / msd);
    // camera_ok
    size_t nk = frames.size();
    std::vector<int64_t> last(nk);
    int64_t cur = -1000000000;
    bool prev_turn = false;
    for (size_t i = 0; i < nk; ++i) {
        uint32_t k = frames[i].keys;
        bool turn = (k & KEY_SHIFT) && (k & (KEY_LEFT | KEY_RIGHT));
        if (turn && !prev_turn) cur = std::max<int64_t>(cur, int64_t(i));
        prev_turn = turn;
        last[i] = cur;
    }
    float ftol = float(tol);  // numpy compares the float32 dev array with the scalar in float32
    std::vector<bool> ok(valid.size());
    size_t dropped = 0;
    for (size_t i = 0; i < valid.size(); ++i) {
        int64_t k = valid[i];
        float dv = 0.0f;
        if (!camera_dev.empty()) dv = camera_dev[size_t(std::min<int64_t>(std::max<int64_t>(k, 0), int64_t(camera_dev.size()) - 1))];
        bool recent = false;
        if (nk) recent = (k - last[size_t(std::min<int64_t>(std::max<int64_t>(k - 1, 0), int64_t(nk) - 1))]) <= grace_frames;
        ok[i] = dv <= ftol || recent;
        dropped += !ok[i];
    }
    if (dropped) restrict(ok);
}

void TasStarts::exclude(const std::vector<std::pair<int64_t, int64_t>> &ranges) {
    if (ranges.empty()) return;
    std::vector<bool> keep(valid.size(), true);
    for (size_t i = 0; i < valid.size(); ++i)
        for (auto &r : ranges)
            if (valid[i] >= r.first && valid[i] < r.second) keep[i] = false;
    if (!all_) all_ = Arrays{valid, sector, points, lives, checkpoints, sr_double, pos};
    restrict(keep);
}

std::optional<size_t> TasStarts::index_of(int64_t k) const {
    auto it = std::lower_bound(valid.begin(), valid.end(), k);
    if (it == valid.end() || *it != k) return std::nullopt;
    return size_t(it - valid.begin());
}

std::optional<StartState> TasStarts::expected(int64_t k) const {
    auto mk = [&](const std::vector<int64_t> &v, const std::vector<int64_t> &sec, const std::vector<int64_t> &cps,
                  const std::vector<int64_t> &pts, const std::vector<int64_t> &lv, const std::vector<double> &sr,
                  const std::vector<std::array<double, 3>> &p) -> std::optional<StartState> {
        auto it = std::lower_bound(v.begin(), v.end(), k);
        if (it == v.end() || *it != k) return std::nullopt;
        size_t i = size_t(it - v.begin());
        return StartState{k, sec[i], cps[i], pts[i], lv[i], sr[i], p[i]};
    };
    if (auto s = mk(valid, sector, checkpoints, points, lives, sr_double, pos)) return s;
    if (all_) return mk(all_->valid, all_->sector, all_->checkpoints, all_->points, all_->lives, all_->sr_double, all_->pos);
    return std::nullopt;
}

std::vector<Frame> TasStarts::prefix(int64_t k) const {
    return std::vector<Frame>(frames.begin(), frames.begin() + std::min<int64_t>(k, int64_t(frames.size())));
}

int64_t TasStarts::nearest_valid(int64_t k) const {
    if (k <= 0 || valid.empty()) return 0;
    size_t i = size_t(std::lower_bound(valid.begin(), valid.end(), k) - valid.begin());
    if (i >= valid.size()) i = valid.size() - 1;
    size_t j = i > 0 ? i - 1 : 0;
    return std::abs(valid[i] - k) <= std::abs(valid[j] - k) ? valid[i] : valid[j];
}

int64_t TasStarts::nearest_any(int64_t k) const {
    const auto &v = all_ ? all_->valid : valid;
    if (k <= 0 || v.empty()) return 0;
    size_t i = size_t(std::lower_bound(v.begin(), v.end(), k) - v.begin());
    if (i >= v.size()) i = v.size() - 1;
    size_t j = i > 0 ? i - 1 : 0;
    return std::abs(v[i] - k) <= std::abs(v[j] - k) ? v[i] : v[j];
}

int TasStarts::spawn_quarter() const {
    if (camera_quarter.empty()) throw Error("own_camera: start record has no camera quarters");
    size_t idx = size_t(std::min<int64_t>(std::max<int64_t>(control_frame, 0), int64_t(camera_quarter.size()) - 1));
    int q = int(camera_quarter[idx]);
    if (q < 0) throw Error("own_camera: the start record has no camera at its first start frame");
    return q;
}

double TasStarts::tas_igt(int64_t k) const {
    if (valid.empty()) return 0.0;
    int64_t i = int64_t(std::lower_bound(valid.begin(), valid.end(), k) - valid.begin());
    i = std::min<int64_t>(std::max<int64_t>(i, 0), int64_t(valid.size()) - 1);
    return sr_double[size_t(i)];
}

std::optional<double> TasStarts::tas_cross(int sector_no) const {
    if (sector_no == 0) return sr_final;
    for (size_t i = 0; i < sector.size(); ++i)
        if (sector[i] == sector_no) return sr_double[i];
    return std::nullopt;
}

std::optional<int64_t> TasStarts::tas_cross_frame(int sector_no) const {
    for (size_t i = 0; i < sector.size(); ++i)
        if (sector[i] == sector_no) return valid[i];
    return std::nullopt;
}

std::optional<RestStart> RestStart::from_json(const Json *r) {
    if (!r || r->is_null()) return std::nullopt;
    RestStart s;
    const Json &t = r->at("target");
    if (!t.is_null()) {
        if (t.items().size() != 2) throw Error("task rest.target must be [x, z]");
        s.drive = true, s.x = t.at(size_t(0)).as_double(), s.z = t.at(size_t(1)).as_double();
    }
    if (const Json *b = r->find("branch_s"); b && !b->is_null()) {
        if (s.drive) throw Error("task rest: a target or branch_s, not both");
        s.branch_s = b->as_double();
    }
    if (const Json *id = r->find("branch_id"); id && !id->is_null()) {
        if (!s.branch_s) throw Error("task rest: branch_id needs branch_s");
        s.branch_id = id->as_string();
    }
    if (const Json *m = r->find("max_frames"); m && !m->is_null()) {
        s.max_frames = m->as_int();
        if (*s.max_frames < 1) throw Error("task rest.max_frames");
    }
    return s;
}

// ---------------------------------------------------------------------------------------------- Curriculum & StartSampler

static void merge_cu_fields(const Json &j, CurriculumConfig &c) {
    if (const Json *v = j.find("start_back"); v && !v->is_null()) c.start_back = v->as_int();
    if (const Json *v = j.find("step"); v && !v->is_null()) c.step = v->as_int();
    if (const Json *v = j.find("band"); v && !v->is_null()) c.band = v->as_int();
    if (const Json *v = j.find("recent"); v && !v->is_null()) c.recent = v->as_double();
    if (const Json *v = j.find("advance_at"); v && !v->is_null()) c.advance_at = v->as_double();
    if (const Json *v = j.find("min_episodes"); v && !v->is_null()) c.min_episodes = int(v->as_int());
    if (const Json *v = j.find("p_level_start"); v && !v->is_null()) c.p_level_start = v->as_double();
    if (const Json *v = j.find("weighted"); v && !v->is_null()) c.weighted = v->as_double();
    if (const Json *v = j.find("bin_frames"); v && !v->is_null()) c.bin_frames = v->as_int();
    if (const Json *v = j.find("bin_floor"); v && !v->is_null()) c.bin_floor = v->as_double();
}

CurriculumConfig CurriculumConfig::from_json(const Json &j) {
    CurriculumConfig c;
    if (j.is_object()) merge_cu_fields(j, c);
    return c;
}

static int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

int64_t StartSampler::snap(int64_t k) const {
    if (valid_cu_.empty()) return 0;
    size_t i = size_t(std::lower_bound(valid_cu_.begin(), valid_cu_.end(), k) - valid_cu_.begin());
    if (i >= valid_cu_.size()) i = valid_cu_.size() - 1;
    return valid_cu_[i];
}

int64_t StartSampler::bin_of(int64_t k) const {
    if (valid_cu_.empty()) return 0;
    int64_t bf = std::max<int64_t>(cu_cfg_.bin_frames, 1);
    return floor_div(k - valid_cu_[0], bf);
}

void StartSampler::parse_rehearse_rest(const Json &j, bool overwrite) {
    auto parse_ranges = [](const Json *arr) {
        std::vector<std::pair<int64_t, int64_t>> out;
        if (!arr || !arr->is_array()) return out;
        for (const auto &it : arr->items()) {
            if (it.is_array() && it.items().size() >= 2)
                out.emplace_back(it.at(size_t(0)).as_int(), it.at(size_t(1)).as_int());
        }
        return out;
    };
    if (const Json *v = j.find("rehearse_starts")) {
        if (v->is_null()) { if (overwrite) rehearse_starts_.clear(); }
        else rehearse_starts_ = parse_ranges(v);
    }
    if (const Json *v = j.find("rehearse_always")) {
        if (v->is_null()) { if (overwrite) rehearse_always_.clear(); }
        else rehearse_always_ = parse_ranges(v);
    }
    if (const Json *v = j.find("p_rehearse"); v && !v->is_null()) p_rehearse_ = v->as_double();
    if (const Json *v = j.find("rehearse_behind_frontier"); v && !v->is_null())
        rehearse_behind_frontier_ = v->as_bool();
    if (const Json *v = j.find("p_rest"); v && !v->is_null()) p_rest_ = v->as_double();
    if (const Json *v = j.find("rest_starts")) {
        if (v->is_null()) {
            if (overwrite) rest_starts_.clear();
        } else if (v->is_array()) {
            rest_starts_.clear();
            for (const auto &e : v->items()) {
                if (!e.is_array() || e.items().size() < 2) continue;
                RestStartEntry re;
                re.lo = e.at(size_t(0)).as_int();
                re.hi = e.at(size_t(1)).as_int();
                re.entry_json = e.dump(false);
                if (e.items().size() == 3 && e.at(size_t(2)).is_object()) {
                    const Json &d = e.at(size_t(2));
                    if (const Json *bs = d.find("branch_s"); bs && !bs->is_null()) re.branch_s = bs->as_double();
                    re.branch_id = d.get_string("id", "");
                    re.branch_move = d.get_bool("branch_move", false);
                } else if (e.items().size() >= 5) {
                    re.has_target = true;
                    re.x = e.at(size_t(2)).as_double();
                    re.z = e.at(size_t(3)).as_double();
                    re.jitter = e.at(size_t(4)).as_double();
                    if (e.items().size() >= 6 && !e.at(size_t(5)).is_null()) re.max_frames = e.at(size_t(5)).as_int();
                }
                rest_starts_.push_back(std::move(re));
            }
        }
    }
}

void StartSampler::configure(std::shared_ptr<const TasStarts> starts, const Json &cfg_json) {
    std::lock_guard<std::mutex> lk(mu_);
    starts_ = std::move(starts);
    valid_cu_.clear();
    if (starts_) valid_cu_ = starts_->valid;
    has_curriculum_ = false;
    cu_cfg_ = CurriculumConfig();
    frontier_ = 0;
    bin_fail_.clear();
    rehearse_starts_.clear();
    rehearse_always_.clear();
    p_rehearse_ = 0.0;
    rehearse_behind_frontier_ = false;
    rest_starts_.clear();
    p_rest_ = 0.0;

    if (!cfg_json.is_object()) return;
    parse_rehearse_rest(cfg_json, true);

    if (const Json *cuj = cfg_json.find("curriculum"); cuj && cuj->is_object()) {
        has_curriculum_ = true;
        if (valid_cu_.empty()) throw Error("curriculum requires non-empty TasStarts");
        cu_cfg_ = CurriculumConfig::from_json(*cuj);
        if (const Json *cfg_sub = cuj->find("config"); cfg_sub && cfg_sub->is_object())
            merge_cu_fields(*cfg_sub, cu_cfg_);
        int64_t last = valid_cu_.back();
        frontier_ = snap(last - cu_cfg_.start_back);
        if (const Json *fv = cuj->find("frontier"); fv && !fv->is_null()) frontier_ = snap(fv->as_int());
        if (const Json *bf = cuj->find("bin_fail"); bf && bf->is_object()) {
            for (const auto &kv : bf->members()) bin_fail_[std::stoll(kv.first)] = kv.second.as_double();
        }
    }
}

void StartSampler::update_curriculum(const Json &cu_json) {
    if (!cu_json.is_object()) return;
    std::lock_guard<std::mutex> lk(mu_);
    parse_rehearse_rest(cu_json, false);
    if (const Json *cfg_sub = cu_json.find("config"); cfg_sub && cfg_sub->is_object()) {
        has_curriculum_ = true;
        merge_cu_fields(*cfg_sub, cu_cfg_);
    }
    merge_cu_fields(cu_json, cu_cfg_);
    if (const Json *fv = cu_json.find("frontier"); fv && !fv->is_null()) {
        has_curriculum_ = true;
        if (!valid_cu_.empty()) frontier_ = snap(fv->as_int());
        else frontier_ = fv->as_int();
    }
    if (const Json *bf = cu_json.find("bin_fail"); bf && bf->is_object()) {
        bin_fail_.clear();
        for (const auto &kv : bf->members()) {
            if (!kv.second.is_null()) bin_fail_[std::stoll(kv.first)] = kv.second.as_double();
        }
    }
}

int64_t StartSampler::frontier() const {
    std::lock_guard<std::mutex> lk(mu_);
    return frontier_;
}

StartDrawSpec StartSampler::draw(std::mt19937_64 &rng, int64_t fixed_start_frame) const {
    std::lock_guard<std::mutex> lk(mu_);
    StartDrawSpec out;
    if (!starts_) return out;

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto rand_int = [&](int64_t lo, int64_t hi_incl) -> int64_t {
        if (lo >= hi_incl) return lo;
        return std::uniform_int_distribution<int64_t>(lo, hi_incl)(rng);
    };

    const size_t n_reh = rehearse_starts_.size();
    const size_t n_tot = n_reh + rehearse_always_.size();
    if (n_tot > 0 && p_rehearse_ > 0.0 && u01(rng) < p_rehearse_) {
        size_t j = size_t(rand_int(0, int64_t(n_tot) - 1));
        const auto &orig = j < n_reh ? rehearse_starts_[j] : rehearse_always_[j - n_reh];
        int64_t lo = orig.first, hi = orig.second;
        bool always = j >= n_reh;
        if (rehearse_behind_frontier_ && !always && has_curriculum_ && lo > 0) lo = std::max(lo, frontier_);
        if (lo <= hi) {
            out.source_src = "rehearse";
            out.source_entry_json = "[" + std::to_string(orig.first) + "," + std::to_string(orig.second) + "]";
            out.entry_context = "drill";
            out.frame = starts_->nearest_valid(rand_int(lo, hi));
            return out;
        }
    }

    if (!rest_starts_.empty() && p_rest_ > 0.0 && u01(rng) < p_rest_) {
        size_t j = size_t(rand_int(0, int64_t(rest_starts_.size()) - 1));
        const RestStartEntry &e = rest_starts_[j];
        out.source_src = "rest";
        out.source_entry_json = e.entry_json;
        out.entry_context = "drill";
        int64_t raw_k = rand_int(e.lo, e.hi);
        RestStart r;
        if (e.branch_s) {
            r.branch_s = e.branch_s;
            r.branch_id = e.branch_id;
            out.rest = r;
            out.frame = e.branch_move ? e.lo : starts_->nearest_any(raw_k);
            return out;
        }
        if (e.has_target) {
            std::uniform_real_distribution<double> ujit(-e.jitter, e.jitter);
            r.drive = true;
            r.x = e.x + ujit(rng);
            r.z = e.z + ujit(rng);
            r.max_frames = e.max_frames;
            out.rest = r;
            out.frame = starts_->nearest_any(raw_k);
            return out;
        }
        out.rest = r;
        out.frame = starts_->nearest_valid(raw_k);
        return out;
    }

    if (has_curriculum_ && !valid_cu_.empty()) {
        out.source_src = "curriculum";
        bool at_start = (frontier_ <= valid_cu_[0]);
        if (at_start && u01(rng) < cu_cfg_.p_level_start) {
            out.frame = 0;
            return out;
        }
        size_t lo = size_t(std::lower_bound(valid_cu_.begin(), valid_cu_.end(), frontier_) - valid_cu_.begin());
        if (cu_cfg_.weighted > 0.0 && u01(rng) < cu_cfg_.weighted) {
            int64_t b0 = bin_of(frontier_);
            int64_t b1 = bin_of(valid_cu_.back());
            if (b1 >= b0) {
                size_t n = size_t(b1 - b0 + 1);
                double floor_p = std::min(cu_cfg_.bin_floor, 1.0 / double(n));
                std::vector<double> fail(n, 1.0);
                double tot = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    auto it = bin_fail_.find(b0 + int64_t(i));
                    if (it != bin_fail_.end()) fail[i] = it->second;
                    tot += fail[i];
                }
                std::vector<double> probs(n);
                for (size_t i = 0; i < n; ++i) {
                    double rest_p = tot > 0.0 ? (fail[i] / tot) : (1.0 / double(n));
                    probs[i] = floor_p + (1.0 - double(n) * floor_p) * rest_p;
                }
                std::discrete_distribution<size_t> bdist(probs.begin(), probs.end());
                int64_t b = b0 + int64_t(bdist(rng));
                int64_t base = valid_cu_[0];
                int64_t bf = std::max<int64_t>(cu_cfg_.bin_frames, 1);
                int64_t lo_val = std::max(frontier_, base + b * bf);
                int64_t hi_val = base + (b + 1) * bf;
                size_t blo = size_t(std::lower_bound(valid_cu_.begin(), valid_cu_.end(), lo_val) - valid_cu_.begin());
                size_t bhi = size_t(std::lower_bound(valid_cu_.begin(), valid_cu_.end(), hi_val) - valid_cu_.begin());
                if (bhi > blo) {
                    out.frame = valid_cu_[size_t(rand_int(int64_t(blo), int64_t(bhi) - 1))];
                    return out;
                }
            }
        }
        size_t hi = (u01(rng) < cu_cfg_.recent)
                        ? size_t(std::upper_bound(valid_cu_.begin(), valid_cu_.end(), frontier_ + cu_cfg_.band) -
                                 valid_cu_.begin())
                        : valid_cu_.size();
        hi = std::max(hi, lo + 1);
        hi = std::min(hi, valid_cu_.size());
        if (lo >= valid_cu_.size()) lo = valid_cu_.size() - 1;
        out.frame = valid_cu_[size_t(rand_int(int64_t(lo), int64_t(hi) - 1))];
        return out;
    }

    out.frame = fixed_start_frame > 0 ? starts_->nearest_valid(fixed_start_frame) : 0;
    return out;
}

}  // namespace ballrain
