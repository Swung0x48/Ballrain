#include "ballrain/vecenv_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>

#include "platform.h"

namespace ballrain {

namespace {

constexpr double PI = 3.141592653589793;

uint8_t encode_ep_end(const std::string &s) {
    if (s.empty()) return EP_NONE;
    if (s == "BallOff") return EP_BALL_OFF;
    if (s == "LevelFinish") return EP_LEVEL_FINISH;
    if (s == "GameOver") return EP_GAME_OVER;
    if (s == "camera_off_quarter") return EP_CAMERA_OFF_QUARTER;
    if (s == "stall") return EP_STALL;
    if (s == "cap") return EP_CAP;
    if (s == "zone_terminal") return EP_ZONE_TERMINAL;
    if (s == "slow_fail") return EP_SLOW_FAIL;
    if (s == "gate_truncate") return EP_GATE_TRUNCATE;
    if (s == "error") return EP_ERROR;
    return EP_TRUNCATED;
}

std::string unique_shm_name(const std::string &prefix) {
    static std::atomic<uint32_t> counter{0};
    uint32_t c = counter.fetch_add(1, std::memory_order_relaxed);
    std::ostringstream os;
    os << (prefix.empty() ? "br_vec" : prefix) << "_" << platform::self_pid() << "_" << c;
    return os.str();
}

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

struct GateDef {
    std::string name;
    bool has_boxes = false;
    std::vector<std::array<double, 5>> boxes;
    std::array<double, 3> center{};
    double radius = 2.0;
    double min_speed = 0.0;
    bool has_heading = false;
    double heading = 0.0;
    double heading_tol = 180.0;
    double bonus = 0.0;
};

struct ProbeDef {
    std::string name;
    double box[4] = {};
};

struct WorkerCounterSpec {
    bool any = false;
    int i_lives = -1, i_sr = -1, i_points = -1;
    bool has_lives = false, has_sr = false, has_pt = false;
    std::vector<double> lives_values;
    std::vector<double> lives_weights;
    double sr_lo = 0.0, sr_hi = 0.0;
    double pt_lo = 0.0, pt_hi = 0.0;
};

struct CounterOp {
    int index = -1;
    bool set = false;
    double value = 0.0;
};

struct WorkerRolloutCfg {
    int wid = 0;
    std::vector<std::string> copy_names;
    double cap_mult = 2.5;
    double cap_extra_s = 10.0;
    double stall_s = 10.0;
    std::optional<double> respawn_stall_s;
    double stall_progress = 5.0;
    bool stall_terminal = false;
    double stall_extra = 0.0;
    bool stall_compensate = false;
    std::optional<double> stall_speed;
    double stall_max_s = 15.0;
    double gamma = 0.997;
    bool zone_stall_exempt = false;
    std::vector<GateDef> gates;
    std::vector<ProbeDef> route_probes;
    double split_k = 0.0;
    double split_min_ref_s = 5.0;
    double split_rest_allow_s = 1.0;
    std::vector<std::array<double, 3>> split_extra;
    bool has_slow_fail = false;
    double slow_fail_lag_s = 0.0;
    bool has_slow_fail_penalty = false;
    double slow_fail_penalty = 0.0;
    double slow_fail_min_ref_s = 0.0;
    bool has_rail_gate = false;
    double rail_gate_s = 0.0;
    int64_t rail_gate_below = 4000;
    bool rail_gate_follow_frontier = false;
    std::vector<int> rail_gate_sectors;
    double p_early_respawn = 1.0;
    bool respawn_level_starts = false;
    int skip_respawn_from_sector = 0;
    bool start_tags = false;
    WorkerCounterSpec counter_spec;
};

WorkerRolloutCfg parse_worker_cfg(const Json &w, const FeatureConfig &fc) {
    WorkerRolloutCfg c;
    if (!w.is_object()) return c;
    c.wid = int(w.get_int("wid", 0));
    if (const Json *cn = w.find("copy_names"); cn && cn->is_array()) {
        for (const auto &it : cn->items()) c.copy_names.push_back(it.as_string());
    }
    c.cap_mult = w.get_double("cap_mult", c.cap_mult);
    c.cap_extra_s = w.get_double("cap_extra_s", c.cap_extra_s);
    c.stall_s = w.get_double("stall_s", c.stall_s);
    if (const Json *v = w.find("respawn_stall_s"); v && !v->is_null()) c.respawn_stall_s = v->as_double();
    c.stall_progress = w.get_double("stall_progress", c.stall_progress);
    c.stall_terminal = w.get_bool("stall_terminal", c.stall_terminal);
    c.stall_extra = w.get_double("stall_extra", c.stall_extra);
    c.stall_compensate = w.get_bool("stall_compensate", c.stall_compensate);
    if (const Json *v = w.find("stall_speed"); v && !v->is_null()) c.stall_speed = v->as_double();
    c.stall_max_s = w.get_double("stall_max_s", c.stall_max_s);
    c.gamma = w.get_double("gamma", c.gamma);
    c.zone_stall_exempt = w.get_bool("zone_stall_exempt", c.zone_stall_exempt);
    c.split_k = w.get_double("split_k", c.split_k);
    c.split_min_ref_s = w.get_double("split_min_ref_s", c.split_min_ref_s);
    c.split_rest_allow_s = w.get_double("split_rest_allow_s", c.split_rest_allow_s);
    if (const Json *se = w.find("split_extra"); se && se->is_array()) {
        for (const auto &e : se->items()) {
            if (e.is_array() && e.items().size() >= 3) {
                c.split_extra.push_back(
                    {e.at(size_t(0)).as_double(), e.at(size_t(1)).as_double(), e.at(size_t(2)).as_double()});
            }
        }
    }
    if (const Json *sf = w.find("slow_fail"); sf && sf->is_object() && !sf->members().empty()) {
        c.has_slow_fail = true;
        c.slow_fail_lag_s = sf->at("lag_s").as_double();
        c.slow_fail_min_ref_s = sf->get_double("min_ref_s", 0.0);
        if (const Json *p = sf->find("penalty"); p && !p->is_null()) {
            c.has_slow_fail_penalty = true;
            c.slow_fail_penalty = std::abs(p->as_double());
        }
    }
    if (const Json *rg = w.find("rail_gate"); rg && rg->is_object() && !rg->members().empty()) {
        c.has_rail_gate = true;
        c.rail_gate_s = rg->at("s").as_double();
        c.rail_gate_below = rg->get_int("below", 4000);
        c.rail_gate_follow_frontier = rg->get_bool("follow_frontier", false);
        if (const Json *sec = rg->find("sector"); sec && !sec->is_null()) {
            if (sec->is_array()) {
                for (const auto &x : sec->items()) c.rail_gate_sectors.push_back(int(x.as_int()));
            } else {
                c.rail_gate_sectors.push_back(int(sec->as_int()));
            }
        }
    }
    if (const Json *gs = w.find("gates"); gs && gs->is_object()) {
        for (const auto &kv : gs->members()) {
            GateDef gd;
            gd.name = kv.first;
            const Json &g = kv.second;
            if (const Json *bx = g.find("boxes"); bx && bx->is_array()) {
                gd.has_boxes = true;
                for (const auto &b : bx->items()) {
                    std::array<double, 5> arr{};
                    for (size_t k = 0; k < 5 && k < b.items().size(); ++k) arr[k] = b.at(k).as_double();
                    gd.boxes.push_back(arr);
                }
            } else if (const Json *ctr = g.find("center"); ctr && ctr->is_array() && ctr->items().size() >= 3) {
                for (size_t k = 0; k < 3; ++k) gd.center[k] = ctr->at(k).as_double();
            }
            gd.radius = g.get_double("radius", 2.0);
            gd.min_speed = g.get_double("min_speed", 0.0);
            if (const Json *hd = g.find("heading"); hd && !hd->is_null()) {
                gd.has_heading = true;
                gd.heading = hd->as_double();
            }
            gd.heading_tol = g.get_double("heading_tol", 180.0);
            gd.bonus = g.get_double("bonus", 0.0);
            c.gates.push_back(std::move(gd));
        }
    }
    if (const Json *rp = w.find("route_probes"); rp && rp->is_object()) {
        for (const auto &kv : rp->members()) {
            if (kv.second.is_array() && kv.second.items().size() >= 4) {
                ProbeDef pd;
                pd.name = kv.first;
                for (size_t k = 0; k < 4; ++k) pd.box[k] = kv.second.at(k).as_double();
                c.route_probes.push_back(std::move(pd));
            }
        }
    }
    c.p_early_respawn = w.get_double("p_early_respawn", c.p_early_respawn);
    c.respawn_level_starts = w.get_bool("respawn_level_starts", c.respawn_level_starts);
    c.skip_respawn_from_sector = int(w.get_int("skip_respawn_from_sector", c.skip_respawn_from_sector));
    c.start_tags = w.get_bool("start_tags", c.start_tags);

    if (const Json *cr = w.find("counter_rand"); cr && cr->is_object() && !cr->members().empty()) {
        FeatureExtractor probe(fc);
        c.counter_spec.i_lives = probe.try_offset("lives");
        c.counter_spec.i_sr = probe.try_offset("sr_s");
        c.counter_spec.i_points = probe.try_offset("points");
        if (const Json *l = cr->find("lives"); l && l->is_object() && c.counter_spec.i_lives >= 0) {
            for (const auto &v : l->at("values").items()) c.counter_spec.lives_values.push_back(v.as_double());
            if (!c.counter_spec.lives_values.empty()) {
                c.counter_spec.has_lives = true;
                const Json *pj = l->find("p");
                if (pj && pj->is_array() && pj->items().size() == c.counter_spec.lives_values.size()) {
                    for (const auto &v : pj->items()) c.counter_spec.lives_weights.push_back(v.as_double());
                } else {
                    c.counter_spec.lives_weights.assign(c.counter_spec.lives_values.size(),
                                                        1.0 / double(c.counter_spec.lives_values.size()));
                }
            }
        }
        if (const Json *sr = cr->find("sr_s"); sr && sr->is_array() && sr->items().size() >= 2 &&
            c.counter_spec.i_sr >= 0) {
            c.counter_spec.sr_lo = sr->at(size_t(0)).as_double();
            c.counter_spec.sr_hi = sr->at(size_t(1)).as_double();
            c.counter_spec.has_sr = true;
        }
        if (const Json *pt = cr->find("points"); pt && pt->is_array() && pt->items().size() >= 2 &&
            c.counter_spec.i_points >= 0) {
            c.counter_spec.pt_lo = pt->at(size_t(0)).as_double();
            c.counter_spec.pt_hi = pt->at(size_t(1)).as_double();
            c.counter_spec.has_pt = true;
        }
        c.counter_spec.any = c.counter_spec.has_lives || c.counter_spec.has_sr || c.counter_spec.has_pt;
    }
    return c;
}

struct SplitRec {
    int sector = 0;
    double t_agent = 0.0, t_ref = 0.0, bonus = 0.0;
};

struct WorkerEpisode {
    int64_t ep_id = 0;
    std::string kind = "tas";
    int64_t start_frame = 0;
    int64_t process_start_frame = 0;
    int start_sector = 0;
    double start_sr_ms = 0.0;
    int32_t version_start = 0;
    std::string run_id;
    std::string copy;
    std::string ball_order;
    bool new_process = false;
    std::optional<int64_t> cap_frames;
    std::optional<bool> cap_branch;
    std::string source_src;
    std::string source_entry_json;

    std::optional<double> s0;
    int max_sector = 0;
    int max_sector_seen = 0;
    double ret = 0.0;
    int64_t steps = 0;
    int64_t jumps = 0;
    int64_t actions[9] = {};
    std::map<std::string, double> terms;

    std::set<std::string> gates_hit;
    std::set<std::string> probes_seen;
    std::string last_probe;

    bool has_seg = false;
    double seg_agent = 0.0, seg_ref = 0.0;
    std::optional<int64_t> seg_k0;
    std::optional<double> split_lag, split_ref;
    std::vector<SplitRec> splits;

    StallTracker stall;
    std::vector<CounterOp> cr_ops;
};

}  // namespace

struct AsyncStepOut {
    std::vector<float> trunc_obs;
    float rew = 0.0f;
    uint8_t term = 0;
    uint8_t trunc = 0;
    uint8_t ep_end = 0;
    uint8_t new_proc = 0;
    uint8_t past_cp = 0;
    float sr = 0.0f;
    float s = 0.0f;
    int32_t sector = 0;
    int32_t ball_type = 0;
    int32_t ep_steps = 0;
    int64_t frames = 0;
    int64_t ep_id = 0;
    int64_t step_frames = 0;
    double ep_ret = 0.0;
};

struct AsyncObsOut {
    std::vector<float> obs;
    int32_t sector = 0;
    int32_t ball_type = 0;
    int64_t frames = 0;
    int64_t ep_id = 0;
    uint8_t ok = 0;
    uint8_t new_proc = 0;
};

struct StepWriteTarget {
    float *obs = nullptr;
    float *trunc_obs = nullptr;
    float *rew = nullptr;
    uint8_t *term = nullptr;
    uint8_t *trunc = nullptr;
    float *sr = nullptr;
    float *s = nullptr;
    int32_t *sector = nullptr;
    int32_t *ball_type = nullptr;
    int64_t *frames = nullptr;
    double *ep_ret = nullptr;
    int32_t *ep_steps = nullptr;
    uint8_t *ep_end = nullptr;
    uint8_t *new_proc = nullptr;
    int64_t *ep_id = nullptr;
    uint8_t *past_cp = nullptr;
    int64_t *step_frames = nullptr;
};

struct VecEnvPool::WorkerSlot {
    int index = 0;
    std::unique_ptr<BallanceEnv> env;
    std::thread thread;
    std::string error;
    int64_t ep_seq = 0;
    WorkerEpisode ep;
    std::mt19937_64 respawn_rng{1};
    std::mt19937_64 counter_rng{1};
    std::mutex slot_mu;
    std::condition_variable slot_cv;
    uint64_t slot_epoch = 0;
    VecEnvPool::Op slot_op = VecEnvPool::Op::NONE;
    int32_t pending_action = 0;
    bool pending_relaunch = true;
    AsyncStepOut step_out;
    AsyncObsOut obs_out;
};

// Static helpers operating on WorkerRolloutCfg / TasStarts
static std::optional<int64_t> compute_cap_frames(const WorkerRolloutCfg &wc, const TasStarts *starts,
                                                 const StartInfo &si, const StepInfo &info, double delta_ms) {
    if (info.has_branch) {
        double budget = (info.ref_elapsed_ms + info.ref_remaining_ms) * wc.cap_mult;
        return int64_t((budget + 1000.0 * wc.cap_extra_s) / delta_ms);
    }
    if (!starts || starts->valid.empty()) return std::nullopt;
    int64_t lf = (starts->levelfinish_frame && *starts->levelfinish_frame) ? *starts->levelfinish_frame
                                                                           : starts->valid.back();
    double rec_ms = std::isfinite(starts->sr_final)
                        ? starts->sr_final / double(std::max<int64_t>(lf - starts->valid[0], 1))
                        : (1000.0 / 264.0);
    int64_t k = 0;
    if (si.kind == "respawn") {
        auto cf = starts->tas_cross_frame(info.sector);
        k = cf ? *cf : starts->valid[0];
    } else {
        k = si.frame;
    }
    double rem_ms = double(std::max<int64_t>(lf - k, 0)) * rec_ms;
    return int64_t((wc.cap_mult * rem_ms + 1000.0 * wc.cap_extra_s) / delta_ms);
}

static void init_split_start(WorkerEpisode &ep, const WorkerRolloutCfg &wc, const TasStarts *starts,
                             const StepInfo &info) {
    ep.has_seg = false;
    ep.split_lag.reset();
    ep.split_ref.reset();
    if ((wc.split_k == 0.0 && !wc.has_slow_fail) || !starts || starts->valid.empty()) return;
    if (info.has_branch) {
        ep.has_seg = true;
        ep.seg_agent = ep.start_sr_ms;
        ep.seg_ref = info.ref_elapsed_ms;
        ep.seg_k0.reset();
        return;
    }
    if (ep.kind == "tas_rest" && ep.start_frame > 0 && !starts->index_of(ep.start_frame)) {
        ep.has_seg = false;
        return;
    }
    std::optional<double> ref;
    if (ep.kind == "tas" && ep.start_frame > 0) ref = starts->tas_igt(ep.start_frame);
    else if (ep.kind == "tas_rest") ref = starts->tas_igt(ep.start_frame) - 1000.0 * wc.split_rest_allow_s;
    else if (ep.kind == "respawn") {
        auto c = starts->tas_cross(ep.start_sector);
        if (c) ref = *c - 1000.0 * wc.split_rest_allow_s;
    } else {
        ref = starts->tas_cross(1);
    }
    std::optional<int64_t> k0;
    if (ep.kind == "respawn") k0 = starts->tas_cross_frame(ep.start_sector);
    else k0 = ep.start_frame > 0 ? ep.start_frame : starts->valid[0];
    if (ref) {
        ep.has_seg = true;
        ep.seg_agent = ep.start_sr_ms;
        ep.seg_ref = *ref;
        ep.seg_k0 = k0;
    }
}

static double eval_split_bonus(WorkerEpisode &ep, const WorkerRolloutCfg &wc, const TasStarts *starts,
                               const StepInfo &info, bool finished) {
    ep.split_lag.reset();
    ep.split_ref.reset();
    if (!ep.has_seg || (wc.split_k == 0.0 && !wc.has_slow_fail)) return 0.0;
    int sec = finished ? 0 : info.sector;
    std::optional<double> end_ref = info.has_branch ? std::optional<double>(info.ref_elapsed_ms)
                                                    : (starts ? starts->tas_cross(sec) : std::nullopt);
    if (!end_ref || !info.sr_ms) return 0.0;
    double sr = *info.sr_ms;
    double t_agent = (sr - ep.seg_agent) / 1000.0;
    double t_ref = (*end_ref - ep.seg_ref) / 1000.0;
    std::optional<int64_t> end_frame;
    if (sec) end_frame = starts ? starts->tas_cross_frame(sec) : std::nullopt;
    else if (starts && starts->levelfinish_frame && *starts->levelfinish_frame) end_frame = *starts->levelfinish_frame;
    else end_frame = int64_t(1000000000);
    for (const auto &e : wc.split_extra) {
        if (ep.seg_k0 && end_frame && double(*ep.seg_k0) < e[0] && double(*end_frame) >= e[1]) t_ref += e[2];
    }
    double k = wc.split_k;
    double b = 0.0;
    if (k != 0.0) {
        b = k * (t_ref - t_agent) / std::max(t_ref, wc.split_min_ref_s);
        b = std::min(std::max(b, -k), k);
    }
    ep.splits.push_back({sec ? sec : 99, t_agent, t_ref, b});
    ep.seg_agent = sr;
    ep.seg_ref = *end_ref;
    ep.seg_k0 = end_frame;
    ep.split_lag = t_agent - t_ref;
    ep.split_ref = t_ref;
    return b;
}

static double eval_gates(WorkerEpisode &ep, const WorkerRolloutCfg &wc, const double pos[3], const double vel[3]) {
    double bonus = 0.0;
    for (const GateDef &g : wc.gates) {
        if (ep.gates_hit.count(g.name)) continue;
        if (g.has_boxes) {
            bool any = false;
            for (const auto &b : g.boxes) {
                if (b[0] <= pos[0] && pos[0] <= b[1] && b[2] <= pos[2] && pos[2] <= b[3] && pos[1] > b[4]) {
                    any = true;
                    break;
                }
            }
            if (!any) continue;
        } else {
            double dx = pos[0] - g.center[0], dy = pos[1] - g.center[1], dz = pos[2] - g.center[2];
            if (std::sqrt(dx * dx + dy * dy + dz * dz) > g.radius) continue;
        }
        double vh = std::hypot(vel[0], vel[2]);
        if (vh < g.min_speed) continue;
        if (g.has_heading) {
            double hd = std::atan2(vel[2], vel[0]) * (180.0 / PI);
            double x = std::fmod(hd - g.heading + 180.0, 360.0);
            if (x < 0.0) x += 360.0;
            if (std::abs(x - 180.0) > g.heading_tol) continue;
        }
        ep.gates_hit.insert(g.name);
        bonus += g.bonus;
    }
    return bonus;
}

static void draw_counter_ops(WorkerEpisode &ep, const WorkerCounterSpec &cs, std::mt19937_64 &rng,
                             int64_t process_start_frame) {
    ep.cr_ops.clear();
    if (!cs.any || process_start_frame == 0) return;
    if (cs.has_lives) {
        std::discrete_distribution<size_t> dist(cs.lives_weights.begin(), cs.lives_weights.end());
        ep.cr_ops.push_back({cs.i_lives, true, cs.lives_values[dist(rng)]});
    }
    if (cs.has_sr) {
        std::uniform_real_distribution<double> dist(cs.sr_lo, cs.sr_hi);
        ep.cr_ops.push_back({cs.i_sr, false, dist(rng)});
    }
    if (cs.has_pt) {
        std::uniform_real_distribution<double> dist(cs.pt_lo, cs.pt_hi);
        ep.cr_ops.push_back({cs.i_points, false, dist(rng)});
    }
}

static void apply_counter_ops(const std::vector<CounterOp> &ops, float *obs, int obs_size) {
    for (const auto &op : ops) {
        if (op.index >= 0 && op.index < obs_size) {
            obs[op.index] = op.set ? float(op.value) : float(obs[op.index] + float(op.value));
        }
    }
}

static Json build_start_tag(const WorkerEpisode &ep) {
    Json st = Json::object();
    st.set("kind", Json::string(ep.kind));
    st.set("frame", Json::integer(ep.start_frame));
    st.set("sector", Json::integer(ep.start_sector));
    if (ep.source_src.empty()) {
        st.set("source", Json());
    } else {
        Json src = Json::object();
        src.set("src", Json::string(ep.source_src));
        if (!ep.source_entry_json.empty()) src.set("entry", Json::parse(ep.source_entry_json));
        st.set("source", std::move(src));
    }
    return st;
}

static Json build_episode_json(int slot_idx, const WorkerRolloutCfg &wc, const WorkerEpisode &ep, const BallanceEnv &env,
                               const StepInfo &info, const std::string &end, bool respawn_skipped) {
    Json d = Json::object();
    d.set("env", Json::integer(slot_idx));
    d.set("wid", Json::integer(wc.wid));
    d.set("backend", Json::string("headless"));
    d.set("kind", Json::string(ep.kind));
    d.set("start_frame", Json::integer(ep.start_frame));
    d.set("copy", Json::string(ep.copy));
    d.set("start_sector", Json::integer(ep.start_sector));
    d.set("start_sr_ms", Json::number(ep.start_sr_ms));
    d.set("version_start", Json::integer(ep.version_start));
    d.set("run_id", ep.run_id.empty() ? Json() : Json::string(ep.run_id));
    d.set("new_process", Json::boolean(ep.new_process));
    d.set("cap_frames", ep.cap_frames ? Json::integer(*ep.cap_frames) : Json());
    d.set("ball_order", ep.ball_order.empty() ? Json() : Json::string(ep.ball_order));
    d.set("end", Json::string(end));
    d.set("ret", Json::number(ep.ret));
    d.set("steps", Json::integer(ep.steps));
    d.set("frames", Json::integer(env.ep_frames()));
    d.set("max_sector", Json::integer(ep.max_sector));
    d.set("end_sector", Json::integer(info.sector));
    d.set("sr_ms_end", Json::number(info.sr_ms ? *info.sr_ms : 0.0));
    bool finish = (end == "LevelFinish");
    d.set("finish", Json::boolean(finish));
    d.set("success_cp", Json::boolean(finish || ep.max_sector > ep.start_sector));

    // Merge Reward::terms + worker-level ep.terms
    std::map<std::string, double> merged = env.reward().terms;
    for (const auto &kv : ep.terms) merged[kv.first] += kv.second;
    Json tj = Json::object();
    for (const auto &kv : merged) tj.set(kv.first, Json::number(kv.second));
    d.set("terms", std::move(tj));

    d.set("jumps", Json::integer(ep.jumps));
    d.set("s_start", ep.s0 ? Json::number(*ep.s0) : Json());
    auto s_end = env.reward().s;
    d.set("s_end", s_end ? Json::number(*s_end) : Json());

    if (info.feat.have_ball) {
        d.set("end_x", Json::number(info.feat.pos[0]));
        d.set("end_y", Json::number(info.feat.pos[1]));
        d.set("end_z", Json::number(info.feat.pos[2]));
    } else {
        d.set("end_x", Json());
        d.set("end_y", Json());
        d.set("end_z", Json());
    }
    const Session *sess = const_cast<BallanceEnv &>(env).session();
    std::optional<int> pts = info.points;
    std::optional<int> lvs = info.lives;
    if (!pts && sess) pts = sess->tracker().points();
    if (!lvs && sess) lvs = sess->tracker().lives();
    d.set("points_end", pts ? Json::integer(*pts) : Json());
    d.set("lives_end", lvs ? Json::integer(*lvs) : Json());
    Json act_arr = Json::array();
    for (int k = 0; k < 9; ++k) act_arr.push(Json::integer(ep.actions[k]));
    d.set("actions", std::move(act_arr));

    const PickupState *pk = env.pickups();
    if (pk && !pk->empty()) {
        d.set("pickups_missed", Json::integer(pk->missed(ep.start_sector, ep.max_sector, finish)));
    } else {
        d.set("pickups_missed", Json());
    }

    std::set<std::string> all_probes = ep.probes_seen;
    for (const auto &g : ep.gates_hit) all_probes.insert("gate:" + g);
    Json pj = Json::array();
    for (const auto &p : all_probes) pj.push(Json::string(p));
    d.set("probes", std::move(pj));

    Json sp_arr = Json::array();
    for (const auto &s : ep.splits) {
        Json row = Json::array();
        row.push(Json::integer(s.sector));
        row.push(Json::number(round3(s.t_agent)));
        row.push(Json::number(round3(s.t_ref)));
        row.push(Json::number(round3(s.bonus)));
        sp_arr.push(std::move(row));
    }
    d.set("splits", std::move(sp_arr));
    d.set("death_probe", (end == "BallOff" && !ep.last_probe.empty()) ? Json::string(ep.last_probe) : Json());

    const auto &zc = env.zone_wall().zone_counts();
    int ztot = 0;
    std::string zstr;
    for (const auto &kv : zc) {
        ztot += kv.second;
        if (!zstr.empty()) zstr.push_back(',');
        zstr += kv.first + ":" + std::to_string(kv.second);
    }
    d.set("zone_entries", Json::integer(ztot));
    d.set("zones", Json::string(zstr));
    d.set("respawn_skipped", Json::boolean(respawn_skipped));
    if (wc.start_tags) d.set("start_tag", build_start_tag(ep));
    return d;
}

const std::string &VecEnvPool::shm_name() const {
    static const std::string empty;
    return shm_map_ ? shm_map_->name() : empty;
}

VecEnvPool::VecEnvPool(VecEnvConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.n_envs <= 0) throw Error("VecEnvPool n_envs must be > 0");

    {
        FeatureExtractor probe(cfg_.feat_cfg);
        obs_size_ = probe.size();
    }

    if (!cfg_.starts_pack_path.empty()) {
        auto st = std::make_shared<TasStarts>(TasStarts::load_pack(cfg_.starts_pack_path, cfg_.starts_pack_sha256));
        if (const Json *rp = cfg_.starts_cfg.find("record_pickups"); rp && rp->is_array()) {
            for (const auto &it : rp->items()) {
                if (it.is_array() && it.items().size() >= 2) {
                    st->record_pickups.push_back({it.at(size_t(0)).as_int(), it.at(size_t(1)).as_string()});
                }
            }
        }
        st->apply_camera_filter(cfg_.env_cfg.camera_quarter_tol, cfg_.env_cfg.camera_turn_grace_ms);
        st->exclude(cfg_.env_cfg.exclude_starts);
        starts_ = std::move(st);
    }
    sampler_.configure(starts_, cfg_.starts_cfg);
    if (cfg_.env_cfg.own_camera && cfg_.env_cfg.own_cam_quarter < 0 && starts_) {
        cfg_.env_cfg.own_cam_quarter = starts_->spawn_quarter();
    }
    version_.store(int32_t(cfg_.worker_cfg.get_int("version", 0)), std::memory_order_relaxed);

    if (cfg_.use_shm) {
        try {
            shm_map_ = ShmMapping::create(unique_shm_name(cfg_.shm_prefix), uint32_t(cfg_.n_envs),
                                          cfg_.shm_slot_stride);
        } catch (...) {
            shm_map_.reset();
        }
    }

    slots_.reserve(size_t(cfg_.n_envs));
    for (int i = 0; i < cfg_.n_envs; ++i) {
        auto s = std::make_unique<WorkerSlot>();
        s->index = i;
        uint64_t seed_i = cfg_.seed + uint64_t(i);
        s->respawn_rng.seed(seed_i + 104729ull);
        s->counter_rng.seed(seed_i + 130363ull);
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
            if (s->env) {
                s->env->close();
                auto runs = s->env->drain_runs();
                if (!runs.empty()) {
                    std::lock_guard<std::mutex> lk(events_mu_);
                    for (auto &r : runs) completed_runs_.push_back(std::move(r));
                }
                s->env.reset();
            }
        }
    }
}

void VecEnvPool::set_curriculum(const Json &cu_json) { sampler_.update_curriculum(cu_json); }

void VecEnvPool::set_version(int32_t version) { version_.store(version, std::memory_order_release); }

std::string VecEnvPool::drain_events_json() {
    std::vector<Json> eps;
    std::vector<RunSummary> runs;
    std::vector<ActiveTag> tags;
    {
        std::lock_guard<std::mutex> lk(events_mu_);
        eps.swap(completed_episodes_);
        runs.swap(completed_runs_);
        tags.swap(started_tags_);
    }
    Json out = Json::object();
    Json e_arr = Json::array();
    for (auto &e : eps) e_arr.push(std::move(e));
    Json t_arr = Json::array();
    for (auto &t : tags) {
        Json item = Json::array();
        item.push(Json::integer(t.idx));
        item.push(Json::integer(t.ep_id));
        item.push(std::move(t.tag));
        t_arr.push(std::move(item));
    }
    Json r_arr = Json::array();
    for (const auto &r : runs) {
        Json rj = Json::object();
        rj.set("run_id", Json::string(r.run_id));
        rj.set("copy", Json::string(r.copy));
        rj.set("end_reason", Json::string(r.end_reason));
        rj.set("sr_ms", r.sr_ms ? Json::integer(*r.sr_ms) : Json());
        rj.set("start_frame", Json::integer(r.start_frame));
        rj.set("frames", Json::integer(r.frames));
        rj.set("lives", Json::integer(r.lives));
        rj.set("deaths", Json::integer(r.deaths));
        rj.set("framelog_match", r.framelog_match ? Json::boolean(*r.framelog_match) : Json());
        rj.set("handover_mismatches", Json::integer(r.handover_mismatches));
        rj.set("invalid", r.invalid.empty() ? Json() : Json::string(r.invalid));
        rj.set("ball_order", r.ball_order.empty() ? Json() : Json::string(r.ball_order));
        rj.set("dir", Json::string(r.dir));
        r_arr.push(std::move(rj));
    }
    out.set("episodes", std::move(e_arr));
    out.set("runs", std::move(r_arr));
    out.set("start_tags", std::move(t_arr));
    return out.dump(false);
}

void VecEnvPool::push_env_runs(int idx) {
    auto &slot = *slots_[size_t(idx)];
    if (!slot.env) return;
    auto runs = slot.env->drain_runs();
    if (!runs.empty()) {
        std::lock_guard<std::mutex> lk(events_mu_);
        for (auto &r : runs) completed_runs_.push_back(std::move(r));
    }
}

void VecEnvPool::ensure_env(int idx) {
    auto &slot = *slots_[size_t(idx)];
    if (slot.env) return;

    WorkerRolloutCfg wc = parse_worker_cfg(cfg_.worker_cfg, cfg_.feat_cfg);
    EnvConfig ec = cfg_.env_cfg;
    ec.shm_map = shm_map_;
    ec.shm_slot = shm_map_ ? idx : -1;
    ec.affinity_mask = cfg_.affinity_mask;
    ec.keep_run_files = true;
    if (size_t(idx) < wc.copy_names.size() && !wc.copy_names[size_t(idx)].empty()) {
        ec.copy_name = wc.copy_names[size_t(idx)];
    } else {
        char buf[32];
        std::snprintf(buf, sizeof buf, "hl-%02d", idx);
        ec.copy_name = buf;
    }

    EngineConfig eng = cfg_.eng_cfg;
    if (size_t(idx) < cfg_.env_roots.size() && !cfg_.env_roots[size_t(idx)].empty()) {
        eng.root = cfg_.env_roots[size_t(idx)];
    }

    std::string root = cfg_.run_root.empty() ? "." : cfg_.run_root;
    std::string env_run_root = root + "/" + ec.copy_name;
    platform::make_dirs(env_run_root);

    int64_t sf = 0;
    if (!cfg_.start_frames.empty()) sf = cfg_.start_frames[size_t(idx) % cfg_.start_frames.size()];

    auto env = std::make_unique<BallanceEnv>(ec, cfg_.feat_cfg, eng, env_run_root, nullptr,
                                             starts_ ? starts_.get() : nullptr, sf, cfg_.rew_cfg, std::nullopt);
    env->set_sampler(starts_ ? &sampler_ : nullptr, cfg_.seed + uint64_t(idx));
    if (conformal_geo_) env->features().set_conformal_geometry(conformal_geo_);
    slot.env = std::move(env);
}

static void init_worker_episode(VecEnvPool::WorkerSlot &slot, const WorkerRolloutCfg &wc, const TasStarts *starts,
                                const StepInfo &info, int32_t version, float *obs, int obs_size) {
    BallanceEnv &env = *slot.env;
    ++slot.ep_seq;
    WorkerEpisode &ep = slot.ep;
    ep = WorkerEpisode();
    ep.ep_id = slot.ep_seq;
    const StartInfo &si = env.start_info();
    ep.kind = si.kind;
    ep.start_frame = si.frame;
    ep.process_start_frame = si.process_start_frame;
    ep.start_sector = info.sector;
    ep.start_sr_ms = info.sr_ms ? *info.sr_ms : 0.0;
    ep.version_start = version;
    ep.run_id = si.run_id;
    ep.copy = si.copy.empty() ? env.config().copy_name : si.copy;
    ep.ball_order = si.ball_order;
    ep.new_process = si.new_process;
    ep.source_src = si.source_src;
    ep.source_entry_json = si.source_entry_json;
    ep.max_sector = ep.start_sector;
    ep.max_sector_seen = ep.start_sector;
    ep.s0 = env.reward().s;
    ep.cap_frames = compute_cap_frames(wc, starts, si, info, double(env.config().delta));
    if (info.has_branch) ep.cap_branch = info.branch;
    bool on_br = info.has_branch && info.branch;
    std::optional<double> s_stall = (on_br && env.branch_rules().stall_odometer == "local_s" && info.has_local_s)
                                        ? std::optional<double>(info.local_s)
                                        : ep.s0;
    ep.stall.reset(s_stall, on_br);
    init_split_start(ep, wc, starts, info);
    draw_counter_ops(ep, wc.counter_spec, slot.counter_rng, ep.process_start_frame);
    apply_counter_ops(ep.cr_ops, obs, obs_size);
}

void VecEnvPool::worker_reset(int idx) {
    ensure_env(idx);
    auto &slot = *slots_[size_t(idx)];
    BallanceEnv &env = *slot.env;
    float *obs = reset_bufs_.obs_out + size_t(idx) * size_t(obs_size_);
    StepInfo info;
    bool ok = env.reset_into(obs, reset_relaunch_, &info);
    push_env_runs(idx);
    if (ok) {
        WorkerRolloutCfg wc = parse_worker_cfg(cfg_.worker_cfg, cfg_.feat_cfg);
        init_worker_episode(slot, wc, starts_.get(), info, version_.load(std::memory_order_acquire), obs, obs_size_);
        if (wc.start_tags) {
            std::lock_guard<std::mutex> lk(events_mu_);
            started_tags_.push_back({idx, slot.ep.ep_id, build_start_tag(slot.ep)});
        }
    }
    if (reset_bufs_.ok_out) reset_bufs_.ok_out[idx] = ok ? 1 : 0;
    if (reset_bufs_.new_proc_out) reset_bufs_.new_proc_out[idx] = env.start_info().new_process ? 1 : 0;
    if (reset_bufs_.ep_id_out) reset_bufs_.ep_id_out[idx] = ok ? slot.ep.ep_id : 0;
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

void VecEnvPool::worker_async_reset(int idx) {
    ensure_env(idx);
    auto &slot = *slots_[size_t(idx)];
    BallanceEnv &env = *slot.env;
    slot.obs_out.obs.resize(size_t(obs_size_));
    float *obs = slot.obs_out.obs.data();
    StepInfo info;
    bool ok = env.reset_into(obs, slot.pending_relaunch, &info);
    push_env_runs(idx);
    if (ok) {
        WorkerRolloutCfg wc = parse_worker_cfg(cfg_.worker_cfg, cfg_.feat_cfg);
        init_worker_episode(slot, wc, starts_.get(), info, version_.load(std::memory_order_acquire), obs, obs_size_);
        if (wc.start_tags) {
            std::lock_guard<std::mutex> lk(events_mu_);
            started_tags_.push_back({idx, slot.ep.ep_id, build_start_tag(slot.ep)});
        }
    }
    slot.obs_out.ok = ok ? 1 : 0;
    slot.obs_out.new_proc = env.start_info().new_process ? 1 : 0;
    slot.obs_out.ep_id = ok ? slot.ep.ep_id : 0;
    if (ok && env.session()) {
        const GameTracker &t = env.session()->tracker();
        slot.obs_out.sector = int32_t(t.sector());
        slot.obs_out.ball_type = int32_t(t.ball_type());
        slot.obs_out.frames = int64_t(env.session()->frames_done());
    } else {
        slot.obs_out.sector = 0;
        slot.obs_out.ball_type = 0;
        slot.obs_out.frames = 0;
    }
    {
        std::lock_guard<std::mutex> rlk(ready_mu_);
        ready_q_.push_back({idx, false, true});
    }
    ready_cv_.notify_one();
}

static void step_slot_body(
    int idx,
    int action,
    bool auto_reset,
    bool defer_reset,
    VecEnvPool::WorkerSlot &slot,
    const WorkerRolloutCfg &wc,
    const TasStarts *starts,
    StartSampler &sampler,
    int32_t version,
    int obs_size,
    const StepWriteTarget &dst,
    bool &out_done,
    bool &out_skip_rsp,
    StepInfo &info
) {
    BallanceEnv &env = *slot.env;
    WorkerEpisode &ep = slot.ep;

    int64_t step_ep_id = ep.ep_id;
    bool past_cp = ep.max_sector > ep.start_sector;
    if (dst.ep_id) *dst.ep_id = step_ep_id;
    if (dst.past_cp) *dst.past_cp = past_cp ? 1 : 0;

    float *obs = dst.obs;
    uint32_t f0 = env.session() ? env.session()->frames_done() : 0;
    std::optional<double> s_before = env.reward().s;

    bool terminated = false, truncated = false;
    info = StepInfo();
    double rew = 0.0;
    env.step_into(action, obs, terminated, truncated, info, &rew);
    apply_counter_ops(ep.cr_ops, obs, obs_size);

    int64_t step_frames = int64_t(info.frames_done) - int64_t(f0);
    if (dst.step_frames) *dst.step_frames = step_frames;

    if (info.zone_penalty != 0.0) ep.terms["zone_penalty"] += info.zone_penalty;
    if (info.wall_push != 0.0) ep.terms["wall_push"] += info.wall_push;
    if (info.camera_off_quarter_pen != 0.0) ep.terms["camera_off_quarter"] += info.camera_off_quarter_pen;

    ep.steps += 1;
    if (action >= 0 && action < 9) ep.actions[action] += 1;
    ep.max_sector = std::max(ep.max_sector, info.sector);
    if (info.feat.path && info.feat.path->jump) ep.jumps += 1;

    bool slow_failed = false;
    if ((wc.split_k != 0.0 || wc.has_slow_fail) &&
        (info.sector > ep.max_sector_seen || info.episode_end == "LevelFinish")) {
        double sb = eval_split_bonus(ep, wc, starts, info, info.episode_end == "LevelFinish");
        if (sb != 0.0) {
            rew += sb;
            ep.terms["split_bonus"] += sb;
        }
        if (wc.has_slow_fail && ep.split_lag && ep.split_ref && *ep.split_ref >= wc.slow_fail_min_ref_s &&
            *ep.split_lag > wc.slow_fail_lag_s) {
            const RewardConfig &rc = env.reward().cfg;
            double sf_pen = wc.has_slow_fail_penalty
                                ? -wc.slow_fail_penalty
                                : -(rc.death_penalty + rc.death_refund * std::max(env.reward().sector_paid, 0.0));
            rew += sf_pen;
            ep.terms["slow_fail"] += sf_pen;
            slow_failed = true;
            terminated = true;
            truncated = false;
        }
    }
    ep.max_sector_seen = std::max(ep.max_sector_seen, info.sector);

    if ((!wc.route_probes.empty() || !wc.gates.empty()) && info.feat.have_ball) {
        const double bpos[3] = {info.feat.pos[0], info.feat.pos[1], info.feat.pos[2]};
        if (!wc.route_probes.empty()) {
            ep.last_probe.clear();
            for (const auto &pd : wc.route_probes) {
                if (pd.box[0] <= bpos[0] && bpos[0] <= pd.box[1] && pd.box[2] <= bpos[2] && bpos[2] <= pd.box[3]) {
                    ep.probes_seen.insert(pd.name);
                    ep.last_probe = pd.name;
                }
            }
        }
        if (!wc.gates.empty() && !terminated && env.session()) {
            const Observation *o = env.session()->obs();
            if (o && o->ball && o->ball->found) {
                double bvel[3];
                for (int k = 0; k < 3; ++k) bvel[k] = double(o->ball->speed[k]) + double(o->ball->speed_change[k]);
                double gb = eval_gates(ep, wc, bpos, bvel);
                if (gb != 0.0) {
                    rew += gb;
                    ep.terms["gate_bonus"] += gb;
                }
            }
        }
    }

    std::string end = (terminated || truncated) ? info.episode_end : std::string();
    if (slow_failed) end = "slow_fail";
    if (info.has_branch && ep.cap_branch != info.branch) {
        ep.cap_frames = compute_cap_frames(wc, starts, env.start_info(), info, double(env.config().delta));
        ep.cap_branch = info.branch;
    }

    if (!(terminated || truncated)) {
        double delta_ms = double(env.config().delta);
        int64_t stall_all = int64_t(1000.0 * wc.stall_s / delta_ms);
        int64_t stall_rsp = int64_t(1000.0 * (wc.respawn_stall_s ? *wc.respawn_stall_s : wc.stall_s) / delta_ms);
        int64_t stall_max = int64_t(1000.0 * wc.stall_max_s / delta_ms);
        int64_t ef = env.ep_frames();
        std::optional<double> s = env.reward().s;
        bool branch = info.has_branch && info.branch;
        const BranchRules &rules = env.branch_rules();
        std::optional<double> odometer =
            (branch && rules.stall_odometer == "local_s" && info.has_local_s) ? std::optional<double>(info.local_s) : s;
        std::optional<double> speed;
        if (wc.stall_speed && env.session()) {
            const Observation *o = env.session()->obs();
            if (o && o->ball) {
                bool add_chg = branch && rules.stall_speed_source == "speed+speed_change";
                double v[3];
                for (int k = 0; k < 3; ++k) {
                    v[k] = add_chg ? (double(o->ball->speed[k]) + double(o->ball->speed_change[k]))
                                   : double(o->ball->speed[k]);
                }
                speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            }
        }
        int64_t win = (ep.kind == "respawn") ? stall_rsp : stall_all;
        int64_t since = ep.stall.update(ef, odometer, branch, speed, wc.stall_progress, wc.stall_speed, stall_max, win,
                                        rules.stall_pause_speed);

        bool rg_hit = false;
        if (wc.has_rail_gate && s) {
            bool sec_ok = false;
            if (!wc.rail_gate_sectors.empty()) {
                for (int sc : wc.rail_gate_sectors)
                    if (ep.start_sector == sc) sec_ok = true;
            } else {
                sec_ok = (ep.start_sector == 1 && info.sector <= 1);
            }
            if (sec_ok) {
                int64_t below = wc.rail_gate_below;
                if (wc.rail_gate_follow_frontier && starts) below = std::min(below, sampler.frontier());
                if (ep.kind != "respawn" && ep.start_frame >= below) sec_ok = false;
            }
            rg_hit = sec_ok && (*s >= wc.rail_gate_s);
        }

        if (rg_hit) {
            truncated = true;
            end = "gate_truncate";
        } else if (ep.cap_frames && ef >= *ep.cap_frames) {
            truncated = true;
            end = "cap";
        } else if (s && since >= win) {
            truncated = true;
            end = "stall";
            if (wc.stall_terminal) {
                double pen = 0.0;
                if (!(wc.zone_stall_exempt && !env.zone_wall().zone_counts().empty())) {
                    const RewardConfig &rc = env.reward().cfg;
                    pen = -(rc.death_penalty + rc.death_refund * std::max(env.reward().sector_paid, 0.0) +
                            wc.stall_extra);
                    if (wc.stall_compensate) {
                        pen /= std::pow(wc.gamma, double(win) / double(std::max(env.config().action_repeat, 1)));
                    }
                }
                rew += pen;
                ep.terms["stall_penalty"] += pen;
                terminated = true;
                truncated = false;
            }
        }
    }

    ep.ret += rew;

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    if (dst.rew) *dst.rew = float(rew);
    if (dst.term) *dst.term = terminated ? 1 : 0;
    if (dst.trunc) *dst.trunc = (truncated && !terminated) ? 1 : 0;
    if (dst.sr) *dst.sr = info.sr_ms ? float(*info.sr_ms) : nan_f;
    if (dst.s) *dst.s = info.feat.path ? float(info.feat.path->s) : nan_f;
    if (dst.sector) *dst.sector = int32_t(info.sector);
    if (dst.ball_type) {
        int bt = env.session() ? env.session()->tracker().ball_type() : 0;
        *dst.ball_type = int32_t(bt);
    }
    if (dst.frames) *dst.frames = int64_t(info.frames_done);
    if (dst.ep_ret) *dst.ep_ret = ep.ret;
    if (dst.ep_steps) *dst.ep_steps = int32_t(ep.steps);
    if (dst.ep_end) *dst.ep_end = encode_ep_end(end);

    out_done = (terminated || truncated);
    out_skip_rsp = false;
    if (out_done) {
        if (dst.trunc_obs) std::memcpy(dst.trunc_obs, obs, size_t(obs_size) * sizeof(float));
        if (end == "BallOff" && env.after_death()) {
            if (wc.skip_respawn_from_sector > 0 && info.sector >= wc.skip_respawn_from_sector) {
                out_skip_rsp = true;
            } else if (wc.p_early_respawn < 1.0 && starts) {
                if (!(wc.respawn_level_starts && ep.process_start_frame == 0)) {
                    auto cf = starts->tas_cross_frame(info.sector);
                    if (cf && *cf < sampler.frontier()) {
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        out_skip_rsp = (u01(slot.respawn_rng) >= wc.p_early_respawn);
                    }
                }
            }
        }
        env.record_life_end(end.empty() ? "truncated" : end, ep.steps, ep.ret);
        (void)version;
    } else if (dst.new_proc) {
        *dst.new_proc = 0;
    }
    (void)auto_reset;
    (void)defer_reset;
    (void)s_before;
}

void VecEnvPool::worker_step(int idx) {
    auto &slot = *slots_[size_t(idx)];
    BallanceEnv &env = *slot.env;
    WorkerRolloutCfg wc = parse_worker_cfg(cfg_.worker_cfg, cfg_.feat_cfg);

    float *obs = step_bufs_.obs_out + size_t(idx) * size_t(obs_size_);
    StepWriteTarget dst;
    dst.obs = obs;
    dst.trunc_obs = step_bufs_.trunc_obs_out ? (step_bufs_.trunc_obs_out + size_t(idx) * size_t(obs_size_)) : nullptr;
    dst.rew = step_bufs_.rew_out ? &step_bufs_.rew_out[idx] : nullptr;
    dst.term = step_bufs_.term_out ? &step_bufs_.term_out[idx] : nullptr;
    dst.trunc = step_bufs_.trunc_out ? &step_bufs_.trunc_out[idx] : nullptr;
    dst.sr = step_bufs_.sr_out ? &step_bufs_.sr_out[idx] : nullptr;
    dst.s = step_bufs_.s_out ? &step_bufs_.s_out[idx] : nullptr;
    dst.sector = step_bufs_.sector_out ? &step_bufs_.sector_out[idx] : nullptr;
    dst.ball_type = step_bufs_.ball_type_out ? &step_bufs_.ball_type_out[idx] : nullptr;
    dst.frames = step_bufs_.frames_out ? &step_bufs_.frames_out[idx] : nullptr;
    dst.ep_ret = step_bufs_.ep_ret_out ? &step_bufs_.ep_ret_out[idx] : nullptr;
    dst.ep_steps = step_bufs_.ep_steps_out ? &step_bufs_.ep_steps_out[idx] : nullptr;
    dst.ep_end = step_bufs_.ep_end_out ? &step_bufs_.ep_end_out[idx] : nullptr;
    dst.new_proc = step_bufs_.new_proc_out ? &step_bufs_.new_proc_out[idx] : nullptr;
    dst.ep_id = step_bufs_.ep_id_out ? &step_bufs_.ep_id_out[idx] : nullptr;
    dst.past_cp = step_bufs_.past_cp_out ? &step_bufs_.past_cp_out[idx] : nullptr;
    dst.step_frames = step_bufs_.step_frames_out ? &step_bufs_.step_frames_out[idx] : nullptr;

    bool done = false, skip_rsp = false;
    int32_t ver = version_.load(std::memory_order_acquire);
    StepInfo end_info;
    step_slot_body(idx, int(step_bufs_.actions[idx]), cfg_.auto_reset, false, slot, wc, starts_.get(), sampler_,
                   ver, obs_size_, dst, done, skip_rsp, end_info);

    if (done) {
        std::string end_str = (dst.ep_end && *dst.ep_end != EP_NONE) ? end_info.episode_end : std::string("truncated");
        if (dst.ep_end && *dst.ep_end == EP_STALL) end_str = "stall";
        else if (dst.ep_end && *dst.ep_end == EP_CAP) end_str = "cap";
        else if (dst.ep_end && *dst.ep_end == EP_SLOW_FAIL) end_str = "slow_fail";
        else if (dst.ep_end && *dst.ep_end == EP_GATE_TRUNCATE) end_str = "gate_truncate";
        if (end_str.empty()) end_str = "truncated";
        Json ep_j = build_episode_json(idx, wc, slot.ep, env, end_info, end_str, skip_rsp);
        {
            std::lock_guard<std::mutex> lk(events_mu_);
            completed_episodes_.push_back(std::move(ep_j));
        }
        push_env_runs(idx);

        uint8_t new_proc = 0;
        if (cfg_.auto_reset) {
            StepInfo rinfo;
            env.reset_into(obs, true, &rinfo, skip_rsp);
            push_env_runs(idx);
            init_worker_episode(slot, wc, starts_.get(), rinfo, version_.load(std::memory_order_acquire), obs,
                                obs_size_);
            if (wc.start_tags) {
                std::lock_guard<std::mutex> lk(events_mu_);
                started_tags_.push_back({idx, slot.ep.ep_id, build_start_tag(slot.ep)});
            }
            new_proc = env.start_info().new_process ? 1 : 0;
        }
        if (dst.new_proc) *dst.new_proc = new_proc;
    } else {
        push_env_runs(idx);
    }
}

void VecEnvPool::worker_async_step(int idx) {
    auto &slot = *slots_[size_t(idx)];
    BallanceEnv &env = *slot.env;
    WorkerRolloutCfg wc = parse_worker_cfg(cfg_.worker_cfg, cfg_.feat_cfg);

    slot.obs_out.obs.resize(size_t(obs_size_));
    slot.step_out.trunc_obs.resize(size_t(obs_size_));
    float *obs = slot.obs_out.obs.data();

    StepWriteTarget dst;
    dst.obs = obs;
    dst.trunc_obs = slot.step_out.trunc_obs.data();
    dst.rew = &slot.step_out.rew;
    dst.term = &slot.step_out.term;
    dst.trunc = &slot.step_out.trunc;
    dst.sr = &slot.step_out.sr;
    dst.s = &slot.step_out.s;
    dst.sector = &slot.step_out.sector;
    dst.ball_type = &slot.step_out.ball_type;
    dst.frames = &slot.step_out.frames;
    dst.ep_ret = &slot.step_out.ep_ret;
    dst.ep_steps = &slot.step_out.ep_steps;
    dst.ep_end = &slot.step_out.ep_end;
    dst.new_proc = &slot.step_out.new_proc;
    dst.ep_id = &slot.step_out.ep_id;
    dst.past_cp = &slot.step_out.past_cp;
    dst.step_frames = &slot.step_out.step_frames;

    bool done = false, skip_rsp = false;
    int32_t ver = version_.load(std::memory_order_acquire);
    StepInfo end_info;
    step_slot_body(idx, int(slot.pending_action), cfg_.auto_reset, true, slot, wc, starts_.get(), sampler_,
                   ver, obs_size_, dst, done, skip_rsp, end_info);

    if (!done) {
        push_env_runs(idx);
        slot.obs_out.ok = 1;
        slot.obs_out.new_proc = 0;
        slot.obs_out.ep_id = slot.ep.ep_id;
        slot.obs_out.sector = slot.step_out.sector;
        slot.obs_out.ball_type = slot.step_out.ball_type;
        slot.obs_out.frames = slot.step_out.frames;
        {
            std::lock_guard<std::mutex> rlk(ready_mu_);
            ready_q_.push_back({idx, true, true});
        }
        ready_cv_.notify_one();
        return;
    }

    std::string end_str = (slot.step_out.ep_end != EP_NONE) ? end_info.episode_end : std::string("truncated");
    if (slot.step_out.ep_end == EP_STALL) end_str = "stall";
    else if (slot.step_out.ep_end == EP_CAP) end_str = "cap";
    else if (slot.step_out.ep_end == EP_SLOW_FAIL) end_str = "slow_fail";
    else if (slot.step_out.ep_end == EP_GATE_TRUNCATE) end_str = "gate_truncate";
    if (end_str.empty()) end_str = "truncated";
    Json ep_j = build_episode_json(idx, wc, slot.ep, env, end_info, end_str, skip_rsp);
    {
        std::lock_guard<std::mutex> lk(events_mu_);
        completed_episodes_.push_back(std::move(ep_j));
    }
    push_env_runs(idx);

    // Immediately deliver completed transition without waiting for auto_reset / process respawn.
    {
        std::lock_guard<std::mutex> rlk(ready_mu_);
        ready_q_.push_back({idx, true, false});
    }
    ready_cv_.notify_one();

    if (cfg_.auto_reset && !closed_.load(std::memory_order_acquire)) {
        StepInfo rinfo;
        bool ok = env.reset_into(obs, true, &rinfo, skip_rsp);
        push_env_runs(idx);
        if (ok) {
            init_worker_episode(slot, wc, starts_.get(), rinfo, version_.load(std::memory_order_acquire), obs,
                                obs_size_);
            if (wc.start_tags) {
                std::lock_guard<std::mutex> lk(events_mu_);
                started_tags_.push_back({idx, slot.ep.ep_id, build_start_tag(slot.ep)});
            }
        }
        slot.obs_out.ok = ok ? 1 : 0;
        slot.obs_out.new_proc = env.start_info().new_process ? 1 : 0;
        slot.obs_out.ep_id = ok ? slot.ep.ep_id : 0;
        if (ok && env.session()) {
            const GameTracker &t = env.session()->tracker();
            slot.obs_out.sector = int32_t(t.sector());
            slot.obs_out.ball_type = int32_t(t.ball_type());
            slot.obs_out.frames = int64_t(env.session()->frames_done());
        } else {
            slot.obs_out.sector = 0;
            slot.obs_out.ball_type = 0;
            slot.obs_out.frames = 0;
        }
        if (!closed_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> rlk(ready_mu_);
            ready_q_.push_back({idx, false, true});
            ready_cv_.notify_one();
        }
    }
}

void VecEnvPool::worker_loop(int idx) {
    if (cfg_.affinity_mask != 0) platform::set_current_thread_affinity(cfg_.affinity_mask);

    auto &slot = *slots_[size_t(idx)];
    uint64_t seen = 0;
    for (;;) {
        Op op = Op::NONE;
        {
            std::unique_lock<std::mutex> lk(slot.slot_mu);
            slot.slot_cv.wait(lk, [&] { return slot.slot_epoch != seen || closed_.load(std::memory_order_acquire); });
            if (slot.slot_epoch != seen) {
                seen = slot.slot_epoch;
                op = slot.slot_op;
            } else {
                op = Op::STOP;
            }
        }
        if (op == Op::STOP) break;

        slot.error.clear();
        try {
            if (op == Op::RESET) worker_reset(idx);
            else if (op == Op::STEP) worker_step(idx);
            else if (op == Op::ASYNC_RESET) worker_async_reset(idx);
            else if (op == Op::ASYNC_STEP) worker_async_step(idx);
        } catch (const std::exception &e) {
            slot.error = e.what();
            if (op == Op::ASYNC_RESET || op == Op::ASYNC_STEP) {
                has_error_.store(true, std::memory_order_release);
                ready_cv_.notify_all();
            }
        } catch (...) {
            slot.error = "unknown native VecEnvPool worker error";
            if (op == Op::ASYNC_RESET || op == Op::ASYNC_STEP) {
                has_error_.store(true, std::memory_order_release);
                ready_cv_.notify_all();
            }
        }

        if (op == Op::RESET || op == Op::STEP) {
            if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == cfg_.n_envs) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }
    if (slot.env) {
        slot.env->close();
        push_env_runs(idx);
        slot.env.reset();
    }
}

void VecEnvPool::run_op(Op op) {
    if (closed_.load(std::memory_order_acquire)) throw Error("VecEnvPool is closed");
    {
        std::lock_guard<std::mutex> lk(mu_);
        done_count_.store(0, std::memory_order_relaxed);
        op_ = op;
    }
    for (int i = 0; i < cfg_.n_envs; ++i) {
        auto &slot = *slots_[size_t(i)];
        {
            std::lock_guard<std::mutex> slk(slot.slot_mu);
            slot.slot_op = op;
            ++slot.slot_epoch;
        }
        slot.slot_cv.notify_one();
    }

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

void VecEnvPool::async_start(bool relaunch) {
    if (closed_.load(std::memory_order_acquire)) throw Error("VecEnvPool is closed");
    {
        std::lock_guard<std::mutex> rlk(ready_mu_);
        ready_q_.clear();
    }
    has_error_.store(false, std::memory_order_release);
    for (int i = 0; i < cfg_.n_envs; ++i) {
        auto &slot = *slots_[size_t(i)];
        {
            std::lock_guard<std::mutex> slk(slot.slot_mu);
            slot.pending_relaunch = relaunch;
            slot.slot_op = Op::ASYNC_RESET;
            ++slot.slot_epoch;
        }
        slot.slot_cv.notify_one();
    }
}

int32_t VecEnvPool::async_poll(int32_t min_ready, int32_t coalesce_us, int32_t timeout_ms,
                               const VecEnvAsyncPollBuffers &bufs) {
    if (closed_.load(std::memory_order_acquire)) return 0;
    if (has_error_.load(std::memory_order_acquire)) {
        for (int i = 0; i < cfg_.n_envs; ++i) {
            if (!slots_[size_t(i)]->error.empty()) {
                throw Error("worker " + std::to_string(i) + ": " + slots_[size_t(i)]->error);
            }
        }
    }
    int min_r = std::max(1, std::min(int(min_ready), cfg_.n_envs));
    std::vector<ReadyItem> items;
    {
        std::unique_lock<std::mutex> rlk(ready_mu_);
        auto check_ready = [&] {
            return int(ready_q_.size()) >= min_r || has_error_.load(std::memory_order_acquire) ||
                   closed_.load(std::memory_order_acquire);
        };
        if (timeout_ms < 0) {
            ready_cv_.wait(rlk, check_ready);
        } else {
            ready_cv_.wait_for(rlk, std::chrono::milliseconds(timeout_ms), check_ready);
        }
        if (has_error_.load(std::memory_order_acquire)) {
            for (int i = 0; i < cfg_.n_envs; ++i) {
                if (!slots_[size_t(i)]->error.empty()) {
                    throw Error("worker " + std::to_string(i) + ": " + slots_[size_t(i)]->error);
                }
            }
        }
        if (closed_.load(std::memory_order_acquire) || ready_q_.empty()) return 0;
        if (coalesce_us > 0 && int(ready_q_.size()) < cfg_.n_envs) {
            auto coal_dl = std::chrono::steady_clock::now() + std::chrono::microseconds(coalesce_us);
            ready_cv_.wait_until(rlk, coal_dl, [&] {
                return int(ready_q_.size()) >= cfg_.n_envs || has_error_.load(std::memory_order_acquire) ||
                       closed_.load(std::memory_order_acquire);
            });
            if (has_error_.load(std::memory_order_acquire)) {
                for (int i = 0; i < cfg_.n_envs; ++i) {
                    if (!slots_[size_t(i)]->error.empty()) {
                        throw Error("worker " + std::to_string(i) + ": " + slots_[size_t(i)]->error);
                    }
                }
            }
        }
        items.assign(ready_q_.begin(), ready_q_.end());
        ready_q_.clear();
    }

    std::vector<int32_t> pos_of(size_t(cfg_.n_envs), -1);
    int32_t count = 0;
    for (const ReadyItem &it : items) {
        int32_t r = pos_of[size_t(it.idx)];
        if (r < 0) {
            r = count++;
            pos_of[size_t(it.idx)] = r;
            if (bufs.slot_ids_out) bufs.slot_ids_out[r] = int32_t(it.idx);
            if (bufs.has_step_out) bufs.has_step_out[r] = 0;
            if (bufs.has_obs_out) bufs.has_obs_out[r] = 0;
        }
        const auto &slot = *slots_[size_t(it.idx)];
        if (it.has_step) {
            const AsyncStepOut &so = slot.step_out;
            if (bufs.has_step_out) bufs.has_step_out[r] = 1;
            if (bufs.trunc_obs_out && (so.term || so.trunc) && !so.trunc_obs.empty()) {
                std::memcpy(bufs.trunc_obs_out + size_t(r) * size_t(obs_size_), so.trunc_obs.data(),
                            size_t(obs_size_) * sizeof(float));
            }
            if (bufs.rew_out) bufs.rew_out[r] = so.rew;
            if (bufs.term_out) bufs.term_out[r] = so.term;
            if (bufs.trunc_out) bufs.trunc_out[r] = so.trunc;
            if (bufs.sr_out) bufs.sr_out[r] = so.sr;
            if (bufs.s_out) bufs.s_out[r] = so.s;
            if (bufs.ep_ret_out) bufs.ep_ret_out[r] = so.ep_ret;
            if (bufs.ep_steps_out) bufs.ep_steps_out[r] = so.ep_steps;
            if (bufs.ep_end_out) bufs.ep_end_out[r] = so.ep_end;
            if (bufs.ep_id_out) bufs.ep_id_out[r] = so.ep_id;
            if (bufs.past_cp_out) bufs.past_cp_out[r] = so.past_cp;
            if (bufs.step_frames_out) bufs.step_frames_out[r] = so.step_frames;
            if (!it.has_obs) {
                if (bufs.sector_out) bufs.sector_out[r] = so.sector;
                if (bufs.ball_type_out) bufs.ball_type_out[r] = so.ball_type;
                if (bufs.frames_out) bufs.frames_out[r] = so.frames;
                if (bufs.new_proc_out) bufs.new_proc_out[r] = so.new_proc;
            }
        }
        if (it.has_obs) {
            const AsyncObsOut &oo = slot.obs_out;
            if (bufs.has_obs_out) bufs.has_obs_out[r] = 1;
            if (bufs.obs_out && !oo.obs.empty()) {
                std::memcpy(bufs.obs_out + size_t(r) * size_t(obs_size_), oo.obs.data(),
                            size_t(obs_size_) * sizeof(float));
            }
            if (bufs.sector_out) bufs.sector_out[r] = oo.sector;
            if (bufs.ball_type_out) bufs.ball_type_out[r] = oo.ball_type;
            if (bufs.frames_out) bufs.frames_out[r] = oo.frames;
            if (bufs.new_proc_out) bufs.new_proc_out[r] = oo.new_proc;
            if (bufs.next_ep_id_out) bufs.next_ep_id_out[r] = oo.ep_id;
            if (!it.has_step && !(bufs.has_step_out && bufs.has_step_out[r])) {
                if (bufs.ep_id_out) bufs.ep_id_out[r] = oo.ep_id;
            }
        }
    }
    return count;
}

void VecEnvPool::async_submit(int32_t count, const int32_t *slot_ids, const int32_t *actions) {
    if (closed_.load(std::memory_order_acquire)) throw Error("VecEnvPool is closed");
    for (int32_t i = 0; i < count; ++i) {
        int idx = int(slot_ids[i]);
        if (idx < 0 || idx >= cfg_.n_envs) throw Error("async_submit: invalid slot id");
        auto &slot = *slots_[size_t(idx)];
        {
            std::lock_guard<std::mutex> slk(slot.slot_mu);
            slot.pending_action = actions[i];
            slot.slot_op = Op::ASYNC_STEP;
            ++slot.slot_epoch;
        }
        slot.slot_cv.notify_one();
    }
}

void VecEnvPool::close() {
    bool expected = false;
    if (!closed_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
    for (auto &s : slots_) {
        if (!s) continue;
        {
            std::lock_guard<std::mutex> slk(s->slot_mu);
            s->slot_op = Op::STOP;
            ++s->slot_epoch;
        }
        s->slot_cv.notify_all();
    }
    ready_cv_.notify_all();
    for (auto &s : slots_) {
        if (s && s->thread.joinable()) s->thread.join();
    }
    if (shm_map_) shm_map_.reset();
}

}  // namespace ballrain
