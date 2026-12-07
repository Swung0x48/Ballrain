#include "ballrain/reward.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ballrain {

RewardConfig RewardConfig::from_json(const Json &j) {
    RewardConfig c;
    if (j.get_string("mode", "sr") != "sr") throw Error("only SR rewards are supported");
    c.gamma = j.get_double("gamma", c.gamma);
    c.progress_weight = j.get_double("progress_weight", c.progress_weight);
    c.time_weight = j.get_double("time_weight", c.time_weight);
    c.finish_bonus = j.get_double("finish_bonus", c.finish_bonus);
    c.death_penalty = j.get_double("death_penalty", c.death_penalty);
    c.shaping_weight = j.get_double("shaping_weight", c.shaping_weight);
    c.backward_scale = j.get_double("backward_scale", c.backward_scale);
    c.hold_unsupported = j.get_bool("hold_unsupported", c.hold_unsupported);
    c.death_refund = j.get_double("death_refund", c.death_refund);
    c.checkpoint_bonus = j.get_double("checkpoint_bonus", c.checkpoint_bonus);
    c.pay_jumps = j.get_bool("pay_jumps", c.pay_jumps);
    c.pickup_weight = j.get_double("pickup_weight", c.pickup_weight);
    c.pickup_death_life = j.get_bool("pickup_death_life", c.pickup_death_life);
    c.pending_followers_as_points = j.get_bool("pending_followers_as_points", c.pending_followers_as_points);
    c.pickup_shaping = j.get_double("pickup_shaping", c.pickup_shaping);
    c.pickup_shaping_range = j.get_double("pickup_shaping_range", c.pickup_shaping_range);
    c.s3_lane_rate = j.get_double("s3_lane_rate", c.s3_lane_rate);
    c.s3_paper_cost = j.get_double("s3_paper_cost", c.s3_paper_cost);
    c.lane_weight = j.get_double("lane_weight", c.lane_weight);
    c.lane_width = j.get_double("lane_width", c.lane_width);
    if (const Json *ls = j.find("lane_s"); ls && ls->is_array() && ls->items().size() >= 2) {
        c.lane_s[0] = ls->at(size_t(0)).as_double();
        c.lane_s[1] = ls->at(size_t(1)).as_double();
    }
    c.key_switch_cost = j.get_double("key_switch_cost", c.key_switch_cost);
    if (const Json *ks = j.find("key_switch_s"); ks && ks->is_array() && ks->items().size() >= 2) {
        c.key_switch_s[0] = ks->at(size_t(0)).as_double();
        c.key_switch_s[1] = ks->at(size_t(1)).as_double();
    }
    return c;
}

double Reward::pk_phi_val(std::optional<double> d) const {
    if (!cfg.pickup_shaping || !d) return 0.0;
    return cfg.pickup_shaping * (1.0 - std::min(*d, cfg.pickup_shaping_range) / cfg.pickup_shaping_range);
}

void Reward::begin(const GameTracker &t, std::optional<double> s0) { begin(t, s0, std::nullopt); }

void Reward::begin(const GameTracker &t, std::optional<double> s0, std::optional<double> pickup_dist) {
    s = s0;
    lane_s_max = s0;
    held = sector_paid = total = lane_held = 0.0;
    s3_paper_paid = false;
    prev_action.reset();
    terms.clear();
    pk_phi = pk_phi_val(pickup_dist);
    auto v = t.sr_ms();
    sr = v ? *v : 0.0;
    checkpoints = t.checkpoints;
    int pend = t.followers();
    points = t.points() + (cfg.pending_followers_as_points ? SMALL_BALL_POINTS * pend : 0);
    lives = t.lives();
    have_points = true;
}

double Reward::step(const GameTracker &t, std::optional<double> s1, bool died, bool finished, bool terminal,
                    bool rebase, std::optional<bool> supported) {
    return step(t, s1, died, finished, terminal, rebase, supported, std::nullopt);
}

double Reward::step(const GameTracker &t, std::optional<double> s1, bool died, bool finished, bool terminal,
                    bool rebase, std::optional<bool> supported, std::optional<double> pickup_dist,
                    const V3 *pos, const V3 *proj_point, const V3 *proj_tangent,
                    bool on_branch, std::optional<int> action) {
    const RewardConfig &c = cfg;
    auto tsr = t.sr_ms();
    double srn = tsr ? *tsr : (sr ? *sr : 0.0);
    double dt_s = sr ? (srn - *sr) / 1000.0 : 0.0;
    double ds = (s1 && s && (c.pay_jumps || !rebase)) ? (*s1 - *s) : 0.0;
    if (ds < 0) ds *= c.backward_scale;
    if (t.checkpoints > checkpoints) sector_paid = 0.0;
    double pay = ds;
    if (c.hold_unsupported) {
        held += ds;
        pay = 0.0;
        if (died) pay = std::min(held, 0.0), held = 0.0;
        else if (finished || !supported || *supported) pay = held, held = 0.0;
    }
    double r = 0.0;
    auto add_term = [&](const char *name, double v) {
        r += v;
        terms[name] += v;
    };
    double progress = c.progress_weight * pay;
    add_term("progress", progress);
    sector_paid += progress;
    add_term("time", -c.time_weight * dt_s);
    if (c.shaping_weight && s1 && s) {
        double phi0 = c.shaping_weight * *s, phi1 = terminal ? 0.0 : c.shaping_weight * *s1;
        add_term("shaping", c.gamma * phi1 - phi0);
    }
    if (c.checkpoint_bonus && t.checkpoints > checkpoints)
        add_term("checkpoint", c.checkpoint_bonus * (t.checkpoints - checkpoints));
    if (finished) add_term("finish", c.finish_bonus);
    if (died) {
        add_term("death", -c.death_penalty);
        if (c.death_refund) add_term("death_refund", -c.death_refund * std::max(sector_paid, 0.0));
    }
    if (c.pickup_weight) {
        int pts = t.points(), lvs = t.lives();
        int pend = t.followers();
        if (finished && t.points_at_finish) {
            pts = *t.points_at_finish;
            lvs = *t.lives_at_finish;
            if (t.followers_at_finish) pend = *t.followers_at_finish;
        }
        if (c.pending_followers_as_points) pts += SMALL_BALL_POINTS * pend;
        if (have_points) {
            int dp = pts - points;
            int picked = dp > 0 ? SMALL_BALL_POINTS * ((dp + SMALL_BALL_POINTS - 1) / SMALL_BALL_POINTS) : 0;
            int dl = std::max(0, lvs - lives) * t.life_bonus();
            if (picked || dl) add_term("pickup", c.pickup_weight * double(picked + dl));
        }
        if (finished && !c.pending_followers_as_points) {
            int p_fin = t.followers_at_finish ? *t.followers_at_finish : t.followers();
            if (p_fin) add_term("pickup_followers_finish", c.pickup_weight * double(SMALL_BALL_POINTS * p_fin));
        }
        if (died && c.pickup_death_life) add_term("pickup_death_life", -c.pickup_weight * double(t.life_bonus()));
        points = pts;
        lives = lvs;
        have_points = true;
    }
    if (c.pickup_shaping) {
        double phi1 = terminal ? 0.0 : pk_phi_val(pickup_dist);
        add_term("pickup_shaping", c.gamma * phi1 - pk_phi);
        pk_phi = phi1;
    }
    if (c.lane_weight) {
        double lpay = 0.0;
        if (s1) {
            double lo = c.lane_s[0], hi = c.lane_s[1];
            if (!lane_s_max || rebase) {
                lane_s_max = !lane_s_max ? *s1 : std::max(*lane_s_max, *s1);
            } else if (*s1 > *lane_s_max) {
                double gained = std::min(*s1, hi) - std::max(*lane_s_max, lo);
                if (gained > 0 && pos && proj_point && !on_branch) {
                    double dx = (*pos)[0] - (*proj_point)[0], dy = (*pos)[1] - (*proj_point)[1],
                           dz = (*pos)[2] - (*proj_point)[2];
                    double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                    double closeness = std::max(0.0, 1.0 - d / c.lane_width);
                    lpay = c.lane_weight * closeness * gained;
                }
                lane_s_max = *s1;
            }
        }
        if (c.hold_unsupported) {
            lane_held += lpay;
            lpay = 0.0;
            if (died) lane_held = 0.0;
            else if (finished || !supported || *supported) lpay = lane_held, lane_held = 0.0;
        } else if (died) {
            lpay = 0.0;
        }
        add_term("lane", lpay);
    }
    if (c.key_switch_cost && action) {
        int a = *action;
        if (prev_action && a != *prev_action && s && *s >= c.key_switch_s[0] && *s < c.key_switch_s[1]) {
            add_term("key_switch", -c.key_switch_cost);
        }
        prev_action = a;
    }
    if (!terminal && (c.s3_lane_rate || c.s3_paper_cost) && t.sector() == 3 && pos) {
        double x = (*pos)[0], y = (*pos)[1], z = (*pos)[2];
        int bt = t.ball_type();
        if (c.s3_lane_rate && bt == 0 && 900.0 <= x && x <= 930.0 && -360.0 <= z && z <= -342.0 &&
            y >= 43.0 && !on_branch && proj_point && proj_tangent) {
            double lat = std::abs((x - (*proj_point)[0]) * (*proj_tangent)[2] -
                                  (z - (*proj_point)[2]) * (*proj_tangent)[0]);
            double excess = std::min(2.0, std::max(0.0, lat - 0.25));
            if (excess > 0.0 && dt_s > 0.0) add_term("s3_lane", -c.s3_lane_rate * dt_s * excess);
        }
        if (c.s3_paper_cost && !s3_paper_paid && bt == 1 && 914.0 <= x && x <= 919.0 && 46.0 <= y && y <= 52.0 &&
            -349.0 <= z && z <= -344.0) {
            s3_paper_paid = true;
            add_term("s3_paper", -c.s3_paper_cost);
        }
    }
    sr = srn;
    if (s1) s = s1;
    checkpoints = t.checkpoints;
    total += r;
    return r;
}

// ---------------------------------------------------------------------------------------------- ZoneWallTracker

ZoneWallConfig ZoneWallConfig::from_json(const Json &j) {
    ZoneWallConfig c;
    c.zone_rearm = j.get_double("zone_rearm", 1.0);
    c.wall_push_rate = j.get_double("wall_push_rate", 0.0);
    c.wall_push_everywhere = j.get_bool("wall_push_everywhere", false);
    c.wall_gap = j.get_double("wall_gap", 0.1);
    c.wall_max_ny = j.get_double("wall_max_ny", 0.5);
    c.wall_min_rise = j.get_double("wall_min_rise", 2.0);
    c.wall_push_cos = j.get_double("wall_push_cos", 0.5);
    c.wall_max_progress = j.get_double("wall_max_progress", 2.0);
    if (const Json *zs = j.find("zones"); zs && zs->is_object()) {
        for (const auto &kv : zs->members()) {
            PenaltyZone pz;
            pz.name = kv.first;
            const Json &zv = kv.second;
            pz.penalty = zv.get_double("penalty", 1.5);
            pz.terminal = zv.get_bool("terminal", false);
            pz.wall_push = zv.get_bool("wall_push", false);
            pz.min_steps = int(zv.get_int("min_steps", 1));
            if (const Json *rt = zv.find("rail_touches")) {
                pz.is_contact_zone = true;
                pz.rail_touches = int(rt->as_int());
                if (const Json *sr = zv.find("s"); sr && sr->is_array() && sr->items().size() >= 2) {
                    pz.s_range[0] = sr->at(size_t(0)).as_double();
                    pz.s_range[1] = sr->at(size_t(1)).as_double();
                }
            } else {
                if (const Json *bx = zv.find("box"); bx && bx->is_array() && bx->items().size() >= 4) {
                    for (int k = 0; k < 4; ++k) pz.box[k] = bx->at(size_t(k)).as_double();
                }
                pz.y_below = zv.get_double("y_below", 0.0);
                if (const Json *sb = zv.find("speed_below"); sb && !sb->is_null()) {
                    pz.has_speed_below = true;
                    pz.speed_below = sb->as_double();
                }
            }
            c.zones.push_back(std::move(pz));
        }
    }
    return c;
}

void ZoneWallTracker::reset() {
    zone_in_.clear();
    zone_run_.clear();
    zone_counts_.clear();
    zone_speed_.clear();
}

static bool in_box_zone(const V3 &pos, const PenaltyZone &z, double margin = 0.0) {
    return z.box[0] <= pos[0] && pos[0] <= z.box[1] && z.box[2] <= pos[2] && pos[2] <= z.box[3] &&
           pos[1] < z.y_below + margin;
}

double ZoneWallTracker::step(const GameTracker &t, const TriangleSet &static_tris,
                             const std::vector<V3> &mind_normals, int n_rail_touch,
                             std::optional<double> s_before, std::optional<double> s_after,
                             uint32_t keys, bool world_actions, double dt_s,
                             bool &zone_terminal, std::string *term_name,
                             double *zone_pen_out, double *wall_push_out) {
    zone_terminal = false;
    if (zone_pen_out) *zone_pen_out = 0.0;
    if (wall_push_out) *wall_push_out = 0.0;
    if (!t.obs || !t.obs->ball || !t.obs->ball->found) return 0.0;
    const BallSec &ball = *t.obs->ball;
    V3 pos{ball.pos[0], ball.pos[1], ball.pos[2]};
    double out = 0.0;
    double zpen_tot = 0.0, wpush_tot = 0.0;
    bool wp_here = cfg_.wall_push_everywhere;

    for (const PenaltyZone &z : cfg_.zones) {
        if (z.is_contact_zone) {
            if (zone_in_[z.name]) continue;
            bool hit = s_after && (*s_after >= z.s_range[0] && *s_after <= z.s_range[1]) &&
                       (n_rail_touch >= z.rail_touches);
            if (z.min_steps > 1) {
                int &run = zone_run_[z.name];
                run = hit ? (run + 1) : 0;
                hit = run >= z.min_steps;
            }
            if (hit) {
                out += -z.penalty;
                zpen_tot += -z.penalty;
                zone_counts_[z.name] += 1;
                zone_in_[z.name] = true;
                if (z.terminal) {
                    zone_terminal = true;
                    if (term_name) *term_name = z.name;
                }
            }
            continue;
        }
        bool inside = in_box_zone(pos, z, 0.0);
        if (z.has_speed_below) {
            auto &st = zone_speed_[z.name];
            bool has_prev = st.has_prev;
            V3 prev = st.prev;
            st.prev = pos;
            st.has_prev = true;
            if (!inside) {
                st.seen_out = true;
                st.slow = 0;
                inside = false;
            } else if (!st.seen_out || !has_prev || dt_s <= 0.0) {
                inside = false;
            } else {
                double v = std::hypot(pos[0] - prev[0], pos[2] - prev[2]) / dt_s;
                st.slow = (v < z.speed_below) ? (st.slow + 1) : 0;
                inside = st.slow >= z.min_steps;
            }
        }
        if (inside && z.wall_push) wp_here = true;
        if (inside && !zone_in_[z.name]) {
            out += -z.penalty;
            zpen_tot += -z.penalty;
            zone_counts_[z.name] += 1;
            zone_in_[z.name] = true;
            if (z.terminal) {
                zone_terminal = true;
                if (term_name) *term_name = z.name;
            }
        } else if (zone_in_[z.name] && !in_box_zone(pos, z, cfg_.zone_rearm)) {
            zone_in_[z.name] = false;
        }
    }

    if (cfg_.wall_push_rate > 0.0 && wp_here && !mind_normals.empty() && dt_s > 0.0 && (keys & 0xF)) {
        double prog = (s_after && s_before) ? (*s_after - *s_before) / dt_s : 0.0;
        if (prog < cfg_.wall_max_progress) {
            double push[3] = {0.0, 0.0, 0.0};
            if (world_actions || !t.obs->cams) {
                push[0] = double(bool(keys & KEY_RIGHT)) - double(bool(keys & KEY_LEFT));
                push[2] = double(bool(keys & KEY_UP)) - double(bool(keys & KEY_DOWN));
            } else {
                const float *m = t.obs->cams->cams[0].matrix;
                auto add_dir = [&](int row, double sign) {
                    double dx = sign * double(m[3 * row]), dz = sign * double(m[3 * row + 2]);
                    double n = std::hypot(dx, dz);
                    if (n > 1e-9) push[0] += dx / n, push[2] += dz / n;
                };
                if (keys & KEY_UP) add_dir(2, 1.0);
                if (keys & KEY_DOWN) add_dir(2, -1.0);
                if (keys & KEY_LEFT) add_dir(0, -1.0);
                if (keys & KEY_RIGHT) add_dir(0, 1.0);
            }
            double pn = std::hypot(push[0], push[2]);
            if (pn > 1e-9) {
                push[0] /= pn;
                push[2] /= pn;
                double radius = double(ball.extra_radius);
                if (radius == 0.0) radius = 2.0;
                double bottom = pos[1] - radius;
                const auto &mind = t.obs->mind;
                for (size_t j = 0; j < mind.size() && j < mind_normals.size(); ++j) {
                    double g = double(mind[j].gap);
                    const V3 &n = mind_normals[j];
                    if (g > cfg_.wall_gap || std::abs(n[1]) > cfg_.wall_max_ny) continue;
                    double ln = std::hypot(n[0], n[2]);
                    if (ln < 1e-9) continue;
                    double nhx = n[0] / ln, nhz = n[2] / ln;
                    V3 probe{pos[0] - n[0] * (radius + g) - nhx * 0.25, bottom + 6.5,
                             pos[2] - n[2] * (radius + g) - nhz * 0.25};
                    double top = static_tris.ray_down(probe);
                    if (!std::isnan(top) && top > bottom + cfg_.wall_min_rise) {
                        double c = -(push[0] * nhx + push[2] * nhz);
                        if (c >= cfg_.wall_push_cos) {
                            double wp = -cfg_.wall_push_rate * dt_s;
                            out += wp;
                            wpush_tot += wp;
                            break;
                        }
                    }
                }
            }
        }
    }
    if (zone_pen_out) *zone_pen_out = zpen_tot;
    if (wall_push_out) *wall_push_out = wpush_tot;
    return out;
}

// ---------------------------------------------------------------------------------------------- StallTracker

void StallTracker::reset(std::optional<double> s0, bool branch) {
    mark_s_ = s0 ? *s0 : -std::numeric_limits<double>::infinity();
    mark_frame_ = 0;
    move_frame_ = 0;
    stall_branch_ = branch;
}

int64_t StallTracker::update(int64_t frame, std::optional<double> s, bool branch, std::optional<double> speed,
                             double progress, std::optional<double> pause_speed, int64_t hard_limit, int64_t window,
                             double rules_stall_pause_speed) {
    if (s && (branch != stall_branch_ || *s > mark_s_ + progress)) {
        mark_s_ = *s;
        mark_frame_ = frame;
        stall_branch_ = branch;
    }
    int64_t since = frame - mark_frame_;
    if (pause_speed) {
        double thresh = branch ? std::min(rules_stall_pause_speed, *pause_speed) : *pause_speed;
        if (speed && *speed > thresh) move_frame_ = frame;
        since = std::min(since, frame - move_frame_);
        if (frame - mark_frame_ >= hard_limit) since = window;
    }
    return since;
}

}  // namespace ballrain
