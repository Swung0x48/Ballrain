#ifndef BALLRAIN_BUILD_DLL
#define BALLRAIN_BUILD_DLL
#endif
#include "ballrain/c_api.h"

#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "ballrain/features.h"
#include "ballrain/geometry.h"
#include "ballrain/json.h"
#include "ballrain/pickups.h"
#include "ballrain/reward.h"
#include "ballrain/shm_channel.h"
#include "ballrain/state.h"
#include "ballrain/vecenv_pool.h"
#include "ballrain/wire.h"

using namespace ballrain;

namespace {

thread_local std::string g_last_err;
thread_local std::string g_last_events;

void set_err(const char *msg) { g_last_err = msg ? msg : ""; }

struct FxHandle {
    FeatureExtractor fx;
    GameTracker tracker;
    std::shared_ptr<PickupState> pickups;
    bool pickup_started = false;

    FxHandle(FeatureConfig cfg, int level) : fx(std::move(cfg)), tracker(level) {
        if (fx.config().pickups && !fx.config().placements_dir.empty()) {
            pickups = std::make_shared<PickupState>(level, fx.config().placements_dir);
            tracker.pickups = pickups;
        }
    }
};

struct ShmMapHandle {
    std::shared_ptr<ShmMapping> map;
};

std::shared_ptr<LevelGeometry> build_conformal_geo(
    const double *tri_a, const double *tri_b, const double *tri_c, const int64_t *tri_owner, uint64_t n_tris,
    const double *rail_a, const double *rail_b, const double *rail_c, const int64_t *rail_owner, uint64_t n_rails,
    const double *edge_s0, const double *edge_s1, uint64_t n_edges, uint64_t key) {
    auto g = LevelGeometry::from_conformal(
        reinterpret_cast<const V3 *>(tri_a), reinterpret_cast<const V3 *>(tri_b), reinterpret_cast<const V3 *>(tri_c),
        tri_owner, size_t(n_tris),
        reinterpret_cast<const V3 *>(rail_a), reinterpret_cast<const V3 *>(rail_b), reinterpret_cast<const V3 *>(rail_c),
        rail_owner, size_t(n_rails),
        reinterpret_cast<const V3 *>(edge_s0), reinterpret_cast<const V3 *>(edge_s1), size_t(n_edges), key);
    return std::shared_ptr<LevelGeometry>(std::move(g));
}

EngineConfig parse_engine_cfg(const Json &j) {
    EngineConfig c;
    c.binary = j.get_string("binary", "");
    c.root = j.get_string("root", "");
    c.ball_order = j.get_string("ball_order", c.ball_order);
    if (const Json *v = j.find("boot_ticks"); v && !v->is_null()) c.boot_ticks = v->as_int();
    if (const Json *v = j.find("hidden_ticks"); v && !v->is_null()) c.hidden_ticks = v->as_int();
    if (const Json *v = j.find("reset_nmc"); v && !v->is_null()) c.reset_nmc = v->as_int();
    if (const Json *v = j.find("reset_seed"); v && !v->is_null()) c.reset_seed = v->as_int();
    if (const Json *v = j.find("reset_frame"); v && !v->is_null()) c.reset_frame = v->as_int();
    c.legacy_edit = j.get_bool("legacy_edit", c.legacy_edit);
    c.reset_precision = j.get_bool("reset_precision", c.reset_precision);
    c.orig_random = j.get_bool("orig_random", c.orig_random);
    c.log = j.get_bool("log", c.log);
    c.background = j.get_bool("background", c.background);
    if (const Json *ee = j.find("extra_env"); ee && ee->is_object()) {
        for (const auto &kv : ee->entries()) {
            c.extra_env.emplace_back(kv.first, kv.second.as_string());
        }
    }
    return c;
}

EnvConfig parse_env_cfg(const Json &j) {
    EnvConfig c;
    c.level = int(j.get_int("level", c.level));
    c.delta = float(j.get_double("delta_ms", double(c.delta)));
    c.action_repeat = int(j.get_int("action_repeat", c.action_repeat));
    c.world_actions = j.get_bool("world_actions", c.world_actions);
    if (const Json *v = j.find("repress_stale_keys"); v && !v->is_null()) c.repress_stale_keys = v->as_bool();
    c.camera_quarter_tol = j.get_double("camera_quarter_tol", c.camera_quarter_tol);
    c.camera_turn_grace_ms = j.get_double("camera_turn_grace_ms", c.camera_turn_grace_ms);
    c.esc_frames = int(j.get_int("esc_frames", c.esc_frames));
    c.mask_keys_while_paused = j.get_bool("mask_keys_while_paused", c.mask_keys_while_paused);
    c.pause_keys = uint32_t(j.get_int("pause_keys", int64_t(c.pause_keys)));
    if (const Json *v = j.find("max_pause_frames"); v) {
        if (v->is_null()) c.max_pause_frames.reset();
        else c.max_pause_frames = v->as_int();
    }
    if (const Json *v = j.find("max_episode_pause_frames"); v) {
        if (v->is_null()) c.max_episode_pause_frames.reset();
        else c.max_episode_pause_frames = v->as_int();
    }
    c.per_life = j.get_bool("per_life", c.per_life);
    if (const Json *v = j.find("max_episode_frames"); v && !v->is_null()) c.max_episode_frames = v->as_int();
    if (const Json *v = j.find("max_process_frames"); v && !v->is_null()) c.max_process_frames = v->as_int();
    c.idle_keys = uint32_t(j.get_int("idle_keys", int64_t(c.idle_keys)));
    c.skip_tutorial = j.get_bool("skip_tutorial", c.skip_tutorial);
    c.timeout_ms = uint32_t(j.get_int("timeout_ms", int64_t(c.timeout_ms)));
    c.obs_timeout_s = j.get_double("obs_timeout_s", c.obs_timeout_s);
    c.hello_timeout_s = j.get_double("hello_timeout_s", c.hello_timeout_s);
    c.sr_tail = int(j.get_int("sr_tail", c.sr_tail));
    c.respawn_limit_frames = uint32_t(j.get_int("respawn_limit_frames", int64_t(c.respawn_limit_frames)));
    c.body_radius = j.get_double("body_radius", c.body_radius);
    c.skip_render = j.get_bool("skip_render", c.skip_render);
    c.start_check = j.get_bool("start_check", c.start_check);
    c.start_retries = int(j.get_int("start_retries", c.start_retries));
    c.rest_speed = j.get_double("rest_speed", c.rest_speed);
    c.rest_max_frames = j.get_int("rest_max_frames", c.rest_max_frames);
    c.own_camera = j.get_bool("own_camera", c.own_camera);
    c.own_cam_quarter = int(j.get_int("own_cam_quarter", c.own_cam_quarter));
    c.collect_invisible = j.get_bool("collect_invisible", c.collect_invisible);
    c.pickups_dir = j.get_string("pickups_dir", c.pickups_dir);
    if (const Json *zw = j.find("zone_wall"); zw && zw->is_object()) c.zone_wall = ZoneWallConfig::from_json(*zw);
    if (const Json *xs = j.find("exclude_starts"); xs && xs->is_array()) {
        for (const auto &r : xs->items()) {
            if (r.is_array() && r.items().size() >= 2)
                c.exclude_starts.emplace_back(r.at(size_t(0)).as_int(), r.at(size_t(1)).as_int());
        }
    }
    c.stall_hard_limit = j.get_int("stall_hard_limit", c.stall_hard_limit);
    c.stall_window = j.get_int("stall_window", c.stall_window);
    c.stall_progress = j.get_double("stall_progress", c.stall_progress);
    c.auto_collect = j.get_bool("auto_collect", c.auto_collect);
    c.collect_hold_arrows = j.get_bool("collect_hold_arrows", c.collect_hold_arrows);
    c.collect_max_frames = int(j.get_int("collect_max_frames", c.collect_max_frames));
    c.collect_chunk = int(j.get_int("collect_chunk", c.collect_chunk));
    c.collect_margin_frames = int(j.get_int("collect_margin_frames", c.collect_margin_frames));
    c.esc_requires_control = j.get_bool("esc_requires_control", c.esc_requires_control);
    if (const Json *cp = j.find("collect_points"); cp && cp->is_array()) {
        c.has_collect_points = true;
        for (const auto &pt : cp->items()) {
            if (pt.is_array() && pt.items().size() >= 2)
                c.collect_points.emplace_back(int(pt.at(size_t(0)).as_int()), pt.at(size_t(1)).as_double());
        }
    }
    c.prune = j.get_string("prune", c.prune);
    c.trace_sample = j.get_double("trace_sample", c.trace_sample);
    c.copy_name = j.get_string("copy_name", c.copy_name);
    return c;
}

RewardConfig parse_reward_cfg(const Json &j) {
    if (j.get_string("mode", "sr") == "sr") return RewardConfig::from_json(j);
    // Allow HS/custom reward config objects using the same numeric fields.
    Json copy = j;
    copy.set("mode", Json::string("sr"));
    return RewardConfig::from_json(copy);
}

}  // namespace

extern "C" {

const char *br_last_error(void) { return g_last_err.c_str(); }

void *br_fx_create(const char *feat_json, int32_t level) {
    try {
        FeatureConfig cfg = feat_json && *feat_json ? FeatureConfig::from_json(Json::parse(feat_json))
                                                    : FeatureConfig();
        return new FxHandle(std::move(cfg), level);
    } catch (const std::exception &e) {
        set_err(e.what());
        return nullptr;
    }
}

void br_fx_destroy(void *fx) { delete static_cast<FxHandle *>(fx); }

int32_t br_fx_size(void *fx) {
    return fx ? int32_t(static_cast<FxHandle *>(fx)->fx.size()) : -1;
}

int32_t br_fx_offset(void *fx, const char *block_name) {
    if (!fx || !block_name) return -1;
    return int32_t(static_cast<FxHandle *>(fx)->fx.try_offset(block_name));
}

int32_t br_fx_reset_episode(void *fx, int32_t respawn) {
    try {
        auto *h = static_cast<FxHandle *>(fx);
        h->fx.reset_episode();
        if (h->pickups) {
            if (respawn) h->pickups->respawn(h->tracker);
            else h->pickups->start(h->tracker);
            h->pickup_started = true;
        }
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_fx_enable_pickups(void *fx, int32_t level, const char *placements_dir) {
    try {
        auto *h = static_cast<FxHandle *>(fx);
        h->pickups = std::make_shared<PickupState>(level, placements_dir ? placements_dir : "");
        h->tracker.pickups = h->pickups;
        h->pickup_started = false;
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_fx_set_conformal(
    void *fx,
    const double *tri_a, const double *tri_b, const double *tri_c, const int64_t *tri_owner, uint64_t n_tris,
    const double *rail_a, const double *rail_b, const double *rail_c, const int64_t *rail_owner, uint64_t n_rails,
    const double *edge_s0, const double *edge_s1, uint64_t n_edges,
    uint64_t key) {
    try {
        auto *h = static_cast<FxHandle *>(fx);
        h->fx.set_conformal_geometry(build_conformal_geo(
            tri_a, tri_b, tri_c, tri_owner, n_tris,
            rail_a, rail_b, rail_c, rail_owner, n_rails,
            edge_s0, edge_s1, n_edges, key));
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_fx_merge_level_stream(void *fx, const uint8_t *lvl_bytes, uint64_t len) {
    try {
        auto *h = static_cast<FxHandle *>(fx);
        size_t used = 0;
        auto msgs = parse_level_stream(reinterpret_cast<const char *>(lvl_bytes), size_t(len), &used);
        for (const auto &lm : msgs) h->tracker.merge_level(lm);
        return int32_t(msgs.size());
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_fx_update_obs(void *fx, const uint8_t *obs_bytes, uint64_t len) {
    try {
        auto *h = static_cast<FxHandle *>(fx);
        Observation o = parse_observation(reinterpret_cast<const char *>(obs_bytes), size_t(len));
        h->tracker.update(std::move(o));
        if (h->pickups) {
            if (!h->pickup_started) {
                h->pickups->start(h->tracker);
                h->pickup_started = true;
            }
            const Observation *cur = h->tracker.obs ? &*h->tracker.obs : nullptr;
            if (cur && cur->ball) {
                double bp[3] = {double(cur->ball->pos[0]), double(cur->ball->pos[1]), double(cur->ball->pos[2])};
                h->pickups->update(h->tracker, bp);
            } else {
                h->pickups->update(h->tracker, nullptr);
            }
        }
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_fx_compute(void *fx, float *obs_out, uint64_t obs_out_len,
                      int32_t own_cam_quarter, int32_t collect_invisible) {
    try {
        auto *h = static_cast<FxHandle *>(fx);
        if (!obs_out || obs_out_len < uint64_t(h->fx.size())) {
            set_err("obs_out buffer too small");
            return -1;
        }
        h->fx.compute_into(h->tracker, obs_out, nullptr);
        if (own_cam_quarter >= 0) h->fx.apply_own_camera(obs_out, own_cam_quarter);
        if (collect_invisible) h->fx.apply_collect_invisible(obs_out, h->tracker.followers());
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

void *br_shm_create(const char *map_name, uint32_t num_slots, uint32_t slot_stride) {
    try {
        if (!map_name || !*map_name) throw Error("map_name required");
        auto *h = new ShmMapHandle();
        h->map = ShmMapping::create(map_name, num_slots,
                                    slot_stride ? slot_stride : BR_SHM_DEFAULT_SLOT_STRIDE);
        return h;
    } catch (const std::exception &e) {
        set_err(e.what());
        return nullptr;
    }
}

void br_shm_destroy(void *map) { delete static_cast<ShmMapHandle *>(map); }

int32_t br_shm_slot_name(void *map, uint32_t slot_idx, char *buf, uint32_t buf_cap) {
    try {
        auto *h = static_cast<ShmMapHandle *>(map);
        std::string s = h->map->slot_sock_name(slot_idx);
        if (buf && buf_cap > 0) {
            size_t n = std::min(s.size(), size_t(buf_cap - 1));
            std::memcpy(buf, s.data(), n);
            buf[n] = '\0';
        }
        return int32_t(s.size());
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

void *br_shm_channel_open(void *map, uint32_t slot_idx) {
    try {
        auto *h = static_cast<ShmMapHandle *>(map);
        return new ShmSlotChannel(h->map, slot_idx);
    } catch (const std::exception &e) {
        set_err(e.what());
        return nullptr;
    }
}

void br_shm_channel_close(void *chan) {
    auto *c = static_cast<ShmSlotChannel *>(chan);
    if (c) {
        c->close();
        delete c;
    }
}

int32_t br_shm_channel_wait_hello(void *chan, double timeout_s,
                                  uint32_t *mod_state_out, uint32_t *frames_done_out) {
    try {
        auto *c = static_cast<ShmSlotChannel *>(chan);
        ChanHeader h = c->wait_hello(timeout_s, nullptr);
        if (mod_state_out) *mod_state_out = uint32_t(h.mod_state);
        if (frames_done_out) *frames_done_out = h.frames_done;
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_shm_channel_wait_obs(void *chan, double timeout_s,
                                uint8_t *buf, uint32_t buf_cap, uint32_t *len_out) {
    try {
        auto *c = static_cast<ShmSlotChannel *>(chan);
        const char *ptr = nullptr;
        size_t len = 0;
        if (!c->wait_obs_view(timeout_s, ptr, len, nullptr)) return 1;  // ended
        if (len_out) *len_out = uint32_t(len);
        if (len > buf_cap) {
            c->ack_obs();
            set_err("obs buffer too small");
            return -1;
        }
        if (buf && len > 0) std::memcpy(buf, ptr, len);
        c->ack_obs();
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_shm_channel_send_act(void *chan, const float *deltas, const uint32_t *keys,
                                uint32_t n_frames, uint32_t repeat, uint64_t stop_mask,
                                uint16_t flags, uint32_t obs_mask) {
    try {
        auto *c = static_cast<ShmSlotChannel *>(chan);
        Action a;
        a.repeat = repeat;
        a.stop_mask = stop_mask;
        a.flags = flags;
        a.obs_mask = obs_mask;
        a.frames.reserve(n_frames);
        for (uint32_t i = 0; i < n_frames; ++i) a.frames.push_back({deltas[i], keys[i]});
        c->send_action(a);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

void *br_vecenv_create(const char *cfg_json) {
    try {
        Json j = Json::parse(cfg_json ? cfg_json : "{}");
        VecEnvConfig c;
        c.n_envs = int(j.get_int("n_envs", c.n_envs));
        c.run_root = j.get_string("run_root", ".");
        if (const Json *roots = j.find("env_roots"); roots && roots->is_array()) {
            for (const auto &it : roots->items()) c.env_roots.push_back(it.as_string());
        }
        c.use_shm = j.get_bool("use_shm", c.use_shm);
        c.shm_prefix = j.get_string("shm_prefix", c.shm_prefix);
        c.shm_slot_stride = uint32_t(j.get_int("shm_slot_stride", int64_t(c.shm_slot_stride)));
        c.affinity_mask = uint64_t(j.get_int("affinity_mask", 0));
        c.auto_reset = j.get_bool("auto_reset", c.auto_reset);
        c.starts_pack_path = j.get_string("starts_pack_path", "");
        c.starts_pack_sha256 = j.get_string("starts_pack_sha256", "");
        c.seed = uint64_t(j.get_int("seed", 0));
        if (const Json *sf = j.find("start_frames"); sf && sf->is_array()) {
            for (const auto &it : sf->items()) c.start_frames.push_back(it.as_int());
        }
        if (const Json *sc = j.find("starts_cfg"); sc && sc->is_object()) c.starts_cfg = *sc;
        if (const Json *wc = j.find("worker"); wc && wc->is_object()) c.worker_cfg = *wc;
        if (const Json *ej = j.find("engine")) c.eng_cfg = parse_engine_cfg(*ej);
        if (const Json *evj = j.find("env")) c.env_cfg = parse_env_cfg(*evj);
        if (const Json *fj = j.find("features")) c.feat_cfg = FeatureConfig::from_json(*fj);
        if (const Json *rj = j.find("reward")) c.rew_cfg = parse_reward_cfg(*rj);
        if (c.env_cfg.zone_wall.zones.empty() && !c.env_cfg.zone_wall.wall_push_everywhere &&
            (c.worker_cfg.find("zones") || c.worker_cfg.find("wall_push_rate") ||
             c.worker_cfg.find("wall_push_everywhere"))) {
            c.env_cfg.zone_wall = ZoneWallConfig::from_json(c.worker_cfg);
        }
        if (const Json *pr = c.worker_cfg.find("prune"); pr && pr->is_string()) {
            c.env_cfg.prune = pr->as_string();
        }
        if (const Json *ts = c.worker_cfg.find("trace_sample"); ts && ts->is_number()) {
            c.env_cfg.trace_sample = ts->as_double();
        }
        return new VecEnvPool(std::move(c));
    } catch (const std::exception &e) {
        set_err(e.what());
        return nullptr;
    }
}

void br_vecenv_destroy(void *pool) { delete static_cast<VecEnvPool *>(pool); }

int32_t br_vecenv_n_envs(void *pool) {
    return pool ? int32_t(static_cast<VecEnvPool *>(pool)->n_envs()) : -1;
}

int32_t br_vecenv_obs_size(void *pool) {
    return pool ? int32_t(static_cast<VecEnvPool *>(pool)->obs_size()) : -1;
}

int32_t br_vecenv_shm_active(void *pool) {
    return pool && static_cast<VecEnvPool *>(pool)->shm_active() ? 1 : 0;
}

int32_t br_vecenv_shm_name(void *pool, char *buf, uint32_t buf_cap) {
    if (!pool) return -1;
    const std::string &s = static_cast<VecEnvPool *>(pool)->shm_name();
    if (buf && buf_cap > 0) {
        size_t n = std::min(s.size(), size_t(buf_cap - 1));
        std::memcpy(buf, s.data(), n);
        buf[n] = '\0';
    }
    return int32_t(s.size());
}

int32_t br_vecenv_set_conformal(
    void *pool,
    const double *tri_a, const double *tri_b, const double *tri_c, const int64_t *tri_owner, uint64_t n_tris,
    const double *rail_a, const double *rail_b, const double *rail_c, const int64_t *rail_owner, uint64_t n_rails,
    const double *edge_s0, const double *edge_s1, uint64_t n_edges,
    uint64_t key) {
    try {
        static_cast<VecEnvPool *>(pool)->set_conformal_geometry(build_conformal_geo(
            tri_a, tri_b, tri_c, tri_owner, n_tris,
            rail_a, rail_b, rail_c, rail_owner, n_rails,
            edge_s0, edge_s1, n_edges, key));
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_set_start_frames(void *pool, const int64_t *frames, uint64_t n_frames) {
    try {
        std::vector<int64_t> v(frames, frames + n_frames);
        static_cast<VecEnvPool *>(pool)->set_start_frames(v);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_set_curriculum(void *pool, const char *curriculum_json) {
    try {
        if (!pool) throw Error("null pool");
        Json j = Json::parse(curriculum_json ? curriculum_json : "{}");
        static_cast<VecEnvPool *>(pool)->set_curriculum(j);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_set_version(void *pool, int32_t version) {
    try {
        if (!pool) throw Error("null pool");
        static_cast<VecEnvPool *>(pool)->set_version(version);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_reset_ex(void *pool, float *obs_out, int32_t *sector_out, int32_t *ball_type_out,
                           int64_t *frames_out, uint8_t *ok_out, uint8_t *new_proc_out, int64_t *ep_id_out,
                           int32_t relaunch) {
    try {
        VecEnvResetBuffers b;
        b.obs_out = obs_out;
        b.sector_out = sector_out;
        b.ball_type_out = ball_type_out;
        b.frames_out = frames_out;
        b.ok_out = ok_out;
        b.new_proc_out = new_proc_out;
        b.ep_id_out = ep_id_out;
        static_cast<VecEnvPool *>(pool)->reset_all(b, relaunch != 0);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_reset(void *pool, float *obs_out, int32_t *sector_out, int32_t *ball_type_out,
                        int64_t *frames_out, uint8_t *ok_out, uint8_t *new_proc_out, int32_t relaunch) {
    return br_vecenv_reset_ex(pool, obs_out, sector_out, ball_type_out, frames_out, ok_out, new_proc_out, nullptr,
                              relaunch);
}

int32_t br_vecenv_step_ex(void *pool, const int32_t *actions,
                          float *obs_out, float *trunc_obs_out, float *rew_out,
                          uint8_t *term_out, uint8_t *trunc_out, float *sr_out, float *s_out,
                          int32_t *sector_out, int32_t *ball_type_out, int64_t *frames_out,
                          double *ep_ret_out, int32_t *ep_steps_out,
                          uint8_t *ep_end_out, uint8_t *new_proc_out,
                          int64_t *ep_id_out, uint8_t *past_cp_out, int64_t *step_frames_out) {
    try {
        VecEnvStepBuffers b;
        b.actions = actions;
        b.obs_out = obs_out;
        b.trunc_obs_out = trunc_obs_out;
        b.rew_out = rew_out;
        b.term_out = term_out;
        b.trunc_out = trunc_out;
        b.sr_out = sr_out;
        b.s_out = s_out;
        b.sector_out = sector_out;
        b.ball_type_out = ball_type_out;
        b.frames_out = frames_out;
        b.ep_ret_out = ep_ret_out;
        b.ep_steps_out = ep_steps_out;
        b.ep_end_out = ep_end_out;
        b.new_proc_out = new_proc_out;
        b.ep_id_out = ep_id_out;
        b.past_cp_out = past_cp_out;
        b.step_frames_out = step_frames_out;
        static_cast<VecEnvPool *>(pool)->step_all(b);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_step(void *pool, const int32_t *actions,
                       float *obs_out, float *trunc_obs_out, float *rew_out,
                       uint8_t *term_out, uint8_t *trunc_out, float *sr_out, float *s_out,
                       int32_t *sector_out, int32_t *ball_type_out, int64_t *frames_out,
                       double *ep_ret_out, int32_t *ep_steps_out,
                       uint8_t *ep_end_out, uint8_t *new_proc_out) {
    return br_vecenv_step_ex(pool, actions, obs_out, trunc_obs_out, rew_out, term_out, trunc_out, sr_out, s_out,
                             sector_out, ball_type_out, frames_out, ep_ret_out, ep_steps_out, ep_end_out,
                             new_proc_out, nullptr, nullptr, nullptr);
}

int32_t br_vecenv_async_start(void *pool, int32_t relaunch) {
    try {
        if (!pool) throw Error("null pool");
        static_cast<VecEnvPool *>(pool)->async_start(relaunch != 0);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_async_poll(void *pool, int32_t min_ready, int32_t coalesce_us, int32_t timeout_ms,
                             int32_t *slot_ids_out, uint8_t *has_step_out, uint8_t *has_obs_out,
                             float *obs_out, float *trunc_obs_out, float *rew_out,
                             uint8_t *term_out, uint8_t *trunc_out, float *sr_out, float *s_out,
                             int32_t *sector_out, int32_t *ball_type_out, int64_t *frames_out,
                             double *ep_ret_out, int32_t *ep_steps_out,
                             uint8_t *ep_end_out, uint8_t *new_proc_out,
                             int64_t *ep_id_out, int64_t *next_ep_id_out,
                             uint8_t *past_cp_out, int64_t *step_frames_out) {
    try {
        if (!pool) throw Error("null pool");
        VecEnvAsyncPollBuffers b;
        b.slot_ids_out = slot_ids_out;
        b.has_step_out = has_step_out;
        b.has_obs_out = has_obs_out;
        b.obs_out = obs_out;
        b.trunc_obs_out = trunc_obs_out;
        b.rew_out = rew_out;
        b.term_out = term_out;
        b.trunc_out = trunc_out;
        b.sr_out = sr_out;
        b.s_out = s_out;
        b.sector_out = sector_out;
        b.ball_type_out = ball_type_out;
        b.frames_out = frames_out;
        b.ep_ret_out = ep_ret_out;
        b.ep_steps_out = ep_steps_out;
        b.ep_end_out = ep_end_out;
        b.new_proc_out = new_proc_out;
        b.ep_id_out = ep_id_out;
        b.next_ep_id_out = next_ep_id_out;
        b.past_cp_out = past_cp_out;
        b.step_frames_out = step_frames_out;
        return static_cast<VecEnvPool *>(pool)->async_poll(min_ready, coalesce_us, timeout_ms, b);
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

int32_t br_vecenv_async_submit(void *pool, int32_t count, const int32_t *slot_ids, const int32_t *actions) {
    try {
        if (!pool) throw Error("null pool");
        static_cast<VecEnvPool *>(pool)->async_submit(count, slot_ids, actions);
        return 0;
    } catch (const std::exception &e) {
        set_err(e.what());
        return -1;
    }
}

const char *br_vecenv_drain_events(void *pool, uint32_t *len_out) {
    try {
        if (!pool) throw Error("null pool");
        g_last_events = static_cast<VecEnvPool *>(pool)->drain_events_json();
        if (len_out) *len_out = uint32_t(g_last_events.size());
        return g_last_events.c_str();
    } catch (const std::exception &e) {
        set_err(e.what());
        if (len_out) *len_out = 0;
        return nullptr;
    }
}

void br_vecenv_close(void *pool) {
    if (pool) static_cast<VecEnvPool *>(pool)->close();
}

}  // extern "C"
