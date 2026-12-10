#include "ballrain/features.h"
#include "ballrain/reach_block.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <set>

namespace ballrain {

static constexpr double PI = 3.141592653589793;  // math.pi
static constexpr double GEOM_EPS = 0.05, NO_CONTACT_GAP = 2.0, SUPPORT_GAP = 1.0;
static constexpr double CONTACT_MERGE_COS = 0.85;
static constexpr double CONTACT_GAP_BUCKET = 0.05;
static constexpr double CONTACT_SIDE_LAT = 0.4;
static constexpr double CONTACT_TOUCH_GAP = 0.1;
static const char *SURFACE_SLOTS[] = {"none", "stone", "wood", "metal", "other"};
static constexpr uint8_t IVP_ST_BALL = 3;
static const char *SYNTHETIC_LEVEL_MARKER = "Ballrain_SyntheticLevel";

static inline double norm3(const double *d) { return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]); }
static inline double clipd(double v, double lo, double hi) { return std::min(std::max(v, lo), hi); }

// features.to_frame
static inline V3 to_frame(const V3 &v, const V3 &r, const V3 &f) {
    return {v[0] * r[0] + v[2] * r[2], v[1], v[0] * f[0] + v[2] * f[2]};
}

// ---------------------------------------------------------------------------------------------- config

FeatureConfig FeatureConfig::host_view(const Json &j) {
    Json k = Json::object();
    for (auto &kv : j.members()) {
        Json one = Json::object();
        one.set(kv.first, kv.second);
        try {
            from_json(one);  // a field this build parses on its own
        } catch (const Error &) {
            continue;  // unknown to this build (a newer feature set's): the module's business
        }
        if (kv.first != "version") k.set(kv.first, kv.second);
    }
    FeatureConfig c = from_json(k);  // version: f6 / f7 by the reach flag (its layout is not used)
    return c;
}

FeatureConfig FeatureConfig::from_json(const Json &j) {
    FeatureConfig c;
    auto tuple = [](const Json &v) {
        std::vector<double> out;
        if (v.is_array())
            for (auto &x : v.items()) out.push_back(x.as_double());
        return out;
    };
    for (auto &kv : j.members()) {
        const std::string &k = kv.first;
        const Json &v = kv.second;
        if (k == "version") c.version = v.as_string();
        else if (k == "camera") c.camera = v.as_string();
        else if (k == "pos_scale") c.pos_scale = v.as_double();
        else if (k == "vel_scale") c.vel_scale = v.as_double();
        else if (k == "angvel_scale") c.angvel_scale = v.as_double();
        else if (k == "absolute_position") c.absolute_position = v.as_bool();
        else if (k == "height_grid") c.height_grid = int(v.as_int());
        else if (k == "height_spacing") c.height_spacing = v.as_double();
        else if (k == "height_clip") c.height_clip = v.as_double();
        else if (k == "height_up") c.height_up = v.as_double();
        else if (k == "fan_dirs") c.fan_dirs = int(v.as_int());
        else if (k == "fan_step") c.fan_step = v.as_double();
        else if (k == "fan_max") c.fan_max = v.as_double();
        else if (k == "fan_rule") c.fan_rule = v.as_string();
        else if (k == "fan_step_drop") c.fan_step_drop = v.as_double();
        else if (k == "fan_drop") c.fan_drop = v.as_double();
        else if (k == "fan_up") c.fan_up = v.as_double();
        else if (k == "mesh_edge") c.mesh_edge = v.as_bool();
        else if (k == "rail_radius") c.rail_radius = v.as_double();
        else if (k == "path_source") c.path_source = v.as_string();
        else if (k == "path_dir") c.path_dir = v.is_null() ? "" : v.as_string();
        else if (k == "path_sha256") c.path_sha256 = v.is_null() ? "" : v.as_string();
        else if (k == "branch_dir") c.branch_dir = v.is_null() ? "" : v.as_string();
        else if (k == "branch_sha256") {
            c.branch_sha256 = v.is_null() ? "" : v.as_string();
            if (!c.branch_sha256.empty() && c.branch_sha256.size() != 64) throw Error("features.branch_sha256");
        }
        else if (k == "path_lateral_scale") c.path_lateral_scale = v.as_double();
        else if (k == "path_back") c.path_back = v.as_double();
        else if (k == "path_ahead") c.path_ahead = v.as_double();
        else if (k == "path_margin") c.path_margin = v.as_double();
        else if (k == "path_reacquire") c.path_reacquire = v.as_double();
        else if (k == "waypoints") c.waypoints = int(v.as_int());
        else if (k == "waypoint_spacing") c.waypoint_spacing = v.as_double();
        else if (k == "far_waypoints") c.far_waypoints = tuple(v);
        else if (k == "ref_speed_at") c.ref_speed_at = tuple(v);
        else if (k == "bodies") c.bodies = int(v.as_int());
        else if (k == "body_radius") c.body_radius = v.as_double();
        else if (k == "dynamic_geometry") c.dynamic_geometry = v.as_bool();
        else if (k == "counters") c.counters = v.as_bool();
        else if (k == "score_counters") c.score_counters = v.as_bool();
        else if (k == "hs_block") c.hs_block = v.as_bool();
        else if (k == "follower_sources") c.follower_sources = int(v.as_int());
        else if (k == "checkpoint_frames_scale") c.checkpoint_frames_scale = v.as_double();
        else if (k == "clip") c.clip = v.as_double();
        else if (k == "reach") c.reach = v.as_bool();
        else if (k == "reach_version") c.reach_version = v.is_null() ? "" : v.as_string();
        else if (k == "reach_dir") c.reach_dir = v.is_null() ? "" : v.as_string();
        else if (k == "reach_mech_dir") c.reach_mech_dir = v.is_null() ? "" : v.as_string();
        else if (k == "pickups") c.pickups = v.as_bool();
        else if (k == "pickup_scale") c.pickup_scale = v.as_double();
        else if (k == "placements_dir") c.placements_dir = v.is_null() ? "" : v.as_string();
        else if (k == "spin") c.spin = v.as_bool();
        else if (k == "spin_vel_fade") c.spin_vel_fade = v.as_double();
        else if (k == "orient") c.orient = v.as_bool();
        else if (k == "pressure") c.pressure = v.as_bool();
        else if (k == "pressure_scale") c.pressure_scale = v.as_double();
        else throw Error("unknown feature config field " + k);
    }
    if (c.version != "f6" && c.version != "f7" && c.version != "f8")
        throw Error("feature version " + c.version + " is not supported (f6 / f7 / f8)");
    if (c.reach) {
        if (c.version != "f8") c.version = "f7";
        bool mech = (c.reach_version.find("-mech1-") != std::string::npos);
        if (c.reach_version.empty()) c.reach_version = ::ballrain::reach_version(false);
        else if (!mech) {
            if (c.reach_version != ::ballrain::reach_version(false))
                throw Error("FeatureConfig.reach_version " + c.reach_version + ": this client's reach block is " +
                            ::ballrain::reach_version(false) + " (the policy was trained on another block: update the client)");
        } else if (!c.reach_mech_dir.empty()) {
            std::string exp = ::ballrain::reach_version(true, c.reach_mech_dir);
            if (c.reach_version != exp)
                throw Error("FeatureConfig.reach_version " + c.reach_version + ": this client's reach block is " +
                            exp + " (the policy was trained on another block: update the client)");
        }
    } else {
        if (c.version == "f7") c.version = "f6";
        c.reach_version.clear();
    }
    if (c.fan_rule != "step" && c.fan_rule != "contact") throw Error("unknown fan_rule " + c.fan_rule);
    if (c.camera != "world" && c.camera != "orient_ref" && c.camera != "orient") throw Error("unknown camera " + c.camera);
    return c;
}

// ---------------------------------------------------------------------------------------------- geometry

LevelGeometry::LevelGeometry(const GameTracker &t) {
    const LevelData &lvl = t.level;
    std::vector<std::pair<int64_t, const Mesh *>> mesh_items, rail_items;
    std::set<int64_t> rail_set;
    for (auto ck : lvl.static_entities())
        for (auto *e : lvl.meshes_of(ck)) {
            mesh_items.emplace_back(ck, &e->mesh);
            if (lvl.in_group(ck, G_RAILS)) rail_items.emplace_back(ck, &e->mesh), rail_set.insert(ck);
        }
    auto build = [&](const std::vector<std::pair<int64_t, const Mesh *>> &src) {
        std::vector<std::vector<V3>> vs(src.size());
        std::vector<TriangleSet::Item> items;
        for (size_t i = 0; i < src.size(); ++i) {
            const Mesh &m = *src[i].second;
            size_t nv = m.vertices.size() / 3;
            vs[i].resize(nv);
            for (size_t k = 0; k < nv; ++k) vs[i][k] = ck_to_world(&m.vertices[3 * k], m.matrix, 4);
        }
        for (size_t i = 0; i < src.size(); ++i)
            items.push_back({src[i].first, &vs[i], src[i].second->faces.data(), src[i].second->faces.size() / 3});
        return TriangleSet::from_items(items, 4.0);
    };
    tris = build(mesh_items);
    rails = build(rail_items);
    edges = BoundaryEdges(tris, [&](int64_t o) { return !rail_set.count(o); });
    key = lvl.static_key();
}

std::unique_ptr<LevelGeometry> LevelGeometry::from_conformal(
    const V3 *tri_A, const V3 *tri_B, const V3 *tri_C, const int64_t *tri_owner, size_t n_tris,
    const V3 *rail_A, const V3 *rail_B, const V3 *rail_C, const int64_t *rail_owner, size_t n_rails,
    const V3 *edge_S0, const V3 *edge_S1, size_t n_edges, uint64_t key) {
    auto g = std::make_unique<LevelGeometry>();
    g->tris = TriangleSet::from_arrays(tri_A, tri_B, tri_C, tri_owner, n_tris, 4.0);
    g->rails = TriangleSet::from_arrays(rail_A, rail_B, rail_C, rail_owner, n_rails, 4.0);
    if (n_edges > 0 && edge_S0 && edge_S1) {
        g->edges = BoundaryEdges::from_arrays(edge_S0, edge_S1, n_edges, 4.0);
    } else {
        std::set<int64_t> rail_set(g->rails.owner.begin(), g->rails.owner.end());
        g->edges = BoundaryEdges(g->tris, [&](int64_t o) { return !rail_set.count(o); });
    }
    g->key = key;
    return g;
}

void FeatureExtractor::set_conformal_geometry(std::shared_ptr<LevelGeometry> geo) {
    conformal_geo_ = std::move(geo);
    geo_.reset();
    geo_tracker_ = 0;
    geo_version_ = -1;
}

LevelGeometry &FeatureExtractor::geometry(const GameTracker &t) {
    if (!geo_ || geo_tracker_ != t.serial || geo_version_ != t.level.version) {
        uint64_t k = t.level.static_key();
        if (conformal_geo_ && (conformal_geo_->key == 0 || conformal_geo_->key == k)) {
            geo_ = conformal_geo_;
        } else if (!geo_ || geo_->key != k) {
            geo_ = std::make_shared<LevelGeometry>(t);
        }
        geo_tracker_ = t.serial;
        geo_version_ = t.level.version;
    }
    return *geo_;
}

static double mesh_bound(const Mesh &m) {
    double best = 0;
    size_t nv = m.vertices.size() / 3;
    if (!nv) return 0.0;
    for (size_t i = 0; i < nv; ++i) {
        double x = m.vertices[3 * i], y = m.vertices[3 * i + 1], z = m.vertices[3 * i + 2];
        double s = x * x + y * y + z * z;
        if (i == 0 || s > best) best = s;
    }
    return std::sqrt(best);
}

// features.dynamic_triangles (moving bodies near center, culled to the rays' (x, z) footprint)
static void dynamic_triangles_into(const GameTracker &t, const V3 &center, double radius, double bx0, double bz0,
                                   double bx1, double bz1, std::vector<V3> &V, TriangleSet &out) {
    out.A.clear();
    out.B.clear();
    out.C.clear();
    out.N.clear();
    out.lo.clear();
    out.hi.clear();
    out.owner.clear();
    out.grid.reset();
    if (!t.obs) return;
    const LevelData &lvl = t.level;
    double blo0 = bx0 - 1e-6, blo1 = bz0 - 1e-6, bhi0 = bx1 + 1e-6, bhi1 = bz1 + 1e-6;
    for (auto &b : t.obs->body) {
        uint32_t ck = b.ckid;
        if (lvl.in_group(ck, G_STOPPER) || !lvl.is_physicalized(ck)) continue;
        double d[3] = {b.pos[0] - center[0], b.pos[1] - center[1], b.pos[2] - center[2]};
        if (norm3(d) > radius) continue;
        double R[3][3], Rc[3][3], shift[3] = {b.shift[0], b.shift[1], b.shift[2]};
        quat_matrix(b.q, R);
        quat_matrix(b.q_cfo, Rc);
        for (auto *e : lvl.meshes_of(ck)) {
            const Mesh &m = e->mesh;
            double r = mesh_bound(m) + norm3(shift);
            if (b.pos[0] + r < blo0 || b.pos[0] - r > bhi0 || b.pos[2] + r < blo1 || b.pos[2] - r > bhi1) continue;
            size_t nv = m.vertices.size() / 3;
            V.resize(nv);
            for (size_t k = 0; k < nv; ++k) V[k] = body_to_world(&m.vertices[3 * k], R, Rc, shift, b.pos);
            size_t nf = m.faces.size() / 3;
            for (size_t f = 0; f < nf; ++f) {
                const uint32_t *F = &m.faces[3 * f];
                const V3 &A = V[F[0]], &B = V[F[1]], &C = V[F[2]];
                double xmax = std::max(std::max(A[0], B[0]), C[0]), xmin = std::min(std::min(A[0], B[0]), C[0]);
                double zmax = std::max(std::max(A[2], B[2]), C[2]), zmin = std::min(std::min(A[2], B[2]), C[2]);
                if (xmax >= blo0 && xmin <= bhi0 && zmax >= blo1 && zmin <= bhi1) {
                    out.A.push_back(A), out.B.push_back(B), out.C.push_back(C);
                    out.owner.push_back(ck);
                }
            }
        }
    }
    if (!out.A.empty()) out.finish(0);
}

// ---------------------------------------------------------------------------------------------- extractor

FeatureExtractor::FeatureExtractor(FeatureConfig c) : cfg_(std::move(c)) {
    auto &L = layout_;
    L = {{"valid", 1}, {"ball_type", 3}, {"vel_cam", 3}, {"vel_path", 3}, {"speed", 1}, {"angvel", 3},
         {"cam_yaw_ref", 2}, {"cam_yaw", 2}, {"cam_rotating", 1}};
    if (cfg_.absolute_position) L.push_back({"pos_world", 3});
    for (auto &p : std::vector<std::pair<std::string, int>>{
             {"geom_contact", 1}, {"fric_contact", 1}, {"n_fric", 1}, {"n_mind", 1}, {"min_gap", 1}, {"normal_cam", 3},
             {"surface", 5}, {"partner_moving", 1}, {"partner_rail", 1}, {"rel_vel_partner", 3}})
        L.push_back(p);
    if (cfg_.mesh_edge) L.push_back({"edge_mesh", 1});
    if (cfg_.fan_dirs) L.push_back({"edge_fan", cfg_.fan_dirs});
    L.push_back({"rail_dist", 1});
    L.push_back({"rail_dir", 2});
    if (cfg_.height_grid) {
        L.push_back({"heights", cfg_.height_grid * cfg_.height_grid});
        L.push_back({"height_hit", cfg_.height_grid * cfg_.height_grid});
    }
    for (auto &p : std::vector<std::pair<std::string, int>>{{"path_progress", 1}, {"path_remaining", 1},
                                                             {"path_lateral", 1}, {"path_tangent_cam", 2}})
        L.push_back(p);
    L.push_back({"waypoints", 3 * cfg_.waypoints});
    if (cfg_.bodies) L.push_back({"bodies", 7 * cfg_.bodies});
    if (cfg_.counters) {
        if (cfg_.score_counters)
            for (auto *n : {"lives", "points", "sr_s"}) L.push_back({n, 1});
        for (auto *n : {"sector", "transforming", "ball_nav", "depth_margin"}) L.push_back({n, 1});
    }
    if (cfg_.hs_block) {
        L.push_back({"followers", 1});
        L.push_back({"follower_sources", cfg_.follower_sources});
        L.push_back({"follower_near", 1});
        L.push_back({"paused", 1});
        L.push_back({"since_checkpoint", 1});
    }
    if (!cfg_.far_waypoints.empty()) L.push_back({"far_waypoints", 3 * int(cfg_.far_waypoints.size())});
    if (!cfg_.ref_speed_at.empty()) L.push_back({"ref_speed", int(cfg_.ref_speed_at.size())});
    if (cfg_.reach) {  // f7: always after f6 blocks
        L.push_back({"reach", N_REACH});
        reach_ = std::make_unique<ReachBlock>(cfg_.reach_dir, cfg_.body_radius, cfg_.reach_version, cfg_.reach_mech_dir);
    }
    if (cfg_.contacts()) {  // f8: after the reach block
        L.push_back({"contacts", CONTACT_SLOTS * CONTACT_SLOT_LEN});
        L.push_back({"contact_agg", CONTACT_AGG_LEN});
        L.push_back({"rails_lr", 2 * RAIL_SIDE_LEN});
    }
    if (cfg_.pickups) {
        L.push_back({"pickups", PICKUP_SLOTS * 6});
        L.push_back({"pickups_left", 2});
    }
    if (cfg_.spin) {
        L.push_back({"spin", 3});
        L.push_back({"spin_vel", 3});
    }
    if (cfg_.orient) {
        L.push_back({"orient", 6});
    }
    if (cfg_.pressure) {
        L.push_back({"pressure", PRESSURE_SLOTS * PRESSURE_SLOT_LEN});
        L.push_back({"pressure_agg", PRESSURE_AGG_LEN});
    }
    int o = 0;
    for (auto &p : L) off_[p.first] = o, o += p.second;
    size_ = o;
    F_.assign(size_t(size_), 0.0);

    off_valid_ = try_offset("valid");
    off_ball_type_ = try_offset("ball_type");
    off_vel_cam_ = try_offset("vel_cam");
    off_vel_path_ = try_offset("vel_path");
    off_speed_ = try_offset("speed");
    off_angvel_ = try_offset("angvel");
    off_cam_yaw_ref_ = try_offset("cam_yaw_ref");
    off_cam_yaw_ = try_offset("cam_yaw");
    off_cam_rotating_ = try_offset("cam_rotating");
    off_pos_world_ = try_offset("pos_world");
    off_geom_contact_ = try_offset("geom_contact");
    off_fric_contact_ = try_offset("fric_contact");
    off_n_fric_ = try_offset("n_fric");
    off_n_mind_ = try_offset("n_mind");
    off_min_gap_ = try_offset("min_gap");
    off_normal_cam_ = try_offset("normal_cam");
    off_surface_ = try_offset("surface");
    off_partner_moving_ = try_offset("partner_moving");
    off_partner_rail_ = try_offset("partner_rail");
    off_rel_vel_partner_ = try_offset("rel_vel_partner");
    off_edge_mesh_ = try_offset("edge_mesh");
    off_edge_fan_ = try_offset("edge_fan");
    off_rail_dist_ = try_offset("rail_dist");
    off_rail_dir_ = try_offset("rail_dir");
    off_heights_ = try_offset("heights");
    off_height_hit_ = try_offset("height_hit");
    off_path_progress_ = try_offset("path_progress");
    off_path_remaining_ = try_offset("path_remaining");
    off_path_lateral_ = try_offset("path_lateral");
    off_path_tangent_cam_ = try_offset("path_tangent_cam");
    off_waypoints_ = try_offset("waypoints");
    off_bodies_ = try_offset("bodies");
    off_lives_ = try_offset("lives");
    off_points_ = try_offset("points");
    off_sr_s_ = try_offset("sr_s");
    off_sector_ = try_offset("sector");
    off_transforming_ = try_offset("transforming");
    off_ball_nav_ = try_offset("ball_nav");
    off_depth_margin_ = try_offset("depth_margin");
    off_followers_ = try_offset("followers");
    off_follower_sources_ = try_offset("follower_sources");
    off_follower_near_ = try_offset("follower_near");
    off_paused_ = try_offset("paused");
    off_since_checkpoint_ = try_offset("since_checkpoint");
    off_far_waypoints_ = try_offset("far_waypoints");
    off_ref_speed_ = try_offset("ref_speed");
    off_reach_ = try_offset("reach");
    off_contacts_ = try_offset("contacts");
    off_contact_agg_ = try_offset("contact_agg");
    off_rails_lr_ = try_offset("rails_lr");
    off_pickups_ = try_offset("pickups");
    off_pickups_left_ = try_offset("pickups_left");
    off_spin_ = try_offset("spin");
    off_spin_vel_ = try_offset("spin_vel");
    off_orient_ = try_offset("orient");
    off_pressure_ = try_offset("pressure");
    off_pressure_agg_ = try_offset("pressure_agg");

    if (cfg_.height_grid) Pg_.reserve(size_t(cfg_.height_grid * cfg_.height_grid));
    if (cfg_.fan_dirs) {
        int ns = int(std::ceil((cfg_.fan_max + 1e-9 - cfg_.fan_step) / cfg_.fan_step));
        fan_steps_.reserve(size_t(ns));
        for (int s = 0; s < ns; ++s) fan_steps_.push_back(cfg_.fan_step + s * cfg_.fan_step);
        Pf_.reserve(size_t(cfg_.fan_dirs * ns));
    }
}

std::vector<std::string> FeatureExtractor::names() const {
    std::vector<std::string> out;
    for (auto &p : layout_) {
        if (p.second == 1) out.push_back(p.first);
        else
            for (int i = 0; i < p.second; ++i) out.push_back(p.first + "[" + std::to_string(i) + "]");
    }
    return out;
}

int FeatureExtractor::offset(const std::string &block) const {
    auto it = off_.find(block);
    if (it == off_.end()) throw Error("no feature block " + block);
    return it->second;
}

int FeatureExtractor::try_offset(const std::string &block) const {
    auto it = off_.find(block);
    return it == off_.end() ? -1 : it->second;
}

static bool is_synthetic(const GameTracker &t) { return t.level.by_name.count(SYNTHETIC_LEVEL_MARKER) > 0; }

static std::string asset_file(const std::string &dir, int level) {
    char n[16];
    std::snprintf(n, sizeof n, "L%02d.npz", level);
    if (dir.empty()) return std::string();
    char last = dir.back();
    return dir + ((last == '/' || last == '\\') ? "" : "/") + n;
}

bool FeatureExtractor::needs_asset(const GameTracker &t) const {
    if (cfg_.path_source != "tas" || is_synthetic(t) || cfg_.path_dir.empty()) return false;
    return file_exists(asset_file(cfg_.path_dir, t.level_no));
}

void FeatureExtractor::check_route(const GameTracker &t) const {
    if ((!path_ || path_->source != "tas") && needs_asset(t))
        throw RouteError("level " + std::to_string(t.level_no) +
                         ": ball in play without its reference line; refusing to run without the route");
}

const ReferencePath *FeatureExtractor::reference_path(const GameTracker &t) {
    int rows = t.arrays.rows("Checkpoints");
    if (have_key_ && key_tracker_ == t.serial && key_version_ == t.level.version && key_rows_ == rows)
        return path_.get();
    std::shared_ptr<const ReferencePath> path;
    bool tas_pending = false;
    if (cfg_.path_source == "tas" && !is_synthetic(t)) {
        if (cfg_.path_dir.empty())
            throw RouteError("level " + std::to_string(t.level_no) +
                             ": path_source \"tas\" without a path_dir (install the reference line and set it)");
        std::string file = asset_file(cfg_.path_dir, t.level_no);
        if (!asset_loaded_) {
            asset_ = file.empty() ? nullptr : load_path_asset(file);
            asset_loaded_ = true;
        }
        if (!asset_) {
            if (!cfg_.path_dir.empty()) throw RouteError("reference line " + file + " missing");
        } else {
            if (!cfg_.path_sha256.empty() && asset_->sha256 != cfg_.path_sha256)
                throw RouteError("reference line " + file + " has sha256 " + asset_->sha256.substr(0, 12) +
                                 "..., the configuration expects " + cfg_.path_sha256.substr(0, 12) + "...");
            Anchors a = level_anchors(t);
            if (anchors_match(asset_->line->meta, a)) {
                path = asset_->line;
            } else if (anchors_ready(asset_->line->meta, a)) {
                throw RouteError("reference line " + file + " does not match the running level");
            }
        }
        tas_pending = !path && needs_asset(t);
    }
    if (!path && !tas_pending) path = ReferencePath::from_tracker(t);
    bool new_tracker = !have_key_ || key_tracker_ != t.serial;
    bool same_line = path && path_ && path->source == path_->source && path->P == path_->P;
    if (new_tracker || !same_line) {
        if (path)
            follower_ = std::make_unique<PathFollower>(path, cfg_.path_back, cfg_.path_ahead, cfg_.path_margin,
                                                       cfg_.path_reacquire);
        else
            follower_.reset();
        branch_.reset();
        if (!cfg_.branch_dir.empty() && path && path->source == "tas" && asset_)
            branch_ = load_branch(path, t.level_no, cfg_.branch_dir, asset_->sha256, cfg_.path_back, cfg_.path_ahead,
                                  cfg_.path_margin, cfg_.path_reacquire);
    }
    path_ = path;
    have_key_ = true;
    key_tracker_ = t.serial, key_version_ = t.level.version, key_rows_ = rows;
    return path_.get();
}

// features._closest_on: nearest point of entity ck's collision mesh to p within r
static std::optional<V3> closest_on(const GameTracker &t, LevelGeometry &geo, uint32_t ck, const V3 &p, double r) {
    const LevelData &lvl = t.level;
    std::optional<V3> best;
    double bd = 0;
    auto consider = [&](const V3 &a, const V3 &b, const V3 &c) {
        V3 q = closest_point_triangle(p, a, b, c, nullptr);
        double e[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
        double d = norm3(e);
        if (!best || d < bd) best = q, bd = d;
    };
    if (lvl.is_fixed(ck)) {
        std::vector<int64_t> idx;
        geo.tris.candidates(p, r, idx);
        for (auto i : idx)
            if (geo.tris.owner[size_t(i)] == int64_t(ck)) consider(geo.tris.A[size_t(i)], geo.tris.B[size_t(i)], geo.tris.C[size_t(i)]);
    } else {
        if (!t.obs) return std::nullopt;
        const BodyItem *body = nullptr;
        for (auto &b : t.obs->body)
            if (b.ckid == ck) {
                body = &b;
                break;
            }
        if (!body) return std::nullopt;
        double R[3][3], Rc[3][3], shift[3] = {body->shift[0], body->shift[1], body->shift[2]};
        quat_matrix(body->q, R);
        quat_matrix(body->q_cfo, Rc);
        for (auto *e : lvl.meshes_of(ck)) {
            const Mesh &m = e->mesh;
            size_t nv = m.vertices.size() / 3;
            std::vector<V3> V(nv);
            for (size_t k = 0; k < nv; ++k) V[k] = body_to_world(&m.vertices[3 * k], R, Rc, shift, body->pos);
            for (size_t f = 0; f + 2 < m.faces.size(); f += 3) consider(V[m.faces[f]], V[m.faces[f + 1]], V[m.faces[f + 2]]);
        }
    }
    if (!best || bd > r) return std::nullopt;
    return best;
}

void FeatureExtractor::mind_normals(const GameTracker &t, const V3 &pos, std::vector<V3> &N) {
    const auto &mind = t.obs->mind;
    N.resize(mind.size());
    bool any_non_ball = false;
    for (size_t j = 0; j < mind.size(); ++j) {
        N[j] = {mind[j].plane[0], mind[j].plane[1], mind[j].plane[2]};
        if (mind[j].self_status != IVP_ST_BALL) any_non_ball = true;
    }
    if (!any_non_ball) return;
    std::map<uint32_t, std::optional<V3>> near;
    for (size_t j = 0; j < mind.size(); ++j) {
        if (mind[j].self_status == IVP_ST_BALL) continue;
        uint32_t ck = mind[j].partner;
        auto it = near.find(ck);
        if (it == near.end())
            it = near.emplace(ck, closest_on(t, geometry(t), ck, pos, double(mind[j].gap) + 4.0)).first;
        if (it->second) {
            const V3 &q = *it->second;
            double dot = N[j][0] * (pos[0] - q[0]) + N[j][1] * (pos[1] - q[1]) + N[j][2] * (pos[2] - q[2]);
            if (dot < 0)
                for (auto &x : N[j]) x = -x;
        }
    }
}

void FeatureExtractor::compute_into(const GameTracker &t, float *out, FeatureInfo *info_out) {
    const FeatureConfig &c = cfg_;
    std::fill(F_.begin(), F_.end(), 0.0);
    double *Fp = F_.data();
    FeatureInfo info;
    const Observation *obs = t.obs ? &*t.obs : nullptr;
    // frame of the directional features
    right_ = {1, 0, 0}, fwd_ = {0, 0, 1};
    if (c.camera != "world" && obs && obs->cams) {
        const float *m = obs->cams->cams[c.camera == "orient_ref" ? 0 : 1].matrix;
        V3 f{m[6], 0.0, m[8]};
        double n = norm3(f.data());
        if (n > 1e-9) f = {f[0] / n, f[1] / n, f[2] / n};
        else f = {0.0, 0.0, 1.0};
        right_ = {f[2], 0.0, -f[0]}, fwd_ = f;
    }
    const V3 &right = right_, &fwd = fwd_;
    const BallSec *ball = obs && obs->ball ? &*obs->ball : nullptr;
    bool have_ball = ball && ball->found && ball->type <= 2;
    bool valid = have_ball && !t.transforming();
    Fp[off_valid_] = valid ? 1.0 : 0.0;
    int bt = t.ball_type();
    if (bt >= 0 && bt <= 2) Fp[off_ball_type_ + bt] = 1.0;
    if (obs && obs->cams) {
        const float *m0 = obs->cams->cams[0].matrix, *m1 = obs->cams->cams[1].matrix;
        double y0 = std::atan2(double(m0[6]), double(m0[8])), y1 = std::atan2(double(m1[6]), double(m1[8]));
        Fp[off_cam_yaw_ref_] = std::cos(y0), Fp[off_cam_yaw_ref_ + 1] = std::sin(y0);
        Fp[off_cam_yaw_] = std::cos(y1), Fp[off_cam_yaw_ + 1] = std::sin(y1);
        Fp[off_cam_rotating_] = std::abs(std::remainder(y0 - y1, 2 * PI)) > 1e-3 ? 1.0 : 0.0;
    }
    const ReferencePath *path = reference_path(t);
    const ReferencePath *active = path;
    if (valid) check_route(t);
    V3 pos{}, vel{};
    if (have_ball) {
        pos = {ball->pos[0], ball->pos[1], ball->pos[2]};
        for (int k = 0; k < 3; ++k) vel[k] = double(ball->speed[k]) + double(ball->speed_change[k]);
        info.have_ball = true, info.pos = pos, info.vel = vel;
        V3 vc = to_frame(vel, right, fwd);
        for (int k = 0; k < 3; ++k) Fp[off_vel_cam_ + k] = vc[k] / c.vel_scale;
        Fp[off_speed_] = norm3(vel.data()) / c.vel_scale;
        float sc = float(c.angvel_scale);
        for (int k = 0; k < 3; ++k) Fp[off_angvel_ + k] = double((ball->rot_speed[k] + ball->rot_speed_change[k]) / sc);
        if (c.spin || c.orient) {
            double Rq[3][3];
            quat_matrix(ball->q_next, Rq);
            if (c.spin) {
                double wb[3] = {double(ball->rot_speed[0]) + double(ball->rot_speed_change[0]),
                                double(ball->rot_speed[1]) + double(ball->rot_speed_change[1]),
                                double(ball->rot_speed[2]) + double(ball->rot_speed_change[2])};
                V3 ww{Rq[0][0] * wb[0] + Rq[0][1] * wb[1] + Rq[0][2] * wb[2],
                      Rq[1][0] * wb[0] + Rq[1][1] * wb[1] + Rq[1][2] * wb[2],
                      Rq[2][0] * wb[0] + Rq[2][1] * wb[1] + Rq[2][2] * wb[2]};
                V3 sf = to_frame(ww, right, fwd);
                for (int k = 0; k < 3; ++k) Fp[off_spin_ + k] = sf[k] / c.angvel_scale;
                double vx = vel[0], vz = vel[2], h2 = vx * vx + vz * vz;
                if (h2 > 0.0) {
                    double h = std::sqrt(h2), fx = vx / h, fz = vz / h;
                    double g = h2 / (h2 + c.spin_vel_fade * c.spin_vel_fade);
                    Fp[off_spin_vel_ + 0] = g * (ww[0] * fz - ww[2] * fx) / c.angvel_scale;
                    Fp[off_spin_vel_ + 1] = g * (ww[0] * fx + ww[2] * fz) / c.angvel_scale;
                    Fp[off_spin_vel_ + 2] = g * ww[1] / c.angvel_scale;
                }
            }
            if (c.orient) {
                V3 c0 = to_frame(V3{Rq[0][0], Rq[1][0], Rq[2][0]}, right, fwd);
                V3 c1 = to_frame(V3{Rq[0][1], Rq[1][1], Rq[2][1]}, right, fwd);
                for (int k = 0; k < 3; ++k) {
                    Fp[off_orient_ + k] = c0[k];
                    Fp[off_orient_ + 3 + k] = c1[k];
                }
            }
        }
        if (c.absolute_position) {
            for (int k = 0; k < 3; ++k) Fp[off_pos_world_ + k] = pos[k] / c.pos_scale;
        }
        double radius = double(ball->extra_radius);
        if (radius == 0.0) radius = 2.0;
        std::optional<V3> contact, support;
        mind_N_.clear();
        contacts(t, F_, info, pos, vel, radius, contact, support, mind_N_);
        if (c.pressure) {
            info.lateral_axis = right;  // matches features.py:1080 where _pressure runs before path_follower
            pressure_block(t, F_, info, pos);
        }
        info.supported = support.has_value();
        bool rail_queried = false;
        terrain(t, F_, info, pos, radius, contact, support, rail_queried);
        if (path && (!branch_ || valid)) {
            Projection pr;
            double local_s;
            if (!branch_) {
                pr = follower_->update(pos, t.sector());
                local_s = pr.s;
            } else {
                BranchStep st = branch_->update(pos, t.sector(), bt);
                active = st.path, pr = st.pr, local_s = st.local_s;
                info.has_branch = true, info.branch = st.branch, info.local_s = st.local_s;
                info.ref_elapsed_ms = st.ref_elapsed_ms, info.ref_remaining_ms = st.ref_remaining_ms;
                info.branch_multi = st.multi, info.branch_id = st.branch_id, info.branch_phase = st.phase;
            }
            info.path = pr;
            info.path_source = info.has_branch && info.branch ? "branch" : active->source;
            Fp[off_path_progress_] = pr.s / std::max(path->length, 1e-9);
            Fp[off_path_remaining_] = (active->length - local_s) / (20 * c.pos_scale);
            Fp[off_path_lateral_] = pr.dist / c.path_lateral_scale;
            V3 tc = to_frame(pr.tangent, right, fwd);
            Fp[off_path_tangent_cam_] = tc[0], Fp[off_path_tangent_cam_ + 1] = tc[2];
            V3 prr{pr.tangent[2], 0.0, -pr.tangent[0]};
            V3 vp = to_frame(vel, prr, pr.tangent);
            for (int k = 0; k < 3; ++k) Fp[off_vel_path_ + k] = vp[k] / c.vel_scale;
            if (c.waypoints) {
                double *w = &Fp[off_waypoints_];
                for (int j = 0; j < c.waypoints; ++j) {
                    V3 q = active->point_at(local_s + c.waypoint_spacing * (j + 1));
                    V3 d{q[0] - pos[0], q[1] - pos[1], q[2] - pos[2]};
                    V3 f = to_frame(d, right, fwd);
                    for (int k = 0; k < 3; ++k) w[3 * j + k] = f[k] / c.pos_scale;
                }
            }
            if (!c.far_waypoints.empty()) {
                double *w = &Fp[off_far_waypoints_];
                for (size_t j = 0; j < c.far_waypoints.size(); ++j) {
                    V3 q = active->point_at(local_s + c.far_waypoints[j]);
                    V3 d{q[0] - pos[0], q[1] - pos[1], q[2] - pos[2]};
                    V3 f = to_frame(d, right, fwd);
                    for (int k = 0; k < 3; ++k) w[3 * j + k] = f[k] / c.pos_scale;
                }
            }
            if (!c.ref_speed_at.empty()) {
                double *w = &Fp[off_ref_speed_];
                for (size_t j = 0; j < c.ref_speed_at.size(); ++j) {
                    auto v = active->speed_at(local_s + c.ref_speed_at[j]);
                    w[j] = (v ? *v : 0.0) / c.vel_scale;
                }
            }
        }
        info.lateral_axis = right;
        if (info.path) {
            double tx = info.path->tangent[0], tz = info.path->tangent[2];
            double h = std::hypot(tx, tz);
            if (h > 1e-9) info.lateral_axis = {tz / h, 0.0, -tx / h};
        }
        if (c.bodies) bodies(t, F_, pos, vel);
        if (reach_ && valid) {
            int q = 0;
            if (c.camera != "world" && obs && obs->cams) {
                const float *m0 = obs->cams->cams[0].matrix;
                double y = std::atan2(double(m0[6]), double(m0[8]));
                long long r = std::llrint(y / (PI / 2));
                q = int(((r % 4) + 4) % 4);
            }
            double raw[N_REACH];
            reach_->compute(t, geometry(t), pos, vel, q, bt, &Fp[off_reach_], raw, &info.reach_key);
        }
        if (c.contacts()) {
            contact_block(t, F_, info, pos, radius, mind_N_, rail_queried);
        }
        if (info_out) info.mind_normals = std::move(mind_N_);
    }
    if (c.pickups) {
        pickup_block(t, F_, info, have_ball ? &pos : nullptr);
    }
    if (c.counters) {
        if (c.score_counters) {
            Fp[off_lives_] = t.lives() / 10.0;
            Fp[off_points_] = t.points() / 1000.0;
            auto sr = t.sr_ms();
            Fp[off_sr_s_] = (sr ? *sr : 0.0) / 100000.0;
        }
        int npath = active ? active->n_sectors : 1;
        Fp[off_sector_] = double(t.sector()) / std::max(npath, 1);
        Fp[off_transforming_] = t.transforming() ? 1.0 : 0.0;
        Fp[off_ball_nav_] = t.flags.ball_nav ? 1.0 : 0.0;
        if (have_ball) Fp[off_depth_margin_] = depth_margin(t, pos) / c.pos_scale;
    }
    if (c.hs_block) {
        int n = t.followers();
        Fp[off_followers_] = n / 6.0;
        FollowerState st = t.follower_state();
        std::vector<int> per;
        for (auto &kv : st.per_source) per.push_back(kv.second);
        std::sort(per.begin(), per.end(), std::greater<int>());
        for (size_t i = 0; i < per.size() && int(i) < c.follower_sources; ++i)
            Fp[off_follower_sources_ + i] = per[i] / 6.0;
        if (have_ball && !st.positions.empty()) {
            auto d = t.nearest_follower(pos.data());
            Fp[off_follower_near_] = std::min(*d, c.pos_scale) / c.pos_scale;
        }
        Fp[off_paused_] = t.flags.paused ? 1.0 : 0.0;
        Fp[off_since_checkpoint_] = t.frames_since_checkpoint() / c.checkpoint_frames_scale;
    }
    float cl = float(c.clip);
    for (int i = 0; i < size_; ++i) {
        float v = float(Fp[i]);
        if (std::isnan(v)) v = 0.0f;
        else if (v > cl) v = cl;
        else if (v < -cl) v = -cl;
        out[i] = v;
    }
    if (info_out) *info_out = std::move(info);
}

std::vector<float> FeatureExtractor::compute(const GameTracker &t, FeatureInfo *info_out) {
    std::vector<float> vec;
    vec.resize(size_t(size_));
    compute_into(t, vec.data(), info_out);
    return vec;
}

void FeatureExtractor::apply_own_camera(float *obs, int quarter) const {
    if (off_cam_yaw_ref_ < 0 || off_cam_yaw_ < 0 || off_cam_rotating_ < 0) return;
    double y = double(((quarter % 4) + 4) % 4) * (PI / 2.0);
    float c = float(std::llround(std::cos(y)));
    float s = float(std::llround(std::sin(y)));
    obs[off_cam_yaw_ref_] = c;
    obs[off_cam_yaw_ref_ + 1] = s;
    obs[off_cam_yaw_] = c;
    obs[off_cam_yaw_ + 1] = s;
    obs[off_cam_rotating_] = 0.0f;
}

void FeatureExtractor::apply_collect_invisible(float *obs, int followers) const {
    if (off_points_ >= 0 && followers != 0) {
        obs[off_points_] += float(double(SMALL_BALL_POINTS) * double(followers) / 1000.0);
    }
}

void FeatureExtractor::contacts(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos,
                                const V3 &vel, double radius, std::optional<V3> &contact, std::optional<V3> &support,
                                std::vector<V3> &mind_N_out) {
    const Observation &obs = *t.obs;
    const LevelData &lvl = t.level;
    double *Fp = F.data();
    const auto &mind = obs.mind;
    const auto &fric = obs.fric;
    Fp[off_n_mind_] = mind.size() / 10.0;
    Fp[off_n_fric_] = fric.size() / 4.0;
    Fp[off_fric_contact_] = fric.empty() ? 0.0 : 1.0;
    std::optional<uint32_t> partner;
    if (!mind.empty()) {
        mind_normals(t, pos, mind_N_out);
        const std::vector<V3> &N = mind_N_out;
        size_t k = 0;
        for (size_t j = 1; j < mind.size(); ++j)
            if (mind[j].gap < mind[k].gap) k = j;
        double gap = mind[k].gap;
        const V3 &normal = N[k];
        Fp[off_min_gap_] = std::min(gap, NO_CONTACT_GAP);
        Fp[off_geom_contact_] = gap <= GEOM_EPS ? 1.0 : 0.0;
        V3 nc = to_frame(normal, right_, fwd_);
        for (int q = 0; q < 3; ++q) Fp[off_normal_cam_ + q] = nc[q];
        partner = mind[k].partner;
        info.gap = gap;
        contact = V3{pos[0] - normal[0] * (radius + gap), pos[1] - normal[1] * (radius + gap), pos[2] - normal[2] * (radius + gap)};
        std::optional<size_t> jb;
        for (size_t j = 0; j < mind.size(); ++j)
            if (N[j][1] >= UP_WALKABLE && (!jb || mind[j].gap < mind[*jb].gap)) jb = j;
        if (jb) {
            double gj = mind[*jb].gap;
            if (gj <= SUPPORT_GAP)
                support = V3{pos[0] - N[*jb][0] * (radius + gj), pos[1] - N[*jb][1] * (radius + gj),
                             pos[2] - N[*jb][2] * (radius + gj)};
        }
    } else {
        Fp[off_min_gap_] = NO_CONTACT_GAP;
    }
    if (!fric.empty()) {
        size_t k = 0;
        for (size_t j = 1; j < fric.size(); ++j)
            if (fric[j].gap < fric[k].gap) k = j;
        partner = fric[k].partner;
    }
    int slot = 0;
    if (partner) {
        int cid = lvl.contact_id(*partner);
        slot = cid == 1 ? 1 : cid == 2 ? 2 : cid == 3 ? 3 : 4;
        bool moving = !lvl.is_fixed(*partner);
        Fp[off_partner_moving_] = moving ? 1.0 : 0.0;
        Fp[off_partner_rail_] = lvl.in_group(*partner, G_RAILS) ? 1.0 : 0.0;
        if (moving)
            for (auto &b : obs.body)
                if (b.ckid == *partner) {
                    V3 rel{vel[0] - double(b.speed[0]), vel[1] - double(b.speed[1]), vel[2] - double(b.speed[2])};
                    V3 f = to_frame(rel, right_, fwd_);
                    for (int q = 0; q < 3; ++q) Fp[off_rel_vel_partner_ + q] = f[q] / cfg_.vel_scale;
                    break;
                }
    }
    Fp[off_surface_ + slot] = 1.0;
    info.surface = SURFACE_SLOTS[slot];
}

void FeatureExtractor::terrain(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos,
                               double radius, const std::optional<V3> &contact, const std::optional<V3> &support,
                               bool &rail_queried) {
    const FeatureConfig &c = cfg_;
    double *Fp = F.data();
    LevelGeometry &geo = geometry(t);
    const V3 &right = right_, &fwd = fwd_;
    double bottom = pos[1] - radius;
    Pg_.clear();
    Pf_.clear();
    if (c.height_grid) {
        int g = c.height_grid;
        for (int i = 0; i < g; ++i)
            for (int j = 0; j < g; ++j) {
                double gx = (i - (g - 1) / 2.0) * c.height_spacing, gz = (j - (g - 1) / 2.0) * c.height_spacing;
                V3 p;
                for (int k = 0; k < 3; ++k) p[k] = pos[k] + (gx * right[k] + gz * fwd[k]);
                p[1] = pos[1] + c.height_up;
                Pg_.push_back(p);
            }
    }
    if (c.fan_dirs) {
        V3 base = support ? *support : pos;
        for (int i = 0; i < c.fan_dirs; ++i) {
            double ang = i * (2 * PI / c.fan_dirs);
            double ca = std::cos(ang), sa = std::sin(ang);
            V3 dir;
            for (int k = 0; k < 3; ++k) dir[k] = ca * fwd[k] + sa * right[k];
            for (double st : fan_steps_) {
                V3 p;
                for (int k = 0; k < 3; ++k) p[k] = base[k] + st * dir[k];
                p[1] = pos[1] + c.fan_up;
                Pf_.push_back(p);
            }
        }
    }
    if (c.dynamic_geometry) {
        double x0 = pos[0], x1 = pos[0], z0 = pos[2], z1 = pos[2];
        for (auto *v : {&Pg_, &Pf_})
            for (auto &p : *v) x0 = std::min(x0, p[0]), x1 = std::max(x1, p[0]), z0 = std::min(z0, p[2]), z1 = std::max(z1, p[2]);
        dynamic_triangles_into(t, pos, c.body_radius, x0, z0, x1, z1, dyn_verts_, dyn_tris_);
    } else {
        dyn_tris_.A.clear();
    }
    const bool has_dyn = !dyn_tris_.A.empty();
    auto ray = [&](const V3 &P) {
        double y = geo.tris.ray_down(P);
        if (has_dyn) y = merge_ray(y, dyn_tris_.ray_down(P));
        return y;
    };
    if (!Pg_.empty()) {
        double *h = &Fp[off_heights_], *hh = &Fp[off_height_hit_];
        for (size_t i = 0; i < Pg_.size(); ++i) {
            double y = ray(Pg_[i]);
            bool hit = !std::isnan(y);
            h[i] = (hit ? clipd(y - bottom, -c.height_clip, c.height_clip) : -c.height_clip) / c.height_clip;
            hh[i] = hit ? 1.0 : 0.0;
        }
    }
    if (!Pf_.empty()) {
        double h_ref;
        if (support) h_ref = (*support)[1];
        else h_ref = ray(V3{pos[0], pos[1] + c.fan_up, pos[2]});
        double *fe = &Fp[off_edge_fan_];
        size_t ns = fan_steps_.size();
        double fmin = 0;
        for (int i = 0; i < c.fan_dirs; ++i) {
            double first = c.fan_max;
            double prev = h_ref;
            for (size_t s = 0; s < ns; ++s) {
                double y = ray(Pf_[size_t(i) * ns + s]);
                bool drop;
                if (c.fan_rule == "contact") drop = std::isnan(y) || y < h_ref - c.fan_drop;
                else drop = std::isnan(y) || (prev - y > c.fan_step_drop);
                if (drop) {
                    first = fan_steps_[s];
                    break;
                }
                prev = y;
            }
            fe[i] = first / c.fan_max;
            fmin = i == 0 ? first : std::min(fmin, first);
        }
        info.edge_fan_min = fmin;
    }
    if (c.mesh_edge) {
        V3 q = contact ? *contact : V3{pos[0], pos[1] - radius, pos[2]};
        double d = geo.edges.distance(q, 12.0);
        Fp[off_edge_mesh_] = std::min(d, 12.0) / 12.0;
    }
    std::optional<Closest> rc;
    if (c.contacts()) {
        rail_queried = true;
        if (rail_query(geo.rails, pos, c.rail_radius, rq_idx_, rq_Q_, rq_d_)) {
            size_t bk = 0;
            for (size_t k = 1; k < rq_d_.size(); ++k) {
                if (rq_d_[k] < rq_d_[bk]) bk = k;
            }
            if (rq_d_[bk] <= c.rail_radius) {
                rc = Closest{rq_d_[bk], rq_Q_[bk], 0, rq_idx_[bk], geo.rails.owner[size_t(rq_idx_[bk])]};
            }
        }
    } else if (geo.rails.size()) {
        rc = geo.rails.closest(pos, c.rail_radius);
    }
    if (rc) {
        Fp[off_rail_dist_] = (rc->d - radius) / c.rail_radius;
        V3 dv = to_frame(V3{rc->q[0] - pos[0], rc->q[1] - pos[1], rc->q[2] - pos[2]}, right, fwd);
        double h = std::hypot(dv[0], dv[2]);
        if (h > 1e-9) Fp[off_rail_dir_] = dv[0] / h, Fp[off_rail_dir_ + 1] = dv[2] / h;
    } else {
        Fp[off_rail_dist_] = 1.0;
    }
}

void FeatureExtractor::contact_block(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos,
                                     double radius, const std::vector<V3> &mind_N, bool rail_queried) {
    const FeatureConfig &c = cfg_;
    const LevelData &lvl = t.level;
    const auto &mind = t.obs->mind;
    double *Fp = F.data();
    const V3 &lat = info.lateral_axis;

    struct MergedContact {
        double gap;
        uint32_t partner;
        V3 normal;
    };
    std::vector<MergedContact> cl;
    if (!mind.empty()) {
        std::vector<size_t> order(mind.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            double ga = double(mind[a].gap), gb = double(mind[b].gap);
            bool na = std::isnan(ga), nb = std::isnan(gb);
            if (na != nb) return !na;
            if (ga != gb) return ga < gb;
            if (mind[a].partner != mind[b].partner) return mind[a].partner < mind[b].partner;
            return a < b;
        });
        for (size_t j : order) {
            double g = double(mind[j].gap);
            if (!(g < NO_CONTACT_GAP)) break;
            uint32_t p = mind[j].partner;
            const V3 &n = mind_N[j];
            bool dup = false;
            for (const auto &mc : cl) {
                if (mc.partner == p) {
                    double dot = mc.normal[0] * n[0] + mc.normal[1] * n[1] + mc.normal[2] * n[2];
                    if (dot > CONTACT_MERGE_COS) {
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) cl.push_back({g, p, n});
        }
        std::stable_sort(cl.begin(), cl.end(), [](const MergedContact &a, const MergedContact &b) {
            int64_t ba = int64_t(std::floor(std::max(a.gap, 0.0) / CONTACT_GAP_BUCKET));
            int64_t bb = int64_t(std::floor(std::max(b.gap, 0.0) / CONTACT_GAP_BUCKET));
            if (ba != bb) return ba < bb;
            return a.partner < b.partner;
        });
    }

    int slots[CONTACT_SLOTS] = {-1, -1, -1, -1};
    for (size_t i = 0; i < cl.size(); ++i) {
        const V3 &n = cl[i].normal;
        double s = n[0] * lat[0] + n[1] * lat[1] + n[2] * lat[2];
        int sec = (s < -CONTACT_SIDE_LAT) ? 0 : (s > CONTACT_SIDE_LAT) ? 2 : (n[1] >= UP_WALKABLE ? 1 : 3);
        if (slots[sec] < 0) slots[sec] = int(i);
    }

    double *out = &Fp[off_contacts_];
    for (int i = 0; i < CONTACT_SLOTS; ++i) {
        if (slots[i] < 0) continue;
        const MergedContact &mc = cl[size_t(slots[i])];
        V3 nf = to_frame(mc.normal, right_, fwd_);
        double nlat = mc.normal[0] * lat[0] + mc.normal[1] * lat[1] + mc.normal[2] * lat[2];
        double *row = out + i * CONTACT_SLOT_LEN;
        row[0] = 1.0;
        row[1] = 1.0 - std::min(std::max(mc.gap, 0.0), NO_CONTACT_GAP) / NO_CONTACT_GAP;
        row[2] = nf[0];
        row[3] = nf[1];
        row[4] = nf[2];
        row[5] = nlat;
        row[6] = lvl.in_group(mc.partner, G_RAILS) ? 1.0 : 0.0;
        row[7] = lvl.is_fixed(mc.partner) ? 0.0 : 1.0;
    }

    int n_touch = 0, n_rail_touch = 0;
    V3 up_sum{0.0, 0.0, 0.0};
    bool has_up = false;
    for (const auto &mc : cl) {
        if (mc.gap <= CONTACT_TOUCH_GAP) {
            ++n_touch;
            if (lvl.in_group(mc.partner, G_RAILS)) ++n_rail_touch;
            if (mc.normal[1] >= UP_WALKABLE) {
                up_sum[0] += mc.normal[0];
                up_sum[1] += mc.normal[1];
                up_sum[2] += mc.normal[2];
                has_up = true;
            }
        }
    }
    info.n_rail_touch = n_rail_touch;
    double *agg = &Fp[off_contact_agg_];
    if (has_up) {
        double h = norm3(up_sum.data());
        if (h > 1e-9) {
            V3 sn = to_frame(V3{up_sum[0] / h, up_sum[1] / h, up_sum[2] / h}, right_, fwd_);
            agg[0] = sn[0], agg[1] = sn[1], agg[2] = sn[2];
        }
    }
    agg[3] = std::min(n_touch, 4) / 4.0;
    agg[4] = std::min(n_rail_touch, 2) / 2.0;

    if (!rail_queried) {
        rail_query(geometry(t).rails, pos, c.rail_radius, rq_idx_, rq_Q_, rq_d_);
    }
    if (!rq_Q_.empty()) {
        int best_k[2] = {-1, -1};
        double best_d[2] = {0.0, 0.0};
        double best_lo[2] = {0.0, 0.0};
        for (size_t k = 0; k < rq_Q_.size(); ++k) {
            double dk = rq_d_[k];
            if (dk > c.rail_radius) continue;
            double dx = rq_Q_[k][0] - pos[0], dy = rq_Q_[k][1] - pos[1], dz = rq_Q_[k][2] - pos[2];
            double lo = dx * lat[0] + dy * lat[1] + dz * lat[2];
            int s = (lo < 0.0) ? 0 : 1;
            if (best_k[s] < 0 || dk < best_d[s]) {
                best_k[s] = int(k);
                best_d[s] = dk;
                best_lo[s] = lo;
            }
        }
        double *rlr = &Fp[off_rails_lr_];
        for (int s = 0; s < 2; ++s) {
            int k = best_k[s];
            if (k < 0) continue;
            V3 D{rq_Q_[size_t(k)][0] - pos[0], rq_Q_[size_t(k)][1] - pos[1], rq_Q_[size_t(k)][2] - pos[2]};
            V3 off = to_frame(D, right_, fwd_);
            double *row = rlr + s * RAIL_SIDE_LEN;
            row[0] = 1.0;
            row[1] = 1.0 - std::min(std::max((best_d[s] - radius) / c.rail_radius, 0.0), 1.0);
            row[2] = off[0] / c.rail_radius;
            row[3] = off[1] / c.rail_radius;
            row[4] = off[2] / c.rail_radius;
            row[5] = best_lo[s] / c.rail_radius;
        }
    }
}

void FeatureExtractor::pressure_block(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 &pos) {
    const Observation &obs = *t.obs;
    if (!obs.frcp)
        throw Error("FeatureConfig.pressure needs the FRCP section (a headless contact-pressure build)");
    if (obs.frcp->size() != obs.fric.size())
        throw Error("FRCP size must match FRIC size item by item");
    const size_t n_fric = obs.frcp->size();
    if (n_fric == 0) return;

    const LevelData &lvl = t.level;
    const double pscale = cfg_.pressure_scale;
    const V3 &lat = info.lateral_axis;
    struct PItem {
        double p;
        V3 n;
        double rail;
    };
    std::vector<PItem> items;
    items.reserve(n_fric);
    size_t n_no_normal = 0;
    double fx_sum = 0.0, fy_sum = 0.0, fz_sum = 0.0, p_tot = 0.0;
    for (size_t j = 0; j < n_fric; ++j) {
        const FrcpItem &it = (*obs.frcp)[j];
        const FricItem &fc = obs.fric[j];
        double p = std::max(0.0, double(it.pressure));
        p_tot += p;
        if (!fc.lt_valid) {
            ++n_no_normal;
            continue;
        }
        double nx = double(fc.lt_normal[0]), ny = double(fc.lt_normal[1]), nz = double(fc.lt_normal[2]);
        double h = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (h < 1e-6) {
            ++n_no_normal;
            continue;
        }
        nx /= h, ny /= h, nz /= h;
        if (nx * (pos[0] - fc.lt_point[0]) + ny * (pos[1] - fc.lt_point[1]) + nz * (pos[2] - fc.lt_point[2]) < 0.0) {
            nx = -nx, ny = -ny, nz = -nz;
        }
        fx_sum += p * nx;
        fy_sum += p * ny;
        fz_sum += p * nz;
        items.push_back({p, V3{nx, ny, nz}, lvl.in_group(it.partner, G_RAILS) ? 1.0 : 0.0});
    }
    if (items.size() > 1) {
        std::stable_sort(items.begin(), items.end(), [](const PItem &a, const PItem &b) { return a.p > b.p; });
    }
    double *Fp = F.data();
    double *out = &Fp[off_pressure_];
    double *agg = &Fp[off_pressure_agg_];
    for (size_t i = 0; i < items.size() && int(i) < PRESSURE_SLOTS; ++i) {
        const PItem &it = items[i];
        double *row = out + i * PRESSURE_SLOT_LEN;
        V3 nf = to_frame(it.n, right_, fwd_);
        row[0] = 1.0;
        row[1] = it.p / (it.p + pscale);
        row[2] = nf[0];
        row[3] = nf[1];
        row[4] = nf[2];
        row[5] = it.n[0] * lat[0] + it.n[1] * lat[1] + it.n[2] * lat[2];
        row[6] = it.rail;
    }
    if (!items.empty()) {
        double m = std::sqrt(fx_sum * fx_sum + fy_sum * fy_sum + fz_sum * fz_sum);
        if (m > 1e-9) {
            double sc = (m / (m + pscale)) / m;
            V3 fs = to_frame(V3{fx_sum, fy_sum, fz_sum}, right_, fwd_);
            agg[1] = fs[0] * sc;
            agg[2] = fs[1] * sc;
            agg[3] = fs[2] * sc;
        }
    }
    if (!items.empty() || n_no_normal > 0) {
        agg[0] = p_tot / (p_tot + pscale);
        int tot_n = int(items.size() + n_no_normal);
        agg[4] = std::min(tot_n, 4) / 4.0;
    }
}

void FeatureExtractor::pickup_block(const GameTracker &t, std::vector<double> &F, FeatureInfo &info, const V3 *pos) {
    info.pickup_dist.reset();
    if (!t.pickups || t.pickups->empty()) return;
    double *Fp = F.data();
    int sec = t.sector();
    int n_sec = 0, n_all = 0;
    t.pickups->counts(sec, n_sec, n_all);
    Fp[off_pickups_left_ + 0] = n_sec / 5.0;
    Fp[off_pickups_left_ + 1] = n_all / 15.0;
    if (!pos) return;
    auto near = t.pickups->nearest(pos->data(), sec, PICKUP_SLOTS);
    if (near.empty()) return;
    const double sc = cfg_.pickup_scale;
    double *out = &Fp[off_pickups_];
    for (size_t j = 0; j < near.size(); ++j) {
        V3 d{near[j].pos[0] - (*pos)[0], near[j].pos[1] - (*pos)[1], near[j].pos[2] - (*pos)[2]};
        V3 df = to_frame(d, right_, fwd_);
        double *row = out + j * 6;
        row[0] = 1.0;
        row[1] = near[j].is_life ? 1.0 : 0.0;
        row[2] = clipd(df[0] / sc, -3.0, 3.0);
        row[3] = clipd(df[1] / sc, -3.0, 3.0);
        row[4] = clipd(df[2] / sc, -3.0, 3.0);
        row[5] = std::min(near[j].dist / sc, 3.0);
    }
    info.pickup_dist = near[0].dist;
}

void FeatureExtractor::bodies(const GameTracker &t, std::vector<double> &F, const V3 &pos, const V3 &vel) {
    const FeatureConfig &c = cfg_;
    struct Row { double dist; V3 d, rv; };
    std::vector<Row> rows;
    for (auto &b : t.obs->body) {
        if (t.level.in_group(b.ckid, G_STOPPER)) continue;
        V3 d{b.pos[0] - pos[0], b.pos[1] - pos[1], b.pos[2] - pos[2]};
        double dist = norm3(d.data());
        if (dist <= c.body_radius)
            rows.push_back({dist, d, V3{double(b.speed[0]) - vel[0], double(b.speed[1]) - vel[1], double(b.speed[2]) - vel[2]}});
    }
    std::stable_sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) { return a.dist < b.dist; });
    double *out = &F[size_t(off_bodies_)];
    for (size_t i = 0; i < rows.size() && int(i) < c.bodies; ++i) {
        out[7 * i] = 1;
        V3 a = to_frame(rows[i].d, right_, fwd_), b = to_frame(rows[i].rv, right_, fwd_);
        for (int k = 0; k < 3; ++k) out[7 * i + 1 + k] = a[k] / c.pos_scale, out[7 * i + 4 + k] = b[k] / c.vel_scale;
    }
}

double FeatureExtractor::depth_margin(const GameTracker &t, const V3 &pos) const {
    std::optional<double> best;
    for (auto &b : t.level.depth)
        if (b.lo[0] <= pos[0] && pos[0] <= b.hi[0] && b.lo[2] <= pos[2] && pos[2] <= b.hi[2]) {
            double m = pos[1] - double(b.hi[1]);
            best = best ? std::min(*best, m) : m;
        }
    return best ? *best : 20 * cfg_.pos_scale;
}

}  // namespace ballrain
