#include "ballrain/reach_block.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>

#include "ballrain/features.h"
#include "ballrain/sha256.h"
#include "ballrain/util.h"

namespace ballrain {

std::string reach_mechanism_asset_pin(const std::string &mech_dir) {
    if (mech_dir.empty()) return "";
    Sha256 h;
    char last = mech_dir.back();
    std::string prefix = mech_dir + ((last == '/' || last == '\\') ? "" : "/");
    for (int k = 1; k <= 13; ++k) {
        char fname[16];
        std::snprintf(fname, sizeof fname, "L%02d.json", k);
        Bytes raw;
        if (!read_file(prefix + fname, raw)) return "";
        std::string norm;
        norm.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] == '\r' && i + 1 < raw.size() && raw[i + 1] == '\n') continue;
            norm.push_back(raw[i]);
        }
        Sha256 fh;
        fh.update(norm.data(), norm.size());
        std::string d = fh.digest();
        h.update(d.data(), d.size());
    }
    return h.hexdigest().substr(0, 16);
}

std::string reach_version() { return reach_version(false, ""); }

std::string reach_version(bool mechanisms, const std::string &mech_dir) {
    std::string base = "fastreach" + std::to_string(fastreach::BUILD_VERSION) + "." +
                       std::to_string(fastreach::QUERY_VERSION) + "-block" + std::to_string(REACH_BLOCK_VERSION);
    if (mechanisms) {
        std::string pin = reach_mechanism_asset_pin(mech_dir);
        if (!pin.empty()) return base + "-mech1-" + pin;
    }
    return base;
}

// ---------------------------------------------------------------------------------------------- constants (fastreach)
static const double DEATH_MIN_EXTENT = 20.0, R_BALL = 2.0;
static const double CONSTS[6] = {20.0, 66.0, 1.4, 0.5, 1.95, 0.1};  // GRAVITY PSI_HZ ROLL_INERTIA UP_FACE MOUNT_CAP MOUNT_FREE
static const double FAN_LOCAL_LO[3] = {-1.0, 0.0, -1.0}, FAN_LOCAL_HI[3] = {1.0, 16.0, 1.0};
static const double FAN_FORCE = 0.1;
static const char *const FAN_ENTITY = "P_Modul_18_Kollisionsquader";
static const double UNKNOWN_R = 8.0;
static const char *const BALL_NAMES[3] = {"Ball_Wood", "Ball_Paper", "Ball_Stone"};  // state.BALL_NAME_TYPES

static void put_f8(Sha256 &h, double v) {
    unsigned char b[8];
    std::memcpy(b, &v, 8);  // little-endian hosts only (x86, arm64)
    h.update(b, 8);
}

// ---------------------------------------------------------------------------------------------- canonical geometry

CanonicalGeometry canonical_geometry(const GameTracker &t, const LevelGeometry &geo) {
    const LevelData &lvl = t.level;
    const TriangleSet &T = geo.tris;
    size_t n = T.size();
    auto row = [&](size_t i) {
        return std::array<double, 9>{T.A[i][0], T.A[i][1], T.A[i][2], T.B[i][0], T.B[i][1], T.B[i][2],
                                     T.C[i][0], T.C[i][1], T.C[i][2]};
    };
    std::set<int64_t> rail_own(geo.rails.owner.begin(), geo.rails.owner.end());
    // entities: np.unique(owner) (sorted), each keyed by (name or "", its lexicographically smallest triangle)
    std::vector<int64_t> uo(T.owner.begin(), T.owner.end());
    std::sort(uo.begin(), uo.end());
    uo.erase(std::unique(uo.begin(), uo.end()), uo.end());
    std::map<int64_t, size_t> uidx;
    for (size_t i = 0; i < uo.size(); ++i) uidx[uo[i]] = i;
    std::vector<std::array<double, 9>> first(uo.size());
    std::vector<bool> have(uo.size(), false);
    for (size_t i = 0; i < n; ++i) {
        size_t u = uidx[T.owner[i]];
        auto r = row(i);
        if (!have[u] || r < first[u]) first[u] = r, have[u] = true;
    }
    std::vector<std::string> names(uo.size());
    for (size_t i = 0; i < uo.size(); ++i) {
        const std::string *nm = lvl.name(uint32_t(uo[i]));
        names[i] = nm ? *nm : "";
    }
    std::vector<size_t> order(uo.size());
    std::iota(order.begin(), order.end(), 0);
    // sorted(range(len(uo)), key=lambda i: ekey[i]): a stable sort by (name, triangle)
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return std::tie(names[a], first[a]) < std::tie(names[b], first[b]);
    });
    std::vector<int64_t> rank(uo.size());
    for (size_t k = 0; k < order.size(); ++k) rank[order[k]] = int64_t(k);
    std::vector<int64_t> r(n);
    for (size_t i = 0; i < n; ++i) r[i] = rank[uidx[T.owner[i]]];
    // np.lexsort((C.z, ..., A.x, rank)): by rank, then the 9 coordinates; stable
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<std::array<double, 9>> rows(n);
    for (size_t i = 0; i < n; ++i) rows[i] = row(i);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        if (r[a] != r[b]) return r[a] < r[b];
        return rows[a] < rows[b];
    });
    CanonicalGeometry g;
    g.A.reserve(3 * n), g.B.reserve(3 * n), g.C.reserve(3 * n), g.rank.reserve(n), g.rail.reserve(n);
    for (size_t i : idx) {
        for (int k = 0; k < 3; ++k) g.A.push_back(rows[i][k]), g.B.push_back(rows[i][3 + k]), g.C.push_back(rows[i][6 + k]);
        g.rank.push_back(r[i]);
        g.rail.push_back(rail_own.count(T.owner[i]) ? 1 : 0);
    }
    return g;
}

// ---------------------------------------------------------------------------------------------- fans, zones, key

std::vector<double> reach_fan_obbs(const LevelData &lvl) {
    std::vector<double> out;
    const size_t fl = std::strlen(FAN_ENTITY);
    for (auto &kv : lvl.by_name) {  // std::map: sorted by name (sorted(level.by_name.items()))
        const std::string &name = kv.first;
        if (name.compare(0, fl, FAN_ENTITY) != 0) continue;
        std::string tail = name.substr(fl);
        bool digits = !tail.empty() && std::all_of(tail.begin(), tail.end(), [](char c) { return c >= '0' && c <= '9'; });
        if (!(tail.empty() || digits)) continue;
        auto it = lvl.entities.find(kv.second);
        if (it == lvl.entities.end()) continue;
        const float *m = it->second.matrix;
        double M[4][3];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 3; ++j) M[i][j] = double(m[3 * i + j]);
        double sc[3], U[3][3], e[3];
        for (int i = 0; i < 3; ++i) sc[i] = std::sqrt((M[i][0] * M[i][0] + M[i][1] * M[i][1]) + M[i][2] * M[i][2]);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) U[i][j] = M[i][j] / sc[i];
        double half[3], mid[3];
        for (int i = 0; i < 3; ++i) half[i] = 0.5 * (FAN_LOCAL_HI[i] - FAN_LOCAL_LO[i]), mid[i] = 0.5 * (FAN_LOCAL_LO[i] + FAN_LOCAL_HI[i]);
        for (int i = 0; i < 3; ++i) e[i] = half[i] * sc[i];
        for (int j = 0; j < 3; ++j)  // 0.5 (lo + hi) @ A + M[3]
            out.push_back(((mid[0] * M[0][j] + mid[1] * M[1][j]) + mid[2] * M[2][j]) + M[3][j]);
        for (int i = 0; i < 3; ++i) out.push_back(e[i]);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) out.push_back(U[i][j]);
        for (int j = 0; j < 3; ++j)  // |U|^T @ e
            out.push_back((std::abs(U[0][j]) * e[0] + std::abs(U[1][j]) * e[1]) + std::abs(U[2][j]) * e[2]);
    }
    return out;
}

static std::string reach_fields_key_with_fans(const GameTracker &t, const CanonicalGeometry &g,
                                                const std::vector<double> &fans_vec) {
    Sha256 s;
    for (const auto *x : {&g.A, &g.B, &g.C})
        for (double v : *x) put_f8(s, v);
    for (int64_t v : g.rank) {
        unsigned char b[8];
        std::memcpy(b, &v, 8);
        s.update(b, 8);
    }
    if (!g.rail.empty()) s.update(g.rail.data(), g.rail.size());
    std::string static_key = "canon-" + s.hexdigest();
    Sha256 h;
    for (const DepthBox &d : t.level.depth) {
        double lo[3] = {double(d.lo[0]), double(d.lo[1]), double(d.lo[2])};
        double hi[3] = {double(d.hi[0]), double(d.hi[1]), double(d.hi[2])};
        if (std::min(hi[0] - lo[0], hi[2] - lo[2]) >= DEATH_MIN_EXTENT)
            for (double v : {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]}) put_f8(h, v);
    }
    h.update("|", 1);
    h.update("|fans", 5);
    for (double v : fans_vec) put_f8(h, v);
    put_f8(h, DEATH_MIN_EXTENT), put_f8(h, R_BALL);
    for (double v : CONSTS) put_f8(h, v);
    for (double v : FAN_LOCAL_LO) put_f8(h, v);
    for (double v : FAN_LOCAL_HI) put_f8(h, v);
    put_f8(h, FAN_FORCE);
    return static_key + ":" + h.hexdigest().substr(0, 16) + ":" + std::to_string(fastreach::BUILD_VERSION);
}

std::string reach_fields_key(const GameTracker &t, const CanonicalGeometry &g) {
    return reach_fields_key_with_fans(t, g, reach_fan_obbs(t.level));
}

std::string reach_fields_name(int level, const std::string &key) {
    char n[16];
    std::snprintf(n, sizeof n, "L%02d-", level);
    return n + Sha256::hex(key).substr(0, 16) + ".npz";
}

std::vector<double> reach_zone_boxes(const LevelData &lvl) {
    // FastReach.zone_boxes(level, exclude_names=BALL_NAME_TYPES) in phys_by_ent order, each (lo - 4, hi + 4)
    std::vector<double> out;
    std::vector<uint32_t> cks;
    for (auto &kv : lvl.phys_by_ent) cks.push_back(kv.first);
    std::sort(cks.begin(), cks.end());  // the order only permutes the boxes (any order gives the same zone test)
    for (uint32_t ck : cks) {
        const PhysRecord &p = lvl.phys_by_ent.at(ck);
        if (p.unphysicalize || p.fixed || lvl.in_group(ck, G_STOPPER)) continue;
        const std::string *nm = lvl.name(ck);
        if (nm && (*nm == BALL_NAMES[0] || *nm == BALL_NAMES[1] || *nm == BALL_NAMES[2])) continue;
        // LevelData.mesh_world_bbox: the exports with a Physicalize record of the entity, else its meshes
        std::vector<const Mesh *> ms;
        for (auto &pm : lvl.phys_meshes)
            if (pm.first.first == ck) ms.push_back(&pm.second.second);
        if (ms.empty())
            for (auto *e : lvl.meshes_of(ck)) ms.push_back(&e->mesh);
        bool any = false;
        double lo[3], hi[3];
        for (const Mesh *m : ms) {
            size_t nv = m->vertices.size() / 3;
            if (!nv) continue;
            const float *M = m->matrix;  // (4, 4) row-vector: V @ M[:3, :3] + M[3, :3]
            for (size_t k = 0; k < nv; ++k) {
                double v[3] = {double(m->vertices[3 * k]), double(m->vertices[3 * k + 1]), double(m->vertices[3 * k + 2])};
                for (int j = 0; j < 3; ++j) {
                    double w = ((v[0] * double(M[j]) + v[1] * double(M[4 + j])) + v[2] * double(M[8 + j])) + double(M[12 + j]);
                    if (!any) lo[j] = hi[j] = w;
                    else lo[j] = std::min(lo[j], w), hi[j] = std::max(hi[j], w);
                }
                any = true;
            }
        }
        if (!any) continue;
        for (int j = 0; j < 3; ++j) out.push_back(lo[j] - 4.0);
        for (int j = 0; j < 3; ++j) out.push_back(hi[j] + 4.0);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------- scaling

static std::array<double, N_REACH> scale_vector() {
    // reach_features._scale_vector over FEATURE_NAMES: 19 head entries, then 8 directions x 5
    std::array<double, N_REACH> s;
    s.fill(1.0);
    const double T = 1.0 / (double(fastreach::N_PSI) / 132.0), L = 1.0 / 20.0, V = 1.0 / 20.0;
    s[4] = T;   // air_t_first
    s[9] = T;   // air_t_near
    s[5] = L;   // air_first_dy
    s[6] = L;   // air_near_r
    s[7] = L;   // air_near_f
    s[8] = L;   // air_near_dy
    for (int d = 0; d < 8; ++d) {
        int b = 19 + 5 * d;  // edge, brake_margin, gap_deficit, obst, obst_deficit
        s[b] = L, s[b + 1] = L, s[b + 2] = V, s[b + 3] = L, s[b + 4] = V;
    }
    return s;
}

void reach_scale(const double raw[N_REACH], double out[N_REACH]) {
    static const std::array<double, N_REACH> S = scale_vector();
    for (int i = 0; i < N_REACH; ++i) {
        double v = raw[i] * S[i];
        if (std::isnan(v)) v = 0.0;
        else if (std::isinf(v)) v = v > 0 ? 1.0 : -1.0;
        out[i] = std::min(std::max(v, -1.0), 1.0);
    }
}

// ---------------------------------------------------------------------------------------------- the block

static void append_fan_obb(std::vector<double> &out, const double M[4][3]) {
    double sc[3], U[3][3], e[3];
    for (int i = 0; i < 3; ++i) sc[i] = std::sqrt((M[i][0] * M[i][0] + M[i][1] * M[i][1]) + M[i][2] * M[i][2]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) U[i][j] = M[i][j] / sc[i];
    double half[3], mid[3];
    for (int i = 0; i < 3; ++i) half[i] = 0.5 * (FAN_LOCAL_HI[i] - FAN_LOCAL_LO[i]), mid[i] = 0.5 * (FAN_LOCAL_LO[i] + FAN_LOCAL_HI[i]);
    for (int i = 0; i < 3; ++i) e[i] = half[i] * sc[i];
    for (int j = 0; j < 3; ++j)
        out.push_back(((mid[0] * M[0][j] + mid[1] * M[1][j]) + mid[2] * M[2][j]) + M[3][j]);
    for (int i = 0; i < 3; ++i) out.push_back(e[i]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out.push_back(U[i][j]);
    for (int j = 0; j < 3; ++j)
        out.push_back((std::abs(U[0][j]) * e[0] + std::abs(U[1][j]) * e[1]) + std::abs(U[2][j]) * e[2]);
}

static bool uses_lowered_plate(const GameTracker &t, const double pos[3],
                               const double ckid_d[8], uint32_t ckid) {
    // ckid_d: x, y, z, dx, dy, dz, alignment
    if (std::abs(pos[0] - ckid_d[0]) > 32.0 || std::abs(pos[2] - ckid_d[2]) > 32.0 ||
        std::abs(pos[1] - ckid_d[1]) > 12.0)
        return false;
    if (!t.obs || t.obs->body.empty()) return false;
    const BodyItem *hit = nullptr;
    int cnt = 0;
    for (const auto &b : t.obs->body) {
        if (b.ckid == ckid) {
            hit = &b;
            if (++cnt > 1) return false;
        }
    }
    if (cnt != 1 || !hit) return false;
    const float *m = hit->ck_matrix;
    double dot = double(m[0]) * ckid_d[3] + double(m[1]) * ckid_d[4] + double(m[2]) * ckid_d[5];
    return dot >= ckid_d[6] && std::abs(double(m[9]) - ckid_d[0]) <= 0.75 &&
           std::abs(double(m[10]) - ckid_d[1]) <= 0.75 && std::abs(double(m[11]) - ckid_d[2]) <= 0.75;
}

ReachBlock::ReachBlock(std::string fields_dir, double body_radius, const std::string &expect_version,
                       std::string mech_dir)
    : dir_(std::move(fields_dir)), mech_dir_(std::move(mech_dir)), body_radius_(body_radius) {
    mechanisms_ = (expect_version.find("-mech1-") != std::string::npos);
    if (mechanisms_ && !mech_dir_.empty()) {
        version_ = reach_version(true, mech_dir_);
    } else if (mechanisms_) {
        version_ = expect_version;  // verified against mech_dir when available
    } else {
        version_ = reach_version(false);
    }
    if (!expect_version.empty() && expect_version != version_)
        throw Error("FeatureConfig.reach_version " + expect_version + ": this client's reach block is " + version_ +
                    " (the policy was trained on another block: update the client)");
}

const ReachBlock::LevelState &ReachBlock::level_state(const GameTracker &t, const LevelGeometry &geo) {
    if (state_tracker_ != t.serial || state_version_ != t.level.version || state_level_no_ != t.level_no ||
        state_.key.empty()) {
        state_ = LevelState{};
        std::optional<LevelGeometry> raw_geo;
        const LevelGeometry &reach_geo = (geo.key == 0) ? raw_geo.emplace(t) : geo;
        CanonicalGeometry base_geom = canonical_geometry(t, reach_geo);
        state_.key = reach_fields_key(t, base_geom);
        state_.zones = reach_zone_boxes(t.level);
        for (int k = 0; k < 3; ++k) state_.mech_keys[k] = state_.key;
        if (mechanisms_ && !mech_dir_.empty() && t.level_no >= 1 && t.level_no <= 13) {
            char fname[16];
            std::snprintf(fname, sizeof fname, "L%02d.json", t.level_no);
            char last = mech_dir_.back();
            std::string path = mech_dir_ + ((last == '/' || last == '\\') ? "" : "/") + fname;
            Bytes content;
            if (read_file(path, content)) {
                Json data = Json::parse(content);
                // layers_for_tracker
                const Json *plates = data.find("plates");
                const Json *layers_obj = data.find("layers");
                const Json *phys_parts = data.find("physical_parts");
                const Json *p25 = phys_parts ? phys_parts->find("P_Modul_25") : nullptr;
                std::vector<const Json *> matched;
                if (plates && plates->is_array()) {
                    for (const auto &pl : plates->items()) {
                        std::string obj = pl.get_string("object", "");
                        auto it = t.level.by_name.find(obj);
                        if (it == t.level.by_name.end() || !t.level.phys_by_ent.count(it->second)) continue;
                        double lo[3], hi[3];
                        if (!t.level.mesh_world_bbox(it->second, lo, hi)) continue;
                        const Json *src_ent = p25 ? p25->find(obj) : nullptr;
                        const Json *src_bb = src_ent ? src_ent->find("bbox") : nullptr;
                        if (!src_bb || !src_bb->is_array() || src_bb->items().size() < 2) continue;
                        bool ok = true;
                        for (int j = 0; j < 3; ++j) {
                            double slo = src_bb->at(size_t(0)).at(size_t(j)).as_double();
                            double shi = src_bb->at(size_t(1)).at(size_t(j)).as_double();
                            if (std::abs(lo[j] - slo) > 0.15 || std::abs(hi[j] - shi) > 0.15) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) matched.push_back(&pl);
                    }
                }
                if (!matched.empty() && layers_obj && layers_obj->is_object()) {
                    std::map<std::string, std::string> built_keys;
                    for (int k = 0; k < 3; ++k) {
                        std::string lname = layers_obj->get_string(std::to_string(k), "");
                        if (lname.empty()) continue;
                        auto bit = built_keys.find(lname);
                        if (bit != built_keys.end()) {
                            state_.mech_keys[k] = bit->second;
                            continue;
                        }
                        std::vector<double> tris;
                        for (const Json *pl : matched) {
                            const Json *arr = pl->find(lname);
                            if (!arr || !arr->is_array()) continue;
                            for (const auto &tri : arr->items()) {
                                if (tri.is_array() && tri.items().size() == 3 && tri.at(size_t(0)).is_array()) {
                                    for (size_t v = 0; v < 3; ++v)
                                        for (size_t c = 0; c < 3; ++c)
                                            tris.push_back(tri.at(v).at(c).as_double());
                                } else {
                                    tris.push_back(tri.as_double());
                                }
                            }
                        }
                        if (!tris.empty() && tris.size() % 9 == 0) {
                            CanonicalGeometry aug = base_geom;
                            int64_t new_rank = aug.rank.empty() ? 0 : (*std::max_element(aug.rank.begin(), aug.rank.end()) + 1);
                            size_t n_add = tris.size() / 9;
                            for (size_t i = 0; i < n_add; ++i) {
                                for (int c = 0; c < 3; ++c) {
                                    aug.A.push_back(tris[9 * i + c]);
                                    aug.B.push_back(tris[9 * i + 3 + c]);
                                    aug.C.push_back(tris[9 * i + 6 + c]);
                                }
                                aug.rank.push_back(new_rank);
                                aug.rail.push_back(0);
                            }
                            std::string mkey = reach_fields_key(t, aug) + "|" + version_;
                            built_keys[lname] = mkey;
                            state_.mech_keys[k] = mkey;
                            state_.has_mech_layers = true;
                        }
                    }
                    if (matched.size() == 1) {
                        const Json *pr = matched[0]->find("state_probe");
                        if (pr && !pr->is_null() && pr->is_object()) {
                            StateProbe sp;
                            sp.from_ball = int(pr->get_int("from_ball", 0));
                            sp.field_of_ball = int(pr->get_int("field_of_ball", 0));
                            std::string obj = matched[0]->get_string("object", "");
                            auto it = t.level.by_name.find(obj);
                            if (it != t.level.by_name.end()) {
                                sp.ckid = it->second;
                                const Json *pv = pr->find("pivot");
                                const Json *da = pr->find("down_axis");
                                for (int c = 0; c < 3; ++c) {
                                    sp.pivot[c] = pv->at(size_t(c)).as_double();
                                    sp.down_axis[c] = da->at(size_t(c)).as_double();
                                }
                                sp.min_alignment = pr->get_double("min_alignment", 0.0);
                                state_.probe = sp;
                            }
                        }
                    }
                }
                // fan_layer: recovered_fans
                const Json *rec_fans = data.find("recovered_fans");
                const Json *placements = data.find("placements");
                if (rec_fans && rec_fans->is_array() && !rec_fans->items().empty() && placements && placements->is_array()) {
                    // existing fan matrices
                    std::vector<std::array<double, 3>> existing_pos;
                    const size_t fl = std::strlen(FAN_ENTITY);
                    for (auto &kv : t.level.by_name) {
                        const std::string &name = kv.first;
                        if (name.compare(0, fl, FAN_ENTITY) != 0) continue;
                        std::string tail = name.substr(fl);
                        bool digits = !tail.empty() && std::all_of(tail.begin(), tail.end(), [](char c) { return c >= '0' && c <= '9'; });
                        if (!(tail.empty() || digits)) continue;
                        auto it = t.level.entities.find(kv.second);
                        if (it == t.level.entities.end()) continue;
                        const float *m = it->second.matrix;
                        existing_pos.push_back({double(m[9]), double(m[10]), double(m[11])});
                    }
                    std::vector<double> extra_obbs;
                    for (const auto &cand : rec_fans->items()) {
                        int ph_row = int(cand.get_int("ph_row", -1));
                        if (ph_row < 0 || size_t(ph_row) >= placements->items().size()) continue;
                        const Json &pl = placements->at(size_t(ph_row));
                        int64_t psec = pl.get_int("sector", -1);
                        std::string ptype = pl.get_string("type", "");
                        auto arr_sec = t.arrays.get_int("PH", ph_row, 0, -999999);
                        auto arr_type = t.arrays.get("PH", ph_row, 1);
                        auto arr_mat = t.arrays.get("PH", ph_row, 2);
                        if (arr_sec != psec || !arr_type || arr_type->s != ptype || !arr_mat ||
                            arr_mat->kind != CellValue::Matrix)
                            continue;
                        const Json *pmat = pl.find("matrix");
                        if (!pmat || !pmat->is_array() || pmat->items().size() < 4) continue;
                        bool match = true;
                        for (int r = 0; r < 4 && match; ++r)
                            for (int c = 0; c < 4; ++c) {
                                double pv = pmat->at(size_t(r)).at(size_t(c)).as_double();
                                if (std::abs(double(arr_mat->m[4 * r + c]) - pv) > 0.02) {
                                    match = false;
                                    break;
                                }
                            }
                        if (!match) continue;
                        const Json *cmat = cand.find("matrix");
                        if (!cmat || !cmat->is_array() || cmat->items().size() < 4) continue;
                        double M[4][3];
                        for (int r = 0; r < 4; ++r)
                            for (int c = 0; c < 3; ++c) M[r][c] = cmat->at(size_t(r)).at(size_t(c)).as_double();
                        bool dup = false;
                        for (const auto &ep : existing_pos) {
                            double dx = ep[0] - M[3][0], dy = ep[1] - M[3][1], dz = ep[2] - M[3][2];
                            if (std::sqrt(dx * dx + dy * dy + dz * dz) < 0.5) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) append_fan_obb(extra_obbs, M);
                    }
                    if (!extra_obbs.empty()) {
                        std::vector<double> all_fans = reach_fan_obbs(t.level);
                        all_fans.insert(all_fans.end(), extra_obbs.begin(), extra_obbs.end());
                        state_.fans_override = std::move(all_fans);
                    }
                }
            }
        }
        state_tracker_ = t.serial, state_version_ = t.level.version, state_level_no_ = t.level_no;
    }
    return state_;
}

std::shared_ptr<const fastreach::Fields> ReachBlock::fields(int level, const std::string &key) {
    for (auto it = cache_.begin(); it != cache_.end(); ++it)
        if (it->first == key) {
            cache_.splice(cache_.begin(), cache_, it);
            return cache_.front().second;
        }
    if (dir_.empty()) throw Error("the reach block needs its fields (no fields directory)");
    std::string path = dir_ + "/" + reach_fields_name(level, key);
    if (!file_exists(path)) throw Error("no reach fields for this geometry: " + reach_fields_name(level, key));
    // one load per file and process (Fields are read-only and thread-safe): every instance's ReachBlock and every
    // task share it while any of them holds it
    static std::mutex mu;
    static std::map<std::string, std::weak_ptr<const fastreach::Fields>> shared;
    std::shared_ptr<const fastreach::Fields> f;
    {
        std::lock_guard<std::mutex> g(mu);
        f = shared[path].lock();
        if (!f) f = fastreach::Fields::load(path), shared[path] = f;
    }
    if (f->key != key) throw Error("reach fields " + reach_fields_name(level, key) + " were built for another key");
    cache_.emplace_front(key, f);
    while (cache_.size() > 6) cache_.pop_back();
    return f;
}

void ReachBlock::compute(const GameTracker &t, const LevelGeometry &geo, const V3 &pos, const V3 &vel, int quarter,
                         int ball_type, double out[N_REACH], double raw[N_REACH], std::string *key) {
    bool finite = true;
    for (int k = 0; k < 3; ++k) finite = finite && std::isfinite(pos[k]) && std::isfinite(vel[k]);
    if (!finite) {  // perceive refuses it: zeros (raw NaN)
        for (int i = 0; i < N_REACH; ++i) out[i] = 0.0, raw[i] = std::nan("");
        if (key) key->clear();
        return;
    }
    const LevelState &st = level_state(t, geo);
    int k_idx = (ball_type >= 0 && ball_type <= 2) ? ball_type : 0;
    double p[3] = {pos[0], pos[1], pos[2]}, v[3] = {vel[0], vel[1], vel[2]};
    if (st.probe && k_idx == st.probe->from_ball) {
        double pd[7] = {st.probe->pivot[0], st.probe->pivot[1], st.probe->pivot[2],
                        st.probe->down_axis[0], st.probe->down_axis[1], st.probe->down_axis[2],
                        st.probe->min_alignment};
        if (uses_lowered_plate(t, p, pd, st.probe->ckid)) k_idx = st.probe->field_of_ball;
    }
    const std::string &fkey = st.mech_keys[k_idx];
    auto f = fields(t.level_no, fkey);
    const std::vector<double> *fans_ovr = st.fans_override ? &*st.fans_override : nullptr;
    fastreach::perceive(*f, ws_, st.zones, ball_type, quarter, p, v, raw, nullptr, nullptr, fans_ovr);
    // reach_features.moving_bodies + FastReach.perceive: a moving body within UNKNOWN_R of the ball = unknown zone
    if (t.obs) {
        for (const BodyItem &b : t.obs->body) {
            if (t.level.in_group(b.ckid, G_STOPPER)) continue;
            double d[3] = {b.pos[0] - p[0], b.pos[1] - p[1], b.pos[2] - p[2]};
            double n = std::sqrt((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]);
            if (n <= body_radius_ && n < UNKNOWN_R) raw[2] = 1.0;
        }
    }
    if (raw[2] > 0.5) raw[1] = 0.0;  // unknown_zone wins over doomed
    reach_scale(raw, out);
    if (key) *key = fkey;
}

}  // namespace ballrain
