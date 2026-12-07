#include "ballrain/pickups.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "ballrain/json.h"
#include "ballrain/state.h"
#include "ballrain/util.h"

namespace ballrain {

static constexpr int CORE_MIN = 95;
static constexpr double PICK_SEARCH = 8.0;

static std::vector<PickupItem> load_placements(int level, const std::string &placements_dir) {
    if (level <= 0 || placements_dir.empty()) return {};
    char fname[32];
    std::snprintf(fname, sizeof fname, "L%02d.json", level);
    char last = placements_dir.back();
    std::string path = placements_dir + ((last == '/' || last == '\\') ? "" : "/") + fname;
    Bytes content;
    if (!read_file(path, content)) return {};
    Json doc = Json::parse(content);
    const Json *arr = doc.find("items");
    if (!arr || !arr->is_array()) return {};
    std::vector<PickupItem> out;
    for (const auto &it : arr->items()) {
        std::string kind = it.get_string("kind", "");
        if (kind != "point" && kind != "life") continue;
        PickupItem pi;
        pi.name = it.get_string("name", "");
        pi.is_life = (kind == "life");
        pi.sector = int(it.get_int("sector", 0));
        const Json *pv = it.find("position");
        if (pv && pv->is_array() && pv->items().size() >= 3) {
            for (int k = 0; k < 3; ++k) pi.pos[size_t(k)] = pv->at(size_t(k)).as_double();
        }
        out.push_back(std::move(pi));
    }
    return out;
}

PickupState::PickupState(int level, const std::string &placements_dir) : level_(level) {
    items_ = load_placements(level_, placements_dir);
}

void PickupState::start(const GameTracker &t, const std::vector<std::string> &collected_names) {
    collected_.clear();
    for (const auto &n : collected_names) collected_.insert(n);
    last_points_ = t.points();
    last_lives_ = t.lives();
    started_ = true;
}

void PickupState::respawn(const GameTracker &t) {
    int sec = t.sector();
    for (const auto &it : items_) {
        if (it.is_life && it.sector == sec) collected_.erase(it.name);
    }
    last_points_ = t.points();
    last_lives_ = t.lives();
    started_ = true;
}

int PickupState::nearest_uncollected(bool is_life, const double pos[3], double limit) const {
    int best = -1;
    double bd = limit;
    for (size_t i = 0; i < items_.size(); ++i) {
        const auto &it = items_[i];
        if (it.is_life != is_life || collected_.count(it.name)) continue;
        double dx = it.pos[0] - pos[0], dy = it.pos[1] - pos[1], dz = it.pos[2] - pos[2];
        double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d < bd) {
            best = int(i);
            bd = d;
        }
    }
    return best;
}

std::vector<std::string> PickupState::update(const GameTracker &t, const double *pos) {
    std::vector<std::string> added;
    int pts = t.points();
    int lvs = t.lives();
    if (started_ && pos != nullptr) {
        if (pts - last_points_ >= CORE_MIN) {
            int idx = nearest_uncollected(false, pos, PICK_SEARCH);
            if (idx >= 0) added.push_back(items_[size_t(idx)].name);
        }
        if (lvs > last_lives_) {
            int idx = nearest_uncollected(true, pos, PICK_SEARCH);
            if (idx >= 0) added.push_back(items_[size_t(idx)].name);
        }
    }
    for (const auto &n : added) collected_.insert(n);
    last_points_ = pts;
    last_lives_ = lvs;
    return added;
}

void PickupState::counts(int sector, int &n_sec, int &n_all) const {
    n_sec = 0;
    n_all = 0;
    for (const auto &it : items_) {
        if (collected_.count(it.name)) continue;
        ++n_all;
        if (it.sector == sector) ++n_sec;
    }
}

int PickupState::missed(int start_sector, int max_sector, bool finished) const {
    if (items_.empty()) return 0;
    int hi = max_sector - 1;
    if (finished) {
        std::set<int> secs;
        for (const auto &it : items_) secs.insert(it.sector);
        hi = int(secs.size());
    }
    int n = 0;
    for (const auto &it : items_) {
        if (it.sector >= start_sector && it.sector <= hi && !collected_.count(it.name)) ++n;
    }
    return n;
}

std::vector<PickupState::Nearest> PickupState::nearest(const double pos[3], int sector, int k) const {
    std::vector<Nearest> out;
    for (const auto &it : items_) {
        if (it.sector != sector || collected_.count(it.name)) continue;
        double dx = it.pos[0] - pos[0], dy = it.pos[1] - pos[1], dz = it.pos[2] - pos[2];
        double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        out.push_back({d, it.is_life, it.pos});
    }
    std::stable_sort(out.begin(), out.end(), [](const Nearest &a, const Nearest &b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.is_life < b.is_life;
    });
    if (int(out.size()) > k) out.resize(size_t(k));
    return out;
}

}  // namespace ballrain
