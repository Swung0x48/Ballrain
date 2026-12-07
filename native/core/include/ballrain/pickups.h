// Score and life ball placements & runtime pickup tracking (port of ballrain/pickups.py).
#pragma once

#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace ballrain {

class GameTracker;

struct PickupItem {
    std::string name;
    bool is_life = false;  // false = "point", true = "life"
    int sector = 0;
    std::array<double, 3> pos{};
};

class PickupState {
public:
    explicit PickupState(int level, const std::string &placements_dir = "");

    int level() const { return level_; }
    bool empty() const { return items_.empty(); }
    const std::vector<PickupItem> &items() const { return items_; }
    const std::set<std::string> &collected() const { return collected_; }

    void start(const GameTracker &t, const std::vector<std::string> &collected_names = {});
    void respawn(const GameTracker &t);
    std::vector<std::string> update(const GameTracker &t, const double *pos);

    void counts(int sector, int &n_sec, int &n_all) const;
    int missed(int start_sector, int max_sector, bool finished) const;
    struct Nearest {
        double dist;
        bool is_life;
        std::array<double, 3> pos;
    };
    std::vector<Nearest> nearest(const double pos[3], int sector, int k = 2) const;

private:
    int nearest_uncollected(bool is_life, const double pos[3], double limit = 8.0) const;

    int level_ = 0;
    std::vector<PickupItem> items_;
    std::set<std::string> collected_;
    int last_points_ = 0;
    int last_lives_ = 0;
    bool started_ = false;
};

}  // namespace ballrain
