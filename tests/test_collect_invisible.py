"""RewardConfig.pending_followers_as_points / EnvConfig.collect_invisible: the small balls following count as collected
from the moment they appear, so a collect pause changes neither the pickup reward nor the points input."""
from types import SimpleNamespace

import numpy as np

from ballrain.env import BallanceEnv
from ballrain.rewards import RewardConfig, Reward


def _tr(points, followers, lives=7):
    return SimpleNamespace(points=points, lives=lives, life_bonus=200, points_at_finish=None, lives_at_finish=None,
                           followers_at_finish=None, followers=lambda: followers)


def _pickups(flag, seq):
    r = Reward(RewardConfig(pickup_weight=0.5, pending_followers_as_points=flag))
    r.points, r.lives = seq[0][0] + (20 * seq[0][1] if flag else 0), 7
    out = []
    for pts, fol in seq[1:]:
        out.append(r._pickup_terms(_tr(pts, fol), False, False).get("pickup", 0.0))
    return out


def test_reward_at_pickup_not_at_collect():
    # core +100 with 6 followers appearing, a few ticks, then the collect pause turns the 6 into +120 points
    seq = [(1000, 0), (1100, 6), (1099, 6), (1219, 0)]
    assert _pickups(False, seq) == [50.0, 0.0, 60.0]  # old: the follower value is paid at the collect
    assert _pickups(True, seq) == [110.0, 0.0, 0.0]   # new: paid when they appear, nothing at the collect


def test_points_input_does_not_jump_at_collect():
    sl = {"points": slice(3, 4)}
    env = SimpleNamespace(cfg=SimpleNamespace(collect_invisible=True), fx=SimpleNamespace(slices=lambda: sl))
    before = np.zeros(6, np.float32); before[3] = 1.100  # 1100 points, 6 following
    env.session = SimpleNamespace(tracker=SimpleNamespace(followers=lambda: 6))
    BallanceEnv._apply_collect_invisible(env, before)
    after = np.zeros(6, np.float32); after[3] = 1.220   # collected: 1220 points, none following
    env.session = SimpleNamespace(tracker=SimpleNamespace(followers=lambda: 0))
    BallanceEnv._apply_collect_invisible(env, after)
    assert abs(before[3] - after[3]) < 1e-6
