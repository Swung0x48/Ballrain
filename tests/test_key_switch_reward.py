"""Opt-in key-switch cost (RewardConfig.key_switch_cost): a decision whose action differs from the previous one costs
key_switch_cost inside the route-s window; off by default, bit-identical to the reward before the term existed."""
import pytest

from ballrain.rewards import Reward, RewardConfig
from tests.test_lane_reward import BEFORE, RUN_CFG, T, sequence


def actions():
    """A key sequence with switches everywhere along sequence()'s route (s 140-210)."""
    return [(i // 3) % 9 for i in range(60)]


def run(cfg, pass_action):
    t = T()
    r = Reward(cfg)
    r.begin(t, 140.0)
    out = []
    for (s, sup, rb, died, dp, cp, finfo), a in zip(sequence(), actions()):
        t.sr_ms += 1000 / 132
        t.points += dp
        if cp:
            t.checkpoints += 1
        out.append(r.step(t, s, died, False, died, rebase=rb, supported=sup, action=a if pass_action else None))
    return out


def test_off_is_bit_identical_to_before():
    for pass_action in (False, True):
        for cfg in (RewardConfig(mode="sr", **RUN_CFG),
                    RewardConfig(mode="sr", key_switch_s=(150.0, 200.0), **RUN_CFG)):  # a window alone changes nothing
            got = run(cfg, pass_action)
            assert [rew for rew, _ in got] == BEFORE
            assert all("key_switch" not in terms for _, terms in got)


def test_on_without_action_changes_nothing():
    got = run(RewardConfig(mode="sr", key_switch_cost=0.05, key_switch_s=(150.0, 200.0), **RUN_CFG), False)
    assert [rew for rew, _ in got] == BEFORE


def _cfg(**kw):
    return RewardConfig(mode="sr", progress_weight=0.0, time_weight=0.0, death_penalty=0.0, death_refund=0.0,
                        hold_unsupported=False, key_switch_s=(150.0, 300.0), **kw)


def test_costs_switches_inside_the_window_only():
    t = T()
    r = Reward(_cfg(key_switch_cost=0.05))
    r.begin(t, 148.0)
    st = lambda s, a: r.step(t, s, False, False, False, supported=True, action=a)[1].get("key_switch", 0.0)
    assert st(149.0, 5) == 0.0  # first decision of the life
    assert st(150.0, 6) == 0.0  # decided at s 149 (before the window)
    assert st(151.0, 6) == 0.0  # same key
    assert st(152.0, 5) == pytest.approx(-0.05)  # decided at s 151: a switch
    assert st(153.0, 5) == 0.0
    assert st(301.0, 1) == pytest.approx(-0.05)  # decided at s 153
    assert st(302.0, 5) == 0.0  # decided at s 301, past the window
    assert st(303.0, 5) == 0.0
    r.begin(t, 200.0)  # a new life: no previous key
    assert st(201.0, 3) == 0.0
    assert st(202.0, 4) == pytest.approx(-0.05)


def test_previous_key_is_tracked_outside_the_window():
    t = T()
    r = Reward(_cfg(key_switch_cost=0.1))
    r.begin(t, 140.0)
    st = lambda s, a: r.step(t, s, False, False, False, supported=True, action=a)[1].get("key_switch", 0.0)
    st(145.0, 2)
    st(150.5, 7)  # switched outside the window: free
    assert st(151.0, 7) == 0.0  # the same key as the decision before, inside the window: free
    assert r.terms.get("key_switch", 0.0) == 0.0


def test_validation():
    for kw in ({"key_switch_cost": -0.1}, {"key_switch_cost": float("inf")}, {"key_switch_cost": 0.1, "key_switch_s": ()},
               {"key_switch_cost": 0.1, "key_switch_s": (300.0, 150.0)}, {"key_switch_cost": 0.1, "key_switch_s": (-1.0, 9.0)},
               {"key_switch_cost": 0.1, "key_switch_s": (150.0, 300.0), "mode": "hs"}):
        with pytest.raises(ValueError):
            Reward(RewardConfig(**kw))
    Reward(RewardConfig(key_switch_cost=0.1, key_switch_s=[185.0, 300.0]))
