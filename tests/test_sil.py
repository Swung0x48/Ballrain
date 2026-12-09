"""Self-imitation (train_m2 --sil-coef): the buffer (ballrain.train.sil) and the loss term of ppo_update."""
import numpy as np
import torch

from ballrain.train.ppo import ActorCritic, ppo_update
from ballrain.train.sil import SILBuffer, value_fn


def _batch(n, n_obs, rng):
    return {"obs": rng.normal(size=(n, n_obs)).astype(np.float32), "actions": rng.integers(0, 9, n),
            "logp": np.full(n, -np.log(9), np.float32), "adv": rng.normal(size=n).astype(np.float32),
            "ret": rng.normal(size=n).astype(np.float32)}


def test_buffer_takes_rows_above_the_threshold_only():
    b = SILBuffer(capacity=100, adv_min=2.0)
    raw = np.arange(10, dtype=np.float32)[:, None].repeat(3, 1)
    adv = np.array([0, 5, 1, 3, -4, 0, 2.5, 0, 0, 1.9], np.float32)
    n = b.add(raw, np.arange(10), np.zeros(10), adv, adv_std=1.0)
    assert n == 3 and len(b) == 3
    assert list(b.act) == [1, 3, 6] and b.raw.shape == (3, 3)
    assert b.add(raw, np.arange(10), np.zeros(10), adv, adv_std=0.0) == 0  # no spread: nothing is "better"


def test_buffer_keeps_the_best_rows_when_full():
    b = SILBuffer(capacity=4, adv_min=0.0)
    adv = np.array([1, 9, 2, 8, 3, 7], np.float32)
    b.add(np.zeros((6, 2), np.float32), np.arange(6), np.zeros(6), adv, adv_std=1.0)
    assert sorted(b.act.tolist()) == [1, 3, 4, 5]


def test_refresh_drops_rows_the_value_head_caught_up_with():
    b = SILBuffer(capacity=10, adv_min=0.0, keep_min=0.1)
    b.add(np.zeros((3, 2), np.float32), np.array([0, 1, 2]), np.array([1.0, 5.0, 10.0]), np.ones(3), adv_std=1.0)
    dropped = b.refresh(lambda x: np.full(len(x), 5.0, np.float32), np.zeros((3, 2), np.float32), adv_std=1.0)
    assert dropped == 2 and b.act.tolist() == [2] and np.allclose(b.score, [5.0])


def test_value_fn_matches_the_model():
    m = ActorCritic(4, 9, (8,))
    x = np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32)
    with torch.no_grad():
        _, v = m(torch.as_tensor(x))
    assert np.allclose(value_fn(m)(x), v.numpy())


def test_sil_term_pulls_the_policy_toward_better_than_expected_actions():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = ActorCritic(6, 9, (32, 32))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    s_obs = rng.normal(size=(64, 6)).astype(np.float32)
    s_act = np.full(64, 4, np.int64)
    s_ret = np.full(64, 3.0, np.float32)  # well above the (near-zero) value of an untrained head
    for _ in range(30):
        st = ppo_update(m, opt, _batch(256, 6, rng), 1, 128, 0.2, 0.5, 0.0, 0.5, gen=torch.Generator().manual_seed(1),
                        sil_obs=s_obs, sil_act=s_act, sil_ret=s_ret, sil_coef=1.0, sil_scale=1.0, sil_batch=64)
    with torch.no_grad():
        logits, _ = m(torch.as_tensor(s_obs))
    assert float((logits.argmax(-1) == 4).float().mean()) > 0.9
    assert st["sil_n"] == 64 and st["sil_w"] > 0


def test_sil_rows_below_the_value_do_not_push():
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    m = ActorCritic(6, 9, (16,))
    s_obs = rng.normal(size=(32, 6)).astype(np.float32)
    st = ppo_update(m, torch.optim.Adam(m.parameters()), _batch(64, 6, rng), 1, 64, 0.2, 0.5, 0.0, 0.5,
                    sil_obs=s_obs, sil_act=np.zeros(32, np.int64), sil_ret=np.full(32, -100.0, np.float32),
                    sil_coef=1.0, sil_scale=1.0)
    assert st["sil_w"] == 0.0 and st["sil_pos"] == 0.0 and st["sil_pg"] == 0.0


def test_sil_off_no_stats_and_value_only_skips_it():
    rng = np.random.default_rng(1)
    m = ActorCritic(6, 9, (16,))
    st = ppo_update(m, torch.optim.Adam(m.parameters()), _batch(64, 6, rng), 1, 64, 0.2, 0.5, 0.0, 0.5)
    assert "sil_pg" not in st
    st = ppo_update(m, torch.optim.Adam(m.parameters()), _batch(64, 6, rng), 1, 64, 0.2, 0.5, 0.0, 0.5,
                    value_only=True, sil_obs=np.zeros((4, 6), np.float32), sil_act=np.zeros(4, np.int64),
                    sil_ret=np.ones(4, np.float32), sil_coef=1.0)
    assert "sil_pg" not in st


def _chunk(T, wid=0, ends=(), adv_rows=()):
    term = np.zeros(T, bool)
    eps = []
    for t, reason in ends:
        term[t] = True
        eps.append({"end": reason})
    return {"actions": np.zeros(T, np.int64), "terminated": term, "truncated": np.zeros(T, bool), "episodes": eps,
            "wid": wid, "copy": f"c{wid}"}, np.array([5.0 if t in adv_rows else 0.0 for t in range(T)], np.float32)


def _offer(b, parts):
    chunks = [c for c, _ in parts]
    adv = np.concatenate([a for _, a in parts])
    n = len(adv)
    raw = np.arange(n, dtype=np.float32)[:, None].repeat(2, 1)
    return b.offer(chunks, raw, np.arange(n), np.ones(n, np.float32), adv, 1.0)


def test_candidate_confirmed_after_its_life_goes_on_for_the_horizon():
    b = SILBuffer(capacity=100, adv_min=2.0, horizon=5)
    assert _offer(b, [_chunk(4, adv_rows=(1,))]) == 0  # 2 rows after it: still pending
    assert len(b) == 0 and b.pending[(0, "c0")]["rows"]
    assert _offer(b, [_chunk(4)]) == 1  # the next chunk of the same worker completes the horizon
    assert b.raw[0, 0] == 1.0 and b.confirmed == 1


def test_candidate_dropped_when_its_life_dies_or_stalls_within_the_horizon():
    for reason in ("BallOff", "stall", "cap", None):
        b = SILBuffer(capacity=100, adv_min=2.0, horizon=10)
        _offer(b, [_chunk(8, ends=((6, reason),), adv_rows=(2,))])
        _offer(b, [_chunk(20)])  # a new life afterwards does not revive it
        assert len(b) == 0 and b.discarded == 1, reason


def test_level_finish_within_the_horizon_confirms():
    b = SILBuffer(capacity=100, adv_min=2.0, horizon=50)
    assert _offer(b, [_chunk(8, ends=((6, "LevelFinish"),), adv_rows=(2, 6))]) == 2


def test_workers_are_followed_separately():
    b = SILBuffer(capacity=100, adv_min=2.0, horizon=3)
    _offer(b, [_chunk(2, wid=0, adv_rows=(1,)), _chunk(10, wid=1, ends=((0, "stall"),))])
    assert len(b) == 0 and b.discarded == 0  # worker 1's stall does not touch worker 0's candidate
    _offer(b, [_chunk(5, wid=0)])
    assert len(b) == 1


def _chunk_sec(secs, wid=0, ends=(), adv_rows=()):
    c, adv = _chunk(len(secs), wid, ends, adv_rows)
    return c, adv, np.asarray(secs, np.float32)


def _offer_sec(b, parts):
    chunks = [c for c, _, _ in parts]
    adv = np.concatenate([a for _, a, _ in parts])
    sec = np.concatenate([s for _, _, s in parts])
    n = len(adv)
    raw = np.stack([np.arange(n, dtype=np.float32), sec], 1)
    return b.offer(chunks, raw, np.arange(n), np.ones(n, np.float32), adv, 1.0)


def test_checkpoint_confirms_when_the_life_reaches_the_next_sector():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    assert _offer_sec(b, [_chunk_sec([0.25] * 40, adv_rows=(3,))]) == 0  # long life, still in its sector
    assert _offer_sec(b, [_chunk_sec([0.25, 0.25, 0.5, 0.5])]) == 1  # next checkpoint reached
    assert b.raw[0, 0] == 3.0


def test_checkpoint_drops_a_candidate_whose_life_ends_in_its_sector():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    _offer_sec(b, [_chunk_sec([0.25] * 300, ends=((299, "BallOff"),), adv_rows=(1,))])
    _offer_sec(b, [_chunk_sec([0.5] * 10)])  # the next life's sector does not count
    assert len(b) == 0 and b.discarded == 1


def test_checkpoint_level_finish_confirms():
    b = SILBuffer(capacity=100, adv_min=2.0, sector_col=1)
    assert _offer_sec(b, [_chunk_sec([1.0] * 6, ends=((5, "LevelFinish"),), adv_rows=(2,))]) == 1


def _chunk_ep(T, wid=0, ends=(), adv_rows=(), episode_id=1, secs=None, use_end_episodes=False):
    term = np.zeros(T, bool)
    eps = []
    end_episodes = {}
    end_reasons = {}
    for t, ep in ends:
        term[t] = True
        if use_end_episodes:
            end_episodes[t] = ep
            end_reasons[t] = ep.get("end")
        else:
            eps.append(ep)
    c = {
        "actions": np.zeros(T, np.int64),
        "terminated": term,
        "truncated": np.zeros(T, bool),
        "episodes": eps,
        "wid": wid,
        "copy": f"c{wid}",
        "episode_id": episode_id,
    }
    if use_end_episodes:
        c["end_episodes"] = end_episodes
        c["end_reasons"] = end_reasons
    adv = np.array([5.0 if t in adv_rows else 0.0 for t in range(T)], np.float32)
    sec = np.asarray(secs if secs is not None else [0.25] * T, np.float32)
    return c, adv, sec


def test_fast_clean_birth_confirms_only_qualifying_full_run_across_chunks():
    b = SILBuffer(
        capacity=100, adv_min=2.0, sector_col=1,
        confirm_mode="fast-clean-birth", finish_max_ms=95000.0, finish_lives_min=7,
    )
    assert _offer_sec(b, [_chunk_ep(4, adv_rows=(1,), episode_id=11, secs=[0.25, 0.25, 0.5, 0.5])]) == 0
    assert len(b) == 0 and b.confirmed == 0 and b.pending[(0, "c0")]["rows"]
    c2, a2, s2 = _chunk_ep(4, ends=((3, {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 94500.0, "lives_end": 7}),), adv_rows=(2,), episode_id=11, secs=[0.5, 0.75, 1.0, 1.0])
    raw2 = np.stack([np.arange(10, 14, dtype=np.float32), s2], 1)
    assert b.offer([c2], raw2, np.arange(10, 14), np.ones(4, np.float32), a2, 1.0) == 2
    assert len(b) == 2 and b.confirmed == 2 and b.discarded == 0
    assert list(b.act) == [1, 12] and list(b.raw[:, 0]) == [1.0, 12.0]


def test_fast_clean_birth_discards_non_qualifying_finishes_and_deaths():
    bad_cases = [
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 95001.0, "lives_end": 7},
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 0.0, "lives_end": 7},
        {"end": "LevelFinish", "start_frame": 100, "pickups_missed": 0, "sr_ms_end": 94000.0, "lives_end": 7},
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 1, "sr_ms_end": 94000.0, "lives_end": 7},
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": None, "sr_ms_end": 94000.0, "lives_end": 7},
        {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 94000.0, "lives_end": 6},
        {"end": "BallOff", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 40000.0, "lives_end": 4},
    ]
    for idx, ep in enumerate(bad_cases):
        b = SILBuffer(
            capacity=100, adv_min=2.0, sector_col=1,
            confirm_mode="fast-clean-birth", finish_max_ms=95000.0, finish_lives_min=7,
        )
        assert _offer_sec(b, [_chunk_ep(5, ends=((4, ep),), adv_rows=(1, 4), episode_id=20 + idx)]) == 0
        assert len(b) == 0 and b.discarded == 2, ep


def test_fast_clean_birth_supports_unpacked_end_episodes_dict():
    b = SILBuffer(
        capacity=100, adv_min=2.0,
        confirm_mode="fast-clean-birth", finish_max_ms=95000.0, finish_lives_min=7,
    )
    qual_ep = {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 93900.0, "lives_end": 7}
    assert _offer_sec(b, [_chunk_ep(5, ends=((4, qual_ep),), adv_rows=(0, 3), episode_id=99, use_end_episodes=True)]) == 2
    assert len(b) == 2 and b.confirmed == 2 and list(b.act) == [0, 3]


def test_finish_speed_admits_all_steps_and_enforces_worker_continuity():
    b = SILBuffer(
        capacity=100, confirm_mode="fast-clean-birth", finish_max_ms=94500.0, finish_lives_min=7,
        score_mode="finish-speed", speed_scale_ms=500.0,
    )
    c1, _, s1 = _chunk_ep(4, wid=0, adv_rows=(), episode_id=10)
    c1["worker_uid"] = "wA"
    c1["chunk_seq"] = 1
    raw1 = np.stack([np.arange(0, 4, dtype=np.float32), s1], 1)
    assert b.offer([c1], raw1, np.arange(0, 4), np.zeros(4, np.float32), np.zeros(4, np.float32), 1.0) == 0
    assert b.pending_count() == 4

    # Qualifying finish in next contiguous chunk admits ALL 7 steps (even with adv == 0)
    c2, _, s2 = _chunk_ep(
        3, wid=0,
        ends=((2, {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 93500.0, "lives_end": 7}),),
        episode_id=10, use_end_episodes=True,
    )
    c2["worker_uid"] = "wA"
    c2["chunk_seq"] = 2
    raw2 = np.stack([np.arange(4, 7, dtype=np.float32), s2], 1)
    assert b.offer([c2], raw2, np.arange(4, 7), np.zeros(3, np.float32), np.zeros(3, np.float32), 1.0) == 7
    assert len(b) == 7 and b.pending_count() == 0 and list(b.act) == [0, 1, 2, 3, 4, 5, 6]
    assert np.allclose(b.ret, 2.0) and np.allclose(b.score, 2.0)

    # Discontinuity on worker_uid discards pending; slow/dirty finishes are discarded
    c3, _, s3 = _chunk_ep(3, wid=1, episode_id=20)
    c3["worker_uid"] = "wB"
    c3["chunk_seq"] = 1
    c4, _, s4 = _chunk_ep(
        3, wid=1,
        ends=((2, {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 94600.0, "lives_end": 7}),),
        episode_id=20, use_end_episodes=True,
    )
    c4["worker_uid"] = "wB_new"
    c4["chunk_seq"] = 2
    raw34 = np.stack([np.arange(6, dtype=np.float32), np.concatenate([s3, s4])], 1)
    assert b.offer([c3, c4], raw34, np.arange(6), np.zeros(6, np.float32), np.zeros(6, np.float32), 1.0) == 0
    assert len(b) == 7 and b.discarded == 6


def test_finish_speed_refresh_noop_and_trim_keeps_fastest():
    b = SILBuffer(
        capacity=5, confirm_mode="fast-clean-birth", finish_max_ms=94500.0, finish_lives_min=7,
        score_mode="finish-speed", speed_scale_ms=500.0,
    )
    slow, _, s_slow = _chunk_ep(
        4, wid=0,
        ends=((3, {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 94400.0, "lives_end": 7}),),
        episode_id=1, use_end_episodes=True,
    )
    fast, _, s_fast = _chunk_ep(
        4, wid=1,
        ends=((3, {"end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 93500.0, "lives_end": 7}),),
        episode_id=2, use_end_episodes=True,
    )
    raw = np.stack([np.arange(8, dtype=np.float32), np.concatenate([s_slow, s_fast])], 1)
    b.offer([slow, fast], raw, np.arange(8), np.zeros(8, np.float32), np.zeros(8, np.float32), 1.0)
    assert b.refresh(lambda x: np.ones(len(x), np.float32) * 999.0, b.raw, 1.0) == 0
    assert len(b) == 5
    # All 4 transitions of the faster run (w=2.0, actions 4..7) must survive trimming against slow run (w=0.25)
    assert (b.score == 2.0).sum() == 4
    assert set(range(4, 8)).issubset(set(b.act.tolist()))


def test_ppo_update_sil_fixed_weight_cpu():
    import torch
    from ballrain.train.ppo import ActorCritic, ppo_update

    torch.manual_seed(0)
    m = ActorCritic(8, 5, hidden=(16,))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    batch = {
        "obs": np.random.randn(32, 8).astype(np.float32),
        "actions": np.random.randint(0, 5, 32, dtype=np.int64),
        "logp": np.full(32, -1.6, dtype=np.float32),
        "adv": np.random.randn(32).astype(np.float32),
        "ret": np.random.randn(32).astype(np.float32),
    }
    stats = ppo_update(
        m, opt, batch, epochs=2, minibatch=16, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
        device="cpu",
        sil_obs=np.random.randn(16, 8).astype(np.float32),
        sil_act=np.random.randint(0, 5, 16, dtype=np.int64),
        sil_ret=np.full(16, 1.5, dtype=np.float32),
        sil_coef=0.25, sil_scale=0.0, sil_batch=8, sil_wmax=4.0, sil_fixed_weight=True,
    )
    assert np.isfinite(stats["sil_pg"])
    assert abs(stats["sil_w"] - 1.5) < 1e-5
    assert abs(stats["sil_pos"] - 1.0) < 1e-5


def test_sector_speed_admits_only_fast_sectors_and_discards_slow_sectors():
    b = SILBuffer(
        capacity=100, sector_col=1, confirm_mode="fast-clean-birth", finish_max_ms=98000.0, finish_lives_min=7,
        score_mode="sector-speed", speed_scale_ms=150.0,
        sector_max_s={1: 31.95, 2: 21.95, 3: 13.68, 4: 26.25},
    )
    ep_ok = {
        "end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 94200.0, "lives_end": 7,
        "splits": [[2, 31.65, 30.58, 0.0], [3, 22.30, 21.08, 0.0], [4, 13.90, 13.17, 0.0], [99, 26.00, 25.49, 0.0]],
    }
    c1, _, s1 = _chunk_ep(
        8, wid=0, ends=((7, ep_ok),), episode_id=10,
        secs=[0.25, 0.25, 0.50, 0.50, 0.75, 0.75, 1.00, 1.00], use_end_episodes=True,
    )
    raw1 = np.stack([np.arange(8, dtype=np.float32), s1], 1)
    assert b.offer([c1], raw1, np.arange(8), np.zeros(8, np.float32), np.zeros(8, np.float32), 1.0) == 4
    assert list(b.act) == [0, 1, 6, 7]
    assert list(b.sec) == [1, 1, 4, 4]
    assert b.confirmed == 4 and b.discarded == 4
    assert np.allclose(b.score[:2], (31.95 - 31.65) * 1000.0 / 150.0, atol=1e-4)
    assert np.allclose(b.score[2:], (26.25 - 26.00) * 1000.0 / 150.0, atol=1e-4)

    # Dirty run (lives=6 or missed pickup) with fast splits admits 0 rows
    ep_dirty = {**ep_ok, "lives_end": 6}
    c2, _, s2 = _chunk_ep(4, wid=1, ends=((3, ep_dirty),), episode_id=11, secs=[0.25, 0.50, 0.75, 1.00], use_end_episodes=True)
    raw2 = np.stack([np.arange(4, dtype=np.float32), s2], 1)
    assert b.offer([c2], raw2, np.arange(4), np.zeros(4, np.float32), np.zeros(4, np.float32), 1.0) == 0
    assert len(b) == 4


def test_sector_speed_enforces_per_sector_quota_on_trim():
    b = SILBuffer(
        capacity=8, sector_col=1, confirm_mode="fast-clean-birth", finish_max_ms=98000.0, finish_lives_min=7,
        score_mode="sector-speed", speed_scale_ms=150.0,
        sector_max_s={1: 32.0, 2: 22.0, 3: 14.0, 4: 26.5},
    )
    ep_s4 = {
        "end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 95000.0, "lives_end": 7,
        "splits": [[2, 32.5, 30.58, 0.0], [3, 22.5, 21.08, 0.0], [4, 14.5, 13.17, 0.0], [99, 26.0, 25.49, 0.0]],
    }
    c_s4, _, s_s4 = _chunk_ep(2, wid=0, ends=((1, ep_s4),), episode_id=1, secs=[1.0, 1.0], use_end_episodes=True)
    b.offer([c_s4], np.stack([np.arange(2, dtype=np.float32), s_s4], 1), np.array([100, 101]), np.zeros(2, np.float32), np.zeros(2, np.float32), 1.0)

    # Flood with 5 S1 rows (quota per sector = 8 // 4 = 2): slower S1 (31.8s) vs faster S1 (31.5s)
    ep_s1_slow = {
        "end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 95000.0, "lives_end": 7,
        "splits": [[2, 31.8, 30.58, 0.0], [3, 22.5, 21.08, 0.0], [4, 14.5, 13.17, 0.0], [99, 27.0, 25.49, 0.0]],
    }
    ep_s1_fast = {
        "end": "LevelFinish", "start_frame": 0, "pickups_missed": 0, "sr_ms_end": 95000.0, "lives_end": 7,
        "splits": [[2, 31.5, 30.58, 0.0], [3, 22.5, 21.08, 0.0], [4, 14.5, 13.17, 0.0], [99, 27.0, 25.49, 0.0]],
    }
    c_a, _, sa = _chunk_ep(3, wid=1, ends=((2, ep_s1_slow),), episode_id=2, secs=[0.25, 0.25, 0.25], use_end_episodes=True)
    c_b, _, sb = _chunk_ep(2, wid=2, ends=((1, ep_s1_fast),), episode_id=3, secs=[0.25, 0.25], use_end_episodes=True)
    raw_ab = np.stack([np.arange(5, dtype=np.float32), np.concatenate([sa, sb])], 1)
    b.offer([c_a, c_b], raw_ab, np.array([10, 11, 12, 20, 21]), np.zeros(5, np.float32), np.zeros(5, np.float32), 1.0)

    assert len(b) == 4  # 2 S4 rows + 2 top S1 rows
    assert set(b.act[b.sec == 4].tolist()) == {100, 101}
    assert set(b.act[b.sec == 1].tolist()) == {20, 21}
