"""Tests for FeatureConfig.score_counters=False (349 -> 346 dim cleanup), checkpoint/teacher pruning, and gating."""
from dataclasses import asdict
from pathlib import Path
import queue
import sys

import numpy as np
import pytest
import torch

from ballrain.env import BallanceEnv, EnvConfig
from ballrain.fakegame import FakeLauncher
from ballrain.features import (
    CONTACT_FEATURE_VERSION,
    FeatureConfig,
    FeatureExtractor,
    layout_size,
    layout_slices,
    make_layout,
)
from ballrain.pool import counters as pool_counters
from ballrain.state import GameTracker
from ballrain.train.anchor import teacher_layout_error
from ballrain.train.grow import GrowError, load_grown, prune_keep_indices
from ballrain.train.ppo import ActorCritic, RunningMeanStd, normalize
from ballrain.train.remote import PROTOCOL, RemoteHub

# Matches the 349-dim play57e mainline feature configuration.
MAINLINE_BASE = dict(
    hs_block=False,
    camera="world",
    far_waypoints=(20.0, 30.0, 45.0),
    ref_speed_at=(0.0, 15.0, 30.0),
    path_dir="benchmarks/refpaths-hs",
    reach=True,
    version=CONTACT_FEATURE_VERSION,
    pickups=True,
    pressure=True,
)


def _trained_ckpt(cfg: FeatureConfig, use_adamw: bool = False):
    n = layout_size(cfg)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = ActorCritic(n, 9, (64, 64), "relu")
    if use_adamw:
        decay = [p for p in model.parameters() if p.ndim >= 2]
        nodecay = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-4}, {"params": nodecay, "weight_decay": 0.0}],
                                lr=1e-4, eps=1e-5)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-5)
    rms = RunningMeanStd(n)
    rms.update(rng.normal(0.5, 1.5, (512, n)))
    for _ in range(3):
        x = torch.as_tensor(normalize(rng.normal(0.5, 1.5, (32, n)), rms.state_dict()))
        logits, val = model(x)
        loss = logits.logsumexp(-1).mean() + (val ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"model": model.state_dict(), "opt": opt.state_dict(), "rms": rms.state_dict(), "n_obs": n, "n_act": 9,
            "env_config": {"features": asdict(cfg)}}, model, rms


def test_layout_and_serialization():
    f_on = FeatureConfig(**MAINLINE_BASE, score_counters=True)
    f_off = FeatureConfig(**MAINLINE_BASE, score_counters=False)
    assert layout_size(f_on) == 349
    assert layout_size(f_off) == 346
    assert layout_size(FeatureConfig()) == 204
    assert layout_size(FeatureConfig(score_counters=False)) == 201

    names_off = [n for n, _ in make_layout(f_off)]
    for dropped in ("lives", "points", "sr_s"):
        assert dropped not in names_off
    for kept in ("sector", "transforming", "ball_nav", "depth_margin"):
        assert kept in names_off

    assert "score_counters" not in f_on.to_dict()
    assert f_off.to_dict()["score_counters"] is False

    fx_on = FeatureExtractor(FeatureConfig(score_counters=True))
    fx_off = FeatureExtractor(FeatureConfig(score_counters=False))
    tr = GameTracker(1)
    v_on, _ = fx_on.compute(tr)
    v_off, _ = fx_off.compute(tr)
    keep_idx, dropped = prune_keep_indices(asdict(FeatureConfig(score_counters=True)),
                                           asdict(FeatureConfig(score_counters=False)), 204, 201)
    assert dropped == ["lives", "points", "sr_s"]
    assert np.array_equal(v_off, v_on[keep_idx])


@pytest.mark.parametrize("use_adamw", [False, True])
def test_prune_349_to_346_matches_at_mean_and_updates_opt(use_adamw: bool):
    f_on = FeatureConfig(**MAINLINE_BASE, score_counters=True)
    f_off = FeatureConfig(**MAINLINE_BASE, score_counters=False)
    src, old, old_rms = _trained_ckpt(f_on, use_adamw=use_adamw)
    new = ActorCritic(346, 9, (64, 64), "relu")
    if use_adamw:
        decay = [p for p in new.parameters() if p.ndim >= 2]
        nodecay = [p for p in new.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-4}, {"params": nodecay, "weight_decay": 0.0}],
                                lr=1e-4, eps=1e-5)
    else:
        opt = torch.optim.Adam(new.parameters(), lr=1e-4, eps=1e-5)
    new_rms = RunningMeanStd(346)
    logs: list[str] = []
    assert load_grown(new, opt, new_rms, src, 346, asdict(f_off), load_opt=True, log=logs.append)
    assert any("pruned from 349 to 346" in m for m in logs)

    keep_idx, dropped = prune_keep_indices(asdict(f_on), asdict(f_off), 349, 346)
    assert dropped == ["lives", "points", "sr_s"]
    sl_on = layout_slices(f_on)
    drop_cols = [sl_on["lives"].start, sl_on["points"].start, sl_on["sr_s"].start]

    rng = np.random.default_rng(7)
    x_on = rng.normal(0.5, 1.5, (16, 349))
    x_on[:, drop_cols] = old_rms.mean[drop_cols]
    x_off = x_on[:, keep_idx]

    a_on = normalize(x_on, old_rms.state_dict())
    a_off = normalize(x_off, new_rms.state_dict())
    with torch.no_grad():
        lo, vo = old(torch.as_tensor(a_on))
        ln, vn = new(torch.as_tensor(a_off))
    assert torch.allclose(lo, ln, atol=1e-5)
    assert torch.allclose(vo, vn, atol=1e-5)

    # One backward/optimizer step should succeed cleanly with pruned 2D moments.
    ln_g, vn_g = new(torch.as_tensor(a_off))
    loss = ln_g.sum() + vn_g.sum()
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_arbitrary_or_unspecified_shrink_still_refused():
    f_on = FeatureConfig(**MAINLINE_BASE, score_counters=True)
    src, _, _ = _trained_ckpt(f_on)
    with pytest.raises(GrowError, match="shrink"):
        load_grown(ActorCritic(346, 9, (64, 64), "relu"), None, RunningMeanStd(346), src, 346, None)
    bad_target = FeatureConfig(hs_block=False, camera="world", height_grid=9, score_counters=False)
    with pytest.raises(GrowError, match="shrink"):
        prune_keep_indices(asdict(f_on), asdict(bad_target), 349, layout_size(bad_target))


def test_teacher_layout_error_and_env_noops():
    f_on = FeatureConfig(**MAINLINE_BASE, score_counters=True)
    f_off = FeatureConfig(**MAINLINE_BASE, score_counters=False)
    assert teacher_layout_error(asdict(f_off), asdict(f_on), 349, 346, 9, 9) is None
    err = teacher_layout_error(asdict(f_on), asdict(f_off), 346, 349, 9, 9)
    assert err is not None and "score_counters" in err

    # pool.counters is a no-op when lives/points/sr_s are absent
    sl_off = layout_slices(f_off)
    cr_spec = {"lives": {"values": [0.1, 0.2], "p": [0.5, 0.5]}, "sr_s": [0.0, 0.3], "points": [-0.05, 0.45]}
    ops = pool_counters.draw(cr_spec, seed=123, life=0, slices=sl_off)
    assert ops is None
    vec = np.arange(346, dtype=np.float32)
    assert np.array_equal(pool_counters.apply(vec, ops), vec)

    # Fake BallanceEnv with score_counters=False and collect_invisible=True does not fail
    f_fake = FeatureConfig(score_counters=False)
    env = BallanceEnv(EnvConfig(features=f_fake, collect_invisible=True), launcher=FakeLauncher())
    try:
        obs, _ = env.reset()
        assert obs.shape == (201,)
        obs2, _, _, _, _ = env.step(0)
        assert obs2.shape == (201,)
    finally:
        env.close()


def test_train_m2_no_score_counters_wiring():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_m2

    assert train_m2.parse(["--run", "x"]).no_score_counters is False
    a = train_m2.parse(["--run", "x", "--level", "1", "--no-score-counters", "--world-actions", "--reach",
                        "--contacts", "--pickups", "--pressure", "--path-dir", "benchmarks/refpaths-hs",
                        "--far-waypoints", "20,30,45", "--ref-speed-at", "0,15,30"])
    assert a.no_score_counters is True
    fc = train_m2.make_env_config(a, Path("unused")).features
    assert fc.score_counters is False
    assert layout_size(fc) == 346


def test_remote_hub_requires_score_counters_v1():
    from multiprocessing.connection import Client

    for sc, ok in ((False, False), (False, True), (True, False)):
        fc = FeatureConfig(score_counters=sc)
        hub = RemoteHub(("127.0.0.1", 0), b"k", queue.Queue(), {"env": EnvConfig(features=fc), "worker": {}},
                        log=lambda *_: None)
        try:
            c = Client(hub._listener.address, authkey=b"k")
            hello = {"type": "hello", "protocol": PROTOCOL, "host": "h", "session": 1, "n_workers": 1}
            if ok:
                hello["score_counters_v1"] = True
            c.send(hello)
            msg = c.recv()
            if not sc and not ok:
                assert msg["type"] == "error" and "score_counters_v1" in msg["error"]
            else:
                assert msg["type"] == "config"
            c.close()
        finally:
            hub.close()


def test_native_feature_extractor_score_counters_parity():
    from ballrain.vecenv import NativeFeatureExtractor, native_available

    if not native_available():
        pytest.skip("native ballrain_vecenv library not available")
    f_on = FeatureConfig(**MAINLINE_BASE, score_counters=True)
    f_off = FeatureConfig(**MAINLINE_BASE, score_counters=False)
    nx_on = NativeFeatureExtractor(f_on, level=1)
    nx_off = NativeFeatureExtractor(f_off, level=1)
    try:
        assert nx_on.size == 349
        assert nx_off.size == 346
    finally:
        nx_on.close()
        nx_off.close()
