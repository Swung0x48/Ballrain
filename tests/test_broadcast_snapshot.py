"""Regression tests for immutable CPU weight / RMS / curriculum broadcast snapshots."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ballrain.curriculum import CurriculumConfig  # noqa: E402
from ballrain.train.ppo import ActorCritic, RunningMeanStd  # noqa: E402
from scripts.train_m2 import build_broadcast_msg, gated_curriculum  # noqa: E402


def _make_curriculum():
    starts = SimpleNamespace(valid=np.arange(100, 1000, 10, dtype=np.int64))
    cfg = CurriculumConfig(step=50, band=100, min_episodes=10, weighted=0.5, seed=7)
    cu = gated_curriculum(starts, cfg, finish_gate=0.5)
    cu.set_bin_fail({0: 0.4, 1: 0.8})
    cu.update_gated(int(cu.frontier), True, False)
    return cu


def test_broadcast_snapshot_is_immutable_across_cpu_opt_step():
    torch.manual_seed(0)
    model = ActorCritic(12, 9, (16, 16), actor_heads="ball_type")
    opt = torch.optim.Adam(model.parameters(), lr=1e-1)
    rms = RunningMeanStd(12)
    rng = np.random.default_rng(1)
    rms.update(rng.normal(size=(32, 12)).astype(np.float32))
    cu = _make_curriculum()

    msg = build_broadcast_msg(version=42, rms=rms, cu=cu, model=model)
    assert msg["version"] == 42

    # Snapshot copies must not alias live CPU parameter storage.
    live_sd = model.state_dict()
    for k, arr in msg["model"].items():
        assert isinstance(arr, np.ndarray)
        assert arr.flags.owndata
        assert arr.base is None
        assert not np.shares_memory(arr, live_sd[k].detach().numpy())

    ref_model = {k: v.copy() for k, v in msg["model"].items()}
    ref_rms = {"mean": msg["rms"]["mean"].copy(), "var": msg["rms"]["var"].copy(), "count": msg["rms"]["count"]}
    ref_cu_frontier = msg["curriculum"]["frontier"]
    ref_cu_outcomes = list(msg["curriculum"]["outcomes"])
    ref_cu_finishes = list(msg["curriculum"]["finishes"])
    ref_cu_bin_fail = dict(msg["curriculum"]["bin_fail"])

    # Simulate delayed QueueFeederThread / RemoteHub._sender while learner steps on CPU.
    x = torch.randn(16, 12)
    logits, v = model(x)
    loss = logits.pow(2).mean() + v.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(5.0)

    rms.update(rng.normal(loc=50.0, scale=10.0, size=(64, 12)).astype(np.float32))
    cu.set_bin_fail({0: 0.0, 1: 0.0, 2: 1.0})
    cu.outcomes.append(False)
    cu.finishes.append(True)
    cu.frontier = int(cu.valid[0])

    # Every field of the previously built broadcast message must remain unchanged.
    for k, expected in ref_model.items():
        np.testing.assert_array_equal(msg["model"][k], expected)
        assert not np.array_equal(msg["model"][k], model.state_dict()[k].detach().numpy())
    np.testing.assert_array_equal(msg["rms"]["mean"], ref_rms["mean"])
    np.testing.assert_array_equal(msg["rms"]["var"], ref_rms["var"])
    assert msg["rms"]["count"] == ref_rms["count"]
    assert msg["curriculum"]["frontier"] == ref_cu_frontier
    assert msg["curriculum"]["outcomes"] == ref_cu_outcomes
    assert msg["curriculum"]["finishes"] == ref_cu_finishes
    assert msg["curriculum"]["bin_fail"] == ref_cu_bin_fail


def test_broadcast_snapshot_without_model():
    rms = RunningMeanStd(4)
    cu = _make_curriculum()
    msg = build_broadcast_msg(version=3, rms=rms, cu=cu, model=None)
    assert msg["version"] == 3
    assert "model" not in msg
    assert not np.shares_memory(msg["rms"]["mean"], rms.mean)
    assert not np.shares_memory(msg["rms"]["var"], rms.var)


def test_train_m2_broadcast_uses_immutable_snapshot_helper():
    src = (ROOT / "scripts" / "train_m2.py").read_text(encoding="utf-8")
    assert "msg = build_broadcast_msg(counters[\"update\"], rms, cu, model if with_model else None)" in src
    assert "v.detach().cpu().numpy().copy()" in src
