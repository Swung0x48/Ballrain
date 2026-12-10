"""Offline unit tests for scripts/distill_prune.py (349-dim full-obs teacher -> 346-dim student distillation)."""
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from ballrain.features import CONTACT_FEATURE_VERSION, FeatureConfig, layout_size, layout_slices
from ballrain.train.grow import load_grown, prune_keep_indices
from ballrain.train.ppo import ActorCritic, RunningMeanStd, normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import distill_prune  # noqa: E402
import eval_m2  # noqa: E402


@pytest.mark.parametrize("lives,missed,clean", [(7, 0, True), (6, 0, False), (7, 1, False)])
def test_collect_worker_uses_seeded_ball_order_and_sector_rng(monkeypatch, tmp_path, lives, missed, clean):
    from types import SimpleNamespace
    import ballrain.env

    ck, _, _ = _make_teacher_ckpt()
    ck["env_config"]["start_record"] = "test-reference"
    checkpoint = tmp_path / "teacher.pt"
    torch.save(ck, checkpoint)
    import json
    meta = tmp_path / "episode.json"
    meta.write_text(json.dumps(dict(end_reason="LevelFinish", framelog_match=True,
                                   start_state={"frame": 0}, ball_order="retail:500001",
                                   lives=[], sr_ms=93000, hs=4735)))
    seen = []

    class Actor:
        def act(self, obs, *, temperature, gen):
            seen.append(gen.initial_seed())
            return 0, None, None

    class Env:
        def __init__(self, cfg):
            assert cfg.headless["ball_order"] == "retail:500001"
            assert cfg.seed == 500001
            assert not cfg.start_frame
            assert cfg.start_record == "test-reference"
            self.reward = SimpleNamespace(s=0)
            self.session = SimpleNamespace(tracker=SimpleNamespace(sector=1))
            self._ep_frames = 0
            self.finished_runs = [str(meta)]
            self.pickups = SimpleNamespace(missed=lambda sectors: missed)

        def reset(self):
            return np.zeros(349, dtype=np.float32), {}

        def step(self, action):
            self._ep_frames += 1
            self.session.tracker.sector = 2
            return (np.zeros(349, dtype=np.float32), 0, self._ep_frames == 2, False,
                    {"episode_end": "LevelFinish", "lives": lives})

        def close(self):
            pass

    monkeypatch.setattr(ballrain.env, "BallanceEnv", Env)
    monkeypatch.setattr(distill_prune, "build_teacher_from_ckpt", lambda *a: Actor())
    result = distill_prune._collect_worker(dict(
        teacher_ckpt=str(checkpoint), use_student=False, out_root=str(tmp_path),
        max_frames=100, headless={"ball_order": "retail"}, copy="test",
        jobs=[{"seed": 500001}], stall_s=12, temperature=0.45))
    assert seen == [1500001, 2500001]
    assert result["obs"].shape == (2, 349)
    assert result["episodes"][0]["clean"] is clean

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


def _make_teacher_ckpt(actor_heads: str = "ball_type", seed: int = 0):
    f_on = FeatureConfig(**MAINLINE_BASE, score_counters=True)
    n = layout_size(f_on)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic(n, 9, (64, 64), "relu", actor_heads=actor_heads)
    rms = RunningMeanStd(n)
    rms.update(rng.normal(0.0, 1.0, (256, n)))
    sl = layout_slices(f_on)
    # Give the teacher strong sensitivity to lives/points/sr_s and non-zero head bias.
    with torch.no_grad():
        for idx_col in (sl["lives"].start, sl["points"].start, sl["sr_s"].start):
            model.pi[0].weight[:, idx_col] = 0.75
            model.v[0].weight[:, idx_col] = -0.5
        model.pi[0].bias.uniform_(-0.2, 0.2)
        model.v[0].bias.uniform_(-0.2, 0.2)
        # Scale output heads to match a trained policy rather than near-uniform init noise.
        model.pi[-1].weight.mul_(25.0)
        for h in getattr(model, "extra_heads", ()):
            h.weight.mul_(25.0)
    ck = {
        "model": model.state_dict(),
        "opt": {},
        "rms": rms.state_dict(),
        "curriculum": {"frontier": 0, "outcomes": []},
        "counters": {"update": 100, "steps": 10000},
        "best": {"sr_ms_k0": None, "sr_ms_any": None},
        "args": {
            "hidden": "64,64",
            "activation": "relu",
            "actor_heads": actor_heads,
            "layer_norm": False,
            "action_repeat": 2,
            "world_actions": True,
        },
        "n_obs": n,
        "n_act": 9,
        "branch_assets": None,
        "env_config": {
            "level": 1,
            "action_repeat": 2,
            "world_actions": True,
            "reward": {},
            "features": asdict(f_on),
            "headless": {"socket": "shm", "ball_order": "retail"},
        },
    }
    return ck, model, f_on


def test_init_pruned_student_absorbs_ref_obs_mean():
    tck, teacher, f_on = _make_teacher_ckpt(actor_heads="ball_type", seed=1)
    sl = layout_slices(f_on)
    ref_mean = np.zeros(349, dtype=np.float64)
    # Real birth lives=0.7 far from rms.mean (~0), plus shifted points/sr_s.
    ref_mean[sl["lives"].start] = 0.7
    ref_mean[sl["points"].start] = 1.4
    ref_mean[sl["sr_s"].start] = 0.65

    student, s_rms, keep_idx, dropped = distill_prune.init_pruned_student(tck, ref_obs_mean=ref_mean)
    assert dropped == ["lives", "points", "sr_s"]
    assert len(keep_idx) == 346
    assert student.actor_heads == "ball_type"

    rng = np.random.default_rng(11)
    x_full = rng.normal(0.0, 1.0, (16, 349)).astype(np.float32)
    # Mark ball_type column so ball_type routing stays deterministic across full/pruned inputs.
    x_full[:, 1:4] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_full[:, [sl["lives"].start, sl["points"].start, sl["sr_s"].start]] = np.array([0.7, 1.4, 0.65], dtype=np.float32)
    x_pruned = x_full[:, keep_idx]

    with torch.no_grad():
        tl, tv = teacher(torch.as_tensor(normalize(x_full, tck["rms"])))
        sl_out, sv_out = student(torch.as_tensor(normalize(x_pruned, s_rms)))
    assert torch.allclose(tl, sl_out, atol=1e-5)
    assert torch.allclose(tv, sv_out, atol=1e-5)


def test_distill_epochs_recovers_proxy_teacher_dependency():
    tck, teacher, f_on = _make_teacher_ckpt(actor_heads="ball_type", seed=2)
    sl = layout_slices(f_on)
    rng = np.random.default_rng(22)
    obs = rng.normal(0.0, 1.0, (1024, 349)).astype(np.float32)
    obs[:, 1:4] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Correlate dropped score counters with path_progress (a kept column)
    # so the 346-dim student can recover the exact teacher policy from kept features.
    pp_col = sl["path_progress"].start
    obs[:, sl["lives"].start] = 0.7
    obs[:, sl["points"].start] = 1.5 * obs[:, pp_col]
    obs[:, sl["sr_s"].start] = 0.8 * obs[:, pp_col] + 0.3

    new_feat = distill_prune.target_features_without_score_counters(tck["env_config"]["features"])
    student, s_rms, keep_idx, _ = distill_prune.init_pruned_student(tck, new_feat, ref_obs_mean=obs.mean(axis=0, dtype=np.float64))

    # Measure pre-distill agreement & loss
    with torch.no_grad():
        tl, tv = teacher(torch.as_tensor(normalize(obs, tck["rms"])))
        sl0, sv0 = student(torch.as_tensor(normalize(obs[:, keep_idx], s_rms)))
        t_lp = torch.log_softmax(tl, dim=-1)
        s_lp0 = torch.log_softmax(sl0, dim=-1)
        kl0 = float((t_lp.exp() * (t_lp - s_lp0)).sum(dim=-1).mean())
        v_rmse0 = float(torch.sqrt(((sv0 - tv) ** 2).mean()))
        agree0 = float((tl.argmax(-1) == sl0.argmax(-1)).float().mean())

    metrics, opt_sd = distill_prune.distill_epochs(
        teacher,
        tck["rms"],
        student,
        s_rms,
        keep_idx,
        obs,
        device="cpu",
        epochs=45,
        batch_size=128,
        lr=2e-3,
        seed=0,
    )
    assert metrics["kl"] < min(0.05, kl0 * 0.25)
    assert metrics["argmax_agree"] > max(0.85, agree0 + 0.05)
    assert metrics["v_rmse"] < min(0.15, v_rmse0 * 0.5)

    out_ck = distill_prune.build_distilled_checkpoint(tck, student, opt_sd, s_rms, new_feat, {"rounds": [metrics]})
    assert out_ck["n_obs"] == 346
    assert out_ck["env_config"]["features"]["score_counters"] is False
    assert out_ck["args"]["no_score_counters"] is True

    # Compatibility with eval_m2.build_env_config and ballrain.train.grow.load_grown
    cfg = eval_m2.build_env_config(out_ck, out_root="unused", start_frame=0, max_frames=1000)
    assert cfg.features.score_counters is False
    assert layout_size(cfg.features) == 346

    m2 = ActorCritic(346, 9, (64, 64), "relu", actor_heads="ball_type")
    opt2 = torch.optim.AdamW([
        {"params": [p for p in m2.parameters() if p.ndim >= 2], "weight_decay": 1e-4},
        {"params": [p for p in m2.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=1e-4)
    rms2 = RunningMeanStd(346)
    grew = load_grown(m2, opt2, rms2, out_ck, 346, new_feat, load_opt=True)
    assert grew is False
