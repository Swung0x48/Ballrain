import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ballrain.train.ppo import ActorCritic, ppo_update, normalize  # noqa: E402


def test_normalize_matches_float64_and_preserves_input():
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 20.0, size=(256, 349)).astype(np.float32)
    x_orig = x.copy()
    rms = {
        "mean": rng.normal(0.0, 5.0, size=349).astype(np.float64),
        "var": rng.uniform(0.01, 50.0, size=349).astype(np.float64),
    }
    expected = np.clip((x - rms["mean"]) / np.sqrt(rms["var"] + 1e-8), -10.0, 10.0).astype(np.float32)
    got = normalize(x, rms, clip=10.0)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(x, x_orig)


def test_ppo_update_accepts_pre_staged_demo_tensors():
    torch.manual_seed(0)
    m = ActorCritic(16, 9, (32, 32), actor_heads="ball_type")
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    n = 64
    batch = {
        "obs": np.random.randn(n, 16).astype(np.float32),
        "actions": np.random.randint(0, 9, size=n, dtype=np.int64),
        "logp": np.full(n, -2.0, dtype=np.float32),
        "adv": np.random.randn(n).astype(np.float32),
        "ret": np.random.randn(n).astype(np.float32),
    }
    demo_obs = torch.randn(40, 16, dtype=torch.float32)
    demo_act = torch.randint(0, 9, (40,), dtype=torch.long)
    stats = ppo_update(
        m, opt, batch, epochs=2, minibatch=32, clip=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
        demo_obs=demo_obs, demo_act=demo_act, demo_coef=0.3, demo_batch=16,
    )
    assert "nonfinite" not in stats
    assert np.isfinite(stats["demo_ce"]) and np.isfinite(stats["demo_acc"])
