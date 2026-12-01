import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ballrain.train.ppo import ActorCritic, NumpyPolicy, RunningMeanStd, normalize, normalize_tensor, ppo_update  # noqa: E402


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


def test_single_ball_type_preserves_positive_sign_and_head_routing():
    torch.manual_seed(42)
    n_obs, n_act = 16, 9
    model = ActorCritic(n_obs, n_act, (32, 32), actor_heads="ball_type")
    # Make heads 0, 1, 2 distinctly recognizable
    with torch.no_grad():
        model.pi[-1].bias.fill_(0.0)
        model.pi[-1].weight.zero_()
        model.pi[-1].bias[0] = 10.0
        for idx, h in enumerate(model.extra_heads, start=1):
            h.weight.zero_()
            h.bias.fill_(0.0)
            h.bias[idx] = 10.0
    np_pol = NumpyPolicy(model)

    for expected_head, bt in ((1, (0.0, 1.0, 0.0)), (2, (0.0, 0.0, 1.0))):
        rms = RunningMeanStd(n_obs)
        batch = np.zeros((4000, n_obs), dtype=np.float32)
        batch[:, 0] = 1.0
        batch[:, 1:4] = bt
        batch[:, 4:] = np.random.default_rng(expected_head).normal(0.0, 2.0, size=(4000, n_obs - 4)).astype(np.float32)
        rms.update(batch)
        st = rms.state_dict()
        # Sanity check: float32 cast of mean rounds up to 1.0 at count >= 3356
        assert np.float32(st["mean"][1 + expected_head]) == np.float32(1.0)

        out_2d = normalize(batch[:4], st)
        out_1d = normalize(batch[0], st)
        out_t = normalize_tensor(torch.as_tensor(batch[:4], dtype=torch.float32), st)

        assert (out_2d[:, 1 + expected_head] > 0.0).all()
        assert out_1d[1 + expected_head] > 0.0
        assert bool((out_t[:, 1 + expected_head] > 0.0).all())
        np.testing.assert_allclose(out_t.numpy(), out_2d, rtol=1e-5, atol=1e-6)

        ctx_2d = ActorCritic.context(torch.as_tensor(out_2d))
        ctx_t = ActorCritic.context(out_t)
        assert (ctx_2d == expected_head).all()
        assert bool((ctx_t == expected_head).all())

        with torch.no_grad():
            logits_ac, _ = model(torch.as_tensor(out_2d))
        logits_np = np_pol.logits(out_1d)
        assert int(logits_ac[0].argmax()) == expected_head
        assert int(logits_np.argmax()) == expected_head

