"""Tests for actor health metrics, LayerNorm/activation variants, and Adam<->AdamW migration."""
import copy
import numpy as np
import pytest
import torch

from ballrain.train.grow import load_grown
from ballrain.train.ppo import ActorCritic, NumpyPolicy, RunningMeanStd, actor_health_metrics, ppo_update


@pytest.mark.parametrize("act", ["tanh", "relu", "silu", "leaky_relu"])
@pytest.mark.parametrize("layer_norm", [False, True])
@pytest.mark.parametrize("heads", ["single", "ball_type"])
def test_numpy_policy_and_health_parity(act: str, layer_norm: bool, heads: str):
    torch.manual_seed(7)
    m = ActorCritic(16, 9, (24, 24), act=act, actor_heads=heads, layer_norm=layer_norm).eval()
    np_pol = NumpyPolicy(m)
    x_np = np.random.default_rng(11).normal(size=(12, 16)).astype(np.float32)
    x_t = torch.from_numpy(x_np)
    with torch.no_grad():
        logits_t, v_t = m(x_t)
    for i in range(len(x_np)):
        np.testing.assert_allclose(np_pol.logits(x_np[i]), logits_t[i].numpy(), atol=1e-5, rtol=1e-5)
        assert abs(np_pol.value(x_np[i]) - float(v_t[i])) < 1e-5

    metrics = actor_health_metrics(m, x_t)
    assert metrics["actor_w_norm"] > 0.0
    assert metrics["actor_w_norm_l0"] > 0.0
    assert metrics["actor_w_norm_l1"] > 0.0
    assert metrics["actor_w_norm_out"] > 0.0
    assert metrics["logit_l2"] >= 0.0
    assert metrics["margin_med"] >= 0.0
    if act == "tanh":
        assert 0.0 <= metrics["sat99"] <= 1.0
        assert "dead_relu" not in metrics
    else:
        assert 0.0 <= metrics["dead_relu"] <= 1.0
        assert "sat99" not in metrics


def _make_adamw(model: ActorCritic, lr: float = 1e-3, wd: float = 0.01):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
                             lr=lr, eps=1e-5)


def test_adam_adamw_roundtrip_and_weight_decay_target():
    torch.manual_seed(3)
    m1 = ActorCritic(12, 9, (16, 16), act="relu", actor_heads="ball_type")
    opt1 = torch.optim.Adam(m1.parameters(), lr=1e-3, eps=1e-5)
    x = torch.randn(32, 12)
    logits, v = m1(x)
    (logits.sum() + v.sum()).backward()
    opt1.step()

    rms = RunningMeanStd(12)
    rms.update(x.numpy())
    ckpt = {
        "n_obs": 12,
        "n_act": 9,
        "model": copy.deepcopy(m1.state_dict()),
        "opt": copy.deepcopy(opt1.state_dict()),
        "rms": copy.deepcopy(rms.state_dict()),
        "env_config": {"features": None},
    }

    m2 = ActorCritic(12, 9, (16, 16), act="relu", actor_heads="ball_type")
    opt2 = _make_adamw(m2, lr=1e-3, wd=0.05)
    rms2 = RunningMeanStd(12)
    load_grown(m2, opt2, rms2, ckpt, 12, None, load_opt=True)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert p1 in opt1.state and p2 in opt2.state
        torch.testing.assert_close(opt2.state[p2]["exp_avg"], opt1.state[p1]["exp_avg"])
        torch.testing.assert_close(opt2.state[p2]["exp_avg_sq"], opt1.state[p1]["exp_avg_sq"])

    # Grow obs 12 -> 16 while migrating 1-group Adam -> 2-group AdamW
    m3 = ActorCritic(16, 9, (16, 16), act="relu", actor_heads="ball_type")
    opt3 = _make_adamw(m3, lr=1e-3, wd=0.05)
    rms3 = RunningMeanStd(16)
    assert load_grown(m3, opt3, rms3, ckpt, 16, None, load_opt=True)
    assert m3.pi[0].weight.shape == (16, 16)
    torch.testing.assert_close(opt3.state[m3.pi[0].weight]["exp_avg"][:, :12], opt1.state[m1.pi[0].weight]["exp_avg"])

    # Roundtrip 2-group AdamW -> 1-group Adam
    ckpt2 = {
        "n_obs": 12,
        "n_act": 9,
        "model": copy.deepcopy(m2.state_dict()),
        "opt": copy.deepcopy(opt2.state_dict()),
        "rms": copy.deepcopy(rms2.state_dict()),
        "env_config": {"features": None},
    }
    m4 = ActorCritic(12, 9, (16, 16), act="relu", actor_heads="ball_type")
    opt4 = torch.optim.Adam(m4.parameters(), lr=1e-3, eps=1e-5)
    rms4 = RunningMeanStd(12)
    load_grown(m4, opt4, rms4, ckpt2, 12, None, load_opt=True)
    for p2, p4 in zip(m2.parameters(), m4.parameters()):
        torch.testing.assert_close(opt4.state[p4]["exp_avg"], opt2.state[p2]["exp_avg"])

    # Zero-gradient step on fresh AdamW decays weights (ndim >= 2) but never biases (ndim < 2)
    m5 = ActorCritic(12, 9, (16, 16), act="relu", actor_heads="ball_type")
    opt5 = _make_adamw(m5, lr=1e-2, wd=0.1)
    w_before = m5.pi[0].weight.detach().clone()
    b_before = m5.pi[0].bias.detach().clone()
    opt5.zero_grad(set_to_none=True)
    sum(0.0 * p.sum() for p in m5.parameters()).backward()
    opt5.step()
    assert m5.pi[0].weight.detach().norm().item() < w_before.norm().item()
    torch.testing.assert_close(m5.pi[0].bias.detach(), b_before)


def test_ppo_update_cpu_with_adamw():
    torch.manual_seed(5)
    m = ActorCritic(10, 9, (16, 16), act="silu", actor_heads="ball_type", layer_norm=True)
    opt = _make_adamw(m, lr=1e-4, wd=0.01)
    obs = torch.randn(64, 10)
    with torch.no_grad():
        logits, vals = m(obs)
        act = logits.argmax(dim=-1)
        old_lp = torch.log_softmax(logits, -1).gather(-1, act[:, None]).squeeze(-1)
    batch = {
        "obs": obs.numpy(),
        "actions": act.numpy(),
        "logp": old_lp.numpy(),
        "adv": torch.randn(64).numpy(),
        "ret": (vals + 0.1).numpy(),
    }
    stats = ppo_update(m, opt, batch, epochs=2, minibatch=32, clip=0.2, vf_coef=0.5, ent_coef=0.0,
                       max_grad_norm=0.5, device="cpu", gen=torch.Generator().manual_seed(9))
    assert "nonfinite" not in stats
    assert np.isfinite(stats["pg_loss"])
    assert np.isfinite(stats["v_loss"])
