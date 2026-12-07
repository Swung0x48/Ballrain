"""GPU-native L01 VecEnv with zero-copy rollout tensors, CUDAGraph policy inference, and SIL event tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ._compiler import load_extension
from .scene import L01Scene, load_l01_scene

N_OBS = 349
N_ACT = 9
N_BOX = 7
N_PROP = 19
MAX_MIND = 8
MAX_FRIC = 4


@dataclass
class GPUSimConfig:
    num_envs: int = 4096
    action_repeat: int = 2
    max_ep_steps: int = 10000
    trafo_freeze_steps: int = 300
    fastreach: bool = True
    seed: int = 0
    device: str = "cuda:0"

    # RewardConfig (r10 defaults)
    gamma: float = 0.99
    progress_weight: float = 0.1
    time_weight: float = 2.5
    finish_bonus: float = 10.0
    death_penalty: float = 5.0
    death_refund: float = 0.4
    pickup_weight: float = 0.5
    hold_unsupported: bool = True
    pickup_death_life: bool = True
    pending_followers_as_points: bool = True

    # ReferencePath projection (FeatureConfig defaults)
    path_back: float = 10.0
    path_ahead: float = 30.0
    path_margin: float = 20.0
    path_reacquire: float = 5.0

    # Domain randomization (0 = deterministic)
    dr_friction_std: float = 0.0
    dr_restitution_std: float = 0.0
    dr_damping_std: float = 0.0
    dr_keeper_jitter: int = 0


def _alloc_state(B: int, device: torch.device, seed: int) -> dict[str, Any]:
    seed_mix = ((int(seed) * 1442695040888963407 + 1) & 0xFFFFFFFFFFFFFFFF)
    with np.errstate(over="ignore"):
        rng_np = (np.arange(1, B + 1, dtype=np.uint64) * np.uint64(6364136223846793005)) ^ np.uint64(seed_mix)
    rng = torch.from_numpy(rng_np.view(np.int64)).to(device=device)
    return {
        "pos": torch.zeros((B, 3), dtype=torch.float32, device=device),
        "vel": torch.zeros((B, 3), dtype=torch.float32, device=device),
        "omega": torch.zeros((B, 3), dtype=torch.float32, device=device),
        "quat": torch.zeros((B, 4), dtype=torch.float32, device=device),
        "ball_type": torch.zeros((B,), dtype=torch.int32, device=device),
        "sector": torch.ones((B,), dtype=torch.int32, device=device),
        "checkpoints": torch.zeros((B,), dtype=torch.int32, device=device),
        "lives": torch.full((B,), 3, dtype=torch.int32, device=device),
        "points": torch.full((B,), 1000.0, dtype=torch.float32, device=device),
        "sr_ms": torch.zeros((B,), dtype=torch.float32, device=device),
        "frames_since_cp": torch.zeros((B,), dtype=torch.int32, device=device),
        "ep_steps": torch.zeros((B,), dtype=torch.int32, device=device),
        "ep_id": torch.arange(B, dtype=torch.int64, device=device),
        "trafo_timer": torch.zeros((B,), dtype=torch.int32, device=device),
        "trafo_target": torch.zeros((B,), dtype=torch.int32, device=device),
        "trafo_cooldown": torch.zeros((B,), dtype=torch.int32, device=device),
        "keeper_age": torch.zeros((B,), dtype=torch.int32, device=device),
        "air_streak": torch.zeros((B,), dtype=torch.int32, device=device),
        "pickup_mask": torch.zeros((B,), dtype=torch.int32, device=device),

        "path_s": torch.full((B,), -1.0, dtype=torch.float32, device=device),
        "path_dist": torch.zeros((B,), dtype=torch.float32, device=device),
        "path_tx": torch.zeros((B,), dtype=torch.float32, device=device),
        "path_tz": torch.ones((B,), dtype=torch.float32, device=device),
        "rew_s": torch.zeros((B,), dtype=torch.float32, device=device),
        "rew_held": torch.zeros((B,), dtype=torch.float32, device=device),
        "rew_sec_paid": torch.zeros((B,), dtype=torch.float32, device=device),
        "rew_sr": torch.zeros((B,), dtype=torch.float32, device=device),
        "rew_pts": torch.full((B,), 1000.0, dtype=torch.float32, device=device),
        "rew_lives": torch.full((B,), 3, dtype=torch.int32, device=device),
        "rew_cp": torch.zeros((B,), dtype=torch.int32, device=device),

        "dr_params": torch.tensor([1.0, 1.0, 1.0, 20.0], dtype=torch.float32, device=device).repeat(B, 1),
        "rng_state": rng,

        "box_pos": torch.zeros((B, N_BOX, 3), dtype=torch.float32, device=device),
        "box_vel": torch.zeros((B, N_BOX, 3), dtype=torch.float32, device=device),
        "prop_pos": torch.zeros((B, N_PROP, 3), dtype=torch.float32, device=device),
        "prop_vel": torch.zeros((B, N_PROP, 3), dtype=torch.float32, device=device),
        "balloon_pos": torch.zeros((B, 3), dtype=torch.float32, device=device),
        "balloon_vel": torch.zeros((B, 3), dtype=torch.float32, device=device),

        "mind_count": torch.zeros((B,), dtype=torch.int32, device=device),
        "mind_gap": torch.zeros((B, MAX_MIND), dtype=torch.float32, device=device),
        "mind_norm": torch.zeros((B, MAX_MIND, 3), dtype=torch.float32, device=device),
        "mind_surf": torch.zeros((B, MAX_MIND), dtype=torch.int32, device=device),
        "mind_flags": torch.zeros((B, MAX_MIND), dtype=torch.int32, device=device),
        "mind_partner": torch.zeros((B, MAX_MIND), dtype=torch.int32, device=device),
        "mind_partner_vel": torch.zeros((B, MAX_MIND, 3), dtype=torch.float32, device=device),

        "fric_count": torch.zeros((B,), dtype=torch.int32, device=device),
        "fric_press": torch.zeros((B, MAX_FRIC), dtype=torch.float32, device=device),
        "fric_norm": torch.zeros((B, MAX_FRIC, 3), dtype=torch.float32, device=device),
        "fric_rail": torch.zeros((B, MAX_FRIC), dtype=torch.int32, device=device),

        "supported": torch.zeros((B,), dtype=torch.uint8, device=device),
        "support_pt": torch.zeros((B, 3), dtype=torch.float32, device=device),
        "contact_pt": torch.zeros((B, 3), dtype=torch.float32, device=device),

        "step_reward": torch.zeros((B,), dtype=torch.float32, device=device),
        "step_term": torch.zeros((B,), dtype=torch.uint8, device=device),
        "step_trunc": torch.zeros((B,), dtype=torch.uint8, device=device),
        "step_finish": torch.zeros((B,), dtype=torch.uint8, device=device),

        "ray_hg_y": torch.zeros((B, 49), dtype=torch.float32, device=device),
        "ray_edge_fan": torch.zeros((B, 8), dtype=torch.float32, device=device),
        "ray_edge_mesh": torch.zeros((B,), dtype=torch.float32, device=device),
        "ray_rail_dist": torch.zeros((B,), dtype=torch.float32, device=device),
        "ray_rail_dir": torch.zeros((B, 2), dtype=torch.float32, device=device),
        "ray_rails_lr": torch.zeros((B, 12), dtype=torch.float32, device=device),

        "out_raw": torch.zeros((B, N_OBS), dtype=torch.float32, device=device),
        "out_obs": torch.zeros((B, N_OBS), dtype=torch.float32, device=device),

        "rms_mean": None,
        "rms_inv_std": None,
        "rms_mean4": None,
        "rms_inv_std4": None,
        "cam_override": None,
        "active_mask": None,
    }


class _CUDAGraphPolicyRunner:
    """Captures ActorCritic forward + sampling into a fixed-batch CUDAGraph for zero launch overhead."""

    def __init__(self, model, B: int, device: torch.device, greedy: bool = False, temperature: float = 1.0, bf16: bool = False):
        self.model = model
        self.B = B
        self.device = device
        self.greedy = greedy
        self.temperature = max(float(temperature), 1e-6)
        self.bf16 = bf16
        self._buf_obs = torch.empty((B, N_OBS), dtype=torch.float32, device=device)
        self._buf_act = torch.empty((B,), dtype=torch.int64, device=device)
        self._buf_lp = torch.empty((B,), dtype=torch.float32, device=device)
        self._buf_val = torch.empty((B,), dtype=torch.float32, device=device)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._param_ptrs = tuple(p.data_ptr() for p in model.parameters())
        self._capture()

    @torch.no_grad()
    def _body(self):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            logits, val = self.model(self._buf_obs)
        logits = logits.float()
        val = val.float()
        logp_all = torch.log_softmax(logits, dim=-1)
        if self.greedy:
            act = logits.argmax(dim=-1)
        else:
            # Gumbel-max trick is exact Categorical sampling and 100% CUDAGraph-capturable.
            u = torch.rand_like(logits).clamp_(1e-7, 1.0 - 1e-7)
            gumbel = -torch.log(-torch.log(u))
            act = (logits / self.temperature + gumbel).argmax(dim=-1)
        lp = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        self._buf_act.copy_(act)
        self._buf_lp.copy_(lp)
        self._buf_val.copy_(val)

    def _capture(self):
        self.model.eval()
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                self._body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            self._body()
        torch.cuda.current_stream(self.device).wait_stream(s)
        self._graph = g

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._buf_obs.copy_(obs)
        self._graph.replay()
        return self._buf_act, self._buf_lp, self._buf_val


class GPUSimVecEnv:
    """GPU-native vectorized L01 Ballance environment."""

    def __init__(
        self,
        config: GPUSimConfig | None = None,
        scene: L01Scene | None = None,
        *,
        record_dir: str | None = None,
        path_dir: str | None = None,
    ):
        self.cfg = config or GPUSimConfig()
        self.device = torch.device(self.cfg.device)
        self.B = int(self.cfg.num_envs)
        self.ext = load_extension()
        self.scene = scene if scene is not None else load_l01_scene(
            record_dir=record_dir, path_dir=path_dir, device=self.device
        )
        self._scene_dict = self.scene.to_c_dict()
        self.state = _alloc_state(self.B, self.device, self.cfg.seed)
        self.reset_mask = torch.zeros((self.B,), dtype=torch.uint8, device=self.device)

        self.spawn_pos = self.scene.spawn_pos
        self.spawn_vel = self.scene.spawn_vel
        self.spawn_sec = self.scene.spawn_sec
        self.spawn_bt = self.scene.spawn_bt

        self._rms_tensors: tuple | None = None
        self._policy_runners: dict[tuple, _CUDAGraphPolicyRunner] = {}
        self._rollout_bufs: dict[int, dict[str, torch.Tensor]] = {}
        self._reset_done(force_all=True)

    def _params_dict(self, use_rms: bool = False) -> dict:
        c = self.cfg
        return {
            "B": self.B,
            "action_repeat": int(c.action_repeat),
            "max_ep_steps": int(c.max_ep_steps),
            "trafo_freeze_steps": int(c.trafo_freeze_steps),
            "fastreach_enabled": 1 if c.fastreach else 0,
            "use_rms": 1 if use_rms else 0,
            "gamma": float(c.gamma),
            "progress_weight": float(c.progress_weight),
            "time_weight": float(c.time_weight),
            "finish_bonus": float(c.finish_bonus),
            "death_penalty": float(c.death_penalty),
            "death_refund": float(c.death_refund),
            "pickup_weight": float(c.pickup_weight),
            "path_back": float(c.path_back),
            "path_ahead": float(c.path_ahead),
            "path_margin": float(c.path_margin),
            "path_reacquire": float(c.path_reacquire),
            "hold_unsupported": 1 if c.hold_unsupported else 0,
            "pickup_death_life": 1 if c.pickup_death_life else 0,
            "pending_followers_as_points": 1 if c.pending_followers_as_points else 0,
            "dr_friction_std": float(c.dr_friction_std),
            "dr_restitution_std": float(c.dr_restitution_std),
            "dr_damping_std": float(c.dr_damping_std),
            "dr_keeper_jitter": int(c.dr_keeper_jitter),
            "n_spawns": int(self.spawn_pos.shape[0]),
        }

    def set_spawns(
        self,
        pos: torch.Tensor | np.ndarray,
        vel: torch.Tensor | np.ndarray | None = None,
        sector: torch.Tensor | np.ndarray | None = None,
        ball_type: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        p = torch.as_tensor(pos, dtype=torch.float32, device=self.device).reshape(-1, 3).contiguous()
        n = p.shape[0]
        v = (torch.zeros((n, 3), dtype=torch.float32, device=self.device) if vel is None
             else torch.as_tensor(vel, dtype=torch.float32, device=self.device).reshape(n, 3).contiguous())
        s = (torch.ones((n,), dtype=torch.int32, device=self.device) if sector is None
             else torch.as_tensor(sector, dtype=torch.int32, device=self.device).reshape(n).contiguous())
        bt = (torch.zeros((n,), dtype=torch.int32, device=self.device) if ball_type is None
              else torch.as_tensor(ball_type, dtype=torch.int32, device=self.device).reshape(n).contiguous())
        self.spawn_pos, self.spawn_vel, self.spawn_sec, self.spawn_bt = p, v, s, bt

    def set_rms(self, rms: dict | None) -> None:
        if rms is None:
            self._rms_tensors = None
            self.state["rms_mean"] = None
            self.state["rms_inv_std"] = None
            self.state["rms_mean4"] = None
            self.state["rms_inv_std4"] = None
            return
        m64 = np.asarray(rms["mean"], dtype=np.float64)
        is64 = 1.0 / np.sqrt(np.asarray(rms["var"], dtype=np.float64) + 1e-8)
        m32 = torch.as_tensor(m64.astype(np.float32), dtype=torch.float32, device=self.device).contiguous()
        is32 = torch.as_tensor(is64.astype(np.float32), dtype=torch.float32, device=self.device).contiguous()
        m4 = torch.as_tensor(m64[:4], dtype=torch.float64, device=self.device).contiguous()
        is4 = torch.as_tensor(is64[:4], dtype=torch.float64, device=self.device).contiguous()
        self._rms_tensors = (m32, is32, m4, is4)
        self.state["rms_mean"] = m32
        self.state["rms_inv_std"] = is32
        self.state["rms_mean4"] = m4
        self.state["rms_inv_std4"] = is4

    def _reset_done(self, force_all: bool = False, use_rms: bool = False) -> None:
        prm = self._params_dict(use_rms=use_rms)
        self.ext.reset_done(
            self._scene_dict, prm, self.state,
            self.spawn_pos, self.spawn_vel, self.spawn_sec, self.spawn_bt,
            1 if force_all else 0, self.reset_mask,
        )
        self.state["active_mask"] = None if force_all else self.reset_mask
        self.ext.compute_obs(self._scene_dict, prm, self.state)
        self.state["active_mask"] = None

    def reset(self, *, use_rms: bool | None = None) -> tuple[torch.Tensor, dict]:
        rms_on = (self._rms_tensors is not None) if use_rms is None else bool(use_rms)
        self._reset_done(force_all=True, use_rms=rms_on)
        return self.state["out_obs"].clone(), {
            "raw": self.state["out_raw"].clone(),
            "ep_id": self.state["ep_id"].clone(),
            "sector": self.state["sector"].clone(),
        }

    def step(
        self,
        actions: torch.Tensor,
        *,
        auto_reset: bool = True,
        use_rms: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Step physics + observations on GPU. Note: when auto_reset=True, any done env is reset in-place
        and its post-step (terminal) obs is preserved in info['terminal_obs'] if needed."""
        rms_on = (self._rms_tensors is not None) if use_rms is None else bool(use_rms)
        act = torch.as_tensor(actions, dtype=torch.int64, device=self.device).contiguous()
        prm = self._params_dict(use_rms=rms_on)

        self.ext.step_physics(self._scene_dict, prm, self.state, act)
        self.state["active_mask"] = None
        self.ext.compute_obs(self._scene_dict, prm, self.state)

        rew = self.state["step_reward"].clone()
        term = self.state["step_term"].bool()
        trunc = self.state["step_trunc"].bool()
        is_fin = self.state["step_finish"].bool()
        ep_id_pre = self.state["ep_id"].clone()
        sec_pre = self.state["sector"].clone()

        terminal_obs = self.state["out_obs"].clone()
        terminal_raw = self.state["out_raw"].clone()

        if auto_reset:
            self._reset_done(force_all=False, use_rms=rms_on)

        return self.state["out_obs"], rew, term, trunc, {
            "raw": self.state["out_raw"],
            "terminal_obs": terminal_obs,
            "terminal_raw": terminal_raw,
            "ep_id": ep_id_pre,
            "sector": sec_pre,
            "is_finish": is_fin,
        }

    def _get_runner(self, model, greedy: bool, temperature: float, bf16: bool) -> _CUDAGraphPolicyRunner:
        key = (id(model), greedy, round(float(temperature), 6), bf16)
        r = self._policy_runners.get(key)
        if r is None or r._param_ptrs != tuple(p.data_ptr() for p in model.parameters()):
            r = _CUDAGraphPolicyRunner(model, self.B, self.device, greedy=greedy, temperature=temperature, bf16=bf16)
            self._policy_runners[key] = r
        return r

    def _get_rollout_bufs(self, T: int) -> dict[str, torch.Tensor]:
        b = self._rollout_bufs.get(T)
        if b is None:
            B = self.B
            d = self.device
            b = {
                "obs": torch.empty((B, T, N_OBS), dtype=torch.float32, device=d),
                "raw": torch.empty((B, T, N_OBS), dtype=torch.float32, device=d),
                "actions": torch.empty((B, T), dtype=torch.int64, device=d),
                "logp": torch.empty((B, T), dtype=torch.float32, device=d),
                "values": torch.empty((B, T), dtype=torch.float32, device=d),
                "rewards": torch.empty((B, T), dtype=torch.float32, device=d),
                "terminated": torch.empty((B, T), dtype=torch.bool, device=d),
                "truncated": torch.empty((B, T), dtype=torch.bool, device=d),
                "trunc_values": torch.zeros((B, T), dtype=torch.float32, device=d),
                "last_values": torch.empty((B,), dtype=torch.float32, device=d),
                "chunk_lens": torch.full((B,), T, dtype=torch.int64, device=d),
                "ep_id": torch.empty((B, T), dtype=torch.int64, device=d),
                "sector": torch.empty((B, T), dtype=torch.int32, device=d),
                "is_finish": torch.empty((B, T), dtype=torch.bool, device=d),
            }
            self._rollout_bufs[T] = b
        return b

    @torch.no_grad()
    def rollout(
        self,
        model,
        T: int,
        *,
        rms: dict | None = None,
        greedy: bool = False,
        temperature: float = 1.0,
        use_cudagraph: bool = True,
        bf16_infer: bool = False,
        compute_trunc_values: bool = True,
    ) -> dict[str, Any]:
        """Collect T vectorized steps per env completely on GPU (B, T, ...), zero CPU round-trips."""
        if rms is not None:
            self.set_rms(rms)
        rms_on = self._rms_tensors is not None
        prm = self._params_dict(use_rms=rms_on)
        bufs = self._get_rollout_bufs(T)
        runner = self._get_runner(model, greedy=greedy, temperature=temperature, bf16=bf16_infer) if use_cudagraph else None

        obs_t = self.state["out_obs"]
        raw_t = self.state["out_raw"]

        for t in range(T):
            bufs["obs"][:, t].copy_(obs_t)
            bufs["raw"][:, t].copy_(raw_t)
            bufs["ep_id"][:, t].copy_(self.state["ep_id"])

            if runner is not None:
                act_t, lp_t, val_t = runner(obs_t)
            else:
                logits, val_t = model(obs_t)
                lp_all = torch.log_softmax(logits.float(), dim=-1)
                if greedy:
                    act_t = logits.argmax(dim=-1)
                else:
                    probs = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
                    act_t = torch.multinomial(probs, 1).squeeze(-1)
                lp_t = lp_all.gather(-1, act_t.unsqueeze(-1)).squeeze(-1)

            bufs["actions"][:, t].copy_(act_t)
            bufs["logp"][:, t].copy_(lp_t)
            bufs["values"][:, t].copy_(val_t)

            self.ext.step_physics(self._scene_dict, prm, self.state, act_t)
            self.state["active_mask"] = None
            self.ext.compute_obs(self._scene_dict, prm, self.state)

            bufs["rewards"][:, t].copy_(self.state["step_reward"])
            term_t = self.state["step_term"].bool()
            trunc_t = self.state["step_trunc"].bool()
            bufs["terminated"][:, t].copy_(term_t)
            bufs["truncated"][:, t].copy_(trunc_t)
            bufs["sector"][:, t].copy_(self.state["sector"])
            bufs["is_finish"][:, t].copy_(self.state["step_finish"].bool())

            if compute_trunc_values:
                # Zero-sync value bootstrap on terminal obs for truncated envs (masked on GPU)
                if runner is not None:
                    _, _, tval = runner(obs_t)
                else:
                    tval = model.v(obs_t).squeeze(-1).float()
                bufs["trunc_values"][:, t].copy_(torch.where(trunc_t, tval, 0.0))
            else:
                bufs["trunc_values"][:, t].zero_()

            # In-place reset for done envs + obs refresh ONLY on reset_mask
            self.ext.reset_done(
                self._scene_dict, prm, self.state,
                self.spawn_pos, self.spawn_vel, self.spawn_sec, self.spawn_bt,
                0, self.reset_mask,
            )
            self.state["active_mask"] = self.reset_mask
            self.ext.compute_obs(self._scene_dict, prm, self.state)
            self.state["active_mask"] = None

        # Bootstrap value at chunk end
        if runner is not None:
            _, _, last_v = runner(obs_t)
        else:
            last_v = model.v(obs_t).squeeze(-1).float()
        bufs["last_values"].copy_(last_v)

        return {
            "obs": bufs["obs"],
            "raw": bufs["raw"],
            "actions": bufs["actions"],
            "logp": bufs["logp"],
            "values": bufs["values"],
            "rewards": bufs["rewards"],
            "terminated": bufs["terminated"],
            "truncated": bufs["truncated"],
            "trunc_values": bufs["trunc_values"],
            "last_values": bufs["last_values"],
            "chunk_lens": bufs["chunk_lens"],
            "sil_events": {
                "ep_id": bufs["ep_id"],
                "sector": bufs["sector"],
                "is_finish": bufs["is_finish"],
            },
        }


@torch.no_grad()
def compute_obs_from_state(
    scene: L01Scene,
    pos: torch.Tensor,
    vel: torch.Tensor,
    omega_world: torch.Tensor,
    quat: torch.Tensor,
    ball_type: torch.Tensor,
    sector: torch.Tensor,
    *,
    lives: torch.Tensor | None = None,
    points: torch.Tensor | None = None,
    sr_ms: torch.Tensor | None = None,
    transforming: torch.Tensor | None = None,
    pickup_mask: torch.Tensor | None = None,
    mind_count: torch.Tensor | None = None,
    mind_gap: torch.Tensor | None = None,
    mind_norm: torch.Tensor | None = None,
    mind_surf: torch.Tensor | None = None,
    mind_flags: torch.Tensor | None = None,
    mind_partner: torch.Tensor | None = None,
    mind_partner_vel: torch.Tensor | None = None,
    fric_count: torch.Tensor | None = None,
    fric_press: torch.Tensor | None = None,
    fric_norm: torch.Tensor | None = None,
    fric_rail: torch.Tensor | None = None,
    box_pos: torch.Tensor | None = None,
    box_vel: torch.Tensor | None = None,
    prop_pos: torch.Tensor | None = None,
    prop_vel: torch.Tensor | None = None,
    cam_override: torch.Tensor | None = None,
    fastreach: bool = True,
) -> torch.Tensor:
    """Compute raw 349-dim f8 observations on GPU directly from arbitrary state tensors (parity helper)."""
    ext = load_extension()
    dev = scene.device
    B = int(pos.shape[0])
    st = _alloc_state(B, dev, seed=0)
    st["pos"].copy_(pos.to(dev, dtype=torch.float32))
    st["vel"].copy_(vel.to(dev, dtype=torch.float32))
    st["omega"].copy_(omega_world.to(dev, dtype=torch.float32))
    st["quat"].copy_(quat.to(dev, dtype=torch.float32))
    st["ball_type"].copy_(ball_type.to(dev, dtype=torch.int32))
    st["sector"].copy_(sector.to(dev, dtype=torch.int32))
    if lives is not None: st["lives"].copy_(lives.to(dev, dtype=torch.int32))
    if points is not None: st["points"].copy_(points.to(dev, dtype=torch.float32))
    if sr_ms is not None: st["sr_ms"].copy_(sr_ms.to(dev, dtype=torch.float32))
    if transforming is not None: st["trafo_timer"].copy_(transforming.to(dev, dtype=torch.int32))
    if pickup_mask is not None: st["pickup_mask"].copy_(pickup_mask.to(dev, dtype=torch.int32))

    # Populate boxes & props (default far away unless provided)
    st["box_pos"].fill_(1e6)
    st["prop_pos"].fill_(1e6)
    if box_pos is not None: st["box_pos"].copy_(box_pos.to(dev, dtype=torch.float32))
    if box_vel is not None: st["box_vel"].copy_(box_vel.to(dev, dtype=torch.float32))
    if prop_pos is not None: st["prop_pos"].copy_(prop_pos.to(dev, dtype=torch.float32))
    if prop_vel is not None: st["prop_vel"].copy_(prop_vel.to(dev, dtype=torch.float32))
    st["balloon_pos"].fill_(1e6)

    if mind_count is not None:
        mc_cpu = mind_count.detach().cpu().numpy().copy()
        mg_cpu = mind_gap.detach().cpu().numpy().copy()
        mn_cpu = mind_norm.detach().cpu().numpy().copy()
        ms_cpu = mind_surf.detach().cpu().numpy().copy() if mind_surf is not None else None
        mf_cpu = mind_flags.detach().cpu().numpy().copy() if mind_flags is not None else None
        mp_cpu = mind_partner.detach().cpu().numpy().copy() if mind_partner is not None else None
        mpv_cpu = mind_partner_vel.detach().cpu().numpy().copy() if mind_partner_vel is not None else None
        p_cpu = pos.detach().cpu().numpy()
        bt_cpu = ball_type.detach().cpu().numpy()
        sup_arr = np.zeros((B,), dtype=np.uint8)
        sup_pt = np.zeros((B, 3), dtype=np.float32)
        cpt = np.zeros((B, 3), dtype=np.float32)
        for i in range(B):
            r = 2.004 if int(bt_cpu[i]) == 1 else 2.0
            n = min(int(mc_cpu[i]), mg_cpu.shape[1])
            mc_cpu[i] = n
            if n > 0:
                if n > 1:
                    order = np.argsort(mg_cpu[i, :n], kind="stable")
                    mg_cpu[i, :n] = mg_cpu[i, order]
                    mn_cpu[i, :n] = mn_cpu[i, order]
                    if ms_cpu is not None: ms_cpu[i, :n] = ms_cpu[i, order]
                    if mf_cpu is not None: mf_cpu[i, :n] = mf_cpu[i, order]
                    if mp_cpu is not None: mp_cpu[i, :n] = mp_cpu[i, order]
                    if mpv_cpu is not None: mpv_cpu[i, :n] = mpv_cpu[i, order]
                rg = r + float(mg_cpu[i, 0])
                cpt[i] = p_cpu[i] - mn_cpu[i, 0] * rg
                for j in range(n):
                    if mn_cpu[i, j, 1] >= 0.5 and mg_cpu[i, j] <= 1.0:
                        sup_arr[i] = 1
                        sup_pt[i] = p_cpu[i] - mn_cpu[i, j] * (r + float(mg_cpu[i, j]))
                        break
            else:
                cpt[i] = [p_cpu[i, 0], p_cpu[i, 1] - r, p_cpu[i, 2]]
        st["mind_count"].copy_(torch.as_tensor(mc_cpu, device=dev, dtype=torch.int32))
        st["mind_gap"].copy_(torch.as_tensor(mg_cpu, device=dev, dtype=torch.float32))
        st["mind_norm"].copy_(torch.as_tensor(mn_cpu, device=dev, dtype=torch.float32))
        if ms_cpu is not None: st["mind_surf"].copy_(torch.as_tensor(ms_cpu, device=dev, dtype=torch.int32))
        if mf_cpu is not None: st["mind_flags"].copy_(torch.as_tensor(mf_cpu, device=dev, dtype=torch.int32))
        if mp_cpu is not None: st["mind_partner"].copy_(torch.as_tensor(mp_cpu, device=dev, dtype=torch.int32))
        if mpv_cpu is not None: st["mind_partner_vel"].copy_(torch.as_tensor(mpv_cpu, device=dev, dtype=torch.float32))
        st["supported"].copy_(torch.as_tensor(sup_arr, device=dev))
        st["support_pt"].copy_(torch.as_tensor(sup_pt, device=dev))
        st["contact_pt"].copy_(torch.as_tensor(cpt, device=dev))

    if fric_count is not None:
        st["fric_count"].copy_(fric_count.to(dev, dtype=torch.int32))
        st["fric_press"].copy_(fric_press.to(dev, dtype=torch.float32))
        st["fric_norm"].copy_(fric_norm.to(dev, dtype=torch.float32))
        st["fric_rail"].copy_(fric_rail.to(dev, dtype=torch.int32))
    if cam_override is not None:
        st["cam_override"] = cam_override.to(dev, dtype=torch.float32).contiguous()

    prm = {
        "B": B, "action_repeat": 2, "max_ep_steps": 10000, "trafo_freeze_steps": 300,
        "fastreach_enabled": 1 if fastreach else 0, "use_rms": 0,
        "gamma": 0.99, "progress_weight": 0.1, "time_weight": 2.5, "finish_bonus": 10.0,
        "death_penalty": 5.0, "death_refund": 0.4, "pickup_weight": 0.5,
        "path_back": 10.0, "path_ahead": 30.0, "path_margin": 20.0, "path_reacquire": 5.0,
        "hold_unsupported": 1, "pickup_death_life": 1, "pending_followers_as_points": 1,
        "dr_friction_std": 0.0, "dr_restitution_std": 0.0, "dr_damping_std": 0.0,
        "dr_keeper_jitter": 0, "n_spawns": 1,
    }
    sc_d = scene.to_c_dict()
    ext.project_path(sc_d, prm, st)
    ext.compute_obs(sc_d, prm, st)
    return st["out_raw"]
