"""Tests for ballrain.gpusim: CUDA extension, f8/FastReach/pressure/RMS parity, L01 physics, and rollout API."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ballrain import protocol as P
from ballrain.dataset import OfflineReplay
from ballrain.features import FeatureConfig, FeatureExtractor, level_geometry, mind_normals
from ballrain.gpusim import (
    GPUSimConfig,
    GPUSimVecEnv,
    L01Scene,
    compute_obs_from_state,
    load_l01_scene,
)
from ballrain.gpusim._compiler import load_extension
from ballrain.gpusim.scene import _extract_geo_arrays, find_l01_record_dir
from ballrain.train.ppo import ActorCritic, normalize_tensor

REPO_ROOT = Path(__file__).resolve().parents[1]
R10_CKPT = REPO_ROOT / "models" / "L01-r10-u662949" / "L01-r10-u662949.pt"
R10_REFPATHS = REPO_ROOT / "models" / "L01-r10-u662949" / "refpaths"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for ballrain.gpusim")


@pytest.fixture(scope="module")
def l01_scene() -> L01Scene:
    rdir = find_l01_record_dir()
    if rdir is None:
        pytest.skip("L01 TAS record dataset not available")
    pdir = R10_REFPATHS if (R10_REFPATHS / "L01.npz").is_file() else (REPO_ROOT / "benchmarks" / "refpaths")
    return load_l01_scene(rdir, path_dir=pdir, device="cuda:0")


def _load_r10_model():
    ckpt = torch.load(R10_CKPT, map_location="cuda:0", weights_only=False)
    sd = ckpt["model"]
    args = ckpt.get("args", {})
    hidden = tuple(int(x) for x in str(args.get("hidden", "256,256")).split(","))
    actor_heads = "ball_type" if any(k.startswith("extra_heads.") for k in sd) else "single"
    model = ActorCritic(
        int(ckpt["n_obs"]),
        int(ckpt["n_act"]),
        hidden=hidden,
        act=str(args.get("act", "tanh")),
        actor_heads=actor_heads,
    ).to("cuda:0")
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, ckpt


def test_gpusim_build_and_scene_footprint(l01_scene: L01Scene):
    ext = load_extension()
    assert hasattr(ext, "step_physics")
    assert hasattr(ext, "compute_obs")
    assert hasattr(ext, "reset_done")
    assert hasattr(ext, "project_path")

    # Static scene buffers fit comfortably inside L2-friendly < 60 MB budget
    static_mb = l01_scene.static_bytes / (1024.0 * 1024.0)
    assert static_mb < 60.0, f"static GPU scene footprint too large: {static_mb:.2f} MB"
    for name, ten in l01_scene.tensors.items():
        if ten.dtype.is_floating_point and not name.startswith("fr_"):
            assert torch.isfinite(ten).all(), f"non-finite values in scene tensor {name}"
    assert int(l01_scene.scalars["n_pickups"]) == 15
    assert int(l01_scene.scalars["n_trafo"]) == 4
    assert int(l01_scene.scalars["path_n_pts"]) > 4000


def test_conformal_arrays_ingestion_and_raw_fallback():
    rdir = find_l01_record_dir()
    if rdir is None:
        pytest.skip("L01 TAS record dataset not available")
    rep = OfflineReplay(rdir, level=1)
    for _, _, tr in rep:
        pass
    geo = level_geometry(tr)

    # Verify fallback / live geo extraction works
    out_live = _extract_geo_arrays(tr, geo)
    assert out_live["tri_A"].dtype == np.float32
    assert out_live["tri_g_start"].dtype == np.int32
    assert len(out_live["tri_A"]) > 10000

    # Verify exact LevelGeometry.conformal_arrays(dtype=np.float32) schema consumption
    n_t = 4
    mock_ca = {
        "tris_A": geo.tris.A[:n_t].astype(np.float32),
        "tris_B": geo.tris.B[:n_t].astype(np.float32),
        "tris_C": geo.tris.C[:n_t].astype(np.float32),
        "tris_N": geo.tris.N[:n_t].astype(np.float32),
        "tris_owner": geo.tris.owner[:n_t].astype(np.int64),
        "tris_is_rail": np.zeros((n_t,), dtype=bool),
        "tris_grid_origin": np.array(geo.tris.grid.origin, dtype=np.float32),
        "tris_grid_cell": 2.0,
        "tris_grid_shape": np.array(geo.tris.grid.shape, dtype=np.int64),
        "tris_grid_start": geo.tris.grid._start64().copy(),
        "tris_grid_items": geo.tris.grid._items64().copy(),
        "rails_A": geo.rails.A[:n_t].astype(np.float32),
        "rails_B": geo.rails.B[:n_t].astype(np.float32),
        "rails_C": geo.rails.C[:n_t].astype(np.float32),
        "rails_owner": geo.rails.owner[:n_t].astype(np.int64),
        "rails_grid_origin": np.array(geo.rails.grid.origin, dtype=np.float32),
        "rails_grid_cell": float(geo.rails.grid.cell),
        "rails_grid_shape": np.array(geo.rails.grid.shape, dtype=np.int64),
        "rails_grid_start": geo.rails.grid._start64().copy(),
        "rails_grid_items": geo.rails.grid._items64().copy(),
        "edges_S0": geo.edges.S0[:n_t].astype(np.float32),
        "edges_S1": geo.edges.S1[:n_t].astype(np.float32),
        "edges_grid_origin": np.array(geo.edges.grid.origin, dtype=np.float32),
        "edges_grid_cell": float(geo.edges.grid.cell),
        "edges_grid_shape": np.array(geo.edges.grid.shape, dtype=np.int64),
        "edges_grid_start": geo.edges.grid._start64().copy(),
        "edges_grid_items": geo.edges.grid._items64().copy(),
        "conformal": True,
        "raw_tri_count": int(len(geo.tris)),
        "conformal_tri_count": n_t,
    }
    mock_geo = SimpleNamespace(conformal_arrays=lambda dtype=np.float32: mock_ca)
    out_conf = _extract_geo_arrays(tr, mock_geo)
    assert out_conf["conformal"] is True
    assert out_conf["conformal_tri_count"] == n_t
    assert out_conf["raw_tri_count"] == int(len(geo.tris))
    assert out_conf["tri_g_inv_cell"] == pytest.approx(0.5)
    assert len(out_conf["tri_A"]) == n_t


def test_f8_obs_parity_fastreach_pressure_and_rms(l01_scene: L01Scene):
    rdir = find_l01_record_dir()
    if rdir is None:
        pytest.skip("L01 TAS record dataset not available")
    ckpt = torch.load(R10_CKPT, map_location="cpu", weights_only=False)
    fc = dict(ckpt["env_config"]["features"])
    fc["path_dir"] = str(R10_REFPATHS)
    fc["pressure"] = False
    fc["camera"] = "world"
    valid_fields = {f.name for f in dataclasses.fields(FeatureConfig)}
    cfg330 = FeatureConfig(**{k: v for k, v in fc.items() if k in valid_fields})
    cfg349 = FeatureConfig(**{**{k: v for k, v in fc.items() if k in valid_fields}, "pressure": True})
    ext330 = FeatureExtractor(cfg330)
    ext349 = FeatureExtractor(cfg349)

    sampled = []
    last_tr = None
    for idx, o, tr in OfflineReplay(rdir, level=1):
        last_tr = tr
        if idx % 200 == 0 and o.ball is not None and o.ball["found"] and not tr.transforming and idx < 7000 and tr.sector == 1:
            ext330.reset_episode()
            vec, info = ext330.compute(tr)
            sampled.append((
                o.ball.copy(), o.mind.copy(), tr.sector, tr.lives, tr.points, float(tr.sr_ms or 0.0),
                mind_normals(tr, o.ball["pos"], o.mind), vec.copy(),
            ))

    B = len(sampled)
    assert B >= 20
    pos = torch.tensor(np.array([s[0]["pos"] for s in sampled]), dtype=torch.float32)
    vel = torch.tensor(np.array([s[0]["speed"] + s[0]["speed_change"] for s in sampled]), dtype=torch.float32)
    w = torch.tensor(np.array([s[0]["rot_speed"] + s[0]["rot_speed_change"] for s in sampled]), dtype=torch.float32)
    quat = torch.zeros((B, 4), dtype=torch.float32)
    quat[:, 3] = 1.0
    bt = torch.tensor([int(s[0]["type"]) for s in sampled], dtype=torch.int32)
    sec = torch.tensor([s[2] for s in sampled], dtype=torch.int32)
    lives = torch.tensor([s[3] for s in sampled], dtype=torch.int32)
    pts = torch.tensor([s[4] for s in sampled], dtype=torch.float32)
    sr = torch.tensor([s[5] for s in sampled], dtype=torch.float32)

    mc = torch.zeros((B,), dtype=torch.int32)
    mg = torch.zeros((B, 8), dtype=torch.float32)
    mn = torch.zeros((B, 8, 3), dtype=torch.float32)
    ms = torch.zeros((B, 8), dtype=torch.int32)
    mf = torch.zeros((B, 8), dtype=torch.int32)
    mp = torch.zeros((B, 8), dtype=torch.int32)
    for i, s in enumerate(sampled):
        m = s[1]
        if len(m):
            order = np.argsort(m["gap"], kind="stable")[:8]
            k = len(order)
            mc[i] = k
            mg[i, :k] = torch.from_numpy(m["gap"][order].astype(np.float32))
            mn[i, :k] = torch.from_numpy(s[6][order].astype(np.float32))
            for j, oj in enumerate(order):
                pid = int(m["partner"][oj])
                cid = last_tr.level.contact_id(pid)
                ms[i, j] = {1: 0, 2: 1, 3: 2}.get(cid, 3)
                mf[i, j] = (1 if last_tr.level.in_group(pid, 4) else 0) | (2 if not last_tr.level.is_fixed(pid) else 0)
                mp[i, j] = pid

    gpu = compute_obs_from_state(
        l01_scene, pos, vel, w, quat, bt, sec,
        lives=lives, points=pts, sr_ms=sr,
        mind_count=mc, mind_gap=mg, mind_norm=mn, mind_surf=ms, mind_flags=mf, mind_partner=mp,
    ).cpu().numpy()

    py = np.array([s[7] for s in sampled])
    exact_blocks = [
        "valid", "ball_type", "vel_cam", "vel_path", "speed",
        "geom_contact", "min_gap", "normal_cam", "partner_moving", "rel_vel_partner",
        "edge_mesh", "rail_dist", "heights", "height_hit",
        "path_progress", "path_remaining", "path_lateral", "path_tangent_cam",
        "waypoints", "lives", "points", "sr_s", "sector", "transforming",
        "depth_margin", "far_waypoints", "ref_speed", "reach", "rails_lr",
    ]
    for name in exact_blocks:
        sl330 = ext330._slices[name]
        sl349 = ext349._slices[name]
        diff = float(np.abs(gpu[:, sl349] - py[:, sl330]).max())
        assert diff < 1e-4, f"block {name} max diff {diff} exceeded 1e-4"

    # edge_fan: float32 barycentric eps=-1e-5 avoids ULP interior seams; >97% match < 1e-4
    ef_diff = np.abs(gpu[:, ext349._slices["edge_fan"]] - py[:, ext330._slices["edge_fan"]])
    assert float((ef_diff < 1e-4).mean()) > 0.97

    # Synthetic FRCP pressure block parity (cols 330..348)
    tr_p = last_tr
    p0 = tr_p.obs.ball["pos"]
    fric_dtype = tr_p.obs.fric.dtype
    frcp_dtype = np.dtype([("partner", "<i8"), ("pressure", "<f8")])
    # Construct 2 valid friction contacts (rail + floor) using exact scene owners
    rail_ck = int(l01_scene.tensors["rail_owner"][0].item())
    floor_owners = l01_scene.tensors["tri_owner"][l01_scene.tensors["tri_is_rail"] == 0]
    floor_ck = int(floor_owners[0].item())
    fric_arr = np.zeros(2, dtype=fric_dtype)
    fric_arr["partner"] = [floor_ck, rail_ck]
    fric_arr["lt_valid"] = [1, 1]
    fric_arr["lt_normal"] = [[0.0, 1.0, 0.0], [0.6, 0.8, 0.0]]
    fric_arr["lt_point"] = [p0 - np.array([0.0, 2.0, 0.0]), p0 - np.array([1.2, 1.6, 0.0])]
    frcp_arr = np.zeros(2, dtype=frcp_dtype)
    frcp_arr["partner"] = [floor_ck, rail_ck]
    frcp_arr["pressure"] = [38.0, 12.5]

    orig_obs = tr_p.obs
    tr_p.obs = dataclasses.replace(orig_obs, fric=fric_arr, frcp=frcp_arr)
    try:
        ext349.reset_episode()
        vec_p, info_p = ext349.compute(tr_p)
    finally:
        tr_p.obs = orig_obs

    gpu_p = compute_obs_from_state(
        l01_scene,
        torch.as_tensor(np.asarray(tr_p.obs.ball["pos"], dtype=np.float32)[None]),
        torch.as_tensor(np.asarray(tr_p.obs.ball["speed"] + tr_p.obs.ball["speed_change"], dtype=np.float32)[None]),
        torch.as_tensor(np.asarray(tr_p.obs.ball["rot_speed"] + tr_p.obs.ball["rot_speed_change"], dtype=np.float32)[None]),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32),
        torch.tensor([int(tr_p.obs.ball["type"])], dtype=torch.int32),
        torch.tensor([tr_p.sector], dtype=torch.int32),
        fric_count=torch.tensor([2], dtype=torch.int32),
        fric_press=torch.tensor([[38.0, 12.5, 0.0, 0.0]], dtype=torch.float32),
        fric_norm=torch.tensor([[[0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float32),
        fric_rail=torch.tensor([[0, 1, 0, 0]], dtype=torch.int32),
    ).cpu().numpy()[0]
    for pname in ("pressure", "pressure_agg"):
        sl = ext349._slices[pname]
        assert np.allclose(gpu_p[sl], vec_p[sl], atol=1e-5), f"{pname} mismatch: gpu={gpu_p[sl]} py={vec_p[sl]}"

    # GPU RMS normalization parity against train.ppo.normalize_tensor (including float64 cols 0:4)
    env = GPUSimVecEnv(GPUSimConfig(num_envs=16, max_ep_steps=100, fastreach=True, seed=7), scene=l01_scene)
    env.set_rms(ckpt["rms"])
    obs_gpu, info_rst = env.reset(use_rms=True)
    obs_ref = normalize_tensor(info_rst["raw"], ckpt["rms"])
    assert float((obs_gpu - obs_ref).abs().max().item()) < 1e-5


def test_physics_stability_mechanisms_dr_and_reset(l01_scene: L01Scene):
    # 1. Spawn equilibrium + forward roll + ball_type acceleration ordering
    cfg = GPUSimConfig(num_envs=3, max_ep_steps=500, trafo_freeze_steps=10, fastreach=True, seed=11)
    env = GPUSimVecEnv(cfg, scene=l01_scene)
    sp0 = l01_scene.spawn_pos[0].cpu()
    env.set_spawns(
        sp0.unsqueeze(0).repeat(3, 1),
        sector=torch.tensor([1, 1, 1], dtype=torch.int32),
        ball_type=torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    # Wait: spawn_idx is deterministic only when n_spawns=1; test bt=0..2 by setting state directly
    env.set_spawns(sp0.unsqueeze(0), sector=torch.tensor([1], dtype=torch.int32), ball_type=torch.tensor([0], dtype=torch.int32))
    env.reset()
    env.state["ball_type"].copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda:0"))

    # Idle drop (~1.6m from ResetPoints[0]) + settling check
    idle = torch.zeros((3,), dtype=torch.int64, device="cuda:0")
    for _ in range(60):
        obs, rew, term, trunc, info = env.step(idle)
    assert not term.any()
    assert float(env.state["vel"][:, 1].abs().max().item()) < 0.05
    assert int((env.state["supported"] == 1).sum().item()) == 3

    # Rail ride support check: place ball on top of a walkable rail triangle
    rail_mask = (l01_scene.tensors["tri_is_rail"] == 1) & (l01_scene.tensors["tri_N"][:, 1] >= 0.5)
    ri = int(rail_mask.nonzero(as_tuple=False)[0].item())
    rcenter = (l01_scene.tensors["tri_A"][ri] + l01_scene.tensors["tri_B"][ri] + l01_scene.tensors["tri_C"][ri]) / 3.0
    env.state["pos"][0].copy_(rcenter + l01_scene.tensors["tri_N"][ri] * 2.0)
    env.state["vel"][0].zero_()
    # Slope gravity roll check on env 1: place ball on a tilted walkable ramp (~25-45 deg)
    slope_mask = (l01_scene.tensors["tri_is_rail"] == 0) & (l01_scene.tensors["tri_N"][:, 1] >= 0.65) & (l01_scene.tensors["tri_N"][:, 1] <= 0.85)
    si = int(slope_mask.nonzero(as_tuple=False)[0].item())
    scenter = (l01_scene.tensors["tri_A"][si] + l01_scene.tensors["tri_B"][si] + l01_scene.tensors["tri_C"][si]) / 3.0
    env.state["pos"][1].copy_(scenter + l01_scene.tensors["tri_N"][si] * 2.0)
    env.state["vel"][1].zero_()
    obs, _, _, _, info_rs = env.step(idle)
    assert float(info_rs["raw"][0, 33]) == 1.0 or (int(env.state["mind_flags"][0, 0].item()) & 1) == 1
    for _ in range(15):
        env.step(idle)
    # Downhill velocity component aligns with ramp normal horizontal projection and avoids tunneling
    slope_v_dot_n = float((env.state["vel"][1, 0] * l01_scene.tensors["tri_N"][si, 0] + env.state["vel"][1, 2] * l01_scene.tensors["tri_N"][si, 2]).item())
    assert slope_v_dot_n > 0.2
    assert float(env.state["pos"][1, 1].item()) >= float(scenter[1].item()) - 1.5

    # Reset cleanly before forward roll acceleration test
    env.reset()
    env.state["ball_type"].copy_(torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda:0"))
    for _ in range(45):
        env.step(idle)

    # Push forward along +z (action=1) for 60 steps
    fwd_act = torch.ones((3,), dtype=torch.int64, device="cuda:0")
    for _ in range(60):
        obs, rew, term, trunc, info = env.step(fwd_act)
    vz = env.state["vel"][:, 2]
    assert float(vz.min().item()) > 1.0
    # Paper (high force/mass) > Wood > Stone initial accel/speed
    assert float(vz[1]) > float(vz[0]) > float(vz[2])

    # 2. P_Trafo_Stone trigger (10-step freeze + ball_type swap -> 2)
    trafo_xy = l01_scene.tensors["trafo_pos"][1]  # target=2 (Stone)
    env.state["ball_type"].fill_(0)
    env.state["trafo_cooldown"].zero_()
    env.state["trafo_timer"].zero_()
    env.state["pos"][0].copy_(trafo_xy + torch.tensor([0.0, 2.0, 0.0], device="cuda:0"))
    env.state["pos"][1].copy_(sp0.to("cuda:0"))
    env.state["pos"][2].copy_(sp0.to("cuda:0"))
    env.state["vel"].zero_()
    obs, _, _, _, info = env.step(fwd_act)
    assert int(env.state["trafo_timer"][0].item()) == 10
    assert float(info["raw"][0, 193]) == 1.0  # transforming == 1
    assert float(env.state["vel"][0].abs().max().item()) == 0.0
    for _ in range(10):
        env.step(fwd_act)
    assert int(env.state["trafo_timer"][0].item()) == 0
    assert int(env.state["ball_type"][0].item()) == 2  # swapped to Stone!

    # 3. P_Box & P_Modul_34 push impulse: Wood moves P_Box, Wood cannot move P_Modul_34 while Stone can
    b0 = l01_scene.tensors["init_box_pos"][0].clone()
    b6 = l01_scene.tensors["init_box_pos"][6].clone()  # P_Modul_34
    env.state["sector"].copy_(torch.tensor([int(l01_scene.tensors["init_box_sec"][0].item()), 2, 2], dtype=torch.int32, device="cuda:0"))
    env.state["ball_type"].copy_(torch.tensor([0, 0, 2], dtype=torch.int32, device="cuda:0"))
    env.state["pos"][0].copy_(b0 + torch.tensor([0.0, 0.0, -4.3], device="cuda:0"))
    env.state["pos"][1].copy_(b6 + torch.tensor([0.0, 0.0, -4.3], device="cuda:0"))
    env.state["pos"][2].copy_(b6 + torch.tensor([0.0, 0.0, -4.3], device="cuda:0"))
    env.state["vel"].zero_()
    env.state["vel"][:, 2] = 6.0
    for _ in range(15):
        env.step(fwd_act, auto_reset=False)
    box0_disp = float((env.state["box_pos"][0, 0] - b0).norm().item())
    m34_wood_disp = float((env.state["box_pos"][1, 6] - b6).norm().item())
    m34_stone_disp = float((env.state["box_pos"][2, 6] - b6).norm().item())
    assert box0_disp > 0.05
    assert m34_wood_disp < 1e-4
    assert m34_stone_disp > 0.01

    # 4. Pickup collection + Checkpoint + Death below void_y + in-place reset + unique ep_id
    env.reset()
    ep0_before = int(env.state["ep_id"][0].item())
    ep1_before = int(env.state["ep_id"][1].item())
    ep2_before = int(env.state["ep_id"][2].item())
    # Move env 0 onto first S1 pickup, env 1 onto CP1, env 2 into void below void_y
    pk_s1_idx = int((l01_scene.tensors["pickup_sec"] == 1).nonzero(as_tuple=False)[0].item())
    pk_pos = l01_scene.tensors["pickup_pos"][pk_s1_idx]
    cp1_pos = l01_scene.tensors["cp_pos"][0]
    env.state["pos"][0].copy_(pk_pos)
    env.state["pos"][1].copy_(cp1_pos)
    env.state["pos"][2].copy_(torch.tensor([0.0, -100.0, 0.0], device="cuda:0"))
    obs, rew, term, trunc, info = env.step(idle, auto_reset=True)
    assert not bool(term[0])
    assert int(env.state["pickup_mask"][0].item()) & (1 << pk_s1_idx) != 0
    assert int(env.state["checkpoints"][1].item()) == 1
    assert int(env.state["sector"][1].item()) == 2
    assert bool(term[2])
    # Env 2 reset in-place cleanly; ep_id incremented by B while env 0/1 kept theirs
    assert int(env.state["ep_id"][0].item()) == ep0_before
    assert int(env.state["ep_id"][1].item()) == ep1_before
    assert int(env.state["ep_id"][2].item()) == ep2_before + 3
    assert int(info["ep_id"][2].item()) == ep2_before
    assert float((env.state["pos"][2].cpu() - sp0).norm().item()) < 1e-4

    # 5. Physics Domain Randomization creates distinct dr_params and trajectory divergence
    env_dr = GPUSimVecEnv(
        GPUSimConfig(num_envs=8, max_ep_steps=100, dr_friction_std=0.15, dr_restitution_std=0.15, dr_damping_std=0.15, dr_keeper_jitter=5, seed=99),
        scene=l01_scene,
    )
    env_dr.reset()
    assert float(env_dr.state["dr_params"][:, 0].std().item()) > 1e-3
    act_dr = torch.ones((8,), dtype=torch.int64, device="cuda:0")
    for _ in range(40):
        env_dr.step(act_dr)
    assert float(env_dr.state["pos"][:, 2].std().item()) > 1e-4


def test_rollout_schema_and_r10_model_advances_cp1(l01_scene: L01Scene):
    if not R10_CKPT.is_file():
        pytest.skip("L01-r10-u662949 checkpoint not available")
    model, ckpt = _load_r10_model()

    # Check rollout tensor schema, CUDA residency, contiguity, trunc_values & sil_events
    B, T = 32, 8
    env_trunc = GPUSimVecEnv(GPUSimConfig(num_envs=B, max_ep_steps=5, fastreach=True, seed=5), scene=l01_scene)
    env_trunc.set_rms(ckpt["rms"])
    env_trunc.reset()
    out = env_trunc.rollout(model, T, greedy=False, temperature=1.0, use_cudagraph=True)
    expected_keys = {
        "obs", "raw", "actions", "logp", "values", "rewards",
        "terminated", "truncated", "trunc_values", "last_values", "chunk_lens", "sil_events",
    }
    assert set(out.keys()) == expected_keys
    assert out["obs"].shape == (B, T, 349) and out["obs"].is_cuda and out["obs"].is_contiguous()
    assert out["raw"].shape == (B, T, 349) and out["raw"].is_cuda and out["raw"].is_contiguous()
    assert out["actions"].shape == (B, T) and out["actions"].dtype == torch.int64
    assert out["logp"].shape == (B, T) and out["values"].shape == (B, T) and out["rewards"].shape == (B, T)
    assert out["terminated"].shape == (B, T) and out["terminated"].dtype == torch.bool
    assert out["truncated"].shape == (B, T) and out["truncated"].dtype == torch.bool
    assert out["trunc_values"].shape == (B, T)
    assert out["last_values"].shape == (B,) and out["chunk_lens"].shape == (B,)
    assert out["truncated"][:, 4].all()  # max_ep_steps=5 triggers at step index 4
    assert torch.all(out["trunc_values"][:, 4] != 0.0)
    sil = out["sil_events"]
    assert sil["ep_id"].shape == (B, T) and sil["ep_id"].dtype == torch.int64
    assert sil["sector"].shape == (B, T) and sil["sector"].dtype == torch.int32
    assert sil["is_finish"].shape == (B, T) and sil["is_finish"].dtype == torch.bool

    # Smoke test running exported L01-r10-u662949 model in GPUSimVecEnv (must pass CP1 -> S2+)
    env = GPUSimVecEnv(GPUSimConfig(num_envs=1024, max_ep_steps=9000, fastreach=True, seed=42), scene=l01_scene)
    env.set_rms(ckpt["rms"])
    env.reset()
    path_len = float(l01_scene.scalars["path_length"])
    max_s = 0.0
    max_sec = 1
    max_pts = 0.0
    for _ in range(16):  # 8,000 steps = 16,000 frames @ 264 Hz
        ro = env.rollout(model, 500, greedy=False, temperature=1.0, use_cudagraph=True)
        assert torch.isfinite(ro["obs"]).all() and torch.isfinite(ro["rewards"]).all()
        max_s = max(max_s, float(ro["raw"][:, :, 147].max().item()) * path_len, float(env.state["path_s"].max().item()))
        max_sec = max(max_sec, int(ro["sil_events"]["sector"].max().item()), int(env.state["sector"].max().item()))
        max_pts = max(max_pts, float(env.state["points"].max().item()))
    assert max_s > 800.0, f"expected r10 model to pass CP1 (~796.9m), got max_s={max_s:.2f}"
    assert max_sec >= 2, f"expected sector >= 2, got {max_sec}"
    assert max_pts > 1000.0
