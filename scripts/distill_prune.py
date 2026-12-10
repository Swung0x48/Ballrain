"""Cross-dimension policy distillation (full 349-dim real-obs teacher -> 346-dim --no-score-counters student).

Why:
  Direct zero-finetune column pruning freezes dropped normalized inputs (lives, points, sr_s) at 0
  (their training-RMS mean), shifting clean real-birth policies (where lives=0.7 is constant and sr_s
  sweeps 0..~0.93). This script keeps the environment computing full 349-dim observations so the intact
  teacher labels real states across clean births, while a 346-dim student (initialized via bias
  absorption onto the real-birth mean and refined via DAgger rounds) learns to match the teacher's
  action distribution and value head without reading lives, points, or sr_s.

Usage:
  runtime\\venv-cuda\\Scripts\\python.exe scripts/distill_prune.py \\
      --teacher runtime/frozen-ckpts/play57e-512relu-u38500-incumbent.pt \\
      --out runtime/watch/codex-c10/play57e-346-distilled.pt \\
      --rounds 3 --episodes-per-round 60 --workers 12 --epochs 12 --device cuda:0
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from ballrain.features import FeatureConfig, layout_size  # noqa: E402
from ballrain.train.grow import prune_keep_indices, prune_model_state, prune_rms_state  # noqa: E402
from ballrain.train.ppo import ActorCritic, normalize, normalize_tensor, rms_stats_tensors  # noqa: E402


def build_teacher_from_ckpt(ck: dict, device: str | torch.device = "cpu") -> ActorCritic:
    ta = ck["args"]
    hidden = tuple(int(x) for x in str(ta["hidden"]).split(","))
    model = ActorCritic(
        int(ck["n_obs"]),
        int(ck["n_act"]),
        hidden,
        ta["activation"],
        ta.get("actor_heads", "single"),
        layer_norm=bool(ta.get("layer_norm", False)),
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def target_features_without_score_counters(teacher_features: dict) -> dict:
    from dataclasses import fields

    known = {f.name for f in fields(FeatureConfig)}
    d = {k: v for k, v in teacher_features.items() if k in known}
    d["score_counters"] = False
    return asdict(FeatureConfig(**d))


def init_pruned_student(
    teacher_ck: dict,
    new_features: dict | None = None,
    ref_obs_mean: np.ndarray | None = None,
    *,
    clip: float = 10.0,
) -> tuple[ActorCritic, dict, np.ndarray, list[str]]:
    """Create a pruned student initialized from `teacher_ck`, absorbing `ref_obs_mean[drop_idx]` into biases."""
    t_features = dict((teacher_ck.get("env_config") or {}).get("features") or {})
    if new_features is None:
        new_features = target_features_without_score_counters(t_features)
    n_old = int(teacher_ck["n_obs"])
    from dataclasses import fields

    known = {f.name for f in fields(FeatureConfig)}
    n_new = layout_size(FeatureConfig(**{k: v for k, v in new_features.items() if k in known}))
    keep_idx, dropped = prune_keep_indices(t_features, new_features, n_old, n_new)

    sd = prune_model_state(teacher_ck["model"], n_old, keep_idx)
    t_rms = teacher_ck["rms"]
    s_rms = prune_rms_state(t_rms, keep_idx)

    if ref_obs_mean is not None:
        drop_mask = np.ones(n_old, dtype=bool)
        drop_mask[keep_idx] = False
        drop_idx = np.flatnonzero(drop_mask)
        if drop_idx.size > 0:
            t_mean = np.asarray(t_rms["mean"], dtype=np.float64)[drop_idx]
            t_var = np.asarray(t_rms["var"], dtype=np.float64)[drop_idx]
            ref = np.asarray(ref_obs_mean, dtype=np.float64)[drop_idx]
            z_drop = np.clip((ref - t_mean) / np.sqrt(t_var + 1e-8), -clip, clip).astype(np.float32)
            t_sd = teacher_ck["model"]
            drop_idx_t = torch.as_tensor(drop_idx, dtype=torch.long)
            for w_key, b_key in (("pi.0.weight", "pi.0.bias"), ("v.0.weight", "v.0.bias")):
                if w_key in t_sd and b_key in sd:
                    w_full = t_sd[w_key].detach().cpu()
                    z_t = torch.as_tensor(z_drop, dtype=w_full.dtype, device=w_full.device)
                    shift = w_full.index_select(1, drop_idx_t) @ z_t
                    sd[b_key] = (sd[b_key].detach().cpu() + shift).clone()

    ta = teacher_ck["args"]
    hidden = tuple(int(x) for x in str(ta["hidden"]).split(","))
    student = ActorCritic(
        n_new,
        int(teacher_ck["n_act"]),
        hidden,
        ta["activation"],
        ta.get("actor_heads", "single"),
        layer_norm=bool(ta.get("layer_norm", False)),
    )
    student.load_state_dict(sd)
    return student, s_rms, keep_idx, dropped


def _collect_worker(spec: dict) -> dict:
    import eval_m2
    from ballrain import instances
    from ballrain.env import BallanceEnv

    instances.LAUNCH_RECIPE = instances.launch_direct
    torch.set_num_threads(1)

    tck = torch.load(spec["teacher_ckpt"], map_location="cpu", weights_only=False)
    use_student = bool(spec["use_student"])
    if use_student:
        sck = torch.load(spec["student_ckpt"], map_location="cpu", weights_only=False)
        actor = build_teacher_from_ckpt(sck, "cpu")
        rms = sck["rms"]
        keep_idx = np.asarray(spec["keep_idx"], dtype=np.int64)
    else:
        actor = build_teacher_from_ckpt(tck, "cpu")
        rms = tck["rms"]
        keep_idx = None

    obs_chunks: list[np.ndarray] = []
    episodes: list[dict] = []
    for job in spec["jobs"]:
        cfg = eval_m2.build_env_config(
            tck,
            spec["out_root"],
            start_frame=0,
            max_frames=spec["max_frames"],
            backend="headless",
            headless=dict(spec["headless"], ball_order=f'retail:{int(job["seed"])}'),
        )
        cfg.per_life = False
        cfg.trace = False
        # Keep the reference's spawn camera while starting at level load.
        cfg.start_record = tck["env_config"].get("start_record")
        cfg.start_frame = 0
        cfg.copy = spec["copy"]
        cfg.seed = int(job["seed"])

        env = BallanceEnv(cfg)
        gens = {s: torch.Generator().manual_seed(int(job["seed"]) + 1000000 * s)
                for s in (1, 2, 3, 4)}
        stall_frames = int(1000 * spec["stall_s"] / cfg.delta_ms)
        ep_obs: list[np.ndarray] = []
        end = None
        lives_end, missed = 0, 0
        t0 = time.time()
        try:
            obs, info = env.reset()
            mark_s, mark_f = env.reward.s, 0
            while True:
                ep_obs.append(np.asarray(obs, dtype=np.float32))
                x_in = obs[keep_idx] if keep_idx is not None else obs
                sector = int(env.session.tracker.sector or 1)
                act, _, _ = actor.act(normalize(x_in, rms), temperature=spec["temperature"], gen=gens[sector])
                obs, _, term, trunc, info = env.step(int(act))
                s = env.reward.s
                if s is not None and (mark_s is None or s > mark_s + 5.0):
                    mark_s, mark_f = s, env._ep_frames
                if term or trunc:
                    end = info.get("episode_end")
                    lives_end = int(info.get("lives") or 0)
                    missed = env.pickups.missed([1, 2, 3, 4])
                    break
                if env._ep_frames - mark_f >= stall_frames:
                    end = "stall"
                    break
        except Exception as exc:  # noqa: BLE001
            end = f"error:{type(exc).__name__}:{exc}"
        finally:
            env.close()

        meta_p = Path(env.finished_runs[0]) if env.finished_runs else None
        m = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p and meta_p.is_file() else {}
        ep_end = m.get("end_reason") or end
        lives_list = m.get("lives") or []
        deaths = sum(1 for lv in lives_list if lv.get("end_reason") == "BallOff")
        clean = (ep_end == "LevelFinish" and not m.get("invalid") and m.get("framelog_match")
                 and (m.get("start_state") or {}).get("frame") == 0
                 and m.get("ball_order") == f'retail:{int(job["seed"])}'
                 and deaths == 0 and missed == 0
                 and lives_end == 7)
        if ep_obs and not (isinstance(end, str) and end.startswith("error:")):
            arr = np.asarray(ep_obs, dtype=np.float32)
            obs_chunks.append(arr)
        episodes.append({
            "seed": int(job["seed"]),
            "end_reason": ep_end,
            "clean": bool(clean),
            "sr_ms": m.get("sr_ms"),
            "hs": m.get("hs"),
            "steps": len(ep_obs),
            "wall_s": round(time.time() - t0, 1),
        })
    obs_all = np.concatenate(obs_chunks, axis=0) if obs_chunks else np.empty((0, int(tck["n_obs"])), dtype=np.float32)
    return {"obs": obs_all, "episodes": episodes}


def collect_rollouts(
    teacher_ckpt: Path,
    student_ckpt: Path | None,
    keep_idx: np.ndarray,
    *,
    seeds: list[int],
    temperature: float,
    workers: int,
    headless_cfg: dict,
    out_root: Path,
    max_frames: int,
    stall_s: float,
) -> tuple[np.ndarray, list[dict]]:
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [{"seed": int(s)} for s in seeds]
    specs = []
    n_w = min(max(1, int(workers)), len(jobs))
    for i in range(n_w):
        part = jobs[i::n_w]
        if not part:
            continue
        specs.append({
            "teacher_ckpt": str(teacher_ckpt),
            "student_ckpt": str(student_ckpt) if student_ckpt is not None else "",
            "use_student": student_ckpt is not None,
            "keep_idx": keep_idx.tolist(),
            "copy": f"hl-distill-{i:02d}",
            "out_root": str(out_root),
            "max_frames": int(max_frames),
            "stall_s": float(stall_s),
            "temperature": float(temperature),
            "headless": headless_cfg,
            "jobs": part,
        })
    with mp.get_context("spawn").Pool(len(specs)) as pool:
        results = pool.map(_collect_worker, specs)
    obs = np.concatenate([r["obs"] for r in results if len(r["obs"]) > 0], axis=0)
    episodes = [ep for r in results for ep in r["episodes"]]
    episodes.sort(key=lambda e: e["seed"])
    return obs, episodes


def distill_epochs(
    teacher: ActorCritic,
    teacher_rms: dict,
    student: ActorCritic,
    student_rms: dict,
    keep_idx: np.ndarray,
    obs_full: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    epochs: int = 12,
    batch_size: int = 4096,
    lr: float = 3e-4,
    lr_min: float = 3e-5,
    value_coef: float = 0.5,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> tuple[dict, dict]:
    """Train `student` (kept cols) to match full-obs `teacher` action log-probs and values."""
    dev = torch.device(device)
    teacher = teacher.to(dev)
    teacher.eval()
    student = student.to(dev)
    keep_t = torch.as_tensor(keep_idx, dtype=torch.long)

    n = int(obs_full.shape[0])
    if n == 0:
        raise ValueError("obs_full must contain at least one observation")

    obs_t_all = torch.as_tensor(obs_full, dtype=torch.float32)
    t_rms_stats = rms_stats_tensors(teacher_rms, dev)
    s_rms_stats = rms_stats_tensors(student_rms, dev)

    # Precompute frozen teacher targets once per dataset (keeps epochs fast and memory low).
    t_logp_chunks, t_val_chunks = [], []
    with torch.no_grad():
        for i0 in range(0, n, batch_size):
            xb = obs_t_all[i0:i0 + batch_size].to(dev)
            xt = normalize_tensor(xb, teacher_rms, stats=t_rms_stats)
            tl, tv = teacher(xt)
            t_logp_chunks.append(F.log_softmax(tl, dim=-1).cpu())
            t_val_chunks.append(tv.cpu())
    t_logp_all = torch.cat(t_logp_chunks, dim=0)
    t_val_all = torch.cat(t_val_chunks, dim=0)
    obs_s_all = obs_t_all.index_select(1, keep_t).contiguous()

    decay = [p for p in student.parameters() if p.ndim >= 2]
    nodecay = [p for p in student.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr,
        eps=1e-5,
    )
    steps_per_epoch = max(1, (n + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr_min)

    gen = torch.Generator().manual_seed(seed)
    student.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i0 in range(0, n, batch_size):
            idx = perm[i0:i0 + batch_size]
            xs = normalize_tensor(obs_s_all[idx].to(dev), student_rms, stats=s_rms_stats)
            tl = t_logp_all[idx].to(dev)
            tv = t_val_all[idx].to(dev)
            sl, sv = student(xs)
            s_logp = F.log_softmax(sl, dim=-1)
            kl = (tl.exp() * (tl - s_logp)).sum(dim=-1).mean()
            vloss = F.mse_loss(sv, tv)
            loss = kl + value_coef * vloss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

    student.eval()
    kl_sum, vsq_sum, agree_sum, tv_sum = 0.0, 0.0, 0, 0.0
    with torch.no_grad():
        for i0 in range(0, n, batch_size):
            xs = normalize_tensor(obs_s_all[i0:i0 + batch_size].to(dev), student_rms, stats=s_rms_stats)
            tl = t_logp_all[i0:i0 + batch_size].to(dev)
            tv = t_val_all[i0:i0 + batch_size].to(dev)
            sl, sv = student(xs)
            s_logp = F.log_softmax(sl, dim=-1)
            pt = tl.exp()
            ps = s_logp.exp()
            kl_sum += float((pt * (tl - s_logp)).sum(dim=-1).sum())
            vsq_sum += float(((sv - tv) ** 2).sum())
            agree_sum += int((sl.argmax(dim=-1) == tl.argmax(dim=-1)).sum())
            tv_sum += float((0.5 * (pt - ps).abs().sum(dim=-1)).sum())

    metrics = {
        "n_states": n,
        "kl": kl_sum / n,
        "v_rmse": float(np.sqrt(vsq_sum / n)),
        "argmax_agree": agree_sum / n,
        "tv_dist": tv_sum / n,
    }
    opt_cpu = copy.deepcopy(opt.state_dict())
    for st in opt_cpu.get("state", {}).values():
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                st[k] = v.detach().cpu()
    return metrics, opt_cpu


def build_distilled_checkpoint(
    teacher_ck: dict,
    student: ActorCritic,
    opt_sd: dict,
    student_rms: dict,
    new_features: dict,
    meta: dict | None = None,
) -> dict:
    """Build a standard train_m2-compatible checkpoint for the distilled student."""
    sd_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    env_cfg = copy.deepcopy(teacher_ck["env_config"])
    env_cfg["features"] = copy.deepcopy(new_features)
    args = copy.deepcopy(teacher_ck["args"])
    args["no_score_counters"] = True
    out = {
        "model": sd_cpu,
        "opt": opt_sd,
        "rms": {k: (v.copy() if hasattr(v, "copy") else v) for k, v in student_rms.items()},
        "curriculum": copy.deepcopy(teacher_ck.get("curriculum")),
        "counters": copy.deepcopy(teacher_ck.get("counters") or {"update": 0, "steps": 0}),
        "best": copy.deepcopy(teacher_ck.get("best") or {"sr_ms_k0": None, "sr_ms_any": None}),
        "args": args,
        "n_obs": int(student.pi[0].in_features),
        "n_act": int(teacher_ck["n_act"]),
        "branch_assets": copy.deepcopy(teacher_ck.get("branch_assets")),
        "env_config": env_cfg,
    }
    if meta is not None:
        out["distill_meta"] = copy.deepcopy(meta)
    return out


def _cap_dataset(chunks: list[np.ndarray], max_states: int, seed: int) -> np.ndarray:
    all_obs = np.concatenate(chunks, axis=0)
    if max_states <= 0 or len(all_obs) <= max_states:
        return all_obs
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_obs), size=max_states, replace=False)
    idx.sort()
    return np.ascontiguousarray(all_obs[idx])


def _summary_line(episodes: list[dict]) -> dict:
    n = len(episodes)
    clean = [e for e in episodes if e["clean"]]
    times = [float(e["sr_ms"]) / 1000.0 for e in clean if e.get("sr_ms") is not None]
    return {
        "n": n,
        "clean": len(clean),
        "clean_rate": len(clean) / max(1, n),
        "median_s": round(float(np.median(times)), 4) if times else None,
        "best_s": round(min(times), 4) if times else None,
        "best_hs": max((int(e["hs"]) for e in clean if e.get("hs") is not None), default=None),
    }


def parse(argv=None):
    p = argparse.ArgumentParser(description="Distill a 349-dim checkpoint into a 346-dim --no-score-counters policy.")
    p.add_argument("--teacher", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", type=int, default=3, help="1 = behavioral cloning on teacher rollouts; >=2 adds DAgger")
    p.add_argument("--episodes-per-round", type=int, default=60)
    p.add_argument("--seed-base", type=int, default=500000)
    p.add_argument("--temperature", type=float, default=0.45)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-states", type=int, default=2000000)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hl-bin", default=None)
    p.add_argument("--hl-root", default=None)
    p.add_argument("--hl-socket", default=None)
    p.add_argument("--max-frames", type=int, default=60000)
    p.add_argument("--stall-s", type=float, default=12.0)
    p.add_argument("--work-dir", default=None)
    p.add_argument("--save-rounds", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    t_path = Path(a.teacher).resolve()
    out_path = Path(a.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(a.work_dir).resolve() if a.work_dir else (out_path.parent / f"{out_path.stem}-work")
    work_dir.mkdir(parents=True, exist_ok=True)

    tck = torch.load(t_path, map_location="cpu", weights_only=False)
    t_features = dict((tck.get("env_config") or {}).get("features") or {})
    new_features = target_features_without_score_counters(t_features)

    hl_cfg = dict((tck.get("env_config") or {}).get("headless") or {})
    if a.hl_bin:
        hl_cfg["binary"] = a.hl_bin
    if a.hl_root:
        hl_cfg["root"] = a.hl_root
    if a.hl_socket:
        hl_cfg["socket"] = a.hl_socket

    keep_idx, dropped = prune_keep_indices(
        t_features,
        new_features,
        int(tck["n_obs"]),
        layout_size(FeatureConfig(**{k: v for k, v in new_features.items() if k in {f.name for f in FeatureConfig.__dataclass_fields__.values()}})),
    )
    teacher_model = build_teacher_from_ckpt(tck, a.device)

    dataset_chunks: list[np.ndarray] = []
    history: list[dict] = []
    student: ActorCritic | None = None
    s_rms: dict | None = None
    cur_student_path: Path | None = None

    for r in range(a.rounds):
        seeds = [a.seed_base + r * a.episodes_per_round + i for i in range(a.episodes_per_round)]
        t0 = time.time()
        obs_r, eps = collect_rollouts(
            t_path,
            cur_student_path,
            keep_idx,
            seeds=seeds,
            temperature=a.temperature,
            workers=a.workers,
            headless_cfg=hl_cfg,
            out_root=work_dir / f"rollouts-r{r}",
            max_frames=a.max_frames,
            stall_s=a.stall_s,
        )
        roll_s = round(time.time() - t0, 1)
        ep_sum = _summary_line(eps)
        dataset_chunks.append(obs_r)
        obs_train = _cap_dataset(dataset_chunks, a.max_states, seed=r)

        if student is None:
            student, s_rms, _, _ = init_pruned_student(tck, new_features, ref_obs_mean=obs_train.mean(axis=0, dtype=np.float64))

        t1 = time.time()
        metrics, opt_sd = distill_epochs(
            teacher_model,
            tck["rms"],
            student,
            s_rms,
            keep_idx,
            obs_train,
            device=a.device,
            epochs=a.epochs,
            batch_size=a.batch_size,
            lr=a.lr,
            lr_min=a.lr_min,
            value_coef=a.value_coef,
            weight_decay=a.weight_decay,
            seed=r,
        )
        train_s = round(time.time() - t1, 1)

        rec = {
            "round": r,
            "collector": "teacher" if cur_student_path is None else "student",
            "rollout_s": roll_s,
            "train_s": train_s,
            "dropped": dropped,
            **ep_sum,
            **metrics,
        }
        history.append(rec)
        print(json.dumps(rec), flush=True)

        ckpt = build_distilled_checkpoint(tck, student, opt_sd, s_rms, new_features, meta={"rounds": history})
        if a.save_rounds:
            round_path = work_dir / f"{out_path.stem}-r{r}.pt"
            torch.save(ckpt, round_path)
            cur_student_path = round_path
        else:
            cur_student_path = work_dir / f"{out_path.stem}-latest.pt"
            torch.save(ckpt, cur_student_path)

    torch.save(ckpt, out_path)
    (work_dir / "distill_summary.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
