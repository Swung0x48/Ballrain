"""Audit a policy checkpoint's action accuracy, cross-entropy, and entropy against TAS or SoB demo packs.

Usage:
    uv run python tools/analysis/tas_feedback/audit_policy_vs_tas.py \
        --ckpt CKPT --packs v14=MAIN.npz t41=TAS4741.npz --out audit.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def repo_root() -> Path:
    env = os.environ.get("BALLRAIN_REPO")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


DEFAULT_L01_SEGMENTS = [
    ("S1-A1", 0.0, 112.0),
    ("S1-A2", 112.0, 160.0),
    ("S1-A3", 160.0, 195.0),
    ("S1-B", 195.0, 255.0),
    ("S1-C1", 255.0, 380.0),
    ("S1-C2", 380.0, 550.0),
    ("S1-D", 550.0, 760.0),
    ("S1-E", 760.0, 797.0),
    ("S2-A", 797.0, 915.0),
    ("S2-B", 915.0, 1040.0),
    ("S2-C", 1040.0, 1165.0),
    ("S2-D", 1165.0, 1275.0),
    ("S2-E", 1275.0, 1377.0),
    ("S3-A", 1377.0, 1475.0),
    ("S3-B", 1475.0, 1545.0),
    ("S3-C", 1545.0, 1635.0),
    ("S3-D", 1635.0, 1747.0),
    ("S4-A", 1747.0, 1850.0),
    ("S4-B", 1850.0, 1975.0),
    ("S4-C", 1975.0, 2110.0),
    ("S4-D", 2110.0, 2260.0),
    ("S4-E", 2260.0, 2398.5),
]


def summarize_mask(correct: np.ndarray, ce: np.ndarray, ent: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n == 0:
        return {"rows": 0, "acc": None, "ce": None, "ent": None}
    return {
        "rows": n,
        "acc": round(float(correct[mask].mean()), 4),
        "ce": round(float(ce[mask].mean()), 4),
        "ent": round(float(ent[mask].mean()), 4),
    }


def eval_pack(
    model,
    rms: dict,
    obs_raw: np.ndarray,
    act: np.ndarray,
    slices: dict,
    spawn_q: int,
    own_cam: bool,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate per-row action accuracy, cross-entropy, and policy entropy on CPU."""
    import torch
    import torch.nn.functional as F
    from ballrain import own_camera as OC
    from ballrain.train.ppo import normalize

    raw = obs_raw.astype(np.float32).copy()
    if own_cam:
        OC.write(raw, slices, spawn_q)
    normed = normalize(raw, rms)

    n = len(raw)
    correct = np.empty(n, dtype=np.bool_)
    ce_arr = np.empty(n, dtype=np.float32)
    ent_arr = np.empty(n, dtype=np.float32)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            j = min(n, i + batch_size)
            xb = torch.as_tensor(normed[i:j], dtype=torch.float32)
            yb = torch.as_tensor(act[i:j], dtype=torch.long)
            logits = model.actor_logits(xb)
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            correct[i:j] = (logits.argmax(dim=-1) == yb).numpy()
            ce_arr[i:j] = F.nll_loss(logp, yb, reduction="none").numpy()
            ent_arr[i:j] = -(probs * logp).sum(dim=-1).numpy()
    return correct, ce_arr, ent_arr


def main(argv: list[str] | None = None) -> None:
    root = repo_root()
    sys.path[:0] = [str(root), str(root / "scripts")]

    import torch
    from ballrain import own_camera as OC
    from ballrain.curriculum import TasStarts
    from ballrain.features import FeatureConfig
    from ballrain.path import asset_path, resolve_path_dir
    from ballrain.train.ppo import ActorCritic
    from scripts.train_m2 import obs_layout

    ap = argparse.ArgumentParser(description="Audit policy checkpoint vs TAS/demo packs.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--packs", nargs="+", required=True, help="label=path pairs to .npz files")
    ap.add_argument("--segments", type=Path, default=None, help="Optional JSON [[name, lo, hi], ...]")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    ap.add_argument("--batch-size", type=int, default=16384)
    a = ap.parse_args(argv)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    args_d = ck["args"]
    fc_dict = ck["env_config"]["features"]
    ref_fc = FeatureConfig(**fc_dict)
    n_obs, slices = obs_layout(ref_fc)
    assert n_obs == int(ck["n_obs"])

    model = ActorCritic(
        ck["n_obs"],
        ck["n_act"],
        tuple(int(x) for x in args_d["hidden"].split(",")),
        args_d["activation"],
        args_d.get("actor_heads", "single"),
    )
    model.load_state_dict(ck["model"])
    model.eval()
    rms = ck["rms"]
    own_cam = bool(ck["env_config"].get("own_camera", True))
    spawn_q = OC.spawn_quarter(TasStarts(ck["env_config"]["start_record"], camera_tol=None)) if own_cam else 0

    level = int(ck["env_config"].get("level") or 1)
    pdir = resolve_path_dir(fc_dict.get("path_dir"))
    ref_npz = asset_path(level, pdir)
    if not ref_npz.is_file() and not pdir.is_absolute():
        ref_npz = asset_path(level, root / pdir)
    pts = np.load(ref_npz)["points"].astype(np.float64)
    L_total = float(np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()][-1])
    s_col = slices["path_progress"].start

    segments = DEFAULT_L01_SEGMENTS
    if a.segments is not None:
        segments = [(str(x[0]), float(x[1]), float(x[2])) for x in json.loads(a.segments.read_text(encoding="utf-8"))]

    report: dict = {"ckpt": a.ckpt.name, "L_total": L_total, "packs": {}}
    for item in a.packs:
        if "=" not in item:
            raise SystemExit(f"Expected label=path, got {item!r}")
        label, pstr = item.split("=", 1)
        z = np.load(Path(pstr), allow_pickle=True)
        correct, ce_arr, ent_arr = eval_pack(
            model, rms, z["obs"], z["act"], slices, spawn_q, own_cam, a.batch_size,
        )
        overall = summarize_mask(correct, ce_arr, ent_arr, np.ones(len(correct), dtype=bool))
        print(f"[{label}] overall={overall}")

        s_vals = z["s_hs"].astype(np.float64) if "s_hs" in z.files else (z["obs"][:, s_col].astype(np.float64) * L_total)
        pack_res: dict = {"overall": overall}

        if "sector" in z.files:
            sec_arr = z["sector"]
            pack_res["sectors"] = {
                f"S{s}": summarize_mask(correct, ce_arr, ent_arr, sec_arr == s)
                for s in sorted(set(int(x) for x in sec_arr))
            }

        seg_res = []
        s_max_hi = max(hi for _, _, hi in segments)
        for name, lo, hi in segments:
            m = (s_vals >= lo) & (s_vals <= hi if hi >= s_max_hi else s_vals < hi)
            st = summarize_mask(correct, ce_arr, ent_arr, m)
            if st["rows"] > 0:
                seg_res.append({"segment": name, "s_lo": lo, "s_hi": hi, **st})
        pack_res["segments"] = seg_res
        report["packs"][label] = pack_res

    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"WROTE {a.out}")


if __name__ == "__main__":
    main()
