"""Replay full TAS records in a checkpoint's observation space and build sliced specialist/mixed demo NPZs.

Usage:
    uv run python tools/analysis/tas_feedback/build_tas_demos.py replay \
        --ckpt CKPT --records HS01_4741_1_29_696 HS01_4740_1_30_344 --out-dir OUT
    uv run python tools/analysis/tas_feedback/build_tas_demos.py slice \
        --ckpt CKPT --spec SPEC.json --out-dir OUT
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields as dc_fields
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


def repo_root() -> Path:
    env = os.environ.get("BALLRAIN_REPO")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


def _resolve_refpath(fc_dict: dict, level: int, override: Path | None, root: Path) -> Path:
    if override is not None:
        return override.resolve()
    from ballrain.path import asset_path, resolve_path_dir

    pdir = resolve_path_dir(fc_dict.get("path_dir"))
    src = asset_path(level, pdir)
    if not src.is_file() and not pdir.is_absolute():
        src = asset_path(level, root / pdir)
    return src


def validate_demo_npz(
    npz_path: Path,
    ref_fc,
    ref_n_obs: int,
    ref_delta_ms: float,
    spawn_q: int,
) -> dict:
    """Validate an exported demo NPZ with the same layout/delta/own_camera/bounds checks as scripts/train_m2.py."""
    from ballrain import own_camera as OC
    from ballrain.features import make_layout
    from scripts.train_m2 import obs_layout

    z = np.load(npz_path, allow_pickle=True)
    obs = z["obs"]
    act = z["act"]
    assert obs.ndim == 2 and obs.shape[1] == ref_n_obs, f"obs shape mismatch: {obs.shape} vs {ref_n_obs}"
    assert len(obs) == len(act) and len(obs) > 0, "empty or mismatched obs/act"
    assert obs.dtype == np.float32 and np.isfinite(obs).all(), "non-finite or non-float32 obs"
    abs_max = float(np.abs(obs).max())
    assert abs_max <= 10.5, f"obs abs_max={abs_max}"
    assert ((act >= 0) & (act < 9)).all(), "action out of 0..8"

    dfc = json.loads(str(z["features"]))
    known = {f.name for f in dc_fields(type(ref_fc))}
    demo_fc = type(ref_fc)(**{k: v for k, v in dfc.items() if k in known})
    assert make_layout(demo_fc) == make_layout(ref_fc), "make_layout mismatch"

    d_ms = float(z["delta_ms"])
    assert abs(d_ms - ref_delta_ms) <= 1e-4, f"delta_ms mismatch: {d_ms} vs {ref_delta_ms}"

    raw = obs.astype(np.float32).copy()
    OC.write(raw, obs_layout(ref_fc)[1], spawn_q)
    oc_max_diff = float(np.max(np.abs(raw - obs)))
    oc_changed_rows = int(np.any(np.abs(raw - obs) > 1e-5, axis=1).sum())
    assert np.isfinite(raw).all() and float(np.abs(raw).max()) <= 10.5

    sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    return {
        "file": npz_path.name,
        "rows": int(len(obs)),
        "obs_abs_max": round(abs_max, 4),
        "oc_max_diff_on_load": float(oc_max_diff),
        "oc_changed_rows_on_load": oc_changed_rows,
        "delta_ms": d_ms,
        "ranges": str(z["ranges"]),
        "sha256_16": sha[:16],
    }


def _replay_one(
    record_name: str,
    out_npz: Path,
    ck: dict,
    hl_bin: str,
    hl_root: str,
    copy_name: str,
    start_frame: int,
    L_total: float,
    features_json: str,
    delta_ms: float,
    path_sha256: str,
) -> dict:
    import eval_m2
    from ballrain import instances, tas
    from ballrain.env import ARROW_MASK, BallanceEnv, EPISODE_STOP
    from build_demo import world_action

    instances.LAUNCH_RECIPE = instances.launch_direct
    tmp = tempfile.mkdtemp(prefix="tas_fb_replay_")
    env = None
    try:
        cfg = eval_m2.build_env_config(
            ck,
            tmp,
            start_frame,
            200000,
            backend="headless",
            headless={"binary": hl_bin, "root": hl_root, "ball_order": "retail"},
        )
        cfg.start_record = record_name
        cfg.start_frame = start_frame
        cfg.per_life = False
        cfg.no_respawn = True
        cfg.copy = copy_name
        cfg.trace = False

        env = BallanceEnv(cfg)
        env.reset(options={"new_process": True})
        fr = env.starts.frames
        s = env.session
        k = int(s.frames_done)
        agent_ms = env.cfg.action_repeat * float(env.delta)

        obs_l, act_l, shs_l, frm_l, sec_l, ball_l = [], [], [], [], [], []
        cp_times: dict[int, float] = {}

        while k < len(fr) and not s.ended:
            n, t = 0, 0.0
            while k + n < len(fr) and t < agent_ms - 1e-6:
                t += float(fr["delta"][k + n])
                n += 1
            if n <= 0:
                break
            block = fr[k : k + n]
            t_ = s.tracker
            sec_now = int(t_.sector or 1)
            cam_turn = any(
                (int(x) & tas.KEY_SHIFT) and (int(x) & (tas.KEY_LEFT | tas.KEY_RIGHT))
                for x in block["keys"]
            )

            if not cam_turn:
                if (
                    (not t_.flags.paused)
                    and (not any(int(x) & tas.KEY_ESC for x in block["keys"]))
                    and (not t_.transforming)
                    and t_.control_valid()
                ):
                    cams = t_.obs.cams if t_.obs is not None else None
                    if cams is not None:
                        obs, _ = env.fx.compute(t_)
                        env._apply_own_camera(obs)
                        env._apply_collect_invisible(obs)
                        o_arr = np.asarray(obs, np.float32)
                        keys = Counter(int(x) & ARROW_MASK for x in block["keys"]).most_common(1)[0][0]
                        act_i = world_action(keys, cams["cams"][0]["matrix"])
                        obs_l.append(o_arr)
                        act_l.append(act_i)
                        shs_l.append(float(o_arr[147]) * L_total)
                        frm_l.append(int(k))
                        sec_l.append(sec_now)
                        ball_l.append(int(t_.ball_type() or 0))

            s.act(block, repeat=1, stop=EPISODE_STOP)
            if env.pickups:
                env.pickups.update(s.tracker, env._ball_pos())
            k += n

            sec_after = int(s.tracker.sector or sec_now)
            if sec_after > sec_now and sec_now not in cp_times:
                cp_times[sec_now] = float(s.tracker.sr_ms or 0.0) / 1000.0

        end_reason = getattr(s, "end_reason_name", None)
        sr_s = float(s.tracker.sr_ms or 0.0) / 1000.0
        missed = int(env.pickups.missed([1, 2, 3, 4])) if env.pickups else -1
        assert s.ended and end_reason == "LevelFinish", f"{record_name}: ended={s.ended} reason={end_reason}"
        assert missed == 0, f"{record_name}: missed={missed}"

        obs_arr = np.asarray(obs_l, dtype=np.float32)
        act_arr = np.asarray(act_l, dtype=np.int64)
        shs_arr = np.asarray(shs_l, dtype=np.float32)
        frm_arr = np.asarray(frm_l, dtype=np.int64)
        sec_arr = np.asarray(sec_l, dtype=np.int64)
        ball_arr = np.asarray(ball_l, dtype=np.int64)
        assert obs_arr.ndim == 2 and obs_arr.shape[1] == int(ck["n_obs"])
        assert np.isfinite(obs_arr).all() and float(np.abs(obs_arr).max()) <= 10.5
        assert ((act_arr >= 0) & (act_arr < 9)).all()

        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            obs=obs_arr,
            act=act_arr,
            s_hs=shs_arr,
            frame=frm_arr,
            sector=sec_arr,
            ball=ball_arr,
            features=np.array(features_json),
            delta_ms=np.array(delta_ms, dtype=np.float32),
            record=np.array(record_name),
            ranges=np.array(f"s=0..{L_total:.2f} (full {record_name} sr={sr_s:.3f}s)"),
            path_sha256=np.array(path_sha256),
        )
        return {
            "record": record_name,
            "file": out_npz.name,
            "rows": int(len(obs_arr)),
            "sr_s": round(sr_s, 3),
            "missed": missed,
            "lives": int(s.tracker.lives or 0),
            "points": int(s.tracker.points or 0),
            "cp_times": cp_times,
        }
    finally:
        if env is not None:
            env.close()
        shutil.rmtree(tmp, ignore_errors=True)


def cmd_replay(a: argparse.Namespace, root: Path) -> None:
    import torch
    from ballrain.features import FeatureConfig
    from scripts.train_m2 import obs_layout

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if not (a.hl_bin and a.hl_root):
        raise SystemExit("Headless binary/root required: pass --hl-bin and --hl-root or set BALLRAIN_HL_BIN / BALLRAIN_HL_ROOT")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    fc_dict = ck["env_config"]["features"]
    fc = FeatureConfig(**fc_dict)
    n_obs, _ = obs_layout(fc)
    assert n_obs == int(ck["n_obs"])
    level = int(ck["env_config"].get("level") or 1)
    ref_npz = _resolve_refpath(fc_dict, level, a.refpath, root)
    pts = np.load(ref_npz)["points"].astype(np.float64)
    L_total = float(np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()][-1])

    features_json = json.dumps(fc_dict)
    delta_ms = float(ck["env_config"]["delta_ms"])
    path_sha256 = str(fc_dict.get("path_sha256") or "")

    for rec in a.records:
        out_npz = a.out_dir / f"{rec}-ref.npz"
        meta = _replay_one(
            rec, out_npz, ck, a.hl_bin, a.hl_root, a.copy, a.start_frame,
            L_total, features_json, delta_ms, path_sha256,
        )
        print(f"SAVED {out_npz}: {meta}")


def cmd_slice(a: argparse.Namespace, root: Path) -> None:
    import torch
    from ballrain import own_camera as OC
    from ballrain.curriculum import TasStarts
    from ballrain.features import FeatureConfig
    from scripts.train_m2 import obs_layout

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    fc_dict = ck["env_config"]["features"]
    ref_fc = FeatureConfig(**fc_dict)
    ref_n_obs, _ = obs_layout(ref_fc)
    ref_delta_ms = float(ck["env_config"]["delta_ms"])
    path_sha256 = str(fc_dict.get("path_sha256") or "")
    spawn_q = OC.spawn_quarter(TasStarts(ck["env_config"]["start_record"], camera_tol=None))
    features_json = json.dumps(fc_dict)

    spec = json.loads(a.spec.read_text(encoding="utf-8"))
    sources: dict[str, np.lib.npyio.NpzFile] = {}
    for k, p in spec["sources"].items():
        path = Path(p)
        if not path.is_absolute():
            path = (a.spec.parent / path).resolve()
        sources[k] = np.load(path, allow_pickle=True)

    L_total = float(spec["L_total"])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"path_sha256": path_sha256, "L_total": L_total, "packs": {}}

    for pack in spec["packs"]:
        parts_o, parts_a, parts_src = [], [], []
        for sl in pack["slices"]:
            z = sources[sl["source"]]
            s = z["s_hs"] if "s_hs" in z.files else (z["obs"][:, 147] * L_total)
            lo, hi = float(sl["lo"]), float(sl["hi"])
            inc = bool(sl.get("inclusive_hi", False))
            m = (s >= lo) & (s <= hi if inc else s < hi)
            o_sl, a_sl = z["obs"][m], z["act"][m]
            parts_o.append(o_sl)
            parts_a.append(a_sl)
            parts_src.extend([sl["source"]] * len(o_sl))

        tas_o = np.concatenate(parts_o, axis=0)
        tas_a = np.concatenate(parts_a, axis=0)
        tas_src = np.asarray(parts_src)
        tas_s = tas_o[:, 147] * L_total

        for fb in pack.get("forbid_source_in_range", []):
            cnt = int(np.sum((tas_s >= float(fb["lo"])) & (tas_s <= float(fb["hi"])) & (tas_src == fb["source"])))
            assert cnt == 0, f"{pack['name']}: forbidden source {fb['source']} has {cnt} rows in [{fb['lo']}, {fb['hi']}]"

        if "sob_mix" in pack:
            mx = pack["sob_mix"]
            mz_path = Path(mx["path"])
            if not mz_path.is_absolute():
                mz_path = (a.spec.parent / mz_path).resolve()
            mz = np.load(mz_path, allow_pickle=True)
            off = int(mx.get("offset", 0))
            cnt = int(mx.get("rows", len(mz["obs"]) - off))
            base_o = mz["obs"][off : off + cnt]
            base_a = mz["act"][off : off + cnt]
            share = float(mx["target_share"])
            reps = max(1, int(round((share / (1.0 - share)) * len(base_o) / len(tas_o))))
            rep_o = np.tile(tas_o, (reps, 1))
            rep_a = np.tile(tas_a, (reps,))
            out_o = np.concatenate([rep_o, base_o], axis=0).astype(np.float32)
            out_a = np.concatenate([rep_a, base_a], axis=0).astype(np.int64)
            rng_desc = f"{pack.get('ranges', '')} ({reps}x={len(rep_o)} + base={len(base_o)})"
        else:
            out_o = tas_o.astype(np.float32)
            out_a = tas_a.astype(np.int64)
            rng_desc = pack.get("ranges", "")

        out_path = a.out_dir / pack["name"]
        np.savez_compressed(
            out_path,
            obs=out_o,
            act=out_a,
            features=np.array(features_json),
            delta_ms=np.array(ref_delta_ms, dtype=np.float32),
            record=np.array(pack.get("record", "+".join(spec["sources"].keys()))),
            ranges=np.array(rng_desc),
            path_sha256=np.array(path_sha256),
        )
        v = validate_demo_npz(out_path, ref_fc, ref_n_obs, ref_delta_ms, spawn_q)
        manifest["packs"][out_path.name] = v
        print(f"VALIDATED {out_path.name}: rows={v['rows']} sha={v['sha256_16']}")

    man_path = a.out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {man_path}")


def main(argv: list[str] | None = None) -> None:
    root = repo_root()
    sys.path[:0] = [str(root), str(root / "scripts")]

    ap = argparse.ArgumentParser(description="Replay TAS runs and build sliced demo NPZs in checkpoint obs space.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("replay", help="Replay full TAS runs into <record>-ref.npz mother packs")
    rp.add_argument("--ckpt", type=Path, required=True)
    rp.add_argument("--records", nargs="+", required=True)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--hl-bin", default=os.environ.get("BALLRAIN_HL_BIN", ""))
    rp.add_argument("--hl-root", default=os.environ.get("BALLRAIN_HL_ROOT", ""))
    rp.add_argument("--refpath", type=Path, default=None)
    rp.add_argument("--copy", default="tas-fb-demo")
    rp.add_argument("--start-frame", type=int, default=940)

    sp = sub.add_parser("slice", help="Slice & mix mother NPZs from a JSON spec")
    sp.add_argument("--ckpt", type=Path, required=True)
    sp.add_argument("--spec", type=Path, required=True)
    sp.add_argument("--out-dir", type=Path, required=True)

    a = ap.parse_args(argv)
    if a.cmd == "replay":
        cmd_replay(a, root)
    else:
        cmd_slice(a, root)


if __name__ == "__main__":
    main()
