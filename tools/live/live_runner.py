"""Zero-token 24x7 stochastic inference queue daemon for 8845HS WSL2.

Watches /mnt/c/BallrainLive/ckpt/latest.pt, auto-reloads whenever a newer checkpoint is synced,
runs 100% real unscripted stochastic k=0 episodes on BallanceMMOSimTool (349-dim 2002-pressure),
and writes atomic episode bundles into /mnt/c/BallrainLive/queue/ so the Windows 1920x1080
live stage always has fresh runs ready with zero downtime.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("REPO", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import eval_m2  # noqa: E402
from ballrain import instances, tas  # noqa: E402
from ballrain.env import ARROWS9, BallanceEnv, world_to_camera_keys  # noqa: E402
from ballrain.train.ppo import ActorCritic, normalize  # noqa: E402

ARROW_IDX = {a: i for i, a in enumerate(ARROWS9)}


def _rotate_policy_to_camera(probs: np.ndarray, act: int, obs_pkt) -> tuple[list[float], int]:
    """Rotate world-space 9-way policy probs & chosen action into current player camera screen directions."""
    cams = obs_pkt.cams if obs_pkt is not None else None
    if cams is None:
        return [round(float(p), 3) for p in probs], act
    try:
        cam_m = np.asarray(cams["cams"][0]["matrix"], np.float64)
        out_p = [0.0] * len(ARROWS9)
        act_cam = act
        for i, a in enumerate(ARROWS9):
            k = world_to_camera_keys(a, cam_m) & tas.ARROW_MASK
            j = ARROW_IDX.get(k, 0)
            out_p[j] = round(float(probs[i]), 3)
            if i == act:
                act_cam = j
        return out_p, act_cam
    except Exception:
        return [round(float(p), 3) for p in probs], act

instances.LAUNCH_RECIPE = instances.launch_direct
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

BALL_NAMES = {0: "木球", 1: "石球", 2: "纸球"}


def _extract_support(obs_vec: np.ndarray, slices: dict) -> tuple[float, float, float, float, int, int]:
    """Extract (sx, sz, mag, tilt_deg, geom_touch, rail_touch) for the live radar HUD."""
    geom_touch = 0
    if "geom_contact" in slices:
        geom_touch = int(float(obs_vec[slices["geom_contact"]][0]) > 0.5)
    elif "contact_agg" in slices:
        geom_touch = int(float(obs_vec[slices["contact_agg"]][3]) > 0.01)
    rail_touch = 0
    sx = sz = mag = tilt = 0.0
    if "pressure" in slices:
        pr = obs_vec[slices["pressure"]].reshape(-1, 7)
        for row in pr:
            if row[0] > 0.5 and row[6] > 0.5:
                rail_touch = 1
    if "pressure_agg" in slices:
        pa = obs_vec[slices["pressure_agg"]]
        m = float(pa[0])
        if math.isfinite(m) and m > 1e-4:
            nx, ny, nz = float(pa[1]), float(pa[2]), float(pa[3])
            if all(math.isfinite(v) for v in (nx, ny, nz)):
                mag = min(1.5, m)
                sx, sz = nx, nz
                horiz = math.hypot(nx, nz)
                tilt = math.degrees(math.atan2(horiz, max(ny, 1e-4))) if ny >= 0 else 90.0
    return (round(sx, 3), round(sz, 3), round(mag, 3), round(tilt, 1), geom_touch, rail_touch)


def _load_model(ckpt_path: Path):
    ck = torch.load(ckpt_path, weights_only=False, map_location="cpu")
    ar = ck["args"]
    model = ActorCritic(
        ck["n_obs"],
        ck["n_act"],
        tuple(int(x) for x in ar["hidden"].split(",")),
        ar["activation"],
        ar.get("actor_heads", "single"),
    )
    model.load_state_dict(ck["model"])
    model.eval()
    upd = int((ck.get("counters") or {}).get("update") or 0)
    return ck, model, ck["rms"], upd


def _parse_splits_from_events(events: list, sr_ms: float | None) -> list[float]:
    cps = []
    for ev in events or []:
        if len(ev) >= 3 and str(ev[1]) == "CheckPoint":
            cps.append(float(ev[2]) / 1000.0)
    if not cps:
        return []
    out = [round(cps[0], 3)]
    for i in range(1, min(len(cps), 3)):
        out.append(round(cps[i] - cps[i - 1], 3))
    if len(cps) >= 3 and sr_ms:
        out.append(round(sr_ms / 1000.0 - cps[2], 3))
    return out


def _pending_bundles(queue_dir: Path) -> list[Path]:
    return sorted(
        p for p in queue_dir.iterdir()
        if p.is_dir() and not p.name.endswith(".tmp") and (p / "meta.json").is_file()
    )


def _next_seq(queue_dir: Path, state_dir: Path) -> int:
    seq_file = state_dir / "seq.txt"
    cur = 0
    if seq_file.is_file():
        try:
            cur = int(seq_file.read_text(encoding="utf-8").strip())
        except Exception:
            cur = 0
    for p in queue_dir.iterdir():
        if p.is_dir() and "_" in p.name:
            try:
                cur = max(cur, int(p.name.split("_", 1)[0]))
            except Exception:
                pass
    nxt = cur + 1
    tmp = state_dir / "seq.txt.tmp"
    tmp.write_text(str(nxt), encoding="utf-8")
    os.replace(tmp, seq_file)
    return nxt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/c/BallrainLive")
    ap.add_argument("--copy", default="hl-live-00")
    ap.add_argument("--queue-target", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=20000)
    args = ap.parse_args()

    live_root = Path(args.root)
    ckpt_path = live_root / "ckpt" / "latest.pt"
    queue_dir = live_root / "queue"
    state_dir = live_root / "state"
    work_dir = Path("/tmp/ballrain_live_env")
    for d in (queue_dir, state_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    hl = {
        "binary": os.environ["BALLRAIN_HL_BIN"],
        "root": os.environ["BALLRAIN_HL_ROOT"],
        "ball_order": "retail",
    }

    loaded_mtime = 0.0
    ck = model = rms = env = None
    upd = 0
    slices = {}

    print(f"[{time.strftime('%H:%M:%S')}] live_runner started; watching {ckpt_path}", flush=True)

    while True:
        try:
            # 1. Wait until checkpoint exists
            if not ckpt_path.is_file():
                time.sleep(2.0)
                continue

            # 2. Check queue depth before doing work
            pending = _pending_bundles(queue_dir)
            if len(pending) >= args.queue_target:
                time.sleep(1.5)
                continue

            # 3. Reload checkpoint if updated (or if env needs rebuild after an error)
            st = ckpt_path.stat()
            if model is None or env is None or abs(st.st_mtime - loaded_mtime) > 0.01:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                    env = None
                ck, model, rms, upd = _load_model(ckpt_path)
                loaded_mtime = st.st_mtime
                cfg = eval_m2.build_env_config(
                    ck,
                    str(work_dir / args.copy),
                    start_frame=0,
                    max_frames=120000,
                    backend="headless",
                    headless=hl,
                )
                cfg.start_record = ck["env_config"].get("start_record") or "HS01_4740_1_30_344"
                cfg.start_frame = 0
                cfg.copy = args.copy
                cfg.trace = False
                cfg.no_respawn = True
                env = BallanceEnv(cfg)
                slices = env.fx.slices()
                print(f"[{time.strftime('%H:%M:%S')}] Loaded ckpt u{upd} ({ckpt_path.stat().st_size:,} B)", flush=True)

            # 4. Run 1 genuine stochastic k=0 episode
            t0 = time.time()
            seed = int(time.time_ns() % 2_000_000_000)
            gen = torch.Generator().manual_seed(seed)
            obs, info = env.reset(options={"new_process": True})
            # Discard any finished_runs flushed during reset() from the previous episode
            # so a previous run's .tas can NEVER leak into this run's frames.bin!
            env.finished_runs.clear()

            steps_out = []
            obs_quant = []
            ret = 0.0
            end_reason = "cap"
            finished = False
            sr_ms = 0.0
            hs = None
            lives = 7
            points = 0
            sector = 1
            max_s = 0.0
            last_prog_sr = 0.0
            best_s_for_stall = -1.0

            for step_i in range(args.max_steps):
                f_now = int(env.session.frames_done)
                obs_raw = np.asarray(obs, dtype=np.float32)
                x = normalize(obs, rms)
                with torch.no_grad():
                    logits, val = model(torch.as_tensor(x)[None])
                    probs_t = torch.softmax(logits[0], -1)
                    act = int(torch.multinomial(probs_t, 1, generator=gen).item())
                    probs = probs_t.numpy()
                    v_est = float(val[0])

                trk = env.session.tracker
                o = trk.obs if trk is not None else None
                spd = 0.0
                btype = 0
                if o is not None and o.ball is not None and bool(o.ball["found"]):
                    v3 = np.asarray(o.ball["speed"], np.float64)
                    spd = float(np.linalg.norm(v3))
                    btype = int(o.ball["type"])

                sx, sz, smag, stilt, gtouch, rtouch = _extract_support(obs_raw, slices)
                obs_i8_row = np.rint(np.clip(obs_raw, -1.0, 1.0) * 127.0).astype(np.int8)

                obs, r, term, trunc, info = env.step(act)
                ret += float(r)
                sr_ms = float(info.get("sr_ms") or sr_ms)
                sector = int(info.get("sector") or sector)
                s_now = float(env.reward.s or 0.0)
                if s_now > max_s:
                    max_s = s_now
                if s_now > best_s_for_stall + 2.0:
                    best_s_for_stall = s_now
                    last_prog_sr = sr_ms
                elif sr_ms > 5000.0 and (sr_ms - last_prog_sr) >= 8000.0:
                    end_reason = "stall"
                    finished = False
                    break

                if o is not None:
                    try:
                        lives = int(info.get("lives") if info.get("lives") is not None else lives)
                    except Exception:
                        pass

                probs_cam, act_cam = _rotate_policy_to_camera(probs, act, o)
                obs_quant.append(obs_i8_row)
                steps_out.append([
                    f_now,
                    act_cam,
                    probs_cam,
                    round(v_est, 2),
                    round(float(r), 4),
                    round(ret, 2),
                    sector,
                    round(spd, 1),
                    btype,
                    round(s_now, 1),
                    round(sr_ms / 1000.0, 3),
                    sx, sz, smag, stilt, gtouch, rtouch,
                ])

                if term or trunc:
                    ev_names = [e[1] for e in (info.get("events") or [])]
                    ep_end = str(
                        info.get("episode_end")
                        or ("LevelFinish" if "LevelFinish" in ev_names else ("BallOff" if "BallOff" in ev_names else "stall"))
                    )
                    end_reason = ep_end
                    finished = (ep_end == "LevelFinish") or ("LevelFinish" in ev_names)
                    break

            # Capture raw frames directly from session.frame_log() BEFORE reset so BallOff/stall ALSO replay cleanly!
            fr = None
            rmeta = {}
            mp = Path(env.finished_runs[-1]) if env.finished_runs else None
            if mp is not None and mp.is_file():
                try:
                    rmeta = json.loads(mp.read_text(encoding="utf-8"))
                    tas_src = mp.parent / rmeta["tas_path"]
                    if tas_src.is_file():
                        fr = tas.load_any(tas_src)
                except Exception:
                    pass
                shutil.rmtree(mp.parent, ignore_errors=True)
                env.finished_runs.clear()
            if fr is None and env.session is not None:
                try:
                    fl = env.session.frame_log()
                    if fl is not None and len(fl) > 0:
                        fr = np.array(fl, copy=True)
                except Exception:
                    fr = None
            if fr is None or len(fr) < 60:
                print(f"[{time.strftime('%H:%M:%S')}] WARN: no usable frames ({0 if fr is None else len(fr)}), retrying", flush=True)
                continue
            # Safety guard: ensure frames.bin length matches this episode's recorded telemetry
            last_step_f = int(steps_out[-1][0]) if steps_out else 0
            if not finished and last_step_f > 60 and len(fr) > last_step_f + 300:
                fr = np.array(fr[:last_step_f + 64], copy=True)

            end_reason = str(rmeta.get("end_reason") or end_reason)
            finished = end_reason == "LevelFinish"
            sr_final = float(rmeta.get("sr_ms") or sr_ms)
            hs_parts = rmeta.get("hs_parts") or {}
            hs = rmeta.get("hs")
            if hs is None and finished:
                hs = 4920 - int((sr_final / 1000.0) * 2.0)
            lv_raw = hs_parts.get("lives")
            if lv_raw is None:
                rlv = rmeta.get("lives")
                if isinstance(rlv, list) and rlv and isinstance(rlv[-1], dict):
                    lv_raw = rlv[-1].get("lives_end")
                elif isinstance(rlv, (int, float)):
                    lv_raw = rlv
            lives_end = int(lv_raw) if isinstance(lv_raw, (int, float)) else int(lives)
            points_end = int(hs_parts.get("points") or 0)
            splits = _parse_splits_from_events(rmeta.get("events") or (info.get("events") or []), sr_final if finished else None)

            # Tail frames after episode end: show airship + score tally (~20s) on finish, 2.5s on fall
            last_delta = float(fr["delta"][-1]) if len(fr) else (1000.0 / 264.0)
            if finished:
                post_s = 15.0 + 0.5 * lives_end + 3.5
            else:
                post_s = 2.0
            post_frames = max(0, int(round(post_s * 1000.0 / max(last_delta, 1.0))))

            seq = _next_seq(queue_dir, state_dir)
            tag = f"{seq:06d}_u{upd}_{end_reason}"
            tmp_dir = queue_dir / (tag + ".tmp")
            fin_dir = queue_dir / tag
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            tas.save_raw(tmp_dir / "frames.bin", fr)

            meta = {
                "seq": seq,
                "update": upd,
                "seed": seed,
                "end": end_reason,
                "finished": finished,
                "sr_ms": round(sr_final, 1),
                "hs": int(hs) if hs is not None else None,
                "lives": lives_end,
                "points": points_end,
                "splits": splits,
                "max_s": round(max_s, 1),
                "sector_end": sector,
                "n_frames": int(len(fr)),
                "post_frames": int(post_frames),
                "sim_s": round(float(fr["delta"].sum()) / 1000.0, 2),
                "post_s": round(post_s, 2),
                "layout": [[str(nm), int(k)] for nm, k in env.fx._layout],
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "wall_s": round(time.time() - t0, 2),
            }
            if obs_quant:
                np.save(tmp_dir / "obs_i8.npy", np.asarray(obs_quant, dtype=np.int8))
            (tmp_dir / "telemetry.json").write_text(
                json.dumps({"steps": steps_out}, separators=(",", ":")),
                encoding="utf-8",
            )
            (tmp_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
            os.replace(tmp_dir, fin_dir)
            print(
                f"[{time.strftime('%H:%M:%S')}] Queued #{seq} u{upd} {end_reason} "
                f"SR={sr_final/1000:.2f}s HS={hs} max_s={max_s:.0f} ({len(fr)} fr, wall {time.time()-t0:.1f}s)",
                flush=True,
            )
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] ERROR in live_runner: {type(e).__name__}: {e}", flush=True)
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
                env = None
            time.sleep(3.0)


if __name__ == "__main__":
    raise SystemExit(main())
