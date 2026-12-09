"""Local PC daemon: copies the main run's latest checkpoint and the dashboard's best-run metadata (HS, SR) to the live
machine on a fixed interval (skills/live-stream).

The live machine comes from the environment, never from this file:
    BALLRAIN_LIVE_HOST      user@host of the live machine's WSL ssh server (required)
    BALLRAIN_LIVE_PORT      ssh port (default 22)
    BALLRAIN_LIVE_KEY       ssh private key file (default: ssh's own choice)
    BALLRAIN_LIVE_CKPT      checkpoint .pt file or runs root directory (if directory, auto-picks the newest */latest.pt, skipping any run containing .nolive; default runtime/m2-train/r10/latest.pt)
    BALLRAIN_LIVE_INTERVAL  poll interval in seconds (default 300)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SSH = r"C:\Program Files\Git\usr\bin\ssh.exe"
SCP = r"C:\Program Files\Git\usr\bin\scp.exe"
HOST = os.environ.get("BALLRAIN_LIVE_HOST", "")
PORT = os.environ.get("BALLRAIN_LIVE_PORT", "22")
KEY = os.environ.get("BALLRAIN_LIVE_KEY", "")
KEY_ARGS = ["-i", KEY] if KEY else []
SSH_COMMON = ["-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]

CKPT_SRC = Path(os.environ.get("BALLRAIN_LIVE_CKPT", str(REPO / "runtime" / "m2-train" / "r10" / "latest.pt")))
HL_SRC = REPO / "runtime" / "dashboard" / "media" / "highlight.json"
REMOTE_DIR = "/mnt/c/BallrainLive/ckpt"
INTERVAL = max(10.0, float(os.environ.get("BALLRAIN_LIVE_INTERVAL", "300")))

_LOG_RE = re.compile(r"^(\d+(?:\.\d+)?)\s+u(\d+)\s+steps\s+(\d+)\s+sps\s+(\d+).*?\beps\s+(\d+)")
_DEFAULT_IGT_S = 134768488.9


def _compute_train_rate(runs_root: Path, state_path: Path) -> dict | None:
    root = runs_root if runs_root.is_dir() else runs_root.parent.parent
    if not root.is_dir():
        return None
    now = time.time()
    total_sps = 0.0
    total_epm = 0.0
    total_upm = 0.0
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        best_log: tuple[float, Path] | None = None
        for fname in ("train.log", "launch.log"):
            cand = run_dir / fname
            try:
                st = cand.stat()
                if now - st.st_mtime <= 180.0 and st.st_size > 0:
                    if best_log is None or st.st_mtime > best_log[0]:
                        best_log = (st.st_mtime, cand)
            except OSError:
                continue
        if best_log is None:
            continue
        log_p = best_log[1]
        try:
            st = log_p.stat()
            with log_p.open("rb") as f:
                if st.st_size > 32768:
                    off = (st.st_size - 32768) & ~1
                    f.seek(off)
                raw = f.read()
            if raw[:2] == b"\xff\xfe" or raw.count(0) > len(raw) // 8:
                tail = raw.decode("utf-16-le", errors="ignore")
            else:
                tail = raw.decode("utf-8", errors="ignore")
        except OSError:
            continue
        samples: list[tuple[float, int, int, int, int]] = []
        for line in tail.splitlines():
            m = _LOG_RE.match(line.strip())
            if m:
                samples.append((float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))))
        if len(samples) < 2:
            continue
        t_last = samples[-1][0]
        win = [s for s in samples if t_last - s[0] <= 120.0]
        if len(win) < 2:
            win = samples[-2:]
        dt = win[-1][0] - win[0][0]
        if dt < 5.0:
            continue
        dsteps = win[-1][2] - win[0][2]
        sps = (dsteps / dt) if dsteps > 0 else (sum(s[3] for s in win[1:]) / len(win[1:]))
        epm = sum(s[4] for s in win[1:]) * 60.0 / dt
        upm = max(0.0, (win[-1][1] - win[0][1]) * 60.0 / dt)
        total_sps += sps
        total_epm += epm
        total_upm += upm

    if total_sps <= 0.0:
        return None
    realtime_x = total_sps / 132.0

    prev_ts = now
    total_igt_s = _DEFAULT_IGT_S
    if state_path.is_file():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            prev_ts = float(prev.get("ts") or now)
            total_igt_s = float(prev.get("total_igt_s") or _DEFAULT_IGT_S)
        except Exception:
            pass
    dt_wall = min(300.0, max(0.0, now - prev_ts))
    total_igt_s += dt_wall * realtime_x
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_st = state_path.with_suffix(".json.tmp")
        tmp_st.write_text(json.dumps({"ts": now, "total_igt_s": total_igt_s}), encoding="utf-8")
        tmp_st.replace(state_path)
    except OSError:
        pass

    return {
        "ts": int(now),
        "realtime_x": round(realtime_x, 1),
        "total_sps": round(total_sps, 1),
        "total_eps_per_min": round(total_epm, 1),
        "eps_per_2min": int(round(total_epm * 2.0)),
        "total_upd_per_min": round(total_upm, 1),
        "total_igt_s": round(total_igt_s, 1),
        "total_igt_h": round(total_igt_s / 3600.0, 2),
    }


def _resolve_ckpt(src: Path) -> Path | None:
    if src.is_file():
        return src
    if not src.is_dir():
        return None
    best: tuple[float, Path] | None = None
    for p in src.glob("*/latest.pt"):
        try:
            if not p.is_file() or (p.parent / ".nolive").exists():
                continue
            mt = p.stat().st_mtime
        except OSError:
            continue
        if best is None or mt > best[0]:
            best = (mt, p)
    return best[1] if best is not None else None


def _sync_once(last_ckpt: tuple[str, float], last_hl_mtime: float) -> tuple[tuple[str, float], float]:
    ckpt = _resolve_ckpt(CKPT_SRC)
    if ckpt is not None:
        try:
            mt = ckpt.stat().st_mtime
            key = (str(ckpt), mt)
        except OSError:
            key = None
        if key is not None and (key[0] != last_ckpt[0] or abs(key[1] - last_ckpt[1]) > 1.0):
            r1 = subprocess.run(
                [SCP, "-C", "-P", PORT, *KEY_ARGS, *SSH_COMMON, str(ckpt), f"{HOST}:{REMOTE_DIR}/latest.pt.tmp"],
                capture_output=True, text=True, timeout=180,
            )
            if r1.returncode == 0:
                r2 = subprocess.run(
                    [SSH, "-n", "-p", PORT, *KEY_ARGS, *SSH_COMMON, HOST,
                     f"mv -f {REMOTE_DIR}/latest.pt.tmp {REMOTE_DIR}/latest.pt"],
                    capture_output=True, text=True, timeout=45,
                )
                if r2.returncode == 0:
                    last_ckpt = key
                    print(f"[{time.strftime('%H:%M:%S')}] Synced {ckpt.parent.name}/{ckpt.name} ({ckpt.stat().st_size:,} B)", flush=True)

    if HL_SRC.is_file():
        hmt = HL_SRC.stat().st_mtime
        if abs(hmt - last_hl_mtime) > 1.0:
            try:
                hl = json.loads(HL_SRC.read_text(encoding="utf-8"))
                pb = {"hs": hl.get("hs", 4723), "sr_ms": hl.get("sr_ms", 98632), "update": hl.get("update", 0)}
                tmp = REPO / "runtime" / ".live_pb.json"
                tmp.write_text(json.dumps(pb), encoding="utf-8")
                r = subprocess.run(
                    [SCP, "-P", PORT, *KEY_ARGS, *SSH_COMMON, str(tmp), f"{HOST}:{REMOTE_DIR}/pb.json"],
                    capture_output=True, text=True, timeout=30,
                )
                if r.returncode == 0:
                    last_hl_mtime = hmt
                    print(f"[{time.strftime('%H:%M:%S')}] Synced pb.json -> {pb}", flush=True)
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] pb sync warn: {e}", flush=True)

    rate = _compute_train_rate(CKPT_SRC, REPO / "runtime" / ".live_igt_state.json")
    if rate is not None:
        try:
            tmp_r = REPO / "runtime" / ".live_train_rate.json"
            tmp_r.write_text(json.dumps(rate), encoding="utf-8")
            r1 = subprocess.run(
                [SCP, "-P", PORT, *KEY_ARGS, *SSH_COMMON, str(tmp_r), f"{HOST}:{REMOTE_DIR}/train_rate.json.tmp"],
                capture_output=True, text=True, timeout=30,
            )
            if r1.returncode == 0:
                r2 = subprocess.run(
                    [SSH, "-n", "-p", PORT, *KEY_ARGS, *SSH_COMMON, HOST,
                     f"mv -f {REMOTE_DIR}/train_rate.json.tmp {REMOTE_DIR}/train_rate.json"],
                    capture_output=True, text=True, timeout=30,
                )
                if r2.returncode == 0:
                    print(f"[{time.strftime('%H:%M:%S')}] Synced train_rate.json -> {rate['realtime_x']}x ({rate['total_eps_per_min']} ep/m, IGT {rate['total_igt_h']}h)", flush=True)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] train_rate sync warn: {e}", flush=True)
    return last_ckpt, last_hl_mtime


def main() -> int:
    if not HOST:
        raise SystemExit("set BALLRAIN_LIVE_HOST=user@host (and BALLRAIN_LIVE_PORT / BALLRAIN_LIVE_KEY)")
    last_ckpt: tuple[str, float] = ("", 0.0)
    last_hl = 0.0
    print(f"[{time.strftime('%H:%M:%S')}] sync_ckpt daemon started (interval={int(INTERVAL)}s, src={CKPT_SRC})", flush=True)
    while True:
        try:
            last_ckpt, last_hl = _sync_once(last_ckpt, last_hl)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] sync error: {e}", flush=True)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
