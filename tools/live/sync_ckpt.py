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

CKPT_SRC = Path(os.environ.get("BALLRAIN_LIVE_CKPT", str(REPO / "runtime" / "m2-train" / "r10" / "latest.pt")))
HL_SRC = REPO / "runtime" / "dashboard" / "media" / "highlight.json"
REMOTE_DIR = "/mnt/c/BallrainLive/ckpt"
INTERVAL = max(10.0, float(os.environ.get("BALLRAIN_LIVE_INTERVAL", "300")))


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
                [SCP, "-C", "-P", PORT, *KEY_ARGS, "-o", "ConnectTimeout=10", str(ckpt), f"{HOST}:{REMOTE_DIR}/latest.pt.tmp"],
                capture_output=True, text=True, timeout=180,
            )
            if r1.returncode == 0:
                r2 = subprocess.run(
                    [SSH, "-p", PORT, *KEY_ARGS, "-o", "ConnectTimeout=10", HOST,
                     f"mv -f {REMOTE_DIR}/latest.pt.tmp {REMOTE_DIR}/latest.pt"],
                    capture_output=True, text=True, timeout=20,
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
                    [SCP, "-P", PORT, *KEY_ARGS, "-o", "ConnectTimeout=10", str(tmp), f"{HOST}:{REMOTE_DIR}/pb.json"],
                    capture_output=True, text=True, timeout=30,
                )
                if r.returncode == 0:
                    last_hl_mtime = hmt
                    print(f"[{time.strftime('%H:%M:%S')}] Synced pb.json -> {pb}", flush=True)
            except Exception as e:
                print(f"[{time.strftime('%H:%M:%S')}] pb sync warn: {e}", flush=True)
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
