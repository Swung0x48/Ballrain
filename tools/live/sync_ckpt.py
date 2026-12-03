"""Local PC daemon: copies the main run's latest checkpoint and the dashboard's best-run metadata (HS, SR) to the live
machine every 5 minutes (skills/live-stream).

The live machine comes from the environment, never from this file:
    BALLRAIN_LIVE_HOST  user@host of the live machine's WSL ssh server (required)
    BALLRAIN_LIVE_PORT  ssh port (default 22)
    BALLRAIN_LIVE_KEY   ssh private key file (default: ssh's own choice)
    BALLRAIN_LIVE_CKPT  checkpoint to send (default runtime/m2-train/r10/latest.pt of this checkout)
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


def _sync_once(last_mtime: float, last_hl_mtime: float) -> tuple[float, float]:
    if CKPT_SRC.is_file():
        mt = CKPT_SRC.stat().st_mtime
        if abs(mt - last_mtime) > 1.0:
            r1 = subprocess.run(
                [SCP, "-P", PORT, *KEY_ARGS, "-o", "ConnectTimeout=10", str(CKPT_SRC), f"{HOST}:{REMOTE_DIR}/latest.pt.tmp"],
                capture_output=True, text=True, timeout=60,
            )
            if r1.returncode == 0:
                r2 = subprocess.run(
                    [SSH, "-p", PORT, *KEY_ARGS, "-o", "ConnectTimeout=10", HOST,
                     f"mv -f {REMOTE_DIR}/latest.pt.tmp {REMOTE_DIR}/latest.pt"],
                    capture_output=True, text=True, timeout=20,
                )
                if r2.returncode == 0:
                    last_mtime = mt
                    print(f"[{time.strftime('%H:%M:%S')}] Synced latest.pt ({CKPT_SRC.stat().st_size:,} B)", flush=True)

    if HL_SRC.is_file():
        hmt = HL_SRC.stat().st_mtime
        if abs(hmt - last_hl_mtime) > 1.0:
            try:
                hl = json.loads(HL_SRC.read_text(encoding="utf-8"))
                pb = {"hs": hl.get("hs", 4723), "sr_ms": hl.get("sr_ms", 98632), "update": hl.get("update", 0)}
                tmp = CKPT_SRC.with_name(".live_pb.json")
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
    return last_mtime, last_hl_mtime


def main() -> int:
    if not HOST:
        raise SystemExit("set BALLRAIN_LIVE_HOST=user@host (and BALLRAIN_LIVE_PORT / BALLRAIN_LIVE_KEY)")
    last_mt = 0.0
    last_hl = 0.0
    print(f"[{time.strftime('%H:%M:%S')}] sync_ckpt daemon started (interval=300s)", flush=True)
    while True:
        try:
            last_mt, last_hl = _sync_once(last_mt, last_hl)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] sync error: {e}", flush=True)
        time.sleep(300.0)


if __name__ == "__main__":
    raise SystemExit(main())
