"""Replay uploaded play records (runtime/play/records/<forum id>/*.zip: round.tas from frame 0 = hand-over prefix +
the player's keys) in a retail game copy, check every recorded frame's ball position against the client's round.npz,
and read the official end-screen HS (points, lives, followers at the finish) as ballrain.dataset.replay_record does.
A position difference: a new process (retail ball-ball contact order differs per process), up to 4 tries.

    .venv/Scripts/python.exe tools/play/replay_records.py OUT_DIR ZIP [ZIP ...] [--copy human-agent-01]

Writes OUT_DIR/<record>/try<N>/ (raw.npz etc.) and OUT_DIR/summary.json. Never use human-agent-00 (the user's copy)."""
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
from ballrain import instances  # noqa: E402
from ballrain.client import GameLauncher  # noqa: E402
from ballrain.dataset import record_trajectory, replay_record  # noqa: E402

instances.LAUNCH_RECIPE = instances.launch_direct
args = sys.argv[1:]
copy = "human-agent-01"
if "--copy" in args:
    i = args.index("--copy")
    copy = args[i + 1]
    del args[i:i + 2]
if copy == "human-agent-00":
    raise SystemExit("never human-agent-00 (the user's own copy)")
out = Path(args[0])
out.mkdir(parents=True, exist_ok=True)
res = []
for zp in args[1:]:
    zp = Path(zp)
    z = zipfile.ZipFile(zp)
    name = zp.stem.split("_")[0] + "_" + zp.stem.split("_")[1] + "_" + zp.stem.split("_")[2]
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    tasf = d / "round.tas"
    tasf.write_bytes(z.read("round.tas"))
    a = np.load(io.BytesIO(z.read("round.npz")))
    j = json.loads(z.read("round.json"))
    best = None
    for attempt in range(4):  # the retail ball-ball contact order differs per process: a mismatch gets a new process
        meta = replay_record(tasf, d, copy=copy, level=1, name=f"try{attempt}",
                             launcher=GameLauncher(copy, recipe=instances.launch_direct), trace=False)
        tr = record_trajectory(d / f"try{attempt}", 1)
        idx = {int(f): i for i, f in enumerate(tr["frames_done"])}
        fd, pos, found = a["frames_done"], a["ball_pos"], a["ball_found"]
        dev, n, first_bad = 0.0, 0, None
        for k in range(len(fd)):
            i = idx.get(int(fd[k]))
            if i is None or not found[k] or not np.isfinite(tr["pos"][i]).all():
                continue
            e = float(np.max(np.abs(tr["pos"][i] - pos[k])))
            n += 1
            if e > dev:
                dev = e
            if e > 1e-6 and first_bad is None:
                first_bad = int(fd[k])
        r = {"record": zp.name, "task": j["task"], "attempt": attempt, "frames_compared": n, "max_abs_dev": dev,
             "first_diff_frame": first_bad, "hs": meta["hs"], "hs_source": meta["hs_source"],
             "points_end": meta["hs_points_end"], "lives_end": meta["hs_lives_end"], "followers": meta["hs_followers"],
             "sr_ms": meta["sr_ms"], "levelfinish_frame": meta["levelfinish_frame"], "deaths": meta["deaths"],
             "end_reason": meta["end_reason"], "error": meta["error"]}
        print(json.dumps(r, ensure_ascii=False), flush=True)
        best = r
        if first_bad is None:
            break
    res.append(best)
(out / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
