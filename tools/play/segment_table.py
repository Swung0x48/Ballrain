"""Per-round segment times of uploaded play records (the player's part only), for comparing with main.

For every record in runtime/play/records.jsonl whose hand-over replay matched (round.json replay_matched), the ball
positions of round.npz are projected on the reference line (default benchmarks/refpaths-hs4741/L01.npz, the line main's
s uses) with ballrain.path.PathFollower; a mark s_k is reached at the first row whose s >= s_k, and its time is that
row's SR timer (sr_ms). A segment [s_k, s_k+1] gets a time when the player's part reaches both marks; the TAS column
is the reference line's own time between the marks (its t_ms).

    .venv/Scripts/python.exe tools/play/segment_table.py [--marks 440,530,...] [--out runtime/play/analysis]

Writes <out>/segments.csv (one row per round and segment) and <out>/segments.md (one line per round). Rows carry the
forum id, never the player's name.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
from ballrain.path import PathFollower, ReferencePath  # noqa: E402

MARKS = (440, 530, 740, 805, 1040, 1300, 1460, 1525, 1640, 1662, 1723, 1830, 1960, 2040, 2300, 2387)


def crossings(npz, path: ReferencePath, marks) -> tuple[dict, float]:
    """mark -> SR time (s) of its first crossing in this round; and the s at the hand-over."""
    fol = PathFollower(path)
    pos, found, sec, sr = npz["ball_pos"], npz["ball_found"], npz["sector"], npz["sr_ms"]
    s_max, s0, out = -1.0, None, {}
    for i in range(len(pos)):
        if not found[i] or not np.isfinite(pos[i]).all():
            continue
        r = fol.update(pos[i], int(sec[i]) if sec[i] > 0 else None)
        s = float(r["s"])
        if s0 is None:
            s0 = s
        if s > s_max:
            for m in marks:
                if s_max < m <= s and m not in out and m > s0 and np.isfinite(sr[i]):
                    out[m] = float(sr[i]) / 1000.0
            s_max = s
    return out, (s0 if s0 is not None else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "runtime/play")
    ap.add_argument("--path", type=Path, default=REPO / "benchmarks/refpaths-hs4741/L01.npz")
    ap.add_argument("--marks", default=",".join(str(m) for m in MARKS))
    ap.add_argument("--out", type=Path, default=REPO / "runtime/play/analysis")
    a = ap.parse_args()
    marks = sorted(float(x) for x in a.marks.split(","))
    path = ReferencePath.load(a.path)
    tas = {m: float(np.interp(m, path.cum, path.t_ms)) / 1000.0 for m in marks} if path.t_ms is not None else {}
    a.out.mkdir(parents=True, exist_ok=True)
    rows, lines = [], []
    tf = a.data / "tasks.json"
    goals = {t["id"]: t.get("goal") for t in json.loads(tf.read_text(encoding="utf-8"))["tasks"]} if tf.is_file() else {}
    for line in (a.data / "records.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        r["goal"] = r.get("goal") or goals.get(r.get("task"))  # records from before the goal field
        z = zipfile.ZipFile(a.data / r["file"])
        j = json.loads(z.read("round.json"))
        if not j.get("replay_matched"):
            continue
        npz = np.load(io.BytesIO(z.read("round.npz")))
        cross, s0 = crossings(npz, path, marks)
        segs = []
        for m0, m1 in zip(marks, marks[1:]):
            if m0 in cross and m1 in cross:
                t = cross[m1] - cross[m0]
                tt = (tas[m1] - tas[m0]) if tas else None
                segs.append((m0, m1, t, tt))
                rows.append({"time": r["time"], "forum_id": r["forum_id"], "task": r.get("task"), "goal": r.get("goal"),
                             "end": j.get("end"), "record": Path(r["file"]).name, "handover_s": round(s0, 1),
                             "s0": m0, "s1": m1, "seconds": round(t, 3), "tas_seconds": None if tt is None else round(tt, 3)})
        seg_txt = "  ".join(f"{m0:g}→{m1:g} {t:.2f}" + (f" (TAS {tt:.2f})" if tt is not None else "") for m0, m1, t, tt in segs)
        lines.append(f"- {r['time']} id {r['forum_id']} {r.get('task')} [{r.get('goal')}] {j.get('end')}, "
                     f"hand-over s {s0:.0f}: {seg_txt or '(no full segment)'}")
    with (a.out / "segments.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["time", "forum_id", "task", "goal", "end", "record", "handover_s", "s0", "s1",
                                          "seconds", "tas_seconds"])
        w.writeheader()
        w.writerows(rows)
    (a.out / "segments.md").write_text("# Play records: segment times (SR timer, s; player's part only)\n\n"
                                       f"Line: {a.path.name} in {a.path.parent.name}; marks {', '.join(f'{m:g}' for m in marks)}.\n\n"
                                       + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} matched rounds, {len(rows)} segments -> {a.out / 'segments.csv'}, {a.out / 'segments.md'}")


if __name__ == "__main__":
    main()
