"""Table of an ownbeam run (docs/segsearch.md "主训练自己的状态"): per state the own time to SB, the best searched line,
and the end checks. Envelope at SB = the range over all own lines of this run (horizontal speed, height, heading of
the velocity, distance to the reference line), widened by a margin.
    python -m ballrain.segsearch.ownreport OUT [MIN_GAIN_FRAMES]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .ownline import ref_line

FPS = 264.0
END_DY = 0.1  # end height vs the life's own end (s450-740: 18/22 within it passed the hand-back, 4/27 beyond it)


def end_feats(pos, vel, rp) -> dict:
    p, v = np.asarray(pos, float), np.asarray(vel, float)
    r = rp.project(p, None, None)
    return dict(speed=float(np.linalg.norm(v[[0, 2]])), y=float(p[1]), heading=float(np.degrees(np.arctan2(v[0], v[2]))),
                lat=float(r["dist"]))


def envelope(states, rp, margin=dict(speed=0.05, y=0.5, heading=10.0, lat=0.5)) -> dict:
    F = [end_feats(s["own_end"]["pos"], s["own_end"]["vel"], rp) for s in states]
    env = {}
    for k in F[0]:
        a = np.array([f[k] for f in F])
        if k == "speed":
            env[k] = (a.min() * (1 - margin[k]), a.max() * (1 + margin[k]))
        elif k == "heading":
            c = np.degrees(np.arctan2(np.sin(np.radians(a)).mean(), np.cos(np.radians(a)).mean()))
            d = (a - c + 180) % 360 - 180
            env[k] = (c + d.min() - margin[k], c + d.max() + margin[k], c)
        else:
            env[k] = (a.min() - margin[k], a.max() + margin[k])
    return env


def inside(f, env) -> list:
    bad = []
    for k, rng in env.items():
        x = f[k]
        if k == "heading":
            x = rng[2] + ((x - rng[2] + 180) % 360 - 180)
        if not rng[0] <= x <= rng[1]:
            bad.append(k)
    return bad


def report(out: Path, min_gain: float = 0.15 * FPS) -> dict:
    out = Path(out)
    S = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "states").glob("*.json"))]
    ok = [s for s in S if "error" not in s]
    rp = ref_line()
    env = envelope(ok, rp)
    rows = []
    for s in ok:
        best = None
        for f in s["finals"]:
            fe = end_feats(f["pos"], f["vel"], rp)
            why = []
            if f["extra"] != s["own_extra"]:
                why.append(f"score balls {f['extra']}/{s['own_extra']}")
            if f["followers"] != s["own_followers"]:
                why.append(f"followers {f['followers']}/{s['own_followers']}")
            if abs(f["pos"][1] - s["own_end"]["pos"][1]) > END_DY:
                why.append(f"end height {f['pos'][1] - s['own_end']['pos'][1]:+.2f} vs own")
            if f["type"] != s["own_type"]:
                why.append("ball type")
            if not f.get("cold_same"):
                why.append("cold replay differs")
            why += [f"envelope {k}" for k in inside(fe, env)]
            if f["gain"] < min_gain:
                why.append(f"gain {f['gain']:.0f} < {min_gain:.0f}")
            cand = dict(gain=f["gain"], why=why, feats=fe)
            if best is None or (not why, f["gain"]) > (not best["why"], best["gain"]):
                best = cand
        rows.append(dict(run=s["run"], own=s["own_tb"], reached=bool(s["finals"]), gates=f"{len(s['hist'])}/{s['gates']}",
                         best=best, accepted=bool(best and not best["why"])))
    acc = [r for r in rows if r["accepted"]]
    gains = [r["best"]["gain"] for r in rows if r["best"]]
    summary = dict(states=len(S), errors=len(S) - len(ok), reached=sum(r["reached"] for r in rows), accepted=len(acc),
                   median_gain_accepted=float(np.median([r["best"]["gain"] for r in acc])) if acc else None,
                   median_gain_reached=float(np.median(gains)) if gains else None, envelope=env)
    (out / "report.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=1, default=float), encoding="utf-8")
    return dict(summary=summary, rows=rows)


if __name__ == "__main__":
    r = report(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 0.15 * FPS)
    s = r["summary"]
    print({k: v for k, v in s.items() if k != "envelope"})
    for row in sorted(r["rows"], key=lambda x: -(x["best"]["gain"] if x["best"] else -1e9)):
        b = row["best"]
        print(f"{row['run']}: own {row['own']:.0f}, gates {row['gates']}, "
              + (f"gain {b['gain']:+.0f} f, {'ACCEPT' if row['accepted'] else 'reject: ' + '; '.join(b['why'])}" if b else "no line at B"))
