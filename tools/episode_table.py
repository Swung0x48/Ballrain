"""Per-branch table of a training run's lives that started from spawn (skills/training-monitor).

    uv run python tools/episode_table.py runtime/m2-train-mac/r10/episodes.1.csv --branch mt54:197638 --branch mt55:220000
    uv run python tools/episode_table.py <episodes.csv> --last 2000          # the last 2000 learner updates

A branch NAME:LO[:HI] takes the lives of updates LO < update <= HI (HI: the next branch's LO, else open). Lives that
started at frame <= --spawn-max (default 1000: the level load and the first TAS frames) count as from spawn; the table
also splits them into level-load starts (start_frame 0) and early TAS hand-overs. Per group: lives, finishes, finish
rate, sector 1-4 split medians and p10 (seconds, from the splits column of finishing lives), SR median / median of the
fastest 10% / best (sr_ms_end), HS median and the five best (HS = points_end + 200 lives_end + 100
+ 2 r_pickup_followers_finish).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys

SECTORS = (2, 3, 4, 99)  # the split entry is keyed by the sector reached; 99 = the level finish (sector 4's time)


def p10(v):
    v = sorted(v)
    return round(v[max(0, len(v) // 10 - 1)], 2) if v else None


def hs(x) -> float:
    return (float(x["points_end"] or 0) + 200 * float(x["lives_end"] or 0) + 100
            + 2 * float(x.get("r_pickup_followers_finish") or 0))


def table(name: str, lives: list[dict]) -> None:
    if not lives:
        print(f"{name}: none")
        return
    fin = [x for x in lives if x["finish"] == "True"]
    sp = {k: [] for k in SECTORS}
    for x in fin:
        for e in json.loads(x["splits"] or "[]"):
            if int(e[0]) in sp:
                sp[int(e[0])].append(float(e[1]))
    srs = sorted(float(x["sr_ms_end"]) / 1000 for x in fin if x["sr_ms_end"])
    h = sorted(hs(x) for x in fin)
    n = max(1, len(srs) // 10)
    med = [round(st.median(sp[k]), 2) if sp[k] else None for k in SECTORS]
    print(f"{name}: lives {len(lives)} fin {len(fin)} ({100 * len(fin) / len(lives):.1f}%) "
          f"sector med {med} p10 {[p10(sp[k]) for k in SECTORS]} "
          f"SR med {round(st.median(srs), 2) if srs else None} top10% {round(st.median(srs[:n]), 2) if srs else None} "
          f"best {round(srs[0], 3) if srs else None} HS med {st.median(h) if h else None} top {h[-5:]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--branch", action="append", default=[], help="NAME:LO[:HI] (updates LO < u <= HI)")
    ap.add_argument("--last", type=int, default=0, help="one branch: the last N updates in the file")
    ap.add_argument("--spawn-max", type=int, default=1000)
    a = ap.parse_args(argv)
    csv.field_size_limit(10 ** 9)
    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(float(r["start_frame"] or 0)) <= a.spawn_max]
    if not rows:
        print("no lives from spawn")
        return 1
    umax = max(int(r["update"]) for r in rows)
    spans = []
    if a.last:
        spans.append((f"last {a.last}", umax - a.last, umax))
    parsed = [(b.split(":")[0], int(b.split(":")[1]), int(b.split(":")[2]) if b.count(":") >= 2 else None)
              for b in a.branch]
    parsed.sort(key=lambda t: t[1])
    for i, (name, lo, hi) in enumerate(parsed):
        if hi is None:
            hi = parsed[i + 1][1] if i + 1 < len(parsed) else umax
        spans.append((name, lo, hi))
    if not spans:
        spans.append(("all", -1, umax))
    for name, lo, hi in spans:
        lives = [r for r in rows if lo < int(r["update"]) <= hi]
        table(f"{name} (u{lo + 1}-{hi}) all", lives)
        table(f"{name} load", [r for r in lives if int(float(r["start_frame"] or 0)) == 0])
        table(f"{name} early TAS", [r for r in lives if int(float(r["start_frame"] or 0)) > 0])
    print(f"newest update in the file: {umax}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
