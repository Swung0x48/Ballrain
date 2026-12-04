"""Rolling stock of hand-over prefixes for the play service (ballrain.play.server): requests never wait for a model run.

Every --every seconds, for each enabled task of runtime/play/tasks.json that has a "generate" block:
  "generate": {"ckpt": "@runtime/play/main_ckpt.txt",  # a file, a glob (newest match), or @<pointer file>
               "handover_s": 440, "policy_from": 968, "temperature": 1.0, "label": "hlw-64",
               "fresh": 10,        # keep this many never-served lives of recent checkpoints ready
               "fresh_window": 4000,  # "recent" = at most this many learner updates behind the current checkpoint
               "max_served": 3,    # retire a life after it was handed out this many times
               "max_lives": 30}    # at most this many lives in the index (oldest checkpoint retired first)
- generate up to --batch new lives (make_lives.policy_lives: the headless contact-pressure engine, ball order retail)
  while the task has fewer than "fresh" fresh lives (unserved, from a checkpoint within fresh_window updates of the
  current one); one engine at a time, tasks in turn;
- retire lives served max_served times, lives outside the window once "fresh" fresh ones exist, and beyond max_lives
  the oldest; never the last life of a task. After every task, board/buffer.json gets the ready stock per category. Retired entries leave index.json at once; their files move to <lives>/retired/
  after --grace seconds (a request that read the old index can still read the file).
Served counts come from the service's state.sqlite3 (table life_served), read only.

Start views (tasks.json "view_lives", ballrain.play.views: prefixes made under a turned camera): in a pass where no
task needed an ordinary life, each generating task's stock under each listed view is tended the same way, in
<dir>/<view>/<task id>, with the block's own "fresh" (4), "max_served" (3) and "max_lives" (12). These stocks are not
part of the buffer shown on the page.

    .venv/Scripts/python.exe tools/play/keeper.py [--every 60] [--once]
Log: runtime/play/keeper.log. Stop: by its PID (runtime/play/pids.txt).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sqlite3
import sys
import time
import traceback
from argparse import Namespace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_lives  # noqa: E402  (puts the repository root on sys.path)
from ballrain.play import views  # noqa: E402

DATA = REPO / "runtime/play"


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with (DATA / "keeper.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def current_ckpt(spec: str) -> Path | None:
    """spec: a checkpoint file, a glob (the newest match by mtime), or "@<file>": a pointer file whose first non-empty
    line is such a path or glob (runtime/play/main_ckpt.txt, rewritten by the main session at each main restart)."""
    if spec.startswith("@"):
        f = Path(spec[1:])
        f = f if f.is_absolute() else REPO / f
        try:
            spec = next(x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip())
        except (FileNotFoundError, StopIteration):
            return None
    p = Path(spec)
    p = p if p.is_absolute() else REPO / p
    if any(c in spec for c in "*?["):
        m = [Path(x) for x in glob.glob(str(p))]
        return max(m, key=lambda x: x.stat().st_mtime) if m else None
    return p if p.is_file() else None


def served_counts(lives_rel: str) -> dict:
    db = DATA / "state.sqlite3"
    if not db.is_file():
        return {}
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        return {r[0]: r[1] for r in con.execute("SELECT sha256, served FROM life_served WHERE lives = ?", (lives_rel,))}
    except sqlite3.OperationalError:  # no table yet
        return {}
    finally:
        con.close()


def write_index(d: Path, lives: list) -> None:
    tmp = d / "index.tmp"
    tmp.write_text(json.dumps(lives, indent=1), encoding="utf-8")
    tmp.replace(d / "index.json")


def sweep(d: Path, grace: float) -> None:
    """Move files of retired entries to retired/ after the grace period."""
    rp = d / "retired.json"
    pend = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
    keep = {}
    for f, t in pend.items():
        if time.time() - t >= grace:
            src = d / f
            if src.is_file():
                (d / "retired").mkdir(exist_ok=True)
                src.replace(d / "retired" / f)
        else:
            keep[f] = t
    rp.write_text(json.dumps(keep), encoding="utf-8")


def retire(d: Path, lives: list, gone: list, why: str) -> list:
    if not gone:
        return lives
    names = {x["file"] for x in gone}
    rest = [x for x in lives if x["file"] not in names]
    write_index(d, rest)
    rp = d / "retired.json"
    pend = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
    pend.update({f: time.time() for f in names})
    rp.write_text(json.dumps(pend), encoding="utf-8")
    log(f"{d.name}: retired {len(gone)} ({why}), {len(rest)} left")
    return rest


UPD_RE = re.compile(r"_(\d+)\.pt$")


def upd(name) -> int:
    """The learner update of a checkpoint file name (mt53-ckpt_197500.pt -> 197500); 0 when none (a TAS prefix)."""
    m = UPD_RE.search(str(name or ""))
    return int(m.group(1)) if m else 0


RATE_WINDOW_S = 1800
STATUS: dict = {}  # task id -> buffer status, written to runtime/play/board/buffer.json after every task


def write_buffer(tasks_t: dict) -> None:
    """The ready stock per category (HS01, ...): sum of min(fresh, target) over its generating tasks / sum of targets."""
    cats = {}
    for t in tasks_t["tasks"]:
        st = STATUS.get(t["id"])
        if not t.get("enabled", True) or not t.get("generate") or st is None:
            continue
        c = cats.setdefault(f"{t.get('goal')}{int(t.get('level', 1)):02d}", {"fresh": 0, "target": 0})
        c["fresh"] += min(st["fresh"], st["target"])
        c["target"] += st["target"]
    # generation rate: lives made in the last RATE_WINDOW_S (their .bin files' mtimes, retired ones included, so a
    # keeper restart does not reset it)
    now = time.time()
    made = 0
    for t in tasks_t["tasks"]:
        if t.get("generate"):
            d = DATA / t["lives"]
            for f in list(d.glob("*.bin")) + list((d / "retired").glob("*.bin")):
                try:
                    made += f.stat().st_mtime >= now - RATE_WINDOW_S
                except OSError:
                    pass
    rate = made / (RATE_WINDOW_S / 60.0)
    out = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "rate_per_min": round(rate, 2),
           "rate_window_min": RATE_WINDOW_S // 60, "categories": []}
    for k, v in cats.items():
        missing = v["target"] - v["fresh"]
        out["categories"].append({"id": k, "percent": round(100.0 * v["fresh"] / v["target"]) if v["target"] else 0,
                                  "eta_min": round(missing / rate, 1) if missing > 0 and rate > 0 else None, **v})
    bd = DATA / "board"
    bd.mkdir(parents=True, exist_ok=True)
    tmp = bd / "buffer.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    tmp.replace(bd / "buffer.json")


def tend(task: dict, batch: int, grace: float, view: str | None = None, vcfg: dict | None = None) -> int:
    """One pass over one task (view: over its stock of prefixes made under that start view, vcfg = the tasks.json
    "view_lives" block); returns the number of new lives generated.

    Fresh = never served and made from a checkpoint at most "fresh_window" learner updates behind the current one (the
    main session moves the pointer at every frozen checkpoint, minutes apart, so "only the current checkpoint" would
    never fill). Retire: served max_served times; once the task has "fresh" fresh lives, every life older than the
    window; always, beyond max_lives, the oldest first. Never the last life."""
    g = task["generate"]
    name = f"{task['id']}@{view}" if view else task["id"]
    d = views.stock_dir(DATA, vcfg, view, task["id"]) if view else (DATA / task["lives"]).resolve()
    d.mkdir(parents=True, exist_ok=True)
    sweep(d, grace)
    ck = current_ckpt(g["ckpt"])
    if ck is None:
        log(f"{name}: no checkpoint matches {g['ckpt']}")
        return 0
    idx = d / "index.json"
    lives = json.loads(idx.read_text(encoding="utf-8")) if idx.is_file() else []
    served = served_counts(views.stock_key(view, task["id"]) if view else task["lives"])
    n = lambda x: served.get(x["sha256"], 0)  # noqa: E731
    lim = vcfg if view else g
    lives = retire(d, lives, [x for x in lives if n(x) >= int(lim.get("max_served", 3))][: max(0, len(lives) - 1)],
                   "served out")
    cur_u, window = upd(ck.name), int(g.get("fresh_window", 4000))
    recent = lambda x: upd(x.get("ckpt")) >= cur_u - window  # noqa: E731
    fresh = [x for x in lives if recent(x) and n(x) == 0]
    want = int(vcfg.get("fresh", 4)) if view else int(g.get("fresh", 10))
    if len(fresh) >= want:
        old = [x for x in lives if not recent(x) and x.get("kind") == "policy"][: max(0, len(lives) - 1)]
        lives = retire(d, lives, old, f"older than {window} updates behind {ck.name}")
    cap = int(vcfg.get("max_lives", 12)) if view else int(g.get("max_lives", 30))
    if len(lives) > cap:  # oldest checkpoint first, then the most served
        lives = retire(d, lives, sorted(lives, key=lambda x: (upd(x.get("ckpt")), -n(x)))[: len(lives) - cap], f"over {cap}")
    fresh = [x for x in lives if recent(x) and n(x) == 0]
    if not view:  # the buffer on the page counts the ordinary stock only
        STATUS[task["id"]] = {"fresh": len(fresh), "target": want, "lives": len(lives), "ckpt": ck.name}
    if len(fresh) >= want:
        return 0
    k = min(batch, want - len(fresh))
    log(f"{name}: {len(fresh)}/{want} fresh lives (window {window} updates behind {ck.name}); generating {k}")
    a = Namespace(ckpt=ck, handover_s=float(g["handover_s"]), policy_from=int(g.get("policy_from", 968)),
                  lives=len(lives) + k, max_tries=4 * k + 4, temperature=float(g.get("temperature", 1.0)), seed=None,
                  hl_label=str(g.get("label", "hlw-64")), view=view)
    before = len(lives)
    try:
        make_lives.policy_lives(a, d)
    finally:  # the headless run dirs of this batch (frame logs, events): not needed once the lives are saved
        import shutil
        shutil.rmtree(REPO / "runtime/play/work" / d.name, ignore_errors=True)
    after = len(json.loads(idx.read_text(encoding="utf-8"))) if idx.is_file() else 0
    added = max(0, after - before)
    if not view:
        STATUS[task["id"]] = {"fresh": len(fresh) + added, "target": want, "lives": after, "ckpt": ck.name}
    log(f"{name}: +{after - before} lives ({after} in index)")
    return after - before


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=60.0)
    ap.add_argument("--batch", type=int, default=3, help="new lives per task per pass (tasks take turns)")
    ap.add_argument("--grace", type=float, default=600.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if sys.platform == "win32":  # below normal; the engines it starts inherit it (CreateProcess without a class flag)
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p  # a pseudo handle (-1): pointer-sized, not a 32-bit int
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
            log(f"warning: SetPriorityClass failed (error {ctypes.get_last_error()})")
    log(f"keeper start (every {a.every:g} s, batch {a.batch}, one engine at a time, below-normal priority)")
    while True:
        made = 0
        try:
            t = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
            for task in t["tasks"]:
                if task.get("enabled", True) and task.get("generate"):
                    try:
                        made += tend(task, a.batch, a.grace)
                        write_buffer(t)
                    except Exception as e:  # noqa: BLE001  (one task's failure does not stop the others)
                        log(f"{task['id']}: {type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
            vcfg = views.stock_config(t)
            if vcfg and not made:  # start views: only when the ordinary stock needed nothing in this pass
                todo = [(task, v) for task in t["tasks"] if task.get("enabled", True) and task.get("generate")
                        for v in vcfg["views"]]
                for task, v in todo:
                    try:
                        made += tend(task, a.batch, a.grace, v, vcfg)
                    except Exception as e:  # noqa: BLE001
                        log(f"{task['id']}@{v}: {type(e).__name__}: {e}")
                        log(traceback.format_exc(limit=4))
                    if made:  # one batch, then the ordinary stock gets its look again
                        break
        except Exception as e:  # noqa: BLE001
            log(f"pass failed: {type(e).__name__}: {e}")
        if a.once:
            break
        if not made:
            time.sleep(a.every)


if __name__ == "__main__":
    main()
