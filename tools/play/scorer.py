"""Leaderboard scorer for the play service: verifies uploaded rounds by replaying them in our own retail copy and builds
the public board data (runtime/play/board/) that ballrain.play.server serves under /v1/rollingstart (pages: /rollingstart).

Every round in runtime/play/records.jsonl is scored once (board/scored.json keeps the outcome):
1. Trust checks on what the client uploaded: the first prefix_frames frames of round.tas must hash to the prefix the
   server handed out for that completion (completions.prefix_sha), apart from the one Shift + arrow frame of a start
   view the player chose (prefix_check); every frame's delta must be the 264 fps delta.
2. Replay round.tas in the retail copy runtime/play-score-00 (hidden, muted, below normal; made once from a source copy,
   default human-agent-01; never human-agent-00) with ballrain.dataset.replay_record, which reads the official
   end-screen HS (points, lives, followers). Verified = no replay error, every frame executed, and the ball position
   equal (<= 1e-9) at every row the client recorded with a ball (all of them compared). A difference: a new process
   (retail ball-ball contact order is per process), up to 3 tries.
3. Scores (HS, points, lives, followers, SR) come only from that replay, never from the client's round.json.
4. Ranked = verified, finished and played at speed 1 (client-reported, not tamper-proof); others stay in the history.

Outputs (whitelisted fields only, no paths, no IPs): board/rounds/<id>.json (trajectory of the whole run, the hand-over
index, speed, the player's keys, segment times with the TAS's own), board/tas/<id>.tas, board/index.json (tasks,
per-player best ranked round, history, reference rows from runtime/play/board_refs.json, players who did not opt out),
board/geom_l1.json (level outlines from the dashboard cache). The index is rebuilt every pass (opt-outs take effect
within a pass).

    .venv/Scripts/python.exe tools/play/scorer.py [--every 60] [--once]
Log: runtime/play/scorer.log.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shutil
import sqlite3
import sys
import time
import traceback
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

DATA = REPO / "runtime/play"
BOARD = DATA / "board"
COPY = "play-score-00"
DELTA = np.float32(3.7878787517547607)
MARKS = (440, 530, 740, 805, 1040, 1300, 1460, 1525, 1640, 1662, 1723, 1830, 1960, 2040, 2300, 2387)
ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
STEP = 4  # trajectory points every 4 frames (66 per second of game time)
OFFLINE_DIST = 19.0  # normal S2 ramp near s=1300 is ~16 m from the TAS jump line; true shortcuts/falls exceed 20 m or reacquire
TZ = "UTC-4"
HL_BIN_DEFAULT = REPO / "runtime/hl-win/bin-x86p2002f-pressure/BallanceMMOSimTool.exe"
HL_ROOT_DEFAULT = REPO / "runtime/hl-win/game"
USE_HEADLESS = True


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with (DATA / "scorer.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ensure_copy(source: Path) -> None:
    from ballrain import instances
    dst = instances.runtime_dir() / COPY
    if (dst / "Bin" / "Player.exe").is_file():
        return
    if "human-agent-00" in str(source):
        raise SystemExit("never copy from human-agent-00")
    log(f"making the scorer's game copy {COPY} from {source.name}")
    shutil.copytree(source, dst, ignore=shutil.ignore_patterns("*.log", "TASRecords", "probe"))


def db_rows(sql: str, args=()) -> list:
    con = sqlite3.connect(f"file:{(DATA / 'state.sqlite3').as_posix()}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


def _headless_launcher():
    """Return a SimTools HeadlessLauncher (ball_order='retail') if binary + game root exist, else None."""
    if not USE_HEADLESS:
        return None
    import os
    b = Path(os.environ.get("BALLRAIN_HL_BIN") or HL_BIN_DEFAULT)
    r = Path(os.environ.get("BALLRAIN_HL_ROOT") or HL_ROOT_DEFAULT)
    if b.is_file() and (r / "base.cmo").is_file():
        from ballrain.headless import HeadlessLauncher
        return HeadlessLauncher(binary=str(b), root=str(r), ball_order="retail")
    return None


def replay(tas_path: Path, work: Path, level: int, tries: int = 3):
    """(meta, trajectory, try index) of the first replay whose positions match, or of the last try.
    Tries SimTools headless (2002 physics, ball_order='retail') first for speed (~18 s vs 45-250 s) and
    zero graphics dependency; falls back to retail play-score-00 if headless is unavailable or diverges."""
    from ballrain import instances
    from ballrain.client import GameLauncher
    from ballrain.dataset import record_trajectory, replay_record
    hl = _headless_launcher()
    if hl is not None:
        meta = replay_record(tas_path, work, copy="hl-score-00", level=level, name="hl0", trace=False, launcher=hl)
        tr = record_trajectory(work / "hl0", level) if meta.get("error") is None else None
        yield (meta, tr, 0)
    instances.LAUNCH_RECIPE = instances.launch_direct
    off = 1 if hl is not None else 0
    for j in range(tries):
        meta = replay_record(tas_path, work, copy=COPY, level=level, name=f"try{j}", trace=False,
                             launcher=GameLauncher(COPY, recipe=instances.launch_direct))
        tr = record_trajectory(work / f"try{j}", level) if meta.get("error") is None else None
        yield (meta, tr, j + off)


TURN_FRAMES = 67  # the client's StartTurn: the Shift + arrow press of a chosen start view is at frame k - 67 or k - 66


def prefix_check(frames, k: int, prefix_sha: str):
    """Is frames[:k] the prefix the server handed out? Returns (ok, start view): (True, None) when it hashes to
    prefix_sha; (True, "L" | "R") when it does after undoing a start-view press of the client (0.1.24): exactly one
    frame, k - 67 or k - 66, holds Shift + one of left / right, and the handed-out prefix had that frame without
    Shift, with or without that arrow, with or without the opposite arrow (the client releases it for the frame).
    Anything else: (False, None)."""
    from ballrain import tas
    if len(frames) < k:
        return False, None
    pre = frames[:k].copy()
    if hashlib.sha256(tas.frames_to_bytes(pre)).hexdigest() == prefix_sha:
        return True, None
    for f in (k - TURN_FRAMES, k - TURN_FRAMES + 1):
        if f < 0:
            continue
        got = int(pre["keys"][f])
        if not got & tas.KEY_SHIFT:
            continue
        for view, a, b in (("L", tas.KEY_LEFT, tas.KEY_RIGHT), ("R", tas.KEY_RIGHT, tas.KEY_LEFT)):
            if not got & a or got & b:
                continue
            base = got & ~(tas.KEY_SHIFT | a)
            for cand in (base, base | a, base | b, base | a | b):
                pre["keys"][f] = cand
                if hashlib.sha256(tas.frames_to_bytes(pre)).hexdigest() == prefix_sha:
                    return True, view
        pre["keys"][f] = got
    return False, None


def second_press(frames, k: int, view) -> bool:
    """A 180 start view of the client (0.1.26): after the start-view press found by prefix_check (frame k - 67 or
    k - 66), the same Shift + arrow again 67 frames later, in the hand-over frame or the one after it."""
    from ballrain import tas
    if view not in ("L", "R"):
        return False
    a = tas.KEY_LEFT if view == "L" else tas.KEY_RIGHT
    want = tas.KEY_SHIFT | a
    for f in (k - TURN_FRAMES, k - TURN_FRAMES + 1):
        if f >= 0 and (int(frames["keys"][f]) & want) == want:
            g = f + TURN_FRAMES
            return g < len(frames) and (int(frames["keys"][g]) & (want | tas.KEY_LEFT | tas.KEY_RIGHT)) == want
    return False


def check_positions(tr, npz) -> tuple[int, int, float]:
    """(rows compared, rows the client recorded with a ball, max |difference|)."""
    idx = {int(f): i for i, f in enumerate(tr["frames_done"])}
    n = want = 0
    dev = 0.0
    for k in range(len(npz["frames_done"])):
        if not npz["ball_found"][k] or not np.isfinite(npz["ball_pos"][k]).all():
            continue
        want += 1
        i = idx.get(int(npz["frames_done"][k]))
        if i is None or not np.isfinite(tr["pos"][i]).all():
            continue
        n += 1
        dev = max(dev, float(np.max(np.abs(tr["pos"][i] - npz["ball_pos"][k]))))
    return n, want, dev


def segments(tr, k0: int, path) -> list:
    """Player-part segment times on the reference line (frames, then seconds at 264 fps), with the TAS's own time;
    offline = some projection in the segment lay farther than OFFLINE_DIST from the line or jumped (a shortcut)."""
    from ballrain.path import PathFollower
    fol = PathFollower(path)
    fd, P, sec = tr["frames_done"], tr["pos"], tr["sector"]
    s_max, cross, far = -1.0, {}, []
    s0 = None
    for i in range(len(fd)):
        if fd[i] < k0 or not np.isfinite(P[i]).all():
            continue
        r = fol.update(P[i], int(sec[i]) if sec[i] > 0 else None)
        s = float(r["s"])
        if s0 is None:
            s0 = s
        if r["dist"] > OFFLINE_DIST or r["mode"] in ("reacquire", "window_empty"):
            far.append(s)
        if s > s_max:
            for m in MARKS:
                if s_max < m <= s and m not in cross and m > s0:
                    cross[m] = int(fd[i])
            s_max = s
    tas = {m: float(np.interp(m, path.cum, path.t_ms)) / 1000.0 for m in MARKS} if path.t_ms is not None else {}
    out = []
    for m0, m1 in zip(MARKS, MARKS[1:]):
        if m0 in cross and m1 in cross:
            out.append({"s0": m0, "s1": m1, "t": round((cross[m1] - cross[m0]) * float(DELTA) / 1000.0, 3),
                        "tas": round(tas[m1] - tas[m0], 3) if tas else None,
                        "offline": any(m0 <= s <= m1 for s in far)})
    return out


def keys_rle(keys) -> list:
    """[[frame offset from the hand-over, key bits], ...] at each change (the player's part)."""
    out, last = [], None
    for i, k in enumerate(keys):
        k = int(k)
        if k != last:
            out.append([i, k])
            last = k
    return out


def score_one(r: dict, path, tasks: dict) -> dict:
    """Score one record; returns the scored.json entry (status + public round fields)."""
    from ballrain import tas
    rid = r["record_id"]
    z = zipfile.ZipFile(DATA / r["file"])
    j = json.loads(z.read("round.json"))
    npz = np.load(io.BytesIO(z.read("round.npz")))
    work = DATA / "board-work" / rid
    work.mkdir(parents=True, exist_ok=True)
    tasf = work / "round.tas"
    tasf.write_bytes(z.read("round.tas"))
    frames = tas.load(tasf)
    comp = db_rows("SELECT prefix_sha, stretch FROM completions WHERE completion_id = ?", (r["completion_id"],))
    k = int(j.get("handover_frame") or npz["frames_done"][0])
    base = {"id": rid, "status": "rejected"}
    if not comp:
        return {**base, "why": "unknown completion"}
    pref_ok, start_view = prefix_check(frames, k, comp[0]["prefix_sha"])
    if not pref_ok:
        return {**base, "why": "prefix differs from the hand-over the server gave"}
    if not np.all(frames["delta"] == DELTA):
        return {**base, "why": "frame deltas are not 264 fps"}
    task = tasks.get(r.get("task"), {})
    level = int(task.get("level", 1))
    best = None
    for meta, tr, t_i in replay(tasf, work, level):
        if tr is None:
            if best is None:
                best = (meta, tr, t_i, (0, 1, float("inf")))
            continue
        chk = check_positions(tr, npz)
        if best is None or best[1] is None or chk[2] < best[3][2]:
            best = (meta, tr, t_i, chk)
        if chk[0] == chk[1] and chk[2] <= 1e-9 and meta.get("executed_frames") == len(frames):
            break
    meta, tr, t_i, (n, want, dev) = best
    if tr is None and (meta.get("executed_frames") or 0) == 0:
        raise RuntimeError(f"replay infrastructure error (will retry): {meta.get('error')}")
    verified = (tr is not None and meta.get("error") is None and meta.get("executed_frames") == len(frames)
                and n == want and dev <= 1e-9)
    goal = r.get("goal") or task.get("goal")
    finished = meta.get("levelfinish_frame") is not None
    speed = float(j.get("speed", 1.0))
    entry = {"id": rid, "status": "verified" if verified else "unverified", "time": r["time"], "forum_id": int(r["forum_id"]),
             "task": r.get("task"), "goal": goal, "end": "过关" if finished else end_name(j.get("end")),
             "finished": finished, "speed": speed, "ranked": bool(verified and finished and speed == 1.0),
             "hs": meta.get("hs") if finished else None, "points": meta.get("hs_points_end") if finished else None,
             "lives": meta.get("hs_lives_end") if finished else None,
             "followers": meta.get("hs_followers") if finished else None,
             "sr": round(meta["sr_ms"] / 1000.0, 3) if finished and meta.get("sr_ms") else None,
             "handover_frame": k, "handover_sr": round(float(npz["sr_ms"][0]) / 1000.0, 3),
             "player_frames": int(len(frames) - k),
             "replay": {"compared": n, "of": want, "max_dev": dev, "try": t_i, "backend": meta.get("backend")}}
    if start_view:
        entry["start_view"] = "B" if second_press(frames, k, start_view) else start_view
    if entry["sr"] is not None:
        entry["player_s"] = round(entry["sr"] - entry["handover_sr"], 3)
    else:
        entry["player_s"] = round(entry["player_frames"] * float(DELTA) / 1000.0, 3)
    if tr is not None:
        fd, P = tr["frames_done"], tr["pos"]
        ok = np.isfinite(P).all(1)
        sel = np.flatnonzero(ok)
        sel = sel[(fd[sel] % STEP == 0) | (fd[sel] == k)]
        pts = P[sel]
        t = fd[sel] * float(DELTA) / 1000.0
        dxz = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 2]))
        sp = np.concatenate([[0.0], dxz / np.maximum(np.diff(t), 1e-6)])
        ki = int(np.searchsorted(fd[sel], k))
        entry["traj"] = {"step_frames": STEP, "frame0": int(fd[sel][0]) if len(sel) else 0,
                         "f": [int(x) for x in fd[sel]], "x": [round(float(v), 2) for v in pts[:, 0]],
                         "y": [round(float(v), 2) for v in pts[:, 1]], "z": [round(float(v), 2) for v in pts[:, 2]],
                         "speed": [round(float(v), 2) for v in sp], "handover_index": ki}
        entry["segments"] = segments(tr, k, path) if level == 1 else []
    keys = frames["keys"][k:]
    entry["keys"] = keys_rle(keys)
    shutil.copyfile(tasf, BOARD / "tas" / f"{rid}.tas")
    shutil.rmtree(work, ignore_errors=True)  # the replay dirs (raw observations) are not kept
    return entry


END_NAMES = {"BallOff": "掉落", "LevelFinish": "过关", "GameOver": "游戏结束", "restart": "重来", "quit": "退出"}


def end_name(e) -> str:
    e = str(e or "")
    if e.startswith("game_lost") or e.startswith("ended"):
        return "游戏关闭"
    return END_NAMES.get(e, e or "?")


_SEG_CACHE: dict[str, tuple[int, list]] = {}


def _round_segments(rid: str) -> list:
    p = BOARD / "rounds" / f"{rid}.json"
    try:
        st = p.stat()
    except OSError:
        return []
    cached = _SEG_CACHE.get(rid)
    if cached is not None and cached[0] == st.st_mtime_ns:
        return cached[1]
    try:
        segs = json.loads(p.read_text(encoding="utf-8")).get("segments") or []
    except Exception:  # noqa: BLE001
        segs = []
    _SEG_CACHE[rid] = (st.st_mtime_ns, segs)
    return segs


def _f1_segments(rounds: list, spots: dict) -> tuple[dict, dict]:
    """Compute F1-style overall best (purple) and personal best (green) per segment & category."""
    # cat -> {"overall": {seg_key: {t, id, forum_id}}, "players": {fid_str: {seg_key: {t, id}}}}
    by_cat: dict[str, dict] = {}
    round_segs: dict[str, list] = {}
    for e in rounds:
        rid = e.get("id")
        if not rid:
            continue
        segs = _round_segments(rid)
        if not segs:
            continue
        round_segs[rid] = segs
        if e.get("status") != "verified" or e.get("speed") != 1.0:
            continue
        if e.get("finished") and e.get("goal") == "HS" and (e.get("hs") or 0) < 4500:
            continue  # skip death / missed-pickup non-HS runs so they don't steal HS purple sectors
        cat = spots.get(e.get("task"), {}).get("category")
        if not cat:
            continue
        rec = by_cat.setdefault(cat, {"overall": {}, "players": {}})
        fid = int(e["forum_id"])
        pbest = rec["players"].setdefault(str(fid), {})
        for g in segs:
            if g.get("offline") or g.get("t") is None:
                continue
            k = f"{g['s0']}-{g['s1']}"
            t = float(g["t"])
            ov = rec["overall"].get(k)
            if ov is None or t < ov["t"]:
                rec["overall"][k] = {"t": round(t, 3), "id": rid, "forum_id": fid}
            pb = pbest.get(k)
            if pb is None or t < pb["t"]:
                pbest[k] = {"t": round(t, 3), "id": rid}

    f1_by_round: dict[str, list] = {}
    for e in rounds:
        rid = e.get("id")
        segs = round_segs.get(rid)
        if not segs:
            continue
        cat = spots.get(e.get("task"), {}).get("category")
        rec = by_cat.get(cat) if cat else None
        elig = (e.get("status") == "verified" and e.get("speed") == 1.0 and rec is not None
                and not (e.get("finished") and e.get("goal") == "HS" and (e.get("hs") or 0) < 4500))
        pbest = rec["players"].get(str(int(e["forum_id"])), {}) if elig else {}
        strip = []
        for g in segs:
            k = f"{g['s0']}-{g['s1']}"
            lbl = f"{g['s0']}→{g['s1']}"
            t = g.get("t")
            if g.get("offline") or t is None or not elig:
                code = "O"
            else:
                ov = rec["overall"].get(k)
                pb = pbest.get(k)
                if ov is not None and float(t) <= ov["t"] + 0.0005:
                    code = "P"
                elif pb is not None and float(t) <= pb["t"] + 0.0005:
                    code = "G"
                else:
                    code = "Y"
            strip.append([lbl, code, round(float(t), 2) if t is not None else None])
        f1_by_round[rid] = strip
    return by_cat, f1_by_round


def build_index(scored: dict, tasks_t: dict) -> dict:
    players = {}
    for a in db_rows("SELECT forum_id, username, nickname, leaderboard FROM accounts"):
        if a["leaderboard"]:
            players[int(a["forum_id"])] = {"forum_id": int(a["forum_id"]), "username": a["username"],
                                           "nickname": a["nickname"]}
    refs_f = DATA / "board_refs.json"
    refs = json.loads(refs_f.read_text(encoding="utf-8")) if refs_f.is_file() else {}
    rounds = [e for e in scored.values() if e.get("status") in ("verified", "unverified") and e["forum_id"] in players]
    # boards per category (goal + level: HS01, SR01, ...), as players choose; each round names its hand-over spot
    spots = {t["id"]: {"name": t["name"], "category": f"{t.get('goal')}{int(t.get('level', 1)):02d}",
                       "where": t.get("where", "")} for t in tasks_t["tasks"]}
    seg_best_by_cat, f1_by_round = _f1_segments(rounds, spots)
    cats = {}
    for t in tasks_t["tasks"]:
        c = spots[t["id"]]["category"]
        if c not in cats and (t.get("enabled", True) or any(e["task"] == t["id"] for e in rounds)):
            cats[c] = {"id": c, "name": c, "goal": t.get("goal"), "level": int(t.get("level", 1)), "rounds": []}
    for e in rounds:
        c = spots.get(e["task"], {}).get("category")
        if c in cats and e["ranked"]:
            cats[c]["rounds"].append(e)
    tasks = []
    for c in cats.values():
        g, best = c["goal"], {}
        for e in c.pop("rounds"):
            key = (-(e["hs"] or 0), e["sr"] or 1e9) if g == "HS" else (e["sr"] or 1e9, -(e["hs"] or 0))
            if e["forum_id"] not in best or key < best[e["forum_id"]][0]:
                best[e["forum_id"]] = (key, e)
        c["where"] = ""
        c["board"] = [summary(e, f1_by_round) for _, e in sorted(best.values(), key=lambda x: x[0])]
        c["refs"] = refs.get(c["id"], refs.get(g, []))
        c["seg_best"] = seg_best_by_cat.get(c["id"], {"overall": {}, "players": {}})
        tasks.append(c)
    history = [summary(e, f1_by_round) for e in sorted(rounds, key=lambda e: e["time"], reverse=True)]
    return {"version": 2, "updated": time.strftime("%Y-%m-%d %H:%M"), "tz": TZ, "tasks": tasks,
            "spots": {k: {"name": v["name"], "category": v["category"]} for k, v in spots.items()},
            "players": list(players.values()), "history": history}


def summary(e: dict, f1_by_round: dict | None = None) -> dict:
    keys = ("id", "time", "forum_id", "task", "goal", "end", "finished", "ranked", "status", "speed", "hs", "sr",
            "handover_sr", "player_s", "points", "lives", "followers")
    out = {k: e.get(k) for k in keys}
    if f1_by_round is not None and e.get("id") in f1_by_round:
        out["f1"] = f1_by_round[e["id"]]
    return out


PUBLIC_ROUND = ("id", "time", "forum_id", "task", "goal", "end", "finished", "ranked", "status", "speed", "hs", "points",
                "lives", "followers", "sr", "handover_frame", "handover_sr", "player_frames", "player_s", "traj",
                "segments", "keys")


def leak_scan(obj) -> None:
    s = json.dumps(obj, ensure_ascii=False)
    for needle in (str(Path.home()), str(REPO), Path.home().name, "\\\\", "192.168."):
        if needle and needle.lower() in s.lower():
            raise RuntimeError(f"board data would publish {needle!r}")


def write_json(p: Path, obj) -> None:
    leak_scan(obj)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p)


def one_pass(path) -> int:
    for d in ("rounds", "tas"):
        (BOARD / d).mkdir(parents=True, exist_ok=True)
    geom = REPO / "runtime/dashboard/cache/geom_HS01_4740_1_30_344_v2.json"
    if geom.is_file() and not (BOARD / "geom_l1.json").is_file():
        shutil.copyfile(geom, BOARD / "geom_l1.json")
    sf = BOARD / "scored.json"
    scored = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {}
    tasks_t = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in tasks_t["tasks"]}
    n = 0
    recs = [json.loads(x) for x in (DATA / "records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    for r in recs:
        rid = r["record_id"]
        if rid in scored or not ID_RE.match(rid):
            continue
        try:
            e = score_one(r, path, tasks)
        except Exception as ex:  # noqa: BLE001  (logged; retried next pass)
            log(f"{rid}: {type(ex).__name__}: {ex}\n{traceback.format_exc(limit=4)}")
            continue
        if e["status"] in ("verified", "unverified"):
            write_json(BOARD / "rounds" / f"{rid}.json", {k: e.get(k) for k in PUBLIC_ROUND})
        scored[rid] = {k: v for k, v in e.items() if k not in ("traj", "keys", "segments")}
        sf.write_text(json.dumps(scored, ensure_ascii=False, indent=0), encoding="utf-8")
        write_json(BOARD / "index.json", build_index(scored, tasks_t))
        log(f"{rid}: {e['status']}{' (' + e['why'] + ')' if e.get('why') else ''} {r.get('task')} "
            f"hs {e.get('hs')} sr {e.get('sr')} replay {e.get('replay')}")
        n += 1
    write_json(BOARD / "index.json", build_index(scored, tasks_t))
    return n


def main():
    global USE_HEADLESS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=float, default=60.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--retail-only", action="store_true", help="skip SimTools headless and always use retail copy")
    ap.add_argument("--source-copy", type=Path, default=REPO / "runtime/human-agent-01")
    ap.add_argument("--path", type=Path, default=REPO / "benchmarks/refpaths-hs4741/L01.npz")
    a = ap.parse_args()
    USE_HEADLESS = not a.retail_only
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # below normal; the game copies it starts inherit it
    import os
    os.environ.pop("BALLRAIN_VISIBLE", None)  # hidden, muted games (nofocus launcher: never takes the foreground)
    os.environ.pop("BALLRAIN_AUDIO", None)
    ensure_copy(a.source_copy)
    from ballrain.path import ReferencePath
    path = ReferencePath.load(a.path)
    mode = "headless-first + retail-fallback" if _headless_launcher() is not None else f"retail-only ({COPY})"
    log(f"scorer start ({mode}, every {a.every:g} s)")
    while True:
        try:
            one_pass(path)
        except Exception as e:  # noqa: BLE001
            log(f"pass failed: {type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
        if a.once:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
