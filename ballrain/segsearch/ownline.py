"""Segment search on main's own lives (2026-11-29, docs/segsearch.md "主训练自己的状态"): the start states are main's own
from-spawn lives (runtime/elite/<run>: the run's .tas from frame 0 and its retail ball-order seed), restored at route
position SA by prefix replay of that life's own frames, then kept as a process snapshot (SnapSession) for branching.
The time to beat is that life's own continuation (its recorded keys) from the same state to SB.

Route positions are arc lengths on main's reference line (benchmarks/refpaths-hs/L01.npz, the path the policy's
features use), projected with the same continuity rule (PathFollower, back 10, ahead 30, margin 20, reacquire 5) and the
tracker's sector. A crossing of SB counts only within `radius` of the line (no falling through the plane).

Controllers from a state (run on a worker, one engine per copy label):
  keys   a fixed key sequence (2-frame grain), e.g. the life's own continuation;
  pd     the 4740 TAS line aligned by route position (the TAS frame whose arc length is the ball's, `lead` frames ahead),
         its world push (the TAS keys under the TAS camera of that frame) plus kp * position error + kd * velocity error
         toward that TAS frame (horizontal), quantised to the arrow set whose summed push (key_push_dirs under the life's
         own camera) is nearest. Frames with Shift held (TAS camera turns) count as no push: ASSUMED (Shift + arrow turns
         the camera instead of pushing the ball; not checked on engine data here)."""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import tas
from ..path import PathFollower, ReferencePath
from .engine import END_EVENTS, PICKUPS, EngineSpec, default_engine, keys_to_frames

REPO = Path(__file__).resolve().parents[2]
ELITE = REPO / "runtime" / "elite"
REF_LINE = REPO / "benchmarks" / "refpaths-hs" / "L01.npz"
TAS40 = REPO / "runtime" / "datasets" / "tas-v1" / "HS01_4740_1_30_344"
FOLLOW_KW = dict(back=10.0, ahead=30.0, margin=20.0, reacquire=5.0)


def ref_line() -> ReferencePath:
    return ReferencePath.load(REF_LINE)


def track_s(rp: ReferencePath, pos, sectors=None) -> np.ndarray:
    """(s, dist) per position along rp with the policy's continuity rule."""
    f = PathFollower(rp, **FOLLOW_KW)
    out = []
    for i, p in enumerate(pos):
        r = f.update(p, None if sectors is None else int(sectors[i]))
        out.append((r["s"], r["dist"]))
    return np.asarray(out, float).reshape(-1, 2)


def cross_s(t, S, x, D=None, radius: float = 1e9):
    """First (fractional time, index) where S goes from < x to >= x with dist <= radius at both ends; None."""
    S = np.asarray(S, float)
    ok = (S[:-1] < x) & (S[1:] >= x)
    if D is not None:
        D = np.asarray(D, float)
        ok &= (D[:-1] <= radius) & (D[1:] <= radius)
    i = np.flatnonzero(ok)
    if not len(i):
        return None
    i = int(i[0])
    a = (x - S[i]) / max(S[i + 1] - S[i], 1e-9)
    return float(t[i] + a * (t[i + 1] - t[i])), i


@dataclass
class Life:
    rid: str
    frames: np.ndarray  # the run's whole frame log (delta, keys) from frame 0
    ball_order: str
    hs: int
    fa: int  # state frame: the first recorded block end at or after s >= SA
    sa: float
    trace_frame: np.ndarray = field(repr=False, default=None)  # replay_pos (block ends)
    trace_pos: np.ndarray = field(repr=False, default=None)

    @property
    def delta(self) -> float:
        return float(self.frames["delta"][self.fa])


def load_life(rid: str, sa: float, rp: ReferencePath | None = None) -> Life:
    d = ELITE / rid
    meta = json.loads(next(d.glob("*.json")).read_text(encoding="utf-8"))
    fr = tas.load_any(next(d.glob("*.tas")))
    q = np.load(d / "replay_pos.npz")
    F, P = q["frame"].astype(np.int64), q["pos"]
    f = PathFollower(rp or ref_line(), **FOLLOW_KW)
    for i, p in enumerate(P):
        if f.update(p, None)["s"] >= sa:
            break
    else:
        raise ValueError(f"{rid}: never reaches s {sa}")
    return Life(rid, fr, meta["ball_order"], int(meta.get("hs") or 0), int(F[i]), sa, F, P)


# ------------------------------------------------------------------------------------------ TAS reference (cams)
def tas_reference(out: Path, f_lo: int, f_hi: int, label: str, eng: EngineSpec | None = None) -> dict:
    """4740 from f_lo to f_hi stepped in 2-frame blocks with observations (ball order ckid: bit-exact TAS): per block end
    frame, pos, vel, camera matrix; cached in out."""
    out = Path(out)
    if out.is_file():
        z = np.load(out)
        return {k: z[k] for k in z.files}
    from ..client import SessionConfig
    from ..headless import HeadlessLauncher
    from .snapsession import SnapSession
    eng = eng or default_engine()
    f40 = tas.load_raw(TAS40 / "run" / "framelog.bin")
    work = out.parent / f"work-{label}"
    work.mkdir(parents=True, exist_ok=True)
    tas.save_raw(work / "prefix.bin", f40[:f_lo])
    s = SnapSession(SessionConfig(eng.level, work / "run", copy=label, prefix=work / "prefix.bin", events_txt=False,
                                  hello_timeout_s=120, obs_timeout_s=120),
                    HeadlessLauncher(binary=eng.binary, root=eng.root, socket="tcp", log=False, ball_order="ckid"))
    R = {"frame": [], "pos": [], "vel": [], "cam": [], "keys": []}
    try:
        o = s.start()
        k = f_lo
        while k < f_hi:
            o = s.act(f40[k:k + 2])
            k += 2
            b = o.ball
            R["frame"].append(k); R["pos"].append(np.asarray(b["pos"], float))
            R["vel"].append(np.asarray(b["speed"], float) + np.asarray(b["speed_change"], float))
            R["cam"].append(np.asarray(o.cams["cams"][0]["matrix"], float))
            R["keys"].append(int(f40["keys"][k - 2]))
    finally:
        s.close(kill=True)
    R = {k: np.asarray(v) for k, v in R.items()}
    R["s"] = track_s(ref_line(), R["pos"])[:, 0]
    np.savez_compressed(out, **R)
    return R


def push_of(keys: int, cam) -> np.ndarray:
    from ..env import ARROW_BITS, key_push_dirs
    if keys & tas.KEY_SHIFT:
        return np.zeros(3)  # ASSUMED: Shift + arrows turn the camera, no push
    d = key_push_dirs(cam)
    return sum((d[b] for b in ARROW_BITS if keys & b), np.zeros(3))


def quantise(F, cam) -> int:
    from ..env import ARROWS9
    best, bd = 0, float(np.linalg.norm(F[[0, 2]]))
    for k in ARROWS9[1:]:
        d = float(np.linalg.norm((F - push_of(k, cam))[[0, 2]]))
        if d < bd - 1e-9:
            best, bd = k, d
    return best


# ------------------------------------------------------------------------------------------------- worker
def _worker(conn, eng: EngineSpec, label: str, work: str, sb: float, radius: float, tasref_path: str):
    from ..client import SessionConfig
    from ..headless import HeadlessLauncher
    from .procsnap import SnapshotError
    from .snapsession import SnapSession
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    rp = ref_line()
    st = {"s": None, "img": None, "life": None, "rebuilds": 0}
    TR = dict(np.load(tasref_path)) if tasref_path else None

    def boot(life: Life):
        if st["s"] is not None:
            st["s"].close(kill=True)
        tas.save_raw(work / "prefix.bin", life.frames[:life.fa])
        s = SnapSession(SessionConfig(eng.level, work / "run", copy=label, prefix=work / "prefix.bin", events_txt=False,
                                      hello_timeout_s=120, obs_timeout_s=120),
                        HeadlessLauncher(binary=eng.binary, root=eng.root, socket="tcp", log=False, ball_order=life.ball_order))
        s.start()
        with open(work.parent / f"pids-{label}.txt", "a") as f:
            f.write(f"{s.handle.pid}\n")
        if s.frames_done != life.fa:
            raise RuntimeError(f"prefix replay stopped at {s.frames_done}, expected {life.fa}")
        st.update(s=s, img=s.save(), life=life)

    def load():
        try:
            st["s"].load(st["img"])
        except SnapshotError:
            st["rebuilds"] += 1
            boot(st["life"])

    def run(keys=None, pd=None, max_frames=3000, y_floor=-1e9):
        """From the loaded state: fixed keys or the pd controller, 2-frame blocks; stop at SB (crossed within radius),
        an end event, y < y_floor, the end of keys, or max_frames."""
        s, life = st["s"], st["life"]
        delta = life.delta
        fol = PathFollower(rp, **FOLLOW_KW)
        o = s.obs
        b = o.ball
        r0 = fol.update(np.asarray(b["pos"], float), int(s.tracker.sector))
        T, P, S, D, TY = [0], [np.asarray(b["pos"], float)], [r0["s"]], [r0["dist"]], [int(b["type"])]
        used, counts, end, j = [], {v: 0 for v in PICKUPS.values()}, "max_frames", None
        n = 0
        while n < max_frames:
            if keys is not None:
                if n >= len(keys):
                    end = "keys_end"
                    break
                blk = np.asarray(keys[n:n + 2], np.uint32)
            else:
                p = P[-1]
                v = np.asarray(o.ball["speed"], float) + np.asarray(o.ball["speed_change"], float)
                cam = np.asarray(o.cams["cams"][0]["matrix"], float)
                lo = 0 if j is None else max(j - 20, 0)
                cand = np.arange(lo, min(lo + 400, len(TR["s"])))
                j = int(cand[np.argmin(np.abs(TR["s"][cand] - S[-1]))])
                jj = min(j + pd.get("lead", 0) // 2, len(TR["s"]) - 1)
                F = (push_of(int(TR["keys"][jj]), TR["cam"][jj]) + pd["kp"] * (TR["pos"][jj] - p)
                     + pd["kd"] * (TR["vel"][jj] - v))
                F[1] = 0.0
                k = quantise(F, cam)
                blk = np.array([k, k], np.uint32)
            o = s.act(keys_to_frames(blk, delta))
            n += len(blk)
            used.extend(int(x) for x in blk)
            if o is None or o.ball is None:
                end = "engine_end"
                break
            b = o.ball
            p = np.asarray(b["pos"], float)
            r = fol.update(p, int(s.tracker.sector))
            T.append(n); P.append(p); S.append(r["s"]); D.append(r["dist"]); TY.append(int(b["type"]))
            ev = [int(c) for c in o.events["code"]]
            for c in ev:
                if c in PICKUPS:
                    counts[PICKUPS[c]] += 1
            ends = [END_EVENTS[c] for c in ev if c in END_EVENTS]
            if ends:
                end = ends[0]
                break
            if p[1] < y_floor:
                end = "fell"
                break
            if S[-2] < sb <= S[-1] and D[-1] <= radius and D[-2] <= radius:
                end = "B"
                break
            if s.ended:
                end = "engine_end"
                break
        tb = cross_s(T, S, sb, D, radius) if end == "B" else None
        tr = s.tracker
        return {"end": end, "t_b": None if tb is None else tb[0], "frames": n, "keys": np.asarray(used, np.uint32),
                "t": np.asarray(T), "pos": np.asarray(P), "s": np.asarray(S), "dist": np.asarray(D), "type": np.asarray(TY),
                "counts": counts, "points": int(tr.points), "followers": int(tr.followers()), "sector": int(tr.sector),
                "end_vel": (np.asarray(o.ball["speed"], float) + np.asarray(o.ball["speed_change"], float)).tolist()
                if o is not None and o.ball is not None else None}

    try:
        conn.send(("ready", label))
        while True:
            cmd, arg = conn.recv()
            if cmd == "life":
                boot(arg)
                conn.send(("ok", {"frames": int(st["s"].frames_done), "pos": np.asarray(st["s"].obs.ball["pos"], float).tolist(),
                                  "pid": st["s"].handle.pid}))
            elif cmd == "run":
                out = []
                for item in arg:
                    load()
                    out.append(run(**item))
                conn.send(("ok", out))
            elif cmd == "quit":
                break
    except Exception as e:  # noqa: BLE001
        import traceback
        conn.send(("error", traceback.format_exc()[-3000:]))
        raise
    finally:
        if st["s"] is not None:
            st["s"].close(kill=True)


class Pool:
    """One worker process (one engine) per copy label."""

    def __init__(self, labels, work: Path, sb: float, radius: float, tasref: Path | None, eng: EngineSpec | None = None):
        ctx = mp.get_context("spawn")
        self.w = []
        for lb in labels:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, eng or default_engine(), lb, str(Path(work) / lb), sb, radius,
                                                   str(tasref) if tasref else ""), daemon=True)
            p.start()
            self.w.append((lb, a, p))
        for lb, a, p in self.w:
            self._get(a)

    @staticmethod
    def _get(a):
        tag, v = a.recv()
        if tag == "error":
            raise RuntimeError(v)
        return v

    def map_lives(self, lives, jobs_for):
        """For each life: boot it on a free worker, run jobs_for(life) (list of run kwargs). Yields (life, boot, results)."""
        todo = list(lives)
        busy = {}
        idle = [x for x in self.w]
        while todo or busy:
            while todo and idle:
                lb, a, p = idle.pop()
                life = todo.pop(0)
                a.send(("life", life))
                busy[lb] = (a, p, life, "boot", None)
            from multiprocessing.connection import wait
            ready = wait([v[0] for v in busy.values()])
            for lb in [k for k, v in busy.items() if v[0] in ready]:
                a, p, life, phase, bt = busy.pop(lb)
                v = self._get(a)
                if phase == "boot":
                    a.send(("run", jobs_for(life)))
                    busy[lb] = (a, p, life, "run", v)
                else:
                    idle.append((lb, a, p))
                    yield life, bt, v

    def close(self):
        for lb, a, p in self.w:
            try:
                a.send(("quit", None))
            except Exception:  # noqa: BLE001
                pass
        for lb, a, p in self.w:
            p.join(timeout=30)


# ------------------------------------------------------------------------------------------------- step 0
def step0(rids, sa: float, sb: float, labels, out: Path, pd_grid, radius: float = 8.0, log=print) -> dict:
    """Per life: the state at sa restored (checked against the life's recorded positions), its own continuation twice
    (snapshot load identical?), then the TAS+PD seed for each gain set in pd_grid. Times are frames after the state."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rp = ref_line()
    t00 = time.perf_counter()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(len(labels) + 2, 10), mp_context=mp.get_context("spawn")) as ex:
        lives = list(ex.map(load_life, rids, [sa] * len(rids)))
    log(f"{len(lives)} lives loaded ({time.perf_counter() - t00:.0f} s)")
    TR = tas_reference(out / "tasref.npz", *pd_window(sa, sb, rp), labels[0])
    y_floor = float(TR["pos"][:, 1].min()) - 15.0
    pool = Pool(labels, out / "work", sb, radius, out / "tasref.npz")
    rows = []
    t0 = time.perf_counter()
    try:
        def jobs(life):
            own = life.frames["keys"][life.fa:life.fa + 6000].astype(np.uint32)
            js = [dict(keys=own, y_floor=y_floor, max_frames=6000), dict(keys=own, y_floor=y_floor, max_frames=6000)]
            js += [dict(pd=g, y_floor=y_floor, max_frames=6000) for g in pd_grid]
            return js
        for life, bt, res in pool.map_lives(lives, jobs):
            a, b = res[0], res[1]
            same = a["end"] == b["end"] and len(a["pos"]) == len(b["pos"]) and bool(np.array_equal(a["pos"], b["pos"]))
            # restore check: the life's own recorded block-end positions vs this replay at the same frames
            fr = life.fa + a["t"]
            m = np.isin(life.trace_frame, fr)
            idx = np.searchsorted(fr, life.trace_frame[m])
            dev = float(np.abs(life.trace_pos[m] - a["pos"][idx]).max()) if m.any() else None
            row = dict(run=life.rid, hs=life.hs, fa=life.fa, pos0=bt["pos"], own_end=a["end"], own_tb=a["t_b"],
                       own_counts=a["counts"], own_followers=a["followers"], snap_identical=same, restore_maxdev=dev,
                       pd=[dict(g=g, end=r["end"], t_b=r["t_b"], frames=r["frames"], counts=r["counts"],
                                followers=r["followers"], s_end=float(r["s"][-1]),
                                gain=None if r["t_b"] is None or a["t_b"] is None else a["t_b"] - r["t_b"])
                           for g, r in zip(pd_grid, res[2:])])
            rows.append(row)
            np.savez_compressed(out / f"tr_{life.rid}.npz", own_pos=a["pos"], own_t=a["t"],
                                **{f"pd{i}_pos": r["pos"] for i, r in enumerate(res[2:])},
                                **{f"pd{i}_keys": r["keys"] for i, r in enumerate(res[2:])})
            log(f"{len(rows)}/{len(lives)} {life.rid}: fa {life.fa}, own {a['end']} {a['t_b']}, snap same {same}, restore dev {dev}; "
                + "; ".join(f"pd{i} {p['end']} {p['t_b'] and round(p['t_b'], 1)} gain {p['gain'] and round(p['gain'], 1)}"
                            for i, p in enumerate(row["pd"])) + f" ({time.perf_counter() - t0:.0f} s)")
            (out / "step0.json").write_text(json.dumps(dict(sa=sa, sb=sb, radius=radius, pd_grid=pd_grid, rows=rows),
                                                       default=float, indent=0), encoding="utf-8")
    finally:
        pool.close()
    return dict(rows=rows)


def pd_window(sa: float, sb: float, rp: ReferencePath) -> tuple[int, int]:
    """4740 frames (even) from 300 frames before s=sa to 600 after s=sb (from the record's per-frame positions)."""
    z = np.load(TAS40 / "starts.npz")
    m = z["frames_done"] >= 936
    F, P = z["frames_done"][m], z["pos"][m]
    S = track_s(rp, P[::4])[:, 0]
    F4 = F[::4]
    a = int(F4[np.flatnonzero(S >= sa)[0]]) - 300
    b = int(F4[np.flatnonzero(S >= sb)[0]]) + 600
    return a - a % 2, b - b % 2


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["step0"])
    ap.add_argument("--sa", type=float, default=450.0)
    ap.add_argument("--sb", type=float, default=740.0)
    ap.add_argument("--runs", required=True, help="file with one run id per line")
    ap.add_argument("--labels", default="hl-44,hl-45,hl-46,hl-47")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pd", default='[{"kp":0.5,"kd":20,"lead":4}]')
    a = ap.parse_args()
    rids = [x.strip() for x in open(a.runs, encoding="utf-8") if x.strip()]
    step0(rids, a.sa, a.sb, a.labels.split(","), Path(a.out), json.loads(a.pd), log=lambda m: print(m, flush=True))
