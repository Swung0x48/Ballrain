"""Staged beam search from main's own states (docs/segsearch.md "主训练自己的状态"): one worker = one engine = one state at
a time. The state (an elite life at route s = SA, ownline.load_life) is restored by prefix replay and kept as a process
snapshot; every node of the beam is a snapshot too (only the current and the next gate's nodes are held).

Gates lie on the life's OWN continuation (its recorded keys from the state): a plane every `gate_every` frames of that
line through its position, normal along its motion, radius `radius`, and a crossing more than `dy` above / below the
gate centre does not count (no falling through a plane). The last gate is the own line's crossing of s = SB. Times to
beat are the own line's crossing times.

Expansion of a node: its continuation is the own keys from the own frame nearest to the node's position (aligned by
position, not by time), plain once, and `m - 1` times with 1 + Poisson(mean_edits) local edits (core.mutate) in the first
`window` frames. A rollout ends when it crosses the next gate, falls (BallOff / Dead / y below the floor), is more than
`slack` frames behind the own line at that gate, or runs out of keys. A branch also ends when it has fewer score-ball
pickups (ExtraPoint) than the own line had one gate earlier. Selection at each gate: the `k_speed` earliest, then
farthest-point spread in (position, velocity) up to `k`.

At the end: the earliest branches at the last gate are checked against the own line (same pickups, same followers,
same ball type) and against main's passing envelope at SB (speed, height, lateral distance and heading within the range
of the given own lines, with a margin), then replayed cold in a fresh process (identical crossing time and positions)."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import tas
from ..path import PathFollower
from .core import mutate
from .engine import END_EVENTS, PICKUPS, EngineSpec, default_engine, keys_to_frames
from .ownline import FOLLOW_KW, Life, cross_s, ref_line

EXTRA = [c for c, n in PICKUPS.items() if n == "ExtraPoint"][0]


@dataclass
class BeamConfig:
    sa: float = 450.0
    sb: float = 740.0
    gate_every: int = 132
    radius: float = 6.0
    radius_b: float = 8.0
    dy: float = 2.0
    k: int = 10
    k_speed: int = 3
    m: int = 12
    m_focus: int = 24
    focus: tuple = ((570.0, 690.0),)  # route ranges (s) with m_focus rollouts per node
    window: int = 132
    mean_edits: float = 1.5
    slack: float = 20.0
    seed: int = 0
    max_gain_check: int = 4  # branches at the last gate that get the end checks / cold replay
    end_dy: float = 0.1  # finals whose end height is within this of the own line's end come first (s450-740: 18/22 of those
                         # passed the hand-back, 4/27 of the rest)
    lookahead: int = 2  # gates driven past a crossing with the own keys (re-aligned by position at every gate) to score it
    miss_cost: float = 300.0  # score per lookahead gate not reached
    restore: str = "snapshot"  # snapshot: process snapshots (Windows, procsnap); cold: a new process per rollout, prefix = life + node keys


@dataclass
class Gate:
    t_own: float
    pos: np.ndarray
    normal: np.ndarray
    radius: float
    s: float

    def signed(self, p):
        return float((np.asarray(p, float) - self.pos) @ self.normal)


@dataclass
class BNode:
    keys: np.ndarray  # from the state
    t: float  # crossing time (frames after the state, fractional)
    pos: np.ndarray
    vel: np.ndarray
    extra: int  # ExtraPoint pickups so far
    picks: list = field(default_factory=list)  # (frame after the state, position) of each ExtraPoint / PreLifeUp event
    img: object = None
    parent: "BNode | None" = field(default=None, repr=False)
    cont: np.ndarray | None = field(default=None, repr=False)  # keys from the parent that made this node
    n_used: int = 0
    score: float = 0.0  # lookahead score (frames vs own at the last lookahead gate reached + miss_cost per gate missed)
    anchor: bool = False  # the own line itself (kept at every gate: the beam never ends slower than the own line)


class Engine:
    def __init__(self, eng: EngineSpec, label: str, work: Path):
        self.eng, self.label, self.work = eng, label, Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.s = None
        self.pids = []

    def boot(self, life: Life, extra_keys=None):
        from ..client import AgentSession, SessionConfig
        from ..headless import HeadlessLauncher
        if os.name == "nt":  # process snapshots (procsnap) exist only on Windows
            from .snapsession import SnapSession
        else:
            SnapSession = AgentSession
        self.close()
        fr = life.frames[:life.fa]
        if extra_keys is not None and len(extra_keys):
            fr = np.concatenate([fr, keys_to_frames(extra_keys, life.delta)])
        tas.save_raw(self.work / "prefix.bin", fr)
        s = SnapSession(SessionConfig(self.eng.level, self.work / "run", copy=self.label, prefix=self.work / "prefix.bin",
                                      events_txt=False, hello_timeout_s=120, obs_timeout_s=120),
                        HeadlessLauncher(binary=self.eng.binary, root=self.eng.root, socket="tcp", log=False,
                                         ball_order=life.ball_order))
        s.start()
        self.pids.append(s.handle.pid)
        with open(self.work.parent / f"pids-{self.label}.txt", "a") as f:
            f.write(f"{s.handle.pid}\n")
        if s.frames_done != len(fr):
            raise RuntimeError(f"prefix replay stopped at {s.frames_done}, expected {len(fr)}")
        self.s = s
        self.delta = life.delta
        return s

    def close(self):
        if self.s is not None:
            self.s.close(kill=True)
            self.s = None

    def ball(self):
        b = self.s.obs.ball
        return (np.asarray(b["pos"], float), np.asarray(b["speed"], float) + np.asarray(b["speed_change"], float),
                int(b["type"]))

    def step(self, keys):
        o = self.s.act(keys_to_frames(np.asarray(keys, np.uint32), self.delta))
        if o is None or o.ball is None:
            return None, ["engine_end"], 0
        ev = [int(c) for c in o.events["code"]]
        self.last_picks = [PICKUPS[c] for c in ev if c in PICKUPS]
        return o, [END_EVENTS[c] for c in ev if c in END_EVENTS], sum(1 for c in ev if c == EXTRA)


def own_line(e: Engine, life: Life, sb: float, radius_b: float, n_max: int = 6000) -> dict:
    """The life's own continuation from the loaded state to s = sb: t, pos, vel, s, extra pickups so far, end info."""
    rp = ref_line()
    fol = PathFollower(rp, **FOLLOW_KW)
    keys = life.frames["keys"][life.fa:life.fa + n_max].astype(np.uint32)
    p, v, ty = e.ball()
    r = fol.update(p, int(e.s.tracker.sector))
    T, P, V, S, D, X = [0], [p], [v], [r["s"]], [r["dist"]], [0]
    n, extra, picks = 0, 0, []
    while n < len(keys):
        o, ends, ex = e.step(keys[n:n + 2])
        n += 2
        if o is None or ends:
            raise RuntimeError(f"own line ended {ends} at {n}")
        extra += ex
        p, v, ty = e.ball()
        picks += [(n, p.tolist(), k) for k in e.last_picks]
        r = fol.update(p, int(e.s.tracker.sector))
        T.append(n); P.append(p); V.append(v); S.append(r["s"]); D.append(r["dist"]); X.append(extra)
        if S[-2] < sb <= S[-1] and D[-1] <= radius_b and D[-2] <= radius_b:
            break
    tb, i = cross_s(T, S, sb, D, radius_b)
    return dict(t=np.asarray(T, float), pos=np.asarray(P), vel=np.asarray(V), s=np.asarray(S), dist=np.asarray(D),
                extra=np.asarray(X), t_b=tb, i_b=i + 1, keys=keys, picks=picks, followers=int(e.s.tracker.followers()), type=ty,
                points=int(e.s.tracker.points))


def make_gates(own: dict, cfg: BeamConfig) -> list[Gate]:
    T, P = own["t"], own["pos"]
    out = []
    for tg in range(cfg.gate_every, int(own["t_b"]) - cfg.gate_every // 2, cfg.gate_every):
        i = int(np.searchsorted(T, tg))
        d = P[min(i + 2, len(P) - 1)] - P[max(i - 2, 0)]
        out.append(Gate(float(T[i]), P[i].copy(), d / max(np.linalg.norm(d), 1e-9), cfg.radius, float(own["s"][i])))
    i = own["i_b"]
    d = P[min(i + 2, len(P) - 1)] - P[max(i - 2, 0)]
    out.append(Gate(float(own["t_b"]), P[i].copy(), d / max(np.linalg.norm(d), 1e-9), cfg.radius_b, float(own["s"][i])))
    return out


def gate_cross(g: Gate, p0, p1, t0, t1, dy: float):
    a, b = g.signed(p0), g.signed(p1)
    if not (a < 0 <= b):
        return None
    w = -a / (b - a)
    q = p0 + w * (p1 - p0)
    if np.linalg.norm((q - g.pos)[[0, 2]]) > g.radius or abs(q[1] - g.pos[1]) > dy:
        return None
    return t0 + w * (t1 - t0)


def run_to_gate(e: Engine, node: BNode, cont, g: Gate, own_extra_needed: int, cfg: BeamConfig, y_floor: float):
    """From the loaded node state: step cont until gate g is crossed. Returns (crossing time or None, end, n_used,
    extra, pos, vel)."""
    p, v, _ = e.ball()
    t = node.t_frames
    extra = node.extra
    picks = list(node.picks)
    n = 0
    while n < len(cont):
        o, ends, ex = e.step(cont[n:n + 2])
        n += 2
        extra += ex
        if e.last_picks and o is not None and o.ball is not None:
            picks += [(t + n, np.asarray(o.ball["pos"], float).tolist(), k) for k in e.last_picks]
        e.picks_out = picks
        if o is None or ends:
            return None, ends[0] if ends else "engine_end", n, extra, p, v
        p1, v1, _ = e.ball()
        if p1[1] < y_floor:
            return None, "fell", n, extra, p1, v1
        tc = gate_cross(g, p, p1, t + n - 2, t + n, cfg.dy)
        if tc is not None:
            if extra < own_extra_needed:
                return None, "pickup", n, extra, p1, v1
            return tc, "gate", n, extra, p1, v1
        if t + n > g.t_own + cfg.slack:
            return None, "behind", n, extra, p1, v1
        p, v = p1, v1
    return None, "keys_end", n, extra, p, v


def lookahead(e: Engine, t_now: float, p, v, extra: int, gates, gi: int, own: dict, own_extra_at, cfg: BeamConfig,
              y_floor: float) -> float:
    """After crossing gates[gi] (session at frame t_now after the state): drive on with the own keys, re-aligned by
    position at the start and at every gate crossed, for cfg.lookahead gates. Score: frames vs own at the last gate
    reached (gates[gi] itself if none) + miss_cost per gate not reached."""
    last = (gi, None)
    H = min(cfg.lookahead, len(gates) - 1 - gi)
    for h in range(1, H + 1):
        g = gates[gi + h]
        L = int(g.t_own + cfg.slack - t_now) + 4
        if L <= 0:
            break
        L += L % 2
        keys = aligned_own_keys(own, p, t_now, L)
        n, tc = 0, None
        while n < len(keys):
            o, ends, ex = e.step(keys[n:n + 2])
            n += 2
            extra += ex
            if o is None or ends:
                break
            p1, v1, _ = e.ball()
            if p1[1] < y_floor:
                break
            tc = gate_cross(g, p, p1, t_now + n - 2, t_now + n, cfg.dy)
            p, v = p1, v1
            if tc is not None or t_now + n > g.t_own + cfg.slack:
                break
        t_now += n
        if tc is None or extra < own_extra_at[gi + h - 1]:
            break
        last = (gi + h, tc)
    gl, tl = last
    return (0.0 if tl is None else tl - gates[gl].t_own) + cfg.miss_cost * (H - (gl - gi))


def aligned_own_keys(own: dict, pos, t_now: float, length: int) -> np.ndarray:
    T, P = own["t"], own["pos"]
    lo, hi = np.searchsorted(T, t_now - 60), np.searchsorted(T, t_now + 500)
    hi = max(hi, lo + 1)
    i = lo + int(np.argmin(np.linalg.norm(P[lo:hi] - pos, axis=1)))
    f = int(T[i])
    k = own["keys"][f:f + length]
    if len(k) < length:
        k = np.r_[k, np.full(length - len(k), k[-1] if len(k) else 0, np.uint32)]
    return k.astype(np.uint32)


def spread_select(cands: list, k: int, k_speed: int) -> list:
    cands = sorted(cands, key=lambda c: (c.score, c.t))
    anchor = [c for c in cands if c.anchor][:1]
    cands = [c for c in cands if not c.anchor]
    k -= len(anchor)
    out = []
    for c in cands:  # drop near-duplicates
        if any(abs(c.t - o.t) < 0.5 and np.linalg.norm(c.pos - o.pos) < 0.05 for o in out):
            continue
        out.append(c)
    sel = out[:k_speed]
    rest = out[k_speed:]
    feat = lambda c: np.r_[c.pos / 1.0, c.vel / 4.0, [c.t / 20.0]]
    while rest and len(sel) < k:
        d = [min(np.linalg.norm(feat(c) - feat(s)) for s in sel) if sel else 0.0 for c in rest]
        sel.append(rest.pop(int(np.argmax(d))))
    return anchor + sel


def beam_state(life: Life, cfg: BeamConfig, label: str, work: Path, log=print, eng: EngineSpec | None = None) -> dict:
    from ..client import SessionError
    from ..transport import TransportError
    if os.name == "nt":
        from .procsnap import SnapshotError
    else:
        class SnapshotError(RuntimeError):
            pass
    # a refused load, or the engine dying (seen: access violations after thousands of loads, 2026-11-29): rebuild the
    # engine from the state and the current nodes' keys, drop the one rollout
    engine_errors = (SnapshotError, SessionError, TransportError, OSError, TimeoutError)
    rng = np.random.default_rng(cfg.seed + life.fa)
    crashes = []
    e = Engine(eng or default_engine(), label, Path(work) / label)
    t0 = time.perf_counter()
    n_roll = 0
    try:
        e.boot(life)
        cold = cfg.restore == "cold"
        root_img = None if cold else e.s.save()
        own = own_line(e, life, cfg.sb, cfg.radius_b)
        gates = make_gates(own, cfg)
        y_floor = float(own["pos"][:, 1].min()) - 10.0
        own_extra_at = [int(own["extra"][min(np.searchsorted(own["t"], g.t_own), len(own["t"]) - 1)]) for g in gates]
        root = BNode(np.zeros(0, np.uint32), 0.0, own["pos"][0], own["vel"][0], 0, img=root_img, anchor=True)
        root.t_frames = 0
        nodes = [root]
        hist = []

        def restore(nd):
            if cold:
                e.boot(life, nd.keys)
            else:
                e.s.load(nd.img)

        def rebuild(why):
            crashes.append(repr(why)[:120])
            log(f"{life.rid}: engine rebuilt after {why!r:.120}")
            if cold:
                return None
            e.boot(life)
            img = e.s.save()
            for nd in nodes:
                e.s.load(img)
                if len(nd.keys):
                    e.step(nd.keys)
                nd.img = e.s.save()
            return img

        for gi, g in enumerate(gates):
            need = own_extra_at[gi - 1] if gi > 0 else 0
            focus = any(lo <= g.s <= hi for lo, hi in cfg.focus)
            m = cfg.m_focus if focus else cfg.m
            L = int(g.t_own + cfg.slack - min(nd.t_frames for nd in nodes)) + 4
            L += L % 2
            cands = []
            for nd in nodes:
                base = (own["keys"][nd.t_frames:nd.t_frames + L].astype(np.uint32) if nd.anchor
                        else aligned_own_keys(own, nd.pos, nd.t_frames, L))
                for j in range(m):
                    cont = base if j == 0 else mutate(base, rng, cfg.window, 1 + rng.poisson(cfg.mean_edits))
                    n_roll += 1
                    try:
                        restore(nd)
                        tc, end, n, extra, p, v = run_to_gate(e, nd, cont, g, need, cfg, y_floor)
                        if tc is not None:
                            c = BNode(None, tc, p, v, extra, picks=e.picks_out, parent=nd, cont=cont, n_used=n,
                                      anchor=nd.anchor and j == 0)
                            c.t_frames = nd.t_frames + n
                            c.score = (tc - g.t_own) + (lookahead(e, c.t_frames, p, v, extra, gates, gi, own, own_extra_at,
                                                                  cfg, y_floor) if cfg.lookahead else 0.0)
                            cands.append(c)
                    except engine_errors as ex:
                        root_img = rebuild(ex)
            if not cands:
                hist.append(dict(gate=gi, s=g.s, own=g.t_own, best=None, n=0))
                log(f"{life.rid}: no branch crosses gate {gi} (s {g.s:.0f}); stop")
                break
            nodes_new = spread_select(cands, cfg.k, cfg.k_speed)
            for c in nodes_new:  # snapshot each kept branch at its crossing
                for attempt in range(0 if cold else 3):
                    try:
                        e.s.load(c.parent.img)
                        e.step(c.cont[:c.n_used])
                        c.img = e.s.save()
                        break
                    except engine_errors as ex:
                        if attempt == 2:
                            raise
                        root_img = rebuild(ex)
                c.keys = np.r_[c.parent.keys, c.cont[:c.n_used]].astype(np.uint32)
            for nd in nodes:
                nd.img = None
            nodes = nodes_new
            best = min(c.t for c in nodes)
            hist.append(dict(gate=gi, s=g.s, own=g.t_own, best=best, n=len(cands), best_score=min(c.score for c in nodes)))
            log(f"{life.rid}: gate {gi + 1}/{len(gates)} s {g.s:.0f}: {len(cands)} cross, best {best - g.t_own:+.1f} f vs own, "
                f"best score {min(c.score for c in nodes):+.1f} "
                f"(anchor {next((c.t for c in nodes if c.anchor), float('nan')) - g.t_own:+.1f}; {n_roll} rollouts, {time.perf_counter() - t0:.0f} s)")
        res = dict(run=life.rid, fa=life.fa, sa=cfg.sa, sb=cfg.sb, own_tb=own["t_b"], own_extra=int(own["extra"][own["i_b"]]),
                   own_followers=own["followers"], own_type=own["type"], gates=len(gates), hist=hist, rollouts=n_roll,
                   crashes=crashes,
                   wall=time.perf_counter() - t0, finals=[])
        if len(hist) == len(gates) and hist[-1]["best"] is not None:
            y_own = float(own["pos"][own["i_b"]][1])
            for c in sorted(nodes, key=lambda c: (abs(c.pos[1] - y_own) > cfg.end_dy, c.t))[:cfg.max_gain_check]:
                restore(c)
                p, v, ty = e.ball()
                res["finals"].append(dict(t_b=c.t, gain=own["t_b"] - c.t, keys=c.keys.tolist(), extra=c.extra, picks=c.picks,
                                          followers=int(e.s.tracker.followers()), type=ty, pos=p.tolist(), vel=v.tolist()))
        res["own_end"] = dict(pos=own["pos"][own["i_b"]].tolist(), vel=own["vel"][own["i_b"]].tolist(), n=int(own["t"][own["i_b"]]),
                              picks=[x for x in own["picks"] if x[0] <= own["t"][own["i_b"]]])
        # cold replay of the finals in a fresh process
        for f in res["finals"]:
            e.boot(life)
            k = np.asarray(f["keys"], np.uint32)
            o, ends, _ = e.step(k)
            p, v, ty = e.ball()
            f["cold_same"] = bool(not ends and np.array_equal(p, np.asarray(f["pos"])) and np.array_equal(v, np.asarray(f["vel"])))
        return res
    finally:
        e.close()


def _job(args):
    life, cfg, out, q = args
    label = q.get()
    try:
        out = Path(out)
        logf = open(out / f"log-{label}.txt", "a", encoding="utf-8")

        def log(m):
            logf.write(f"{time.strftime('%H:%M:%S')} {m}\n")
            logf.flush()
        try:
            r = beam_state(life, cfg, label, out / "work", log=log)
        except Exception as ex:  # noqa: BLE001
            import traceback
            log(traceback.format_exc())
            r = dict(run=life.rid, error=repr(ex)[:300])
        logf.close()
        (out / "states").mkdir(exist_ok=True)
        (out / "states" / f"{life.rid}.json").write_text(json.dumps(r, default=float), encoding="utf-8")
        return r
    finally:
        q.put(label)


def run(rids, cfg: BeamConfig, labels, out: Path, log=print):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from .ownline import load_life
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(len(labels), mp_context=ctx) as ex:
        done0 = {q.stem for q in (out / "states").glob("*.json")} if (out / "states").is_dir() else set()
        rids = [r for r in rids if r not in done0]
        lives = list(ex.map(load_life, rids, [cfg.sa] * len(rids)))
    done_runs = {q.stem for q in (out / "states").glob("*.json")} if (out / "states").is_dir() else set()
    if done_runs:  # resumable: states already written are kept
        lives = [lf for lf in lives if lf.rid not in done_runs]
    log(f"{len(lives)} lives loaded ({len(done_runs)} done before)")
    mgr = ctx.Manager()
    q = mgr.Queue()
    for lb in labels:
        q.put(lb)
    done = []
    with ProcessPoolExecutor(len(labels), mp_context=ctx) as ex:
        for r in ex.map(_job, [(lf, cfg, str(out), q) for lf in lives]):
            done.append(r)
            if "error" in r:
                log(f"{len(done)}/{len(lives)} {r['run']}: ERROR {r['error']}")
            else:
                f = r["finals"][0] if r["finals"] else None
                log(f"{len(done)}/{len(lives)} {r['run']}: own {r['own_tb']:.0f} f, "
                    + (f"best {f['t_b']:.0f} f (gain {f['gain']:+.0f}), extra {f['extra']}/{r['own_extra']}, followers "
                       f"{f['followers']}/{r['own_followers']}, cold {f['cold_same']}" if f else
                       f"stopped at gate {len(r['hist'])}/{r['gates']}") + f", {r['rollouts']} rollouts, {r['wall']:.0f} s")
    return done


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rids = [x.strip() for x in open(a.runs, encoding="utf-8") if x.strip()]
    if a.limit:
        rids = rids[:a.limit]
    c = json.loads(a.cfg)
    if "focus" in c:
        c["focus"] = tuple(tuple(x) for x in c["focus"])
    run(rids, BeamConfig(**c), a.labels.split(","), Path(a.out), log=lambda m: print(m, flush=True))
