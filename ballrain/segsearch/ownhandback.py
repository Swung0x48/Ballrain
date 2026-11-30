"""Hand-back test for lines found on main's own states (docs/segsearch.md "主训练自己的状态"): a frozen main checkpoint
drives on from the end state of a line (the life's frames up to its state + the line's keys, replayed as the env's
prefix with the life's own retail ball-order seed), with training-style counter randomisation and temperature 1, until
route s >= s_until, an episode end, or no 5-unit progress for 8 s. Run paired: the same seeds from the end state of the
life's own continuation and from the searched line's end state. Reported per try: result, the SR clock at s_until (same
clock for both: both start from the same life), and the route s reached.

Score / life balls taken before the hand-over are named like record_pickups does: the pickup event's ball position, the
nearest still-present item of that kind (ExtraPoint -> score ball, PreLifeUp -> life ball). Valid only before the first
盘点 of the stretch (its follower tally also fires ExtraPoint)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import tas
from .engine import keys_to_frames
from .ownline import ELITE, Life

COUNTER_RAND = {"lives": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], "sr_s": (0.0, 0.3), "points": (-2.0, 0.5)}


def pick_names(events, level: int = 1) -> list:
    """events: [(abs frame, pos, 'ExtraPoint' | 'PreLifeUp')] in order -> item names."""
    from ..pickups import _nearest, load
    items = load(level)
    got = []
    for _, pos, kind in events:
        n = _nearest(items, set(got), "point" if kind == "ExtraPoint" else "life", np.asarray(pos, float))
        if n is not None:
            got.append(n)
    return got


def life_events_before(life: Life) -> list:
    """The life's own pickup events before its state frame, with positions from its recorded trace."""
    meta = json.loads(next((ELITE / life.rid).glob("*.json")).read_text(encoding="utf-8"))
    out = []
    for e in meta["events"]:
        if e[1] in ("ExtraPoint", "PreLifeUp") and e[0] <= life.fa:
            i = min(int(np.searchsorted(life.trace_frame, e[0])), len(life.trace_frame) - 1)
            out.append((int(e[0]), life.trace_pos[i].tolist(), e[1]))
    return out


def handback(life: Life, keys, picks_after, ckpt: str, label: str, work: Path, seeds, s_until: float,
             stall_s: float = 8.0, max_steps: int = 8000) -> list:
    """keys: the line's keys from the state; picks_after: its pickup events [(frame after the state, pos, kind)]."""
    import sys
    import torch
    from .ownline import REPO
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    import eval_m2
    from .. import instances
    from ..env import BallanceEnv
    from ..train.ppo import ActorCritic, normalize
    from .engine import default_engine
    instances.LAUNCH_RECIPE = instances.launch_direct
    torch.set_num_threads(1)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    keys = np.asarray(keys, np.uint32)
    pf = work / "prefix.bin"
    tas.save_raw(pf, np.concatenate([life.frames[:life.fa], keys_to_frames(keys, life.delta)]))
    got = pick_names(life_events_before(life) + [(life.fa + f, p, k) for f, p, k in picks_after])
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    a = ck["args"]
    m = ActorCritic(ck["n_obs"], ck["n_act"], tuple(int(x) for x in a["hidden"].split(",")), a["activation"],
                    a.get("actor_heads", "single"))
    m.load_state_dict(ck["model"]); m.eval()
    rms = ck["rms"]
    eng = default_engine()
    cfg = eval_m2.build_env_config(ck, str(work / "env"), 0, 200000, backend="headless",
                                   headless={"binary": str(eng.binary), "root": str(eng.root), "ball_order": life.ball_order})
    cfg.copy = label; cfg.trace = False; cfg.prefix = str(pf); cfg.start_record = None
    env = BallanceEnv(cfg)

    def ps(start, env=env):
        if env.pickups and env.session is not None:
            env.pickups.start(env.session.tracker, got); env.session.tracker.pickups = env.pickups
    env._pickups_start = ps
    SL = env.fx.slices()
    out = []
    try:
        for seed in seeds:
            obs, info = env.reset(options={"new_process": True})
            if env.session.frames_done != life.fa + len(keys):
                raise RuntimeError(f"hand-over at {env.session.frames_done}, expected {life.fa + len(keys)}")
            gen = torch.Generator().manual_seed(int(seed))
            crng = np.random.default_rng(int(seed))
            crx = {}
            if "lives" in SL:
                crx[SL["lives"]] = ("set", float(crng.choice(COUNTER_RAND["lives"])))
            for k_ in ("sr_s", "points"):
                if k_ in SL:
                    crx[SL[k_]] = ("add", float(crng.uniform(*COUNTER_RAND[k_])))
            sr_at, res, mark, mt = None, "cap", -1e9, 0
            s_now = float(env.reward.s or 0.0)
            s0 = s_now
            for t in range(max_steps):
                s_now = float(env.reward.s or 0.0)
                if s_now >= s_until:
                    sr_at, res = info["sr_ms"], "ok"
                    break
                if s_now > mark + 5:
                    mark, mt = s_now, t
                elif t - mt > int(stall_s * 132):
                    res = "stall"
                    break
                o = np.array(obs, np.float32, copy=True)
                for s_, (op, v_) in crx.items():
                    o[s_] = v_ if op == "set" else o[s_] + v_
                with torch.no_grad():
                    act = int(m.act(normalize(o, rms), gen=gen)[0])
                obs, r, term, trunc, info = env.step(act)
                if term or trunc:
                    res = str(info.get("episode_end") or info.get("end"))
                    break
            out.append(dict(seed=int(seed), res=res, s0=round(s0, 2), s_end=round(s_now, 2),
                            sr_ms=None if sr_at is None else float(sr_at), points=int(env.session.tracker.points),
                            followers=int(env.session.tracker.followers()), lives=int(env.session.tracker.lives)))
    finally:
        env.close()
    return out


def paired(state_json: Path, ckpt: str, label: str, work: Path, n: int, s_until: float, which: int = 0) -> dict:
    """Paired hand-back for one ownbeam state: the own line's end state vs finals[which]'s, the same n seeds."""
    from .ownline import load_life
    st = json.loads(Path(state_json).read_text(encoding="utf-8"))
    life = load_life(st["run"], 450.0 if "sa" not in st else st["sa"])
    oe = st["own_end"]
    own_keys = life.frames["keys"][life.fa:life.fa + oe["n"]].astype(np.uint32)
    seeds = [1000 + i for i in range(n)]
    out = dict(run=st["run"], own=handback(life, own_keys, oe["picks"], ckpt, label, Path(work) / "own", seeds, s_until))
    if st["finals"]:
        f = st["finals"][which]
        out["found"] = handback(life, f["keys"], f["picks"], ckpt, label, Path(work) / "found", seeds, s_until)
        out["gain"] = f["gain"]
    return out


def _hb_job(args):
    sj, ckpt, out, n, s_until, q = args
    label = q.get()
    try:
        r = paired(Path(sj), ckpt, label, Path(out) / "hb-work" / label, n, s_until)
    except Exception as ex:  # noqa: BLE001
        r = dict(run=Path(sj).stem, error=repr(ex)[:300])
    finally:
        q.put(label)
    (Path(out) / "handback").mkdir(exist_ok=True)
    (Path(out) / "handback" / f"{Path(sj).stem}.json").write_text(json.dumps(r, default=float), encoding="utf-8")
    return r


def summarize(r: dict) -> dict:
    """Paired by seed: survival, and SR at s_until (found - own) over seeds where both arrived."""
    own = {x["seed"]: x for x in r.get("own", [])}
    fnd = {x["seed"]: x for x in r.get("found", [])}
    d = [(fnd[s]["sr_ms"] - own[s]["sr_ms"]) / 1000.0 for s in own if s in fnd and own[s]["sr_ms"] and fnd[s]["sr_ms"]]
    so = sum(x["res"] == "ok" for x in own.values())
    sf = sum(x["res"] == "ok" for x in fnd.values())
    mo = np.mean([x["sr_ms"] for x in own.values() if x["sr_ms"]]) / 1000 if so else None
    mf = np.mean([x["sr_ms"] for x in fnd.values() if x["sr_ms"]]) / 1000 if sf else None
    d = np.asarray(d)
    loo = max((np.delete(d, i).mean() for i in range(len(d))), default=None) if len(d) > 1 else None
    return dict(run=r["run"], gain_frames=r.get("gain"), n=len(own), ok_own=so, ok_found=sf, mean_own=mo, mean_found=mf,
                paired_mean=float(d.mean()) if len(d) else None, paired_median=float(np.median(d)) if len(d) else None,
                worst_leave_one_out=None if loo is None else float(loo),
                passed=bool(len(d) and sf >= so and d.mean() < 0 and loo is not None and loo < 0))


def batch(out: Path, ckpt: str, labels, n: int, s_until: float) -> list:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    sjs = [out / "states" / f"{r['run']}.json" for r in rep["rows"] if r["accepted"]]
    sjs = [s for s in sjs if not (out / "handback" / s.name).is_file()]  # resumable: done states are kept
    ctx = mp.get_context("spawn")
    q = ctx.Manager().Queue()
    for lb in labels:
        q.put(lb)
    res = []
    with ProcessPoolExecutor(len(labels), mp_context=ctx) as ex:
        for r in ex.map(_hb_job, [(str(s), ckpt, str(out), n, s_until, q) for s in sjs]):
            sm = summarize(r) if "error" not in r else dict(run=r["run"], error=r["error"])
            res.append(sm)
            print(json.dumps(sm, default=float), flush=True)
    allr = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "handback").glob("*.json"))]
    res = [summarize(r) if "error" not in r else dict(run=r["run"], error=r["error"]) for r in allr]
    (out / "handback.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "batch":
        batch(Path(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), int(sys.argv[5]), float(sys.argv[6]))
        raise SystemExit
    r = paired(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]))
    Path(sys.argv[4]).mkdir(parents=True, exist_ok=True)
    (Path(sys.argv[4]) / "handback.json").write_text(json.dumps(r, default=float), encoding="utf-8")
    for k in ("own", "found"):
        for x in r.get(k, []):
            print(k, x)
