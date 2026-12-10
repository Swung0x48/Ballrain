"""Demonstration rows from accepted own-state lines (docs/segsearch.md "主训练自己的状态"), built like the elite rows
(runtime/ops/elite_demo.py build): the env hands over where the life itself started (the 4740 record at the life's own
start frame, or the level start) with the life's own retail ball-order seed, then the life's frames up to its state and
the accepted line's keys after it are fed in blocks of one agent decision. Only blocks from the state on become rows:
the observation exactly as the env computes it (features, pickups, own camera, collect-invisible points) and the label =
the world action nearest to the held arrows (build_demo.world_action). Paused / no-control / no-camera blocks are skipped.
Each row gets one counter-randomised copy (training-style: lives set, sr_s / points offsets), same label.
A line whose replay here does not end at the line's own end position is dropped.
    python -m ballrain.segsearch.ownrows CKPT COPY OUT.npz STATE_JSON [STATE_JSON ...]"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .. import tas
from .engine import keys_to_frames
from .ownhandback import COUNTER_RAND
from .ownline import ELITE, REPO, load_life


def rows_for(ck, copy: str, st: dict, which: int = 0, work: Path | None = None) -> dict:
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    import eval_m2
    from build_demo import world_action
    from .. import instances
    from ..env import ARROW_MASK, EPISODE_STOP, BallanceEnv
    from .engine import default_engine
    instances.LAUNCH_RECIPE = instances.launch_direct
    life = load_life(st["run"], float(st.get("sa", 450.0)))
    if "fa" in st and life.fa != int(st["fa"]):
        raise ValueError("search state frame differs from the replayed life")
    f = st["finals"][which]
    keys = np.asarray(f["keys"], np.uint32)
    meta = json.loads(next((ELITE / life.rid).glob("*.json")).read_text(encoding="utf-8"))
    fr = np.concatenate([life.frames[:life.fa], keys_to_frames(keys, life.delta)])
    k0 = int(meta["start_state"]["frame"])
    eng = default_engine()
    cfg = eval_m2.build_env_config(ck, str(work or (REPO / "runtime/segsearch/own/rows-env")), k0, 200000, backend="headless",
                                   headless={"binary": str(eng.binary), "root": str(eng.root), "ball_order": meta["ball_order"]})
    # Keep the checkpoint's spawn-camera convention for level-load demonstrations too.
    # build_env_config otherwise omits the start record when k0 is zero.
    if k0 == 0:
        cfg.start_record = ck["env_config"].get("start_record")
        cfg.start_frame = 0
    cfg.copy = copy; cfg.trace = False
    env = BallanceEnv(cfg)
    res = {"obs": [], "act": [], "frame": [], "sector": [], "ball": []}
    skipped = Counter()
    try:
        env.cfg.start_frame = k0
        env.reset(options={"new_process": True})
        s = env.session
        if k0 == 0 and int(s.frames_done) > 0:
            k0 = int(s.frames_done)
        if int(s.frames_done) != k0:
            raise RuntimeError(f"hand-over at {s.frames_done}, run started at {k0}")
        agent_ms = env.cfg.action_repeat * float(env.delta)
        k = k0
        while k < len(fr) and not s.ended:
            n, t = 0, 0.0
            while k + n < len(fr) and t < agent_ms - 1e-6:
                t += float(fr["delta"][k + n]); n += 1
            block = fr[k:k + n]
            t_ = s.tracker
            if k >= life.fa:
                keys_b = Counter(int(x) & ARROW_MASK for x in block["keys"]).most_common(1)[0][0]
                if t_.flags.paused or any(int(x) & tas.KEY_ESC for x in block["keys"]):
                    skipped["paused"] += 1
                elif t_.transforming or not t_.control_valid():
                    skipped["no_control"] += 1
                else:
                    obs, _ = env.fx.compute(t_)
                    env._apply_own_camera(obs)
                    env._apply_collect_invisible(obs)
                    cams = t_.obs.cams if t_.obs is not None else None
                    if cams is None:
                        skipped["no_camera"] += 1
                    else:
                        res["obs"].append(np.asarray(obs, np.float32))
                        res["act"].append(world_action(keys_b, cams["cams"][0]["matrix"]))
                        res["frame"].append(k); res["sector"].append(int(t_.sector)); res["ball"].append(int(t_.ball_type()))
            s.act(block, repeat=1, stop=EPISODE_STOP)
            if env.pickups:
                env.pickups.update(s.tracker, env._ball_pos())
            k += n
            if s.frames_done != k:
                raise RuntimeError(f"frames_done {s.frames_done} != {k}")
        p = env._ball_pos()
        if p is None or not np.allclose(p, f["pos"], atol=1e-6):
            raise RuntimeError(f"replay ends at {p}, the line ended at {f['pos']}")
        sl = env.fx.slices()
    finally:
        env.close()
    return dict(res, skipped=dict(skipped), slices=sl, run=life.rid)


def counter_copy(obs, sl, rng):
    o = np.array(obs, np.float32, copy=True)
    n = len(o)
    if "lives" in sl:
        o[:, sl["lives"]] = rng.choice(np.asarray(COUNTER_RAND["lives"], np.float32), size=n)[:, None]
    for k in ("sr_s", "points"):
        if k in sl:
            o[:, sl[k]] += rng.uniform(*COUNTER_RAND[k], size=n).astype(np.float32)[:, None]
    return o


def build(ckpt: str, copy: str, out: str, states: list, seed: int = 0) -> dict:
    import torch
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    rng = np.random.default_rng(seed)
    parts, kept, dropped = [], [], []
    for p in states:
        st = json.loads(Path(p).read_text(encoding="utf-8"))
        try:
            r = rows_for(ck, copy, st)
        except Exception as ex:  # noqa: BLE001
            dropped.append((st["run"], repr(ex)[:200]))
            print("DROP", st["run"], repr(ex)[:200], flush=True)
            continue
        o = np.asarray(r["obs"], np.float32)
        oc = counter_copy(o, r["slices"], rng)
        n = len(o)
        parts.append(dict(obs=np.concatenate([o, oc]), act=np.r_[r["act"], r["act"]], frame=np.r_[r["frame"], r["frame"]],
                          sector=np.r_[r["sector"], r["sector"]], ball=np.r_[r["ball"], r["ball"]],
                          counter=np.r_[np.zeros(n, np.int8), np.ones(n, np.int8)],
                          run=np.array([st["run"]] * (2 * n))))
        kept.append(st["run"])
        print(f"keep {st['run']}: {n} rows (+{n} counter copies), skipped {r['skipped']}", flush=True)
    R = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    feats = json.dumps(ck["env_config"]["features"], sort_keys=True, default=str)
    np.savez_compressed(out, obs=R["obs"], act=R["act"].astype(np.int64), frame=R["frame"].astype(np.int64),
                        sector=R["sector"].astype(np.int64), ball=R["ball"].astype(np.int64), counter=R["counter"],
                        run=R["run"], features=np.array(feats), runs=np.array(kept),
                        delta_ms=np.float32(ck["env_config"]["delta_ms"]),
                        ranges=np.asarray([[int(R["frame"].min()), int(R["frame"].max()) + 1]], np.int64))
    return dict(kept=kept, dropped=dropped, rows=int(len(R["act"])))


if __name__ == "__main__" and sys.argv[1] != "merge":
    print(build(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]))


def merge(out: str, total: int, parts: list) -> dict:
    """One rows file from part files, about `total` rows: per run the same number of true and counter rows, each
    spread evenly over the run's rows (the counter rows on states between the true ones)."""
    Z = [dict(np.load(p, allow_pickle=True)) for p in parts]
    deltas = [float(z.get("delta_ms", np.float32(1000 / 132))) for z in Z]
    if any(abs(d - deltas[0]) > 1e-4 for d in deltas):
        raise ValueError("cannot merge demonstrations with different frame intervals")
    runs = [r for z in Z for r in z["runs"]]
    per = max(1, total // (2 * len(runs)))
    keep = {k: [] for k in ("obs", "act", "frame", "sector", "ball", "counter", "run")}
    for z in Z:
        for r in z["runs"]:
            for c, off in ((0, 0.25), (1, 0.75)):
                idx = np.flatnonzero((z["run"] == r) & (z["counter"] == c))
                pick = idx[np.minimum(((np.arange(per) + off) * len(idx) / per).astype(int), len(idx) - 1)]
                for k in keep:
                    keep[k].append(z[k][pick])
    R = {k: np.concatenate(v) for k, v in keep.items()}
    np.savez_compressed(out, **{k: R[k] for k in R}, features=Z[0]["features"], runs=np.array(runs),
                        delta_ms=np.float32(deltas[0]),
                        ranges=np.asarray([[int(R["frame"].min()), int(R["frame"].max()) + 1]], np.int64))
    return dict(runs=len(runs), per_run_true=per, rows=int(len(R["act"])))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "merge":
    print(merge(sys.argv[2], int(sys.argv[3]), sys.argv[4:]))
