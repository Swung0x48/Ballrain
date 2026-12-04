"""Prepare the hand-over prefixes the play service (ballrain.play.server) hands out: for one stretch, N lives of a
frozen checkpoint driven on the contact-pressure headless engine (ball order "retail", as play_s4.py's policy mode)
from TAS frame --policy-from to route progress s >= --handover-s, or one TAS prefix (--tas-frame K).

Each life is saved as <sha256>.bin (headerless 8-byte frames from frame 0, ballrain.tas.save_raw) and an entry in
index.json: frames, expect_pos (the ball at the hand-over: headless position, or the TAS record's at frame K),
handover_s, handover_frame, ckpt name / sha256[:16], seed, ball_order. The retail game on the player's PC replays the
frames and compares its ball position with expect_pos (play client).

    .venv/Scripts/python.exe tools/play/make_lives.py --out runtime/play/lives/ubend \
        --ckpt runtime/frozen-ckpts/mt50-ckpt_171000.pt --handover-s 1460 --lives 30 --hl-label hlw-64
    .venv/Scripts/python.exe tools/play/make_lives.py --out runtime/play/lives/spiral --tas-frame 2775

The output stays under runtime/ (never in git: every prefix starts with HS01_4740 TAS frames).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

RECORD = "HS01_4740_1_30_344"


def ball_pos(s):
    o = s.tracker.obs
    b = o.ball if o is not None else None
    return np.asarray(b["pos"], np.float64) if (b is not None and b["found"]) else np.full(3, np.nan)


def write_life(out: Path, frames, entry: dict) -> dict:
    from ballrain import tas
    raw = tas.frames_to_bytes(tas.as_frames(frames))
    sha = hashlib.sha256(raw).hexdigest()
    (out / f"{sha}.bin").write_bytes(raw)
    entry.update(file=f"{sha}.bin", sha256=sha, frames=len(raw) // tas.FRAME_SIZE)
    idx = out / "index.json"
    lives = json.loads(idx.read_text(encoding="utf-8")) if idx.is_file() else []
    lives = [x for x in lives if x["sha256"] != sha] + [entry]
    tmp = idx.with_suffix(".tmp")
    tmp.write_text(json.dumps(lives, indent=1), encoding="utf-8")
    tmp.replace(idx)
    return entry


def tas_life(a, out: Path):
    from ballrain import tas
    from ballrain.curriculum import dataset_dir
    k = int(a.tas_frame)
    with np.load(Path(dataset_dir()) / RECORD / "raw.npz") as z:
        fd, pos, found = z["frames_done"], z["ball_pos"], z["ball_found"]
    i = int(np.searchsorted(fd, k))
    if i >= len(fd) or fd[i] != k or not found[i]:
        raise SystemExit(f"no ball position at frame {k} in {RECORD}/raw.npz")
    with np.load(Path(dataset_dir()) / RECORD / "raw.npz") as z:
        frames = z["record_frames"][:k].copy()  # = TasStarts.prefix(k), what play_s4.py replays
    if len(frames) != k:
        raise SystemExit(f"{RECORD} has {len(frames)} frames < {k}")
    e = write_life(out, frames, {"kind": "tas", "record": RECORD, "handover_frame": k,
                                 "expect_pos": [float(x) for x in pos[i]]})
    print(f"TAS prefix {k} frames -> {e['file']} pos {e['expect_pos']}", flush=True)


def policy_lives(a, out: Path):
    import torch
    import eval_m2
    from ballrain import instances
    from ballrain.env import BallanceEnv
    from ballrain.segsearch.engine import default_engine
    from ballrain.train.ppo import ActorCritic, normalize
    instances.LAUNCH_RECIPE = instances.launch_direct
    torch.set_num_threads(1)
    ck = torch.load(str(a.ckpt), weights_only=False, map_location="cpu")
    ar = ck["args"]
    model = ActorCritic(ck["n_obs"], ck["n_act"], tuple(int(x) for x in ar["hidden"].split(",")), ar["activation"],
                        ar.get("actor_heads", "single"))
    model.load_state_dict(ck["model"])
    model.eval()
    ck_sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    eng = default_engine()
    cfg = eval_m2.build_env_config(ck, str(REPO / "runtime/play/work" / out.name), int(a.policy_from), 400000,
                                   backend="headless",
                                   headless={"binary": str(eng.binary), "root": str(eng.root), "ball_order": "retail"})
    cfg.copy = a.hl_label
    cfg.trace = False
    cfg.start_check = True
    cfg.warm_pool = False
    cfg.per_life = False
    view = getattr(a, "view", None)  # the keeper's argument set has none
    if view:
        cfg.start_check = False  # the turned frames do not reproduce the record's state at policy_from (ballrain.play.views)
    env = BallanceEnv(cfg)
    from ballrain.play import views
    if view:
        base, cf = env.starts.prefix, int(env.starts.control_frame)
        env.starts.prefix = lambda k: views.view_prefix(base(k), view, cf)
    if env.delta != np.float32(3.7878787517547607):
        raise SystemExit(f"env delta {env.delta!r}")
    S = float(a.handover_s)
    stall = int(1000 * 15.0 / float(env.delta))
    have = len(json.loads((out / "index.json").read_text(encoding="utf-8"))) if (out / "index.json").is_file() else 0
    seed0 = int(a.seed) if a.seed is not None else int(time.time()) % 1_000_000
    n_ok = tries = 0
    try:
        while have + n_ok < a.lives and tries < a.max_tries:
            seed = seed0 + tries
            tries += 1
            gen = torch.Generator().manual_seed(seed)
            t0 = time.perf_counter()
            obs, _ = env.reset(options={"new_process": True})
            s = env.session
            mark_s, mark_f, end = env.reward.s, 0, None
            while True:
                sv = env.reward.s
                if sv is not None and sv >= S and not s.tracker.flags.paused:
                    end = "handover"
                    break
                with torch.no_grad():
                    act, _, _ = model.act(normalize(obs, ck["rms"]), temperature=a.temperature, greedy=False, gen=gen)
                obs, r, term, trunc, info = env.step(int(act))
                sv = env.reward.s
                if sv is not None and (mark_s is None or sv > mark_s + 5.0):
                    mark_s, mark_f = sv, env._ep_frames
                if term or trunc:
                    end = str(info.get("episode_end") or "truncated")
                    break
                if env._ep_frames - mark_f >= stall:
                    end = "stall"
                    break
            if end == "handover":
                frames = s.frame_log().copy()
                pos = ball_pos(s)
                fd = int(s.frames_done)
                bo = getattr(s.handle, "ball_order", None)
                cams = s.tracker.obs.cams if s.tracker.obs is not None else None
                rq = views.ref_quarter(cams["cams"][0]["matrix"]) if cams is not None else -1  # the camera handed over
                env._finish_process("handover")
                if len(frames) != fd or not np.isfinite(pos).all():
                    print(f"try {tries}: frame log {len(frames)} != {fd} or no ball; skipped", flush=True)
                    continue
                e = write_life(out, frames, {"kind": "policy", "record": RECORD, "policy_from": int(a.policy_from),
                                             "handover_s_target": S, "handover_s": round(float(sv), 4),
                                             "handover_frame": fd, "expect_pos": [float(x) for x in pos],
                                             "sector": int(s.tracker.sector), "ckpt": Path(a.ckpt).name,
                                             "ckpt_sha16": ck_sha[:16], "seed": seed, "temperature": a.temperature,
                                             "ball_order": bo, "engine": Path(eng.binary).parent.name,
                                             **({"view": view, "ref_quarter": rq} if view else {})})
                n_ok += 1
                print(f"life {have + n_ok}/{a.lives}: frame {fd} s {sv:.1f} pos ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"
                      f" {time.perf_counter() - t0:.0f} s -> {e['file'][:12]}", flush=True)
            else:
                print(f"try {tries}: {end} at s {mark_s}", flush=True)
                if env.session is not None:
                    env._finish_process(end)
    finally:
        env.close()
    print(f"done: {n_ok} new lives in {tries} tries ({have + n_ok} in {out / 'index.json'})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tas-frame", type=int, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--handover-s", type=float, default=None)
    ap.add_argument("--policy-from", type=int, default=968)
    ap.add_argument("--lives", type=int, default=30)
    ap.add_argument("--max-tries", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--hl-label", default="hlw-64")
    ap.add_argument("--view", choices=("L", "R", "B"), default=None,
                    help="start view: the camera is turned in the intro, before the ball exists, and the policy drives "
                         "under it from its first frame (ballrain.play.views); the index entry gets \"view\"")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.tas_frame is not None:
        tas_life(a, a.out)
    else:
        if a.ckpt is None or a.handover_s is None:
            ap.error("--ckpt and --handover-s (or --tas-frame)")
        if not a.hl_label.startswith("hlw-") or a.hl_label in ("hlw-60", "hlw-61", "hlw-62", "hlw-63"):
            ap.error("use a free hlw-NN label (60-63 are taken)")
        policy_lives(a, a.out)


if __name__ == "__main__":
    main()
