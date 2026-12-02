"""精彩回放, second stage: the replay driven through the training environment itself, and the side-panel video.

`env_replay` plays the selected run on the video copy through `ballrain.env.BallanceEnv` built from the run's own
checkpoint config (features f6, world actions, action repeat 2, SR reward with its death refund) plus the worker's
split bonus (ballrain.train.worker), with rendering and capture on. The env is given, at every step, the action
decoded from the run's .tas (the world direction whose camera keys are the step's keys); the env turns it back into
keys (world_to_camera_keys, stale-key re-press) and sends them. After every step the frames the env sent must equal
the .tas frames: a decoded action that does not re-encode to the recorded keys aborts the replay (the plain replay
is used instead). So the observation, the reward terms and the policy outputs on the panel are recomputed from the
verified retail replay with the trainer's own code, not taken from the original run's logs. The policy outputs come
from the run's checkpoint nearest to (at or before) the run's update; the behaviour policy sampled at temperature 1
from weights up to ~25 updates apart, so its argmax need not be the action taken (reported, not required).

During the TAS prefix the mod reports an observation after every frame (BALLRAIN_PREFIX_EVENTS; read-only, the
capture gate covers it) and the panel shows the observation features of those frames, without reward or policy.

`render_overlay` composes 1920x1080 frames: the 4:3 game picture at 1440x1080 on the left (a 1024x768 capture is
scaled up), the 480x1080 panel column on the right (drawn with PIL in the dashboard's Ballance look), and encodes them. The panel shows no paths, hosts or copy names.
Its lower half is the policy's whole observation at each decision: the route points, moving objects and score
balls it is given on a small map around the ball, the contact / pressure / rail slots, and every block of the vector
as a strip (FULL_OBS / FULL_LAYOUT when the video copy cannot compute some inputs itself).
"""
from __future__ import annotations

import errno
import json
import math
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ballrain import capture, tas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

FAIL_AFTER_STEPS = 0  # test hook (highlight.py --test-env-fail N): make env_replay fail to exercise the fallback
# 1920 x 1080 (16:9): the 4:3 game picture at 1440 x 1080 (a 1024 x 768 capture is scaled up), the panel column right
PANEL_W, H, GAME_W = 480, 1080, 1440
W = GAME_W + PANEL_W
FONT_TTF = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
GAME_FONT = ROOT / "runtime" / "dashboard" / "assets"

# Chinese labels (Ballance terms in the community's wording; one place to rename)
LABELS = {
    "checkpoint": "盘点", "sector": "小节", "airship": "飞船",
    "ball": {0: "木球", 1: "纸球", 2: "石球"},
    "mode_tas": "TAS 控制", "mode_agent": "智能体控制", "mode_env": "开场 / 刹车", "mode_end": "已到达飞船",
    "src_tas": "TAS", "src_agent": "智能体", "src_env": "开场", "src_end": "终点后",
}
TERM_LABELS = [("time", "时间"), ("progress", "进度"), ("split_bonus", "分段奖励"), ("gate_bonus", "关口奖励"),
               ("finish", "通关"),
               ("death", "死亡"), ("death_refund", "返还"), ("stall_penalty", "卡住")]
KEY_BITS = [(tas.KEY_UP, "↑"), (tas.KEY_DOWN, "↓"), (tas.KEY_LEFT, "←"), (tas.KEY_RIGHT, "→"),
            (tas.KEY_SHIFT, "Shift"), (tas.KEY_SPACE, "Space"), (tas.KEY_Q, "Q"), (tas.KEY_ESC, "Esc")]

AMBER, AMBER2, BRASS, BRASS_HI, INK, MUTED = (255, 207, 90), (255, 159, 28), (184, 137, 58), (233, 196, 106), \
    (235, 227, 207), (169, 160, 137)
GOOD, BAD, BLUE = (126, 214, 154), (255, 122, 102), (120, 160, 255)
RAIL_COL, SURF_COL = (96, 200, 255), (255, 128, 96)
PANEL_BG = (9, 14, 32)


# ======================================================================================= env replay

def nearest_ckpt(run, update: int) -> Path | None:
    cands = []
    for f in run.files("ckpt_*.pt"):
        m = re.search(r"ckpt_(\d+)\.pt$", f)
        if m:
            cands.append((int(m.group(1)), Path(f)))
    if not cands:
        return None
    before = [c for c in cands if c[0] <= update]
    return (max(before) if before else min(cands))[1]


def _local_path(p: str | None) -> str | None:
    """A config path of the training machine -> the same place under this checkout's runtime/."""
    if not p:
        return p
    if Path(p).exists():
        return p
    m = re.search(r"[\\/]runtime[\\/](.+)$", str(p))
    if m:
        q = ROOT / "runtime" / Path(m.group(1).replace("\\", "/"))
        if q.exists():
            return str(q)
    return p


def make_env(ck: dict, launcher, out_root: Path, k: int, kind: str):
    from ballrain.env import BallanceEnv, EnvConfig
    from ballrain.features import FeatureConfig
    from ballrain.rewards import RewardConfig
    ec = dict(ck["env_config"])
    ec["branch_assets"] = ck.get("branch_assets")  # the run's route bundle lives beside env_config in the checkpoint
    fc = dict(ec.pop("features"))
    rc = dict(ec.pop("reward"))
    fc["path_dir"] = _local_path(fc.get("path_dir"))
    ec.update(copy="video-00", out_root=str(out_root), backend="retail", headless=None, curriculum=None,
              start_frame=int(k), p_rest=0.0, p_rehearse=0.0, warm_pool=False, warm_copy=None, skip_render=False,
              trace=True, seed=0, launch="nofocus")
    cfg = EnvConfig(**ec, features=FeatureConfig(**fc), reward=RewardConfig(**rc))
    env = BallanceEnv(cfg, launcher=launcher)

    def draw():  # the run's own start: frame k, at-rest start when the run was one
        env._rest_next = kind == "tas_rest"
        return int(k)
    env._draw_start = draw
    return env


def _split_helper(ck: dict, env):
    """The worker's split-bonus methods on a light object (they only use .spec and .env)."""
    from ballrain.train.worker import Worker, WorkerSpec
    a = ck["args"]
    w = object.__new__(Worker)
    w.spec = SimpleNamespace(split_k=float(a.get("split_k") or 0.0), split_min_ref_s=float(a.get("split_min_ref_s", 5.0)),
                             split_rest_allow_s=WorkerSpec.__dataclass_fields__["split_rest_allow_s"].default,
                             split_extra=json.loads(a["split_extra"]) if a.get("split_extra") else [])
    w.env = env
    return w


def _display(fx, vec, tracker, finfo=None) -> dict:
    """What the panel shows of one observation (floats, all from the observation vector / tracker)."""
    c, sl = fx.cfg, fx.slices()
    o = tracker.obs
    cams = o.cams if o is not None else None
    from ballrain.features import yaw_of
    d = {"sr": tracker.sr_ms, "sector": int(tracker.sector), "cps": int(tracker.checkpoints),
         "ball": int(tracker.ball_type()) if tracker.ball_type() in (0, 1, 2) else None,
         "valid": bool(vec[sl["valid"]][0] > 0.5),
         "speed": float(vec[sl["speed"]][0] * c.vel_scale),
         "fan": (vec[sl["edge_fan"]] * c.fan_max).round(3).tolist() if "edge_fan" in sl else None,
         "heights": (vec[sl["heights"]] * c.height_clip).round(3).tolist() if "heights" in sl else None,
         "hit": vec[sl["height_hit"]].astype(int).tolist() if "height_hit" in sl else None,
         "yaw": float(yaw_of(cams["cams"][0]["matrix"])) if cams is not None else 0.0,
         "cam": np.asarray(cams["cams"][0]["matrix"], np.float64).tolist() if cams is not None else None}
    return d


# runs that end because their driver stopped them (no BallOff / LevelFinish) replay to the end of their frames
# instead of failing; for diagnostic recordings only (the highlight job keeps it off)
ALLOW_TRUNCATED = False
# the panel's "model input" column shows the policy's whole observation vector. A checkpoint whose inputs the video
# copy cannot compute (the contact-pressure block: the original game sends no FRCP) supplies them per agent decision:
# FULL_OBS(frame) -> the vector the policy saw (or None: the env's own), FULL_LAYOUT = its [(block, size)]
FULL_OBS = None
FULL_LAYOUT = None

def env_replay(run, row: dict, meta: dict, frames: np.ndarray, k: int, out: Path, *, post_s: float, fps: float,
               launcher_cls, log=print) -> tuple[dict, dict]:
    """The capture replay through the training env. Returns (res for highlight.verify, panel data)."""
    import shutil

    import torch

    torch.set_num_threads(1)  # tiny MLP; many threads only fight the training processes for the cores
    import ballrain.env as envmod
    from ballrain.env import ARROWS9, world_to_camera_keys
    from ballrain.features import FeatureExtractor
    from ballrain.train.ppo import ActorCritic, normalize
    from ballrain.train.worker import _Episode

    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ckp = nearest_ckpt(run, int(row["update"]))
    if ckp is None:
        raise RuntimeError("no checkpoint of the run")
    ck = torch.load(ckp, weights_only=False)
    a = ck["args"]
    # the env comes from the checkpoint: it must be the run's level and start record (config --level / --record)
    import data as D
    want = D.run_level(run)
    ec0 = ck.get("env_config") or {}
    got_level, got_rec = int(ec0.get("level") or 1), ec0.get("start_record") or D.LEVEL_RECORDS[1]
    if got_level != want["level"] or (want["record"] and got_rec != want["record"]):
        raise RuntimeError(f"checkpoint env is level {got_level} / {got_rec}, the run is level {want['level']} / "
                           f"{want['record']}")
    hidden = tuple(int(x) for x in str(a.get("hidden", "256,256")).split(",") if x.strip())
    model = ActorCritic(int(ck["n_obs"]), int(ck["n_act"]), hidden, a.get("activation", "tanh"),
                        a.get("actor_heads", "single"))
    model.load_state_dict(ck["model"])
    model.eval()
    rms = ck["rms"]
    kind = (meta.get("start_state") or {}).get("kind") or "tas"
    last_delta = float(frames["delta"][-1])
    post = int(math.ceil(post_s * 1000.0 / max(last_delta, 1.0)))
    reward_scale = float(a.get("reward_scale") or 1.0)  # the critic learns returns of reward * reward_scale
    gates = json.loads(a["gates"]) if a.get("gates") else {}
    probes = json.loads(a["route_probes"]) if a.get("route_probes") else {}
    sink = capture.FfmpegSink(out / "capture.mp4", fps)
    srv = capture.CaptureServer(sink)
    env = None
    try:  # setup errors (config, route files) must not leak the pipe server and its thread
        launcher = launcher_cls("video-00", srv.path, fps, extra={"BALLRAIN_CAPTURE_TAIL": str(post),
                                                                  "BALLRAIN_PREFIX_EVENTS": "1"})
        env = make_env(ck, launcher, out / "env", k, kind)
        fx_tas = FeatureExtractor(env.cfg.features, branch_root=env._branch_temp.name if env._branch_temp else None)  # TAS frames: features for the panel only (env's own untouched)
    except BaseException:
        srv.close()
        sink.close()
        raise
    tas_rec: list = []
    prefix_n = [0]

    class _Sess(envmod.AgentSession):
        def __init__(self, *aa, **kw):
            super().__init__(*aa, **kw)
            self.on_prefix_obs = self._prefix_obs

        def _prefix_obs(self, obs):
            prefix_n[0] += 1
            if self.frames_done % 4 == 0 or self.frames_done >= k - 1:
                v, fi = fx_tas.compute(self.tracker)
                r = _display(fx_tas, v, self.tracker, fi)
                r["f"] = int(self.frames_done)
                r["x"] = np.round(np.asarray(v, np.float64), 4).tolist()
                tas_rec.append(r)

    orig = envmod.AgentSession
    envmod.AgentSession = _Sess
    steps: list = []
    agree = {"steps": 0, "argmax": 0, "p_taken": []}
    t0 = time.time()
    trk = None
    try:
        obs, info = env.reset()
        sess = env.session
        trk = sess.tracker
        agent_start = int(sess.frames_done)
        got = sess.frame_log()
        if got.tobytes() != frames[:len(got)].tobytes() or len(got) != agent_start:
            raise RuntimeError(f"frames up to the hand-over differ from the run ({len(got)} / {agent_start})")
        w = _split_helper(ck, env)
        ep = _Episode(info, env, int(row["update"]), None)
        w._split_start(ep, info)
        ret = 0.0
        while True:
            f = int(env.session.frames_done)
            if f >= len(frames):
                if ALLOW_TRUNCATED:  # a run its driver stopped (an eval's stall stop): the video ends with its frames
                    end = "truncated"
                    break
                raise RuntimeError(f"the run's frames end at {len(frames)} but the episode goes on")
            keys2 = int(frames["keys"][f + 1]) if f + 1 < len(frames) else int(frames["keys"][f])
            cam = env.session.tracker.obs.cams["cams"][0]["matrix"]
            cands = [i for i, act in enumerate(env.actions) if act in ARROWS9
                     and world_to_camera_keys(act, cam) == (keys2 & tas.ARROW_MASK) and not keys2 & ~tas.ARROW_MASK]
            if not cands:
                raise RuntimeError(f"step at frame {f}: keys {keys2:#x} are no action of the env")
            act = cands[0]
            x = normalize(obs, rms)
            with torch.no_grad():
                logits, v = model(torch.as_tensor(x)[None])
            probs = torch.softmax(logits[0], -1).numpy()
            disp = _display(env.fx, obs, env.session.tracker)
            xv = FULL_OBS(f) if FULL_OBS is not None else None
            disp["x"] = np.round(np.asarray(obs if xv is None else xv, np.float64), 4).tolist()
            n_log = env.session.n_logged
            obs2, r, term, trunc, info2 = env.step(act)
            s = env.session
            if s is not None:
                new = s.frame_log()[n_log:]
                if new.tobytes() != frames[n_log:n_log + len(new)].tobytes():
                    raise RuntimeError(f"step at frame {f}: the env sent other frames than the run (action {act})")
            terms = dict(info2.get("reward_terms") or {})
            if w.spec.split_k and (int(info2.get("sector") or 0) > ep.max_sector_seen
                                   or info2.get("episode_end") == "LevelFinish"):
                sb = w._split_bonus(ep, info2, info2.get("episode_end") == "LevelFinish")
                if sb:
                    r += sb
                    terms["split_bonus"] = terms.get("split_bonus", 0.0) + sb
            ep.max_sector_seen = max(ep.max_sector_seen, int(info2.get("sector") or 0))
            if (probes or gates) and env.session is not None:  # the worker's gate bonus (ballrain.train.worker)
                o = env.session.tracker.obs
                if o is not None and o.ball is not None and bool(o.ball["found"]) and gates and not term:
                    gb = ep.gate(np.asarray(o.ball["pos"], np.float64), np.asarray(o.ball["speed"], np.float64)
                                 + np.asarray(o.ball["speed_change"], np.float64), gates)
                    if gb:
                        r += gb
                        terms["gate_bonus"] = terms.get("gate_bonus", 0.0) + gb
            ep.step(act, r, info2, None)
            ret += r
            agree["steps"] += 1
            agree["argmax"] += int(int(np.argmax(probs)) == act)
            agree["p_taken"].append(float(probs[act]))
            disp.update(f=f, a=int(act), probs=[round(float(p), 4) for p in probs],
                        v=round(float(v[0]) / reward_scale, 4),  # in reward units, like r and ret beside it
                        r=round(float(r), 5), terms={kk: round(float(vv), 5) for kk, vv in terms.items()},
                        ret=round(ret, 4), step=agree["steps"])
            steps.append(disp)
            if term or trunc:
                end = info2.get("episode_end")
                break
            if FAIL_AFTER_STEPS and agree["steps"] >= FAIL_AFTER_STEPS:  # test hook: the fallback path
                raise RuntimeError(f"test: env replay stopped after {agree['steps']} steps")
            obs = obs2
    finally:  # always release the game, the pipe and the encoder (a later replay reuses the work directory)
        envmod.AgentSession = orig
        try:
            if env is not None:
                env.close()
        finally:
            srv.join(60)
            srv.close()
            cap = sink.close()
    cap["server_error"] = srv.error
    cap["launches"] = launcher.starts  # a hand-over relaunch runs without capture: the video would be incomplete
    (out / "capture.json").write_text(json.dumps(cap), encoding="utf-8")
    wall = time.time() - t0
    mp = Path(env.finished_runs[-1]) if env.finished_runs else None
    if mp is None:
        raise RuntimeError("the env wrote no run")
    m2 = json.loads(mp.read_text(encoding="utf-8"))
    rd = mp.parent
    for name in ("trace.txt", "events.txt", "framelog.bin"):
        if (rd / name).is_file():
            shutil.copyfile(rd / name, out / name)
    got = tas.load_any(rd / m2["tas_path"])
    evs = [(int(n), str(nm)) for n, nm, _ in m2.get("events") or []]
    res = {"end": m2.get("end_reason"), "levelfinish_frame": m2.get("levelfinish_frame"),
           "balloffs": sum(1 for _, nm in evs if nm == "BallOff"), "sr_double": m2.get("sr_double"),
           "sr_ms": m2.get("sr_ms"), "wall_s": round(wall, 1), "post_frames": post,
           # the mod's own frame log must exist and equal the run: the recorder's .tas falls back to what Python
           # sent when the mod wrote none (framelog_match None)
           "framelog_equal": bool(m2.get("framelog_match") is True and (out / "framelog.bin").is_file()
                                  and tas.load_raw(out / "framelog.bin").tobytes() == frames.tobytes()
                                  and len(got) == len(frames) and got.tobytes() == frames.tobytes()),
           "framelog_frames": int(len(got)), "env_end": end, "env_return": round(ret, 4),
           "capture": {kk: vv for kk, vv in cap.items() if kk != "rows"}}
    # the SR timer per frame, rebuilt from the frames and the run's events (BML+ 0.3.12 rule) and checked against
    # the mod's own sum: the panel's clock
    sr = sr_per_frame(frames, last_delta, [(int(n), int(c)) for n, c, _ in trk.events], len(frames) + 32 + post + 8)
    lf = m2.get("levelfinish_frame")
    sr_ok = m2.get("sr_double") is not None and abs(sr[-1] - float(m2["sr_double"])) < 1e-6
    p_taken = agree.pop("p_taken")
    agree.update(argmax_rate=round(agree["argmax"] / max(agree["steps"], 1), 4),
                 p_taken_mean=round(float(np.mean(p_taken)), 4) if p_taken else None,
                 reencoded=agree["steps"], ckpt_update=int(ck["counters"]["update"]),
                 run_update=int(row["update"]))
    panel = {"k": int(k), "agent_start": int(agent_start), "n_frames": int(len(frames)), "levelfinish_frame": lf,
             "tas": tas_rec, "steps": steps, "sr": sr.tolist(), "sr_check": bool(sr_ok), "agree": agree,
             "prefix_obs": prefix_n[0], "run": run.name, "update": int(row["update"]),
             "layout": [list(e) for e in (FULL_LAYOUT or env.fx._layout)],
             "feat": {kk: getattr(env.cfg.features, kk, None) for kk in
                      ("camera", "pos_scale", "vel_scale", "pickup_scale", "rail_radius", "path_lateral_scale")},
             "layout_tas": [list(e) for e in fx_tas._layout]}
    (out / "panel.json").write_text(json.dumps(panel), encoding="utf-8")
    log(f"  env replay: {agree['steps']} agent steps re-encoded to the run's keys, argmax = taken in "
        f"{agree['argmax_rate']:.1%}, mean p(taken) {agree['p_taken_mean']}, return {ret:.3f}, "
        f"SR clock check {sr_ok}, checkpoint u{agree['ckpt_update']}")
    return res, panel


def sr_per_frame(frames: np.ndarray, tail_delta: float, events: list, n_total: int) -> np.ndarray:
    """SR double sum after each frame (index i = after frame i), frames beyond the .tas at tail_delta (the SR tail /
    post-finish frames the mod runs at the last delta). Event number n belongs to frame n - 1."""
    from ballrain.protocol import Ev
    by: dict = {}
    for n, c in events:
        by.setdefault(n - 1, []).append(c)
    d = np.full(n_total, np.float32(tail_delta), np.float32)
    d[:len(frames)] = frames["delta"]
    out = np.zeros(n_total, np.float64)
    acc, run = 0.0, False
    for i in range(n_total):
        for c in by.get(i, ()):
            if c == Ev.StartLevel:
                acc, run = 0.0, False
            elif c in (Ev.CounterActive, Ev.UnpauseLevel):
                run = True
            elif c in (Ev.CounterInactive, Ev.PauseLevel):
                run = False
        if run:
            acc += float(d[i])
        out[i] = acc
    # the value stops at the last event that matters; trim to the frames that ran
    last = max([n for n, _ in events], default=len(frames))
    return out[:max(last, len(frames))]


# ======================================================================================= drawing

class GameFont:
    """The game's bitmap menu font (dashboard assets) with the amber gradient of the page."""

    def __init__(self, folder: Path = GAME_FONT):
        from PIL import Image
        self.ok = (folder / "font.png").is_file() and (folder / "font.json").is_file()
        if self.ok:
            self.img = Image.open(folder / "font.png").convert("RGBA")
            self.meta = json.loads((folder / "font.json").read_text(encoding="utf-8"))
        self.cache: dict = {}

    def render(self, text: str, h: int):
        from PIL import Image
        key = (text, h)
        if key in self.cache:
            return self.cache[key]
        g = self.meta["glyphs"]
        top, bot = 2, 30
        sc = h / (bot - top)
        chars = [g.get(str(ord(ch))) or g.get("63") for ch in text]
        wpx = sum((c[2] + 2) if c else 8 for c in chars)
        mask = Image.new("L", (max(1, int((wpx + 4) * sc)), h + 4), 0)
        x = 2.0
        for c in chars:
            if c:
                gl = self.img.crop((c[0], c[1] + top, c[0] + c[2], c[1] + bot)).getchannel("A")
                gl = gl.resize((max(1, int(round(c[2] * sc))), h))
                mask.paste(gl, (int(round(x * sc)), 2), gl)
            x += (c[2] if c else 6) + 2
        hh, ww = mask.size[1], mask.size[0]
        px = np.zeros((hh, ww, 4), np.uint8)
        t = np.linspace(0, 1, hh)
        stops = np.array([[255, 240, 168], list(AMBER), [232, 138, 18]], np.float64)
        for ch in range(3):
            px[..., ch] = np.interp(t, [0, 0.5, 1], stops[:, ch]).astype(np.uint8)[:, None]
        px[..., 3] = np.asarray(mask)
        grad = Image.fromarray(px, "RGBA")
        self.cache[key] = grad
        return grad


class Panel:
    """The 480 x 1080 column right of the 1440 x 1080 game picture (1920 x 1080 video): run and clock, keys and key
    log, policy / terrain / the model's route map, the decoded inputs, contacts, reward, every input block."""

    def __init__(self, panel: dict, frames: np.ndarray, meta_pub: dict):
        from PIL import ImageFont
        self.p = panel
        self.frames = frames
        self.k = panel["k"]
        self.agent_start = panel["agent_start"]
        self.n = len(frames)
        self.pub = meta_pub
        self.f = {s: ImageFont.truetype(str(FONT_TTF), s) for s in (11, 12, 13, 14, 16, 18)}
        self.fb = {s: ImageFont.truetype(str(FONT_BOLD), s) for s in (12, 13, 14, 16, 18, 20)}
        sym = Path(r"C:\Windows\Fonts\seguisym.ttf")
        self.sym = ImageFont.truetype(str(sym if sym.is_file() else FONT_BOLD), 17)
        self.gf = GameFont()
        self.tas_f = np.array([r["f"] for r in panel["tas"]], np.int64)
        self.step_f = np.array([r["f"] for r in panel["steps"]], np.int64)
        self.sr = np.asarray(panel["sr"], np.float64)
        keys = np.asarray(frames["keys"], np.int64)
        ch = np.flatnonzero(np.r_[keys[0] != 0, keys[1:] != keys[:-1]])
        self.changes = [(int(i) + 1, int(keys[i - 1]) if i > 0 else 0, int(keys[i])) for i in ch]  # (tick, before, after)
        if keys[-1] != 0:
            self.changes.append((self.n + 1, int(keys[-1]), 0))  # the tail / post-finish frames run with no keys
        self.change_ticks = np.array([c[0] for c in self.changes], np.int64)
        self.lay = [tuple(e) for e in panel.get("layout") or []]
        self.lay_tas = [tuple(e) for e in panel.get("layout_tas") or []]
        self.feat = panel.get("feat") or {}
        # Display-side anti-flicker state for support-force visualization (contact-gated hold)
        self._sv_last_g: int | None = None
        self._sv_hold_raw: dict | None = None
        self._sv_hold_left: int = 0

    SUPPORT_HOLD_FRAMES = 3  # max 60 fps video frames (~50 ms) to bridge IVP seam handoffs while geom_contact == 1

    # ------------------------------------------------------------------------------ lookups
    def source(self, tick: int) -> str:
        i = tick - 1
        if i >= self.n:
            return LABELS["src_end"]
        if i < self.k:
            return LABELS["src_tas"]
        if i < self.agent_start:
            return LABELS["src_env"]
        return LABELS["src_agent"]

    def state_at(self, g: int):
        """(kind, record) for the game frame count g: the agent step whose frames are on screen (the step that
        contains the last injected frame g - 1: its observation, policy output and the keys it sent), or the latest
        TAS observation."""
        if g - 1 >= self.agent_start and len(self.step_f):
            j = int(np.searchsorted(self.step_f, g - 1, side="right")) - 1
            if j >= 0:
                return "agent", self.p["steps"][j]
        if len(self.tas_f):
            j = int(np.searchsorted(self.tas_f, g, side="right")) - 1
            if j >= 0:
                return "tas", self.p["tas"][j]
        return "none", None

    # ------------------------------------------------------------------------------ drawing
    def draw(self, g: int, g_prev: int | None = None):
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (PANEL_W, H), PANEL_BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, PANEL_W - 1, H - 1], outline=(107, 74, 23), width=2)
        d.line([(2, 2), (2, H - 3)], fill=(60, 44, 18), width=1)
        kind, rec = self.state_at(g)
        B = self._blocks(kind, rec)
        sv, B_contacts = self._resolve_support(kind, rec, B, g, g_prev)
        x0, R = 12, PANEL_W - 12
        self._header(im, d, x0, R, g, kind, rec)
        self._hr(d, 112)
        held = int(self.frames["keys"][g - 1]) if 1 <= g <= self.n else 0
        self._keys(d, x0, 118, held)
        self._key_log(d, 166, 116, R, g)
        self._hr(d, 248)
        self._policy(d, x0, 254, kind, rec, held)
        self._terrain(im, d, 158, 254, 140, rec)
        self._route_map(d, 312, 254, 148, rec, B)
        self._hr(d, 428)
        self._motion_text(d, x0, 434, R, B)
        self._hr(d, 534)
        self._support_viz(d, x0, 540, R, rec, B, sv=sv)
        self._hr(d, 664, col=(64, 48, 22))
        self._contacts(d, x0, 670, B_contacts)
        self._hr(d, 770)
        self._reward(d, x0, 776, R, kind, rec, g)
        self._hr(d, 880)
        self._strips(d, x0, 886, R, B, n_obs=sum(len(v) for v in B.values()))
        return im

    def _hr(self, d, y, col=(107, 74, 23)):
        d.line([(10, y), (PANEL_W - 10, y)], fill=col, width=1)

    def _title(self, d, x, y, text):
        d.text((x, y), text, font=self.fb[13], fill=BRASS_HI)

    def _game_text(self, im, text, xy, h) -> int:
        """Draws text in the game font; returns its width."""
        if self.gf.ok:
            t = self.gf.render(text, h)
            im.paste(t, xy, t)
            return t.size[0]
        from PIL import ImageDraw
        dr = ImageDraw.Draw(im)
        dr.text(xy, text, font=self.fb[20], fill=AMBER)
        return int(dr.textlength(text, font=self.fb[20]))

    def _header(self, im, d, x0, R, g, kind, rec):
        if g > self.n:
            mode, col = LABELS["mode_end"], GOOD
        elif kind == "agent" and g > self.agent_start:
            mode, col = LABELS["mode_agent"], AMBER
        elif g <= self.k:
            mode, col = LABELS["mode_tas"], BLUE
        else:
            mode, col = LABELS["mode_env"], MUTED
        d.rounded_rectangle([x0 - 2, 8, x0 + 136, 35], radius=5, fill=(30, 22, 8) if col == AMBER else (14, 22, 44),
                            outline=col, width=2)
        d.text((x0 + 67, 21), mode, font=self.fb[16], fill=col, anchor="mm")
        lv = f"第 {self.pub['level']} 关 · " if self.pub.get("level") else ""
        d.text((R, 9), f"{self.pub['run']} · {lv}第 {self.pub['update']} 次更新", font=self.f[12], fill=MUTED, anchor="ra")
        d.text((R, 25), f"从 TAS 第 {self.k} 帧接手", font=self.f[12], fill=MUTED, anchor="ra")
        y = 43
        d.text((x0, y + 4), "第", font=self.fb[16], fill=INK)
        tw = self._game_text(im, str(g), (x0 + 22, y), 25)
        d.text((x0 + 26 + tw, y + 4), "tick", font=self.fb[16], fill=INK)
        if self.agent_start < g <= self.n:
            step = (g - self.agent_start - 1) // 2 + 1
            d.text((R, y + 3), f"智能体第 {step} 步", font=self.f[13], fill=AMBER, anchor="ra")
            d.text((R, y + 19), "每步 2 tick", font=self.f[11], fill=MUTED, anchor="ra")
        y = 77
        sr = self.sr[min(max(g - 1, 0), len(self.sr) - 1)] if len(self.sr) else 0.0
        d.text((x0, y + 4), "SR 计时", font=self.f[14], fill=INK)
        tw = self._game_text(im, f"{sr / 1000:.3f}", (x0 + 62, y), 23)
        d.text((x0 + 66 + tw, y + 4), "秒", font=self.f[14], fill=INK)
        if rec is not None:
            ball = LABELS["ball"].get(rec.get("ball"), "—")
            d.text((R, y - 2), f"{ball} · 速度 {rec['speed']:.1f}", font=self.f[13], fill=INK, anchor="ra")
            d.text((R, y + 15), f"第 {rec['sector']} {LABELS['sector']} · {LABELS['checkpoint']} {rec['cps']}",
                   font=self.f[13], fill=INK, anchor="ra")

    def _cap(self, d, box, label, on, small=False):
        fill = (255, 207, 90) if on else (28, 30, 44)
        d.rounded_rectangle(box, radius=4, fill=fill, outline=BRASS if not on else (255, 240, 168), width=1)
        d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), label, font=self.fb[13 if small else 16],
               fill=(30, 18, 4) if on else MUTED, anchor="mm")

    def _keys(self, d, x0, y0, held):
        s = 30
        cx = x0 + s + 6
        self._cap(d, [cx, y0, cx + s, y0 + s - 2], "↑", held & tas.KEY_UP)
        self._cap(d, [cx - s - 2, y0 + s, cx - 2, y0 + 2 * s - 2], "←", held & tas.KEY_LEFT)
        self._cap(d, [cx, y0 + s, cx + s, y0 + 2 * s - 2], "↓", held & tas.KEY_DOWN)
        self._cap(d, [cx + s + 2, y0 + s, cx + 2 * s + 2, y0 + 2 * s - 2], "→", held & tas.KEY_RIGHT)
        for i, (bit, lab) in enumerate([(tas.KEY_SHIFT, "Shift"), (tas.KEY_SPACE, "Space"), (tas.KEY_Q, "Q"),
                                        (tas.KEY_ESC, "Esc")]):
            xx = x0 + (i % 2) * 70
            yy = y0 + 2 * s + 5 + (i // 2) * 28
            self._cap(d, [xx, yy, xx + 66, yy + 24], lab, held & bit, small=True)

    @staticmethod
    def _key_names(mask):
        return " ".join(lab for bit, lab in KEY_BITS if mask & bit)

    def _key_log(self, d, x0, y0, R, tick):
        self._title(d, x0, y0, "按键记录（游戏收到的输入）")
        j = int(np.searchsorted(self.change_ticks, tick, side="right"))
        rows = self.changes[max(0, j - 7):j]
        y = y0 + 18
        d.text((x0, y), "tick", font=self.f[11], fill=MUTED)
        d.text((x0 + 58, y), "变化", font=self.f[11], fill=MUTED)
        d.text((R, y), "来源", font=self.f[11], fill=MUTED, anchor="ra")
        y += 14
        for n, (t, before, after) in enumerate(reversed(rows)):
            down, up = after & ~before, before & ~after
            txt = " ".join(([f"+{self._key_names(down)}"] if down else []) + ([f"−{self._key_names(up)}"] if up else []))
            src = self.source(t)
            alpha = 1.0 - n * 0.08
            col = tuple(int(c * alpha + 9 * (1 - alpha)) for c in (INK if n else AMBER))
            d.text((x0, y), str(t), font=self.f[12], fill=col)
            d.text((x0 + 58, y), txt[:22], font=self.f[12], fill=col)
            sc = {LABELS["src_tas"]: BLUE, LABELS["src_agent"]: AMBER}.get(src, MUTED)
            d.text((R, y), src, font=self.f[12], fill=tuple(int(c * alpha + 9 * (1 - alpha)) for c in sc), anchor="ra")
            y += 13.5

    def _policy(self, d, x0, y0, kind, rec, held):
        """3x3 grid in screen directions (the arrow keys each action presses now): fill and bar = probability,
        outline = the action taken."""
        from ballrain.env import ARROWS9, world_to_camera_keys
        self._title(d, x0, y0, "策略（按键方向）" if kind == "agent" else "TAS 输入")
        cs, gap = 44, 3
        gy = y0 + 22
        pos = {0: (1, 1), tas.KEY_UP: (1, 0), tas.KEY_DOWN: (1, 2), tas.KEY_LEFT: (0, 1), tas.KEY_RIGHT: (2, 1),
               tas.KEY_UP | tas.KEY_LEFT: (0, 0), tas.KEY_UP | tas.KEY_RIGHT: (2, 0),
               tas.KEY_DOWN | tas.KEY_LEFT: (0, 2), tas.KEY_DOWN | tas.KEY_RIGHT: (2, 2)}
        arrow = {(1, 1): "·", (1, 0): "↑", (1, 2): "↓", (0, 1): "←", (2, 1): "→", (0, 0): "↖", (2, 0): "↗", (0, 2): "↙",
                 (2, 2): "↘"}
        cell = {}
        if kind == "agent" and rec is not None and rec.get("cam") is not None:
            cam = np.asarray(rec["cam"])
            for i, a in enumerate(ARROWS9):
                cell[pos.get(world_to_camera_keys(a, cam) & tas.ARROW_MASK, (1, 1))] = (rec["probs"][i], i == rec["a"])
        taken_pos = pos.get(held & tas.ARROW_MASK)
        for (cx, cy), lab in arrow.items():
            bx, by = x0 + cx * (cs + gap), gy + cy * (cs + gap)
            p, taken = cell.get((cx, cy), (None, False))
            if kind != "agent":
                taken = (cx, cy) == taken_pos
            shade = int(28 + 120 * (p or 0) ** 0.5) if p is not None else 28
            fill = (shade, int(shade * 0.75), int(shade * 0.3)) if p is not None else (22, 26, 40)
            d.rectangle([bx, by, bx + cs, by + cs], fill=fill, outline=(255, 240, 168) if taken else (70, 56, 30),
                        width=3 if taken else 1)
            d.text((bx + cs / 2, by + 14), lab, font=self.sym, fill=AMBER if taken else INK, anchor="mm")
            if p is not None:
                d.text((bx + cs / 2, by + 30), f"{100 * p:.0f}%", font=self.f[11], fill=INK, anchor="mm")
                d.rectangle([bx + 4, by + cs - 7, bx + 4 + (cs - 8) * p, by + cs - 4], fill=AMBER2)

    def _rot(self, rec):
        yaw = rec.get("yaw", 0.0) if rec is not None and self.feat.get("camera", "world") == "world" else 0.0
        return math.cos(yaw), math.sin(yaw)

    def _terrain(self, im, d, x0, y0, size, rec):
        """What the agent senses around the ball, turned so that up = the camera's forward (as on the screen):
        the 7 x 7 floor heights under and around the ball and the 8 distance-to-edge rays."""
        self._title(d, x0, y0, "周围地形")
        top = y0 + 22
        cx, cy = x0 + size / 2, top + size / 2
        d.rectangle([x0, top, x0 + size, top + size], fill=(5, 8, 18), outline=(70, 56, 30))
        if rec is None or not rec.get("valid") or rec.get("fan") is None:
            d.text((cx, cy), "—", font=self.f[14], fill=MUTED, anchor="mm")
            return
        yaw = rec["yaw"]
        cy_, sy_ = math.cos(yaw), math.sin(yaw)

        def scr(wx, wz, scale):  # world (x right, z forward) -> panel, camera forward up
            sx = wx * cy_ - wz * sy_
            sz = wx * sy_ + wz * cy_
            return cx + sx * scale, cy - sz * scale

        sc = size / (2 * 8.5)
        hs, hit = rec.get("heights"), rec.get("hit")
        if hs is not None:
            g = int(round(len(hs) ** 0.5))
            for ix in range(g):
                for iz in range(g):
                    j = ix * g + iz
                    px, py = scr(ix - (g - 1) / 2, iz - (g - 1) / 2, sc)
                    if not hit[j]:
                        col = (40, 16, 16)
                    else:
                        t = (max(-5.0, min(5.0, hs[j])) + 5) / 10
                        col = (int(60 + 140 * t), int(50 + 110 * t), int(30 + 60 * t))
                    r = sc * 0.45
                    d.rectangle([px - r, py - r, px + r, py + r], fill=col)
        fan = rec["fan"]
        for i, dist in enumerate(fan):
            ang = i * 2 * math.pi / len(fan)  # 0 = +z, clockwise toward +x
            ex, ey = scr(math.sin(ang) * dist, math.cos(ang) * dist, sc)
            near = dist < 2.0
            d.line([(cx, cy), (ex, ey)], fill=BAD if near else AMBER, width=2)
            d.ellipse([ex - 2.5, ey - 2.5, ex + 2.5, ey + 2.5], fill=BAD if near else AMBER)
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(214, 170, 110), outline=(60, 40, 10))

    # ------------------------------------------------------------------------------ the model's inputs
    GROUPS = [("球与运动", ("valid", "ball_type", "vel_cam", "vel_path", "speed", "angvel", "spin", "spin_vel", "orient")),
              ("相机", ("cam_yaw_ref", "cam_yaw", "cam_rotating")),
              ("接触", ("geom_contact", "fric_contact", "n_fric", "n_mind", "min_gap", "normal_cam", "surface",
                        "partner_moving", "partner_rail", "rel_vel_partner")),
              ("接触方向", ("contacts", "contact_agg")),
              ("接触压力", ("pressure", "pressure_agg")),
              ("边缘与轨道", ("edge_mesh", "edge_fan", "rail_dist", "rail_dir", "rails_lr")),
              ("地形高度", ("heights", "height_hit")),
              ("路线", ("path_progress", "path_remaining", "path_lateral", "path_tangent_cam", "waypoints",
                        "far_waypoints", "ref_speed")),
              ("活动物体", ("bodies",)),
              ("计数", ("lives", "points", "sr_s", "sector", "transforming", "ball_nav", "depth_margin",
                        "followers", "follower_sources", "follower_near")),
              ("可达性", ("reach",)),
              ("分数球", ("pickups", "pickups_left"))]

    def _blocks(self, kind, rec) -> dict:
        x = rec.get("x") if rec is not None else None
        lay = self.lay if kind == "agent" else self.lay_tas
        if x is None or not lay:
            return {}
        out, o = {}, 0
        for name, k in lay:
            out[name] = np.asarray(x[o:o + k], np.float64)
            o += k
        return out

    def _route_map(self, d, x0, y0, size, rec, B):
        """The route points, moving objects and score balls the model is given, around the ball, turned like the
        terrain view (up = the camera's forward); points beyond the map sit on its edge."""
        self._title(d, x0, y0, "模型看到的路线")
        top = y0 + 22
        R = 40.0
        cx, cy = x0 + size / 2, top + size / 2
        d.rectangle([x0, top, x0 + size, top + size], fill=(5, 8, 18), outline=(70, 56, 30))
        if not B:
            d.text((cx, cy), "—", font=self.f[14], fill=MUTED, anchor="mm")
            return
        sc = size / 2 / R
        cy_, sy_ = self._rot(rec)

        def scr(wx, wz):
            sx = wx * cy_ - wz * sy_
            sz = wx * sy_ + wz * cy_
            return cx + sx * sc, cy - sz * sc

        def clip(px, py, m=5):
            return min(max(px, x0 + m), x0 + size - m), min(max(py, top + m), top + size - m)

        for r in (10, 20, 40):
            d.ellipse([cx - r * sc, cy - r * sc, cx + r * sc, cy + r * sc], outline=(34, 34, 52))
        ps = float(self.feat.get("pos_scale") or 50.0)
        vs = float(self.feat.get("vel_scale") or 20.0)
        pts, marks = [(cx, cy)], []
        for key, rad, fill in (("waypoints", 3.5, AMBER), ("far_waypoints", 5, None)):
            if key in B:
                for w in B[key].reshape(-1, 3):
                    px, py = clip(*scr(w[0] * ps, w[2] * ps))
                    pts.append((px, py))
                    marks.append((px, py, rad, fill))
        if len(pts) > 1:
            d.line(pts, fill=(150, 110, 40), width=1)
        for px, py, rad, fill in marks:
            d.ellipse([px - rad, py - rad, px + rad, py + rad], fill=fill, outline=AMBER, width=2)
        if "bodies" in B:
            for b in B["bodies"].reshape(-1, 7):
                if b[0] < 0.5:
                    continue
                px, py = clip(*scr(b[1] * ps, b[3] * ps))
                ex, ey = clip(*scr(b[1] * ps + b[4] * vs * 0.5, b[3] * ps + b[6] * vs * 0.5), 1)
                d.line([(px, py), (ex, ey)], fill=BLUE, width=1)
                d.rectangle([px - 3.5, py - 3.5, px + 3.5, py + 3.5], fill=BLUE)
        if "pickups" in B:
            psc = float(self.feat.get("pickup_scale") or 20.0)
            for pk in B["pickups"].reshape(-1, 6):
                if pk[0] < 0.5:
                    continue
                px, py = clip(*scr(pk[2] * psc, pk[4] * psc))
                col = GOOD if pk[1] > 0.5 else (255, 230, 120)
                d.polygon([(px, py - 5), (px + 5, py), (px, py + 5), (px - 5, py)], fill=col)
        if "vel_cam" in B:  # the ball's velocity: where it is in 0.5 s
            v = B["vel_cam"] * vs
            ex, ey = clip(*scr(v[0] * 0.5, v[2] * 0.5), 1)
            d.line([(cx, cy), (ex, ey)], fill=INK, width=2)
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(214, 170, 110), outline=(60, 40, 10))

    def _motion_text(self, d, x0, y0, R, B):
        self._title(d, x0, y0, "模型输入（解码）")
        if not B:
            d.text((x0 + 140, y0 + 1), "TAS 控制中只有部分输入", font=self.f[12], fill=MUTED)
            return
        vs = float(self.feat.get("vel_scale") or 20.0)
        ps = float(self.feat.get("pos_scale") or 50.0)
        rows = []
        if "speed" in B:
            rows.append(("速度", f"{B['speed'][0] * vs:.1f}"))
        if "vel_path" in B:
            v = B["vel_path"] * vs
            rows.append(("沿路线 前", f"{v[2]:+.1f}"))
            rows.append(("横 / 竖", f"{v[0]:+.1f} / {v[1]:+.1f}"))
        if "ref_speed" in B:
            rows.append(("参考速度", " / ".join(f"{q:.0f}" for q in B["ref_speed"] * vs)))
        if "path_lateral" in B:
            rows.append(("离路线", f"{B['path_lateral'][0] * float(self.feat.get('path_lateral_scale') or 10):.2f}"))
        if "path_progress" in B:
            rows.append(("路线进度", f"{100 * B['path_progress'][0]:.1f}%"))
        if "lives" in B and "points" in B:
            rows.append(("生命 / 分数", f"{B['lives'][0] * 10:.0f} / {B['points'][0] * 1000:.0f}"))
        if "depth_margin" in B:
            dm = B["depth_margin"][0] * ps
            rows.append(("离死亡区", f"{dm:.1f}" if dm < 900 else "—"))
        half = (R - x0) / 2
        for i, (lab, val) in enumerate(rows[:8]):
            xx = x0 + (i // 4) * (half + 8)
            yy = y0 + 18 + (i % 4) * 15
            d.text((xx, yy), lab, font=self.f[12], fill=MUTED)
            d.text((xx + half - 10, yy), val, font=self.fb[12], fill=INK, anchor="ra")
        y = y0 + 18 + 4 * 15 + 3
        x = x0
        for col, lab, shape in ((AMBER, "路线点 近/远", "o"), (BLUE, "活动物体", "s"), ((255, 230, 120), "分数球", "d"),
                                (GOOD, "生命球", "d"), (INK, "0.5 秒后", "l")):
            if shape == "o":
                d.ellipse([x, y + 3, x + 8, y + 11], fill=col)
            elif shape == "s":
                d.rectangle([x, y + 3, x + 8, y + 11], fill=col)
            elif shape == "d":
                d.polygon([(x + 4, y + 2), (x + 9, y + 7), (x + 4, y + 12), (x - 1, y + 7)], fill=col)
            else:
                d.line([(x, y + 7), (x + 10, y + 7)], fill=col, width=2)
            d.text((x + 13, y), lab, font=self.f[11], fill=MUTED)
            x += 16 + int(d.textlength(lab, font=self.f[11])) + 8

    @staticmethod
    def _bar(d, x, y, w, v, col):
        v = float(v)
        v = max(0.0, min(1.0, v)) if math.isfinite(v) else 0.0
        d.rectangle([x, y, x + w, y + 9], fill=(22, 26, 40), outline=(60, 50, 30))
        if v > 0:
            d.rectangle([x + 1, y + 1, x + 1 + (w - 2) * v, y + 8], fill=col)

    @staticmethod
    def _arrow(d, x0, y0, x1, y1, col, width=2, head=7):
        dx, dy = x1 - x0, y1 - y0
        L = math.hypot(dx, dy)
        if L < 1.5:
            return
        ux, uy = dx / L, dy / L
        hl = min(float(head), L * 0.55)
        hw = hl * 0.54
        bx, by = x1 - ux * hl, y1 - uy * hl
        sx, sy = x1 - ux * (hl * 0.65), y1 - uy * (hl * 0.65)
        d.line([(x0, y0), (sx, sy)], fill=col, width=width)
        px, py = -uy * hw, ux * hw
        d.polygon([(x1, y1), (bx + px, by + py), (bx - px, by - py)], fill=col)

    @staticmethod
    def _clip_ray(cx: float, cy: float, x1: float, y1: float, box: tuple[float, float, float, float]):
        """Clip segment (cx, cy) -> (x1, y1) to box (xlo, ylo, xhi, yhi) while preserving ray direction."""
        xlo, ylo, xhi, yhi = box
        dx, dy = x1 - cx, y1 - cy
        t = 1.0
        if dx > 1e-9:
            t = min(t, (xhi - cx) / dx)
        elif dx < -1e-9:
            t = min(t, (xlo - cx) / dx)
        if dy > 1e-9:
            t = min(t, (yhi - cy) / dy)
        elif dy < -1e-9:
            t = min(t, (ylo - cy) / dy)
        t = max(0.0, t)
        return cx + dx * t, cy + dy * t

    @staticmethod
    def _finite(*vals) -> bool:
        return all(math.isfinite(v) for v in vals)

    @classmethod
    def _support_raw(cls, B: dict) -> dict:
        """Extract raw directional-frame 3D support/contact vectors with NaN/Inf and degenerate-normal guards."""
        if not B:
            return {"source": None, "items": [], "resultant": None, "geom_touch": False}
        # Prefer explicit geom_contact when present (strict airborne gate); fall back to contact_agg touch count.
        if "geom_contact" in B:
            gc = float(B["geom_contact"][0])
            geom_touch = math.isfinite(gc) and gc > 0.5
        elif "contact_agg" in B:
            nt = float(B["contact_agg"][3])
            geom_touch = math.isfinite(nt) and nt > 1e-4
        else:
            geom_touch = False

        items, resultant, source = [], None, None
        extra = {}
        if "pressure" in B or "pressure_agg" in B:
            source = "pressure"
            if "pressure" in B:
                extra["pressure_arr"] = B["pressure"]
                for i, c in enumerate(B["pressure"].reshape(-1, 7)):
                    pres, p, nx, ny, nz, rail_v = (float(c[0]), float(c[1]), float(c[2]), float(c[3]),
                                                   float(c[4]), float(c[6]))
                    if not cls._finite(pres, p, nx, ny, nz, rail_v) or pres <= 0.5 or p <= 1e-4:
                        continue
                    nh = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if not math.isfinite(nh) or nh <= 1e-6:
                        continue
                    nx, ny, nz = nx / nh, ny / nh, nz / nh
                    items.append({
                        "idx": i + 1, "mag": p, "rail": rail_v > 0.5,
                        "vec3": (nx * p, ny * p, nz * p), "unit3": (nx, ny, nz),
                        "tilt": math.degrees(math.atan2(math.hypot(nx, nz), ny)),
                    })
            if "pressure_agg" in B:
                pa = B["pressure_agg"]
                extra["pressure_agg_arr"] = pa
                tot, fx, fy, fz, nc = float(pa[0]), float(pa[1]), float(pa[2]), float(pa[3]), float(pa[4])
                if cls._finite(tot, fx, fy, fz, nc):
                    mag = math.sqrt(fx * fx + fy * fy + fz * fz)
                    if math.isfinite(mag) and mag > 1e-4:
                        horiz = math.hypot(fx, fz)
                        resultant = {
                            "mag": mag, "total": tot, "vert": fy, "horiz": horiz,
                            "tilt": math.degrees(math.atan2(horiz, fy)),
                            "vec3": (fx, fy, fz),
                            "n_contacts": int(round(nc * 4)),
                        }
        elif "contacts" in B or "contact_agg" in B or "normal_cam" in B:
            source = "contacts"
            if "contacts" in B:
                for i, c in enumerate(B["contacts"].reshape(-1, 8)):
                    pres, prox, nx, ny, nz, rail_v = (float(c[0]), float(c[1]), float(c[2]), float(c[3]),
                                                      float(c[4]), float(c[6]))
                    if not cls._finite(pres, prox, nx, ny, nz, rail_v) or pres <= 0.5 or prox < 0.95:
                        continue  # touching (CONTACT_TOUCH_GAP = 0.1 -> proximity >= 0.95)
                    nh = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if not math.isfinite(nh) or nh <= 1e-6:
                        continue
                    nx, ny, nz = nx / nh, ny / nh, nz / nh
                    mag = 0.72
                    items.append({
                        "idx": i + 1, "mag": mag, "rail": rail_v > 0.5,
                        "vec3": (nx * mag, ny * mag, nz * mag), "unit3": (nx, ny, nz),
                        "tilt": math.degrees(math.atan2(math.hypot(nx, nz), ny)),
                    })
            rn = None
            if "contact_agg" in B:
                ca = B["contact_agg"]
                cx_, cy_, cz_ = float(ca[0]), float(ca[1]), float(ca[2])
                if cls._finite(cx_, cy_, cz_) and math.sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_) > 1e-4:
                    rn = (cx_, cy_, cz_)
            elif "normal_cam" in B and ("geom_contact" not in B or geom_touch):
                nc = B["normal_cam"]
                cx_, cy_, cz_ = float(nc[0]), float(nc[1]), float(nc[2])
                if cls._finite(cx_, cy_, cz_) and math.sqrt(cx_ * cx_ + cy_ * cy_ + cz_ * cz_) > 1e-4:
                    rn = (cx_, cy_, cz_)
            if rn is not None:
                nh = math.sqrt(rn[0] ** 2 + rn[1] ** 2 + rn[2] ** 2)
                if math.isfinite(nh) and nh > 1e-6:
                    nx, ny, nz = rn[0] / nh, rn[1] / nh, rn[2] / nh
                    mag = 0.75
                    horiz = math.hypot(nx * mag, nz * mag)
                    resultant = {
                        "mag": mag, "total": mag, "vert": ny * mag, "horiz": horiz,
                        "tilt": math.degrees(math.atan2(math.hypot(nx, nz), ny)),
                        "vec3": (nx * mag, ny * mag, nz * mag),
                        "n_contacts": len(items),
                    }
        out = {"source": source, "items": items, "resultant": resultant, "geom_touch": geom_touch}
        out.update(extra)
        return out

    def _project_support(self, raw: dict, rec, B: dict, *, held: bool = False) -> dict:
        """Project raw directional-frame 3D vectors into Top-Down (sx right, sz up) and Cross-Section (lat, y)."""
        cy_, sy_ = self._rot(rec)
        if not self._finite(cy_, sy_):
            cy_, sy_ = 1.0, 0.0
        lx, lz = cy_, -sy_
        if B and "path_tangent_cam" in B:
            tx, tz = float(B["path_tangent_cam"][0]), float(B["path_tangent_cam"][1])
            if self._finite(tx, tz):
                th = math.hypot(tx, tz)
                if th > 1e-6:
                    lx, lz = tz / th, -tx / th

        def proj(vx, vy, vz):
            return vx * cy_ - vz * sy_, vy, vx * sy_ + vz * cy_, vx * lx + vz * lz

        items = [{
            "idx": it["idx"], "mag": it["mag"], "rail": it["rail"], "tilt": it["tilt"],
            "vec": proj(*it["vec3"]), "unit": proj(*it["unit3"]),
        } for it in raw["items"]]
        res = None
        if raw["resultant"] is not None:
            r = raw["resultant"]
            res = {
                "mag": r["mag"], "total": r["total"], "vert": r["vert"], "horiz": r["horiz"],
                "tilt": r["tilt"], "n_contacts": r["n_contacts"], "vec": proj(*r["vec3"]),
            }
        return {"source": raw["source"], "items": items, "resultant": res,
                "geom_touch": raw["geom_touch"], "held": held}

    def _support_vectors(self, rec, B: dict) -> dict:
        """Stateless 3D contact / support force extraction + projection (Top-Down +x right/+z up, Cross-Section lat/y)."""
        return self._project_support(self._support_raw(B), rec, B, held=False)

    def _resolve_support(self, kind: str, rec, B: dict, g: int, g_prev: int | None) -> tuple[dict, dict]:
        """Display-side anti-flicker resolution for 60 fps video frames:
        1) Window aggregation over [g_prev+1 .. g] when touching (bridges 1-PSI IVP seam handoffs).
        2) Contact-gated display hold up to SUPPORT_HOLD_FRAMES (~50 ms) ONLY while geom_contact == 1.
        3) Zero-lag clear on the first airborne frame (geom_contact == 0)."""
        eff_prev = g_prev
        if self._sv_last_g is None or g <= self._sv_last_g or (g - self._sv_last_g) > 30:
            self._sv_hold_raw = None
            self._sv_hold_left = 0
        elif eff_prev is None:
            eff_prev = self._sv_last_g

        raw = self._support_raw(B)
        raw_disp = raw
        held = False

        # (1) Within-frame tick window aggregation [g_prev+1 .. g] (only while currently touching)
        if (kind == "agent" and raw["source"] == "pressure" and raw["resultant"] is None
                and raw["geom_touch"] and eff_prev is not None and 0 < g - eff_prev <= 30 and len(self.step_f)):
            j_hi = int(np.searchsorted(self.step_f, g - 1, side="right")) - 1
            j_prev = (int(np.searchsorted(self.step_f, eff_prev - 1, side="right")) - 1
                      if eff_prev - 1 >= self.agent_start else -1)
            j_lo = max(0, j_prev + 1)
            for jj in range(j_hi - 1, j_lo - 1, -1):
                rj = self._support_raw(self._blocks("agent", self.p["steps"][jj]))
                if rj["resultant"] is not None:
                    raw_disp = dict(rj, geom_touch=True)
                    break

        # (2) Contact-gated display hold (<= SUPPORT_HOLD_FRAMES) vs zero-lag airborne clear
        if raw_disp["resultant"] is not None:
            self._sv_hold_raw = raw_disp
            self._sv_hold_left = self.SUPPORT_HOLD_FRAMES
        elif (raw["source"] == "pressure" and raw["geom_touch"]
              and self._sv_hold_raw is not None and self._sv_hold_left > 0):
            self._sv_hold_left -= 1
            raw_disp = dict(self._sv_hold_raw, geom_touch=True)
            held = True
        else:
            self._sv_hold_raw = None
            self._sv_hold_left = 0

        self._sv_last_g = g
        sv = self._project_support(raw_disp, rec, B, held=held)

        B_contacts = B
        if raw_disp is not raw and B:
            B_contacts = dict(B)
            if "pressure_arr" in raw_disp:
                B_contacts["pressure"] = raw_disp["pressure_arr"]
            if "pressure_agg_arr" in raw_disp:
                B_contacts["pressure_agg"] = raw_disp["pressure_agg_arr"]
        return sv, B_contacts

    @staticmethod
    def _support_status(sv: dict) -> tuple[str, tuple[int, int, int]]:
        """Permanent header-row status badge (never swaps with numeric rows)."""
        if sv["source"] is None:
            return "—", MUTED
        if sv["resultant"] is not None:
            if any(it["rail"] for it in sv["items"]):
                return "轨道", RAIL_COL
            return "着地", GOOD
        if sv.get("geom_touch"):
            return "接触", AMBER
        return "悬空", MUTED

    def _support_viz(self, d, x0, y0, R, rec, B, sv: dict | None = None):
        """Dual 3D support-force visualization: Top-Down horizontal (X right, Z up) + Route Cross-Section
        elevation (lateral vs vertical), plus live resultant & per-contact tilt/magnitude readout."""
        if sv is None:
            sv = self._support_vectors(rec, B)
        is_force = sv["source"] != "contacts"
        size = 98
        top = y0 + 20
        x1, x2, x3 = x0, x0 + size + 8, x0 + 2 * size + 20

        # ---- Plot 1: Top-Down Horizontal (strictly +x right, +z up) ----
        self._title(d, x1, y0, "支持力 · 俯视" if is_force else "法向 · 俯视")
        d.rectangle([x1, top, x1 + size, top + size], fill=(5, 8, 18), outline=(70, 56, 30))
        cx1, cy1 = x1 + size / 2, top + size / 2
        rad1 = 35.0
        box1 = (x1 + 3.0, top + 3.0, x1 + size - 3.0, top + size - 3.0)
        for frac, col in ((0.5, (28, 34, 52)), (1.0, (48, 56, 80))):
            rr = rad1 * frac
            d.ellipse([cx1 - rr, cy1 - rr, cx1 + rr, cy1 + rr], outline=col)
        d.line([(cx1 - rad1, cy1), (cx1 + rad1, cy1)], fill=(28, 34, 52))
        d.line([(cx1, cy1 - rad1), (cx1, cy1 + rad1)], fill=(28, 34, 52))
        d.text((cx1, top + 1), "前", font=self.f[11], fill=(128, 122, 106), anchor="ma")
        d.text((x1 + size - 2, cy1), "右", font=self.f[11], fill=(128, 122, 106), anchor="rm")

        # ---- Plot 2: Route Cross-Section Elevation (lateral right, vertical up) ----
        self._title(d, x2, y0, "支持力 · 截面" if is_force else "法向 · 截面")
        d.rectangle([x2, top, x2 + size, top + size], fill=(5, 8, 18), outline=(70, 56, 30))
        cx2, cy2 = x2 + size / 2, top + 68
        rad2 = 41.0
        box2 = (x2 + 3.0, top + 3.0, x2 + size - 3.0, top + size - 3.0)
        for deg in (30, 60, 120, 150):
            a = math.radians(deg)
            d.line([(cx2, cy2), (cx2 + math.cos(a) * rad2, cy2 - math.sin(a) * rad2)], fill=(24, 30, 46))
        r_lo = rad2 * 0.5
        d.arc([cx2 - r_lo, cy2 - r_lo, cx2 + r_lo, cy2 + r_lo], 0, 180, fill=(24, 30, 46))
        for frac, col in ((0.5, (28, 34, 52)), (1.0, (48, 56, 80))):
            rr = rad2 * frac
            d.arc([cx2 - rr, cy2 - rr, cx2 + rr, cy2 + rr], 180, 360, fill=col)
        d.line([(x2 + 4, cy2), (x2 + size - 4, cy2)], fill=(48, 56, 80))
        d.line([(cx2, cy2 - rad2), (cx2, cy2 + r_lo)], fill=(28, 34, 52))
        d.text((cx2, top + 3), "上", font=self.f[11], fill=(128, 122, 106), anchor="ma")
        d.text((x2 + 4, cy2 + 13), "左", font=self.f[11], fill=(128, 122, 106), anchor="lm")
        d.text((x2 + size - 4, cy2 + 13), "右", font=self.f[11], fill=(128, 122, 106), anchor="rm")

        # ---- Column 3: Live Force Telemetry (permanent header status; fixed metric rows) ----
        self._title(d, x3, y0, "合力与分量" if is_force else "接触法向")
        st_lab, st_col = self._support_status(sv)
        d.text((R, y0 + 1), st_lab, font=self.fb[12], fill=st_col, anchor="ra")
        if sv["source"] is None:
            d.text((cx1, cy1), "—", font=self.f[14], fill=MUTED, anchor="mm")
            d.text((cx2, cy2 - 14), "—", font=self.f[14], fill=MUTED, anchor="mm")
            d.text((x3, top + 24), "无接触数据", font=self.f[12], fill=MUTED)
            return

        res = sv["resultant"]
        items = sv["items"]
        supported = res is not None or bool(items)

        # Ball markers at plot centers (drawn beneath arrows)
        ball_fill = (118, 92, 58) if supported else (24, 28, 44)
        ball_out = (214, 170, 110) if supported else (88, 84, 74)
        if res is not None and res["vert"] > 0.05:
            rg = 5.5 + 7.5 * min(1.0, res["vert"])
            d.ellipse([cx1 - rg, cy1 - rg, cx1 + rg, cy1 + rg], outline=(176, 140, 52), width=1)
        d.ellipse([cx1 - 3.5, cy1 - 3.5, cx1 + 3.5, cy1 + 3.5], fill=ball_fill, outline=ball_out)
        d.ellipse([cx2 - 3.5, cy2 - 3.5, cx2 + 3.5, cy2 + 3.5], fill=ball_fill, outline=ball_out)

        # Component contact force vectors (clamped strictly inside plot boxes)
        for it in items:
            col = RAIL_COL if it["rail"] else SURF_COL
            sx, sy, sz, lat = it["vec"]
            ux, uy, uz, ulat = it["unit"]
            if math.hypot(ux, uz) > 0.15:
                px, py = self._clip_ray(cx1, cy1, cx1 - ux * 5.5, cy1 + uz * 5.5, box1)
                d.ellipse([px - 2.0, py - 2.0, px + 2.0, py + 2.0], fill=col)
            ex1, ey1 = self._clip_ray(cx1, cy1, cx1 + sx * rad1, cy1 - sz * rad1, box1)
            self._arrow(d, cx1, cy1, ex1, ey1, col, width=2, head=6)
            if math.hypot(ulat, uy) > 0.15:
                px, py = self._clip_ray(cx2, cy2, cx2 - ulat * 5.5, cy2 + uy * 5.5, box2)
                d.ellipse([px - 2.0, py - 2.0, px + 2.0, py + 2.0], fill=col)
            ex2, ey2 = self._clip_ray(cx2, cy2, cx2 + lat * rad2, cy2 - sy * rad2, box2)
            self._arrow(d, cx2, cy2, ex2, ey2, col, width=2, head=6)

        # Resultant support force vector (drawn on top in bold gold, clamped strictly inside plot boxes)
        if res is not None:
            sx, sy, sz, lat = res["vec"]
            ex1, ey1 = self._clip_ray(cx1, cy1, cx1 + sx * rad1, cy1 - sz * rad1, box1)
            if math.hypot(ex1 - cx1, ey1 - cy1) >= 2.5:
                self._arrow(d, cx1, cy1, ex1, ey1, AMBER, width=3, head=7)
            elif res["vert"] > 0.05:
                d.ellipse([cx1 - 2.8, cy1 - 2.8, cx1 + 2.8, cy1 + 2.8], fill=AMBER)
            ex2, ey2 = self._clip_ray(cx2, cy2, cx2 + lat * rad2, cy2 - sy * rad2, box2)
            if math.hypot(ex2 - cx2, ey2 - cy2) >= 2.5:
                self._arrow(d, cx2, cy2, ex2, ey2, AMBER, width=3, head=7)

        # Numeric readout in Column 3 (5 fixed rows inside height 98; labels never swap)
        mid = (x3 + R) / 2
        y = top
        d.text((x3, y), "合力" if is_force else "法向", font=self.f[12], fill=MUTED)
        d.text((mid + 6, y), "倾角", font=self.f[12], fill=MUTED)
        d.text((x3, y + 19), "竖直", font=self.f[12], fill=MUTED)
        d.text((mid + 6, y + 19), "水平", font=self.f[12], fill=MUTED)
        if res is None:
            d.text((mid - 6, y), "0.00", font=self.fb[13], fill=MUTED, anchor="ra")
            d.text((R, y), "—", font=self.fb[13], fill=MUTED, anchor="ra")
            d.text((mid - 6, y + 19), "+0.00", font=self.fb[12], fill=MUTED, anchor="ra")
            d.text((R, y + 19), "0.00", font=self.fb[12], fill=MUTED, anchor="ra")
        else:
            tcol = GOOD if res["tilt"] < 20 else (AMBER if res["tilt"] < 55 else BAD)
            d.text((mid - 6, y), f"{res['mag']:.2f}", font=self.fb[13], fill=AMBER, anchor="ra")
            d.text((R, y), f"{res['tilt']:.0f}°", font=self.fb[13], fill=tcol, anchor="ra")
            d.text((mid - 6, y + 19), f"{res['vert']:+.2f}", font=self.fb[12],
                   fill=GOOD if res["vert"] > 0.1 else INK, anchor="ra")
            d.text((R, y + 19), f"{res['horiz']:.2f}", font=self.fb[12], fill=INK, anchor="ra")

        for slot_i in range(2):
            yy = y + 40 + slot_i * 18
            if slot_i < len(items):
                it = items[slot_i]
                col = RAIL_COL if it["rail"] else SURF_COL
                d.ellipse([x3, yy + 3, x3 + 8, yy + 11], fill=col)
                tag = "轨" if it["rail"] else "面"
                d.text((x3 + 12, yy), f"力 {slot_i + 1} · {tag}", font=self.f[12], fill=INK)
                d.text((mid + 34, yy), f"{it['mag']:.2f}", font=self.fb[12], fill=col, anchor="ra")
                d.text((R, yy), f"倾 {it['tilt']:.0f}°", font=self.f[12], fill=MUTED, anchor="ra")
            else:
                d.ellipse([x3, yy + 3, x3 + 8, yy + 11], fill=(34, 38, 56))
                d.text((x3 + 12, yy), f"力 {slot_i + 1}", font=self.f[12], fill=MUTED)
                d.text((R, yy), "—", font=self.f[12], fill=MUTED, anchor="ra")

        # Inline legend row at bottom of telemetry column (never under plots)
        ly = y + 81
        lx = x3
        for col, lab in ((AMBER, "合力"), (RAIL_COL, "轨道"), (SURF_COL, "表面")):
            d.line([(lx, ly + 7), (lx + 12, ly + 7)], fill=col, width=3)
            d.text((lx + 16, ly), lab, font=self.f[11], fill=MUTED)
            lx += 20 + int(d.textlength(lab, font=self.f[11])) + 14

    def _contacts(self, d, x0, y0, B):
        """f8 contact slots (by direction from the route), the two largest contact pressures, the nearest rail on
        each side."""
        self._title(d, x0, y0, "接触（越近条越长）")
        y = y0 + 20
        if "contacts" in B:
            for name, c in zip(("右侧", "下方", "左侧", "其他"), B["contacts"].reshape(-1, 8)):
                on = c[0] > 0.5
                d.text((x0, y - 3), name, font=self.f[12], fill=INK if on else MUTED)
                self._bar(d, x0 + 36, y, 130, c[1] if on else 0, AMBER2)
                tags = " ".join(t for t, f in (("轨", c[6]), ("动", c[7])) if on and f > 0.5)
                d.text((x0 + 172, y - 3), tags, font=self.f[11], fill=BLUE)
                y += 15.5
        if "contact_agg" in B:
            a = B["contact_agg"]
            d.text((x0, y - 2), f"贴着 {a[3] * 4:.0f} 处 · 其中轨道 {a[4] * 2:.0f}", font=self.f[12], fill=MUTED)
        x1, y = x0 + 236, y0
        if "pressure" in B:
            self._title(d, x1, y, "压力 / 两侧轨道")
            y += 20
            for i, c in enumerate(B["pressure"].reshape(-1, 7)):
                on = c[0] > 0.5
                d.text((x1, y - 3), f"第 {i + 1}", font=self.f[12], fill=INK if on else MUTED)
                self._bar(d, x1 + 36, y, 150, c[1] if on else 0, BAD)
                d.text((x1 + 192, y - 3), "轨" if on and c[6] > 0.5 else "", font=self.f[11], fill=BLUE)
                y += 15.5
            if "pressure_agg" in B:
                d.text((x1, y - 3), "总和", font=self.f[12], fill=INK)
                self._bar(d, x1 + 36, y, 150, B["pressure_agg"][0], BAD)
                y += 15.5
        if "rails_lr" in B:
            r = B["rails_lr"].reshape(2, -1)
            for lab, rr in (("左轨", r[0]), ("右轨", r[1])):
                on = rr[0] > 0.5
                d.text((x1, y - 3), lab, font=self.f[12], fill=INK if on else MUTED)
                self._bar(d, x1 + 36, y, 150, rr[1] if on else 0, BLUE)
                y += 15.5

    def _reward(self, d, x0, y0, R, kind, rec, g):
        self._title(d, x0, y0, "奖励与价值")
        if kind != "agent" or rec is None or g <= self.agent_start:
            d.text((x0, y0 + 24), "TAS 控制中：没有奖励、价值或策略输出（智能体从接手帧开始控制）", font=self.f[12], fill=MUTED)
            return
        d.text((R, y0), f"价值估计 {rec['v']:+.2f}", font=self.fb[14], fill=AMBER, anchor="ra")
        r = rec["r"]
        d.text((x0, y0 + 20), "本步奖励", font=self.f[13], fill=INK)
        d.text((x0 + 70, y0 + 20), f"{r:+.4f}", font=self.fb[14], fill=GOOD if r >= 0 else BAD)
        d.text((R, y0 + 20), f"累计回报 {rec['ret']:+.2f}", font=self.fb[14], fill=INK, anchor="ra")
        terms = rec.get("terms") or {}
        half = (R - x0) / 2
        for n, (key, lab) in enumerate(TERM_LABELS):
            v = terms.get(key, 0.0)
            xx = x0 + (n % 2) * (half + 8)
            yy = y0 + 41 + (n // 2) * 15
            col = MUTED if abs(v) < 1e-9 else (GOOD if v > 0 else BAD)
            d.text((xx, yy), lab, font=self.f[12], fill=MUTED)
            d.text((xx + half - 10, yy), f"{v:+.4f}", font=self.f[12], fill=col, anchor="ra")

    def _strips(self, d, x0, y0, R, B, n_obs: int):
        """Every number of the observation, block by block: amber > 0, blue < 0 (normalised, clipped at 1)."""
        self._title(d, x0, y0, "全部输入（按块；橙 = 正，蓝 = 负）")
        d.text((R, y0 + 1), f"每步 {n_obs} 个数" if n_obs else "", font=self.f[12], fill=MUTED, anchor="ra")
        if not B:
            return
        y = y0 + 20
        used, rows = set(), []
        for lab, names in self.GROUPS:
            v = [B[nm] for nm in names if nm in B]
            used.update(nm for nm in names if nm in B)
            if v:
                rows.append((lab, np.concatenate(v)))
        rest = [B[nm] for nm in B if nm not in used]
        if rest:
            rows.append(("其他", np.concatenate(rest)))
        wmax = R - x0 - 90
        gap = 3
        rh = max(8, min(20, (H - 12 - y) // max(len(rows), 1) - gap))
        for lab, v in rows:
            d.text((x0, y + rh / 2), lab, font=self.f[12], fill=MUTED, anchor="lm")
            d.text((x0 + 84, y + rh / 2), str(len(v)), font=self.f[11], fill=(110, 104, 90), anchor="rm")
            cw = wmax / len(v)
            xx = x0 + 90
            for j, q in enumerate(v):
                q = max(-1.0, min(1.0, float(q)))
                base = AMBER if q >= 0 else BLUE
                col = tuple(int(16 + (c - 16) * abs(q) ** 0.6) for c in base)
                d.rectangle([xx + j * cw, y, xx + (j + 1) * cw - (1 if cw >= 3 else 0), y + rh], fill=col)
            y += rh + gap


def render_overlay(work: Path, frames: np.ndarray, panel: dict, meta_pub: dict, dst: Path, *, fps: float,
                   crf: int = 24, maxrate: str | None = None, preset: str = "fast", threads: int = 6,
                   priority: str = "normal", encoder: str = "auto", nvenc_gpu: int = 0,
                   log=print, upto: int | None = None,
                   audio_wav: Path | None = None, audio_bitrate: str = "128k") -> Path:
    """Decode the captured video, put the panel next to every frame and encode the published file (its first `upto`
    video frames only, when given: a capture whose tail ran longer than wanted). When `audio_wav` is given, muxes
    48 kHz stereo AAC alongside the video and reserves bitrate headroom to stay safely under 64 MiB."""
    from PIL import Image
    cap = json.loads((work / "capture.json").read_text(encoding="utf-8"))
    if tuple(cap.get("size") or ()) not in ((1024, 768), (GAME_W, H)):  # 4:3: scaled to the game area
        raise RuntimeError(f"capture size {cap.get('size')} is not 4:3 (1024x768 or {GAME_W}x{H})")
    rows = cap["rows"]
    nvid = int(cap["video_frames"])
    cut = upto is not None and upto < nvid
    nvid = min(nvid, upto) if upto is not None else nvid
    game_frame = np.zeros(nvid, np.int64)
    for first, rep, gf, _ms in rows:
        game_frame[first:min(first + rep, nvid)] = gf
    pn = Panel(panel, frames, meta_pub)
    if maxrate is None:  # the dashboard serves media up to 64 MB (server.MEDIA_MAX); reserve headroom for AAC audio
        ak = capture._parse_bitrate_k(audio_bitrate) if audio_wav is not None else 0
        maxrate = capture.maxrate_for(nvid / fps, limit_mb=59.0 if audio_wav is not None else 60.0,
                                      audio_bitrate_k=ak)
    ff = capture.ffmpeg_exe()
    scale = [] if tuple(cap["size"]) == (GAME_W, H) else ["-vf", f"scale={GAME_W}:{H}:flags=lanczos"]
    bufsize = f"{int(maxrate[:-1]) * 2}k" if maxrate.endswith("k") and maxrate[:-1].isdigit() else "2800k"
    enc_cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-"]
    if audio_wav is not None:
        enc_cmd += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0"]
    else:
        enc_cmd += ["-an"]
    enc_name, v_args = capture.video_encode_args(
        crf=crf, maxrate=maxrate, bufsize=bufsize, preset=preset, threads=threads,
        encoder=encoder, nvenc_gpu=nvenc_gpu,
    )
    enc_cmd += v_args
    if audio_wav is not None:
        enc_cmd += ["-af", "apad", "-c:a", "aac", "-b:a", audio_bitrate, "-ac", "2", "-ar", "48000", "-shortest"]
    enc_cmd += ["-movflags", "+faststart", str(dst)]
    flags = capture.process_priority_flags(priority)
    fsize = GAME_W * H * 3
    canvas = Image.new("RGB", (W, H))
    last_g, last_panel = None, None
    dec = None
    enc = None
    err_chunks: list[bytes] = []
    err_thread = None
    enc_broken_pipe = False
    render_ok = False
    frames_written = 0
    t0 = time.time()
    try:
        dec = subprocess.Popen([ff, "-hide_banner", "-loglevel", "error", "-threads", "4",
                                "-i", str(work / "capture.mp4")] + scale +
                               ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE,
                               stdin=subprocess.DEVNULL, creationflags=flags)
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=flags)

        def _drain_stderr(stream):
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    err_chunks.append(chunk)
            except OSError:
                pass

        err_thread = threading.Thread(target=_drain_stderr, args=(enc.stderr,), daemon=True)
        err_thread.start()

        for j in range(nvid):
            buf = dec.stdout.read(fsize)
            if len(buf) < fsize:
                raise RuntimeError(f"capture ended at video frame {j} of {nvid}")
            canvas.paste(Image.frombuffer("RGB", (GAME_W, H), buf, "raw", "RGB", 0, 1), (0, 0))
            g = int(game_frame[j])
            if g != last_g:
                last_panel = pn.draw(g, g_prev=last_g)
                last_g = g
            canvas.paste(last_panel, (GAME_W, 0))
            try:
                enc.stdin.write(canvas.tobytes())
                frames_written += 1
            except OSError as e:
                if isinstance(e, BrokenPipeError) or e.errno in (errno.EPIPE, errno.EINVAL) or enc.poll() is not None:
                    enc_broken_pipe = True
                    break
                raise
        if not enc_broken_pipe and not cut and dec.stdout.read(1):
            raise RuntimeError(f"the capture has more than the {nvid} frames its sidecar lists")
        render_ok = not enc_broken_pipe
    finally:
        if dec is not None:
            need_kill = cut or enc_broken_pipe or not render_ok
            try:
                if need_kill and dec.poll() is None:
                    dec.kill()
            except OSError:
                pass
            try:
                if dec.stdout is not None:
                    dec.stdout.close()
            except OSError:
                pass
            try:
                dec.wait(timeout=10)
            except Exception:
                try:
                    dec.kill()
                    dec.wait(timeout=5)
                except Exception:
                    pass
        if enc is not None:
            try:
                if enc.stdin is not None:
                    enc.stdin.close()
            except OSError:
                pass
            try:
                if not render_ok and not enc_broken_pipe and enc.poll() is None:
                    enc.kill()
                    enc.wait(timeout=5)
                else:
                    enc.wait(timeout=30)
            except Exception:
                try:
                    enc.kill()
                    enc.wait(timeout=5)
                except Exception:
                    pass
            if err_thread is not None:
                err_thread.join(timeout=5)
            try:
                if enc.stderr is not None:
                    enc.stderr.close()
            except OSError:
                pass
    enc_err = b"".join(err_chunks).decode("utf-8", "replace")
    if enc.returncode != 0:
        raise RuntimeError(f"overlay encode failed: {enc_err[-500:]}")
    if enc_broken_pipe or frames_written < nvid:
        raise RuntimeError(f"overlay encoder stopped early at frame {frames_written}/{nvid}: {enc_err[-500:]}")
    if dec.returncode != 0 and not cut:
        raise RuntimeError(f"decoding the capture failed (exit {dec.returncode})")
    log(f"  overlay ({enc_name}): {nvid} frames in {time.time() - t0:.0f}s, {dst.stat().st_size} bytes")
    return dst
