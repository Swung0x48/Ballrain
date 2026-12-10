"""Rollout worker: one OS process per game copy, collecting fixed-length chunks with its own policy snapshot.

Why not a vector env: gymnasium / SB3 vector envs step all copies in lockstep, so every new game process (3-5 s:
launch, level load, prefix replay) stalls all the others. Measured on L1 curriculum starts with a random policy,
8 copies: 80 decision steps/s in lockstep (AsyncVectorEnv) against 222 steps/s for 8 independent processes
(docs/observations.md 7.1). Each worker here steps its own BallanceEnv (including its resets) and sends chunks of
`chunk` steps to the learner; after each update the learner broadcasts the new weights, the observation
statistics and the curriculum state, which the worker picks up at its next chunk boundary (at most one update
stale; PPO's ratio uses the behaviour log-probs stored with the chunk).

Per-episode limits (worker-side truncation, bootstrapped like a time limit, logged as end "cap" / "stall"):
- frame cap: cap_mult x the start record's remaining time from the episode's start (TAS start k, or the start of the
  sector for a respawn) + cap_extra_s;
- stall: the projection's arc length has not grown by stall_progress units for stall_s seconds of game time.
A forced truncation ends the game process (env.reset() in the middle of a life starts a new process).

Early respawns (WorkerSpec.p_early_respawn < 1): after a BallOff whose respawn sector the start record enters before
the curriculum frontier, the respawn life is skipped with probability 1 - p_early_respawn: the game process ends and the
next episode is a new curriculum start; the dead episode's record carries respawn_skipped = True.
WorkerSpec.skip_respawn_from_sector > 0 skips every respawn life in that sector or later the same way (no draw).

Run directories: after a process ends its meta (.json) is read for the run statistics; with prune="finish"
non-finishing runs are deleted and finishing runs keep only the .json, .tas and events.txt (disk: a run
directory is about 1.8 MB, mostly level.msg); prune="none" keeps everything (evaluation).
"""
from __future__ import annotations

import ctypes
import inspect
import json
import math
import os
import queue
import shutil
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..branch_rules import DEFAULT_RULES

KEEP_FILES_SUFFIX = (".json", ".tas")
KEEP_FILES = ("events.txt", "trace.txt")

try:
    if os.environ.get("BALLRAIN_NO_NUMBA"):
        raise ImportError("disabled")
    import numba as _numba
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _numba = None
    _HAVE_NUMBA = False


def _norm_1d_nb(x32, mean32, inv32, m64, i64, k, clip, out):
    c32 = np.float32(clip)
    nc32 = np.float32(-clip)
    for j in range(k):
        v = (float(x32[j]) - m64[j]) * i64[j]
        if v < -clip:
            v = -clip
        elif v > clip:
            v = clip
        out[j] = np.float32(v)
    for j in range(k, x32.shape[0]):
        v32 = (x32[j] - mean32[j]) * inv32[j]
        if v32 < nc32:
            v32 = nc32
        elif v32 > c32:
            v32 = c32
        out[j] = v32


if _HAVE_NUMBA:
    _norm_1d_nb = _numba.njit(cache=True, nogil=True)(_norm_1d_nb)


def _limit_blas_threads(n: int = 1) -> None:
    """Best-effort cap on OpenBLAS/MKL worker threads inside rollout worker processes.
    Prevents 12-58 worker processes from spawning N_cores BLAS threads each on batch=1 matmuls."""
    for env_k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(env_k, str(n))
    try:
        import threadpoolctl  # type: ignore
        threadpoolctl.threadpool_limits(limits=n)
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        np_dir = Path(np.__file__).parent
        cands = []
        for d in (np_dir.parent / "numpy.libs", np_dir / ".dylibs", np_dir):
            if d.is_dir():
                cands.extend(d.glob("*openblas*"))
                cands.extend(d.glob("*mkl_rt*"))
        for p in cands:
            if p.suffix.lower() not in (".dll", ".so", ".dylib") and ".so." not in p.name:
                continue
            try:
                lib = ctypes.CDLL(str(p))
            except OSError:
                continue
            for fn in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                       "openblas_set_num_threads", "MKL_Set_Num_Threads"):
                setter = getattr(lib, fn, None)
                if setter is not None:
                    try:
                        setter.argtypes = [ctypes.c_int]
                        setter(int(n))
                    except Exception:  # noqa: BLE001
                        pass
    except Exception:  # noqa: BLE001
        pass


@dataclass
class WorkerSpec:
    wid: int
    copy: str
    env: object  # ballrain.env.EnvConfig (copy / seed set by the learner)
    seed: int
    chunk: int = 128
    hidden: tuple = (256, 256)
    activation: str = "tanh"
    layer_norm: bool = False
    cap_mult: float = 2.5
    cap_extra_s: float = 10.0
    stall_s: float = 10.0
    stall_terminal: bool = False  # a stall ends the episode as a failure (terminal, death penalty + refund) instead of a truncation
    stall_extra: float = 0.0  # added to the stall penalty
    # stall_compensate: divide the stall penalty by gamma ** (stall window in steps): the penalty arrives a stall window
    # after the decision to stop, so undiscounted it is cheaper than dying now (the "stall because of death_refund" hole)
    stall_compensate: bool = False
    # stall_speed: while the ball moves faster than this (units / s) the stall clock does not run, so a deliberate run-up
    # (back first, then forward: no new arc progress for a while) is not cut; stall_max_s bounds the time without new
    # progress regardless of speed (no endless oscillation). None = the stall clock only looks at arc progress
    stall_speed: float | None = None
    stall_max_s: float = 15.0
    gamma: float = 0.997
    respawn_stall_s: float | None = None  # stall limit of respawn lives (ball at rest at the checkpoint); None = stall_s
    stall_progress: float = 5.0
    prune: str = "finish"  # "finish" | "none"
    trace_sample: float = 0.0  # fraction of game processes run with an agent-mode trace and kept whatever the outcome
    #                            (export spot-checks of an approximate backend: scripts/sim2real_m2.py spotcheck)
    launcher_factory: object = None  # tests (ballrain.fakegame.FakeLauncher)
    max_reset_failures: int = 6
    # start_tags (the learner's mastered-state anchor, scripts/train_m2.py --anchor-mastered): every episode carries
    # "start_tag" {kind, frame, sector, source} and every chunk "start_tags" (the tags of the lives it holds), "start_ref"
    # (per row: index into start_tags, -1 = none) and "past_cp" (per row: the life had already reached a later sector
    # than it started in when the row was observed). Off: chunks and episodes exactly as before
    start_tags: bool = False
    extra: dict = field(default_factory=dict)
    # route probes: {name: [xmin, xmax, zmin, zmax]} world boxes; every episode records which boxes the ball entered and in
    # which box (if any) it was last seen before a BallOff (e.g. a TAS shortcut vs the detour around it)
    route_probes: dict = field(default_factory=dict)
    # sub-goal gates (training-side shaping, off by default): {name: {"center": [x, y, z], "radius": r, "bonus": b,
    # "min_speed": v (horizontal, ball speed units), "heading": deg (atan2(vz, vx)), "heading_tol": deg}}; the first time in
    # an episode the ball is within radius of center and meets the speed / heading conditions, the step's reward gets
    # +bonus (term "gate_bonus"); each gate pays at most once per episode. Box form instead of center / radius:
    # {"boxes": [[xmin, xmax, zmin, zmax, y_above], ...], "bonus": b}: the ball centre inside any box above its y_above
    gates: dict = field(default_factory=dict)
    # split bonus (off when split_k = 0): at every checkpoint / LevelFinish reached in a life, k * (t_ref - t_agent) /
    # max(t_ref, split_min_ref_s) clipped to [-k, k]; t_agent = IGT of the life since its start or the previous checkpoint,
    # t_ref = the start record's IGT over the same stretch (TAS starts: from the hand-over frame; respawn / at-rest
    # starts: from the checkpoint crossing / the start frame + split_rest_allow_s for starting at rest)
    split_k: float = 0.0
    split_min_ref_s: float = 5.0
    split_rest_allow_s: float = 1.0
    # extra reference time for segments that cross a section the reference line routes differently from the TAS:
    # [[lo_frame, hi_frame, seconds], ...]: a segment that starts before TAS frame lo and ends at or after hi gets +seconds
    split_extra: list = field(default_factory=list)
    # slow split = failure (off when empty): {"lag_s": X, "penalty": P (optional), "min_ref_s": M (optional)}. At a
    # checkpoint / LevelFinish, a split (the same stretch as the split bonus: from the life's hand-over or its previous
    # checkpoint, so inherited lag never counts) with t_agent - t_ref > X ends the life as a failure: reward P (default:
    # a death's, -(death_penalty + death_refund x sector progress paid)), term "slow_fail", end "slow_fail", the game
    # process ends like a terminal stall. Splits with t_ref < M (default 0) are not judged. getattr-read
    slow_fail: dict = field(default_factory=dict)
    # early respawns: after a BallOff whose respawn sector the start record enters before the curriculum frontier (TAS
    # cross frame < frontier: a stretch the curriculum has not reached), the respawn life is played with this probability;
    # otherwise the game process ends and the next episode is a new curriculum start (episode record respawn_skipped).
    # 1.0 = always play it (the old behaviour); respawns at or after the frontier are always played
    p_early_respawn: float = 1.0
    # penalty zones (off when empty): {name: {"box": [xmin, xmax, zmin, zmax], "y_below": y, "penalty": p}}: each time the
    # ball centre enters the box below y_below (e.g. L1's sector-2 pit, where the ball cannot reach the TAS line again),
    # the step's reward gets -penalty (default 1.5, term "zone_penalty") and the life goes on; the zone re-arms once the
    # ball has left it (outside the box or zone_rearm above y_below). Counted per episode (zone_entries)
    zones: dict = field(default_factory=dict)
    # A contact zone instead of a box: {"rail_touches": n, "s": [lo, hi], "penalty": p}: the ball touches at least n rails
    # (the contact block's n_rail_touch, needs FeatureConfig.contacts; a double rail is two rail contacts) while the
    # route s is in [lo, hi]. Once per life (no re-arm: contacts flicker while the ball rolls in a double rail).
    # "terminal": true on a zone (box or contact): entering it also ends the life there as a failure (terminal, no
    # bootstrap, end "zone_terminal"); the penalty still applies. Without the key the life goes on (unchanged).
    # "min_steps": n on a contact zone: it fires only after n consecutive steps with the rail-touch count reached (the
    # count resets on a step without it), so a brush of another rail while hopping between rails does not fire
    # "speed_below": v on a box zone: it counts as entered only while the ball's horizontal speed (own displacement per
    # second) is under v inside the box, for "min_steps" consecutive steps (default 1), and only in a life that was
    # outside the box before (hand-overs inside it are not judged). With "terminal": true: braking there ends the life
    zone_rearm: float = 1.0
    # unclimbable-wall push (off when wall_push_rate = 0): while the ball touches a wall (mindist gap <= wall_gap, contact
    # normal |n_y| <= wall_max_ny) whose top is more than wall_min_rise above the ball's lowest point (user: a wall higher
    # than about half a ball can never be climbed; ball radius ~2), the action pushes into it (cosine >= wall_push_cos
    # with the wall's inward normal) and the route progress is below wall_max_progress units / s, each step pays
    # -wall_push_rate x its game seconds (term "wall_push"). Only inside the penalty zones marked "wall_push": true
    # (ball inside the zone's box below its y_below), unless wall_push_everywhere (the old behaviour: on the whole
    # route, where it also fired along the normal section-A line; it was first suspected of the r6 collapse at
    # alt-line s ~360, but the collapse came back with zone-limited wall push: see runtime EXPERIMENTS, 2026-11-17)
    wall_push_rate: float = 0.0
    wall_push_everywhere: bool = False
    # zone_stall_exempt: a life that has entered a penalty zone pays no stall penalty when it ends by stall (it still
    # ends there, terminal with --stall-terminal, and keeps the one-off zone penalty): a pit life costs less than a death
    zone_stall_exempt: bool = False
    # rail-end gate (off when empty): {"s": route arc length, "below": TAS frame (default 4000), "follow_frontier": bool}:
    # with follow_frontier the effective "below" is min(below, curriculum frontier), so band / curriculum starts at or
    # after the frontier always play through once the frontier moves below "below". A 小节-1 life that did not
    # start at or after TAS frame `below` (a TAS / at-rest start below it, a level start, or a 小节-1 respawn) is truncated
    # (bootstrapped, end "gate_truncate", not a failure) once its route arc length reaches s while still in 小节 1. L1 r6:
    # lives started on the early 小节 1 stretch stop at the entry rail end, before the flight onto platform A, so their
    # missed landings (middle-floor falls) cannot bleed into the 4100+ starts' landing; the value there comes from the
    # starts at / after `below`. Read with getattr: a bridge's older pickled WorkerSpec has no such field
    rail_gate: dict = field(default_factory=dict)
    # respawn_level_starts: in a process started from level load (k = 0) every respawn life is played, whatever
    # p_early_respawn says (from-spawn training: the agent's own approach, deaths and respawns included); getattr-read
    respawn_level_starts: bool = False
    # skip_respawn_from_sector (0 = off): a BallOff whose respawn sector (the sector at death) is >= this value never
    # plays its respawn life, in any process (level starts included): the process ends and a new curriculum start
    # follows (respawn_skipped). Set by a bridge for engines that crash on such respawns (remote_worker_m2.py
    # --skip-respawn-from-sector; L2 r8: the 2002-physics SimTool crashes on the 盘点-4 paper-ball respawn, see
    # runtime/m2-train/r8-prep/simtool-2002-respawn-crash.md); getattr-read
    skip_respawn_from_sector: int = 0
    # perturb_starts (off when empty): {"frames": [lo, hi], "steps": [a, b], "p": p}. A TAS start (kind "tas") handed
    # over at a record frame in [lo, hi] is, with probability p, followed by a prefix of n uniformly random actions (n in
    # [a, b] agent steps, drawn from the worker's own rng) played before the policy takes over: the life starts wherever
    # that real engine state lands (beside / off the TAS line, other speed and heading), not at an edited state. The
    # prefix steps are not part of the life (no rows, rewards discarded); the life records its TAS frame and the prefix
    # actions (episode perturb_frame / perturb_actions) so it replays exactly. A prefix that ends the life (death,
    # truncation) is dropped and a new start is drawn. Read with getattr: an older pickled WorkerSpec has no such field
    perturb_starts: dict = field(default_factory=dict)
    # counter randomisation (off when empty): in a game process not started from level load (TAS / at-rest starts and
    # their respawns) every life draws one set of counter-feature values and the observations of that life carry them
    # instead of the true ones: {"lives": {"values": [...], "p": [...]} (replaced), "sr_s": [lo, hi], "points": [lo, hi]
    # (uniform offsets added)}, raw feature units. Level-start processes keep their true counters. L1 r7: TAS starts
    # always see 3 lives, and a from-spawn life with fewer took the 小节-4 spiral corners fatally. getattr-read
    counter_rand: dict = field(default_factory=dict)
    # window death (off when empty): {"s": [lo, hi], "fee": F, "ema": a}. A BallOff whose route s before the fatal step
    # is in [lo, hi) costs the fixed fee F and nothing else: the step's death, death_refund and pickup_death_life terms
    # are taken out (term "window_death" = -F) and the life ends as a truncation, bootstrapped with the value a survivor
    # carries at that point of the route: this worker's running mean (rate a, default 0.05) of the critic's value at a
    # living ball's first step into each "bin"-unit route bin of the window (default 5), taken for the death's bin (the
    # nearest bin with a sample; none yet: the value of the pre-death row) instead of a terminal with value 0, so the lost
    # future is not charged and a death mid-window does not skip the rest of the window's time cost.
    # Deaths outside the window are unchanged; the episode end stays "BallOff".
    # A stretch specialist's opt-in (user 2026-11-29: lower death cost, cut at death). getattr-read
    window_death: dict = field(default_factory=dict)
    wall_gap: float = 0.1
    wall_max_ny: float = 0.5
    wall_min_rise: float = 2.0
    wall_push_cos: float = 0.5
    wall_max_progress: float = 2.0
    actor_heads: str = "single"


def in_zone(pos, zone: dict, margin: float = 0.0) -> bool:
    """Ball centre inside the zone's box and below its y_below (+ margin)."""
    x0, x1, z0, z1 = zone["box"]
    return bool(x0 <= pos[0] <= x1 and z0 <= pos[2] <= z1 and pos[1] < zone["y_below"] + margin)


def push_direction(keys: int, world_actions: bool, cam_matrix=None) -> np.ndarray:
    """Horizontal unit world direction the arrow keys push (zeros without arrows). world_actions: the keys are world
    directions (UP +z, DOWN -z, RIGHT +x, LEFT -x, ballrain.env); otherwise camera arrows under cam_matrix."""
    from ballrain import tas
    from ballrain.env import key_push_dirs
    if not isinstance(keys, (int, np.integer)):
        return np.zeros(3)
    if world_actions or cam_matrix is None:
        v = np.array([bool(keys & tas.KEY_RIGHT) - bool(keys & tas.KEY_LEFT), 0.0,
                      bool(keys & tas.KEY_UP) - bool(keys & tas.KEY_DOWN)], np.float64)
    else:
        dirs = key_push_dirs(cam_matrix)
        v = sum((dirs[b] for b in (tas.KEY_UP, tas.KEY_DOWN, tas.KEY_LEFT, tas.KEY_RIGHT) if keys & b), np.zeros(3))
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3)


def unclimbable_walls(pos, radius: float, normals, gaps, ray_down, gap: float = 0.1, max_ny: float = 0.5,
                      min_rise: float = 2.0, probe_up: float = 6.5) -> list:
    """Horizontal unit normals (pointing from the wall to the ball) of the walls the ball touches that rise more than
    min_rise above its lowest point. normals / gaps: the mindist entries (ballrain.features.mind_normals, MIND gap);
    ray_down(P) -> (y, tri) of the static geometry (TriangleSet.ray_down). The wall top: a vertical ray just behind the
    contact point, from probe_up above the ball's lowest point (walls taller than probe_up, or movable bodies, which
    are not in the static geometry, are not counted)."""
    pos = np.asarray(pos, np.float64)
    bottom = pos[1] - radius
    out = []
    for n, g in zip(np.asarray(normals, np.float64).reshape(-1, 3), np.asarray(gaps, np.float64).ravel()):
        if g > gap or abs(n[1]) > max_ny:
            continue
        nh = np.array([n[0], 0.0, n[2]])
        ln = np.linalg.norm(nh)
        if ln < 1e-9:
            continue
        nh /= ln
        cp = pos - n * (radius + g)
        probe = cp - nh * 0.25
        probe[1] = bottom + probe_up
        y, _ = ray_down(probe[None, :])
        top = float(y[0])
        if not np.isnan(top) and top > bottom + min_rise:
            out.append(nh)
    return out


def wall_push_hit(push, walls, cos_min: float = 0.5) -> bool:
    """The push direction points into one of the walls (cosine with the wall's inward normal >= cos_min)."""
    if not np.any(push):
        return False
    return any(float(np.dot(push, -w)) >= cos_min for w in walls)


WINDOW_DEATH_TERMS = ("death", "death_refund", "pickup_death_life")


def window_death_adjust(wd: dict, term: bool, end, s_before, r: float, terms: dict | None):
    """WorkerSpec.window_death on one env step: (reward, reward terms, hit). Off (empty wd), no death, or a death outside
    the window: the inputs unchanged and hit False. A BallOff with s_before in [lo, hi): the death terms taken out of the
    reward, the fee charged instead (term "window_death"), hit True (the caller turns the terminal into a truncation)."""
    if not wd or not term or end != "BallOff" or s_before is None:
        return r, terms, False
    lo, hi = (float(x) for x in wd["s"])
    if not lo <= float(s_before) < hi:
        return r, terms, False
    t = dict(terms or {})
    drop = sum(float(t.pop(k, 0.0)) for k in WINDOW_DEATH_TERMS)
    fee = float(wd.get("fee", 0.0))
    t["window_death"] = -fee
    return r - drop - fee, t, True


def window_death_ema(boot, value: float, rate: float):
    """Running mean of the critic's value in one route bin (WorkerSpec.window_death "ema")."""
    return float(value) if boot is None else (1.0 - rate) * boot + rate * float(value)


def window_death_bin(wd: dict, s) -> int | None:
    """The window's route bin of s (WorkerSpec.window_death "bin", default 5 units), None outside [lo, hi)."""
    if s is None:
        return None
    lo, hi = (float(x) for x in wd["s"])
    return int((float(s) - lo) // float(wd.get("bin", 5.0))) if lo <= float(s) < hi else None


def window_death_boot(boot: dict, b: int, fallback: float) -> float:
    """Survivor value for a death in bin b: that bin's running mean, else the nearest bin's, else the fallback."""
    if not boot:
        return float(fallback)
    return float(boot[min(boot, key=lambda k: (abs(k - b), k))])


def stall_age(ep, frame, s, branch, speed, progress, pause_speed, hard_limit, window, rules=DEFAULT_RULES):
    """Age in game frames. Never compare odometers across a route switch."""
    if s is not None and (branch != ep.stall_branch or s > ep.mark_s + progress):
        ep.mark_s, ep.mark_frame = s, frame
        ep.stall_branch = branch
    since = frame - ep.mark_frame
    if pause_speed is not None:
        # On the board a supported climb below 3 m/s is normal. Keep the hard
        # no-new-metres limit so lateral motion cannot postpone a stall forever.
        threshold = min(rules.stall_pause_speed, pause_speed) if branch else pause_speed
        if speed is not None and speed > threshold:
            ep.move_frame = frame
        since = min(since, frame - ep.move_frame)
        if frame - ep.mark_frame >= hard_limit:
            since = window
    return since


class _Episode:
    def __init__(self, info: dict, env, version: int, cap_frames: int | None):
        self.id = 0
        st = info.get("start") or {}
        self.d = {"kind": st.get("kind"), "start_frame": int(st.get("frame") or 0), "copy": st.get("copy"),
                  "start_sector": int(info.get("sector") or 0), "start_sr_ms": float(info.get("sr_ms") or 0.0),
                  "version_start": version, "run_id": info.get("run_id"), "new_process": bool(st.get("new_process")),
                  "cap_frames": cap_frames, "t_wall_start": time.time(),
                  # headless: the contact order of this process (e.g. "retail:<seed>"); None on retail
                  "ball_order": getattr(getattr(getattr(env, "session", None), "handle", None), "ball_order", None)}
        pt = st.get("perturb")
        if pt:  # WorkerSpec.perturb_starts: the TAS frame and the random prefix this life started after
            self.d["perturb_frame"] = int(pt["frame"])
            self.d["perturb_actions"] = "".join(str(int(x)) for x in pt["actions"])
        self.ret = 0.0
        self.steps = 0
        self.max_sector = self.d["start_sector"]
        self.terms: dict = {}
        self.jumps = 0
        self.s0 = env.reward.s
        self.end_branch = (bool(info.get("branch")), info.get("branch_id"))
        self.last_branch_s = info.get("branch_progress_sample")
        self.best_s = env.reward.s if env.reward.s is not None else -np.inf
        self.mark_s, self.mark_frame = self.best_s, 0
        self.stall_branch = bool(info.get("branch"))
        if self.stall_branch and env.branch_rules.stall_odometer == "local_s" and "local_s" in info:
            self.mark_s = info["local_s"]
        if "branch_rest_failures" in st:
            self.d["branch_rest_failures"] = st["branch_rest_failures"]
        if st.get("kind") in ("branch_moving", "branch_moving_fallback"):
            self.d.update(branch_move_member=st.get("branch_id", st.get("branch_move_member")),
                          branch_move_phase=st.get("phase"), branch_move_station=st.get("branch_move_station"),
                          branch_move_offset=st.get("branch_move_offset"),
                          branch_rest_error=st.get("branch_rest_error"))
        self.move_frame = 0
        self.actions = np.zeros(env.action_space.n, np.int64)
        self.probes_seen: set = set()
        self.last_probe = None
        self.gates_hit: set = set()
        self.wd_bins: set = set()  # WorkerSpec.window_death: window bins this life has entered alive (one value sample each)
        self.splits: list = []  # (sector reached, t_agent s, t_ref s, bonus)
        self.max_sector_seen = self.d["start_sector"]
        self.seg = None  # (agent IGT ms at the segment start, TAS IGT ms at the segment start)
        self.zone_in: dict = {}  # penalty zone name -> the ball is inside (not re-armed yet)
        self.zone_speed: dict = {}  # speed zone name -> {"seen_out", "slow" (consecutive slow steps), "prev" (ball pos)}
        self.zone_counts: dict = {}  # penalty zone name -> entries this episode
        self.zone_terminal = None  # name of a "terminal" zone that fired (the life ends this step)

    def step(self, a, r, info, finfo):
        self.ret += r
        self.steps += 1
        self.actions[a] += 1
        self.max_sector = max(self.max_sector, int(info.get("sector") or 0))
        for k, v in (info.get("reward_terms") or {}).items():
            self.terms[k] = self.terms.get(k, 0.0) + float(v)
        if "branch" in info:
            branch = (bool(info["branch"]), info.get("branch_id"))
            if branch != self.end_branch:
                self.last_branch_s = None
                self.end_branch = branch
        if "branch_progress_sample" in info and info.get("episode_end") != "BallOff":
            self.last_branch_s = info["branch_progress_sample"]
        p = (finfo or {}).get("path")
        if p and p.get("jump"):
            self.jumps += 1

    def gate(self, pos, vel, gates: dict) -> float:
        bonus = 0.0
        for name, g in gates.items():
            if name in self.gates_hit:
                continue
            if "boxes" in g:  # box form: [[xmin, xmax, zmin, zmax, y_above], ...]: ball centre in any box, above its y
                if not any(b[0] <= pos[0] <= b[1] and b[2] <= pos[2] <= b[3] and pos[1] > b[4] for b in g["boxes"]):
                    continue
            elif np.linalg.norm(pos - np.asarray(g["center"], np.float64)) > g.get("radius", 2.0):
                continue
            vh = float(np.hypot(vel[0], vel[2]))
            if vh < g.get("min_speed", 0.0):
                continue
            if "heading" in g:
                hd = np.degrees(np.arctan2(vel[2], vel[0]))
                if abs((hd - g["heading"] + 180) % 360 - 180) > g.get("heading_tol", 180):
                    continue
            self.gates_hit.add(name)
            bonus += float(g.get("bonus", 0.0))
        return bonus

    def probe(self, pos, probes: dict):
        self.last_probe = None
        for name, (x0, x1, z0, z1) in probes.items():
            if x0 <= pos[0] <= x1 and z0 <= pos[2] <= z1:
                self.probes_seen.add(name)
                self.last_probe = name

    def finish(self, info: dict, end: str, env, frames: int) -> dict:
        d = self.d
        # A branch window always returns a nearest point, even far below the route.
        # If no usable branch sample existed, leave s_end blank rather than invent one.
        s_end = self.last_branch_s if self.end_branch[0] else env.reward.s
        x, y, z = info.get("ball_pos", (None, None, None))
        d.update(end=end, ret=self.ret, steps=self.steps, frames=frames, max_sector=self.max_sector,
                 end_sector=int(info.get("sector") or 0), sr_ms_end=float(info.get("sr_ms") or 0.0),
                 finish=end == "LevelFinish", terms=self.terms, jumps=self.jumps,
                 s_start=self.s0, s_end=s_end, t_wall=time.time() - d.pop("t_wall_start"),
                 end_x=x, end_y=y, end_z=z, points_end=info.get("points"), lives_end=info.get("lives"),
                 actions=self.actions.tolist())
        d["success_cp"] = bool(d["finish"] or self.max_sector > d["start_sector"])
        # score / life balls the life left behind: everything still present after a finish, else in the sectors it
        # passed (from its start sector up to the last one it left); None without placements for the level
        pk = getattr(env, "pickups", None)
        if pk:
            hi = len({it[2] for it in pk.items}) if d["finish"] else self.max_sector - 1
            d["pickups_missed"] = pk.missed(range(d["start_sector"], hi + 1))
        else:
            d["pickups_missed"] = None
        d["probes"] = sorted(self.probes_seen | {f"gate:{g}" for g in self.gates_hit})
        d["splits"] = [[int(a), round(b, 3), round(c, 3), round(e, 3)] for a, b, c, e in self.splits]
        d["death_probe"] = self.last_probe if end == "BallOff" else None
        d["zone_entries"] = int(sum(self.zone_counts.values()))
        d["zones"] = ",".join(f"{k}:{v}" for k, v in sorted(self.zone_counts.items()))
        d["respawn_skipped"] = False  # set by the worker when this BallOff's early respawn is not played
        return d


class Worker:
    def __init__(self, spec: WorkerSpec, ctrl_q, data_q):
        import torch
        from .ppo import ActorCritic
        torch.set_num_threads(1)
        _limit_blas_threads(1)
        self.torch = torch
        self.spec = spec
        self.ctrl_q, self.data_q = ctrl_q, data_q
        self.gen = torch.Generator().manual_seed(spec.seed)
        self._trace_rng = np.random.default_rng(spec.seed + 99991)
        self._respawn_rng = np.random.default_rng(spec.seed + 104729)
        self._counter_rng = np.random.default_rng(spec.seed + 130363)
        self._perturb_rng = np.random.default_rng(spec.seed + 155921)
        self._cr: dict | None = None  # feature slice -> ("set" | "add", value) of the current life (counter_rand)
        self.env = None
        self.fx_info = {}
        self.curriculum_state = None
        self.errors: list = []
        self.pending_runs: list = []
        self._make_env()
        self.model = ActorCritic(self.env.observation_space.shape[0], self.env.action_space.n, spec.hidden,
                                 spec.activation, spec.actor_heads, layer_norm=getattr(spec, "layer_norm", False))
        self.model.eval()
        # the per-step policy in numpy (ppo.NumpyPolicy; BALLRAIN_TORCH_POLICY=1 keeps torch), refreshed with weights
        from .ppo import NumpyPolicy
        self.np_policy = None if os.environ.get("BALLRAIN_TORCH_POLICY") else NumpyPolicy(self.model)
        self._act_rng = np.random.default_rng(spec.seed + 7919)
        self.version = -1
        self.rms = None
        self._rms_cache = None  # (rms_ref, count, mean32, inv32, mean64_k, inv64_k, k)
        self._x_buf = np.empty(self.env.observation_space.shape[0], np.float32)
        self.stop = False
        self._worker_uid = uuid.uuid4().hex[:16]
        self._chunk_seq = 0
        self._ep_seq = 0
        self._wd_boot: dict = {}  # WorkerSpec.window_death: route bin -> running mean of a survivor's critic value

    # ---------------------------------------------------------------------------------------- env
    def _make_env(self):
        from ballrain.env import BallanceEnv
        launcher = self.spec.launcher_factory() if self.spec.launcher_factory is not None else None
        self.env = BallanceEnv(self.spec.env, launcher=launcher)
        self.runs_seen = 0
        orig = self.env.fx.compute

        def compute(tracker):
            o, fi = orig(tracker)
            self.fx_info = fi
            self._fx_raw = o
            return self._counter_apply(o), fi
        self.env.fx.compute = compute
        st = self.env.starts
        if st is not None:
            self.lf = st.levelfinish_frame or int(st.valid[-1])
            self.rec_ms = st.sr_final / max(self.lf - int(st.valid[0]), 1) if np.isfinite(st.sr_final) else 1000 / 264
        if self.curriculum_state is not None and self.env.curriculum is not None:
            self.env.set_start_state(self.curriculum_state)

    def _tas_igt(self, k: int) -> float | None:
        """The start record's SR double sum (ms) at frame k (nearest valid frame)."""
        st = self.env.starts
        if st is None:
            return None
        i = int(np.clip(np.searchsorted(st.valid, k), 0, len(st.valid) - 1))
        return float(st.sr_double[i])

    def _tas_cross(self, sector: int) -> float | None:
        """TAS IGT (ms) when the record entered `sector` (sector 1: its first control frame); LevelFinish = sector 0."""
        st = self.env.starts
        if st is None:
            return None
        if sector == 0:
            return float(st.sr_final)
        m = st.sector == sector
        return float(st.sr_double[m][0]) if m.any() else None

    def _tas_cross_frame(self, sector: int):
        st = self.env.starts
        m = st.sector == sector
        return int(st.valid[m][0]) if m.any() else None

    def _contact_zone(self, z: dict) -> bool:
        """Contact zone (WorkerSpec.zones with "rail_touches"): the latest observation's rail-touch count reaches
        z["rail_touches"] while the route s is inside z["s"]."""
        s = self.env.reward.s
        lo, hi = z["s"]
        o = getattr(self, "_fx_raw", None)
        if s is None or not (lo <= s <= hi) or o is None:
            return False
        sl = getattr(self, "_agg_slice", None)
        if sl is None:
            from ballrain.features import layout_slices, CONTACT_AGG_FIELDS
            ag = layout_slices(self.env.fx.cfg)["contact_agg"]
            sl = self._agg_slice = ag.start + CONTACT_AGG_FIELDS.index("n_rail_touch")
        return int(round(float(o[sl]) * 2)) >= int(z["rail_touches"])  # n_rail_touch = min(count, 2) / 2

    def _speed_zone(self, ep, name: str, z: dict, pos, in_box: bool, frames: int) -> bool:
        """A box zone with "speed_below": v counts as entered only when the ball has been inside the box (below y_below)
        with a horizontal speed under v (world units per second, from the ball's own displacement over the step) for
        "min_steps" consecutive steps (default 1), and only in a life that was outside the box earlier (a life handed
        over inside it is never judged). Book-keeping per life on the episode (zone_speed)."""
        st = ep.zone_speed.setdefault(name, {"seen_out": False, "slow": 0, "prev": None})
        prev, st["prev"] = st["prev"], pos.copy()
        if not in_box:
            st["seen_out"], st["slow"] = True, 0
            return False
        if not st["seen_out"] or prev is None or frames <= 0:
            return False
        dt = frames * float(self.spec.env.delta_ms) / 1000.0
        v = float(np.hypot(pos[0] - prev[0], pos[2] - prev[2])) / dt
        st["slow"] = st["slow"] + 1 if v < float(z["speed_below"]) else 0
        return st["slow"] >= int(z.get("min_steps", 1))

    def _zone_wall(self, ep, a: int, s_before, frames: int) -> float:
        """Penalty zones and the unclimbable-wall push for the step just taken (WorkerSpec.zones / wall_push_rate);
        returns the reward to add (<= 0) and books the terms on the episode."""
        sp = self.spec
        o = self.env.session.tracker.obs
        if o is None or o.ball is None or not bool(o.ball["found"]):
            return 0.0
        pos = np.asarray(o.ball["pos"], np.float64)
        out = 0.0
        wp_here = bool(getattr(sp, "wall_push_everywhere", False))  # getattr: a WorkerSpec pickled by older code
        for name, z in sp.zones.items():
            if "rail_touches" in z:
                if ep.zone_in.get(name):
                    continue
                hit = self._contact_zone(z)
                need = int(z.get("min_steps", 1) or 1)
                if need > 1:  # only n consecutive steps in contact fire (a brush while changing rails does not)
                    runs = getattr(ep, "zone_run", None)
                    if runs is None:
                        runs = ep.zone_run = {}
                    runs[name] = runs.get(name, 0) + 1 if hit else 0
                    hit = runs[name] >= need
                if hit:
                    pen = -float(z.get("penalty", 1.5))
                    out += pen
                    ep.terms["zone_penalty"] = ep.terms.get("zone_penalty", 0.0) + pen
                    ep.zone_counts[name] = ep.zone_counts.get(name, 0) + 1
                    ep.zone_in[name] = True  # once per life
                    if z.get("terminal"):
                        ep.zone_terminal = name
                continue
            inside = in_zone(pos, z)
            if "speed_below" in z:  # a speed zone: fires only while the ball is too slow inside the box
                inside = self._speed_zone(ep, name, z, pos, inside, frames)
            if inside and z.get("wall_push"):
                wp_here = True
            if inside and not ep.zone_in.get(name):
                pen = -float(z.get("penalty", 1.5))
                out += pen
                ep.terms["zone_penalty"] = ep.terms.get("zone_penalty", 0.0) + pen
                ep.zone_counts[name] = ep.zone_counts.get(name, 0) + 1
                ep.zone_in[name] = True
                if z.get("terminal"):
                    ep.zone_terminal = name
            elif ep.zone_in.get(name) and not in_zone(pos, z, sp.zone_rearm):
                ep.zone_in[name] = False
        if sp.wall_push_rate and wp_here and len(o.mind) and "mind_normals" in self.fx_info:
            dt = frames * float(sp.env.delta_ms) / 1000.0
            s = self.env.reward.s
            prog = (s - s_before) / dt if (s is not None and s_before is not None and dt > 0) else 0.0
            keys = self.env.actions[int(a)]
            if dt > 0 and prog < sp.wall_max_progress and isinstance(keys, (int, np.integer)) and keys:
                from ballrain.features import level_geometry
                cam = o.cams["cams"][0]["matrix"] if o.cams is not None else None
                push = push_direction(keys, bool(sp.env.world_actions), cam)
                radius = float(o.ball["extra_radius"]) or 2.0
                walls = unclimbable_walls(pos, radius, self.fx_info["mind_normals"], o.mind["gap"],
                                          level_geometry(self.env.session.tracker).tris.ray_down, gap=sp.wall_gap,
                                          max_ny=sp.wall_max_ny, min_rise=sp.wall_min_rise)
                if walls and wall_push_hit(push, walls, sp.wall_push_cos):
                    pen = -sp.wall_push_rate * dt
                    out += pen
                    ep.terms["wall_push"] = ep.terms.get("wall_push", 0.0) + pen
        return out

    def _stall_penalty(self, ep, win_frames: int) -> float:
        """Reward (<= 0) of a stall that ends the life (WorkerSpec.stall_terminal): a death's penalty plus the
        sector's progress back (+ stall_extra), divided by gamma ** (stall window in steps) with stall_compensate;
        0 with zone_stall_exempt for a life that entered a penalty zone (its zone penalty was the price)."""
        sp = self.spec
        if getattr(sp, "zone_stall_exempt", False) and ep.zone_counts:  # getattr: a WorkerSpec pickled by older code
            return 0.0
        rc = self.env.reward.cfg
        pen = -(rc.death_penalty + rc.death_refund * max(self.env.reward.sector_paid, 0.0) + sp.stall_extra)
        if sp.stall_compensate:
            pen /= sp.gamma ** (win_frames / max(sp.env.action_repeat, 1))
        return pen

    def _skip_respawn(self, end, info) -> bool:
        """True when the respawn life after this episode end is not played (WorkerSpec.p_early_respawn): a BallOff
        with the process continuing, whose respawn sector (the sector at death: the last checkpoint reached) the start
        record enters before the curriculum frontier, and a draw >= p_early_respawn. No draw at p >= 1."""
        p = self.spec.p_early_respawn
        env = self.env
        k = int(getattr(self.spec, "skip_respawn_from_sector", 0) or 0)
        if k > 0 and end == "BallOff" and getattr(env, "_after_death", False) and int(info.get("sector") or 0) >= k:
            return True  # an engine that cannot play this respawn (bridge override): no draw
        if (p >= 1.0 or end != "BallOff" or not getattr(env, "_after_death", False) or env.curriculum is None
                or env.starts is None):
            return False
        if getattr(self.spec, "respawn_level_starts", False) and \
                int((getattr(env, "_start", None) or {}).get("process_start_frame") or 0) == 0:
            return False  # a process started from level load plays all its respawns (from-spawn training)
        cross = self._tas_cross_frame(int(info.get("sector") or 0))
        if cross is None or cross >= int(env.curriculum.frontier):
            return False
        return bool(self._respawn_rng.random() >= p)

    def _gate_hit(self, ep, s, info) -> bool:
        """WorkerSpec.rail_gate: this 小节-1 life (not started at or after TAS frame gate["below"]) has reached the gate's
        route arc length. With a "sector" key (one 小节 or a list) the gate applies to lives started in that 小节 / those 小节
        instead, and holds whatever 小节 they have reached since (a stretch specialist's lives stop past its stretch,
        checkpoint included)."""
        g = getattr(self.spec, "rail_gate", None) or {}
        if not g or s is None:
            return False
        if "sector" in g:  # an int, or a list of 小节 (lives started in any of them)
            secs = g["sector"] if isinstance(g["sector"], (list, tuple)) else (g["sector"],)
            if int(ep.d.get("start_sector") or 0) not in {int(x) for x in secs}:
                return False
        elif int(ep.d.get("start_sector") or 0) != 1 or int(info.get("sector") or 1) > 1:
            return False
        below = int(g.get("below", 4000))
        if g.get("follow_frontier"):  # starts in the curriculum's range [frontier, end] always play through
            cu = getattr(getattr(self, "env", None), "curriculum", None)
            if cu is not None:
                below = min(below, int(cu.frontier))
        k = ep.d.get("start_frame")
        if ep.d.get("kind") != "respawn" and k is not None and int(k) >= below:
            return False
        return float(s) >= float(g["s"])

    def _split_start(self, ep, info):
        """Segment start of a new life for the split bonus (and the slow-split failure)."""
        if not (self.spec.split_k or getattr(self.spec, "slow_fail", None)) or self.env.starts is None:
            return
        if "ref_elapsed_ms" in info:
            ep.seg = (ep.d["start_sr_ms"], info["ref_elapsed_ms"], None)
            return
        kind, k, sec = ep.d["kind"], ep.d["start_frame"], ep.d["start_sector"]
        agent = ep.d["start_sr_ms"]
        if kind == "tas_rest" and k > 0 and self.env.starts.index_of(k) is None:
            ep.seg = None  # an at-rest start handed over in an excluded range (off the TAS's route): no reference time
            return
        if kind == "tas" and k > 0:
            ref = self._tas_igt(k)
        elif kind == "tas_rest":
            ref = self._tas_igt(k) - 1000 * self.spec.split_rest_allow_s
        elif kind == "respawn":
            c = self._tas_cross(sec)
            ref = None if c is None else c - 1000 * self.spec.split_rest_allow_s
        else:
            ref = self._tas_cross(1)  # from level load: the TAS's first control
        k0 = {"respawn": self._tas_cross_frame(sec)}.get(kind, k if k > 0 else int(self.env.starts.valid[0]))
        ep.seg = None if ref is None else (agent, ref, k0)

    def _split_bonus(self, ep, info, finished: bool) -> float:
        """Split bonus of the stretch that ends here (0 with split_k 0); also leaves the stretch's lag t_agent - t_ref
        in ep.split_lag and its t_ref in ep.split_ref (None when no split was measured) for _slow_fail."""
        ep.split_lag = ep.split_ref = None
        if ep.seg is None or not (self.spec.split_k or getattr(self.spec, "slow_fail", None)):
            return 0.0
        sec = 0 if finished else int(info.get("sector") or 0)
        end_ref = info["ref_elapsed_ms"] if "ref_elapsed_ms" in info else self._tas_cross(sec)
        sr = info.get("sr_ms")
        if end_ref is None or sr is None:
            return 0.0
        t_agent = (float(sr) - ep.seg[0]) / 1000.0
        t_ref = (end_ref - ep.seg[1]) / 1000.0
        end_frame = self._tas_cross_frame(sec) if sec else (self.env.starts.levelfinish_frame or 10 ** 9)
        for lo, hi, extra in self.spec.split_extra:
            if ep.seg[2] is not None and end_frame is not None and ep.seg[2] < lo and end_frame >= hi:
                t_ref += float(extra)
        k = self.spec.split_k
        b = float(np.clip(k * (t_ref - t_agent) / max(t_ref, self.spec.split_min_ref_s), -k, k)) if k else 0.0
        ep.splits.append((sec if sec else 99, t_agent, t_ref, b))
        ep.seg = (float(sr), end_ref, end_frame)
        ep.split_lag, ep.split_ref = t_agent - t_ref, t_ref
        return b

    def _slow_fail(self, ep) -> float | None:
        """WorkerSpec.slow_fail: the failure reward (< 0) when the split just measured (_split_bonus) lost more than
        lag_s against the start record, else None. Default reward: a death's (no stall compensation)."""
        sf = getattr(self.spec, "slow_fail", None) or {}
        lag, ref = getattr(ep, "split_lag", None), getattr(ep, "split_ref", None)
        if not sf or lag is None or ref is None or ref < float(sf.get("min_ref_s", 0.0)):
            return None
        if lag <= float(sf["lag_s"]):
            return None
        if "penalty" in sf:
            return -abs(float(sf["penalty"]))
        rc = self.env.reward.cfg
        return -(rc.death_penalty + rc.death_refund * max(self.env.reward.sector_paid, 0.0))

    def _cap_frames(self, info) -> int | None:
        if "ref_remaining_ms" in info:
            budget = (info["ref_elapsed_ms"] + info["ref_remaining_ms"]) * self.spec.cap_mult
            return int((budget + 1000*self.spec.cap_extra_s) / self.spec.env.delta_ms)
        st = self.env.starts
        if st is None:
            return None
        s = info.get("start") or {}
        if s.get("kind") == "respawn":
            m = st.sector == int(info.get("sector") or 0)
            k = int(st.valid[m][0]) if m.any() else int(st.valid[0])
        else:
            k = int(s.get("frame") or 0)
        rem_ms = max(self.lf - k, 0) * self.rec_ms
        return int((self.spec.cap_mult * rem_ms + 1000 * self.spec.cap_extra_s) / self.spec.env.delta_ms)

    def _collect_runs(self):
        fr = self.env.finished_runs
        while self.runs_seen < len(fr):
            p = Path(fr[self.runs_seen])
            self.runs_seen += 1
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"meta {p}: {e}")
                continue
            ss = m.get("start_state") or {}
            self.pending_runs.append({"run_id": m.get("run_id"), "copy": m.get("copy"), "end_reason": m.get("end_reason"),
                                      "sr_ms": m.get("sr_ms"), "start_frame": ss.get("frame", 0),
                                      "frames": m.get("frames"), "lives": len(m.get("lives") or []),
                                      "deaths": sum(1 for x in m.get("lives") or [] if x.get("end_reason") == "BallOff"),
                                      "framelog_match": m.get("framelog_match"),
                                      "handover_mismatches": ss.get("handover_mismatches"),
                                      "invalid": m.get("invalid"), "ball_order": m.get("ball_order"),
                                      "dir": str(p.parent)})
            self._prune(p.parent, m.get("end_reason") == "LevelFinish" and not m.get("invalid"))

    def _prune(self, d: Path, finished: bool):
        if self.spec.prune == "none":
            return
        if (d / "trace.txt").is_file():  # a spot-check sample: keep it whatever the outcome (without the level files)
            finished = True
        try:
            if not finished:
                shutil.rmtree(d, ignore_errors=True)
                return
            for f in d.iterdir():
                if f.is_file() and not (f.suffix in KEEP_FILES_SUFFIX or f.name in KEEP_FILES):
                    f.unlink(missing_ok=True)
        except OSError as e:
            self.errors.append(f"prune {d}: {e}")

    def _counter_draw(self) -> dict | None:
        """counter_rand: the counter values of the life that just started (None: true counters). Off in processes started
        from level load (process_start_frame 0) and when the layout has no such feature."""
        cr = getattr(self.spec, "counter_rand", None) or {}
        st = getattr(self.env, "_start", None) or {}
        if not cr or int(st.get("process_start_frame") or 0) == 0:
            return None
        sl = self.env.fx.slices()
        draw, out = {}, {}
        if "lives" in cr and "lives" in sl:
            vals = [float(v) for v in cr["lives"]["values"]]
            p = cr["lives"].get("p")
            draw["lives"] = float(vals[int(self._counter_rng.choice(len(vals), p=p))])
            out[sl["lives"]] = ("set", draw["lives"])
        for k in ("sr_s", "points"):
            if k in cr and k in sl:
                draw[k] = float(self._counter_rng.uniform(float(cr[k][0]), float(cr[k][1])))
                out[sl[k]] = ("add", draw[k])
        st["counter_rand"] = draw
        return out or None

    def _counter_apply(self, o):
        if self._cr and o is not None:
            o = np.array(o, copy=True)
            for s_, (op, v) in self._cr.items():
                o[s_] = v if op == "set" else o[s_] + v
        return o

    def _perturb_prefix(self, info):
        """WorkerSpec.perturb_starts: None (no prefix: off, not a TAS start, outside the frame range, or not drawn),
        False (the prefix ended the life), else (obs, info) after the prefix, info["start"] carrying the TAS frame and
        the prefix actions ("perturb")."""
        ps = getattr(self.spec, "perturb_starts", None) or {}
        st = info.get("start") or {}
        if not ps or st.get("kind") != "tas":
            return None
        k = int(st.get("frame") or 0)
        lo, hi = (int(v) for v in ps["frames"])
        if not lo <= k <= hi or self._perturb_rng.random() >= float(ps.get("p", 1.0)):
            return None
        a, b = (int(v) for v in ps["steps"])
        n_act = int(self.env.action_space.n)
        acts = [int(x) for x in self._perturb_rng.integers(0, n_act, size=int(self._perturb_rng.integers(a, b + 1)))]
        obs, info2 = None, info
        for x in acts:
            obs, _r, term, trunc, info2 = self.env.step(x)
            if term or trunc:
                return False
        if obs is None:
            return None
        info2 = dict(info2)
        info2["start"] = {**st, "perturb": {"frame": k, "actions": acts}}
        return obs, info2

    def _reset(self, new_process: bool = False):
        """new_process: end the current game process (e.g. a skipped early respawn) and start a new curriculum start."""
        fails = 0
        if self.spec.trace_sample:  # read by the env when it launches the next process
            self.env.cfg.trace = bool(self._trace_rng.random() < self.spec.trace_sample)
        while True:
            try:
                self._cr = None  # the reset observation is computed with the true counters, then the new life's set
                obs, info = self.env.reset(options={"new_process": True} if new_process else None)
                pert = self._perturb_prefix(info)
                if pert is False:  # the prefix ended the life: draw a new start
                    new_process = True
                    self._collect_runs()
                    continue
                if pert is not None:
                    obs, info = pert
                self._cr = self._counter_draw()
                obs = self._counter_apply(obs)
                self._collect_runs()
                return obs, info
            except Exception as e:  # noqa: BLE001  launch failure, hand-over mismatches, crashed game
                fails += 1
                self.errors.append(f"reset: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
                try:
                    self.env.close()
                except Exception as e2:  # noqa: BLE001
                    self.errors.append(f"close: {e2}")
                self._collect_runs()
                if fails >= self.spec.max_reset_failures:
                    raise
                time.sleep(2.0 * fails)
                self._make_env()

    # ---------------------------------------------------------------------------------------- control
    def _apply(self, msg):
        if msg.get("cmd") == "stop":
            self.stop = True
            return
        if "model" in msg:
            self.model.load_state_dict({k: self.torch.as_tensor(v) for k, v in msg["model"].items()})
            if self.np_policy is not None:
                self.np_policy.refresh(self.model)
            self.version = int(msg["version"])
        if "rms" in msg:
            self.rms = msg["rms"]
        if msg.get("curriculum") is not None:
            self.curriculum_state = msg["curriculum"]
            if self.env.curriculum is not None:
                self.env.set_start_state(self.curriculum_state)

    @staticmethod
    def parent_alive() -> bool:
        """False once the process that started this worker (the learner, or a remote bridge) is gone (e.g. killed with
        -9): the worker must not keep launching game processes on its own."""
        import multiprocessing as mp
        p = mp.parent_process()
        return p is None or p.is_alive()

    def _drain(self, block=False):
        try:
            if block:
                while True:
                    try:
                        self._apply(self.ctrl_q.get(timeout=5.0))
                        break
                    except queue.Empty:
                        if not self.parent_alive():
                            self.stop = True
                            return
            while True:
                self._apply(self.ctrl_q.get_nowait())
        except queue.Empty:
            pass

    def _episode(self, info) -> _Episode:
        self._ep_seq += 1
        ep = _Episode(info, self.env, self.version, self._cap_frames(info))
        ep.id = self._ep_seq
        if self.spec.start_tags:  # how this life started, for the learner's start families (WorkerSpec.start_tags)
            st = info.get("start") or {}
            ep.d["start_tag"] = {"kind": ep.d["kind"], "frame": ep.d["start_frame"], "sector": ep.d["start_sector"],
                                 "source": st.get("source")}
        return ep

    @staticmethod
    def _tag_row(buf: dict, t: int, ep: _Episode, past_cp: bool) -> None:
        """Row t of the chunk belongs to life ep (WorkerSpec.start_tags)."""
        tags = buf["start_tags"]
        ref = getattr(ep, "_tag_ref", None)
        if ref is None or ref[0] is not tags:
            tags.append(ep.d["start_tag"])
            ref = ep._tag_ref = (tags, len(tags) - 1)
        buf["start_ref"][t] = ref[1]
        buf["past_cp"][t] = past_cp

    def _norm(self, obs: np.ndarray, clip: float = 10.0) -> np.ndarray:
        """Cached-stats observation normalisation matching ppo.normalize(obs, self.rms, clip) bit-for-bit,
        including exact float64 computation on prefix columns :4 (valid + ball_type[3])."""
        rms = self.rms
        c = self._rms_cache
        cnt = rms.get("count")
        if c is None or c[0] is not rms or c[1] != cnt:
            mean64 = np.asarray(rms["mean"], np.float64)
            inv_std64 = 1.0 / np.sqrt(np.asarray(rms["var"], np.float64) + 1e-8)
            k = min(4, mean64.shape[-1])
            c = (rms, cnt, mean64.astype(np.float32), inv_std64.astype(np.float32),
                 mean64[:k].copy(), inv_std64[:k].copy(), k)
            self._rms_cache = c
        _, _, mean32, inv32, m64, i64, k = c
        x32 = obs if (isinstance(obs, np.ndarray) and obs.dtype == np.float32) else np.asarray(obs, np.float32)
        out = self._x_buf
        if x32.shape != mean32.shape or x32.shape != out.shape:
            raise ValueError(
                f"Worker._norm shape mismatch: obs={x32.shape}, rms={mean32.shape}, buf={out.shape}"
            )
        if _HAVE_NUMBA and isinstance(obs, np.ndarray) and obs.dtype == np.float32:
            _norm_1d_nb(x32, mean32, inv32, m64, i64, k, float(clip), out)
            return out
        np.subtract(x32, mean32, out=out)
        np.multiply(out, inv32, out=out)
        np.clip(out, -clip, clip, out=out)
        if k > 0:
            for j in range(k):
                v = (float(obs[j]) - float(m64[j])) * float(i64[j])
                if v < -clip:
                    v = -clip
                elif v > clip:
                    v = clip
                out[j] = np.float32(v)
        return out

    # ---------------------------------------------------------------------------------------- loop
    def run(self):
        sp = self.spec
        self._drain(block=True)
        if self.stop:
            self.env.close()
            return
        n_obs = self.env.observation_space.shape[0]
        obs, info = self._reset()
        ep = self._episode(info)
        self._split_start(ep, info)
        stall_all = int(1000 * sp.stall_s / sp.env.delta_ms)
        stall_rsp = int(1000 * (sp.respawn_stall_s or sp.stall_s) / sp.env.delta_ms)
        stall_max = int(1000 * sp.stall_max_s / sp.env.delta_ms)
        wd = getattr(sp, "window_death", None)
        has_slow_fail = bool(getattr(sp, "slow_fail", None))
        has_split = bool(sp.split_k or has_slow_fail)
        has_zone_wall = bool(sp.zones or sp.wall_push_rate)
        has_probes_gates = bool(sp.route_probes or sp.gates)
        has_rail_gate = bool(getattr(sp, "rail_gate", None))
        while not self.stop:
            T = sp.chunk
            # "obs" (the normalised rows) is not sent: the learner normalises "raw" with its own statistics and only
            # checks the key (2026-11-26: half the bytes of a chunk, for the runner hosts' links)
            buf = {"obs": None, "raw": np.zeros((T, n_obs), np.float32),
                   "actions": np.zeros(T, np.int64), "logp": np.zeros(T, np.float32), "values": np.zeros(T, np.float32),
                   "rewards": np.zeros(T, np.float32), "terminated": np.zeros(T, bool), "truncated": np.zeros(T, bool),
                   "trunc_values": np.zeros(T, np.float32), "episode_id": np.zeros(T, np.int64), "end_reasons": {}}
            if sp.start_tags:
                buf.update(start_tags=[], start_ref=np.full(T, -1, np.int16), past_cp=np.zeros(T, bool))
            episodes = []
            version = self.version
            t0 = time.perf_counter()
            t_reset = 0.0
            frames = 0
            t = 0
            while t < T:
                x = self._norm(obs)
                if self.np_policy is not None:
                    a, logp, v = self.np_policy.act(x, self._act_rng)
                else:
                    a, logp, v = self.model.act(x, gen=self.gen)
                a = int(a)
                f0 = self.env.session.frames_done if self.env.session is not None else 0
                s_before = self.env.reward.s
                try:
                    obs2, r, term, trunc, info2 = self.env.step(a)
                except Exception as e:  # noqa: BLE001  should not happen (the env truncates on PeerGone / Timeout)
                    self.errors.append(f"step: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
                    if (t > 0 and buf["episode_id"][t - 1] == ep.id
                            and not (buf["terminated"][t - 1] or buf["truncated"][t - 1])):
                        buf["truncated"][t - 1] = True
                        buf["trunc_values"][t - 1] = float(v)
                        buf["end_reasons"][t - 1] = "error"
                    ep_d = ep.finish(info, "error", self.env, self.env._ep_frames)
                    episodes.append(ep_d)
                    try:
                        self.env.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self._make_env()
                    tr = time.perf_counter()
                    obs, info = self._reset()
                    t_reset += time.perf_counter() - tr
                    ep = self._episode(info)
                    self._split_start(ep, info)
                    continue
                frames += int(info2.get("frames_done", f0)) - f0
                past_cp = ep.max_sector > ep.d["start_sector"]  # before this step: the sector the row was observed in
                wd_hit = False
                if wd:
                    r, wterms, wd_hit = window_death_adjust(wd, term, info2.get("episode_end"), s_before, r,
                                                            info2.get("reward_terms"))
                    if wd_hit:
                        info2["reward_terms"] = wterms
                        ep.d["window_death"] = 1
                ep.step(a, r, info2, self.fx_info)
                if has_zone_wall and not term and self.env.session is not None:
                    sh = self._zone_wall(ep, a, s_before, int(info2.get("frames_done", f0)) - f0)
                    if sh:
                        r += sh
                        ep.ret += sh
                zone_failed = getattr(ep, "zone_terminal", None) is not None and not term
                if zone_failed:  # a "terminal" zone fired: the life ends here as a failure
                    term, trunc = True, False
                slow_failed = False
                if has_split and (int(info2.get("sector") or 0) > ep.max_sector_seen
                                  or info2.get("episode_end") == "LevelFinish"):
                    sb = self._split_bonus(ep, info2, info2.get("episode_end") == "LevelFinish")
                    if sb:
                        r += sb
                        ep.ret += sb
                        ep.terms["split_bonus"] = ep.terms.get("split_bonus", 0.0) + sb
                    sf = self._slow_fail(ep)
                    if sf is not None:  # too slow over this split: a failure like a death (the life ends here)
                        r += sf
                        ep.ret += sf
                        ep.terms["slow_fail"] = ep.terms.get("slow_fail", 0.0) + sf
                        slow_failed = True
                        term, trunc = True, False
                ep.max_sector_seen = max(ep.max_sector_seen, int(info2.get("sector") or 0))
                if has_probes_gates and self.env.session is not None:
                    o = self.env.session.tracker.obs
                    if o is not None and o.ball is not None and bool(o.ball["found"]):
                        bpos = np.asarray(o.ball["pos"], np.float64)
                        if sp.route_probes:
                            ep.probe(bpos, sp.route_probes)
                        if sp.gates and not term:
                            gb = ep.gate(bpos, np.asarray(o.ball["speed"], np.float64)
                                         + np.asarray(o.ball["speed_change"], np.float64), sp.gates)
                            if gb:
                                r += gb
                                ep.ret += gb
                                ep.terms["gate_bonus"] = ep.terms.get("gate_bonus", 0.0) + gb
                end = info2.get("episode_end") if (term or trunc) else None
                if slow_failed:
                    end = "slow_fail"
                if zone_failed:
                    end = "zone_terminal"
                if "branch" in info2 and ep.d.get("cap_branch") != info2["branch"]:
                    ep.d["cap_frames"] = self._cap_frames(info2)
                    ep.d["cap_branch"] = info2["branch"]
                if not (term or trunc):
                    ef = self.env._ep_frames
                    s = self.env.reward.s
                    branch = bool(info2.get("branch"))
                    odometer = info2.get("local_s") if branch and self.env.branch_rules.stall_odometer == "local_s" else s
                    speed = None
                    if sp.stall_speed is not None:
                        o = self.env.session.tracker.obs if self.env.session is not None else None
                        if o is not None and o.ball is not None:
                            velocity = o.ball["speed"]
                            if branch and self.env.branch_rules.stall_speed_source == "speed+speed_change":
                                velocity = np.asarray(velocity) + o.ball["speed_change"]
                            speed = float(np.linalg.norm(velocity))
                    win = stall_rsp if ep.d["kind"] == "respawn" else stall_all
                    since = stall_age(ep, ef, odometer, branch, speed, sp.stall_progress,
                                      sp.stall_speed, stall_max, win, self.env.branch_rules)
                    if has_rail_gate and self._gate_hit(ep, s, info2):
                        trunc, end = True, "gate_truncate"
                    elif ep.d["cap_frames"] is not None and ef >= ep.d["cap_frames"]:
                        trunc, end = True, "cap"
                    elif s is not None and since >= win:
                        trunc, end = True, "stall"
                        if sp.stall_terminal:  # stuck = a failure like a death: penalty + the sector's progress back
                            pen = self._stall_penalty(ep, stall_rsp if ep.d["kind"] == "respawn" else stall_all)
                            r += pen
                            ep.ret += pen
                            ep.terms["stall_penalty"] = ep.terms.get("stall_penalty", 0.0) + pen
                            term, trunc = True, False
                if wd:
                    if wd_hit and term:  # the death in the window: a truncation bootstrapped with a survivor's value
                        term, trunc = False, True
                    elif not (term or trunc):
                        wb = window_death_bin(wd, self.env.reward.s)
                        if wb is not None and wb not in ep.wd_bins:
                            ep.wd_bins.add(wb)
                            self._wd_boot[wb] = window_death_ema(self._wd_boot.get(wb), (self.np_policy or self.model).value(
                                self._norm(obs2)), float(wd.get("ema", 0.05)))
                buf["raw"][t] = obs
                buf["episode_id"][t] = ep.id
                if sp.start_tags:
                    self._tag_row(buf, t, ep, past_cp)
                buf["actions"][t], buf["logp"][t], buf["values"][t] = a, logp, v
                buf["rewards"][t], buf["terminated"][t] = r, term
                buf["truncated"][t] = trunc and not term
                if trunc and not term:
                    if wd_hit:
                        buf["trunc_values"][t] = window_death_boot(self._wd_boot, window_death_bin(wd, s_before), float(v))
                    else:
                        buf["trunc_values"][t] = (self.np_policy or self.model).value(self._norm(obs2))
                if term or trunc:
                    buf["end_reasons"][t] = end or "truncated"
                t += 1
                if term or trunc:
                    skip = self._skip_respawn(end, info2)
                    ep_d = ep.finish(info2, end or "truncated", self.env, self.env._ep_frames)
                    ep_d["respawn_skipped"] = skip
                    episodes.append(ep_d)
                    tr = time.perf_counter()
                    obs, info = self._reset(new_process=skip)
                    t_reset += time.perf_counter() - tr
                    ep = self._episode(info)
                    self._split_start(ep, info)
                else:
                    obs, info = obs2, info2
            buf["last_value"] = (self.np_policy or self.model).value(self._norm(obs))
            buf.update(wid=sp.wid, copy=sp.copy, version=version, episodes=episodes, runs=self.pending_runs,
                       backend=getattr(sp.env, "backend", "retail"),
                       worker_uid=self._worker_uid, chunk_seq=self._chunk_seq,
                       errors=self.errors, t_chunk=time.perf_counter() - t0, t_reset=t_reset, frames=frames)
            self._chunk_seq += 1
            self.pending_runs, self.errors = [], []
            self.data_q.put(buf)
            self._drain()
            if not self.parent_alive():
                self.stop = True
        self.env.close()
        self._collect_runs()
        if not self.parent_alive():  # nobody reads the queue any more: do not block the exit on it
            self.data_q.cancel_join_thread()
            return
        self.data_q.put({"wid": sp.wid, "closed": True, "runs": self.pending_runs, "errors": self.errors})


_NATIVE_END_NAMES = {
    1: "BallOff",
    2: "LevelFinish",
    3: "GameOver",
    4: "truncated",
    5: "camera_off_quarter",
    6: "stall",
    7: "cap",
    8: "zone_terminal",
    9: "slow_fail",
    10: "gate_truncate",
    11: "error",
}


def _normalize_native_episode(
    e: dict,
    wid: int,
    default_copy: str,
    backend: str,
    version: int,
    action_repeat: int = 1,
) -> dict:
    """Ensure a NativeVecEnv/collect_rollout episode dict matches train_m2.handle_episode."""
    if "ret" in e and "end" in e and "terms" in e and "sr_ms_end" in e:
        out = dict(e)
        out.setdefault("wid", wid)
        out.setdefault("copy", default_copy)
        out.setdefault("backend", backend)
        out.setdefault("version_start", version)
        out.setdefault("start_sr_ms", 0.0)
        out.setdefault("s_start", None)
        out.setdefault("s_end", out.get("s"))
        out.setdefault("jumps", 0)
        out.setdefault("actions", [])
        return out
    end_s = e.get("end") or _NATIVE_END_NAMES.get(int(e.get("end_code", 0)), "truncated")
    fin = bool(e.get("finish", end_s == "LevelFinish"))
    sec_start = int(e.get("start_sector", 1) or 1)
    sec_end = int(e.get("end_sector", e.get("sector") or sec_start) or sec_start)
    max_sec = int(e.get("max_sector", max(sec_end, sec_start)))
    steps = int(e.get("steps", e.get("ep_steps", 0)))
    return {
        "wid": wid,
        "copy": e.get("copy", default_copy),
        "backend": backend,
        "kind": e.get("kind", "tas"),
        "start_frame": int(e.get("start_frame", 0)),
        "start_sector": sec_start,
        "end_sector": sec_end,
        "max_sector": max_sec,
        "start_sr_ms": float(e.get("start_sr_ms", 0.0)),
        "sr_ms_end": float(e.get("sr_ms_end", e.get("sr_ms") or 0.0)),
        "s_start": e.get("s_start"),
        "s_end": e.get("s_end", e.get("s")),
        "end": end_s,
        "finish": fin,
        "success_cp": bool(e.get("success_cp", fin or max_sec > sec_start)),
        "ret": float(e.get("ret", e.get("ep_ret", 0.0))),
        "steps": steps,
        "frames": int(e.get("frames", steps * max(int(action_repeat), 1))),
        "terms": e.get("terms") or {},
        "jumps": int(e.get("jumps", 0)),
        "actions": e.get("actions", []),
        "version_start": int(e.get("version_start", version)),
    }


class NativeRolloutWorker:
    """Multi-env C++ SHM + BatchedCudaPolicy rollout collector emitting #231 pinned batch schema."""

    def __init__(self, spec: WorkerSpec, ctrl_q, data_q):
        import torch
        from .ppo import ActorCritic
        from ..vecenv import BatchedCudaPolicy, NativeVecEnv

        _limit_blas_threads(1)
        self.spec = spec
        self.ctrl_q = ctrl_q
        self.data_q = data_q
        self.version = int(spec.extra.get("version", 0))
        self.temperature = float(spec.extra.get("temperature", 1.0))
        self.stop = False
        self._worker_uid = str(spec.extra.get("worker_uid") or uuid.uuid4().hex[:16])
        self._chunk_seq = 0
        self.env = None
        self.curriculum_state = None
        self.errors: list = []
        self.pending_runs: list = []

        n_envs = int(spec.extra.get("n_envs", 8))
        self._env_ep_ids = [1 + i for i in range(n_envs)]
        self._next_ep_id = n_envs + 1

        venv_factory = spec.extra.get("venv_factory")
        if venv_factory is not None:
            self.venv = venv_factory(spec)
        else:
            copies = spec.extra.get("copies")
            affinity_mask = spec.extra.get("affinity_mask")
            use_shm = bool(spec.extra.get("use_shm", True))
            hl_cfg = getattr(spec.env, "headless", None)
            hl_dict = hl_cfg if isinstance(hl_cfg, dict) else {}
            hl_binary = spec.extra.get("hl_binary") or hl_dict.get("binary")
            hl_root = spec.extra.get("hl_root") or hl_dict.get("root")
            ball_order = spec.extra.get("ball_order") or hl_dict.get("ball_order")

            nv_kwargs = {
                "n": n_envs,
                "copies": copies,
                "use_shm": use_shm,
                "seed": spec.seed,
                "run_root": spec.extra.get("run_root"),
                "hl_binary": hl_binary,
                "hl_root": hl_root,
                "affinity_mask": affinity_mask,
                "starts_pack_path": spec.extra.get("starts_pack_path"),
                "starts_pack_sha256": spec.extra.get("starts_pack_sha256", ""),
                "start_frames": spec.extra.get("start_frames"),
                "reward_config": getattr(spec, "reward", None) or getattr(spec.env, "reward", None),
                "zone_wall": spec.extra.get("zone_wall"),
                "stall_hard_limit": int(spec.extra.get("stall_hard_limit", 0)),
                "stall_window": int(spec.extra.get("stall_window", 0)),
                "stall_progress": float(spec.extra.get("stall_progress", 1.0)),
                "conformal_geo": spec.extra.get("conformal_geo"),
            }
            nv_params = inspect.signature(NativeVecEnv.__init__).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in nv_params.values())
            if has_varkw or "worker_spec" in nv_params:
                nv_kwargs["worker_spec"] = spec
            if ball_order is not None and (has_varkw or "ball_order" in nv_params):
                nv_kwargs["ball_order"] = ball_order
            self.venv = NativeVecEnv(spec.env, **nv_kwargs)

        device = spec.extra.get("policy_device") or os.environ.get("BALLRAIN_POLICY_DEVICE")
        n_obs = self.venv.obs_size
        n_act = int(getattr(getattr(self.venv, "single_action_space", None), "n", 9))
        model = ActorCritic(n_obs, n_act, spec.hidden, spec.activation, spec.actor_heads,
                            layer_norm=getattr(spec, "layer_norm", False))
        if spec.extra.get("model") is not None:
            model.load_state_dict({k: torch.as_tensor(v) for k, v in spec.extra["model"].items()})
        self.policy = BatchedCudaPolicy(
            model,
            rms=spec.extra.get("rms"),
            device=device,
            use_cudagraph=bool(spec.extra.get("use_cudagraph", True)),
        )

    def _apply(self, m: dict):
        if not isinstance(m, dict):
            return
        kind = m.get("type")
        if m.get("cmd") == "stop" or kind == "stop":
            self.stop = True
            return
        sd_in = m["model"] if "model" in m else m.get("state_dict")
        if sd_in is not None:
            import torch
            dev = getattr(self.policy, "device", None)
            sd = {k: (v if torch.is_tensor(v) else torch.as_tensor(v, device=dev)) for k, v in sd_in.items()}
            self.policy.load_state_dict(sd)
        if m.get("rms") is not None:
            self.policy.set_rms(m["rms"])
        if "version" in m and m["version"] is not None:
            self.version = int(m["version"])
            if hasattr(self.venv, "set_version"):
                self.venv.set_version(self.version)
        if "temperature" in m and m["temperature"] is not None:
            self.temperature = float(m["temperature"])
        if m.get("curriculum") is not None:
            cu_state = dict(m["curriculum"])
            env_cfg = getattr(self.spec, "env", None)
            if env_cfg is not None:
                for attr in (
                    "rehearse_starts",
                    "rehearse_always",
                    "p_rehearse",
                    "rehearse_behind_frontier",
                    "rest_starts",
                    "p_rest",
                ):
                    val = getattr(env_cfg, attr, None)
                    if val is not None and attr not in cu_state:
                        cu_state[attr] = val
            self.curriculum_state = cu_state
            if hasattr(self.venv, "set_start_state"):
                self.venv.set_start_state(cu_state)
            elif hasattr(self.venv, "set_curriculum"):
                self.venv.set_curriculum(cu_state)
            elif cu_state.get("bin_fail") is not None and hasattr(self.venv, "set_bin_fail"):
                self.venv.set_bin_fail(cu_state["bin_fail"])
        if m.get("start_frames") is not None and hasattr(self.venv, "set_start_frames"):
            self.venv.set_start_frames(list(m["start_frames"]))
        if m.get("bin_fail") is not None and hasattr(self.venv, "set_bin_fail"):
            self.venv.set_bin_fail(m["bin_fail"])

    def _drain(self, block: bool = False):
        try:
            if block:
                while not self.stop:
                    try:
                        self._apply(self.ctrl_q.get(timeout=5.0))
                        break
                    except queue.Empty:
                        if not Worker.parent_alive():
                            self.stop = True
                            return
            while not self.stop:
                self._apply(self.ctrl_q.get_nowait())
        except queue.Empty:
            pass

    def _build_fallback_chunks(self, batch: dict, norm_eps: list[dict], version: int) -> list[dict]:
        sp = self.spec
        raw_clens = batch.get("chunk_lens")
        clens = [int(x) for x in raw_clens] if raw_clens is not None else [len(batch["rewards"])]
        n_envs = len(clens)
        copy_names = sp.extra.get("copy_names")
        term_arr = np.asarray(batch["terminated"], dtype=bool)
        trunc_arr = np.asarray(batch["truncated"], dtype=bool)
        ep_flat = np.asarray(batch["episode_id"]) if batch.get("episode_id") is not None else None
        fin_flat = np.asarray(batch["finished"], dtype=bool) if batch.get("finished") is not None else None
        ep_reason_map = {
            (int(e["env"]), int(e["step"])): e["end"]
            for e in norm_eps
            if "env" in e and "step" in e and "end" in e
        }
        chunks = []
        off = 0
        for i in range(n_envs):
            T_c = clens[i]
            end = off + T_c
            copy_i = copy_names[i] if (copy_names and i < len(copy_names)) else f"{sp.copy}-{i:02d}"
            t_i = term_arr[off:end]
            tr_i = trunc_arr[off:end]
            done_i = t_i | tr_i
            if ep_flat is not None:
                ep_ids_i = ep_flat[off:end]
            else:
                ep_ids_i = np.empty(T_c, dtype=np.int64)
                cur = self._env_ep_ids[i]
                for t in range(T_c):
                    ep_ids_i[t] = cur
                    if done_i[t]:
                        cur = self._next_ep_id
                        self._next_ep_id += 1
                self._env_ep_ids[i] = cur
            end_reasons_i = {}
            for t_loc in np.flatnonzero(done_i).tolist():
                if (i, t_loc) in ep_reason_map:
                    end_reasons_i[t_loc] = ep_reason_map[(i, t_loc)]
                elif fin_flat is not None and bool(fin_flat[off + t_loc]):
                    end_reasons_i[t_loc] = "LevelFinish"
                elif bool(t_i[t_loc]):
                    end_reasons_i[t_loc] = "BallOff"
                else:
                    end_reasons_i[t_loc] = "truncated"
            chunks.append({
                "len": T_c,
                "wid": sp.wid,
                "copy": copy_i,
                "worker_uid": self._worker_uid,
                "chunk_seq": self._chunk_seq,
                "episode_id": ep_ids_i,
                "end_reasons": end_reasons_i,
            })
            off = end
        return chunks

    def _drain_async_events(self, pending_eps: list, pending_runs: list,
                            copy_names, sp, backend: str, action_repeat: int) -> None:
        if not hasattr(self.venv, "drain_events"):
            return
        res = self.venv.drain_events()
        if isinstance(res, tuple) and len(res) == 2:
            raw_eps, raw_runs = res
        elif isinstance(res, dict):
            raw_eps, raw_runs = res.get("episodes") or (), res.get("runs") or ()
        else:
            raw_eps, raw_runs = (), ()
        if raw_runs:
            pending_runs.extend(raw_runs)
        if not raw_eps:
            return
        ep_tag_cache = getattr(self.venv, "_ep_start_tags", None)
        n_envs = int(getattr(self.venv, "num_envs", 1))
        ver = self.version
        for e in raw_eps:
            env_i = int(e.get("env", 0))
            c_i = copy_names[env_i] if (copy_names and 0 <= env_i < len(copy_names)) else f"{sp.copy}-{env_i:02d}"
            wid_i = sp.wid + env_i if n_envs > 1 else sp.wid
            norm_e = _normalize_native_episode(e, wid_i, c_i, backend, ver, action_repeat)
            norm_e["wid"] = wid_i
            pending_eps.append(norm_e)
            # Events can be drained by a sibling slot before this slot's terminal
            # transition is polled. Keep a per-slot FIFO independent of log batches.
            end_events = getattr(self, "_async_end_events", None)
            if end_events is not None:
                end_events[env_i].append(norm_e)
            if ep_tag_cache is not None:
                tag = e.get("start_tag")
                eid = e.get("episode_id")
                if tag is not None and eid is not None:
                    ep_tag_cache.setdefault((env_i, int(eid)), tag)

    def _run_async_slots(self, sp, T: int, copy_names, backend: str, action_repeat: int) -> None:
        import torch

        venv = self.venv
        N = int(getattr(venv, "num_envs", 1))
        D = int(getattr(venv, "obs_size", venv.obs_buf.shape[1]))
        use_start_tags = bool(getattr(venv, "_start_tags_enabled", False))
        ep_tag_cache = getattr(venv, "_ep_start_tags", None)
        if ep_tag_cache is None:
            ep_tag_cache = {}
        pin = bool(getattr(self.policy, "is_cuda", False) and torch.cuda.is_available())
        obs_pad = torch.zeros((N, D), dtype=torch.float32, pin_memory=pin)
        obs_pad_np = obs_pad.numpy()
        tval_pad = torch.zeros((N, D), dtype=torch.float32, pin_memory=pin)
        tval_pad_np = tval_pad.numpy()

        def _alloc_slot_buf():
            b = {
                "raw": np.empty((T, D), np.float32),
                "actions": np.empty(T, np.int64),
                "logp": np.empty(T, np.float32),
                "values": np.empty(T, np.float32),
                "rewards": np.empty(T, np.float32),
                "terminated": np.zeros(T, bool),
                "truncated": np.zeros(T, bool),
                "trunc_values": np.zeros(T, np.float32),
                "episode_id": np.zeros(T, np.int64),
                "end_reasons": {},
                "end_episodes": {},
            }
            if use_start_tags:
                b["past_cp"] = np.zeros(T, bool)
            return b

        slot_bufs = [_alloc_slot_buf() for _ in range(N)]
        slot_pos = [0] * N
        slot_frames = [0] * N
        slot_ver = [self.version] * N
        slot_t0 = [time.perf_counter()] * N
        slot_cseq = [0] * N
        slot_copies = [
            copy_names[i] if (copy_names and i < len(copy_names)) else f"{sp.copy}-{i:02d}"
            for i in range(N)
        ]
        pending_eps: list = []
        pending_runs: list = []
        from collections import deque
        self._async_end_events = [deque() for _ in range(N)]

        def _emit_slot_chunk(i: int, last_val: float, still_alive: bool) -> None:
            nonlocal pending_eps, pending_runs
            buf = slot_bufs[i]
            if use_start_tags:
                eids = buf["episode_id"]
                if any((i, int(eid)) not in ep_tag_cache for eid in eids):
                    self._drain_async_events(pending_eps, pending_runs, copy_names, sp, backend, action_repeat)
                tags_i = []
                ref_map = {}
                start_ref = np.full(T, -1, np.int16)
                for t_i in range(T):
                    eid = int(eids[t_i])
                    tag = ep_tag_cache.get((i, eid))
                    if tag is not None:
                        r_idx = ref_map.get(eid)
                        if r_idx is None:
                            r_idx = len(tags_i)
                            tags_i.append(tag)
                            ref_map[eid] = r_idx
                        start_ref[t_i] = r_idx
                buf["start_tags"] = tags_i
                buf["start_ref"] = start_ref
                if T > 0:
                    last_eid = int(eids[T - 1])
                    stale = [
                        k for k in ep_tag_cache
                        if k[0] == i and (k[1] < last_eid or (not still_alive and k[1] == last_eid))
                    ]
                    for k in stale:
                        ep_tag_cache.pop(k, None)

            slot_cseq[i] += 1
            self._chunk_seq += 1
            now = time.perf_counter()
            errs = list(self.errors)
            self.errors = []
            buf.update(
                obs=None,
                last_value=float(last_val),
                wid=sp.wid + i if N > 1 else sp.wid,
                copy=slot_copies[i],
                version=slot_ver[i],
                backend=backend,
                worker_uid=f"{self._worker_uid}-{i}",
                chunk_seq=slot_cseq[i],
                episodes=pending_eps,
                runs=pending_runs,
                errors=errs,
                t_chunk=now - slot_t0[i],
                t_reset=0.0,
                frames=slot_frames[i],
            )
            pending_eps = []
            pending_runs = []
            self.data_q.put(buf)
            slot_bufs[i] = _alloc_slot_buf()
            slot_pos[i] = 0
            slot_frames[i] = 0
            slot_ver[i] = self.version
            slot_t0[i] = now

        if hasattr(venv, "set_version"):
            venv.set_version(self.version)
        venv.async_start(relaunch=True)
        coalesce_us = int(sp.extra.get("async_coalesce_us", 200))

        slot_ids = venv.async_slot_ids_buf
        has_step = venv.async_has_step_buf
        has_obs = venv.async_has_obs_buf
        obs_buf = venv.obs_buf
        trunc_obs_buf = venv.trunc_obs_buf
        rew_buf = venv.rew_buf
        term_buf = venv.term_buf
        trunc_buf = venv.trunc_buf
        ep_end_buf = venv.ep_end_buf
        next_ep_id_buf = venv.async_next_ep_id_buf
        past_cp_buf = venv.past_cp_buf
        step_frames_buf = venv.step_frames_buf

        while not self.stop:
            self._drain()
            if self.stop:
                break
            k = venv.async_poll(min_ready=1, coalesce_us=coalesce_us, timeout_ms=50)
            if k <= 0:
                if not Worker.parent_alive():
                    self.stop = True
                continue

            trunc_rows = []
            need_drain = False
            for r in range(k):
                if has_step[r]:
                    term_r = bool(term_buf[r])
                    trunc_r = bool(trunc_buf[r])
                    if term_r or trunc_r:
                        need_drain = True
                        if trunc_r and not term_r:
                            trunc_rows.append(r)
                else:
                    need_drain = True

            tvals = None
            if trunc_rows:
                m_t = len(trunc_rows)
                tval_pad_np[:m_t] = trunc_obs_buf[trunc_rows]
                if hasattr(self.policy, "value_padded"):
                    tvals = self.policy.value_padded(tval_pad, m_t)
                else:
                    tvals = self.policy.value_batch(tval_pad_np[:m_t])
            tval_map = {r: float(tvals[j]) for j, r in enumerate(trunc_rows)} if trunc_rows else {}

            if need_drain:
                self._drain_async_events(pending_eps, pending_runs, copy_names, sp, backend, action_repeat)

            for r in range(k):
                if not has_step[r]:
                    continue
                i = int(slot_ids[r])
                t = slot_pos[i]
                buf = slot_bufs[i]
                term_r = bool(term_buf[r])
                trunc_r = bool(trunc_buf[r])
                buf["rewards"][t] = float(rew_buf[r])
                buf["terminated"][t] = term_r
                buf["truncated"][t] = trunc_r and not term_r
                if trunc_r and not term_r:
                    buf["trunc_values"][t] = tval_map[r]
                if term_r or trunc_r:
                    buf["end_reasons"][t] = _NATIVE_END_NAMES.get(int(ep_end_buf[r]), "truncated")
                    if self._async_end_events[i]:
                        buf["end_episodes"][t] = self._async_end_events[i].popleft()
                if use_start_tags:
                    buf["past_cp"][t] = bool(past_cp_buf[r])
                slot_frames[i] += int(step_frames_buf[r])
                slot_pos[i] = t + 1
                if slot_pos[i] == T and (term_r or trunc_r):
                    _emit_slot_chunk(i, 0.0, False)

            obs_rows = [r for r in range(k) if has_obs[r]]
            if obs_rows:
                m = len(obs_rows)
                obs_pad_np[:m] = obs_buf[obs_rows]
                if hasattr(self.policy, "act_padded"):
                    acts, logps, vals = self.policy.act_padded(obs_pad, m, temperature=self.temperature)
                else:
                    acts, logps, vals = self.policy.act_batch(obs_pad_np[:m], temperature=self.temperature)

                sub_slots = np.empty(m, np.int32)
                for j, r in enumerate(obs_rows):
                    i = int(slot_ids[r])
                    if slot_pos[i] == T:
                        _emit_slot_chunk(i, float(vals[j]), True)
                    t = slot_pos[i]
                    if t == 0:
                        slot_ver[i] = self.version
                        slot_t0[i] = time.perf_counter()
                    buf = slot_bufs[i]
                    buf["raw"][t] = obs_buf[r]
                    buf["actions"][t] = int(acts[j])
                    buf["logp"][t] = float(logps[j])
                    buf["values"][t] = float(vals[j])
                    buf["episode_id"][t] = int(next_ep_id_buf[r])
                    sub_slots[j] = i

                venv.async_submit(sub_slots, acts[:m])

            if not Worker.parent_alive():
                self.stop = True

        if pending_runs or pending_eps:
            self.data_q.put({
                "wid": sp.wid,
                "episodes": pending_eps,
                "runs": pending_runs,
                "errors": [],
            })

    def run(self):
        collect_fn = self.spec.extra.get("collect_fn")
        use_async = (
            collect_fn is None
            and hasattr(self.venv, "async_start")
            and not bool(self.spec.extra.get("sync_vecenv", False))
        )
        if collect_fn is None:
            from ..vecenv import collect_rollout as collect_fn

        sp = self.spec
        T = int(sp.chunk)
        cr_params = inspect.signature(collect_fn).parameters
        cr_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cr_params.values())
        accept_wid = cr_varkw or "wid" in cr_params
        accept_ver = cr_varkw or "version" in cr_params
        copy_names = sp.extra.get("copy_names")
        action_repeat = int(getattr(sp.env, "action_repeat", 1) or 1)
        backend = getattr(self.venv, "backend", "shm")

        def _extract_runs(ev) -> list:
            if isinstance(ev, tuple) and len(ev) == 2:
                return list(ev[1] or ())
            if isinstance(ev, dict):
                return list(ev.get("runs") or ())
            return []

        final_runs: list = []
        try:
            self._drain(block=True)
            if not self.stop:
                if use_async:
                    self._run_async_slots(sp, T, copy_names, backend, action_repeat)
                else:
                    if hasattr(self.venv, "reset_into"):
                        obs_cur, _ = self.venv.reset_into()
                        obs_cur = obs_cur.copy()
                    else:
                        obs_cur, _ = self.venv.reset()
                    while not self.stop:
                        self._drain()
                        if self.stop:
                            break
                        version = self.version
                        t0 = time.perf_counter()
                        cr_kw = {"obs0": obs_cur, "temperature": self.temperature}
                        if accept_wid:
                            cr_kw["wid"] = sp.wid
                        if accept_ver:
                            cr_kw["version"] = version
                        batch, obs_cur = collect_fn(self.venv, self.policy, T, **cr_kw)
                        self._chunk_seq += 1
                        raw_eps = batch.get("episodes") or ()
                        norm_eps = []
                        for e in raw_eps:
                            env_i = int(e.get("env", 0))
                            c_i = copy_names[env_i] if (copy_names and env_i < len(copy_names)) else f"{sp.copy}-{env_i:02d}"
                            norm_eps.append(_normalize_native_episode(e, sp.wid, c_i, backend, version, action_repeat))
                        batch["episodes"] = norm_eps
                        if "chunks" not in batch or batch["chunks"] is None:
                            batch["chunks"] = self._build_fallback_chunks(batch, norm_eps, version)
                        batch.setdefault("obs", None)
                        batch.setdefault("runs", [])
                        batch.setdefault("errors", [])
                        batch.update(
                            wid=sp.wid,
                            copy=sp.copy,
                            version=version,
                            backend=backend,
                            worker_uid=self._worker_uid,
                            chunk_seq=self._chunk_seq,
                            t_chunk=time.perf_counter() - t0,
                            t_reset=0.0,
                        )
                        self.data_q.put(batch)
                        self._drain()
                        if not Worker.parent_alive():
                            self.stop = True
        finally:
            if hasattr(self.venv, "stop"):
                try:
                    self.venv.stop()
                except Exception:  # noqa: BLE001
                    pass
            if hasattr(self.venv, "drain_events"):
                try:
                    final_runs.extend(_extract_runs(self.venv.drain_events()))
                except Exception:  # noqa: BLE001
                    pass
            try:
                close_ret = self.venv.close()
                if close_ret is not None:
                    final_runs.extend(_extract_runs(close_ret))
            finally:
                if hasattr(self.venv, "drain_events"):
                    try:
                        final_runs.extend(_extract_runs(self.venv.drain_events()))
                    except Exception:  # noqa: BLE001
                        pass
        if not Worker.parent_alive():
            self.data_q.cancel_join_thread()
            return
        self.data_q.put({"wid": sp.wid, "closed": True, "runs": final_runs, "errors": self.errors})


def worker_main(spec: WorkerSpec, ctrl_q, data_q):
    use_native = bool(spec.extra.get("native_vecenv") or os.environ.get("BALLRAIN_NATIVE_VECENV") == "1")
    if use_native:
        has_factory = spec.extra.get("venv_factory") is not None
        from ..vecenv import native_available
        if has_factory or native_available():
            nw = None
            try:
                nw = NativeRolloutWorker(spec, ctrl_q, data_q)
                nw.run()
                return
            except BaseException as e:  # noqa: BLE001
                data_q.put({"wid": spec.wid, "fatal": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"})
                if nw is not None and getattr(nw, "venv", None) is not None:
                    try:
                        nw.venv.close()
                    except Exception:  # noqa: BLE001
                        pass
                return
        if spec.extra.get("strict_native"):
            data_q.put({"wid": spec.wid, "fatal": "RuntimeError: ballrain_vecenv shared library not available"})
            return

    w = None
    try:
        w = Worker(spec, ctrl_q, data_q)
        w.run()
    except BaseException as e:  # noqa: BLE001
        data_q.put({"wid": spec.wid, "fatal": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"})
        if w is not None and w.env is not None:
            try:
                w.env.close()
            except Exception:  # noqa: BLE001
                pass
