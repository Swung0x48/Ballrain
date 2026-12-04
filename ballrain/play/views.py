"""Start views of the play service's hand-over prefixes: the same record intro with a different camera, the arrow keys
of the record's own frames turned to match.

Level 1, retail, measured on the HS01 prefix: StartLevel at frame 103, the camera navigation active from frame 142, the
ball there and controllable at frame 936. In the 794 frames between, Shift + left / right turns the camera as in play
(a quarter turn, Cam_OrientRef set 67 frames after the press) and no ball exists yet, so a turn there costs nothing.
The record presses Shift + left once at frame 141 (Cam_OrientRef 90 -> 180 degrees at frame 208); that is the camera
every prefix has had so far ("the AI's view").

A view is named by what the player would press at the hand-over to get it from the AI's view:
  L  one Shift + left more   (the record's press and a second one 71 frames later)
  R  one Shift + right       (the record's press left out)
  B  two presses, 180        (the record's press with the other arrow)
The frames after the camera press are the record's until the policy takes over; their arrows are turned so that each
pushes the same world direction as before. The turned keys do not reproduce the record bit for bit (the camera matrix
is not an exact mirror of the AI's: 13 press sequences measured, the closest differs by 8.7e-8 in one component, and a
whole prefix replayed this way is 80 units off after 5000 frames), which is why a view is made at generation time: the
policy drives from its first frame under that camera (world actions are mapped through Cam_OrientRef at every step),
and the prefix is a record of its own, replayed without any change."""
from __future__ import annotations

import numpy as np

from .. import tas

VIEWS = ("L", "R", "B")
SECOND_PRESS_AFTER = 71  # frames between the record's camera press and a second one (a turn takes 67)
_U, _D, _L, _R = tas.KEY_UP, tas.KEY_DOWN, tas.KEY_LEFT, tas.KEY_RIGHT
_ARROWS = _U | _D | _L | _R
# the key that pushes where `key` pushed under the AI's view
_TURN = {"L": {_U: _L, _L: _D, _D: _R, _R: _U}, "R": {_U: _R, _R: _D, _D: _L, _L: _U}, "B": {_U: _D, _D: _U, _L: _R, _R: _L}}


# ---- the stock of view prefixes the service hands out (server, keeper)
# tasks.json, top level:  "view_lives": {"dir": "lives_view", "views": ["L", "R", "B"], "fresh": 4, "max_served": 3,
#                                        "max_lives": 12}
# Absent or without views: the service serves and generates plain prefixes only. The file is re-read when it changes,
# so this is the switch (and the way back) without a restart. dir is relative to runtime/play (or absolute);
# <dir>/<view>/<task id>/index.json has the entries, as a task's own lives directory.
def stock_config(table) -> dict | None:
    c = (table or {}).get("view_lives")
    if not isinstance(c, dict):
        return None
    vs = [v for v in (c.get("views") or []) if v in VIEWS]
    return dict(c, views=vs) if vs else None


def stock_dir(data_dir, cfg: dict, view: str, task_id: str):
    from pathlib import Path
    return (Path(data_dir) / str(cfg.get("dir") or "lives_view") / str(view) / str(task_id)).resolve()


def stock_key(view: str, task_id: str) -> str:
    """The life_served key of a view stock (the server counts under it, the keeper retires by it)."""
    return f"view/{view}/{task_id}"


def requested(req, spot: str) -> str | None:
    """The start view a completion request asks for at this spot: "view" (one view for whatever spot is drawn), else
    "views" {spot: view} (the player's saved choices). Anything else: None."""
    if not isinstance(req, dict):
        return None
    v = req.get("view")
    if not (isinstance(v, str) and v in VIEWS):
        m = req.get("views")
        v = m.get(str(spot)) if isinstance(m, dict) else None
    return v if isinstance(v, str) and v in VIEWS else None


def ref_quarter(matrix) -> int:
    """Quarter turn (0..3) of a Cam_OrientRef matrix (yaw of its z row, as the play client's ref_quarter), -1 without one."""
    m = np.asarray(matrix, np.float64).reshape(-1, 3)
    if m.shape[0] < 3 or not np.isfinite(m[:3]).all():
        return -1
    return int(round(float(np.degrees(np.arctan2(m[2][0], m[2][2]))) / 90.0)) % 4


def turn_keys(keys: int, view: str) -> int:
    out = int(keys) & ~_ARROWS
    for b in (_U, _D, _L, _R):
        if int(keys) & b:
            out |= _TURN[view][b]
    return out


def camera_press(frames, control_frame: int) -> tuple[int, int]:
    """(frame, arrow) of the record's one Shift + left / right press before the ball is controllable. Raises when the
    intro has none or several (a view is then not defined for this record)."""
    k = np.asarray(frames["keys"][:int(control_frame)]).astype(np.int64)
    sh = np.flatnonzero((k & tas.KEY_SHIFT) != 0)
    if len(sh) != 1 or bin(int(k[sh[0]]) & (_L | _R)).count("1") != 1:
        raise ValueError(f"the record's intro has {len(sh)} Shift frames; a start view needs exactly one camera press")
    return int(sh[0]), int(k[sh[0]]) & (_L | _R)


def view_prefix(frames, view: str | None, control_frame: int):
    """The record's first frames under a start view (see the module text). frames: the record's own frames from frame
    0 (any length past the camera press); control_frame: the first frame the ball is controllable."""
    if view is None:
        return frames
    if view not in VIEWS:
        raise ValueError(f"start view {view!r}")
    p, arrow = camera_press(frames, control_frame)
    other = (_L | _R) ^ arrow
    same = "L" if arrow == _L else "R"       # the view the record's own arrow turns towards
    out = frames.copy()
    k = out["keys"].astype(np.int64)
    q = p + SECOND_PRESS_AFTER
    if view == "B":
        k[p] = (k[p] & ~arrow) | other
    elif view == same:
        if q + 67 + 8 >= int(control_frame) or (k[p + 1:q + 68] & _ARROWS).any():
            raise ValueError("no room for a second camera press before the ball is controllable")
        k[q] = k[q] | tas.KEY_SHIFT | arrow
    else:
        k[p] = k[p] & ~(tas.KEY_SHIFT | arrow)
    for i in range(p + 1, len(k)):  # the record's arrows after its camera press (it holds some just before control)
        if not (k[i] & tas.KEY_SHIFT):
            k[i] = turn_keys(int(k[i]), view)
    out["keys"] = k.astype(out["keys"].dtype)
    return out
