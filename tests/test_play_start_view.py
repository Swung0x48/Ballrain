"""The play client's start view (StartTurn: one Shift + arrow press on a frame without a physics step, 67 or 66 frames
before the hand-over) and the scorer's prefix check that accepts exactly that frame."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from ballrain import tas

REPO = Path(__file__).resolve().parents[1]
DELTA = np.float32(3.7878787517547607)
U, L, R, SH = tas.KEY_UP, tas.KEY_LEFT, tas.KEY_RIGHT, tas.KEY_SHIFT


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BALLRAIN_WORK_DIR", str(tmp_path))
    m = _load("ballrain_play_sv", "tools/play/client/ballrain_play.py")
    monkeypatch.setattr(m, "PLAY", tmp_path / "play")
    monkeypatch.setattr(m, "say", lambda s="": None)
    return m


class _Time(dict):
    pass


class _Session:
    """Physics steps on the frames whose index has parity `odd`; last_psi changes when a step ran."""

    def __init__(self, f0, odd, paused=False):
        self.f, self.odd, self.paused, self.psi = f0, odd, paused, 0.0
        self.tracker = type("T", (), {})()
        self.tracker.obs = type("O", (), {})()
        self.tracker.obs.time = {"last_psi": self.psi}

    def act(self):
        if not self.paused and self.f % 2 == self.odd:
            self.psi += 1.0
        self.f += 1
        self.tracker.obs.time = {"last_psi": self.psi}


def _run(m, view, keys, odd, paused=False):
    k = 1000
    tail = tas.make_frames([DELTA] * len(keys), keys)
    f0 = k - len(tail)
    s = _Session(f0, odd, paused)
    t = m.StartTurn(view, tail, k)
    sent = []
    for i in range(len(tail)):
        fr = t.frame(f0 + i, tail[i:i + 1], s)
        sent.append(int(fr["keys"][0]))
        s.act()
        t.ran(f0 + i, s)
    return t, sent, f0


@pytest.mark.parametrize("odd", [0, 1])
@pytest.mark.parametrize("view", ["L", "R"])
def test_press_goes_to_the_frame_without_a_physics_step(client, odd, view):
    keys = [U | R] * 300  # the prefix holds up + right throughout
    t, sent, f0 = _run(client, view, keys, odd)
    assert t.press in (1000 - 67, 1000 - 66) and t.press % 2 != odd and t.on_step is False
    a, b = (L, R) if view == "L" else (R, L)
    for i, kk in enumerate(sent):
        if f0 + i == t.press:
            assert kk & SH and kk & a and not kk & b and kk & U
        else:
            assert kk == keys[i]


def test_no_press_without_a_view_or_when_the_prefix_turns_or_pauses(client):
    keys = [U] * 300
    assert _run(client, None, keys, 1)[1] == keys
    k2 = list(keys)
    k2[-100] = U | SH | L
    t, sent, _ = _run(client, "L", k2, 1)
    assert t.press is None and sent == k2 and t.why
    t, sent, _ = _run(client, "L", keys, 1, paused=True)
    assert t.press is None and sent == keys and t.why
    t, sent, _ = _run(client, "R", [U] * 40, 1)  # too few frames sent by the client
    assert t.press is None and sent == [U] * 40


def test_view_setting_is_per_spot_and_f6_f7_step_it(client, monkeypatch):
    assert client.get_view("ubend") is None
    down = set()
    monkeypatch.setattr(client, "key_down", lambda n: n in down)
    vk = client.ViewKeys("ubend")
    for key, want in (("f7", "R"), ("f7", "B"), ("f7", "B"), ("f6", "R"), ("f6", None), ("f6", "L"), ("f6", "L"), ("f7", None)):
        down.add(key)
        vk.poll()
        down.clear()
        vk.poll()
        assert client.get_view("ubend") == want
    client.set_view("room", "L")
    assert client.get_view("room") == "L" and client.get_view("ubend") is None


def test_report_reads_the_jump_from_the_rows(client):
    t = client.StartTurn("L", tas.make_frames([DELTA] * 300, [U] * 300), 1000)
    t.press, t.on_step = 933, False
    m0 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1], [0, 0, 0]], np.float32)  # yaw 180
    m1 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, 0]], np.float32)   # yaw -90
    r = t.report("L", [m0, m1, m1], [1000, 1001, 1002])
    assert r["done"] and r["ref_jump_frame"] == 1000 and r["ref_quarter_before"] == 2 and r["ref_quarter_after"] == 3
    assert r["off_quarter_deg"] == 0.0
    # Shift + arrow newly down in the hand-over frame: Cam_OrientRef is set one frame into the restarted turn
    a = np.radians(180.0 + 90.0 / 66.0)
    off = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)], [0, 0, 0]], np.float32)
    r = t.report("L", [m0, m0, off, off], [1000, 1001, 1002, 1003])
    assert not r["done"] and abs(r["off_quarter_deg"] - 1.3636) < 1e-3
    assert client.off_quarter([]) == 0.0 and client.off_quarter([np.full((4, 3), np.nan)]) == 0.0
    assert t.report(None, [m0], [1000]) is None
    t2 = client.StartTurn("L", tas.make_frames([DELTA] * 20, [U] * 20), 1000)
    assert t2.report("L", [m0], [1000]) == {"view": "L", "done": False, "why": t2.why}


def test_scorer_names_a_180_view_by_its_second_press():
    sc = _load("play_scorer_sv2", "tools/play/scorer.py")
    k = 400
    keys = [U] * 600
    keys[k - 66] = U | SH | L
    assert not sc.second_press(tas.make_frames([DELTA] * 600, keys), k, "L")
    keys[k + 1] = SH | L
    fr = tas.make_frames([DELTA] * 600, keys)
    assert sc.second_press(fr, k, "L") and not sc.second_press(fr, k, "R") and not sc.second_press(fr, k, None)
    keys[k + 1] = SH | R                                       # the other arrow is not a 180
    assert not sc.second_press(tas.make_frames([DELTA] * 600, keys), k, "L")
    keys2 = [U] * 400
    keys2[k - 67] = U | SH | R                                 # press at k - 67: the second one is the hand-over frame,
    assert not sc.second_press(tas.make_frames([DELTA] * 400, keys2), k, "R")   # which this record does not have


def test_scorer_prefix_check_accepts_only_the_start_view_frame():
    sc = _load("play_scorer_sv", "tools/play/scorer.py")
    k = 400
    rng = np.random.default_rng(3)
    keys = [int(x) for x in rng.choice([U, U | L, U | R, 0, R, L], size=k + 50)]
    frames = tas.make_frames([DELTA] * len(keys), keys)
    sha = hashlib.sha256(tas.frames_to_bytes(frames[:k])).hexdigest()
    assert sc.prefix_check(frames, k, sha) == (True, None)

    def edited(f, new):
        g = frames.copy()
        g["keys"][f] = new
        return g

    for f in (k - 67, k - 66):
        o = keys[f]
        assert sc.prefix_check(edited(f, (o & ~R) | SH | L), k, sha) == (True, "L")
        assert sc.prefix_check(edited(f, (o & ~L) | SH | R), k, sha) == (True, "R")
        want = (True, "L") if o & L else (True, "R") if o & R else (False, None)  # Shift added to an arrow the prefix holds
        assert sc.prefix_check(edited(f, o | SH), k, sha) == want
        assert sc.prefix_check(edited(f, ((o & ~R) | SH | L) ^ U), k, sha) == (False, None)  # another key changed too
        assert sc.prefix_check(edited(f, o ^ U), k, sha) == (False, None)
    assert sc.prefix_check(edited(k - 65, keys[k - 65] | SH | L), k, sha) == (False, None)
    assert sc.prefix_check(edited(k - 68, keys[k - 68] | SH | L), k, sha) == (False, None)
    g = edited(k - 67, (keys[k - 67] & ~R) | SH | L)
    g["keys"][k - 66] = (keys[k - 66] & ~R) | SH | L
    assert sc.prefix_check(g, k, sha) == (False, None)
    assert sc.prefix_check(frames[:k - 1], k, sha) == (False, None)


@pytest.mark.parametrize("odd", [0, 1])
def test_180_is_the_quarter_press_and_a_second_one_67_frames_later(client, odd):
    """Without a prefix made under the view, "B" is the left quarter press before the hand-over and the same press again
    in the frame that turn ends (the hand-over frame or the next one), which the client still sends itself."""
    t, sent, f0 = _run(client, "B", [U | R] * 300, odd)
    assert t.twice and t.press in (933, 934) and t.press % 2 != odd
    assert sent[t.press - f0] == (U | SH | L) and sum(1 for x in sent if x & SH) == 1   # one press in the prefix, as "L"
    assert t.press2 == t.press + 67 and t.press2 in (1000, 1001) and t.press2 < 1000 + client.LIVE_DELAY
    assert [t.after(f) for f in (1000, 1001, 1002)] == [SH | L if f == t.press2 else 0 for f in (1000, 1001, 1002)]
    q = lambda n: np.array([[np.cos(n * np.pi / 2), 0, -np.sin(n * np.pi / 2)], [0, 1, 0],
                            [np.sin(n * np.pi / 2), 0, np.cos(n * np.pi / 2)], [0, 0, 0]], np.float32)
    fd = list(range(1000, 1000 + 140))
    ref = [q(2) if f <= t.press + 67 else (q(3) if f <= t.press2 + 67 else q(0)) for f in fd]   # the row after frame f - 1
    r = t.report("B", ref, fd)
    assert r["done"] and r["ref_jump_frame"] == t.press + 67 and r["ref_jump2_frame"] == t.press2 + 67
    assert r["ref_quarter_before"] == 2 and r["ref_quarter_after"] == 0 and r["press2_frame"] == t.press2
    r = t.report("B", ref[:40], fd[:40])                      # the round ended before the second turn was over
    assert not r["done"] and "why" in r
    ref2 = [q(2) if f <= t.press + 67 else q(3) for f in fd]  # the second turn never came
    assert not t.report("B", ref2, fd)["done"]
    one = client.StartTurn("L", tas.make_frames([DELTA] * 300, [U] * 300), 1000)
    assert not one.twice and one.press2 is None and one.after(1000) == 0 and one.after(1001) == 0
    t3, sent3, _ = _run(client, "B", [U] * 40, odd)           # too few frames: nothing pressed, before or after
    assert t3.press is None and t3.press2 is None and t3.after(1000) == 0 and t3.after(1001) == 0


def test_a_prefix_made_under_a_view_is_reported_from_the_camera(client):
    """A completion whose prefix was made under a view ("view") is replayed unchanged and reported from the camera at
    the hand-over."""
    assert client.prefix_view({"view": "B"}) == "B" and client.prefix_view({"view": "x"}) is None and client.prefix_view({}) is None
    m = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], np.float32)  # yaw 0
    assert client.prefix_view_report("B", [m, m]) == {"view": "B", "by": "prefix", "done": True, "ref_quarter": 0, "off_quarter_deg": 0.0}
    r = client.prefix_view_report("B", [m, m], 0)
    assert r["done"] and r["ref_quarter_expected"] == 0
    assert not client.prefix_view_report("B", [m, m], 1)["done"]   # the camera is not the one the prefix was recorded with
    from ballrain.play import views
    assert views.ref_quarter(m) == client.ref_quarter(m) == 0 and views.ref_quarter(np.full((4, 3), np.nan)) == -1
    assert "生成时就转好" in client.view_how("B", "B") and "再转一次" in client.view_how("B", None)
    assert "0.25 秒" in client.view_how("L", None) and client.view_how(None, None) == ""


def test_view_prefix_turns_the_intro_press_and_the_record_arrows():
    """ballrain.play.views: the record's one camera press before the ball is controllable decides the AI's view; a view
    changes that press (R: left out, B: the other arrow, L: a second one 71 frames later) and turns every later arrow."""
    from ballrain.play import views
    D = tas.KEY_DOWN
    keys = [0] * 1000
    keys[140], keys[141] = tas.KEY_Q, SH | L
    for i in range(934, 1000):
        keys[i] = U | R
    fr = tas.make_frames([DELTA] * 1000, keys)
    assert views.camera_press(fr, 936) == (141, L)
    assert views.view_prefix(fr, None, 936) is fr
    for view, at141, at212, late in (("R", 0, 0, R | D), ("B", SH | R, 0, D | L), ("L", SH | L, SH | L, L | U)):
        o = views.view_prefix(fr, view, 936)["keys"]
        assert int(o[141]) == at141 and int(o[212]) == at212 and int(o[140]) == tas.KEY_Q
        assert all(int(x) == late for x in o[934:]) and not o[142:212].any() and not o[213:934].any()
    assert int(fr["keys"][141]) == SH | L  # the input is not changed
    with pytest.raises(ValueError):
        views.view_prefix(tas.make_frames([DELTA] * 1000, [0] * 1000), "B", 936)  # no camera press in the intro
    k2 = list(keys); k2[300] = SH | R
    with pytest.raises(ValueError):
        views.view_prefix(tas.make_frames([DELTA] * 1000, k2), "B", 936)          # two presses
    for v, table in views._TURN.items():   # a view's key table is a rotation: 4 distinct keys, and L then R is the identity
        assert sorted(table.values()) == sorted(table)
    for kk in (U, D, L, R, U | L, D | R):
        assert views.turn_keys(views.turn_keys(kk, "L"), "R") == kk and views.turn_keys(views.turn_keys(kk, "B"), "B") == kk
        assert views.turn_keys(views.turn_keys(kk, "L"), "L") == views.turn_keys(kk, "B")


def test_completion_request_names_the_start_view(client):
    """0.1.27: the request says which start view the player wants, so the service can hand out a prefix made under it:
    --view for whatever spot is drawn, else the saved choices by spot; nothing when switched off or nothing is chosen."""
    from argparse import Namespace
    assert client.PREFIX_VIEWS is True
    assert client.view_request(Namespace(view=None)) == {} and client.view_request(None) == {}
    client.set_view("ubend", "B")
    client.set_view("room", "L")
    assert client.view_request(Namespace(view=None)) == {"views": {"ubend": "B", "room": "L"}}
    assert client.view_request(Namespace(view="R")) == {"view": "R"}
    assert client.view_request(Namespace(view="R", no_view_prefix=True)) == {}
    client.set_view("room", None)
    c = client.load_cfg(); c["views"]["junk"] = "Q"; client.save_cfg(c)
    assert client.view_request(Namespace(view=None)) == {"views": {"ubend": "B"}}
    client.PREFIX_VIEWS = False
    assert client.view_request(Namespace(view="R")) == {} and client.view_request(Namespace(view="R", view_prefix=True)) == {"view": "R"}
    sent = []
    api = type("A", (), {"post_json": lambda self, path, body: sent.append((path, body)) or (_ for _ in ()).throw(RuntimeError("stop"))})()
    with pytest.raises(RuntimeError):
        client.get_completion(api, "HS01", Namespace(view="B", view_prefix=True))
    assert sent == [("/completions", {"type": "completion_request", "task": "HS01", "client_version": client.VERSION, "view": "B"})]

