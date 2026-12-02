"""精彩回放: selection, capture stream parsing, the dashboard's /media route (Range) and metadata check.
No game and no real dashboard data: everything runs on temp dirs."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

DASH = Path(__file__).resolve().parents[1] / "tools" / "dashboard"
sys.path.insert(0, str(DASH))

import data as D  # noqa: E402
import highlight as H  # noqa: E402
import server as SV  # noqa: E402

from ballrain import capture  # noqa: E402


def test_parse_range():
    assert SV.parse_range(None, 100) is None
    assert SV.parse_range("bytes=0-", 100) == (0, 99)
    assert SV.parse_range("bytes=0-1", 100) == (0, 1)
    assert SV.parse_range("bytes=90-200", 100) == (90, 99)
    assert SV.parse_range("bytes=-10", 100) == (90, 99)
    assert SV.parse_range("bytes=-500", 100) == (0, 99)
    assert SV.parse_range("bytes=100-", 100) == "bad"  # valid but unsatisfiable: 416
    assert SV.parse_range("bytes=-0", 100) == "bad"
    # RFC 9110: an invalid spec, an unknown unit or a multi-range is ignored (whole file)
    assert SV.parse_range("bytes=5-2", 100) is None
    assert SV.parse_range("bytes=0-1,5-6", 100) is None
    assert SV.parse_range("items=0-1", 100) is None
    assert SV.parse_range("bytes=-", 100) is None
    assert SV.parse_range("bytes=abc", 100) is None
    assert SV.parse_range("bytes=" + "9" * 5000 + "-", 100) is None  # no int() of thousands of digits
    assert SV.parse_range("bytes=-" + "9" * 5000, 100) is None


@pytest.fixture
def media_server(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "MEDIA", tmp_path)
    body = bytes(range(256)) * 40
    (tmp_path / "highlight.mp4").write_bytes(body)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SV.make_handler(dash=None))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_address[1], body, tmp_path
    srv.shutdown()
    srv.server_close()


def _get(port, path, headers=None, method="GET"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def test_media_range(media_server):
    port, body, d = media_server
    st, h, b = _get(port, "/media/highlight.mp4")
    assert st == 200 and b == body and h["Accept-Ranges"] == "bytes" and h["Content-Type"] == "video/mp4"
    st, h, b = _get(port, "/media/highlight.mp4?v=3", {"Range": "bytes=0-1"})
    assert st == 206 and b == body[:2] and h["Content-Range"] == f"bytes 0-1/{len(body)}"
    assert "max-age" in h["Cache-Control"]
    st, h, b = _get(port, "/media/highlight.mp4", {"Range": "bytes=100-"})
    assert st == 206 and b == body[100:]
    st, h, b = _get(port, "/media/highlight.mp4", {"Range": f"bytes={len(body)}-"})
    assert st == 416 and h["Content-Range"] == f"bytes */{len(body)}"
    st, h, b = _get(port, "/media/highlight.mp4", method="HEAD")
    assert st == 200 and b == b"" and int(h["Content-Length"]) == len(body)
    # whitelist only: other names, traversal and the json are not served here
    for p in ("/media/highlight.json", "/media/../highlight.mp4", "/media/other.mp4", "/media/highlight-overlay.mp4"):
        assert _get(port, p)[0] == 404
    # the file can be replaced while the server has it cached (no open handle), and the new bytes are served
    new = b"x" * 1000
    tmp = d / "new.tmp"
    tmp.write_bytes(new)
    import os
    os.replace(tmp, d / "highlight.mp4")
    st, h, b = _get(port, "/media/highlight.mp4")
    assert st == 200 and b == new


def test_highlight_public(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "MEDIA", tmp_path)
    assert SV.highlight_public() is None
    meta = {"run": "r6", "update": 25375, "episode_at": "2026-11-17 00:50", "recorded_at": "2026-11-17 01:02",
            "tz": "UTC+8", "sr_ms": 104886, "k": 4703, "tas_ms": 74446, "backend": "无头 x87-soft", "matched": True,
            "duration_s": 112.3, "v": 1, "_id": "abcd", "extra": "D:\\secret", "files": {"highlight.mp4": 1}}
    (tmp_path / "highlight.json").write_text(json.dumps(meta), encoding="utf-8")
    assert SV.highlight_public() is None  # no video yet
    (tmp_path / "highlight.mp4").write_bytes(b"0")
    p = SV.highlight_public()
    assert p["sr_ms"] == 104886 and p["k"] == 4703 and p["matched"] is True and p["overlay"] is None
    assert "_id" not in p and "extra" not in p
    (tmp_path / "highlight-overlay.mp4").write_bytes(b"0")
    assert SV.highlight_public()["overlay"] is None  # a leftover overlay file is not this recording's
    meta["files"] = {"highlight.mp4": 1, "highlight-overlay.mp4": 1}  # first-version json: fixed names
    (tmp_path / "highlight.json").write_text(json.dumps(meta), encoding="utf-8")
    p = SV.highlight_public()
    assert p["video"] == "highlight.mp4" and p["overlay"] == "highlight-overlay.mp4"
    # versioned set: names come from the json, must match the pattern and exist
    for n in ("highlight-1794893327.mp4", "highlight-overlay-1794893327.mp4"):
        (tmp_path / n).write_bytes(b"0")
    meta.update(video="highlight-1794893327.mp4", overlay="highlight-overlay-1794893327.mp4")
    (tmp_path / "highlight.json").write_text(json.dumps(meta), encoding="utf-8")
    p = SV.highlight_public()
    assert p["video"] == "highlight-1794893327.mp4" and p["overlay"] == "highlight-overlay-1794893327.mp4"
    meta.update(video="../secret.mp4")
    (tmp_path / "highlight.json").write_text(json.dumps(meta), encoding="utf-8")
    assert SV.highlight_public() is None
    meta.update(video="highlight-1794893327.mp4")
    meta["backend"] = "train-03"  # a copy name never reaches the page
    (tmp_path / "highlight.json").write_text(json.dumps(meta), encoding="utf-8")
    assert SV.highlight_public() is None


def _runs_csv(path: Path, rows):
    cols = ["update", "t", "copy", "run_id", "end_reason", "sr_ms", "start_frame", "frames", "lives", "deaths",
            "framelog_match", "handover_mismatches", "invalid", "dir"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(str(r.get(c, "")) for c in cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _row(i, t, k, sr, end="LevelFinish", deaths=0, copy="hl-01", invalid=""):
    rid = f"L01-sr-{copy}-20261117-1200{i:02d}-1-{i}"
    return {"update": 100 + i, "t": t, "copy": copy, "run_id": rid, "end_reason": end, "sr_ms": sr if end ==
            "LevelFinish" else "", "start_frame": k, "frames": 20000, "lives": 1, "deaths": deaths,
            "framelog_match": True, "handover_mismatches": 0, "invalid": invalid,
            "dir": f"/Users/x/ballrain/repo/runtime/m2-train/r9/episodes/{copy}/{rid}"}


def test_candidates(tmp_path):
    rows = [
        _row(0, 100.0, 4500, 90000),            # outside the hour (t < 5000 - 3600)
        _row(1, 4000.0, 4800, 106000),          # first bin, slower
        _row(2, 4100.0, 4700, 104000),          # first bin, fastest
        _row(3, 4200.0, 4600, 0, end="GameOver"),  # sets the bin, did not finish
        _row(4, 4300.0, 19000, 77000),          # faster but late takeover: after the first bin
        _row(5, 4400.0, 4900, 99000, deaths=1),  # died: excluded
        _row(6, 4500.0, 4950, 98000, invalid="camera_off_quarter"),  # invalid: excluded
        _row(7, 5000.0, 8000, 95000),
    ]
    _runs_csv(tmp_path / "runs.csv", rows)
    run = D.Run("r9", tmp_path, True)
    got, summ = H.candidates(run)
    # the bin comes from the clean finishes; after it, earlier takeovers first (bin), then SR
    assert [int(r["start_frame"]) for r in got] == [4700, 4800, 8000, 19000]
    assert [int(r["update"]) for r in got] == [102, 101, 107, 104]
    assert summ["bin"] == [4000, 6000] and summ["in_bin"] == 2 and summ["finished_no_death"] == 4
    assert got[0]["in_first_bin"] and not got[2]["in_first_bin"]
    # a GameOver with an earlier start does not move the bin away from the finishes
    _runs_csv(tmp_path / "runs.csv", rows + [_row(8, 4800.0, 900, 0, end="GameOver")])
    got, summ = H.candidates(run)
    assert summ["bin"] == [4000, 6000] and [int(r["update"]) for r in got][:2] == [102, 101]


def test_remote_dir_check():
    good = "/Users/x/ballrain/repo/runtime/m2-train/r6/episodes/hl-05/L01-sr-hl-05-20261117-125007-39001-431"
    assert H.REMOTE_DIR_RE.match(good)
    for bad in (good + "; rm -rf ~", good.replace("/hl-05/", "/../"), "relative/" + good, good + "'"):
        assert not H.REMOTE_DIR_RE.match(bad) or ".." in bad


def test_capture_frame_bgr0():
    w, h, pitch = 3, 2, 16  # padded rows
    px = bytearray(h * pitch)
    for y in range(h):
        for x in range(w):
            px[y * pitch + 4 * x: y * pitch + 4 * x + 4] = bytes([x, y, 7, 0])
    f = capture.Frame(5, 2, w, h, pitch, 32, (0xFF0000, 0xFF00, 0xFF), 33.3, bytes(px))
    a = f.bgr0()
    assert a.shape == (2, 3, 4) and a[1, 2, 0] == 2 and a[1, 2, 1] == 1 and a[0, 0, 2] == 7
    with pytest.raises(ValueError):
        capture.Frame(5, 1, w, h, pitch, 16, (0xF800, 0x7E0, 0x1F), 0.0, bytes(px)).bgr0()
    assert capture.HEADER.size == 48


def test_publish_swaps_complete_sets(tmp_path):
    media, work = tmp_path / "media", tmp_path / "work"
    work.mkdir()
    sets = []
    for v in (1794890001, 1794890002, 1794890003):
        a, b = work / f"a{v}.mp4", work / f"b{v}.mp4"
        a.write_bytes(b"plain")
        b.write_bytes(b"overlay")
        sets.append(H.publish(media, {"run": "r6", "v": v}, a, b))
    j = json.loads((media / "highlight.json").read_text(encoding="utf-8"))
    assert j["video"] == "highlight-1794890003.mp4" and j["overlay"] == "highlight-overlay-1794890003.mp4"
    names = sorted(p.name for p in media.iterdir())
    # the current set and the one before (viewers still playing it) stay; older sets are removed
    assert names == ["highlight-1794890002.mp4", "highlight-1794890003.mp4", "highlight-overlay-1794890002.mp4",
                     "highlight-overlay-1794890003.mp4", "highlight.json"]


def test_media_cache_evicts(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "MEDIA", tmp_path)
    c = SV.MediaCache()
    names = [f"highlight-{1794890000 + i}.mp4" for i in range(6)]
    for n in names:
        (tmp_path / n).write_bytes(n.encode())
        assert c.get(n) == n.encode()
    assert len(c.files) == SV.MEDIA_CACHE_N and names[-1] in c.files and names[0] not in c.files
    (tmp_path / names[-1]).unlink()
    assert c.get(names[-1]) is None and names[-1] not in c.files  # a deleted file leaves the cache
    (tmp_path / names[-2]).unlink()
    (tmp_path / "highlight-1794899999.mp4").write_bytes(b"new")
    c.get("highlight-1794899999.mp4")
    assert names[-2] not in c.files  # pruned on insert


def test_legacy_names_retired(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "MEDIA", tmp_path)
    for n in ("highlight.mp4", "highlight-overlay.mp4", "highlight-1794893327.mp4"):
        (tmp_path / n).write_bytes(b"0")
    (tmp_path / "highlight.json").write_text(json.dumps({"files": {"highlight.mp4": 1}}), encoding="utf-8")
    assert SV.media_allowed("highlight.mp4")  # a first-version json still uses them
    (tmp_path / "highlight.json").write_text(json.dumps({"video": "highlight-1794893327.mp4"}), encoding="utf-8")
    assert not SV.media_allowed("highlight.mp4") and not SV.media_allowed("highlight-overlay.mp4")
    assert SV.MediaCache().get("highlight.mp4") is None
    assert SV.media_allowed("highlight-1794893327.mp4")


def test_media_versioned_route(media_server):
    port, body, d = media_server
    (d / "highlight-overlay-1794893327.mp4").write_bytes(b"ov")
    assert _get(port, "/media/highlight-overlay-1794893327.mp4")[2] == b"ov"
    assert _get(port, "/media/highlight-overlay-12.mp4")[0] == 404


def test_capture_complete(tmp_path):
    fps = H.FPS
    rows, vf = [], 0
    for g in range(1, 1201, 2):  # 7.5 ms frames
        ms = g * 7.5
        due = int(ms * fps / 1000.0) + 1 - vf
        if due > 0:
            rows.append([vf, due, g, ms])
            vf += due
    cap = {"ffmpeg_exit": 0, "server_error": None, "launches": 1, "rows": rows, "video_frames": vf, "size": [1024, 768]}
    (tmp_path / "capture.json").write_text(json.dumps(cap), encoding="utf-8")
    res = {"levelfinish_frame": 1000, "post_frames": 190}
    assert H.capture_complete(tmp_path, res) == (True, "")
    assert not H.capture_complete(tmp_path, {"levelfinish_frame": 1100, "post_frames": 190})[0]  # stops too early
    for bad in ({"launches": 2}, {"ffmpeg_exit": 1}, {"server_error": "x"}, {"video_frames": vf + 5}, {"size": [1280, 720]},
                {"rows": rows[3:]}):
        (tmp_path / "capture.json").write_text(json.dumps(dict(cap, **bad)), encoding="utf-8")
        assert not H.capture_complete(tmp_path, res)[0], bad


@pytest.mark.skipif(sys.platform != "win32", reason="named pipes")
def test_capture_server_drops_the_pipe_when_the_sink_fails():
    """A failing sink must not leave the game blocked on a full pipe: the server disconnects it."""
    import struct

    def sink(f):
        raise ValueError("sink broke")
    srv = capture.CaptureServer(sink, buf=1 << 16)
    w, h = 64, 32
    rec = struct.pack("<4s9Id", b"BRVF", 1, 1, w, h, w * 4, 32, 0xFF0000, 0xFF00, 0xFF, 7.5) + bytes(w * h * 4)
    failed = False
    with open(srv.path, "wb", buffering=0) as fh:
        fh.write(rec)
        assert srv.join(10) and "sink broke" in (srv.error or "")
        try:
            for _ in range(200):  # far more than the pipe buffer: without the disconnect this would block
                fh.write(rec)
        except OSError:
            failed = True
    srv.close()
    assert failed


def test_sr_per_frame():
    import overlay
    from ballrain import tas
    from ballrain.protocol import Ev
    fr = tas.make_frames([10.0] * 6, [0] * 6)
    # StartLevel during frame 0, CounterActive during frame 1, CounterInactive during frame 7 (a tail frame)
    ev = [(1, Ev.StartLevel), (2, Ev.CounterActive), (8, Ev.CounterInactive)]
    sr = overlay.sr_per_frame(fr, 5.0, ev, 12)
    assert sr.tolist()[:8] == [0, 10, 20, 30, 40, 50, 55, 55]


@pytest.mark.skipif(not Path(r"C:\Windows\Fonts\msyh.ttc").is_file(), reason="needs the Microsoft YaHei font")
def test_panel_draws():
    import overlay
    from ballrain import tas
    n, k = 40, 10
    keys = [0] * k + [tas.KEY_UP, tas.KEY_UP | tas.KEY_RIGHT] * ((n - k) // 2)
    fr = tas.make_frames([7.5] * n, keys)
    cam = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
    disp = {"sr": 100.0, "sector": 1, "cps": 0, "ball": 0, "valid": True, "speed": 3.2, "fan": [8.0, 1.0] * 4,
            "heights": [0.0] * 49, "hit": [1] * 49, "yaw": 0.3, "cam": cam}
    tas_rec = [dict(disp, f=f) for f in range(0, k, 2)]
    steps = [dict(disp, f=f, a=6, probs=[1 / 9] * 9, v=1.5, r=-0.01, terms={"time": -0.015, "progress": 0.005},
                  ret=-0.1, step=i + 1) for i, f in enumerate(range(k, n, 2))]
    # the model-input column: a few decoded blocks plus one it only shows as a strip
    lay = [["speed", 1], ["vel_cam", 3], ["vel_path", 3], ["waypoints", 9], ["far_waypoints", 9], ["bodies", 14],
           ["contacts", 32], ["contact_agg", 5], ["pressure", 14], ["pressure_agg", 5], ["rails_lr", 12],
           ["pickups", 12], ["lives", 1], ["points", 1], ["depth_margin", 1], ["reach", 59], ["unknown_block", 3]]
    rng = np.random.default_rng(0)
    for r in steps:
        r["x"] = rng.uniform(-1, 1, sum(kk for _, kk in lay)).round(4).tolist()
    panel = {"k": k, "agent_start": k, "tas": tas_rec, "steps": steps, "sr": list(np.arange(n + 10) * 7.5),
             "layout": lay, "layout_tas": [], "feat": {"camera": "world", "pos_scale": 50.0, "vel_scale": 20.0}}
    pn = overlay.Panel(panel, fr, {"run": "r6", "update": 1})
    for g in (0, 5, k, k + 1, n, n + 5):
        im = pn.draw(g)
        assert im.size == (overlay.PANEL_W, overlay.H)
        assert overlay.GAME_W + im.size[0] == overlay.W


def test_support_vectors_orientation_and_modes():
    """Verify Top-Down X-Z orientation (+x right, +z up, never inverted Z), route cross-section
    projection, dual-rail V-support, airborne vs impact-zero state, and non-pressure fallback."""
    import math
    import overlay
    from ballrain import tas

    fr = tas.make_frames([7.5] * 10, [0] * 10)
    panel = {"k": 0, "agent_start": 0, "tas": [], "steps": [], "sr": [0.0] * 10,
             "layout": [], "layout_tas": [], "feat": {"camera": "world"}}
    pn = overlay.Panel(panel, fr, {"run": "r6", "update": 1})

    # 1. At yaw=0, +x maps to sx>0 (right) and +z maps to sz>0 (up; never inverted)
    B_xz = {
        "pressure": np.array([
            1.0, 0.6, 0.8, 0.0, 0.6, 0.8, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ]),
        "pressure_agg": np.array([0.6, 0.48, 0.0, 0.36, 0.25]),
        "path_tangent_cam": np.array([0.0, 1.0]),  # route forward = +z -> route right = +x
    }
    sv = pn._support_vectors({"yaw": 0.0}, B_xz)
    assert sv["source"] == "pressure" and len(sv["items"]) == 1
    sx, sy, sz, lat = sv["items"][0]["vec"]
    assert math.isclose(sx, 0.48, abs_tol=1e-6) and sx > 0  # +x right
    assert math.isclose(sz, 0.36, abs_tol=1e-6) and sz > 0  # +z up
    assert math.isclose(lat, 0.48, abs_tol=1e-6)
    assert math.isclose(sv["resultant"]["tilt"], 90.0, abs_tol=1e-4)

    # 2. At yaw=+90deg (camera facing world +x, right is world -z): world (+1, 0, 0) -> sz=+1 (up)
    sv90 = pn._support_vectors({"yaw": math.pi / 2}, {
        "pressure": np.array([1.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "pressure_agg": np.array([0.5, 0.5, 0.0, 0.0, 0.25]),
    })
    sx90, _, sz90, _ = sv90["items"][0]["vec"]
    assert abs(sx90) < 1e-6 and math.isclose(sz90, 0.5, abs_tol=1e-6)

    # 3. Dual rail symmetric V-support: two tilted rails (+/-lat, +y), upright resultant
    B_rail = {
        "pressure": np.array([
            1.0, 0.6, -0.8, 0.6, 0.0, -0.8, 1.0,
            1.0, 0.6,  0.8, 0.6, 0.0,  0.8, 1.0,
        ]),
        "pressure_agg": np.array([0.75, 0.0, 0.65, 0.0, 0.5]),
        "path_tangent_cam": np.array([0.0, 1.0]),
    }
    sv_r = pn._support_vectors({"yaw": 0.0}, B_rail)
    assert len(sv_r["items"]) == 2 and all(it["rail"] for it in sv_r["items"])
    assert sv_r["items"][0]["vec"][3] < 0 and sv_r["items"][1]["vec"][3] > 0  # left & right push
    assert math.isclose(sv_r["resultant"]["tilt"], 0.0, abs_tol=1e-4)

    # 4. Airborne (no pressure, no geometric touch) vs transient impact (no pressure, geom touch)
    B_air = {"pressure": np.zeros(14), "pressure_agg": np.zeros(5), "contact_agg": np.zeros(5)}
    sv_air = pn._support_vectors({"yaw": 0.0}, B_air)
    assert sv_air["resultant"] is None and not sv_air["items"] and not sv_air["geom_touch"]

    B_imp = {"pressure": np.zeros(14), "pressure_agg": np.zeros(5),
             "contact_agg": np.array([0.0, 1.0, 0.0, 0.25, 0.0])}
    sv_imp = pn._support_vectors({"yaw": 0.0}, B_imp)
    assert sv_imp["resultant"] is None and sv_imp["geom_touch"]

    # 5. Non-pressure fallback (contacts block only): ignores non-touching (<0.95), uses touching (>=0.95)
    c_arr = np.zeros((4, 8))
    c_arr[1] = [1.0, 0.99, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # touching floor
    c_arr[0] = [1.0, 0.70, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0]  # far rail (not touching)
    sv_fb = pn._support_vectors({"yaw": 0.0}, {"contacts": c_arr.ravel(),
                                               "contact_agg": np.array([0.0, 1.0, 0.0, 0.25, 0.0])})
    assert sv_fb["source"] == "contacts" and len(sv_fb["items"]) == 1
    assert sv_fb["resultant"] is not None and math.isclose(sv_fb["resultant"]["tilt"], 0.0, abs_tol=1e-4)


def test_support_anti_flicker_and_safety():
    """Verify (a) within-frame tick window aggregation, (b) 1-3 frame contact-gated hold while
    geom_contact=1, (c) zero-lag clear when geom_contact=0, (d) downward arrow clamping, and
    (e) NaN/Inf/degenerate normal safety."""
    import math
    import overlay
    from ballrain import tas

    lay = [["geom_contact", 1], ["path_tangent_cam", 2], ["pressure", 14], ["pressure_agg", 5], ["contact_agg", 5]]

    def mk_x(gc: float, p: float, n=(0.0, 1.0, 0.0), yaw_t=(0.0, 1.0)):
        nx, ny, nz = n
        pr = [1.0, p, nx, ny, nz, nx, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if p > 0 else [0.0] * 14
        pa = [p, nx * p, ny * p, nz * p, 0.25] if p > 0 else [0.0] * 5
        ca = [nx, ny, nz, 0.25 if gc > 0.5 else 0.0, 0.0] if gc > 0.5 else [0.0] * 5
        return [gc, yaw_t[0], yaw_t[1]] + pr + pa + ca

    def mk_step(f: int, x, yaw: float = 0.0):
        return {"f": f, "sr": f * 7.5, "sector": 1, "cps": 0, "ball": 0, "valid": True, "speed": 10.0,
                "fan": [8.0] * 8, "heights": [0.0] * 49, "hit": [1] * 49, "yaw": yaw,
                "cam": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], "x": x, "a": 0,
                "probs": [1 / 9] * 9, "v": 1.0, "r": 0.0, "terms": {}, "ret": 0.0, "step": f // 2 + 1}

    # Build a synthetic sequence (action_repeat=2, ~4 ticks per 60 fps video frame):
    # f=0,2: steady floor (gc=1, p=0.5)
    # f=4: steady floor (p=0.5), f=6: 1-PSI blank seam at end of video frame g=7 (window [4..7] must bridge!)
    # f=8,10,12,14,16,18,20,22: 4 consecutive video frames (g=11,15,19,23) with gc=1, p=0 (hold lasts 3 frames, expires on 4th)
    # f=24,26: steady floor again (g=27) -> f=28: floor, f=30: AIRBORNE (gc=0, p=0) at g=31 (must drop to None with ZERO lag!)
    steps = [
        mk_step(0, mk_x(1.0, 0.50)),
        mk_step(2, mk_x(1.0, 0.50)),
        mk_step(4, mk_x(1.0, 0.55)),
        mk_step(6, mk_x(1.0, 0.00)),   # 1-PSI blank inside window (3..7]
        mk_step(8, mk_x(1.0, 0.00)),
        mk_step(10, mk_x(1.0, 0.00)),  # hold frame 1 (g=11)
        mk_step(12, mk_x(1.0, 0.00)),
        mk_step(14, mk_x(1.0, 0.00)),  # hold frame 2 (g=15)
        mk_step(16, mk_x(1.0, 0.00)),
        mk_step(18, mk_x(1.0, 0.00)),  # hold frame 3 (g=19)
        mk_step(20, mk_x(1.0, 0.00)),
        mk_step(22, mk_x(1.0, 0.00)),  # hold expired (g=23 -> None, geom_touch=True)
        mk_step(24, mk_x(1.0, 0.48)),
        mk_step(26, mk_x(1.0, 0.48)),  # live again (g=27)
        mk_step(28, mk_x(1.0, 0.48)),
        mk_step(30, mk_x(0.0, 0.00)),  # airborne at g=31 -> ZERO lag clear!
    ]
    fr = tas.make_frames([7.5] * 40, [0] * 40)
    panel = {"k": 0, "agent_start": 0, "tas": [], "steps": steps, "sr": list(np.arange(45) * 7.5),
             "layout": lay, "layout_tas": [], "feat": {"camera": "world"}}
    pn = overlay.Panel(panel, fr, {"run": "r10", "update": 1, "level": 1})

    def step_resolve(g, g_prev):
        kind, rec = pn.state_at(g)
        B = pn._blocks(kind, rec)
        return pn._resolve_support(kind, rec, B, g, g_prev)

    sv, _ = step_resolve(3, None)
    assert sv["resultant"] is not None and math.isclose(sv["resultant"]["mag"], 0.50, abs_tol=1e-6) and not sv["held"]

    # (a) Window bridges 1-PSI blank at f=6 using f=4 (p=0.55) without consuming hold
    sv, B_c = step_resolve(7, 3)
    assert sv["resultant"] is not None and math.isclose(sv["resultant"]["mag"], 0.55, abs_tol=1e-6) and not sv["held"]
    assert math.isclose(float(B_c["pressure_agg"][0]), 0.55, abs_tol=1e-6)

    # (b) 1-3 video frames of gc=1 & p=0 stay rock-solid via contact-gated hold
    for g_prev, g in ((7, 11), (11, 15), (15, 19)):
        sv, _ = step_resolve(g, g_prev)
        assert sv["resultant"] is not None and math.isclose(sv["resultant"]["mag"], 0.55, abs_tol=1e-6) and sv["held"]

    # 4th consecutive blank frame (> SUPPORT_HOLD_FRAMES) expires cleanly -> "接触" status
    sv, _ = step_resolve(23, 19)
    assert sv["resultant"] is None and sv["geom_touch"] and not sv["held"]
    assert overlay.Panel._support_status(sv) == ("接触", overlay.AMBER)

    # Live again at g=27 ("着地"), then IMMEDIATELY airborne at g=31 ("悬空", ZERO lag!)
    sv, _ = step_resolve(27, 23)
    assert sv["resultant"] is not None and math.isclose(sv["resultant"]["mag"], 0.48, abs_tol=1e-6)
    assert overlay.Panel._support_status(sv) == ("着地", overlay.GOOD)
    sv, _ = step_resolve(31, 27)
    assert sv["resultant"] is None and not sv["geom_touch"] and not sv["held"]
    assert overlay.Panel._support_status(sv) == ("悬空", overlay.MUTED)
    assert overlay.Panel._support_status({"source": "pressure", "resultant": {"mag": 0.5},
                                          "items": [{"rail": True}], "geom_touch": True}) == ("轨道", overlay.RAIL_COL)
    assert overlay.Panel._support_status({"source": None, "resultant": None, "items": []}) == ("—", overlay.MUTED)

    # (c) Downward cross-section arrow clamping preserves direction and stays strictly inside plot box
    box = (120.0, 563.0, 212.0, 655.0)
    cx, cy = 166.0, 628.0
    ex, ey = overlay.Panel._clip_ray(cx, cy, cx + 10.0, cy + 41.0, box)
    assert box[0] <= ex <= box[2] and box[1] <= ey <= box[3]
    assert math.isclose(ey, box[3], abs_tol=1e-6)
    assert math.isclose((ex - cx) / (ey - cy), 10.0 / 41.0, abs_tol=1e-6)

    # (d) NaN / Inf / degenerate zero normals never crash and produce no bogus vectors
    B_bad = {
        "geom_contact": np.array([1.0]),
        "path_tangent_cam": np.array([float("nan"), float("inf")]),
        "pressure": np.array([
            1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0,          # degenerate zero normal
            1.0, 0.7, float("nan"), 1.0, 0.0, 0.0, 1.0,  # NaN normal
        ]),
        "pressure_agg": np.array([0.8, float("inf"), 0.5, 0.0, 0.5]),
    }
    sv_bad = pn._support_vectors({"yaw": float("nan")}, B_bad)
    assert sv_bad["items"] == [] and sv_bad["resultant"] is None

    # Full draw check with ceiling downward force & NaN obs
    if Path(r"C:\Windows\Fonts\msyh.ttc").is_file():
        steps_edge = [
            mk_step(0, mk_x(1.0, 0.95, n=(0.0, -1.0, 0.0))),  # full downward ceiling force
            mk_step(2, [1.0, float("nan"), 0.0] + [1.0, 0.8, float("nan"), 0.0, 0.0, 0.0, 0.0] + [0.0] * 7
                    + [0.8, float("nan"), 0.0, 0.0, 0.25] + [0.0] * 5),
        ]
        pn2 = overlay.Panel(dict(panel, steps=steps_edge), fr, {"run": "r10", "update": 1, "level": 1})
        assert pn2.draw(1).size == (overlay.PANEL_W, overlay.H)
        assert pn2.draw(3, g_prev=1).size == (overlay.PANEL_W, overlay.H)


def test_align_audio_wav_trim_pad_and_drift(tmp_path):
    """Verify QPC offset trimming/prepending, drift resampling, and exact target duration padding/fade."""
    import math
    import wave

    sr = 48000
    # Build a 2.0s raw WAV: first 0.5s silence, then 1.0s 440 Hz tone, then 0.5s silence
    n_tot = 2 * sr
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (np.sin(2 * math.pi * 440.0 * t) * 16000.0).astype(np.int16)
    pcm = np.zeros((n_tot, 2), np.int16)
    pcm[sr // 2:sr // 2 + sr, 0] = tone
    pcm[sr // 2:sr // 2 + sr, 1] = tone
    raw_wav = tmp_path / "raw.wav"
    with wave.open(str(raw_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())

    # Positive offset (+0.5s): aligns tone directly to t=0, trims/pads to exact 1.2s
    qpc_freq = 10_000_000
    cap_meta = {"qpc_freq": qpc_freq, "qpc_start": 1_000_000, "qpc_first_sample": 1_000_000}
    sync_meta = {"qpc_freq": qpc_freq, "qpc_start": 1_000_000 + int(0.5 * qpc_freq), "game_ms": 1000.0, "wall_ms": 1000.0}
    out1 = tmp_path / "aligned1.wav"
    info = capture.align_audio_wav(raw_wav, cap_meta, sync_meta, target_dur_s=1.2, out_wav=out1)
    assert info["frames"] == int(round(1.2 * sr)) and info["peak"] > 0.45 and abs(info["offset_s"] - 0.5) < 1e-4
    with wave.open(str(out1), "rb") as w:
        got = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)
    assert abs(int(got[20, 0])) > 1000  # tone starts immediately at t=0
    assert abs(int(got[-1, 0])) == 0    # padded tail is silent

    # Negative offset (-0.1s) + slight drift (1.005) + trim with click-free fade-out
    sync_meta2 = {"qpc_freq": qpc_freq, "qpc_start": 1_000_000 - int(0.1 * qpc_freq), "game_ms": 1000.0, "wall_ms": 1005.0}
    out2 = tmp_path / "aligned2.wav"
    info2 = capture.align_audio_wav(raw_wav, cap_meta, sync_meta2, target_dur_s=1.0, out_wav=out2)
    assert info2["frames"] == sr and abs(info2["drift_ratio"] - 1.005) < 1e-5
    with wave.open(str(out2), "rb") as w:
        got2 = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)
    assert np.all(got2[:int(0.55 * sr)] == 0)  # 0.1s prepended + 0.5s leading silence
    assert abs(int(got2[-1, 0])) == 0          # 5 ms fade-out avoids end click

    # Impulse-position verification under offset (+0.2s) + drift resampling (1.02)
    imp = np.zeros((2 * sr, 2), np.int16)
    imp_idx = int(round(0.8 * sr))
    imp[imp_idx, :] = 28000
    imp_wav = tmp_path / "imp.wav"
    with wave.open(str(imp_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(imp.tobytes())
    sync_imp = {"qpc_freq": qpc_freq, "qpc_start": 1_000_000 + int(0.2 * qpc_freq), "game_ms": 1000.0, "wall_ms": 1020.0}
    out_imp = tmp_path / "aligned_imp.wav"
    capture.align_audio_wav(imp_wav, cap_meta, sync_imp, target_dur_s=1.0, out_wav=out_imp)
    with wave.open(str(out_imp), "rb") as w:
        got_imp = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)
    peak_pos = int(np.argmax(np.abs(got_imp[:, 0])))
    expected_pos = int(round(((0.8 - 0.2) / 1.02) * sr))
    assert abs(peak_pos - expected_pos) <= 2

    # Empty WAV and non-positive target_dur_s must fail loudly
    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"")
    with pytest.raises(ValueError):
        capture.align_audio_wav(empty_wav, cap_meta, sync_meta, target_dur_s=1.0, out_wav=tmp_path / "e1.wav")
    with pytest.raises(ValueError):
        capture.align_audio_wav(raw_wav, cap_meta, sync_meta, target_dur_s=0.0, out_wav=tmp_path / "e2.wav")


def test_maxrate_for_audio_budget():
    assert capture._parse_bitrate_k("128k") == 128
    assert capture._parse_bitrate_k("192K") == 192
    assert capture._parse_bitrate_k("1M") == 1000
    for dur_s in (120.0, 600.0, 1200.0):
        mr = capture.maxrate_for(dur_s, limit_mb=59.0, audio_bitrate_k=128)
        vid_k = int(mr[:-1])
        total_mib = (vid_k + 128 + 16) * 1000.0 * dur_s / 8.0 / (1024.0 * 1024.0)
        assert total_mib < 60.0, f"dur={dur_s}s exceeded budget: {total_mib:.2f} MiB"
    with pytest.raises(ValueError, match="cannot fit"):
        capture.maxrate_for(2500.0, limit_mb=59.0, audio_bitrate_k=128)


def test_instances_managed_audio_env_isolation(tmp_path, monkeypatch):
    from ballrain import instances
    monkeypatch.setenv("BALLRAIN_PACE_REALTIME", "1")
    monkeypatch.setenv("BALLRAIN_AUDIO_SYNC", "leak.json")
    env = instances.full_env({})
    assert "BALLRAIN_PACE_REALTIME" not in env
    assert "BALLRAIN_AUDIO_SYNC" not in env
    txt = instances.launch_script_text(instances.GameCopy(tmp_path), {})
    assert 'set "BALLRAIN_PACE_REALTIME="' in txt
    assert 'set "BALLRAIN_AUDIO_SYNC="' in txt


def test_capture_audio_pass_cleans_player_on_popen_failure(tmp_path, monkeypatch):
    import subprocess
    from ballrain import instances, tas

    fake_exe = tmp_path / "proc_audio_cap.exe"
    fake_exe.write_bytes(b"")
    seen = {"env": None, "stopped": []}

    class DummyHandle:
        def __init__(self, pid, exe):
            self.pid = pid
            self.expected_exe = exe

    monkeypatch.setattr(instances, "get_copy", lambda name: instances.GameCopy(tmp_path))
    monkeypatch.setattr(instances, "preflight", lambda cp: None)

    def fake_launch(cp, env, **kw):
        seen["env"] = dict(env)
        return 42424

    monkeypatch.setattr(instances, "launch_nofocus", fake_launch)
    monkeypatch.setattr(instances, "ProcessHandle", DummyHandle)
    monkeypatch.setattr(instances, "stop_handle", lambda h, wait_s=10.0: seen["stopped"].append((h.pid, wait_s)))
    monkeypatch.setattr(capture, "_pin_process", lambda *a, **kw: None)

    def boom(*a, **kw):
        raise OSError("spawn failed")

    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.chdir(tmp_path)
    fr = tas.make_frames([7.5] * 10, [0] * 10)
    with pytest.raises(OSError, match="spawn failed"):
        capture.capture_audio_pass(fr, Path("rel_out"), audiocap_exe=fake_exe, log=lambda *a: None)
    assert seen["stopped"] and seen["stopped"][0][0] == 42424
    assert Path(seen["env"]["BALLRAIN_AUDIO_SYNC"]).is_absolute()
    assert Path(seen["env"]["BALLRAIN_FRAMES"]).is_absolute()

    # Also test fallback cleanup if ProcessHandle construction itself fails after launch (Windows-only ctypes handle)
    if sys.platform == "win32":
        term_pids = []
        monkeypatch.setattr(instances, "ProcessHandle",
                            lambda pid, exe: (_ for _ in ()).throw(instances.InstanceError("bad")))
        monkeypatch.setattr(instances, "process_path", lambda pid: str(instances.GameCopy(tmp_path).exe))
        monkeypatch.setattr(capture._k32, "OpenProcess", lambda *a: 12345)
        monkeypatch.setattr(capture._k32, "TerminateProcess", lambda h, code: (term_pids.append(h), 1)[1])
        monkeypatch.setattr(capture._k32, "WaitForSingleObject", lambda h, ms: 0)
        monkeypatch.setattr(capture._k32, "CloseHandle", lambda h: 1)
        instances._LAUNCHED[42424] = object()
        with pytest.raises(instances.InstanceError, match="bad"):
            capture.capture_audio_pass(fr, Path("rel_out2"), audiocap_exe=fake_exe, log=lambda *a: None)
        assert term_pids == [12345] and 42424 not in instances._LAUNCHED


@pytest.mark.skipif(not Path(r"C:\Windows\Fonts\msyh.ttc").is_file(), reason="needs the Microsoft YaHei font")
def test_overlay_render_with_audio_and_error_cleanup(tmp_path):
    import math
    import subprocess
    import wave
    import overlay
    from ballrain import tas

    ff = capture.ffmpeg_exe()
    work = tmp_path / "work"
    work.mkdir()
    fps = 30.0
    nvid = 10
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", f"color=c=navy:s=1024x768:r={int(fps)}:d={nvid / fps:.4f}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(work / "capture.mp4")], check=True)
    cap_j = {"fps": fps, "size": [1024, 768], "video_frames": nvid, "records": nvid,
             "rows": [[i, 1, i, round(i * 1000.0 / fps, 3)] for i in range(nvid)]}
    (work / "capture.json").write_text(json.dumps(cap_j), encoding="utf-8")

    fr = tas.make_frames([1000.0 / fps] * 20, [0] * 20)
    panel = {"k": 0, "agent_start": 0, "tas": [], "steps": [], "sr": [float(i) for i in range(25)],
             "layout": [], "layout_tas": [], "feat": {"camera": "world"}}
    sr = 48000
    n_s = int(round((nvid / fps) * sr))
    tone = (np.sin(2 * math.pi * 440.0 * np.arange(n_s) / sr) * 10000.0).astype(np.int16)
    wav_p = tmp_path / "audio.wav"
    with wave.open(str(wav_p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.column_stack([tone, tone]).tobytes())

    dst = tmp_path / "out_overlay.mp4"
    overlay.render_overlay(work, fr, panel, {"run": "r10", "update": 1}, dst, fps=fps,
                           audio_wav=wav_p, log=lambda *a: None)
    pr = subprocess.run([ff, "-hide_banner", "-i", str(dst)], capture_output=True, text=True)
    assert "Video: h264" in pr.stderr and "1920x1080" in pr.stderr and "Audio: aac" in pr.stderr

    # Calling render_overlay inside an active except block AND with a short WAV must pad audio (never truncate video)
    short_wav = tmp_path / "short.wav"
    with wave.open(str(short_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.column_stack([tone[: sr // 10], tone[: sr // 10]]).tobytes())
    dst_exc = tmp_path / "out_in_except.mp4"
    try:
        raise ValueError("caller exception")
    except ValueError:
        overlay.render_overlay(work, fr, panel, {"run": "r10", "update": 1}, dst_exc, fps=fps,
                               audio_wav=short_wav, log=lambda *a: None)
    dur_exc = capture.probe_duration(dst_exc)
    assert dur_exc is not None and dur_exc >= (nvid - 0.5) / fps

    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"not a wav")
    with pytest.raises(RuntimeError, match="overlay encode failed"):
        overlay.render_overlay(work, fr, panel, {"run": "r10", "update": 1}, tmp_path / "fail.mp4",
                               fps=fps, audio_wav=bad_wav, log=lambda *a: None)


def test_encode_final_and_mux_audio_streams(tmp_path):
    """Verify encode_final(..., audio_wav=...) and mux_audio produce valid H.264 + AAC stereo MP4s."""
    import math
    import subprocess
    import wave

    ff = capture.ffmpeg_exe()
    # 1s 48 kHz stereo sine WAV
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    tone = (np.sin(2 * math.pi * 440.0 * t) * 12000.0).astype(np.int16)
    wav_p = tmp_path / "tone.wav"
    with wave.open(str(wav_p), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.column_stack([tone, tone]).tobytes())

    # 1s tiny 64x48 raw video input
    src_mp4 = tmp_path / "src.mp4"
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "color=c=blue:s=64x48:r=30:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_mp4)],
                   check=True)

    dst_enc = tmp_path / "enc_audio.mp4"
    mr = capture.maxrate_for(200.0, limit_mb=57.0)
    assert int(mr[:-1]) < int(capture.maxrate_for(200.0, limit_mb=60.0)[:-1])
    capture.encode_final(src_mp4, dst_enc, fps=30.0, crf=26, maxrate=mr, audio_wav=wav_p)
    pr = subprocess.run([ff, "-hide_banner", "-i", str(dst_enc)], capture_output=True, text=True)
    assert "Video: h264" in pr.stderr and "Audio: aac" in pr.stderr and "48000 Hz" in pr.stderr

    dst_mux = tmp_path / "mux_audio.mp4"
    capture.mux_audio(src_mp4, wav_p, dst_mux)
    pr2 = subprocess.run([ff, "-hide_banner", "-i", str(dst_mux)], capture_output=True, text=True)
    assert "Video: h264" in pr2.stderr and "Audio: aac" in pr2.stderr and "48000 Hz" in pr2.stderr


def test_public_meta_is_public_safe():
    import report
    run = D.Run("r6", Path("."), True)
    row = {"update": 25375, "start_frame": 4703, "copy": "hl-05"}
    pub = H.public_meta(run, row, {"started_at": 1794890000.0}, {"sr_ms": 104886}, {"matched": True}, 112.0,
                        {"highlight.mp4": 123})
    assert not report.check(json.dumps(pub, ensure_ascii=False))
    assert pub["backend"] == "x87-soft headless" and pub["k"] == 4703
    assert np.isfinite(pub["duration_s"])
