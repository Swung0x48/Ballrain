"""Play service (ballrain.play.server): login under /v1/game (mock forum), the task list, completions by task (least
served life first, prefix integrity, 0.1.0 names), records (auth, completion ownership, zip checks), no /pool routes;
the keeper's retirement rules (tools/play/keeper.py, no engine)."""
import base64
import hashlib
import io
import json
import os
import sqlite3
import sys
import urllib.parse
import zipfile
import zlib

import pytest

from ballrain.instances import REPO_ROOT
from ballrain.play.server import PlayApp, load_play_config

sys.path.insert(0, str(REPO_ROOT / "tools" / "pool"))
sys.path.insert(0, str(REPO_ROOT / "tests"))
from mock_forum import MockForum  # noqa: E402
from test_pool_gateway import browser_get  # noqa: E402

PUBLIC = "http://127.0.0.1:9"


@pytest.fixture
def play(tmp_path):
    forum = MockForum("cid", "dev-secret", f"{PUBLIC}/v1/oauth").serve("127.0.0.1", 0)
    (tmp_path / "pool.toml").write_text(f'[forum]\nbase_url = "{forum.base_url}"\nclient_id = "cid"\n'
                                        f'client_secret = "dev-secret"\n[pool]\npublic_base_url = "{PUBLIC}"\n')
    data = tmp_path / "d"
    (tmp_path / "play.toml").write_text(f'[play]\npublic_base_url = "{PUBLIC}"\nforum_config = "{(tmp_path / "pool.toml").as_posix()}"\n'
                                        f'data_dir = "{data.as_posix()}"\n')
    lives = data / "lives" / "a"
    lives.mkdir(parents=True)
    idx = []
    for i in range(3):
        raw = (bytes([0, 0, 0x80, 0x40]) + bytes([i, 0, 0, 0])) * 100
        sha = hashlib.sha256(raw).hexdigest()
        (lives / f"{sha}.bin").write_bytes(raw)
        idx.append({"file": f"{sha}.bin", "sha256": sha, "frames": 100, "expect_pos": [1, 2, i]})
    (lives / "index.json").write_text(json.dumps(idx))
    (data / "tasks.json").write_text(json.dumps({"version": 2, "game_files": {"base.cmo": "0" * 64}, "tasks": [
        {"id": "a", "name": "测试任务", "goal": "HS", "where": "x", "lives": "lives/a"},
        {"id": "empty", "name": "空", "goal": "SR", "where": "y", "lives": "lives/none"}]}, ensure_ascii=False), encoding="utf-8")
    app = PlayApp(load_play_config(tmp_path / "play.toml"))
    app.login.rl.rules = {k: (1000.0, 1000) for k in ("login", "poll_addr", "poll", "public", "badauth", "api", "chunk")}
    yield app, forum
    forum.shutdown()


def call(app, method, target, body=b"", token=None, headers=None):
    h = dict(headers or {})
    if token:
        h["Authorization"] = f"Bearer {token}"
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    return app.handle(method, target, h, body, "127.0.0.1")


def login(app, forum) -> str:
    r = call(app, "POST", "/v1/oauth/login", {"protocol": 1, "type": "login_start", "client_version": "0.1.0"})
    ls = json.loads(r.body)
    assert ls["browser_url"].startswith(f"{PUBLIC}/v1/oauth/login?login=")
    page = call(app, "GET", ls["browser_url"][len(PUBLIC):])
    assert "Path=/v1/oauth/login" in dict(page.headers)["Set-Cookie"]
    href = page.body.decode().split('<a href="')[1].split('"')[0].replace("&amp;", "&")
    assert href.startswith("/v1/oauth/login?")
    ck = dict(page.headers)["Set-Cookie"].split(";")[0]
    r = call(app, "GET", href, headers={"Cookie": ck})
    assert r.status == 302
    h = dict(r.headers)
    assert "Path=/v1/oauth;" in h["Set-Cookie"]
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(h["Location"]).query)
    assert q["redirect_uri"] == [f"{PUBLIC}/v1/oauth"]
    st, back = browser_get(h["Location"] + "&mock_user=eligible")
    assert st == 302 and back.startswith(f"{PUBLIC}/v1/oauth?")
    cb = call(app, "GET", back[len(PUBLIC):], headers={"Cookie": h["Set-Cookie"].split(";")[0]})
    assert cb.status == 200
    # polled at /v1/game/login, the 0.1.x clients' path
    poll = call(app, "POST", "/v1/game/login", {"protocol": 1, "type": "login_poll", "login_id": ls["login_id"],
                                                "poll_secret": ls["poll_secret"]})
    st = json.loads(poll.body)
    assert st["status"] == "ok"
    return st["token"]


def zipped(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n, d in files.items():
            z.writestr(n, d)
    return b.getvalue()


def test_flow(play):
    app, forum = play
    assert call(app, "GET", "/v1/game/tasks").status == 401
    assert call(app, "GET", "/pool/login").status == 404
    tok = login(app, forum)
    r = call(app, "GET", "/v1/game/tasks", token=tok)
    assert r.status == 200, r.body.decode()
    m = json.loads(r.body)
    assert [s["id"] for s in m["tasks"]] == ["HS01"] and m["tasks"][0]["ready"] == 3 and m["game_files"]
    assert m["tasks"][0]["name"] == "HS01" and m["tasks"][0]["goal"] == "HS" and m["tasks"][0]["spots"] == 1
    assert m["guide_url"] == f"{PUBLIC}/rollingstart/guide" and m["notice"] == []
    # the 动态起步 API serves the same list (0.1.14+); /v1/game/tasks stays for released clients
    assert json.loads(call(app, "GET", "/v1/rollingstart/categories", token=tok).body)["tasks"] == m["tasks"]
    g = call(app, "GET", "/rollingstart/guide")  # public, the repo's guide unless runtime/play/guide.html exists
    gb = g.body.decode()
    assert g.status == 200 and "text/html" in g.ctype and "HS01" in gb and "__V__" not in gb
    assert "/rollingstart/static/style.css?v=" in gb and "接力" not in gb
    r = call(app, "GET", "/v1/game/guide")
    assert r.status == 301 and dict(r.headers)["Location"] == "/rollingstart/guide"
    (app.cfg.data_dir / "guide.html").write_text("<p>live guide</p>", encoding="utf-8")
    assert call(app, "GET", "/rollingstart/guide").body == b"<p>live guide</p>"
    me = json.loads(call(app, "PATCH", "/v1/rollingstart/me", {"leaderboard": False}, token=tok).body)
    assert me["leaderboard"] is False
    assert json.loads(call(app, "GET", "/v1/rollingstart/me", token=tok).body)["leaderboard"] is False
    assert call(app, "PATCH", "/v1/rollingstart/me", {"leaderboard": "no"}, token=tok).status == 400
    call(app, "PATCH", "/v1/rollingstart/me", {"leaderboard": True}, token=tok)
    assert json.loads(call(app, "GET", "/v1/game/stretches", token=tok).body)["stretches"] == m["tasks"]  # 0.1.0 name
    seen = []
    for i in range(6):  # least served first: each life once, then each twice
        body = {"type": "completion_request", ("task" if i % 2 else "stretch"): ("HS01" if i < 4 else "a")}  # a category or a task id
        r = call(app, "POST", "/v1/game/completions", body, token=tok)
        assert r.status == 200, r.body.decode()
        c = json.loads(r.body)
        raw = zlib.decompress(base64.b64decode(c["prefix_zb64"]))
        assert hashlib.sha256(raw).hexdigest() == c["prefix_sha256"] and c["prefix_frames"] == 100
        assert c["task"] == "HS01" and c["stretch"] == c["spot"] == "a" and c["goal"] == "HS" and c["speed"] == 1.0
        seen.append(c["expect_pos"][2])
    assert sorted(seen[:3]) == [0, 1, 2] and sorted(seen[3:]) == [0, 1, 2]
    assert sorted(r["served"] for r in app.store.q("SELECT served FROM life_served")) == [2, 2, 2]
    assert call(app, "POST", "/v1/game/completions", {"type": "completion_request", "task": "empty"}, token=tok).status == 400
    good = zipped({"round.npz": b"x", "round.json": b"{}", "round.tas": b"t"})
    h = {"X-Completion-Id": c["completion_id"]}
    assert call(app, "POST", "/v1/game/records", good, headers=h).status == 401
    r = call(app, "POST", "/v1/game/records", good, token=tok, headers=h)
    assert r.status == 200, r.body
    assert len(list((app.cfg.data_dir / "records").rglob("*.zip"))) == 1
    line = json.loads((app.cfg.data_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["task"] == "a" and line["goal"] == "HS" and line["files"] == ["round.npz", "round.json", "round.tas"]
    for bad in (b"not a zip", zipped({"../evil.npz": b"x"}), zipped({"a.exe": b"x"})):
        assert call(app, "POST", "/v1/game/records", bad, token=tok, headers=h).status == 400
    assert call(app, "POST", "/v1/game/records", good, token=tok, headers={"X-Completion-Id": "unknown-id-123"}).status == 400


def test_keeper_retires(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "tools" / "play"))
    import keeper
    monkeypatch.setattr(keeper, "DATA", tmp_path)
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "m-ckpt_1000.pt").write_bytes(b"old")
    new = ck / "m-ckpt_9000.pt"
    new.write_bytes(b"new")
    os.utime(new, (2e9, 2e9))  # the newest match is the current checkpoint
    d = tmp_path / "lives" / "t"
    d.mkdir(parents=True)
    lives = []
    for i, name in enumerate(["m-ckpt_1000.pt"] * 2 + ["m-ckpt_9000.pt"] * 3):
        (d / f"{i}.bin").write_bytes(b"x")
        lives.append({"file": f"{i}.bin", "sha256": f"{i:064x}", "kind": "policy", "ckpt": name})
    (d / "index.json").write_text(json.dumps(lives))
    con = sqlite3.connect(tmp_path / "state.sqlite3")
    con.execute("CREATE TABLE life_served (lives TEXT, sha256 TEXT, served INTEGER, last INTEGER)")
    con.execute("INSERT INTO life_served VALUES ('lives/t', ?, 3, 0)", (f"{4:064x}",))  # served out
    con.commit()
    con.close()
    task = {"id": "t", "lives": "lives/t", "generate": {"ckpt": str(ck / "m-ckpt_*.pt"), "handover_s": 1, "fresh": 2,
                                                        "max_served": 3}}
    assert keeper.tend(task, batch=1, grace=0.0) == 0  # 2 fresh lives of ckpt 9000 (2, 3): nothing to generate
    left = [x["file"] for x in json.loads((d / "index.json").read_text())]
    assert left == ["2.bin", "3.bin"]  # the served-out life 4 and ckpt 1000's 0, 1 (8000 updates behind) retired
    assert keeper.STATUS["t"] == {"fresh": 2, "target": 2, "lives": 2, "ckpt": "m-ckpt_9000.pt"}
    keeper.sweep(d, 0.0)
    assert sorted(p.name for p in (d / "retired").iterdir()) == ["0.bin", "1.bin", "4.bin"]


def test_board_routes(play):
    app, _ = play
    b = app.cfg.data_dir / "board"
    (b / "rounds").mkdir(parents=True)
    (b / "tas").mkdir()
    (b / "rounds" / "abcdefgh12.json").write_text('{"id": "abcdefgh12", "task": "a"}', encoding="utf-8")
    (b / "rounds" / "hidden0001.json").write_text('{"id": "hidden0001"}', encoding="utf-8")
    (b / "tas" / "abcdefgh12.tas").write_bytes(b"tas")
    (b / "index.json").write_text(json.dumps({
        "updated": "u", "tz": "UTC-4", "spots": {"a": {"name": "A", "category": "HS01"}},
        "tasks": [{"id": "HS01", "board": [{"id": "abcdefgh12", "task": "a", "forum_id": 7}]}],
        "players": [{"forum_id": 7, "username": "p", "nickname": "P"}],
        "history": [{"id": "abcdefgh12", "task": "a", "forum_id": 7}]}), encoding="utf-8")
    (b / "geom_l1.json").write_text('{"walk": []}', encoding="utf-8")
    (b / "buffer.json").write_text('{"categories": []}', encoding="utf-8")
    # pages: one page for every view, scripts under /rollingstart/static
    for path in ("/rollingstart", "/rollingstart/recent", "/rollingstart/players/7", "/rollingstart/rounds/abcdefgh12"):
        page = call(app, "GET", path)
        assert page.status == 200 and "script-src 'self'" in dict(page.headers)["Content-Security-Policy"], path
        assert b"/rollingstart/static/app.js?v=" in page.body and b"__V__" not in page.body
    assert call(app, "GET", "/rollingstart/static/app.js").status == 200
    assert call(app, "GET", "/rollingstart/nothing").status == 404
    # the API: plain JSON resources, no .json
    j_ = lambda path: json.loads(call(app, "GET", path).body)  # noqa: E731
    assert j_("/v1/rollingstart/buffer") == {"categories": []}
    lb = j_("/v1/rollingstart/leaderboard")
    assert lb["categories"][0]["id"] == "HS01" and lb["categories"][0]["board"][0]["category"] == "HS01"
    assert j_("/v1/rollingstart/players")["players"][0]["username"] == "p"
    assert [r["id"] for r in j_("/v1/rollingstart/rounds")["rounds"]] == ["abcdefgh12"]
    assert j_("/v1/rollingstart/rounds?player=7")["rounds"] and not j_("/v1/rollingstart/rounds?player=8")["rounds"]
    assert j_("/v1/rollingstart/rounds/abcdefgh12") == {"id": "abcdefgh12", "task": "a", "category": "HS01"}
    assert j_("/v1/rollingstart/levels/1/geometry") == {"walk": []}
    t = call(app, "GET", "/v1/rollingstart/rounds/abcdefgh12.tas")
    assert t.body == b"tas" and "attachment" in dict(t.headers)["Content-Disposition"]
    assert call(app, "GET", "/v1/rollingstart/rounds/hidden0001").status == 404  # not in the index (opted out)
    assert call(app, "GET", "/v1/rollingstart/rounds/..%2Fx").status == 404
    assert call(app, "POST", "/v1/rollingstart/leaderboard").status == 405
    assert call(app, "GET", "/v1/rollingstart/categories").status == 401  # the player's API needs the token
    # the old pages move
    r = call(app, "GET", "/leaderboard")
    assert r.status == 301 and dict(r.headers)["Location"] == "/rollingstart"


def test_downloads(play):
    app, _ = play
    d = app.cfg.data_dir / "downloads"
    d.mkdir()
    (d / "BallrainPlay-0.1.9-windows-x64.zip").write_bytes(b"old")
    (d / "BallrainPlay-0.1.10-windows-x64.zip").write_bytes(b"zip-bytes")
    (d / "BallrainPlay-0.1.10-windows-x64.7z").write_bytes(b"7z-bytes")
    (d / "notes.txt").write_text("x")
    g = call(app, "GET", "/rollingstart/guide").body.decode()
    assert "/v1/rollingstart/downloads/BallrainPlay-0.1.10-windows-x64.zip" in g and "BallrainPlay-0.1.10-windows-x64.7z" in g
    assert "0.1.9" not in g and "<!--DOWNLOADS-->" not in g
    assert hashlib.sha256(b"zip-bytes").hexdigest()[:16] in g
    r = call(app, "GET", "/v1/rollingstart/downloads/BallrainPlay-0.1.10-windows-x64.7z")
    assert r.status == 200 and r.body == b"7z-bytes" and "attachment" in dict(r.headers)["Content-Disposition"]
    assert call(app, "GET", "/v1/rollingstart/downloads/notes.txt").status == 404
    assert call(app, "GET", "/v1/rollingstart/downloads/..%2Fstate.sqlite3").status == 404
    assert call(app, "GET", "/v1/rollingstart/downloads/BallrainPlay-9.9.9-windows-x64.zip").status == 404
    old = call(app, "GET", "/v1/game/download/BallrainPlay-0.1.10-windows-x64.7z")  # 0.1.x guide links
    assert old.status == 301 and dict(old.headers)["Location"] == "/v1/rollingstart/downloads/BallrainPlay-0.1.10-windows-x64.7z"


def test_update_notice(play):
    app, forum = play
    tok = login(app, forum)
    d = app.cfg.data_dir / "downloads"
    d.mkdir()
    (d / "BallrainPlay-0.1.10-windows-x64.zip").write_bytes(b"z")
    old = json.loads(call(app, "GET", "/v1/game/tasks", token=tok, headers={"User-Agent": "BallrainPlay/0.1.6"}).body)
    assert old["latest_version"] == "0.1.10" and "有新版本 0.1.10（你在用 0.1.6）" in old["notice"][0]
    new = json.loads(call(app, "GET", "/v1/game/tasks", token=tok, headers={"User-Agent": "BallrainPlay/0.1.10"}).body)
    assert new["notice"] == []
    other = json.loads(call(app, "GET", "/v1/game/tasks", token=tok, headers={"User-Agent": "curl/8"}).body)
    assert other["notice"] == []


def test_pack_traj_round_trip():
    from ballrain.play.server import _pack_traj
    t = {"step_frames": 4, "frame0": 936, "f": [936, 940, 944, 952], "x": [54.1, 54.09, 53.98, -1.5],
         "y": [17.65, 17.6, 17.5, 17.4], "z": [-153.07, -153.08, -153.2, -150.0], "speed": [0.0, 0.96, 2.2, 3.41],
         "handover_index": 2}
    p = _pack_traj({"id": "r", "traj": t})["traj"]
    assert p["enc"] == "d100" and p["n"] == 4 and p["handover_index"] == 2

    def undelta(d, s):
        out, a = [], 0
        for v in d:
            a += v
            out.append(a / s)
        return out
    assert undelta(p["f"], 1) == t["f"]  # not uniform: sent
    for k in ("x", "y", "z", "speed"):
        assert undelta(p[k], 100) == pytest.approx(t[k], abs=1e-9)
    t2 = {**t, "f": [936, 940, 944, 948]}
    assert "f" not in _pack_traj({"traj": t2})["traj"]  # frame0 + i * step: left out
    assert _pack_traj({"id": "r"}) == {"id": "r"}


def test_spot_list_sorted_by_need(play):
    app, forum = play
    tok = login(app, forum)
    data = app.cfg.data_dir
    # Add two more ready spots with different weights & collected counts
    for sid in ("b", "c"):
        d = data / "lives" / sid
        d.mkdir(parents=True)
        raw = (bytes([0, 0, 0x80, 0x40]) + bytes([1, 0, 0, 0])) * 100
        sha = hashlib.sha256(raw).hexdigest()
        (d / f"{sha}.bin").write_bytes(raw)
        (d / "index.json").write_text(json.dumps([{"file": f"{sha}.bin", "sha256": sha, "frames": 100, "expect_pos": [1, 2, 1]}]))
    (data / "tasks.json").write_text(json.dumps({"version": 2, "game_files": {"base.cmo": "0" * 64}, "tasks": [
        {"id": "a", "name": "高权重少样本", "goal": "HS", "where": "x", "lives": "lives/a", "weight": 2.0},
        {"id": "b", "name": "普通多样本", "goal": "HS", "where": "y", "lives": "lives/b", "weight": 1.0},
        {"id": "c", "name": "普通零样本", "goal": "HS", "where": "z", "lives": "lives/c", "weight": 1.0},
    ]}, ensure_ascii=False), encoding="utf-8")
    # Simulate 20 collected records on spot "b"
    with app.store.lock:
        app.store.q(
            "INSERT INTO completions (completion_id, forum_id, stretch, prefix_sha, created, client_version, records) "
            "VALUES ('cid1', 1, 'b', '0', 1, '0.1.23', 20)"
        )
    m = json.loads(call(app, "GET", "/v1/rollingstart/categories", token=tok).body)
    spots = m["tasks"][0]["spot_list"]
    assert [sp["id"] for sp in spots] == ["a", "c", "b"]
    assert spots[0]["need"] > spots[1]["need"] > spots[2]["need"]
    assert spots[2]["collected"] == 20
    # Category random draw ("HS01") should also favor high-need "a" heavily over saturated "b"
    cids = []
    for _ in range(40):
        res = json.loads(call(app, "POST", "/v1/rollingstart/completions",
                              {"protocol": 1, "type": "completion_request", "task": "HS01", "client_version": "0.1.23"},
                              token=tok).body)
        cids.append(res["completion_id"])
    with app.store.lock:
        draws = [
            r["stretch"]
            for r in app.store.q(
                f"SELECT stretch FROM completions WHERE completion_id IN ({','.join('?' * len(cids))})",
                tuple(cids),
            )
        ]
    assert draws.count("a") > draws.count("b")

    # When board/scored.json is present, only verified useful runs (finished HS>=4500, or pre-S4 player_s>=18s) count
    bdir = data / "board"
    bdir.mkdir(parents=True, exist_ok=True)
    scored = {
        "r1": {"status": "verified", "task": "a", "goal": "HS", "finished": False, "player_s": 4.2},   # early fall -> ignored
        "r2": {"status": "verified", "task": "a", "goal": "HS", "finished": True, "hs": 2000},         # low HS -> ignored
        "r3": {"status": "verified", "task": "c", "goal": "HS", "finished": True, "hs": 4720},         # valid finish -> +1
        "r4": {"status": "verified", "task": "c", "goal": "HS", "finished": False, "player_s": 22.0},  # cleared section -> +1
    }
    (bdir / "scored.json").write_text(json.dumps(scored), encoding="utf-8")
    m2 = json.loads(call(app, "GET", "/v1/rollingstart/categories", token=tok).body)
    by_id = {sp["id"]: sp for sp in m2["tasks"][0]["spot_list"]}
    assert by_id["a"]["collected"] == 0
    assert by_id["c"]["collected"] == 2
    assert by_id["b"]["collected"] == 0


def _view_stock(data, view, task, n=2, ref_quarter=0):
    d = data / "lives_view" / view / task
    d.mkdir(parents=True)
    idx = []
    for i in range(n):
        raw = (bytes([0, 0, 0x80, 0x40]) + bytes([0x40 + i, ord(view), 0, 0])) * 120
        sha = hashlib.sha256(raw).hexdigest()
        (d / f"{sha}.bin").write_bytes(raw)
        e = {"file": f"{sha}.bin", "sha256": sha, "frames": 120, "expect_pos": [7, 8, i], "view": view}
        if ref_quarter is not None:
            e["ref_quarter"] = ref_quarter
        idx.append(e)
    (d / "index.json").write_text(json.dumps(idx))
    return {x["sha256"] for x in idx}


def test_completion_with_a_start_view(play):
    """tasks.json "view_lives" switches the stock of prefixes made under a start view on; a request names the view
    ("view", or "views" {spot: view}); a spot / view without stock, an unknown view, or no view gives an ordinary prefix."""
    app, forum = play
    tok = login(app, forum)
    data = app.cfg.data_dir
    plain = {x["sha256"] for x in json.loads((data / "lives" / "a" / "index.json").read_text())}
    b = _view_stock(data, "B", "a")
    nq = _view_stock(data, "L", "a", n=1, ref_quarter=None)
    req = lambda **kw: json.loads(call(app, "POST", "/v1/rollingstart/completions",  # noqa: E731
                                       {"type": "completion_request", "task": "HS01", "client_version": "0.1.27", **kw}, token=tok).body)
    # the switch is off: a view in the request changes nothing
    c = req(view="B")
    assert c["prefix_sha256"] in plain and "view" not in c and "ref_quarter" not in c
    t = json.loads((data / "tasks.json").read_text(encoding="utf-8"))
    t["view_lives"] = {"dir": "lives_view", "views": ["L", "B"], "fresh": 2}
    (data / "tasks.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    os.utime(data / "tasks.json", (2e9, 2e9))  # re-read on a changed mtime
    c = req(view="B")
    assert c["prefix_sha256"] in b and c["view"] == "B" and c["ref_quarter"] == 0 and c["prefix_frames"] == 120
    assert c["expect_pos"][:2] == [7.0, 8.0] and c["spot"] == "a" and c["type"] == "completion"
    raw = zlib.decompress(base64.b64decode(c["prefix_zb64"]))
    assert hashlib.sha256(raw).hexdigest() == c["prefix_sha256"]
    c2 = req(views={"a": "B", "other": "L"})          # the player's saved choices, by spot
    assert c2["prefix_sha256"] in b and c2["prefix_sha256"] != c["prefix_sha256"] and c2["view"] == "B"   # least served first
    served = {r["sha256"]: r["served"] for r in app.store.q("SELECT sha256, served FROM life_served WHERE lives = ?", ("view/B/a",))}
    assert served == {x: 1 for x in b}                # counted under the key the keeper retires by
    c = req(view="L")
    assert c["prefix_sha256"] in nq and c["view"] == "L" and "ref_quarter" not in c   # an entry without the quarter
    for kw in ({}, {"view": "R"}, {"view": "X"}, {"view": 5}, {"views": "B"}, {"views": {"a": "Q"}}, {"views": {"zz": "B"}},
               {"views": ["B"]}, {"view": None, "views": None}):
        c = req(**kw)                                 # R is not switched on, the rest is not a view for this spot
        assert c["prefix_sha256"] in plain and "view" not in c, kw
    (data / "lives_view" / "B" / "a" / "index.json").write_text("[]")
    os.utime(data / "lives_view" / "B" / "a" / "index.json", (2.1e9, 2.1e9))
    assert req(view="B")["prefix_sha256"] in plain    # the stock ran out: an ordinary prefix
    # a record uploaded for a view completion is taken like any other
    c = req(view="L")
    z = zipped({"round.json": b"{}", "round.npz": b"x", "round.tas": b"y"})
    r = call(app, "POST", "/v1/rollingstart/records", z, token=tok, headers={"X-Completion-Id": c["completion_id"]})
    assert r.status == 200, r.body.decode()


def test_keeper_tends_view_stock(tmp_path, monkeypatch):
    """A view stock is tended like a task's own lives, in <dir>/<view>/<task id>, with the block's numbers and the
    served counts under views.stock_key; it does not touch the buffer status; an ordinary pass calls make_lives as before."""
    sys.path.insert(0, str(REPO_ROOT / "tools" / "play"))
    import keeper
    from ballrain.play import views
    monkeypatch.setattr(keeper, "DATA", tmp_path)
    monkeypatch.setattr(keeper, "STATUS", {})
    ck = tmp_path / "m-ckpt_9000.pt"
    ck.write_bytes(b"new")
    calls = []

    def fake_policy_lives(a, d):
        calls.append((a, d))
        idx = d / "index.json"
        e = json.loads(idx.read_text()) if idx.is_file() else []
        while len(e) < a.lives:
            f = f"new{len(e)}.bin"
            (d / f).write_bytes(b"x")
            e.append({"file": f, "sha256": f"{1000 + len(e):064x}", "kind": "policy", "ckpt": ck.name,
                      **({"view": a.view} if getattr(a, "view", None) else {})})
        idx.write_text(json.dumps(e))
    monkeypatch.setattr(keeper.make_lives, "policy_lives", fake_policy_lives)
    vcfg = views.stock_config({"view_lives": {"dir": "lv", "views": ["B", "Z"], "fresh": 2, "max_served": 1, "max_lives": 5}})
    assert vcfg["views"] == ["B"] and views.stock_config({}) is None and views.stock_config({"view_lives": {"views": []}}) is None
    d = views.stock_dir(tmp_path, vcfg, "B", "t")
    assert d == (tmp_path / "lv" / "B" / "t").resolve() and views.stock_key("B", "t") == "view/B/t"
    d.mkdir(parents=True)
    lives = []
    for i in range(2):
        (d / f"{i}.bin").write_bytes(b"x")
        lives.append({"file": f"{i}.bin", "sha256": f"{i:064x}", "kind": "policy", "ckpt": ck.name, "view": "B"})
    (d / "index.json").write_text(json.dumps(lives))
    con = sqlite3.connect(tmp_path / "state.sqlite3")
    con.execute("CREATE TABLE life_served (lives TEXT, sha256 TEXT, served INTEGER, last INTEGER)")
    con.execute("INSERT INTO life_served VALUES ('view/B/t', ?, 1, 0)", (f"{0:064x}",))   # served out (max_served 1)
    con.execute("INSERT INTO life_served VALUES ('lives/t', ?, 9, 0)", (f"{1:064x}",))    # another stock's count
    con.commit()
    con.close()
    task = {"id": "t", "lives": "lives/t", "generate": {"ckpt": str(ck), "handover_s": 12, "fresh": 1, "label": "hlw-99"}}
    assert keeper.tend(task, batch=3, grace=0.0, view="B", vcfg=vcfg) == 1   # life 0 retired, 1 fresh of 2: one made
    a, where = calls[-1]
    assert where == d and a.view == "B" and a.lives == 2 and a.handover_s == 12.0 and a.hl_label == "hlw-99"
    got = json.loads((d / "index.json").read_text())
    assert [x["file"] for x in got] == ["1.bin", "new1.bin"] and keeper.STATUS == {}
    assert keeper.tend(task, batch=3, grace=0.0, view="B", vcfg=vcfg) == 0 and len(calls) == 1
    # the ordinary stock: its own directory and numbers, no view
    assert keeper.tend(task, batch=3, grace=0.0) == 1
    a, where = calls[-1]
    assert where == (tmp_path / "lives" / "t").resolve() and a.view is None and a.lives == 1
    assert keeper.STATUS["t"]["target"] == 1 and keeper.STATUS["t"]["fresh"] == 1

