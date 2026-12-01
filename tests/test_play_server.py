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
    assert m["guide_url"] == f"{PUBLIC}/v1/game/guide" and m["notice"] == []
    g = call(app, "GET", "/v1/game/guide")  # public, the repo's guide unless runtime/play/guide.html exists
    gb = g.body.decode()
    assert g.status == 200 and "text/html" in g.ctype and "HS01" in gb and "__V__" not in gb and "/leaderboard/style.css?v=" in gb
    (app.cfg.data_dir / "guide.html").write_text("<p>live guide</p>", encoding="utf-8")
    assert call(app, "GET", "/v1/game/guide").body == b"<p>live guide</p>"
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
    (b / "rounds" / "abcdefgh12.json").write_text('{"id": "abcdefgh12"}', encoding="utf-8")
    (b / "rounds" / "hidden0001.json").write_text('{"id": "hidden0001"}', encoding="utf-8")
    (b / "tas" / "abcdefgh12.tas").write_bytes(b"tas")
    (b / "index.json").write_text(json.dumps({"history": [{"id": "abcdefgh12"}]}), encoding="utf-8")
    page = call(app, "GET", "/leaderboard")
    assert page.status == 200 and "script-src 'self'" in dict(page.headers)["Content-Security-Policy"]
    assert call(app, "GET", "/leaderboard/app.js").status == 200
    assert call(app, "GET", "/leaderboard/api/index.json").status == 200
    (b / "buffer.json").write_text('{"categories": []}', encoding="utf-8")
    assert call(app, "GET", "/leaderboard/api/buffer.json").body == b'{"categories": []}'
    assert call(app, "GET", "/leaderboard/api/round/abcdefgh12.json").body == b'{"id": "abcdefgh12"}'
    assert call(app, "GET", "/leaderboard/tas/abcdefgh12.tas").body == b"tas"
    assert call(app, "GET", "/leaderboard/api/round/hidden0001.json").status == 404  # not in the index (opted out)
    assert call(app, "GET", "/leaderboard/api/round/..%2Fx.json").status == 404
    assert call(app, "POST", "/leaderboard/api/index.json").status == 405


def test_downloads(play):
    app, _ = play
    d = app.cfg.data_dir / "downloads"
    d.mkdir()
    (d / "BallrainPlay-0.1.9-windows-x64.zip").write_bytes(b"old")
    (d / "BallrainPlay-0.1.10-windows-x64.zip").write_bytes(b"zip-bytes")
    (d / "BallrainPlay-0.1.10-windows-x64.7z").write_bytes(b"7z-bytes")
    (d / "notes.txt").write_text("x")
    g = call(app, "GET", "/v1/game/guide").body.decode()
    assert "/v1/game/download/BallrainPlay-0.1.10-windows-x64.zip" in g and "BallrainPlay-0.1.10-windows-x64.7z" in g
    assert "0.1.9" not in g and "<!--DOWNLOADS-->" not in g
    assert hashlib.sha256(b"zip-bytes").hexdigest()[:16] in g
    r = call(app, "GET", "/v1/game/download/BallrainPlay-0.1.10-windows-x64.7z")
    assert r.status == 200 and r.body == b"7z-bytes" and "attachment" in dict(r.headers)["Content-Disposition"]
    assert call(app, "GET", "/v1/game/download/notes.txt").status == 404
    assert call(app, "GET", "/v1/game/download/..%2Fstate.sqlite3").status == 404
    assert call(app, "GET", "/v1/game/download/BallrainPlay-9.9.9-windows-x64.zip").status == 404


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
