"""Play service (ballrain.play.server): login under /v1/game (mock forum), menu, completions (prefix integrity),
records (auth, completion ownership, zip checks), no /pool routes."""
import base64
import hashlib
import io
import json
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
    forum = MockForum("cid", "dev-secret", f"{PUBLIC}/v1/game/oauth/callback").serve("127.0.0.1", 0)
    (tmp_path / "pool.toml").write_text(f'[forum]\nbase_url = "{forum.base_url}"\nclient_id = "cid"\n'
                                        f'client_secret = "dev-secret"\n[pool]\npublic_base_url = "{PUBLIC}"\n')
    data = tmp_path / "d"
    (tmp_path / "play.toml").write_text(f'[play]\npublic_base_url = "{PUBLIC}"\nforum_config = "{(tmp_path / "pool.toml").as_posix()}"\n'
                                        f'data_dir = "{data.as_posix()}"\n')
    lives = data / "lives" / "a"
    lives.mkdir(parents=True)
    raw = (b"\x00\x00\x80@" + b"\x01\x00\x00\x00") * 100
    sha = hashlib.sha256(raw).hexdigest()
    (lives / f"{sha}.bin").write_bytes(raw)
    (lives / "index.json").write_text(json.dumps([{"file": f"{sha}.bin", "sha256": sha, "frames": 100,
                                                   "expect_pos": [1, 2, 3]}]))
    (data / "stretches.json").write_text(json.dumps({"version": 1, "game_files": {"base.cmo": "0" * 64}, "stretches": [
        {"id": "a", "name": "测试段", "where": "x", "lives": "lives/a"},
        {"id": "empty", "name": "空", "where": "y", "lives": "lives/none"}]}, ensure_ascii=False), encoding="utf-8")
    app = PlayApp(load_play_config(tmp_path / "play.toml"))
    app.login.rl.rules = {k: (1000.0, 1000) for k in ("login", "poll_addr", "poll", "public", "badauth", "api", "chunk")}
    yield app, forum, raw
    forum.shutdown()


def call(app, method, target, body=b"", token=None, headers=None):
    h = dict(headers or {})
    if token:
        h["Authorization"] = f"Bearer {token}"
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    return app.handle(method, target, h, body, "127.0.0.1")


def login(app, forum) -> str:
    r = call(app, "POST", "/v1/game/login", {"protocol": 1, "type": "login_start", "client_version": "0.1.0"})
    ls = json.loads(r.body)
    assert ls["browser_url"].startswith(f"{PUBLIC}/v1/game/login?login=")
    page = call(app, "GET", ls["browser_url"][len(PUBLIC):])
    assert "Path=/v1/game/login" in dict(page.headers)["Set-Cookie"]
    href = page.body.decode().split('<a href="')[1].split('"')[0].replace("&amp;", "&")
    assert href.startswith("/v1/game/login?")
    ck = dict(page.headers)["Set-Cookie"].split(";")[0]
    r = call(app, "GET", href, headers={"Cookie": ck})
    assert r.status == 302
    h = dict(r.headers)
    assert "Path=/v1/game/oauth/callback" in h["Set-Cookie"]
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(h["Location"]).query)
    assert q["redirect_uri"] == [f"{PUBLIC}/v1/game/oauth/callback"]
    st, back = browser_get(h["Location"] + "&mock_user=eligible")
    assert st == 302 and back.startswith(f"{PUBLIC}/v1/game/oauth/callback?")
    cb = call(app, "GET", back[len(PUBLIC):], headers={"Cookie": h["Set-Cookie"].split(";")[0]})
    assert cb.status == 200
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
    app, forum, raw = play
    assert call(app, "GET", "/v1/game/stretches").status == 401
    assert call(app, "GET", "/pool/login").status == 404
    tok = login(app, forum)
    r = call(app, "GET", "/v1/game/stretches", token=tok)
    m = json.loads(r.body)
    assert r.status == 200, r.body.decode()
    assert [s["id"] for s in m["stretches"]] == ["a"] and m["game_files"]
    c = json.loads(call(app, "POST", "/v1/game/completions", {"type": "completion_request", "stretch": "a"}, token=tok).body)
    assert zlib.decompress(base64.b64decode(c["prefix_zb64"])) == raw and c["prefix_frames"] == 100
    assert c["expect_pos"] == [1, 2, 3] and c["speed"] == 0.25
    assert call(app, "POST", "/v1/game/completions", {"type": "completion_request", "stretch": "empty"}, token=tok).status == 400
    good = zipped({"round.npz": b"x", "round.json": b"{}", "round.tas": b"t"})
    h = {"X-Completion-Id": c["completion_id"]}
    assert call(app, "POST", "/v1/game/records", good, headers=h).status == 401
    r = call(app, "POST", "/v1/game/records", good, token=tok, headers=h)
    assert r.status == 200, r.body
    assert len(list((app.cfg.data_dir / "records").rglob("*.zip"))) == 1
    line = json.loads((app.cfg.data_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["stretch"] == "a" and line["files"] == ["round.npz", "round.json", "round.tas"]
    for bad in (b"not a zip", zipped({"../evil.npz": b"x"}), zipped({"a.exe": b"x"})):
        assert call(app, "POST", "/v1/game/records", bad, token=tok, headers=h).status == 400
    assert call(app, "POST", "/v1/game/records", good, token=tok, headers={"X-Completion-Id": "unknown-id-123"}).status == 400
