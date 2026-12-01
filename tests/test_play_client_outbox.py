"""The play client's outbox: refused records leave it, a missing answer keeps the rest, c clears it."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BALLRAIN_WORK_DIR", str(tmp_path))
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location("ballrain_play_t", REPO / "tools/play/client/ballrain_play.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "PLAY", tmp_path / "play")
    said = []
    monkeypatch.setattr(m, "say", lambda s="": said.append(s))
    m._said = said
    (tmp_path / "play" / "outbox").mkdir(parents=True)
    return m


def _zips(m, names):
    for n in names:
        (m.PLAY / "outbox" / f"20261130-2300{n}_HS01_00__cid{n}.zip").write_bytes(b"PK")


class FakeApi:
    def __init__(self, m, answers):
        self.m, self.answers, self.sent = m, answers, []

    def _req(self, method, path, body=None, **kw):
        cid = kw["headers"]["X-Completion-Id"]
        self.sent.append(cid)
        a = self.answers.get(cid, 200)
        if a == 200:
            return {"size": 2048}
        raise self.m.ServerError("x", a)


def test_refused_record_leaves_and_does_not_block(client):
    m = client
    _zips(m, ["01", "02", "03"])
    api = FakeApi(m, {"cid01": 400, "cid02": 413})
    m.flush_outbox(api)
    assert api.sent == ["cid01", "cid02", "cid03"]
    assert m.outbox_zips() == []


def test_no_answer_keeps_the_rest(client):
    m = client
    _zips(m, ["01", "02", "03"])
    api = FakeApi(m, {"cid02": None})
    m.flush_outbox(api)
    assert api.sent == ["cid01", "cid02"]
    assert [z.stem.split("__")[1] for z in m.outbox_zips()] == ["cid02", "cid03"]
    assert any("2 条记录暂时没传上去" in s for s in m._said)
    for status in (401, 429, 502):
        api = FakeApi(m, {"cid02": status})
        m.flush_outbox(api)
        assert len(m.outbox_zips()) == 2


def test_clear(client, monkeypatch):
    m = client
    _zips(m, ["01", "02"])
    monkeypatch.setattr(m, "ask", lambda p: "n")
    m.clear_outbox()
    assert len(m.outbox_zips()) == 2
    monkeypatch.setattr(m, "ask", lambda p: "y")
    m.clear_outbox()
    assert m.outbox_zips() == []
