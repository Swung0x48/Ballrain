import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ballrain.train import mp_context as shared_mp  # noqa: E402


def _load():
    spec = importlib.util.spec_from_file_location("remote_worker_m2", ROOT / "scripts" / "remote_worker_m2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_default_start_method_per_platform(monkeypatch):
    mod = _load()
    monkeypatch.delenv("BALLRAIN_MP_START", raising=False)
    msgs = []
    ctx = mod.mp_context(msgs.append)
    want = "forkserver" if sys.platform.startswith("linux") else "spawn"
    assert ctx.get_start_method() == want
    assert msgs and want in msgs[0]


def test_env_override(monkeypatch):
    mod = _load()
    monkeypatch.setenv("BALLRAIN_MP_START", "spawn")
    msgs = []
    assert mod.mp_context(msgs.append).get_start_method() == "spawn"
    assert "preload" not in msgs[0]


def test_linux_forkserver_preload(monkeypatch):
    monkeypatch.delenv("BALLRAIN_MP_START", raising=False)
    monkeypatch.setattr(shared_mp.sys, "platform", "linux")
    recorded = {}

    class FakeCtx:
        def set_forkserver_preload(self, mods):
            recorded["preload"] = list(mods)

    def fake_get_context(method):
        recorded["method"] = method
        return FakeCtx()

    monkeypatch.setattr(shared_mp.mp, "get_context", fake_get_context)
    msgs = []
    shared_mp.mp_context(msgs.append)
    assert recorded["method"] == "forkserver"
    assert recorded["preload"] == list(shared_mp.PRELOAD)
    assert "forkserver" in msgs[0] and "preload" in msgs[0]


def test_linux_spawn_default_and_override(monkeypatch):
    monkeypatch.delenv("BALLRAIN_MP_START", raising=False)
    monkeypatch.setattr(shared_mp.sys, "platform", "linux")
    recorded = {}

    class FakeCtx:
        def set_forkserver_preload(self, mods):
            recorded["preload"] = list(mods)

    def fake_get_context(method):
        recorded["method"] = method
        return FakeCtx()

    monkeypatch.setattr(shared_mp.mp, "get_context", fake_get_context)
    msgs = []
    shared_mp.mp_context(msgs.append, default_linux="spawn")
    assert recorded["method"] == "spawn"
    assert "preload" not in recorded
    assert "spawn" in msgs[0] and "preload" not in msgs[0]

    monkeypatch.setenv("BALLRAIN_MP_START", "forkserver")
    msgs2 = []
    shared_mp.mp_context(msgs2.append, default_linux="spawn")
    assert recorded["method"] == "forkserver"
    assert recorded["preload"] == list(shared_mp.PRELOAD)
    assert "forkserver" in msgs2[0] and "preload" in msgs2[0]


def test_train_m2_uses_shared_mp_context():
    src = (ROOT / "scripts" / "train_m2.py").read_text(encoding="utf-8")
    assert "from ballrain.train.mp_context import mp_context" in src
    assert 'mp_context(log.msg, default_linux="spawn")' in src
    assert 'mp.get_context("spawn")' not in src
