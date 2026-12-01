import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
