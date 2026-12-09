"""Offline tests for cross-platform process tree termination in remote_supervisor_m2."""
from __future__ import annotations

import subprocess

import scripts.remote_supervisor_m2 as mod


class _FakeProc:
    def __init__(self, pid: int, timeout_first: bool = False, still_alive: bool = False) -> None:
        self.pid = pid
        self.timeout_first = timeout_first
        self.still_alive = still_alive
        self.wait_calls: list[float] = []
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(float(timeout or 0.0))
        if self.timeout_first and len(self.wait_calls) == 1:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0.0)
        return 0

    def poll(self) -> int | None:
        return None if self.still_alive else 0

    def kill(self) -> None:
        self.killed = True
        self.still_alive = False


def test_kill_tree_windows_uses_taskkill(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(mod.os, "name", "nt")
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kw: calls.append(list(cmd)),
    )
    proc = _FakeProc(pid=4321)
    mod._kill_tree(proc)
    assert calls == [["taskkill", "/F", "/T", "/PID", "4321"]]


def test_kill_tree_posix_sigterm_clean_exit(monkeypatch) -> None:
    pg_calls: list[tuple[int, int]] = []
    run_calls: list[list[str]] = []
    monkeypatch.setattr(mod.os, "name", "posix")
    monkeypatch.setattr(mod.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(
        mod.os,
        "killpg",
        lambda pgid, sig: pg_calls.append((pgid, sig)),
        raising=False,
    )
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kw: run_calls.append(list(cmd)),
    )
    proc = _FakeProc(pid=99809, timeout_first=False)
    mod._kill_tree(proc, grace_s=3.0)
    assert pg_calls == [(99809, mod.signal.SIGTERM)]
    assert proc.wait_calls == [3.0]
    assert not proc.killed
    assert run_calls == []


def test_kill_tree_posix_escalates_to_sigkill(monkeypatch) -> None:
    pg_calls: list[tuple[int, int]] = []
    run_calls: list[list[str]] = []
    monkeypatch.setattr(mod.os, "name", "posix")
    monkeypatch.setattr(mod.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(
        mod.os,
        "killpg",
        lambda pgid, sig: pg_calls.append((pgid, sig)),
        raising=False,
    )
    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda cmd, **kw: run_calls.append(list(cmd)),
    )
    proc = _FakeProc(pid=99809, timeout_first=True, still_alive=True)
    mod._kill_tree(proc, grace_s=2.5)
    assert pg_calls == [(99809, mod.signal.SIGTERM), (99809, 9)]
    assert proc.wait_calls == [2.5]
    assert proc.killed
    assert run_calls == []
