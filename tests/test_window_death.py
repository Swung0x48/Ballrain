"""WorkerSpec.window_death (opt-in): off = the step reward and terms unchanged; a BallOff inside the window costs only the
fee (the death / refund / lost-life terms taken out); deaths outside the window and other ends are unchanged."""
from ballrain.train.worker import WorkerSpec, window_death_adjust, window_death_bin, window_death_boot, window_death_ema

TERMS = {"progress": 0.3, "time": -0.05, "death": -5.0, "death_refund": -1.76, "pickup_death_life": -100.0}
R = sum(TERMS.values())
WD = {"s": [786.0, 880.0], "fee": 3.0}


def test_off_is_identity():
    assert WorkerSpec.__dataclass_fields__["window_death"].default_factory() == {}
    for wd in ({}, None):
        r, t, hit = window_death_adjust(wd, True, "BallOff", 820.0, R, TERMS)
        assert (r, t, hit) == (R, TERMS, False)
        assert t is TERMS


def test_death_in_window_costs_only_the_fee():
    r, t, hit = window_death_adjust(WD, True, "BallOff", 820.0, R, TERMS)
    assert hit
    assert abs(r - (0.3 - 0.05 - 3.0)) < 1e-9
    assert t == {"progress": 0.3, "time": -0.05, "window_death": -3.0}
    assert "death" in TERMS  # the caller's dict is not modified


def test_outside_window_or_not_a_death_unchanged():
    for args in ((True, "BallOff", 780.0), (True, "BallOff", 880.0), (True, "stall", 820.0), (False, None, 820.0),
                 (True, "BallOff", None)):
        r, t, hit = window_death_adjust(WD, *args, R, TERMS)
        assert (r, t, hit) == (R, TERMS, False)


def test_ema():
    b = window_death_ema(None, 2.0, 0.1)
    assert b == 2.0
    assert abs(window_death_ema(b, 4.0, 0.1) - 2.2) < 1e-12


def test_bins_and_boot():
    wd = {"s": [786.0, 880.0], "bin": 5.0}
    assert window_death_bin(wd, 785.9) is None and window_death_bin(wd, 880.0) is None and window_death_bin(wd, None) is None
    assert window_death_bin(wd, 786.0) == 0 and window_death_bin(wd, 832.4) == 9
    assert window_death_bin({"s": [786.0, 880.0]}, 791.0) == 1  # default 5-unit bins
    assert window_death_boot({}, 3, -1.5) == -1.5  # no survivor sample yet: the fallback
    assert window_death_boot({2: 1.0, 7: 4.0}, 7, 0.0) == 4.0
    assert window_death_boot({2: 1.0, 7: 4.0}, 5, 0.0) == 4.0 and window_death_boot({2: 1.0, 7: 4.0}, 4, 0.0) == 1.0


def test_fake_run_with_window_death(tmp_path):
    """scripts/train_m2.py --fake end to end with --window-death on a window covering the whole toy level: runs, logs the
    episodes.csv window_death column."""
    import csv
    import os
    import subprocess
    import sys
    from pathlib import Path
    import pytest
    if sys.platform != "win32":
        pytest.skip("ballrain.fakegame's shared memory needs Windows")
    from ballrain.pool import dev
    repo = Path(__file__).resolve().parents[1]
    record = dev.fake_record(tmp_path / "record")
    env = dict(os.environ, BALLRAIN_RUNTIME=str(tmp_path / "rt"))
    args = [sys.executable, str(repo / "scripts" / "train_m2.py"), "--run", "wd", "--fake", "--workers", "1",
            "--total-steps", "1200", "--batch-steps", "512", "--chunk", "64", "--minibatch", "256", "--epochs", "1",
            "--log-every", "1", "--ckpt-every", "1", "--record", str(record), "--world-actions",
            "--window-death", '{"s": [0, 100000], "fee": 2.0}']
    p = subprocess.run(args, env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", timeout=900)
    assert p.returncode == 0, p.stdout[-3000:]
    rows = list(csv.DictReader(open(tmp_path / "rt" / "m2-train" / "wd" / "episodes.csv", encoding="utf-8")))
    assert rows and "window_death" in rows[0]
