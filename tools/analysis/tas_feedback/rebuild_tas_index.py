"""Rebuild ``index.json`` in a TAS dataset directory from verified subdirectory ``meta.json`` files.

Usage:
    uv run python tools/analysis/tas_feedback/rebuild_tas_index.py [--dataset DIR] [--no-backup]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def repo_root() -> Path:
    env = os.environ.get("BALLRAIN_REPO")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


def rebuild_index(dataset_dir: Path, *, backup: bool = True) -> list[dict]:
    """Scan immediate subdirectories of *dataset_dir* for ``meta.json`` and write ``index.json``."""
    idx_path = dataset_dir / "index.json"
    if backup and idx_path.is_file():
        bak_path = dataset_dir / "index.json.bak-1entry"
        if not bak_path.exists():
            shutil.copy2(idx_path, bak_path)

    entries = []
    for sub in sorted(dataset_dir.iterdir()):
        if not sub.is_dir():
            continue
        mp = sub / "meta.json"
        if mp.is_file():
            entries.append(json.loads(mp.read_text(encoding="utf-8")))

    entries.sort(key=lambda m: m["record"])
    idx_path.write_text(json.dumps(entries, indent=1), encoding="utf-8")
    return entries


def main(argv: list[str] | None = None) -> None:
    root = repo_root()
    sys.path[:0] = [str(root), str(root / "scripts")]
    from scripts.build_refpaths import completing_records

    ap = argparse.ArgumentParser(description="Rebuild tas-v1/index.json from subdirectory meta.json files.")
    ap.add_argument("--dataset", type=Path, default=root / "runtime/datasets/tas-v1", help="TAS dataset directory")
    ap.add_argument("--no-backup", action="store_true", help="Do not back up existing index.json")
    a = ap.parse_args(argv)

    entries = rebuild_index(a.dataset.resolve(), backup=not a.no_backup)
    lf = [m for m in entries if m.get("end_reason") == "LevelFinish"]
    print(f"Rebuilt {a.dataset / 'index.json'}: total={len(entries)}, LevelFinish={len(lf)}")
    for lv in range(1, 14):
        comp = completing_records(entries, lv)
        if comp:
            print(f"  L{lv:02d}: {len(comp)} completing -> {[m['record'] for m in comp]}")
        else:
            all_lv = [m["record"] for m in entries if m.get("level") == lv]
            if all_lv:
                print(f"  L{lv:02d}: 0 completing (all={all_lv})")


if __name__ == "__main__":
    main()
