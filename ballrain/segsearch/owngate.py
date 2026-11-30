"""Cross-machine gate for own-state search (docs/segsearch.md "主训练自己的状态"): on this machine's engine, restore every
life at its state (prefix replay of its own frames, its retail seed) and compare with what the reference machine found:
the position at the state against the life's recorded trace, the own line's time to SB, and every final line of an
ownbeam run (cold replay of its keys: end position and velocity bit for bit).
    python -m ballrain.segsearch.owngate STATES_DIR LABEL OUT.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .engine import default_engine
from .ownbeam import BeamConfig, Engine, own_line
from .ownline import load_life


def gate(states_dir: Path, label: str, out: Path) -> dict:
    cfg = BeamConfig()
    e = Engine(default_engine(), label, Path(out).parent / "gate-work" / label)
    rows = []
    try:
        for p in sorted(Path(states_dir).glob("*.json")):
            st = json.loads(p.read_text(encoding="utf-8"))
            if "error" in st:
                continue
            life = load_life(st["run"], cfg.sa)
            e.boot(life)
            hello = e.s.hello if hasattr(e.s, "hello") else None
            pos0, _, _ = e.ball()
            i = int(np.searchsorted(life.trace_frame, life.fa))
            dev0 = float(np.abs(pos0 - life.trace_pos[i]).max())
            own = own_line(e, life, cfg.sb, cfg.radius_b)
            fin = []
            for f in st.get("finals", []):
                e.boot(life, np.asarray(f["keys"], np.uint32))
                p_, v_, _ = e.ball()
                fin.append(bool(np.array_equal(p_, np.asarray(f["pos"])) and np.array_equal(v_, np.asarray(f["vel"]))))
            r = dict(run=st["run"], state_dev=dev0, own_tb=own["t_b"], own_tb_ref=st["own_tb"],
                     own_same=bool(own["t_b"] == st["own_tb"]), finals_same=fin)
            rows.append(r)
            print(json.dumps(r), flush=True)
    finally:
        e.close()
    res = dict(n=len(rows), state_exact=sum(r["state_dev"] == 0.0 for r in rows), own_same=sum(r["own_same"] for r in rows),
               finals=sum(len(r["finals_same"]) for r in rows), finals_same=sum(sum(r["finals_same"]) for r in rows),
               hello=str(hello)[:200] if rows else None, rows=rows)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = gate(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    print({k: v for k, v in r.items() if k != "rows"})
