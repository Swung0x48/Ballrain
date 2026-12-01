"""Multiprocessing start method for rollout workers."""
from __future__ import annotations

import multiprocessing as mp
import os
import sys

PRELOAD = (
    "numpy",
    "torch",
    "numba",
    "ballrain.env",
    "ballrain.features",
    "ballrain.fastreach",
    "ballrain.train.worker",
)


def mp_context(log):
    """Start method of the worker processes. Windows / macOS: spawn (every worker imports torch, numba and ballrain
    itself, about 350 MB each). Linux: a forkserver that imports those modules once (PRELOAD), so the workers forked
    from it share the library pages copy-on-write. BALLRAIN_MP_START=spawn|forkserver|fork overrides the choice."""
    method = os.environ.get("BALLRAIN_MP_START") or ("forkserver" if sys.platform.startswith("linux") else "spawn")
    ctx = mp.get_context(method)
    if method == "forkserver":
        ctx.set_forkserver_preload(list(PRELOAD))
    log(f"worker start method: {method}" + (f" (preload {', '.join(PRELOAD)})" if method == "forkserver" else ""))
    return ctx
