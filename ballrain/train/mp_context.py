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


def mp_context(log, default_linux: str = "forkserver"):
    """Start method of the worker processes. Windows / macOS: spawn (every worker imports torch, numba and ballrain
    itself, about 350 MB each). Linux: `default_linux` ("forkserver" for remote_worker_m2, "spawn" for train_m2).
    BALLRAIN_MP_START=spawn|forkserver|fork overrides the choice."""
    method = os.environ.get("BALLRAIN_MP_START") or (default_linux if sys.platform.startswith("linux") else "spawn")
    ctx = mp.get_context(method)
    if method == "forkserver":
        ctx.set_forkserver_preload(list(PRELOAD))
    log(f"worker start method: {method}" + (f" (preload {', '.join(PRELOAD)})" if method == "forkserver" else ""))
    return ctx
