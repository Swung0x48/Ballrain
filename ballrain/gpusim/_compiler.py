"""Build and load the ballrain.gpusim CUDA sm_89 extension via PyTorch C++ extension + NVRTC 13.0."""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import torch
import torch.utils.cpp_extension as _cpp_ext

_PKG_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _PKG_DIR / "csrc"
_LOCK = threading.Lock()
_MOD = None
_VC_READY = False


def _ensure_msvc_env() -> None:
    """Populate PATH/INCLUDE/LIB from Visual Studio vcvars64.bat if cl.exe is not on PATH (Windows)."""
    global _VC_READY
    if _VC_READY or os.name != "nt":
        _VC_READY = True
        return
    if shutil.which("cl") is not None:
        _VC_READY = True
        return

    candidates: list[str] = []
    pf = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", "")
    pfx86 = os.environ.get("ProgramFiles(x86)", "")
    vswhere = (Path(pfx86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe") if pfx86 else None
    if vswhere is not None and vswhere.is_file():
        try:
            out = subprocess.check_output(
                [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                candidates.append(str(Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"))
        except Exception:
            pass

    for root in (pf, pfx86):
        if not root:
            continue
        candidates.extend(sorted(
            glob.glob(str(Path(root) / "Microsoft Visual Studio" / "*" / "*" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")),
            reverse=True,
        ))

    vcvars = next((p for p in candidates if Path(p).is_file()), None)
    if vcvars is None:
        return

    out = subprocess.check_output(
        f'call "{vcvars}" >nul && set',
        shell=True, text=True, encoding="oem", errors="replace",
    )
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VSINSTALLDIR", "VCINSTALLDIR", "WINDOWSSDKDIR"):
                os.environ[k] = v
    _VC_READY = True


def _build_dir() -> Path:
    base = Path(os.environ.get("BALLRAIN_GPUSIM_BUILD") or (Path(tempfile.gettempdir()) / "ballrain_gpusim_build"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _cuda_home() -> str:
    ch = _cpp_ext.CUDA_HOME
    if ch and Path(ch).is_dir():
        return ch
    env_ch = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if env_ch and Path(env_ch).is_dir():
        return env_ch
    pf = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", "")
    if pf:
        hits = sorted(glob.glob(str(Path(pf) / "NVIDIA GPU Computing Toolkit" / "CUDA" / "v13.*")), reverse=True)
        if hits:
            return hits[0]
    raise RuntimeError("CUDA toolkit not found; set CUDA_HOME or CUDA_PATH")


def _device_arch() -> str:
    if not torch.cuda.is_available():
        return "sm_89"
    maj, min_ = torch.cuda.get_device_capability(0)
    return f"sm_{maj}{min_}"


def load_extension(verbose: bool = False):
    """Compile (if stale) and load the gpusim C++ + NVRTC CUDA extension."""
    global _MOD
    if _MOD is not None:
        return _MOD
    with _LOCK:
        if _MOD is not None:
            return _MOD
        _ensure_msvc_env()
        # Localized Windows MSVC cl.exe emits non-ASCII OEM bytes in /showIncludes notices.
        _cpp_ext.SUBPROCESS_DECODE_ARGS = ("oem", "replace")

        ch = _cuda_home()
        cuda_inc = os.path.join(ch, "include")
        cuda_lib = os.path.join(ch, "lib", "x64") if os.name == "nt" else os.path.join(ch, "lib64")
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        bdir = _build_dir()

        cpp_src = _CSRC_DIR / "gpusim_ext.cpp"
        cu_src = _CSRC_DIR / "gpusim_kernels.cu"
        hdr_src = _CSRC_DIR / "gpusim_types.h"
        if not cpp_src.is_file() or not cu_src.is_file():
            raise FileNotFoundError(f"Missing gpusim CUDA sources in {_CSRC_DIR}")

        hdr_hash = hashlib.sha256((hdr_src.read_text(encoding="utf-8") + cpp_src.read_text(encoding="utf-8")).encode("utf-8")).hexdigest()[:10]
        ext_bdir = bdir / f"ext_{hdr_hash}"
        ext_bdir.mkdir(parents=True, exist_ok=True)

        if os.name == "nt":
            extra_ldflags = [f"/LIBPATH:{cuda_lib}", f"/LIBPATH:{torch_lib}", "c10_cuda.lib", "torch_cuda.lib", "nvrtc.lib", "cuda.lib"]
            extra_cflags = ["/O2", "/std:c++20"]
        else:
            extra_ldflags = [f"-L{cuda_lib}", f"-L{torch_lib}", "-lc10_cuda", "-ltorch_cuda", "-lnvrtc", "-lcuda"]
            extra_cflags = ["-O3", "-std=c++20"]

        ext = _cpp_ext.load(
            name="ballrain_gpusim_ext",
            sources=[str(cpp_src)],
            extra_cflags=extra_cflags,
            extra_include_paths=[cuda_inc, str(_CSRC_DIR)],
            extra_ldflags=extra_ldflags,
            build_directory=str(ext_bdir),
            verbose=verbose,
        )

        cu_text = cu_src.read_text(encoding="utf-8")
        all_texts = "".join(
            p.read_text(encoding="utf-8")
            for p in sorted(_CSRC_DIR.glob("*"))
            if p.suffix in (".h", ".cuh", ".cu")
        )
        arch = _device_arch()
        key = hashlib.sha256(f"{arch}|{torch.version.cuda}|{all_texts}".encode("utf-8")).hexdigest()[:16]
        cubin_cache = bdir / f"gpusim_{arch}_{key}.cubin"
        ext.init_kernels(cu_text, arch, str(cubin_cache), cuda_inc)
        _MOD = ext
        return _MOD
