"""Build and load the custom sm_89 NVRTC + C++ PyTorch extension for fused PPO."""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import torch
import torch.utils.cpp_extension as _ce

_PKG_DIR = Path(__file__).resolve().parent
_LOCK = threading.Lock()
_LOADED_EXT = None


def _find_cuda_home() -> Path | None:
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_key)
        if val and Path(val).is_dir():
            return Path(val)
    if _ce.CUDA_HOME and Path(_ce.CUDA_HOME).is_dir():
        return Path(_ce.CUDA_HOME)
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parent.parent
    return None


def _ensure_msvc_env() -> None:
    if sys.platform != "win32" or shutil.which("cl"):
        return
    pf86 = os.environ.get("ProgramFiles(x86)", "")
    if not pf86:
        return
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return
    vs_path = subprocess.check_output(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).strip()
    if not vs_path:
        return
    vcvars = Path(vs_path) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.is_file():
        return
    out = subprocess.check_output(
        f'cmd /c ""{vcvars}" >nul && set"',
        shell=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ[k] = v


def _find_nvrtc_lib(cuda_home: Path) -> ctypes.CDLL:
    if sys.platform == "win32":
        candidates = sorted((cuda_home / "bin").rglob("nvrtc64_*.dll"), reverse=True)
        for p in candidates:
            if ".alt." not in p.name:
                return ctypes.WinDLL(str(p))
    else:
        for sub in ("lib64", "lib"):
            candidates = sorted((cuda_home / sub).glob("libnvrtc.so*"), reverse=True)
            if candidates:
                return ctypes.CDLL(str(candidates[0]))
    raise FileNotFoundError(f"Could not locate NVRTC shared library under {cuda_home}")


def _compile_nvrtc_cubin(nvrtc: ctypes.CDLL, src: bytes, arch: str, defines: list[str]) -> bytes:
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"kernels.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with code {rc}")
    try:
        opts_b = [f"--gpu-architecture={arch}".encode("utf-8")]
        for d in defines:
            opts_b.append(f"-D{d}".encode("utf-8"))
        c_opts = (ctypes.c_char_p * len(opts_b))(*opts_b)
        res = nvrtc.nvrtcCompileProgram(prog, len(opts_b), c_opts)
        log_sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_txt = ""
        if log_sz.value > 1:
            buf = ctypes.create_string_buffer(log_sz.value)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            log_txt = buf.value.decode("utf-8", errors="replace")
        if res != 0:
            raise RuntimeError(f"NVRTC compilation failed ({res}):\n{log_txt}")
        sz = ctypes.c_size_t()
        rc = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
        if rc != 0 or sz.value == 0:
            raise RuntimeError(f"nvrtcGetCUBINSize failed ({rc}, sz={sz.value}); log:\n{log_txt}")
        out = (ctypes.c_char * sz.value)()
        rc = nvrtc.nvrtcGetCUBIN(prog, out)
        if rc != 0:
            raise RuntimeError(f"nvrtcGetCUBIN failed ({rc})")
        return bytes(out)
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


def _target_arch() -> str:
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability(0)
        return f"sm_{maj}{min_}"
    return "sm_89"


def get_extension(verbose: bool = False):
    """Build (if missing or stale) and return the loaded CUDA extension module."""
    global _LOADED_EXT
    if _LOADED_EXT is not None:
        return _LOADED_EXT

    with _LOCK:
        if _LOADED_EXT is not None:
            return _LOADED_EXT
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for fused_ppo_cuda")

        cuda_home = _find_cuda_home()
        if cuda_home is None:
            raise RuntimeError("CUDA toolkit not found (set CUDA_PATH or CUDA_HOME)")

        _ensure_msvc_env()
        if sys.platform == "win32":
            _ce.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")

        cu_path = _PKG_DIR / "kernels.cu"
        cpp_path = _PKG_DIR / "host_ext.cpp"
        cu_bytes = cu_path.read_bytes()
        cpp_bytes = cpp_path.read_bytes()

        arch = _target_arch()
        sig = hashlib.sha256(cu_bytes + cpp_bytes + arch.encode("utf-8")).hexdigest()[:16]
        build_dir = Path(_ce._get_build_directory(f"fused_ppo_cuda_{sig}", verbose=verbose))
        build_dir.mkdir(parents=True, exist_ok=True)

        cubin_tf32_path = build_dir / f"kernels_{arch}_tf32.cubin"
        cubin_fp32_path = build_dir / f"kernels_{arch}_fp32.cubin"
        if not cubin_tf32_path.is_file() or not cubin_fp32_path.is_file():
            nvrtc = _find_nvrtc_lib(cuda_home)
            cubin_tf32 = _compile_nvrtc_cubin(nvrtc, cu_bytes, arch, ["USE_TF32=1"])
            cubin_fp32 = _compile_nvrtc_cubin(nvrtc, cu_bytes, arch, ["USE_TF32=0"])
            cubin_tf32_path.write_bytes(cubin_tf32)
            cubin_fp32_path.write_bytes(cubin_fp32)
        else:
            cubin_tf32 = cubin_tf32_path.read_bytes()
            cubin_fp32 = cubin_fp32_path.read_bytes()

        extra_include_paths = [str(cuda_home / "include")]
        if sys.platform == "win32":
            extra_ldflags = [
                "cuda.lib",
                "c10_cuda.lib",
                "torch_cuda.lib",
                f"/LIBPATH:{cuda_home / 'lib' / 'x64'}",
            ]
            extra_cflags = ["/O2"]
        else:
            extra_ldflags = ["-lcuda", "-lc10_cuda", "-ltorch_cuda", f"-L{cuda_home / 'lib64'}"]
            extra_cflags = ["-O3"]

        ext = _ce.load(
            name=f"_fused_ppo_cuda_{sig}",
            sources=[str(cpp_path)],
            extra_include_paths=extra_include_paths,
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            build_directory=str(build_dir),
            verbose=verbose,
        )
        torch.cuda.init()
        _ = torch.empty((), device="cuda")
        ext.load_cubins(cubin_tf32, cubin_fp32)
        _LOADED_EXT = ext
        return ext


def is_available() -> bool:
    """Return True if CUDA is available and the extension can be loaded."""
    if not torch.cuda.is_available():
        return False
    try:
        get_extension()
        return True
    except Exception:
        return False
