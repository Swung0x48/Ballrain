"""Cross-platform atomic read-only shared mmap cache for static NumPy array bundles.

Stores a bundle of read-only NumPy arrays + JSON metadata in a single self-contained binary file
(`<name>.mmap.bin`) with 64-byte-aligned array payloads, published atomically via sibling temp file +
`os.link` (no-replace, preserving one shared inode across concurrent writers) or `os.replace` (on
explicit overwrite/recovery), and mapped via `mmap.mmap(..., access=mmap.ACCESS_READ)`
(`MAP_SHARED | PROT_READ` on POSIX, `FILE_MAP_READ` on Windows).

All worker processes on the same host share one physical kernel page-cache copy (`Shared_Clean`)
instead of privately decompressing `.npz` / rebuilding static geometry into per-process `Private_Dirty`
heap pages. Set `BALLRAIN_NO_MMAP=1` (or `true`/`yes`/`on`) to disable mmap sharing cleanly.
"""
from __future__ import annotations

import errno
import json
import math
import mmap
import os
import struct
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np

MAGIC = b"BRMMAP01"
FORMAT_VERSION = 1
ALIGN = 64
MAX_HEADER_BYTES = 16 << 20  # 16 MiB sanity cap on JSON header
_HDR_PREFIX = struct.Struct("<8sQ")
_LINK_UNSUPPORTED_ERRNOS = frozenset(
    e for e in (
        errno.EPERM,
        errno.EOPNOTSUPP,
        errno.EXDEV,
        errno.EMLINK,
        errno.EINVAL if os.name == "nt" else None,
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "ENOSYS", None),
    )
    if e is not None
)


def mmap_disabled() -> bool:
    """Return True only when BALLRAIN_NO_MMAP is set to a truthy toggle (1/true/yes/on)."""
    val = os.environ.get("BALLRAIN_NO_MMAP", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _align_up(n: int, align: int = ALIGN) -> int:
    rem = n & (align - 1)
    return n if rem == 0 else n + (align - rem)


class MmapBundle:
    """Read-only NumPy array views backed by a single shared read-only `mmap.mmap`."""

    __slots__ = ("arrays", "meta", "key", "path", "inode", "_mm")

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict, key: str, path: Path,
                 mm: mmap.mmap | None, inode: tuple[int, int] | None = None):
        self.arrays = arrays
        self.meta = meta
        self.key = key
        self.path = path
        self.inode = inode
        self._mm = mm

    def close(self) -> None:
        """Drop this bundle's references to the array views and mapping.

        Never forcibly calls `mm.close()` while live NumPy views or `nogil` kernels may still
        hold raw pointers into the mapping (on CPython 3.14 + NumPy 2.5, `mm.close()` can unmap
        without raising `BufferError`). Python automatically unmaps `mm` once the last
        `ndarray.base` reference is released.
        """
        self.arrays.clear()
        self._mm = None


def load_mmap(path: str | os.PathLike, expected_key: str | None = None) -> MmapBundle | None:
    """Map an existing `.mmap.bin` read-only (`MAP_SHARED`) and return an `MmapBundle`, or `None` if
    missing, corrupt, truncated, overlapping, or key-mismatched."""
    p = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(p, flags)
    except OSError:
        return None
    mm: mmap.mmap | None = None
    inode: tuple[int, int] | None = None
    try:
        st = os.fstat(fd)
        file_size = st.st_size
        inode = (int(st.st_dev), int(st.st_ino))
        if file_size < _HDR_PREFIX.size:
            return None
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
    except (OSError, ValueError):
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    arrays: dict[str, np.ndarray] = {}
    spans: list[tuple[int, int]] = []
    try:
        magic, hdr_len = _HDR_PREFIX.unpack_from(mm, 0)
        if magic != MAGIC or hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
            raise ValueError("bad mmap header")
        hdr_end = _HDR_PREFIX.size + hdr_len
        if hdr_end > file_size:
            raise ValueError("truncated mmap header")
        hdr = json.loads(bytes(mm[_HDR_PREFIX.size:hdr_end]).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError("bad mmap header object")
        ver = hdr.get("version")
        if isinstance(ver, bool) or ver != FORMAT_VERSION:
            raise ValueError("unsupported mmap version")
        total_bytes = hdr.get("total_bytes")
        if isinstance(total_bytes, bool) or total_bytes != file_size:
            raise ValueError("mmap size mismatch")
        key = hdr.get("key")
        if not isinstance(key, str):
            raise ValueError("missing key")
        if expected_key is not None and key != expected_key:
            raise ValueError("key mismatch")
        meta = hdr.get("meta")
        if meta is None:
            meta = {}
        elif not isinstance(meta, dict):
            raise ValueError("bad meta")
        specs = hdr.get("arrays")
        if not isinstance(specs, list):
            raise ValueError("bad arrays list")
        data_start = _align_up(hdr_end)
        if data_start > file_size:
            raise ValueError("truncated data start")
        for item in specs:
            if not isinstance(item, list) or len(item) != 5:
                raise ValueError("bad array spec")
            name, dt_str, shape_raw, offset, nbytes = item
            if not isinstance(name, str) or name in arrays:
                raise ValueError("bad array name")
            if not isinstance(dt_str, str) or not isinstance(shape_raw, list):
                raise ValueError("bad dtype/shape")
            if (isinstance(offset, bool) or isinstance(nbytes, bool)
                    or not isinstance(offset, int) or not isinstance(nbytes, int)
                    or offset < 0 or nbytes < 0):
                raise ValueError("bad offset/nbytes")
            dt = np.dtype(dt_str)
            if dt.hasobject:
                raise ValueError("object dtype disallowed")
            if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape_raw):
                raise ValueError("bad shape dim")
            shape = tuple(shape_raw)
            expected_nbytes = math.prod(shape) * dt.itemsize if shape else dt.itemsize
            if expected_nbytes != nbytes:
                raise ValueError("nbytes mismatch")
            if nbytes == 0:
                arr = np.empty(shape, dtype=dt)
                arr.flags.writeable = False
            else:
                if offset < data_start or (offset & (ALIGN - 1)) != 0 or offset + nbytes > file_size:
                    raise ValueError("array out of bounds")
                spans.append((offset, offset + nbytes))
                arr = np.ndarray(shape, dtype=dt, buffer=mm, offset=offset)
                arr.flags.writeable = False
            arrays[name] = arr
        if len(spans) > 1:
            spans.sort()
            prev_end = spans[0][1]
            for start, end in spans[1:]:
                if start < prev_end:
                    raise ValueError("overlapping array spans")
                prev_end = end
        return MmapBundle(arrays=arrays, meta=meta, key=key, path=p, mm=mm, inode=inode)
    except Exception:  # noqa: BLE001 - corrupt/stale cache must fall back cleanly
        arrays.clear()
        # Safe to close here: no ndarray view has escaped load_mmap().
        try:
            mm.close()
        except (OSError, BufferError):
            pass
        return None


def write_mmap(path: str | os.PathLike, key: str, arrays: dict[str, np.ndarray],
               meta: dict | None = None, overwrite: bool = False) -> bool:
    """Atomically write `arrays` + `meta` to `path` (`<name>.mmap.bin`).

    When `overwrite=False` (default for content-addressed files), publishes via atomic `os.link`
    so concurrent writers never replace an existing winning inode (preserving one shared kernel
    page-cache inode across all workers on POSIX/Windows). When `overwrite=True`, uses atomic
    `os.replace` (returns False on Windows `PermissionError` if mapped in-use).
    """
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False

    contig: list[tuple[str, np.ndarray]] = []
    for name, raw in arrays.items():
        arr = np.asarray(raw)
        if arr.ndim > 0:
            arr = np.ascontiguousarray(arr)
        if arr.dtype.hasobject:
            raise TypeError(f"mmapcache: object dtype unsupported for {name!r}")
        contig.append((str(name), arr))

    meta_dict = dict(meta) if meta else {}

    def _json_default(o):
        if isinstance(o, np.integer):
            return int(o)
        return float(o)

    def _build_header(data_start: int):
        off = data_start
        specs = []
        for name, arr in contig:
            nb = int(arr.nbytes)
            if nb == 0:
                specs.append([name, arr.dtype.str, list(arr.shape), 0, 0])
            else:
                off = _align_up(off)
                specs.append([name, arr.dtype.str, list(arr.shape), off, nb])
                off += nb
        total = _align_up(off) if off > data_start else data_start
        hdr_obj = {
            "version": FORMAT_VERSION,
            "key": str(key),
            "meta": meta_dict,
            "total_bytes": total,
            "arrays": specs,
        }
        hdr_bytes = json.dumps(hdr_obj, separators=(",", ":"), default=_json_default).encode("utf-8")
        return hdr_bytes, specs, total

    data_start = _align_up(_HDR_PREFIX.size + 256)
    for _ in range(4):
        hdr_bytes, specs, total_bytes = _build_header(data_start)
        if len(hdr_bytes) > MAX_HEADER_BYTES:
            return False
        needed = _align_up(_HDR_PREFIX.size + len(hdr_bytes))
        if needed == data_start:
            break
        data_start = needed
    else:
        return False

    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    zeros = b"\x00" * ALIGN
    try:
        with open(tmp, "wb") as f:
            f.write(_HDR_PREFIX.pack(MAGIC, len(hdr_bytes)))
            f.write(hdr_bytes)
            pos = _HDR_PREFIX.size + len(hdr_bytes)
            if pos < data_start:
                f.write(b"\x00" * (data_start - pos))
                pos = data_start
            for (_, arr), spec in zip(contig, specs):
                off, nb = spec[3], spec[4]
                if nb == 0:
                    continue
                if pos < off:
                    f.write(zeros[:off - pos])
                    pos = off
                mv = memoryview(arr.reshape(-1)).cast("B")
                f.write(mv)
                pos += nb
            if pos < total_bytes:
                f.write(zeros[:total_bytes - pos])
            f.flush()
        if not overwrite:
            try:
                os.link(tmp, p)
                return True
            except FileExistsError:
                # Another writer published first; keep the single winning inode.
                return True
            except OSError as exc:
                if exc.errno not in _LINK_UNSUPPORTED_ERRNOS:
                    return False
                # Filesystem without hard links: replace only if still absent.
                if p.is_file():
                    return True
                try:
                    os.replace(tmp, p)
                    return True
                except PermissionError:
                    return p.is_file()
        try:
            os.replace(tmp, p)
            return True
        except PermissionError:
            return False
    except OSError:
        return False
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _take_over_stale_lock(lock: Path, timeout_s: float) -> bool:
    """Atomically remove a lock file whose mtime is older than `timeout_s`."""
    try:
        if time.time() - lock.stat().st_mtime <= timeout_s:
            return False
    except (FileNotFoundError, PermissionError):
        return False
    tomb = lock.with_name(f"{lock.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.stale")
    try:
        os.rename(lock, tomb)
    except (FileNotFoundError, PermissionError):
        return False
    try:
        fresh = time.time() - tomb.stat().st_mtime <= timeout_s
    except (FileNotFoundError, PermissionError):
        fresh = False
    if fresh:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except (FileExistsError, PermissionError):
            pass
    try:
        tomb.unlink()
    except (FileNotFoundError, PermissionError):
        pass
    return not fresh


def ensure_mmap(path: str | os.PathLike, key: str, arrays: dict[str, np.ndarray],
                meta: dict | None = None, overwrite: bool = False) -> MmapBundle | None:
    """Load `path` if valid for `key` (unless `overwrite=True`), else atomically publish and map it."""
    if mmap_disabled():
        return None
    if not overwrite:
        bundle = load_mmap(path, expected_key=key)
        if bundle is not None:
            return bundle
    if not write_mmap(path, key, arrays, meta=meta, overwrite=overwrite):
        return None
    return load_mmap(path, expected_key=key)


def get_or_build_mmap(
    path: str | os.PathLike,
    key: str,
    builder: Callable[[], tuple[dict[str, np.ndarray] | None, dict | None]],
    validator: Callable[[MmapBundle], bool] | None = None,
    lock_timeout_s: float = 30.0,
) -> MmapBundle | None:
    """Load and validate `path` lock-free, or build & publish once under an interprocess lock.

    Guarantees that when many workers cold-start concurrently, only one process builds/converts
    the bundle and all workers map the exact same `(st_dev, st_ino)` inode. If an existing file
    fails validation (corrupt/stale), the lock holder rebuilds and atomically replaces it.
    Returns `None` if mmap is disabled, the cache directory is unwritable, `builder()` returns
    `(None, None)`, or replacement fails (e.g. locked on Windows).
    """
    if mmap_disabled():
        return None
    p = Path(path)

    def _try_valid() -> tuple[MmapBundle | None, bool]:
        """Returns (valid_bundle_or_None, file_existed_but_invalid)."""
        if not p.is_file():
            return None, False
        bundle = load_mmap(p, expected_key=key)
        if bundle is None:
            return None, True
        if validator is not None:
            try:
                ok = bool(validator(bundle))
            except Exception:  # noqa: BLE001 - corrupt metadata (e.g. OverflowError) must trigger rebuild
                ok = False
            if not ok:
                bundle.close()
                return None, True
        return bundle, False

    bundle, saw_invalid = _try_valid()
    if bundle is not None:
        return bundle

    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    lock = p.with_name(f"{p.name}.lock")
    wait_start = time.monotonic()
    perm_retries = 0
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            perm_retries = 0
            bundle, _ = _try_valid()
            if bundle is not None:
                return bundle
            if _take_over_stale_lock(lock, lock_timeout_s):
                continue
            if time.monotonic() - wait_start > lock_timeout_s * 2.0:
                return None
            time.sleep(0.05)
            continue
        except PermissionError:
            # Windows raises PermissionError (STATUS_DELETE_PENDING) when another process is
            # concurrently unlinking `lock`. Re-check the target and retry briefly before giving up.
            bundle, _ = _try_valid()
            if bundle is not None:
                return bundle
            perm_retries += 1
            if perm_retries <= 25:
                time.sleep(0.02)
                continue
            return None
        except OSError:
            # Unwritable directory: fall back cleanly without raising.
            return None

        done = threading.Event()
        beat_s = max(1.0, min(5.0, lock_timeout_s / 4.0))

        def _beat():
            while not done.wait(beat_s):
                try:
                    os.utime(lock)
                except OSError:
                    pass

        hb = threading.Thread(target=_beat, daemon=True)
        my_lock_ino: tuple[int, int] | None = None
        try:
            try:
                lst = os.fstat(fd)
                my_lock_ino = (int(lst.st_dev), int(lst.st_ino))
            except OSError:
                my_lock_ino = None
            os.write(fd, f"{os.getpid()}\n".encode())
            os.close(fd)
            hb.start()
            bundle, saw_invalid = _try_valid()
            if bundle is not None:
                return bundle
            arrays, meta = builder()
            if arrays is None:
                return None
            if not write_mmap(p, key, arrays, meta=meta, overwrite=saw_invalid):
                return None
            bundle, _ = _try_valid()
            return bundle
        finally:
            done.set()
            if hb.is_alive():
                hb.join(timeout=1.0)
            for attempt in range(5):
                try:
                    if my_lock_ino is not None:
                        cur = lock.stat()
                        if (int(cur.st_dev), int(cur.st_ino)) != my_lock_ino:
                            break  # successor took over the lock; do not unlink its file
                    lock.unlink()
                    break
                except FileNotFoundError:
                    break
                except PermissionError:
                    if attempt == 4:
                        break
                    time.sleep(0.01)
                except OSError:
                    break
