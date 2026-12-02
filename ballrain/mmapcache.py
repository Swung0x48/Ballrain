"""Cross-platform atomic read-only shared mmap cache for static NumPy array bundles.

Stores a bundle of read-only NumPy arrays + JSON metadata in a single self-contained binary file
(`<name>.mmap.bin`) with 64-byte-aligned array payloads, published atomically via sibling temp file +
`os.replace`, and mapped via `mmap.mmap(..., access=mmap.ACCESS_READ)` (`MAP_SHARED | PROT_READ` on
POSIX, `FILE_MAP_READ` on Windows).

All worker processes on the same host share one physical kernel page-cache copy (`Shared_Clean`)
instead of privately decompressing `.npz` / rebuilding static geometry into per-process `Private_Dirty`
heap pages. Set `BALLRAIN_NO_MMAP=1` to disable mmap sharing cleanly.
"""
from __future__ import annotations

import json
import math
import mmap
import os
import struct
import threading
import uuid
from pathlib import Path

import numpy as np

MAGIC = b"BRMMAP01"
FORMAT_VERSION = 1
ALIGN = 64
MAX_HEADER_BYTES = 16 << 20  # 16 MiB sanity cap on JSON header
_HDR_PREFIX = struct.Struct("<8sQ")


def mmap_disabled() -> bool:
    return bool(os.environ.get("BALLRAIN_NO_MMAP"))


def _align_up(n: int, align: int = ALIGN) -> int:
    rem = n & (align - 1)
    return n if rem == 0 else n + (align - rem)


class MmapBundle:
    """Read-only NumPy array views backed by a single shared read-only `mmap.mmap`."""

    __slots__ = ("arrays", "meta", "key", "path", "_mm")

    def __init__(self, arrays: dict[str, np.ndarray], meta: dict, key: str, path: Path, mm: mmap.mmap | None):
        self.arrays = arrays
        self.meta = meta
        self.key = key
        self.path = path
        self._mm = mm

    def close(self) -> None:
        """Drop array references and close the underlying mapping when no external views remain."""
        self.arrays.clear()
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                # External ndarray views still hold a reference to `mm`; Python closes it once GC'd.
                pass


def load_mmap(path: str | os.PathLike, expected_key: str | None = None) -> MmapBundle | None:
    """Map an existing `.mmap.bin` read-only (`MAP_SHARED`) and return an `MmapBundle`, or `None` if
    missing, corrupt, truncated, or key-mismatched."""
    p = Path(path)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(p, flags)
    except OSError:
        return None
    mm: mmap.mmap | None = None
    try:
        st = os.fstat(fd)
        file_size = st.st_size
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
    try:
        magic, hdr_len = _HDR_PREFIX.unpack_from(mm, 0)
        if magic != MAGIC or hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
            raise ValueError("bad mmap header")
        hdr_end = _HDR_PREFIX.size + hdr_len
        if hdr_end > file_size:
            raise ValueError("truncated mmap header")
        hdr = json.loads(bytes(mm[_HDR_PREFIX.size:hdr_end]).decode("utf-8"))
        if not isinstance(hdr, dict) or hdr.get("version") != FORMAT_VERSION:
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
                arr = np.ndarray(shape, dtype=dt, buffer=mm, offset=offset)
                arr.flags.writeable = False
            arrays[name] = arr
        return MmapBundle(arrays=arrays, meta=meta, key=key, path=p, mm=mm)
    except Exception:  # noqa: BLE001 - corrupt/stale cache must fall back cleanly
        arrays.clear()
        try:
            mm.close()
        except (OSError, BufferError):
            pass
        return None


def write_mmap(path: str | os.PathLike, key: str, arrays: dict[str, np.ndarray],
               meta: dict | None = None) -> bool:
    """Atomically write `arrays` + `meta` to `path` (`<name>.mmap.bin`). Returns True on success
    (or when a concurrent writer already published `path`), False on unwritable / I/O error."""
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

    # Two-pass header sizing so header JSON includes exact final offsets and `total_bytes`.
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
                # Zero-copy raw byte view (handles 0-D scalars and N-D arrays alike)
                mv = memoryview(arr.reshape(-1)).cast("B")
                f.write(mv)
                pos += nb
            if pos < total_bytes:
                f.write(zeros[:total_bytes - pos])
            f.flush()
        try:
            os.replace(tmp, p)
            return True
        except PermissionError:
            # Windows: another process already published and mmap'd this exact content-addressed file.
            return p.is_file()
    except OSError:
        return False
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def ensure_mmap(path: str | os.PathLike, key: str, arrays: dict[str, np.ndarray],
                meta: dict | None = None) -> MmapBundle | None:
    """Load `path` if valid for `key`, else atomically publish `arrays` and map it read-only."""
    if mmap_disabled():
        return None
    bundle = load_mmap(path, expected_key=key)
    if bundle is not None:
        return bundle
    if not write_mmap(path, key, arrays, meta=meta):
        return None
    return load_mmap(path, expected_key=key)
