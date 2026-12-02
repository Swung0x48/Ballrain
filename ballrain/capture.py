"""Receiving the game's own picture from BallrainIO >= 0.3.3 (BALLRAIN_CAPTURE, BallrainIO/src/Capture.cpp).

The mod reads back its back buffer after every game frame that passes a 1/fps game-time step and writes it to a
named pipe this module serves (Windows, ctypes). Each record: a 48-byte header (see Capture.cpp) and the pixels.
`CaptureServer` accepts one connection in a thread and hands every record to a sink; `FfmpegSink` turns the
records into a video with the ffmpeg of imageio-ffmpeg (each record written `repeat` times, so the video runs at
game speed) and keeps a sidecar of (video frame, game frame, game time).

Nothing here reads the screen: the only input is what the mod sends.
"""
from __future__ import annotations

import ctypes
import json
import os
import struct
import subprocess
import sys
import threading
import time
import uuid
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<4s9Id")
assert HEADER.size == 48
MAGIC = b"BRVF"
CAPTURE_VARS = ("BALLRAIN_CAPTURE", "BALLRAIN_CAPTURE_FPS", "BALLRAIN_CAPTURE_TAIL")
AUDIO_VARS = ("BALLRAIN_PACE_REALTIME", "BALLRAIN_AUDIO_SYNC")
AUDIOCAP_EXE = Path(__file__).resolve().parents[1] / "runtime" / "audiocap" / "proc_audio_cap.exe"

PIPE_ACCESS_INBOUND = 0x00000001
PIPE_TYPE_BYTE = 0x0
PIPE_WAIT = 0x0
ERROR_PIPE_CONNECTED = 535
ERROR_BROKEN_PIPE = 109
INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                      wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID]
    _k32.CreateNamedPipeW.restype = wintypes.HANDLE
    _k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    _k32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
    _k32.ReadFile.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                              wintypes.LPVOID]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                 wintypes.DWORD, wintypes.HANDLE]
    _k32.CreateFileW.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.GetCurrentProcess.argtypes = []
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                            ctypes.POINTER(ctypes.c_size_t)]
    _k32.GetProcessAffinityMask.restype = wintypes.BOOL
    _k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    _k32.SetProcessAffinityMask.restype = wintypes.BOOL
    _k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.SetPriorityClass.restype = wintypes.BOOL
    _k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    _k32.CreateEventW.restype = wintypes.HANDLE
    _k32.SetEvent.argtypes = [wintypes.HANDLE]
    _k32.SetEvent.restype = wintypes.BOOL
    _k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.TerminateProcess.restype = wintypes.BOOL
    _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _k32.WaitForSingleObject.restype = wintypes.DWORD


@dataclass
class Frame:
    frame: int  # game frames played when this picture was drawn
    repeat: int  # video frames it stands for
    width: int
    height: int
    pitch: int
    bpp: int
    masks: tuple
    game_ms: float
    pixels: bytes

    def bgr0(self) -> np.ndarray:
        """(height, width, 4) uint8 in B, G, R, X byte order (32-bit X8R8G8B8 back buffer)."""
        if self.bpp != 32 or self.masks != (0xFF0000, 0xFF00, 0xFF):
            raise ValueError(f"unsupported back buffer format: {self.bpp} bpp, masks {self.masks}")
        a = np.frombuffer(self.pixels, np.uint8).reshape(self.height, self.pitch)
        return a[:, : self.width * 4].reshape(self.height, self.width, 4)


class CaptureServer:
    """One inbound named pipe; `sink(frame)` is called from the reader thread for every record."""

    def __init__(self, sink, name: str | None = None, buf: int = 8 << 20):
        self.name = name or f"ballrain-capture-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.path = rf"\\.\pipe\{self.name}"
        self.sink = sink
        self.error: str | None = None
        self.records = 0
        self.connected = threading.Event()
        self._h = _k32.CreateNamedPipeW(self.path, PIPE_ACCESS_INBOUND, PIPE_TYPE_BYTE | PIPE_WAIT, 1, 0, buf, 0, None)
        if self._h == INVALID_HANDLE_VALUE:
            raise OSError(ctypes.get_last_error(), f"CreateNamedPipe {self.path}")
        self._closed = False
        self._t = threading.Thread(target=self._run, name="capture-reader", daemon=True)
        self._t.start()

    def _read(self, n: int) -> bytes | None:
        out = bytearray(n)
        view = (ctypes.c_char * n).from_buffer(out)
        got = 0
        while got < n:
            done = wintypes.DWORD()
            ok = _k32.ReadFile(self._h, ctypes.byref(view, got), min(n - got, 4 << 20), ctypes.byref(done), None)
            if not ok or done.value == 0:
                err = ctypes.get_last_error()
                if got == 0 and err in (ERROR_BROKEN_PIPE, 0):
                    return None
                raise OSError(err, f"pipe read ({got}/{n} bytes)")
            got += done.value
        return bytes(out)

    def _run(self):
        try:
            if not _k32.ConnectNamedPipe(self._h, None) and ctypes.get_last_error() != ERROR_PIPE_CONNECTED:
                if self._closed:
                    return
                raise OSError(ctypes.get_last_error(), "ConnectNamedPipe")
            self.connected.set()
            while True:
                hb = self._read(HEADER.size)
                if hb is None:
                    return
                magic, frame, repeat, w, h, pitch, bpp, rm, gm, bm, ms = HEADER.unpack(hb)
                if magic != MAGIC or not (0 < w <= 8192 and 0 < h <= 8192 and pitch >= w * bpp // 8):
                    raise ValueError(f"bad capture record header {hb[:16]!r}")
                px = self._read(h * pitch)
                if px is None:
                    raise ValueError("capture stream ended inside a record")
                self.records += 1
                self.sink(Frame(frame, repeat, w, h, pitch, bpp, (rm, gm, bm), ms, px))
        except Exception as e:  # noqa: BLE001  reported by join()
            self.error = f"{type(e).__name__}: {e}"
            # nobody reads the pipe any more: disconnect it, so the game's next write fails at once and the mod turns
            # its capture off, instead of the game blocking on a full pipe until the observation timeout
            if self.connected.is_set():
                _k32.DisconnectNamedPipe(self._h)

    def join(self, timeout: float | None = None) -> bool:
        self._t.join(timeout)
        return not self._t.is_alive()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if not self.connected.is_set():  # unblock ConnectNamedPipe: connect and drop a client ourselves
            h = _k32.CreateFileW(self.path, 0x40000000, 0, None, 3, 0, None)  # GENERIC_WRITE, OPEN_EXISTING
            if h != INVALID_HANDLE_VALUE:
                _k32.CloseHandle(h)
        self._t.join(10)
        _k32.CloseHandle(self._h)


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


IDLE_PRIORITY_CLASS = 0x40
BELOW_NORMAL_PRIORITY_CLASS = 0x4000
NORMAL_PRIORITY_CLASS = 0x20

_NVENC_CACHE: dict[int, bool] = {}


def low_priority_flags(idle: bool = True) -> int:
    if sys.platform != "win32":
        return 0
    return (IDLE_PRIORITY_CLASS if idle else BELOW_NORMAL_PRIORITY_CLASS) | subprocess.CREATE_NO_WINDOW


def process_priority_flags(priority: str = "normal") -> int:
    """Windows creationflags for capture/encode helpers: Normal by default so training workers do not starve encoding."""
    if sys.platform != "win32":
        return 0
    p = (priority or "normal").strip().lower()
    cls = {
        "normal": NORMAL_PRIORITY_CLASS,
        "below_normal": BELOW_NORMAL_PRIORITY_CLASS,
        "idle": IDLE_PRIORITY_CLASS,
    }.get(p, NORMAL_PRIORITY_CLASS)
    return cls | subprocess.CREATE_NO_WINDOW


def nvenc_available(gpu: int = 0) -> bool:
    """Probe once whether bundled ffmpeg can encode H.264 via h264_nvenc on the requested GPU (default GPU 0)."""
    gpu = int(gpu)
    if gpu in _NVENC_CACHE:
        return _NVENC_CACHE[gpu]
    try:
        r = subprocess.run(
            [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=c=black:s=256x144:r=30:d=0.1", "-frames:v", "1",
             "-c:v", "h264_nvenc", "-gpu", str(gpu), "-preset", "p5", "-pix_fmt", "yuv420p",
             "-f", "null", "-"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15.0,
            creationflags=process_priority_flags("normal"),
        )
        ok = (r.returncode == 0)
    except Exception:
        ok = False
    _NVENC_CACHE[gpu] = ok
    return ok


def video_encode_args(*, crf: int = 24, maxrate: str = "1400k", bufsize: str = "2800k",
                      fps: float | None = None, preset: str = "fast", threads: int = 6,
                      encoder: str = "auto", nvenc_gpu: int = 0) -> tuple[str, list[str]]:
    """Build ffmpeg H.264 video codec flags: prefers dedicated h264_nvenc (GPU 0) when available, else fast libx264."""
    enc_pref = (os.environ.get("BALLRAIN_VIDEO_ENCODER") or encoder or "auto").strip().lower()
    gpu = int(os.environ.get("BALLRAIN_NVENC_GPU", str(nvenc_gpu)))
    use_nvenc = (enc_pref == "nvenc") or (enc_pref == "auto" and nvenc_available(gpu))
    if use_nvenc:
        args = [
            "-c:v", "h264_nvenc", "-gpu", str(gpu), "-preset", "p5",
            "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
            "-maxrate", maxrate, "-bufsize", bufsize,
            "-profile:v", "high", "-pix_fmt", "yuv420p",
        ]
        if fps is not None:
            args += ["-r", f"{fps:g}"]
        return "h264_nvenc", args
    args = [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-maxrate", maxrate, "-bufsize", bufsize,
        "-profile:v", "high", "-pix_fmt", "yuv420p",
    ]
    if fps is not None:
        args += ["-r", f"{fps:g}"]
    args += ["-threads", str(threads)]
    return "libx264", args


class FfmpegSink:
    """Raw BGR0 records -> an intermediate video (fast, near-lossless H.264) + sidecar json.

    The intermediate keeps the capture cheap for the game (the pipe never waits on a slow encoder); the published
    files are encoded from it afterwards (`encode_final`)."""

    def __init__(self, out: Path, fps: float = 60.0, crf: int = 12, threads: int = 4):
        self.out = Path(out)
        self.fps = fps
        self.crf = crf
        self.threads = threads
        self.proc: subprocess.Popen | None = None
        self.size = None
        self.video_frames = 0
        self.rows: list = []  # [first video frame, repeat, game frame, game ms]
        self.first_png: Path | None = None

    def __call__(self, f: Frame):
        if self.proc is None:
            self.size = (f.width, f.height)
            self.proc = subprocess.Popen(
                [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr0",
                 "-s", f"{f.width}x{f.height}", "-r", f"{self.fps:g}", "-i", "-", "-an", "-c:v", "libx264",
                 "-preset", "ultrafast", "-crf", str(self.crf), "-pix_fmt", "yuv420p", "-threads", str(self.threads),
                 str(self.out)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                creationflags=process_priority_flags("normal"))
        elif (f.width, f.height) != self.size:
            raise ValueError(f"capture size changed from {self.size} to {(f.width, f.height)}")
        img = np.ascontiguousarray(f.bgr0()).tobytes()
        self.rows.append([self.video_frames, f.repeat, f.frame, round(f.game_ms, 4)])
        for _ in range(f.repeat):
            self.proc.stdin.write(img)
        self.video_frames += f.repeat

    def close(self) -> dict:
        err = ""
        if self.proc is not None:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode("utf-8", "replace")
            self.proc.wait()
        info = {"fps": self.fps, "size": self.size, "video_frames": self.video_frames, "records": len(self.rows),
                "rows": self.rows, "ffmpeg_exit": None if self.proc is None else self.proc.returncode,
                "ffmpeg_err": err[-2000:]}
        return info


def _parse_bitrate_k(bitrate: str | int | float) -> int:
    """Parse an ffmpeg bitrate string such as '128k', '192K', '1M', or '128000' into integer kbit/s."""
    if isinstance(bitrate, (int, float)):
        v = float(bitrate)
        return max(0, int(round(v / 1000.0)) if v >= 10000.0 else int(round(v)))
    s = str(bitrate).strip().lower()
    if not s:
        return 0
    if s.endswith("k"):
        return max(0, int(round(float(s[:-1]))))
    if s.endswith("m"):
        return max(0, int(round(float(s[:-1]) * 1000.0)))
    v = float(s)
    return max(0, int(round(v / 1000.0)) if v >= 1000.0 else int(round(v)))


def maxrate_for(duration_s: float, *, limit_mb: float = 60.0, ceiling_k: int = 3600,
                audio_bitrate_k: int = 0) -> str:
    """An x264 -maxrate that keeps a clip of this length under limit_mb MiB (the dashboard serves media up to 64 MiB),
    at most ceiling_k kbit/s (enough for 1080p at crf 24). When audio_bitrate_k > 0, subtracts the audio bitrate plus
    16 kbit/s mux overhead so video + audio stays under limit_mb MiB even on long clips."""
    total_k = int(limit_mb * 8 * 1048.576 / max(float(duration_s), 1.0))
    if audio_bitrate_k > 0:
        video_k = total_k - int(audio_bitrate_k) - 16
        if video_k < 120:
            raise ValueError(
                f"duration {duration_s:.1f}s with {audio_bitrate_k}k audio cannot fit in {limit_mb:.1f} MiB "
                f"(video budget {video_k}k < 120k floor)"
            )
        return f"{min(video_k, ceiling_k)}k"
    return f"{max(min(total_k, ceiling_k), 300)}k"


def encode_final(src: Path, dst: Path, *, fps: float = 60.0, crf: int = 26, maxrate: str = "1400k",
                 threads: int = 6, preset: str = "fast", priority: str = "normal",
                 encoder: str = "auto", nvenc_gpu: int = 0, vf: str | None = None,
                 timeout: float = 3 * 3600, audio_wav: Path | None = None,
                 audio_bitrate: str = "128k") -> None:
    """The published file: H.264 high, yuv420p, faststart, capped bitrate; Normal priority by default.
    Uses h264_nvenc (GPU 0) when available with automatic fallback to fast libx264 (e.g. tiny frames or no NVENC).
    When `audio_wav` is given, muxes 48 kHz stereo AAC alongside the video stream (instead of `-an`)."""
    bufsize = f"{max(int(maxrate[:-1]) * 2, 2800)}k" if maxrate.endswith("k") and maxrate[:-1].isdigit() else "2800k"
    flags = process_priority_flags(priority)

    def _run_enc(enc_mode: str) -> subprocess.CompletedProcess:
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
        if audio_wav is not None:
            cmd += ["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0"]
        else:
            cmd += ["-an"]
        chosen, v_args = video_encode_args(
            crf=crf, maxrate=maxrate, bufsize=bufsize, fps=fps,
            preset=preset, threads=threads, encoder=enc_mode, nvenc_gpu=nvenc_gpu,
        )
        cmd += v_args
        if audio_wav is not None:
            cmd += ["-af", "apad", "-c:a", "aac", "-b:a", audio_bitrate, "-ac", "2", "-ar", "48000", "-shortest"]
        cmd += ["-movflags", "+faststart"]
        if vf:
            cmd += ["-vf", vf]
        r = subprocess.run(cmd + [str(dst)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=timeout, creationflags=flags)
        return chosen, r

    chosen, r = _run_enc(encoder)
    if r.returncode != 0 and chosen == "h264_nvenc" and (os.environ.get("BALLRAIN_VIDEO_ENCODER") or encoder).strip().lower() == "auto":
        _, r = _run_enc("libx264")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg exit {r.returncode}: {r.stderr[-800:]}")


def mux_audio(video_mp4: Path, audio_wav: Path, dst_mp4: Path, *, audio_bitrate: str = "128k",
              priority: str = "normal", timeout: float = 600.0) -> Path:
    """Stream-copy H.264 video and mux synced 48 kHz stereo AAC audio into a faststart MP4."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_mp4), "-i", str(audio_wav),
           "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", "apad", "-c:a", "aac", "-b:a", audio_bitrate,
           "-ac", "2", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(dst_mp4)]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout,
                       creationflags=process_priority_flags(priority))
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg mux exit {r.returncode}: {r.stderr[-800:]}")
    return dst_mp4


def align_audio_wav(raw_wav: Path, cap_meta: dict, sync_meta: dict, target_dur_s: float, out_wav: Path) -> dict:
    """Trim/pad/drift-correct a 16-bit PCM WAV captured by proc_audio_cap.exe using QPC sync metadata so
    sample 0 aligns to game_ms == 0 (start of video) and length matches target_dur_s exactly."""
    import math
    import wave
    if not (math.isfinite(float(target_dur_s)) and float(target_dur_s) > 0.0):
        raise ValueError(f"target_dur_s must be positive and finite, got {target_dur_s!r}")
    with wave.open(str(raw_wav), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        nframes = w.getnframes()
        if sr <= 0 or nch <= 0:
            raise ValueError(f"invalid WAV format: sr={sr}, ch={nch}")
        if sw != 2:
            raise ValueError(f"expected 16-bit PCM WAV, got {sw * 8}-bit")
        if nframes <= 0:
            raise ValueError(f"empty raw audio WAV: {raw_wav}")
        raw_bytes = w.readframes(nframes)
    pcm = np.frombuffer(raw_bytes, np.int16).reshape(-1, nch)
    if len(pcm) == 0:
        raise ValueError(f"empty raw audio PCM: {raw_wav}")
    qpc_freq = float(sync_meta.get("qpc_freq") or cap_meta.get("qpc_freq") or 10_000_000)
    if not (math.isfinite(qpc_freq) and qpc_freq > 0.0):
        raise ValueError(f"invalid qpc_freq: {qpc_freq!r}")
    qpc_start = int(sync_meta["qpc_start"])
    qpc_first = int(cap_meta.get("qpc_first_sample") or cap_meta["qpc_start"])
    offset_s = (qpc_start - qpc_first) / qpc_freq
    off_n = int(round(offset_s * sr))
    if off_n > 0:
        pcm = pcm[off_n:] if off_n < len(pcm) else np.zeros((0, nch), np.int16)
    elif off_n < 0:
        pcm = np.vstack([np.zeros((-off_n, nch), np.int16), pcm])

    game_ms = float(sync_meta.get("game_ms") or 0.0)
    wall_ms = float(sync_meta.get("wall_ms") or 0.0)
    drift = (wall_ms / game_ms) if (game_ms > 100.0 and wall_ms > 100.0) else 1.0
    if 0.95 <= drift <= 1.05 and abs(drift - 1.0) > 0.001 and len(pcm) > 16:
        new_n = max(1, int(round(len(pcm) / drift)))
        xs = np.linspace(0.0, len(pcm) - 1, new_n, dtype=np.float64)
        idx = np.arange(len(pcm), dtype=np.float64)
        resamp = np.empty((new_n, nch), np.int16)
        for ch in range(nch):
            resamp[:, ch] = np.clip(np.rint(np.interp(xs, idx, pcm[:, ch].astype(np.float64))),
                                    -32768, 32767).astype(np.int16)
        pcm = resamp

    target_n = max(1, int(round(float(target_dur_s) * sr)))
    if len(pcm) > target_n:
        pcm = pcm[:target_n].copy()
        fade = min(int(sr * 0.005), len(pcm))
        if fade > 1:
            ramp = np.linspace(1.0, 0.0, fade, dtype=np.float64)[:, None]
            pcm[-fade:] = np.rint(pcm[-fade:].astype(np.float64) * ramp).astype(np.int16)
    elif len(pcm) < target_n:
        pcm = np.vstack([pcm, np.zeros((target_n - len(pcm), nch), np.int16)])

    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out_wav) + ".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(pcm).tobytes())
    os.replace(tmp, out_wav)

    f64 = pcm.astype(np.float64) / 32768.0
    return {
        "wav": str(out_wav),
        "sample_rate": sr,
        "channels": nch,
        "frames": int(len(pcm)),
        "duration_s": round(len(pcm) / sr, 4),
        "offset_s": round(offset_s, 4),
        "drift_ratio": round(drift, 6),
        "peak": round(float(np.abs(f64).max()) if len(f64) else 0.0, 4),
        "rms": round(float(np.sqrt(np.mean(f64 * f64))) if len(f64) else 0.0, 4),
    }


def _pin_process(pid: int, affinity_mask: int | None, below_normal: bool = True) -> None:
    if sys.platform != "win32" or not pid:
        return
    try:
        hp = _k32.OpenProcess(0x0200, False, int(pid))  # PROCESS_SET_INFORMATION
        if hp:
            try:
                if affinity_mask:
                    proc_mask = ctypes.c_size_t(0)
                    sys_mask = ctypes.c_size_t(0)
                    eff_mask = int(affinity_mask)
                    if _k32.GetProcessAffinityMask(_k32.GetCurrentProcess(), ctypes.byref(proc_mask),
                                                   ctypes.byref(sys_mask)):
                        eff_mask &= int(proc_mask.value)
                    if eff_mask:
                        _k32.SetProcessAffinityMask(hp, ctypes.c_size_t(eff_mask))
                if below_normal:
                    _k32.SetPriorityClass(hp, BELOW_NORMAL_PRIORITY_CLASS)
                else:
                    _k32.SetPriorityClass(hp, NORMAL_PRIORITY_CLASS)
            finally:
                _k32.CloseHandle(hp)
    except Exception:
        pass


def capture_audio_pass(frames, out_dir: Path, *, level: int = 1, copy: str = "video-00", post_frames: int = 0,
                       target_dur_s: float | None = None, route_match: str = "Virtual Audio Cable",
                       affinity_mask: int | None = 0x0FFFFF00, below_normal: bool = False,
                       audiocap_exe: Path | None = None, log=print) -> dict:
    """Run one 1x real-time paced replay pass (BALLRAIN_PACE_REALTIME=1, BALLRAIN_SKIP_RENDER=1) on `copy`
    with audio unmuted (routed to Virtual Audio Cable when present) while proc_audio_cap.exe records strictly
    that Player.exe PID via Win11 Process Loopback, then align the WAV via QPC timestamps."""
    from . import instances, tas
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = Path(audiocap_exe).resolve() if audiocap_exe is not None else AUDIOCAP_EXE.resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"proc_audio_cap.exe missing at {exe}; run tools/audiocap/build.bat")

    frames = np.asarray(frames, tas.FRAME_DTYPE)
    fr_path = out_dir / "audio_frames.bin"
    tas.save_raw(fr_path, frames)
    raw_wav = out_dir / "audio_raw.wav"
    cap_meta_p = out_dir / "audio_cap.json"
    sync_meta_p = out_dir / "audio_sync.json"
    aligned_wav = out_dir / "audio.wav"
    for p in (raw_wav, cap_meta_p, sync_meta_p, aligned_wav):
        if p.exists():
            p.unlink()

    est_s = float(frames["delta"].sum()) / 1000.0 + (
        float(frames["delta"][-1]) * post_frames / 1000.0 if len(frames) and post_frames else 0.0
    )
    max_s = max(est_s + 60.0, 90.0)

    cp = instances.get_copy(copy)
    instances.preflight(cp)
    env = {
        "BALLRAIN_MODE": "replay",
        "BALLRAIN_LEVEL": str(int(level)),
        "BALLRAIN_FRAMES": str(fr_path),
        "BALLRAIN_SKIP_RENDER": "1",
        "BALLRAIN_EXIT": "1",
        "BALLRAIN_PACE_REALTIME": "1",
        "BALLRAIN_AUDIO_SYNC": str(sync_meta_p),
        "BALLRAIN_CAPTURE_TAIL": str(int(post_frames)),
    }
    pid = instances.launch_nofocus(cp, env, visible=False, audio_on=True, keep_focus=False)
    h = None
    cap_proc = None
    stop_ev_h = None
    stop_ev_name = f"Local\\ballrain-audiocap-stop-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    cap_ok = False
    t0 = time.time()
    try:
        h = instances.ProcessHandle(pid, cp.exe)
        _pin_process(pid, affinity_mask, below_normal=below_normal)
        if sys.platform == "win32":
            stop_ev_h = _k32.CreateEventW(None, True, False, stop_ev_name)
        cmd = [str(exe), "--pid", str(pid), "--out", str(raw_wav), "--meta", str(cap_meta_p),
               "--max-s", f"{max_s:.1f}"]
        if stop_ev_h:
            cmd += ["--stop-event", stop_ev_name]
        if route_match:
            cmd += ["--route-match", route_match]
        cap_proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, creationflags=process_priority_flags("below_normal" if below_normal else "normal"),
        )
        _pin_process(cap_proc.pid, affinity_mask, below_normal=below_normal)
        _out, err = cap_proc.communicate(timeout=max_s + 30.0)
        if cap_proc.returncode != 0:
            raise RuntimeError(f"proc_audio_cap failed (exit {cap_proc.returncode}): {err[-400:]}")
        cap_ok = True
    finally:
        if cap_proc is not None:
            try:
                if cap_proc.poll() is None:
                    # Signal graceful stop first so proc_audio_cap's ScopedRouteGuard restores routing on exit.
                    if stop_ev_h:
                        try:
                            _k32.SetEvent(stop_ev_h)
                            cap_proc.wait(timeout=5)
                        except Exception:
                            pass
                    if cap_proc.poll() is None:
                        cap_proc.kill()
                        cap_proc.wait(timeout=5)
            except Exception:
                pass
            finally:
                for stream in (cap_proc.stdout, cap_proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
        if stop_ev_h:
            try:
                _k32.CloseHandle(stop_ev_h)
            except Exception:
                pass
        if h is not None:
            try:
                instances.stop_handle(h, wait_s=5.0 if cap_ok else 0.5)
            except Exception:
                pass
        else:
            # ProcessHandle construction failed after launch: still verify image & terminate pid cleanly.
            try:
                if sys.platform == "win32":
                    img = instances.process_path(pid)
                    if img is not None and instances._norm(img) == instances._norm(cp.exe):
                        hp = _k32.OpenProcess(0x00100001, False, int(pid))  # SYNCHRONIZE | PROCESS_TERMINATE
                        if hp:
                            try:
                                _k32.TerminateProcess(hp, 1)
                                _k32.WaitForSingleObject(hp, 5000)
                            finally:
                                _k32.CloseHandle(hp)
            except Exception:
                pass
            finally:
                instances._LAUNCHED.pop(pid, None)
    if not sync_meta_p.is_file():
        raise RuntimeError(f"BallrainIO did not write audio sync file {sync_meta_p}")
    if not cap_meta_p.is_file() or not raw_wav.is_file():
        raise RuntimeError("proc_audio_cap produced no WAV / metadata")
    cap_meta = json.loads(cap_meta_p.read_text(encoding="utf-8"))
    if cap_meta.get("riff_cap_hit"):
        raise RuntimeError("proc_audio_cap hit 4 GiB WAV RIFF limit; audio truncated")
    sync_meta = json.loads(sync_meta_p.read_text(encoding="utf-8"))
    dur_s = float(target_dur_s) if target_dur_s is not None else float(sync_meta["game_ms"]) / 1000.0
    info = align_audio_wav(raw_wav, cap_meta, sync_meta, dur_s, aligned_wav)
    info.update(wall_s=round(time.time() - t0, 1), routed_ok=bool(cap_meta.get("routed_ok")),
                routed_endpoint=cap_meta.get("routed_endpoint") or "",
                discontinuities=int(cap_meta.get("discontinuity_count") or 0))
    log(f"  audio pass: {info['duration_s']:.2f}s in {info['wall_s']}s, offset {info['offset_s']:+.3f}s, "
        f"drift {info['drift_ratio']:.5f}, peak {info['peak']:.3f}, rms {info['rms']:.4f}")
    return info


def probe_duration(path: Path) -> float | None:
    """Duration in seconds from ffmpeg's own banner (no ffprobe in imageio-ffmpeg)."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                       creationflags=process_priority_flags("normal"))
    import re
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", r.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None


def write_json(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # a reader (the dashboard) holds the file open for a moment
            time.sleep(0.25 * (i + 1))
    os.replace(tmp, path)
