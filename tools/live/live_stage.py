"""Zero-token 24x7 Windows 1920x1080 Live Stage for Official Bilibili Livehime window capture.

Keeps a single permanent 1920x1080 window ("Ballrain Live Stage") alive forever:
  - Left  1440x1080: live 1x realtime retail Ballance backbuffer from hidden Player.exe
                     (BALLRAIN_PACE_REALTIME=1 + BALLRAIN_CAPTURE named pipe + authentic 48 kHz audio!)
  - Right  480x1080: live Chinese AI telemetry panel (keys, 9-way policy heatmap, support-force
                     radar, speed/sector/SR timer, model update, live session win-rate & PB stats!)
  - Smooth 3.5s intermission result card between runs; auto-heals if Player.exe ever exits/stalls.
"""
from __future__ import annotations

import bisect
import ctypes
from datetime import datetime, timedelta, timezone
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from ctypes import wintypes
from pathlib import Path

import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFont

# ---------- Layout & Theme (matching Ballrain Dashboard aesthetic) ----------
W, H = 1920, 1080
GAME_W = 1440
PANEL_W = 480

BG = (11, 13, 20)
CARD = (18, 22, 34)
BORDER = (38, 46, 68)
INK = (238, 234, 222)
MUTED = (146, 152, 168)
AMBER = (245, 179, 66)
AMBER2 = (224, 140, 44)
GOOD = (76, 214, 132)
BAD = (238, 92, 92)
BLUE = (92, 168, 248)
CYAN = (68, 206, 218)
PURPLE = (206, 120, 255)
PURPLE_BG = (36, 20, 52)
GREEN_BG = (16, 36, 26)

# Default SoB splits (s1p4 + r10 best splits) for LiveSplit-style comparison
DEFAULT_SOB_SPLITS = [32.193, 21.886, 14.212, 26.124]
PB_SPLITS = DEFAULT_SOB_SPLITS
DASHBOARD_STATUS_URL = os.environ.get("BALLRAIN_STATUS_URL", "https://ballrain.swung0x48.com/api/status")

# World-action 9-way layout (matches ballrain.env.ARROWS9: 0=none, 1=U, 2=D, 3=L, 4=R, 5=UL, 6=UR, 7=DL, 8=DR)
# Wait: verify exact ARROWS9 ordering: [0, U, D, L, R, UL, UR, DL, DR] -> 3x3 grid cells:
GRID_CELLS = [
    (5, "↖"), (1, "↑"), (6, "↗"),
    (3, "←"), (0, "·"), (4, "→"),
    (7, "↙"), (2, "↓"), (8, "↘"),
]
BALL_NAMES = {0: "木球", 1: "石球", 2: "纸球"}
END_LABELS = {
    "LevelFinish": ("通关成功！", GOOD),
    "BallOff": ("掉落出界", BAD),
    "stall": ("卡死超时", AMBER2),
    "GameOver": ("游戏结束", BAD),
}

# ---------- Named Pipe Capture Server (exact BRVF protocol from Capture.cpp) ----------
HEADER = struct.Struct("<4s9Id")
MAGIC = b"BRVF"
PIPE_ACCESS_INBOUND = 0x00000001
PIPE_TYPE_BYTE = 0x0
PIPE_WAIT = 0x0
ERROR_PIPE_CONNECTED = 535
ERROR_BROKEN_PIPE = 109
INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateNamedPipeW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
]
_k32.CreateNamedPipeW.restype = wintypes.HANDLE
_k32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
_k32.DisconnectNamedPipe.argtypes = [wintypes.HANDLE]
_k32.ReadFile.argtypes = [
    wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CreateFileW.argtypes = [
    wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
    wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
]
_k32.CreateFileW.restype = wintypes.HANDLE


class LivePipeReceiver:
    """Receives live 1440x1080 BGR0 frames from BallrainIO over a local Windows named pipe."""

    def __init__(self, buf: int = 8 << 20):
        self.name = f"ballrain-live-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.path = rf"\\.\pipe\{self.name}"
        self._h = _k32.CreateNamedPipeW(
            self.path, PIPE_ACCESS_INBOUND, PIPE_TYPE_BYTE | PIPE_WAIT, 1, 0, buf, 0, None
        )
        if self._h == INVALID_HANDLE_VALUE:
            raise OSError(ctypes.get_last_error(), f"CreateNamedPipe {self.path}")
        self.lock = threading.Lock()
        self.latest_rgb: bytes | None = None
        self.latest_size: tuple[int, int] = (GAME_W, H)
        self.latest_frame: int = 0
        self.latest_ms: float = 0.0
        self.frame_seq: int = 0
        self.last_rx_time: float = 0.0
        self.done = threading.Event()
        self.connected = threading.Event()
        self.error: str | None = None
        self._closed = False
        self._t = threading.Thread(target=self._run, daemon=True)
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
                raise OSError(err, f"pipe read ({got}/{n})")
            got += done.value
        return bytes(out)

    def _run(self):
        try:
            if not _k32.ConnectNamedPipe(self._h, None) and ctypes.get_last_error() != ERROR_PIPE_CONNECTED:
                if self._closed:
                    return
                raise OSError(ctypes.get_last_error(), "ConnectNamedPipe")
            self.connected.set()
            while not self._closed:
                hb = self._read(HEADER.size)
                if hb is None:
                    return
                magic, gframe, _rep, w, h, pitch, bpp, rm, gm, bm, ms = HEADER.unpack(hb)
                if magic != MAGIC or bpp != 32 or not (0 < w <= 4096 and 0 < h <= 4096):
                    raise ValueError(f"bad BRVF header w={w} h={h} bpp={bpp}")
                px = self._read(h * pitch)
                if px is None:
                    return
                # BGR0 -> contiguous RGB bytes for pygame.image.frombuffer
                arr = np.frombuffer(px, np.uint8).reshape(h, pitch)[:, : w * 4].reshape(h, w, 4)
                rgb = np.ascontiguousarray(arr[:, :, 2::-1]).tobytes()
                with self.lock:
                    self.latest_rgb = rgb
                    self.latest_size = (w, h)
                    self.latest_frame = gframe
                    self.latest_ms = ms
                    self.frame_seq += 1
                    self.last_rx_time = time.monotonic()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            if self.connected.is_set():
                try:
                    _k32.DisconnectNamedPipe(self._h)
                except Exception:
                    pass
        finally:
            self.done.set()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if not self.connected.is_set():
            h = _k32.CreateFileW(self.path, 0x40000000, 0, None, 3, 0, None)
            if h != INVALID_HANDLE_VALUE:
                _k32.CloseHandle(h)
        self._t.join(5)
        try:
            _k32.CloseHandle(self._h)
        except Exception:
            pass


# Exact input-block grouping from tools/dashboard/overlay.py ("全部输入（按块；橙 = 正，蓝 = 负）")
OBS_GROUPS = [
    ("球与运动", ("ball_type", "speed", "vel_cam", "vel_path", "ang_vel_cam", "ang_vel", "spin", "ball")),
    ("相机", ("cam_yaw", "cam_sin_cos", "cam_pitch", "path_tangent_cam", "camera")),
    ("接触", ("contacts", "contact_agg", "geom_contact")),
    ("接触方向", ("contact_dir", "contact_normals")),
    ("接触压力", ("pressure", "pressure_agg")),
    ("边缘与轨道", ("rails_lr", "rail_lr", "fan", "edges")),
    ("地形高度", ("heights", "height_grid", "height_hit", "depth_margin")),
    ("路线", ("waypoints", "far_waypoints", "ref_speed", "route", "progress")),
    ("活动物体", ("bodies", "mechanisms")),
    ("计数", ("lives", "points", "sr_s", "sector", "cps", "followers")),
    ("可达性", ("reach", "reach_mechanisms")),
    ("分数球", ("pickups", "pickup")),
]


class DashboardPoller:
    """Background daemon polling https://ballrain.swung0x48.com/api/status for latest progress & PB."""

    def __init__(self, url: str, cache_path: Path, interval_s: float = 60.0):
        self.url = url
        self.cache_path = cache_path
        self.interval_s = interval_s
        self.lock = threading.Lock()
        cached = _load_json(cache_path, {})
        self.latest_report: dict | None = cached.get("report") if isinstance(cached, dict) else None
        self.highlight: dict | None = cached.get("highlight") if isinstance(cached, dict) else None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _fetch_once(self) -> None:
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BallrainLive/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        reports = data.get("reports") or []
        rep = reports[0] if isinstance(reports, list) and reports else None
        hl = data.get("highlight") if isinstance(data.get("highlight"), dict) else None
        with self.lock:
            if rep is not None:
                self.latest_report = rep
            if hl is not None:
                self.highlight = hl
        try:
            _save_json(self.cache_path, {"report": self.latest_report, "highlight": self.highlight})
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._fetch_once()
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def snapshot(self) -> tuple[dict | None, dict | None]:
        with self.lock:
            return self.latest_report, self.highlight

    def close(self) -> None:
        self._stop.set()


# ---------- Right-Side 480x1080 AI Live Telemetry Panel ----------
class LivePanelRenderer:
    def __init__(self):
        font_reg = r"C:\Windows\Fonts\msyh.ttc"
        font_bold = r"C:\Windows\Fonts\msyhbd.ttc"
        if not Path(font_bold).is_file():
            font_bold = font_reg
        font_mono = r"C:\Windows\Fonts\consola.ttf"
        font_mono_bold = r"C:\Windows\Fonts\consolab.ttf"
        if not Path(font_mono).is_file():
            font_mono = font_reg
        if not Path(font_mono_bold).is_file():
            font_mono_bold = font_bold
        self.f = {s: ImageFont.truetype(font_reg, s) for s in (11, 12, 13, 15, 17, 19, 22)}
        self.fb = {s: ImageFont.truetype(font_bold, s) for s in (12, 13, 14, 15, 17, 19, 20, 22, 24, 30, 36, 38, 52)}
        self.fm = {s: ImageFont.truetype(font_mono, s) for s in (12, 13, 14)}
        self.fmb = {s: ImageFont.truetype(font_mono_bold, s) for s in (13, 14, 15)}

    def _card(self, d: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int):
        d.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=CARD, outline=BORDER, width=1)

    def _wrap_text(self, d: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont,
                   max_w: int, max_lines: int) -> list[str]:
        s = " ".join(str(text or "").split())
        if not s:
            return []
        lines: list[str] = []
        cur = ""
        for ch in s:
            cand = cur + ch
            if d.textlength(cand, font=font) <= max_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = ch
                if len(lines) >= max_lines:
                    break
        if len(lines) < max_lines and cur:
            lines.append(cur)
        elif len(lines) == max_lines and cur:
            # Truncate last line with ellipsis if remaining chars exist
            last = lines[-1]
            while last and d.textlength(last + "…", font=font) > max_w:
                last = last[:-1]
            lines[-1] = last + "…"
        return lines

    def _draw_obs_strips(self, d: ImageDraw.ImageDraw, x0: int, y0: int, R: int, y_max: int,
                         obs_vec: np.ndarray | None, layout: list | None):
        n_obs = len(obs_vec) if obs_vec is not None else 349
        d.text((x0, y0), "全部输入（按块；橙 = 正，蓝 = 负）", font=self.fb[14], fill=INK)
        d.text((R, y0 + 1), f"每步 {n_obs} 个数", font=self.f[12], fill=MUTED, anchor="ra")
        if obs_vec is None or not layout:
            d.text((x0, y0 + 36), "等待模型观测流…", font=self.f[13], fill=MUTED)
            return
        # Slice obs_vec by layout blocks
        B: dict[str, np.ndarray] = {}
        off = 0
        for nm, k in layout:
            k = int(k)
            if off + k <= len(obs_vec):
                B[str(nm)] = obs_vec[off:off + k]
            off += k
        used: set[str] = set()
        rows: list[tuple[str, np.ndarray]] = []
        for lab, names in OBS_GROUPS:
            parts = [B[nm] for nm in names if nm in B]
            used.update(nm for nm in names if nm in B)
            if parts:
                rows.append((lab, np.concatenate(parts)))
        rest = [B[nm] for nm in B if nm not in used]
        if rest:
            rows.append(("其他", np.concatenate(rest)))
        if not rows:
            return
        y = y0 + 22
        wmax = R - x0 - 94
        gap = 2 if ((y_max - y) // max(len(rows), 1) < 14) else 3
        rh = max(9, min(17, (y_max - y) // max(len(rows), 1) - gap))
        for lab, v in rows:
            d.text((x0, y + rh / 2), lab, font=self.f[12], fill=MUTED, anchor="lm")
            d.text((x0 + 88, y + rh / 2), str(len(v)), font=self.f[11], fill=(110, 108, 98), anchor="rm")
            cw = wmax / max(len(v), 1)
            xx = x0 + 94
            for j, q in enumerate(v):
                qf = max(-1.0, min(1.0, float(q)))
                base = AMBER if qf >= 0 else BLUE
                a = abs(qf) ** 0.6
                col = (int(16 + (base[0] - 16) * a), int(16 + (base[1] - 16) * a), int(16 + (base[2] - 16) * a))
                x_l = xx + j * cw
                x_r = xx + (j + 1) * cw - (1 if cw >= 3 else 0)
                if x_r < x_l + 1:
                    x_r = x_l + 1
                d.rectangle([x_l, y, x_r, y + rh], fill=col)
            y += rh + gap

    def render(self, *, meta: dict | None, step: list | None, obs_vec: np.ndarray | None,
               gframe: int, stats: dict, pb_info: dict, cp_times: list[float] | None = None,
               latest_report: dict | None = None, train_rate: dict | None = None,
               status_text: str = "") -> pygame.Surface:
        im = Image.new("RGB", (PANEL_W, H), BG)
        d = ImageDraw.Draw(im)
        pad = 14
        R = PANEL_W - pad

        # 1. Header LIVE badge & Model version
        self._card(d, pad, 8, R, 84)
        d.rounded_rectangle([pad + 12, 15, pad + 80, 36], radius=6, fill=(210, 44, 54))
        d.text((pad + 46, 25), "LIVE", font=self.fb[14], fill=(255, 255, 255), anchor="mm")
        d.text((pad + 90, 15), "Ballrain AI · 第 1 关 HS 实跑", font=self.fb[17], fill=INK)
        upd = (meta or {}).get("update") or pb_info.get("update") or 0
        seq = (meta or {}).get("seq") or 0
        d.text((pad + 14, 41), f"当前模型: 主线最新 u{upd:,} (全真实随机局)", font=self.f[15], fill=AMBER)
        d.text((pad + 14, 61), f"第 #{seq} 局 · {status_text or '实机 1× 原速演绎中'}", font=self.f[13], fill=MUTED)

        # 2. Live SR Timer + Live S1/S2/S3/S4 SoB Comparison Table + Progress
        self._card(d, pad, 90, R, 302)
        sr_s = step[10] if step else 0.0
        sector = step[6] if step else 1
        speed = step[7] if step else 0.0
        btype = step[8] if step else 0
        s_now = step[9] if step else 0.0
        pct = min(100.0, max(0.0, s_now / 2397.7 * 100.0))

        cps = cp_times or []
        t_cp1 = cps[0] if len(cps) >= 1 else None
        t_cp2 = cps[1] if len(cps) >= 2 else None
        t_cp3 = cps[2] if len(cps) >= 3 else None
        best_sp = list(stats.get("best_splits") or [None, None, None, None])
        while len(best_sp) < 4:
            best_sp.append(None)
        sob_ref = [
            float(best_sp[i]) if (best_sp[i] is not None and float(best_sp[i]) > 5.0) else DEFAULT_SOB_SPLITS[i]
            for i in range(4)
        ]
        sob_sum = sum(sob_ref)

        d.text((pad + 14, 96), f"实时 SR 计时  ·  SoB {sob_sum:.2f}s", font=self.f[13], fill=MUTED)
        d.text((R - 14, 96), f"第 {sector} 小节 · {BALL_NAMES.get(btype, '木球')}", font=self.fb[15], fill=CYAN, anchor="ra")
        mins = int(sr_s // 60)
        secs = sr_s - mins * 60
        d.text((pad + 14, 112), f"{mins:02d}:{secs:06.3f}", font=self.fb[36], fill=AMBER)
        d.text((R - 14, 125), f"速度 {speed:4.1f}", font=self.fb[20], fill=INK, anchor="ra")

        # 4-row LiveSplit-style S1-S4 SoB comparison table
        d.text((36, 158), "小节", font=self.f[11], fill=MUTED)
        d.text((200, 158), "本局", font=self.f[11], fill=MUTED, anchor="ra")
        d.text((271, 158), "最佳 SoB", font=self.f[11], fill=MUTED, anchor="ma")
        d.text((444, 158), "差值", font=self.f[11], fill=MUTED, anchor="ra")

        row_states: list[tuple[str, float]] = []
        if step is None:
            row_states = [("pending", 0.0) for _ in range(4)]
        else:
            # #1
            if sector > 1 and t_cp1 is not None:
                row_states.append(("done", t_cp1))
            else:
                row_states.append(("running", sr_s))
            # #2
            if sector < 2 or t_cp1 is None:
                row_states.append(("pending", 0.0))
            elif sector > 2 and t_cp2 is not None:
                row_states.append(("done", max(0.0, t_cp2 - t_cp1)))
            else:
                row_states.append(("running", max(0.0, sr_s - t_cp1)))
            # #3
            if sector < 3 or t_cp2 is None:
                row_states.append(("pending", 0.0))
            elif sector > 3 and t_cp3 is not None:
                row_states.append(("done", max(0.0, t_cp3 - t_cp2)))
            else:
                row_states.append(("running", max(0.0, sr_s - t_cp2)))
            # #4
            if sector < 4 or t_cp3 is None:
                row_states.append(("pending", 0.0))
            else:
                v4 = max(0.0, sr_s - t_cp3)
                if meta and meta.get("finished") and step[9] >= 2394.0:
                    row_states.append(("done", v4))
                else:
                    row_states.append(("running", v4))

        for i in range(4):
            ry0 = 174 + i * 23
            ry1 = ry0 + 21
            rmid = ry0 + 10.5
            st_i, cur_val = row_states[i]
            sob_i = sob_ref[i]
            delta = cur_val - sob_i

            if st_i == "pending":
                r_bg, r_bd, txt_c, cur_c = (34, 38, 48), (52, 58, 72), (175, 180, 194), (148, 154, 168)
                pill_bg, pill_bd, pill_c = (34, 54, 86), (64, 98, 152), (198, 226, 255)
                del_c = (148, 154, 168)
            elif delta < -1e-4:  # 紫：低于最佳 SoB
                r_bg, r_bd, txt_c, cur_c = (88, 36, 138), (206, 120, 255), (252, 244, 255), (252, 244, 255)
                pill_bg, pill_bd, pill_c = (58, 24, 96), (168, 96, 232), (238, 218, 255)
                del_c = (236, 180, 255)
            elif delta <= 0.75:  # 绿：紧贴最佳 SoB
                r_bg, r_bd, txt_c, cur_c = (24, 104, 54), (76, 214, 132), (244, 252, 246), (244, 252, 246)
                pill_bg, pill_bd, pill_c = (18, 72, 48), (62, 168, 114), (224, 248, 234)
                del_c = (176, 255, 202)
            elif delta <= 1.60:  # 黄：小幅落后
                r_bg, r_bd, txt_c, cur_c = (122, 88, 18), (250, 204, 62), (255, 249, 230), (255, 249, 230)
                pill_bg, pill_bd, pill_c = (84, 60, 14), (212, 164, 42), (255, 242, 196)
                del_c = (255, 224, 110)
            else:  # 红：明显落后
                r_bg, r_bd, txt_c, cur_c = (114, 32, 36), (238, 92, 92), (255, 240, 240), (255, 240, 240)
                pill_bg, pill_bd, pill_c = (78, 22, 28), (182, 66, 68), (255, 218, 218)
                del_c = (255, 160, 160)

            d.rounded_rectangle([28, ry0, 452, ry1], radius=4, fill=r_bg, outline=r_bd, width=2 if st_i == "running" else 1)
            d.rounded_rectangle([216, ry0 + 1, 326, ry1 - 1], radius=3, fill=pill_bg, outline=pill_bd, width=1)
            for vx_div in (84, 211, 331):
                d.line([(vx_div, ry0 + 3), (vx_div, ry1 - 3)], fill=r_bd, width=1)

            d.text((36, rmid), f"#{i + 1}", font=self.fmb[14], fill=txt_c, anchor="lm")
            d.text((202, rmid), f"{cur_val:.3f}s", font=self.fmb[14], fill=cur_c, anchor="rm")
            d.text((271, rmid), f"{sob_i:.3f}s", font=self.fmb[14], fill=pill_c, anchor="mm")
            d.text((444, rmid), f"{delta:+.3f}s", font=self.fmb[14], fill=del_c, anchor="rm")

        bx0, by0, bx1, by1 = pad + 14, 272, R - 14, 280
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=4, fill=(28, 33, 48))
        fill_w = max(8, int((bx1 - bx0) * pct / 100.0))
        d.rounded_rectangle([bx0, by0, bx0 + fill_w, by1], radius=4, fill=GOOD if pct > 98 else AMBER)
        d.text((pad + 14, 283), f"路线进度 {pct:5.1f}%  (s={s_now:.0f}/2398)", font=self.f[12], fill=MUTED)
        d.text((R - 14, 283), f"帧 {gframe}", font=self.f[12], fill=MUTED, anchor="ra")

        # 3. Left: 3x3 Policy Heatmap | Right: Value & Reward Telemetry
        self._card(d, pad, 308, R, 468)
        d.text((pad + 14, 315), "AI 实时决策分布", font=self.fb[14], fill=INK)
        d.text((pad + 216, 315), "奖励与价值估计", font=self.fb[14], fill=INK)

        probs = step[2] if step else [0.0] * 9
        act = step[1] if step else 0
        gx0, gy0 = pad + 16, 337
        cell = 39
        gap = 4
        for idx, (a_id, sym) in enumerate(GRID_CELLS):
            r_i, c_i = divmod(idx, 3)
            cx0 = gx0 + c_i * (cell + gap)
            cy0 = gy0 + r_i * (cell + gap)
            p = float(probs[a_id]) if a_id < len(probs) else 0.0
            chosen = (a_id == act) and (step is not None)
            bg_c = (
                int(24 + 210 * min(1.0, p)),
                int(28 + 135 * min(1.0, p)),
                int(42 + 20 * min(1.0, p)),
            )
            d.rounded_rectangle(
                [cx0, cy0, cx0 + cell, cy0 + cell],
                radius=7,
                fill=bg_c,
                outline=(255, 240, 160) if chosen else BORDER,
                width=3 if chosen else 1,
            )
            d.text((cx0 + cell // 2, cy0 + 12), sym, font=self.fb[17], fill=(12, 14, 20) if p > 0.55 else INK, anchor="mm")
            d.text((cx0 + cell // 2, cy0 + 29), f"{p*100:.0f}%", font=self.f[11], fill=(12, 14, 20) if p > 0.55 else MUTED, anchor="mm")

        v_est = step[3] if step else 0.0
        rew = step[4] if step else 0.0
        ret = step[5] if step else 0.0
        vx = pad + 216
        d.text((vx, 337), "价值估计 (Value)", font=self.f[12], fill=MUTED)
        d.text((vx, 353), f"{v_est:+.2f}", font=self.fb[22], fill=AMBER)
        d.text((vx, 385), "本步奖励", font=self.f[12], fill=MUTED)
        d.text((vx, 400), f"{rew:+.4f}", font=self.fb[19], fill=GOOD if rew >= 0 else BAD)
        d.text((vx, 426), "累计回报", font=self.f[12], fill=MUTED)
        d.text((vx, 441), f"{ret:+.1f}", font=self.fb[19], fill=INK)

        # 4. Full 349-dim Observation Input Strips ("全部输入（按块；橙 = 正，蓝 = 负）")
        self._card(d, pad, 474, R, 662)
        self._draw_obs_strips(d, pad + 14, 481, R - 14, 656, obs_vec, (meta or {}).get("layout"))

        # 5. Live Session Scoreboard (NO Human WR / TAS line per user preference!)
        self._card(d, pad, 668, R, 806)
        d.text((pad + 14, 674), "本场直播实时统计（全真实随机局）", font=self.fb[14], fill=INK)
        n_tot = int(stats.get("runs", 0))
        n_fin = int(stats.get("finishes", 0))
        cr = (n_fin / n_tot * 100.0) if n_tot else 0.0
        best_hs_s = stats.get("best_hs")
        best_sr_s = stats.get("best_sr_s")
        all_pb_hs = pb_info.get("hs", 4724)
        all_pb_sr = (pb_info.get("sr_ms") or 98356) / 1000.0

        d.text((pad + 14, 695), f"已播: {n_tot}   通关: {n_fin}   通关率: {cr:.1f}%", font=self.f[15], fill=INK)
        s_best = f"HS {best_hs_s} ({best_sr_s:.2f}s)" if best_hs_s else "等待本场首通…"
        d.text((pad + 14, 716), f"本场最快: {s_best}", font=self.fb[14], fill=GOOD if best_hs_s else MUTED)
        d.text((pad + 14, 737), f"AI 历史最高 PB:  HS {all_pb_hs} ({all_pb_sr:.3f}s)", font=self.fb[14], fill=AMBER)

        rate_ok = (
            isinstance(train_rate, dict)
            and (time.time() - float(train_rate.get("ts") or 0.0) <= 600.0)
            and float(train_rate.get("total_eps_per_min") or 0.0) > 0.0
        )
        if rate_ok:
            rx = float(train_rate.get("realtime_x") or 0.0)
            epm = float(train_rate.get("total_eps_per_min") or 0.0)
            if step is not None and sr_s > 0.0:
                cur_bg = int(sr_s * epm / 60.0)
                tail_txt = f"(本局+{cur_bg:,}局)"
            else:
                tail_txt = f"({epm / 60.0:.1f} 局/秒)"
            r_txt = f"后台训练: {rx:.1f}× 实时 · {epm:.1f} 局/分 {tail_txt}"
            max_rw = R - pad - 28
            rf = self.fb[13] if d.textlength(r_txt, font=self.fb[13]) <= max_rw else self.fb[12]
            if d.textlength(r_txt, font=rf) > max_rw:
                r_txt = f"后台训练: {rx:.1f}×实时 · {epm:.1f}局/分 {tail_txt}"
            d.text((pad + 14, 758), r_txt, font=rf, fill=CYAN)
        else:
            d.text((pad + 14, 758), "后台训练: 实时速率同步中…", font=self.f[13], fill=MUTED)

        igt_s = float(train_rate.get("total_igt_s") or 0.0) if isinstance(train_rate, dict) else 0.0
        if igt_s > 0.0:
            if rate_ok:
                dt_sync = max(0.0, min(120.0, time.time() - float(train_rate.get("ts") or 0.0)))
                igt_s += dt_sync * float(train_rate.get("realtime_x") or 0.0)
            igt_h = igt_s / 3600.0
            igt_y = igt_h / 8760.0
            igt_txt = f"总游戏时长: {igt_h:,.1f} 小时 (约 {igt_y:.2f} 年 IGT)"
            max_iw = R - pad - 28
            igf = self.fb[13] if d.textlength(igt_txt, font=self.fb[13]) <= max_iw else self.fb[12]
            if d.textlength(igt_txt, font=igf) > max_iw:
                igt_txt = f"总游戏时长: {igt_h:,.1f}小时 ({igt_y:.2f}年IGT)"
            d.text((pad + 14, 779), igt_txt, font=igf, fill=CYAN)
        else:
            d.text((pad + 14, 779), "总游戏时长: 统计同步中…", font=self.f[13], fill=MUTED)

        # 6. Recent 3 Runs Ticker
        self._card(d, pad, 812, R, 898)
        d.text((pad + 14, 818), "最近实跑战绩", font=self.fb[14], fill=INK)
        recent = list(stats.get("recent") or [])[-3:][::-1]
        yy = 839
        if not recent:
            d.text((pad + 14, yy), "首局进行中，完成后自动更新战绩…", font=self.f[13], fill=MUTED)
        for rec in recent:
            fin = bool(rec.get("finished"))
            col = GOOD if fin else BAD
            tag = f"HS {rec.get('hs')} ({rec.get('sr_s', 0):.2f}s)" if fin else f"S{rec.get('sector', '?')} {rec.get('end', '翻车')}"
            d.text((pad + 14, yy), f"#{rec.get('seq', 0)}  u{rec.get('update', 0)}", font=self.f[13], fill=MUTED)
            d.text((R - 14, yy), tag, font=self.fb[14], fill=col, anchor="ra")
            yy += 19

        # 7. Latest Progress Card (live synced from https://ballrain.swung0x48.com/api/status)
        self._card(d, pad, 904, R, 1008)
        d.text((pad + 14, 910), "最新进展（同步网页看板）", font=self.fb[14], fill=INK)
        rep = latest_report or {}
        at_str = ""
        if rep.get("ts"):
            try:
                dt8 = datetime.fromtimestamp(float(rep["ts"]), tz=timezone(timedelta(hours=8)))
                at_str = dt8.strftime("%m-%d %H:%M UTC+8")
            except Exception:
                at_str = ""
        if not at_str and rep.get("at"):
            try:
                dt_raw = datetime.strptime(str(rep["at"])[:16], "%Y-%m-%d %H:%M")
                # Fallback: dashboard report.py writes UTC-4 -> shift +12h to UTC+8
                if str(rep.get("tz") or "").upper() == "UTC-4":
                    dt_raw = dt_raw + timedelta(hours=12)
                at_str = dt_raw.strftime("%m-%d %H:%M UTC+8")
            except Exception:
                at_str = str(rep.get("at"))[5:]
        if at_str:
            d.text((R - 14, 900), at_str, font=self.f[11], fill=CYAN, anchor="ra")
        max_w = R - pad - 28
        if rep.get("title"):
            t_lines = self._wrap_text(d, rep["title"], self.fb[13], max_w, 2)
            ty = 930
            for tl in t_lines:
                d.text((pad + 14, ty), tl, font=self.fb[13], fill=AMBER)
                ty += 16
            items = rep.get("items") or []
            body = str(items[0]) if items else str(rep.get("next") or "")
            max_body_lines = 3 if len(t_lines) <= 2 else 2
            b_lines = self._wrap_text(d, body, self.f[12], max_w, max_body_lines)
            by = ty + 3
            for bl in b_lines:
                if by + 14 <= 1004:
                    d.text((pad + 14, by), bl, font=self.f[12], fill=INK)
                    by += 15
        else:
            d.text((pad + 14, 942), "正在从训练看板同步最新进展…", font=self.f[13], fill=MUTED)

        # Footer CTA banner (RollingStart invite)
        self._card(d, pad, 1014, R, 1074)
        d.text((PANEL_W // 2, 1030), "欢迎来这里刷榜和提供新数据！", font=self.fb[15], fill=AMBER, anchor="mm")
        d.text((PANEL_W // 2, 1054), "https://ballrain.swung0x48.com/rollingstart", font=self.fb[14], fill=CYAN, anchor="mm")

        return pygame.image.frombuffer(im.tobytes(), (PANEL_W, H), "RGB")

    def render_card(self, title: str, subtitle: str, lines: list[tuple[str, tuple[int, int, int]]], footer: str) -> pygame.Surface:
        im = Image.new("RGB", (GAME_W, H), (10, 12, 18))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle([180, 220, GAME_W - 180, H - 220], radius=18, fill=CARD, outline=AMBER, width=2)
        d.text((GAME_W // 2, 310), title, font=self.fb[38], fill=AMBER, anchor="mm")
        d.text((GAME_W // 2, 376), subtitle, font=self.f[22], fill=INK, anchor="mm")
        yy = 450
        for txt, col in lines:
            d.text((GAME_W // 2, yy), txt, font=self.fb[24], fill=col, anchor="mm")
            yy += 52
        d.text((GAME_W // 2, H - 270), footer, font=self.f[19], fill=CYAN, anchor="mm")
        return pygame.image.frombuffer(im.tobytes(), (GAME_W, H), "RGB")

    def render_game_watermark(self, text: str = "Ballrain 训练回放") -> pygame.Surface:
        canvas = Image.new("RGBA", (GAME_W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)

        # 1. Large top-center badge (between score/lives HUD and timer)
        font_badge = self.fb[38]
        bbox = d.textbbox((0, 0), text, font=font_badge)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y, gap, r_dot = 22, 12, 12, 7
        bw = int(math.ceil(pad_x * 2 + r_dot * 2 + gap + tw))
        bh = max(56, int(math.ceil(pad_y * 2 + th)))
        bx = (GAME_W - bw) // 2
        by = 18
        d.rounded_rectangle(
            [bx, by, bx + bw - 1, by + bh - 1],
            radius=14,
            fill=(11, 13, 20, 170),
            outline=(245, 179, 66, 120),
            width=2,
        )
        cx = bx + pad_x + r_dot
        cy = by + bh // 2
        d.ellipse([cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot], fill=(245, 179, 66, 230))
        tx = bx + pad_x + r_dot * 2 + gap
        d.text((tx + 1, cy + 1), text, font=font_badge, fill=(0, 0, 0, 180), anchor="lm")
        d.text((tx, cy), text, font=font_badge, fill=(238, 234, 222, 240), anchor="lm")

        # 2. Three large diagonal anti-crop translucent stamps across the playfield
        font_stamp = self.fb[52]
        sb = d.textbbox((0, 0), text, font=font_stamp)
        sw = int(math.ceil(sb[2] - sb[0])) + 40
        sh = int(math.ceil(sb[3] - sb[1])) + 28
        stamp = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        sd = ImageDraw.Draw(stamp)
        sd.text((sw // 2 + 2, sh // 2 + 2), text, font=font_stamp, fill=(0, 0, 0, 62), anchor="mm")
        sd.text((sw // 2, sh // 2), text, font=font_stamp, fill=(255, 255, 255, 62), anchor="mm")
        rot = stamp.rotate(18, resample=Image.Resampling.BICUBIC, expand=True)
        rw, rh = rot.size
        for px, py in ((360, 340), (1080, 740), (720, 960)):
            canvas.alpha_composite(rot, (px - rw // 2, py - rh // 2))

        return pygame.image.frombuffer(canvas.tobytes(), (GAME_W, H), "RGBA").convert_alpha()


def _load_json(path: Path, default):
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def _save_json(path: Path, obj) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _enable_srtimer(game_dir: Path) -> None:
    cfg = game_dir / "ModLoader" / "Configs" / "BML.cfg"
    if cfg.is_file():
        b = cfg.read_bytes()
        if b"B ShowSRTimer 0" in b:
            cfg.write_bytes(b.replace(b"B ShowSRTimer 0", b"B ShowSRTimer 1"))


def _launch_hidden_player(game_dir: Path, env_extra: dict[str, str]) -> subprocess.Popen:
    exe = game_dir / "Bin" / "Player.exe"
    env = os.environ.copy()
    # Clear stale Ballrain env vars first
    for k in list(env.keys()):
        if k.startswith("BALLRAIN_"):
            env.pop(k, None)
    env.update(env_extra)
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0  # SW_HIDE: never steals focus or flashes desktop!
    return subprocess.Popen(
        [str(exe)],
        cwd=str(game_dir / "Bin"),
        env=env,
        startupinfo=si,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _kill_proc(p: subprocess.Popen | None) -> None:
    if p is None:
        return
    try:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
                p.wait(timeout=3)
    except Exception:
        pass


def _next_bundle(queue_dir: Path) -> Path | None:
    cands = sorted(
        p for p in queue_dir.iterdir()
        if p.is_dir() and not p.name.endswith(".tmp") and (p / "meta.json").is_file() and (p / "frames.bin").is_file()
    )
    return cands[0] if cands else None


def _draw_spinner(surface: pygame.Surface, cx: int, cy: int, radius: int = 28, n_dots: int = 12) -> None:
    """Smooth 60fps animated glowing dot spinner so loading/intermission cards are never static."""
    phase = time.monotonic() * 2.8
    for i in range(n_dots):
        ang = (2.0 * math.pi * i / n_dots) - phase
        # Brightest dot at i=0 trailing smoothly
        t = ((i / n_dots) + (phase / (2.0 * math.pi))) % 1.0
        glow = max(0.14, 1.0 - t)
        col = (
            int(28 + (AMBER[0] - 28) * glow),
            int(34 + (AMBER[1] - 34) * glow),
            int(50 + (AMBER[2] - 50) * glow),
        )
        r_dot = int(3 + 4 * glow)
        px = int(cx + math.cos(2.0 * math.pi * i / n_dots) * radius)
        py = int(cy + math.sin(2.0 * math.pi * i / n_dots) * radius)
        pygame.draw.circle(surface, col, (px, py), r_dot)


def _compute_cp_times(steps: list) -> list[float]:
    """Extract first SR time (seconds) when entering sector 2, 3, 4 for live spoiler-free splits."""
    cps: list[float] = []
    want = 2
    for s in steps:
        sec = int(s[6])
        if sec >= want:
            while want <= min(sec, 4):
                cps.append(float(s[10]))
                want += 1
        if want > 4:
            break
    return cps


def main() -> int:
    live_root = Path(os.environ.get("BALLRAIN_LIVE_ROOT", r"C:\BallrainLive"))
    game_dir = live_root / "game"
    queue_dir = live_root / "queue"
    state_dir = live_root / "state"
    ckpt_dir = live_root / "ckpt"
    for d in (queue_dir, state_dir):
        d.mkdir(parents=True, exist_ok=True)
    _enable_srtimer(game_dir)

    stats_path = state_dir / "stats.json"
    pb_path = ckpt_dir / "pb.json"
    rate_path = ckpt_dir / "train_rate.json"
    stats = _load_json(stats_path, {"runs": 0, "finishes": 0, "best_hs": None, "best_sr_s": None, "recent": []})
    poller = DashboardPoller(DASHBOARD_STATUS_URL, state_dir / "latest_report.json", interval_s=60.0)
    rate_cache: tuple[float, dict | None] = (0.0, _load_json(rate_path, None))

    def _effective_rate() -> dict | None:
        nonlocal rate_cache
        now_t = time.monotonic()
        if now_t - rate_cache[0] >= 15.0:
            rate_cache = (now_t, _load_json(rate_path, rate_cache[1]))
        return rate_cache[1]

    def _effective_pb(hl: dict | None) -> dict:
        base = _load_json(pb_path, {"hs": 4724, "sr_ms": 98356})
        if isinstance(hl, dict) and hl.get("hs"):
            b_hs = int(base.get("hs") or 0)
            b_sr = float(base.get("sr_ms") or 1e12)
            h_hs = int(hl["hs"])
            h_sr = float(hl.get("sr_ms") or 1e12)
            if (h_hs, -h_sr) > (b_hs, -b_sr):
                base = dict(base)
                base["hs"] = h_hs
                if hl.get("sr_ms"):
                    base["sr_ms"] = hl["sr_ms"]
        return base

    os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware -> exact 1:1 1920x1080 pixels!
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    pygame.init()
    pygame.display.set_caption("Ballrain Live Stage")
    screen = pygame.display.set_mode((W, H))
    clock = pygame.time.Clock()
    panel_r = LivePanelRenderer()
    game_watermark = panel_r.render_game_watermark("Ballrain 训练回放")
    wm_pos = (0, 0)

    def pump_events() -> bool:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                return False
        return True

    def show_intermission(title: str, subtitle: str, lines: list, duration_s: float, meta: dict | None, status_txt: str) -> bool:
        latest_rep, hl_live = poller.snapshot()
        pb_info = _effective_pb(hl_live)
        card = panel_r.render_card(title, subtitle, lines, "欢迎来刷榜和提供新数据: https://ballrain.swung0x48.com/rollingstart")
        pan = panel_r.render(meta=meta, step=None, obs_vec=None, gframe=0, stats=stats, pb_info=pb_info, latest_report=latest_rep, train_rate=_effective_rate(), status_text=status_txt)
        t_end = time.monotonic() + duration_s
        while time.monotonic() < t_end:
            if not pump_events():
                return False
            screen.blit(card, (0, 0))
            _draw_spinner(screen, GAME_W // 2, H - 355, radius=26)
            screen.blit(pan, (GAME_W, 0))
            pygame.display.flip()
            clock.tick(60)
        return True

    # Initial splash while waiting for first episode in queue
    running = True
    while running:
        latest_rep, hl_live = poller.snapshot()
        pb_info = _effective_pb(hl_live)
        bundle = _next_bundle(queue_dir)
        if bundle is None:
            running = show_intermission(
                "Ballrain AI 24×7 实时实跑直播",
                "正在推理下一局最新模型（100% 真实随机起跑）…",
                [("第 1 关 Highscore · 349 维接触压力神经网络", INK), ("每局自动同步主线最新训练权重", GOOD)],
                1.0,
                None,
                "等待后台推理队列…",
            )
            continue

        meta = _load_json(bundle / "meta.json", {})
        tele = _load_json(bundle / "telemetry.json", {"steps": []})
        steps = tele.get("steps") or []
        step_frames = [int(s[0]) for s in steps]
        cp_times = _compute_cp_times(steps)
        obs_arr = None
        obs_p = bundle / "obs_i8.npy"
        if obs_p.is_file():
            try:
                obs_arr = np.load(obs_p).astype(np.float32) / 127.0
            except Exception:
                obs_arr = None

        pipe = None
        proc = None
        last_game_surf = panel_r.render_card(
            f"第 #{meta.get('seq', 0)} 局加载中…",
            f"模型版本: 主线最新 u{meta.get('update', 0):,}",
            [("原版 Ballance 1× 原速实机启动中", INK)],
            "欢迎来刷榜和提供新数据: https://ballrain.swung0x48.com/rollingstart",
        )
        last_seq = -1
        last_step_idx = -2
        pan_surf = panel_r.render(meta=meta, step=None, obs_vec=None, gframe=0, stats=stats, pb_info=pb_info, cp_times=cp_times, latest_report=latest_rep, train_rate=_effective_rate(), status_text="正在启动原版游戏…")

        try:
            pipe = LivePipeReceiver()
            env_vars = {
                "BALLRAIN_MODE": "replay",
                "BALLRAIN_LEVEL": "1",
                "BALLRAIN_FRAMES": str((bundle / "frames.bin").resolve()),
                "BALLRAIN_PACE_REALTIME": "1",
                "BALLRAIN_CAPTURE": pipe.path,
                "BALLRAIN_CAPTURE_FPS": "60",
                "BALLRAIN_CAPTURE_TAIL": str(int(meta.get("post_frames") or 264)),
                "BALLRAIN_EXIT": "1",
            }
            proc = _launch_hidden_player(game_dir, env_vars)
            t_start = time.monotonic()
            max_wall = float(meta.get("sim_s") or 120.0) + float(meta.get("post_s") or 20.0) + 35.0
            last_panel_t = 0.0

            while running:
                if not pump_events():
                    running = False
                    break

                now = time.monotonic()
                if now - t_start > max_wall:
                    break
                if pipe.done.is_set() and (proc.poll() is not None or now - (pipe.last_rx_time or t_start) > 2.0):
                    break
                if proc.poll() is not None and not pipe.connected.is_set() and (now - t_start > 5.0):
                    break

                # Pull newest game frame from pipe
                with pipe.lock:
                    rx_seq = pipe.frame_seq
                    rgb = pipe.latest_rgb if rx_seq != last_seq else None
                    gsize = pipe.latest_size
                    gframe = pipe.latest_frame

                if rgb is not None:
                    last_seq = rx_seq
                    surf = pygame.image.frombuffer(rgb, gsize, "RGB")
                    if gsize != (GAME_W, H):
                        surf = pygame.transform.smoothscale(surf, (GAME_W, H))
                    last_game_surf = surf

                # Refresh right AI telemetry panel (~20-30 Hz for ultra-smooth low-CPU HUD)
                if now - last_panel_t >= 0.04:
                    idx = bisect.bisect_right(step_frames, gframe) - 1 if step_frames else -1
                    if idx != last_step_idx or now - last_panel_t >= 0.25:
                        last_step_idx = idx
                        cur_step = steps[idx] if 0 <= idx < len(steps) else None
                        cur_obs = obs_arr[idx] if (obs_arr is not None and 0 <= idx < len(obs_arr)) else None
                        latest_rep, hl_live = poller.snapshot()
                        pb_info = _effective_pb(hl_live)
                        pan_surf = panel_r.render(
                            meta=meta,
                            step=cur_step,
                            obs_vec=cur_obs,
                            gframe=gframe,
                            stats=stats,
                            pb_info=pb_info,
                            cp_times=cp_times,
                            latest_report=latest_rep,
                            train_rate=_effective_rate(),
                            status_text="实机 1× 原速演绎中" if pipe.connected.is_set() else "原版游戏载入中…",
                        )
                        last_panel_t = now

                screen.blit(last_game_surf, (0, 0))
                if last_seq >= 0:
                    screen.blit(game_watermark, wm_pos)
                if last_seq < 0:
                    _draw_spinner(screen, GAME_W // 2, H - 355, radius=26)
                screen.blit(pan_surf, (GAME_W, 0))
                pygame.display.flip()
                clock.tick(60)
        finally:
            _kill_proc(proc)
            if pipe is not None:
                pipe.close()

        # Update persistent live session stats ONLY if Player.exe actually connected & played frames
        if running and last_seq >= 0:
            fin = bool(meta.get("finished"))
            sr_s = float(meta.get("sr_ms") or 0.0) / 1000.0
            hs = meta.get("hs")
            stats["runs"] = int(stats.get("runs", 0)) + 1
            if fin:
                stats["finishes"] = int(stats.get("finishes", 0)) + 1
                if hs is not None and (stats.get("best_hs") is None or int(hs) > int(stats["best_hs"]) or (int(hs) == int(stats["best_hs"]) and sr_s < float(stats.get("best_sr_s") or 999))):
                    stats["best_hs"] = int(hs)
                    stats["best_sr_s"] = round(sr_s, 3)
            rec = list(stats.get("recent") or [])
            rec.append({
                "seq": meta.get("seq"),
                "update": meta.get("update"),
                "finished": fin,
                "end": meta.get("end"),
                "sector": meta.get("sector_end"),
                "hs": hs,
                "sr_s": round(sr_s, 3),
            })
            # Update persistent per-sector session best splits ONLY on 7-life full-score zero-miss LevelFinish runs
            best_sp = list(stats.get("best_splits") or [None, None, None, None])
            while len(best_sp) < 4:
                best_sp.append(None)
            full_score_zm = bool(
                fin and int(meta.get("lives") or 0) >= 7 and hs is not None
                and (float(hs) + 2.0 * sr_s >= 4860.0)
            )
            if full_score_zm:
                run_splits = []
                if len(cp_times) >= 1:
                    run_splits.append(cp_times[0])
                if len(cp_times) >= 2:
                    run_splits.append(max(0.0, cp_times[1] - cp_times[0]))
                if len(cp_times) >= 3:
                    run_splits.append(max(0.0, cp_times[2] - cp_times[1]))
                if len(cp_times) >= 3 and sr_s > cp_times[2]:
                    run_splits.append(max(0.0, sr_s - cp_times[2]))
                for i_sp, v_sp in enumerate(run_splits[:4]):
                    if v_sp > 5.0 and (best_sp[i_sp] is None or v_sp < float(best_sp[i_sp])):
                        best_sp[i_sp] = round(float(v_sp), 3)
            stats["best_splits"] = best_sp

            stats["recent"] = rec[-20:]
            _save_json(stats_path, stats)

            # Remove played bundle so disk usage stays tiny forever
            shutil.rmtree(bundle, ignore_errors=True)

            # Show 3.5s clean intermission summary card before next run
            lab, col = END_LABELS.get(str(meta.get("end")), (str(meta.get("end")), AMBER))
            splits = meta.get("splits") or []
            sp_str = " / ".join(f"{x:.2f}s" for x in splits) if splits else "—"
            lines = [
                (f"结果: {lab}" + (f"  ·  HS {hs}  ({sr_s:.3f}s)" if fin else f"  ·  止步第 {meta.get('sector_end', '?')} 小节 (s={meta.get('max_s', 0):.0f})"), col),
                (f"小节分段: {sp_str}", INK),
                ("3 秒后无缝切入下一局最新模型实跑…", MUTED),
            ]
            running = show_intermission(
                f"第 #{meta.get('seq', 0)} 局结算",
                f"模型 u{meta.get('update', 0):,} · 本场通关率 {stats['finishes']}/{stats['runs']} ({stats['finishes']/max(stats['runs'],1)*100:.1f}%)",
                lines,
                3.5,
                meta,
                "局间结算，准备下一局…",
            )

    pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
