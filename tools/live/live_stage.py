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

# Reference PB splits (HS 4724: 33.568 / 22.985 / 14.068 / 27.068) for green-split comparison
PB_SPLITS = [33.568, 22.985, 14.068, 27.068]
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
        self.f = {s: ImageFont.truetype(font_reg, s) for s in (11, 12, 13, 15, 17, 19, 22)}
        self.fb = {s: ImageFont.truetype(font_bold, s) for s in (13, 14, 15, 17, 20, 24, 30, 38)}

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
        gap = 3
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
               latest_report: dict | None = None, status_text: str = "") -> pygame.Surface:
        im = Image.new("RGB", (PANEL_W, H), BG)
        d = ImageDraw.Draw(im)
        pad = 14
        R = PANEL_W - pad

        # 1. Header LIVE badge & Model version
        self._card(d, pad, 10, R, 90)
        d.rounded_rectangle([pad + 12, 18, pad + 80, 41], radius=6, fill=(210, 44, 54))
        d.text((pad + 46, 29), "LIVE", font=self.fb[14], fill=(255, 255, 255), anchor="mm")
        d.text((pad + 90, 18), "Ballrain AI · 第 1 关 HS 实跑", font=self.fb[17], fill=INK)
        upd = (meta or {}).get("update") or pb_info.get("update") or 0
        seq = (meta or {}).get("seq") or 0
        d.text((pad + 14, 46), f"当前模型: 主线最新 u{upd:,} (全真实随机局)", font=self.f[15], fill=AMBER)
        d.text((pad + 14, 67), f"第 #{seq} 局 · {status_text or '实机 1× 原速演绎中'}", font=self.f[13], fill=MUTED)

        # 2. Live SR Timer + Live S1/S2/S3/S4 Sector Splits + Progress
        self._card(d, pad, 96, R, 236)
        sr_s = step[10] if step else 0.0
        sector = step[6] if step else 1
        speed = step[7] if step else 0.0
        btype = step[8] if step else 0
        s_now = step[9] if step else 0.0
        pct = min(100.0, max(0.0, s_now / 2397.7 * 100.0))

        d.text((pad + 14, 104), "实时 SR 计时", font=self.f[13], fill=MUTED)
        d.text((R - 14, 104), f"第 {sector} 小节 · {BALL_NAMES.get(btype, '木球')}", font=self.fb[15], fill=CYAN, anchor="ra")
        mins = int(sr_s // 60)
        secs = sr_s - mins * 60
        d.text((pad + 14, 122), f"{mins:02d}:{secs:06.3f}", font=self.fb[38], fill=AMBER)
        d.text((R - 14, 136), f"速度 {speed:4.1f}", font=self.fb[20], fill=INK, anchor="ra")

        # Live S1-S4 per-sector split pills (LiveSplit-style: Purple=session best, Green<=PB, Red=slow)
        cps = cp_times or []
        t_cp1 = cps[0] if len(cps) >= 1 else None
        t_cp2 = cps[1] if len(cps) >= 2 else None
        t_cp3 = cps[2] if len(cps) >= 3 else None
        best_sp = list(stats.get("best_splits") or [None, None, None, None])
        while len(best_sp) < 4:
            best_sp.append(None)

        def _split_style(idx_i: int, val_s: float) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
            """Returns (text_col, bg_col, border_col) for a completed sector split."""
            b_prev = best_sp[idx_i]
            if b_prev is not None and val_s < float(b_prev) - 1e-4:
                return PURPLE, PURPLE_BG, PURPLE  # 刷紫：刷新本场单节最佳！
            if val_s <= PB_SPLITS[idx_i]:
                return GOOD, GREEN_BG, GOOD       # 刷绿：快于历史 PB 分段！
            if val_s <= PB_SPLITS[idx_i] + 0.8:
                return INK, (14, 18, 28), BORDER
            return BAD, (34, 16, 20), (140, 56, 56)

        # (label, text, val_col, bg_col, border_col)
        sec_vals: list[tuple[str, str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = []
        if step is None:
            sec_vals = [(f"S{i}", "—", MUTED, (14, 18, 28), BORDER) for i in range(1, 5)]
        else:
            # S1
            if sector > 1 and t_cp1 is not None:
                c, bg, bd = _split_style(0, t_cp1)
                sec_vals.append(("S1", f"{t_cp1:.2f}s", c, bg, bd))
            else:
                sec_vals.append(("S1", f"{sr_s:.2f}s", AMBER, (14, 18, 28), AMBER2))
            # S2
            if sector < 2 or t_cp1 is None:
                sec_vals.append(("S2", "—", MUTED, (14, 18, 28), BORDER))
            elif sector > 2 and t_cp2 is not None:
                v2 = max(0.0, t_cp2 - t_cp1)
                c, bg, bd = _split_style(1, v2)
                sec_vals.append(("S2", f"{v2:.2f}s", c, bg, bd))
            else:
                sec_vals.append(("S2", f"{max(0.0, sr_s - t_cp1):.2f}s", AMBER, (14, 18, 28), AMBER2))
            # S3
            if sector < 3 or t_cp2 is None:
                sec_vals.append(("S3", "—", MUTED, (14, 18, 28), BORDER))
            elif sector > 3 and t_cp3 is not None:
                v3 = max(0.0, t_cp3 - t_cp2)
                c, bg, bd = _split_style(2, v3)
                sec_vals.append(("S3", f"{v3:.2f}s", c, bg, bd))
            else:
                sec_vals.append(("S3", f"{max(0.0, sr_s - t_cp2):.2f}s", AMBER, (14, 18, 28), AMBER2))
            # S4
            if sector < 4 or t_cp3 is None:
                sec_vals.append(("S4", "—", MUTED, (14, 18, 28), BORDER))
            else:
                v4 = max(0.0, sr_s - t_cp3)
                if meta and meta.get("finished") and step[9] >= 2394.0:
                    c, bg, bd = _split_style(3, v4)
                    sec_vals.append(("S4", f"{v4:.2f}s", c, bg, bd))
                else:
                    sec_vals.append(("S4", f"{v4:.2f}s", AMBER, (14, 18, 28), AMBER2))

        pill_w = (R - pad - 28 - 18) // 4
        py0, py1 = 172, 198
        for idx, (sl, sv, scol, sbg, sbd) in enumerate(sec_vals):
            px0 = pad + 14 + idx * (pill_w + 6)
            d.rounded_rectangle([px0, py0, px0 + pill_w, py1], radius=5, fill=sbg, outline=sbd, width=1)
            d.text((px0 + 6, py0 + 13), sl, font=self.f[12], fill=scol if scol in (PURPLE, GOOD) else MUTED, anchor="lm")
            d.text((px0 + pill_w - 6, py0 + 13), sv, font=self.fb[14], fill=scol, anchor="rm")

        bx0, by0, bx1, by1 = pad + 14, 205, R - 14, 215
        d.rounded_rectangle([bx0, by0, bx1, by1], radius=5, fill=(28, 33, 48))
        fill_w = max(8, int((bx1 - bx0) * pct / 100.0))
        d.rounded_rectangle([bx0, by0, bx0 + fill_w, by1], radius=5, fill=GOOD if pct > 98 else AMBER)
        d.text((pad + 14, 218), f"路线进度 {pct:5.1f}%  (s={s_now:.0f}/2398)", font=self.f[12], fill=MUTED)
        d.text((R - 14, 218), f"帧 {gframe}", font=self.f[12], fill=MUTED, anchor="ra")

        # 3. Left: 3x3 Policy Heatmap | Right: Value & Reward Telemetry
        self._card(d, pad, 242, R, 416)
        d.text((pad + 14, 250), "AI 实时决策分布", font=self.fb[14], fill=INK)
        d.text((pad + 220, 250), "奖励与价值估计", font=self.fb[14], fill=INK)

        probs = step[2] if step else [0.0] * 9
        act = step[1] if step else 0
        gx0, gy0 = pad + 16, 274
        cell = 42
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
            d.text((cx0 + cell // 2, cy0 + 13), sym, font=self.fb[17], fill=(12, 14, 20) if p > 0.55 else INK, anchor="mm")
            d.text((cx0 + cell // 2, cy0 + 31), f"{p*100:.0f}%", font=self.f[11], fill=(12, 14, 20) if p > 0.55 else MUTED, anchor="mm")

        v_est = step[3] if step else 0.0
        rew = step[4] if step else 0.0
        ret = step[5] if step else 0.0
        vx = pad + 220
        d.text((vx, 276), "价值估计 (Value)", font=self.f[12], fill=MUTED)
        d.text((vx, 293), f"{v_est:+.2f}", font=self.fb[24], fill=AMBER)
        d.text((vx, 326), "本步奖励", font=self.f[12], fill=MUTED)
        d.text((vx, 342), f"{rew:+.4f}", font=self.fb[20], fill=GOOD if rew >= 0 else BAD)
        d.text((vx, 371), "累计回报", font=self.f[12], fill=MUTED)
        d.text((vx, 386), f"{ret:+.1f}", font=self.fb[20], fill=INK)

        # 4. Full 349-dim Observation Input Strips ("全部输入（按块；橙 = 正，蓝 = 负）")
        self._card(d, pad, 422, R, 646)
        self._draw_obs_strips(d, pad + 14, 430, R - 14, 640, obs_vec, (meta or {}).get("layout"))

        # 5. Live Session Scoreboard (NO Human WR / TAS line per user preference!)
        self._card(d, pad, 652, R, 756)
        d.text((pad + 14, 660), "本场直播实时统计（全真实随机局）", font=self.fb[14], fill=INK)
        n_tot = int(stats.get("runs", 0))
        n_fin = int(stats.get("finishes", 0))
        cr = (n_fin / n_tot * 100.0) if n_tot else 0.0
        best_hs_s = stats.get("best_hs")
        best_sr_s = stats.get("best_sr_s")
        all_pb_hs = pb_info.get("hs", 4724)
        all_pb_sr = (pb_info.get("sr_ms") or 98356) / 1000.0

        d.text((pad + 14, 684), f"已播: {n_tot}   通关: {n_fin}   通关率: {cr:.1f}%", font=self.f[15], fill=INK)
        s_best = f"HS {best_hs_s} ({best_sr_s:.2f}s)" if best_hs_s else "等待本场首通…"
        d.text((pad + 14, 707), f"本场最快: {s_best}", font=self.fb[14], fill=GOOD if best_hs_s else MUTED)
        d.text((pad + 14, 730), f"AI 历史最高 PB:  HS {all_pb_hs} ({all_pb_sr:.3f}s)", font=self.fb[14], fill=AMBER)

        # 6. Recent 3 Runs Ticker
        self._card(d, pad, 762, R, 858)
        d.text((pad + 14, 770), "最近实跑战绩", font=self.fb[14], fill=INK)
        recent = list(stats.get("recent") or [])[-3:][::-1]
        yy = 793
        if not recent:
            d.text((pad + 14, yy), "首局进行中，完成后自动更新战绩…", font=self.f[13], fill=MUTED)
        for rec in recent:
            fin = bool(rec.get("finished"))
            col = GOOD if fin else BAD
            tag = f"HS {rec.get('hs')} ({rec.get('sr_s', 0):.2f}s)" if fin else f"S{rec.get('sector', '?')} {rec.get('end', '翻车')}"
            d.text((pad + 14, yy), f"#{rec.get('seq', 0)}  u{rec.get('update', 0)}", font=self.f[13], fill=MUTED)
            d.text((R - 14, yy), tag, font=self.fb[14], fill=col, anchor="ra")
            yy += 21

        # 7. Latest Progress Card (live synced from https://ballrain.swung0x48.com/api/status)
        self._card(d, pad, 864, R, 1002)
        d.text((pad + 14, 872), "最新进展（同步网页看板）", font=self.fb[14], fill=INK)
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
            d.text((R - 14, 873), at_str, font=self.f[11], fill=CYAN, anchor="ra")
        max_w = R - pad - 28
        if rep.get("title"):
            t_lines = self._wrap_text(d, rep["title"], self.fb[13], max_w, 2)
            ty = 895
            for tl in t_lines:
                d.text((pad + 14, ty), tl, font=self.fb[13], fill=AMBER)
                ty += 18
            items = rep.get("items") or []
            body = str(items[0]) if items else str(rep.get("next") or "")
            max_body_lines = 3 if len(t_lines) <= 2 else 2
            b_lines = self._wrap_text(d, body, self.f[12], max_w, max_body_lines)
            by = ty + 3
            for bl in b_lines:
                if by + 15 <= 998:
                    d.text((pad + 14, by), bl, font=self.f[12], fill=INK)
                    by += 17
        else:
            d.text((pad + 14, 904), "正在从训练看板同步最新进展…", font=self.f[13], fill=MUTED)

        # Footer CTA banner (RollingStart invite)
        self._card(d, pad, 1008, R, 1068)
        d.text((PANEL_W // 2, 1025), "欢迎来这里刷榜和提供新数据！", font=self.fb[15], fill=AMBER, anchor="mm")
        d.text((PANEL_W // 2, 1050), "https://ballrain.swung0x48.com/rollingstart", font=self.fb[14], fill=CYAN, anchor="mm")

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
    stats = _load_json(stats_path, {"runs": 0, "finishes": 0, "best_hs": None, "best_sr_s": None, "recent": []})
    poller = DashboardPoller(DASHBOARD_STATUS_URL, state_dir / "latest_report.json", interval_s=60.0)

    def _effective_pb(hl: dict | None) -> dict:
        base = _load_json(pb_path, {"hs": 4724, "sr_ms": 98356})
        if isinstance(hl, dict) and hl.get("hs"):
            base = dict(base)
            base["hs"] = hl["hs"]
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
        pan = panel_r.render(meta=meta, step=None, obs_vec=None, gframe=0, stats=stats, pb_info=pb_info, latest_report=latest_rep, status_text=status_txt)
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
        pan_surf = panel_r.render(meta=meta, step=None, obs_vec=None, gframe=0, stats=stats, pb_info=pb_info, cp_times=cp_times, latest_report=latest_rep, status_text="正在启动原版游戏…")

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
                            status_text="实机 1× 原速演绎中" if pipe.connected.is_set() else "原版游戏载入中…",
                        )
                        last_panel_t = now

                screen.blit(last_game_surf, (0, 0))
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
            # Update persistent per-sector session best splits (for Purple split highlighting!)
            best_sp = list(stats.get("best_splits") or [None, None, None, None])
            while len(best_sp) < 4:
                best_sp.append(None)
            run_splits = []
            if len(cp_times) >= 1:
                run_splits.append(cp_times[0])
            if len(cp_times) >= 2:
                run_splits.append(max(0.0, cp_times[1] - cp_times[0]))
            if len(cp_times) >= 3:
                run_splits.append(max(0.0, cp_times[2] - cp_times[1]))
            if fin and len(cp_times) >= 3 and sr_s > cp_times[2]:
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
