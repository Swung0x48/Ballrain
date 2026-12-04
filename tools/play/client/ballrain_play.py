"""Ballrain 试玩工具（玩家端）：从服务端领一个交接点（模型或 TAS 开到的状态），正式版游戏回放到那一帧，然后交给玩家的键盘，
按正常速度玩（--speed 0.25 等是调试用的慢动作）；每局逐帧记录，自动上传。

Runs from the portable package (BallrainPlay.cmd -> runtime/python.exe -I app/ballrain_play.py) or from the repo
(.venv python, tests). Everything it writes is under <BALLRAIN_WORK_DIR or ~/.ballrain>/play/:
  config.json   the player's Ballance folder, the server address
  token         the play token (forum login)
  game/         the player's own Ballance files, copied once, with BML+ 0.3.12, BallancePlayer and BallrainIO on top
  cache/        downloaded prefixes (<sha256>.bin)
  runs/<stamp>_<stretch>_<n>/   one round: round.npz, round.json, round.tas (+ the game's run dir files)
  outbox/       zips not uploaded yet (sent again at the next start)
  logs/
Records hold no absolute paths and no Windows user name.

Keys: arrows, Shift (+left/right = camera), Space, Q, Esc, Enter go to the game as in Ballance; F5 = a new hand-over of
the same stretch; F10 = back to the menu; F6 / F7 = the start view of the next rounds at this hand-over spot (a
quarter turn left / right of the AI's view or 180 degrees, see VIEWS). These four are read globally (GetAsyncKeyState).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import http.client
import json
import os
import shutil
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / "ballrain").is_dir():  # the package: app/ballrain
    sys.path.insert(0, str(HERE))
else:  # the repo: tools/play/client -> repo root
    sys.path.insert(0, str(HERE.parents[2]))

import numpy as np  # noqa: E402

VERSION = "0.1.27"
DEFAULT_SERVER = "https://ballrain.swung0x48.com"
API = "/v1/rollingstart"  # 动态起步 API (0.1.13 and older: /v1/game, still served)
PHYSICS_RT_SHA256 = "e72e4afcfa5c33a7d3d27776137f8c997b3c52d89d8a8a4745f1ca21e45893ec"
DELTA = np.float32(3.7878787517547607)


def work_root() -> Path:
    w = os.environ.get("BALLRAIN_WORK_DIR")
    return Path(w).expanduser() if w else Path.home() / ".ballrain"


PLAY = work_root() / "play"


# ================================================================================================ console helpers
def say(msg: str = "") -> None:
    print(msg, flush=True)


def drain_console() -> None:
    """Drop the keys typed while the game had the keyboard (arrows, Q, Enter, F5 ... also reach this console when it
    has the focus): otherwise the next input() reads them."""
    try:
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getwch()
    except Exception:  # noqa: BLE001  (no console: stdin is a pipe or NUL)
        pass


def ask(prompt: str) -> str:
    drain_console()
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def load_cfg() -> dict:
    p = PLAY / "config.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def save_cfg(c: dict) -> None:
    PLAY.mkdir(parents=True, exist_ok=True)
    (PLAY / "config.json").write_text(json.dumps(c, indent=1, ensure_ascii=False), encoding="utf-8")


# ================================================================================================ server
class ServerError(Exception):
    def __init__(self, msg: str, status: int | None = None):  # status: the HTTP status; None = no answer (network)
        super().__init__(msg)
        self.status = status


def _create_connection_ipv4_first(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, source_address=None,
                                  rotate: int = 0) -> socket.socket:
    """Connect preferring IPv4 over IPv6 (avoids broken IPv6 routes causing TLS handshake timeouts)."""
    host, port = address
    infos = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    if not infos:
        raise OSError("getaddrinfo returns an empty list")
    v4 = [x for x in infos if x[0] == socket.AF_INET]
    v6 = [x for x in infos if x[0] != socket.AF_INET]
    if v4 and rotate:
        k = rotate % len(v4)
        v4 = v4[k:] + v4[:k]
    ordered = v4 + v6
    err = None
    for af, socktype, proto, _, sa in ordered:
        sock = None
        try:
            sock = socket.socket(af, socktype, proto)
            if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(sa)
            return sock
        except OSError as e:
            err = e
            if sock is not None:
                sock.close()
    raise err or OSError(f"cannot connect to {host}:{port}")


class _IPv4HTTPConnection(http.client.HTTPConnection):
    _rotate = 0

    def connect(self):
        self.sock = _create_connection_ipv4_first((self.host, self.port), self.timeout, self.source_address,
                                                  rotate=self._rotate)
        if self._tunnel_host:
            self._tunnel()


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    _rotate = 0

    def connect(self):
        sock = _create_connection_ipv4_first((self.host, self.port), self.timeout, self.source_address,
                                             rotate=self._rotate)
        if self._tunnel_host:
            self.sock = sock
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(sock, server_hostname=server_hostname)


def _system_proxy_info() -> tuple[dict[str, str], str]:
    """Return usable HTTP(S) system proxies plus a short Chinese note for PAC / SOCKS cases."""
    raw = urllib.request.getproxies()
    usable = {k: v for k, v in raw.items() if k in ("http", "https") and v.lower().startswith(("http://", "https://"))}
    if usable:
        p = usable.get("https") or usable.get("http")
        return usable, f"系统代理 {p}"
    socks = next((v for v in raw.values() if "socks" in v.lower()), None)
    if socks:
        return {}, f"直连（检测到仅 SOCKS 代理 {socks}，工具仅支持 HTTP 代理，请改开 HTTP 系统代理或加 --proxy）"
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as k:
            pac, _ = winreg.QueryValueEx(k, "AutoConfigURL")
            if pac:
                return {}, "直连（检测到 PAC 自动代理脚本，工具不读 PAC；如连不上请改用梯子的系统代理或加 --proxy）"
    except Exception:  # noqa: BLE001
        pass
    return {}, "直连"


def _make_ssl_context(*, tls12_only: bool = True) -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    if tls12_only:
        # OpenSSL 3.5+ (Python 3.14) enables X25519MLKEM768 by default, making ClientHello ~1529 bytes
        # (>1460 MSS, 2 TCP packets). Many home routers / PPPoE / middleboxes drop fragmented ClientHello,
        # causing "_ssl.c: The handshake operation timed out". TLS 1.2 keeps ClientHello ~196 bytes (1 packet).
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _make_opener(proxy: str | None = None, *, direct: bool = False, rotate: int = 0,
                 tls12_only: bool = True) -> urllib.request.OpenerDirector:
    class _HConn(_IPv4HTTPConnection):
        _rotate = rotate

    class _HSConn(_IPv4HTTPSConnection):
        _rotate = rotate

    class _HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(_HConn, req)

    class _HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(_HSConn, req, context=self._context)

    handlers = [_HTTPHandler(), _HTTPSHandler(context=_make_ssl_context(tls12_only=tls12_only))]
    if direct:
        handlers.insert(0, urllib.request.ProxyHandler({}))
    elif proxy:
        handlers.insert(0, urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    else:
        usable, _ = _system_proxy_info()
        handlers.insert(0, urllib.request.ProxyHandler(usable))
    return urllib.request.build_opener(*handlers)


class Api:
    def __init__(self, base: str, token: str | None, proxy: str | None = None):
        self.base, self.token, self.proxy = base.rstrip("/"), token, proxy
        self._prefer_direct = False

    def _req(self, method: str, path: str, body: bytes | None = None, ctype="application/json", headers=None,
             auth=True, timeout=60.0) -> dict:
        h = {"User-Agent": f"BallrainPlay/{VERSION}", "Accept": "application/json"}
        if body is not None:
            h["Content-Type"] = ctype
        if auth and self.token:
            h["Authorization"] = f"Bearer {self.token}"
        h.update(headers or {})
        url = self.base + (path if path.startswith("/v1/") else API + path)  # /v1/oauth/login is shared with other services
        # Up to 3 attempts on network/TLS-handshake failure:
        #   1) IPv4-first + single-packet TLS 1.2 (196B ClientHello, avoids OpenSSL 3.5 PQ 1529B fragmentation)
        #   2) IPv4-first (next IP) + default TLS 1.3
        #   3) Direct fallback (if an implicit system proxy failed) + TLS 1.2
        usable_sys, _ = _system_proxy_info()
        has_sys_proxy = (not self.proxy) and bool(usable_sys)
        attempts = [
            (self._prefer_direct, 0, True, min(timeout, 20.0)),
            (self._prefer_direct, 1, False, min(timeout, 25.0)),
            (not self._prefer_direct if has_sys_proxy else self._prefer_direct, 2, True, timeout),
        ]
        last_err = None
        for idx, (direct, rot, tls12, t_out) in enumerate(attempts):
            req = urllib.request.Request(url, data=body, method=method, headers=h)
            opener = _make_opener(self.proxy, direct=direct, rotate=rot, tls12_only=tls12)
            try:
                with opener.open(req, timeout=t_out) as r:
                    data = r.read(8 << 20)
                if direct != self._prefer_direct and has_sys_proxy:
                    self._prefer_direct = direct
                return json.loads(data)
            except urllib.error.HTTPError as e:
                data = e.read(1 << 16)
                try:
                    o = json.loads(data)
                    rs = o.get("reason") or {}
                    msg = rs.get("message") or (rs.get("params") or {}).get("detail") or rs.get("code") or e.code
                    raise ServerError(f"{msg}（{rs.get('code', e.code)}）", e.code) from None
                except ValueError:
                    raise ServerError(f"服务端返回 HTTP {e.code}", e.code) from None
            except (urllib.error.URLError, OSError, TimeoutError, ssl.SSLError) as e:
                last_err = e
                reason = str(getattr(e, "reason", e)).lower()
                is_handshake_or_conn = any(k in reason for k in ("handshake", "timed out", "timeout", "refused",
                                                                 "reset", "unreachable", "eof", "ssl"))
                if idx + 1 >= len(attempts) or (method not in ("GET", "HEAD") and not is_handshake_or_conn):
                    break
                time.sleep(0.5)
        detail = getattr(last_err, "reason", last_err)
        hint = "（如浏览器能打开网页，请确认已开梯子的“HTTP 系统代理”而非 PAC/浏览器插件，或加 --proxy http://127.0.0.1:端口）"
        raise ServerError(f"连不上服务端：{detail}{hint}") from None

    def post_json(self, path, obj, **kw):
        return self._req("POST", path, json.dumps({"protocol": 1, **obj}).encode("utf-8"), **kw)


def login(api: Api) -> str:
    o = api.post_json("/v1/oauth/login", {"type": "login_start", "client_version": VERSION}, auth=False)
    if o.get("type") != "login_started":
        raise ServerError(f"登录失败：{o}")
    say("")
    say("用 Ballance 论坛账号登录。浏览器会打开登录页，请核对页面上的登录代码和这里的一样：")
    say(f"    登录代码：{o['user_code']}")
    say(f"    如果浏览器没有自动打开，请手动打开：{o['browser_url']}")
    try:
        webbrowser.open(o["browser_url"])
    except Exception:  # noqa: BLE001
        pass
    t_end = time.time() + float(o.get("expires_in_s", 600))
    while time.time() < t_end:
        time.sleep(float(o.get("poll_s", 2)))
        r = api.post_json("/v1/oauth/login", {"type": "login_poll", "login_id": o["login_id"], "poll_secret": o["poll_secret"]},
                          auth=False)
        st = r.get("status")
        if st == "ok":
            tok = r["token"]
            (PLAY / "token").write_text(tok, encoding="ascii")
            u = r.get("user") or {}
            say(f"登录成功：{u.get('nickname') or u.get('username')}")
            return tok
        if st in ("refused", "expired"):
            rs = r.get("reason") or {}
            raise ServerError(f"没有登录成功：{rs.get('message', st)}")
    raise ServerError("登录超时，请重试")


# ================================================================================================ game copy
OVERLAY = "overlay"  # in the package: the files we put on top of the player's game (BML+, BallancePlayer, BallrainIO)
SKIP_TOP = {"ModLoader", "help"}
SKIP_FILES = {"BuildingBlocks/BMLPlus.dll", "BuildingBlocks/BML.dll", "BuildingBlocks/Hooks.dll", "BuildingBlocks/Hooks.json",
              "BuildingBlocks/AngelScript.dll", "Bin/Player.exe", "Bin/Player.ini", "Player.ini"}
COPY_DIRS = ("3D Entities", "Sounds", "Textures", "Text", "Managers", "Plugins", "RenderEngines", "BuildingBlocks", "Bin")
COPY_FILES = ("base.cmo", "Database.tdb")
NON_GAME_DLLS = {"gamenetworkingsockets.dll", "abseil_dll.dll", "libcrypto-3.dll", "libprotobuf.dll"}
CHECK_FILES = ("base.cmo", "Database.tdb", "3D Entities/Level/Level_01.NMO", "Bin/VxMath.dll", "Bin/CK2.dll",
               "BuildingBlocks/physics_RT.dll")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def overlay_dir() -> Path:
    for d in (HERE.parent / OVERLAY, HERE / OVERLAY):
        if d.is_dir():
            return d
    raise SystemExit("找不到 overlay 文件夹（试玩包不完整）")


def check_ballance_dir(src: Path) -> str | None:
    if not (src / "base.cmo").is_file() or not (src / "3D Entities").is_dir():
        return f"{src} 不像是 Ballance 的安装目录（没有 base.cmo 或 3D Entities）"
    phys = src / "BuildingBlocks" / "physics_RT.dll"
    if not phys.is_file():
        return f"{src} 里没有 BuildingBlocks/physics_RT.dll"
    if sha256(phys) != PHYSICS_RT_SHA256:
        return "BuildingBlocks/physics_RT.dll 不是 2002 原版（可能被 mod 或补丁替换过），试玩需要原版物理"
    return None


def setup_game(src: Path) -> Path:
    """Copy the player's own Ballance files into PLAY/game (never touching src), then our overlay on top."""
    err = check_ballance_dir(src)
    if err:
        raise SystemExit(err)
    dst = PLAY / "game"
    if dst.exists():
        shutil.rmtree(dst)
    tmp = PLAY / "game.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    n = 0
    for f in COPY_FILES:
        shutil.copy2(src / f, tmp / f)
        n += 1
    for d in COPY_DIRS:
        if not (src / d).is_dir():
            if d in ("Plugins", "RenderEngines", "Managers", "BuildingBlocks", "Bin", "3D Entities"):
                raise SystemExit(f"{src} 缺少 {d} 文件夹")
            continue
        for p in (src / d).rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(src).as_posix()
            if rel in SKIP_FILES or p.suffix.lower() in (".log",) or p.name.lower() in NON_GAME_DLLS:
                continue
            if d == "Bin" and p.parent != src / "Bin":
                continue  # only Bin's own files
            q = tmp / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            n += 1
    ov = overlay_dir()
    for p in ov.rglob("*"):
        if p.is_file():
            q = tmp / p.relative_to(ov)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    tmp.rename(dst)
    say(f"已复制 {n} 个游戏文件到 {dst}，并装上 BML+ / BallancePlayer / BallrainIO")
    return dst


def sync_overlay(game: Path) -> int:
    """Bring the game copy's mod files (BML+, BallancePlayer, BallrainIO, configs) up to this package's overlay: a newer
    client may ship a newer BallrainIO than the one the copy was made with. Returns the number of files replaced."""
    ov = overlay_dir()
    n = 0
    for p in ov.rglob("*"):
        if not p.is_file():
            continue
        q = game / p.relative_to(ov)
        if p.suffix.lower() in (".ini", ".cfg") and q.is_file():
            continue  # settings the game rewrites (window size and place, BML options): the player's own stay
        try:
            same = q.is_file() and q.stat().st_size == p.stat().st_size and sha256(q) == sha256(p)
        except OSError:
            same = False
        if not same:
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            n += 1
    return n


def open_game_for_settings(game: Path) -> None:
    """Start the game copy as a plain game (no hand-over: the mod stays idle without its variables) so the player can
    change Ballance's own settings (keys, sound, graphics), and wait until it is closed."""
    import subprocess
    exe = game / "Bin" / "Player.exe"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("BALLRAIN_", "BMMO_"))}
    say("游戏已打开：在游戏的“选项”里调好按键、声音、画面等设置，然后退出游戏，这里会自动回到任务列表。")
    say("（这次只是调设置，不会交接，也不会上传记录。）")
    try:
        subprocess.run([str(exe)], cwd=str(exe.parent), env=env)
    except OSError as e:
        say(f"打不开游戏：{e}")
        return
    say("游戏已关闭，设置已保存在游戏副本里。")


def game_hashes(game: Path) -> dict:
    return {f: (sha256(game / f) if (game / f).is_file() else None) for f in CHECK_FILES}


# ================================================================================================ keyboard
# The client reads only its own hotkeys; the player's game keys are read by the game (its own key settings) and
# recorded by BallrainIO 0.3.7, as TASSupport records.
VK = {"f5": 0x74, "f6": 0x75, "f7": 0x76, "f10": 0x79}
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetAsyncKeyState.restype = ctypes.c_short
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
KEYBOARD_OFF = False


def key_down(name: str) -> bool:
    return False if KEYBOARD_OFF else bool(_user32.GetAsyncKeyState(VK[name]) & 0x8000)


class Edge:
    def __init__(self, name):
        self.name, self.prev = name, key_down(name)

    def __call__(self) -> bool:
        now = key_down(self.name)
        hit = now and not self.prev
        self.prev = now
        return hit


def wait_until(t_due: float) -> None:
    while True:
        d = t_due - time.perf_counter()
        if d <= 0:
            return
        if d > 0.0016:
            time.sleep(d - 0.0006)


# ================================================================================================ start view
# The player can have the camera turned a quarter turn before the hand-over. It is an ordinary Shift + arrow press in
# one of the last prefix frames, so the round's .tas replays it like any other key and BallrainIO needs no change.
# Measured on the retail game (2026-12-03, docs/play-service.md):
# - physics steps on every second frame (132 Hz at 264 fps); Shift + arrow on a frame WITHOUT a step leaves the ball
#   bit-identical up to the end of the turn, also while the prefix holds left / right (on a frame with a step it does
#   not: that step runs without any key force, the held up / down included);
# - Cam_OrientRef (the directions the arrow keys push along) jumps during frame press + 67, and that step runs
#   without key forces; a turn that ends before the hand-over therefore changes where the ball arrives.
# So the press goes to frame k - 67 or k - 66 (the one without a step): the view swings during the last quarter second
# of the countdown, the ball arrives at the hand-over exactly as in the prefix, and the keys follow the new view from
# the player's first or second frame on. A half turn would need a second press after the hand-over: not offered.
TURN_FRAMES = 67
# Start views. A prefix made under a view (completion "view": the camera was turned in the level intro, before the ball
# exists, and the AI drove under it from its first frame, ballrain.play.views) is replayed unchanged. Without such a
# prefix the client turns itself (StartTurn): a quarter in the last frames before the hand-over, ready in the player's
# first frame; for 180 degrees ("B") that quarter and a second press of the same arrow in the frame the first turn ends
# (the hand-over frame or the one after), ready 67 frames later. Both presses cannot go before the hand-over without
# changing the ball (measured), so the first frames after it (LIVE_DELAY) are still sent by the client.
VIEWS = {"L": "左转 90°（等于按一次 Shift+←）", "R": "右转 90°（等于按一次 Shift+→）", "B": "掉头 180°（等于按两次 Shift+←）"}
TURNS = ("L", "R")
_VIEW_ORDER = ("L", None, "R", "B")
LIVE_DELAY = 2  # frames after the hand-over the client still sends when the second press of "B" is due
# ask the service for a prefix made under the chosen start view (0.1.27; --view-prefix / --no-view-prefix for one run).
# The service answers with one when it has it in stock for the spot it draws, else with an ordinary prefix, and the
# client then turns the view itself as above.
PREFIX_VIEWS = True


def view_request(args) -> dict:
    """What a completion request says about the start view: {"view": v} for --view (whatever spot is drawn), else the
    saved choices {"views": {spot: view}}; {} when prefixes made under a view are not asked for or nothing is chosen."""
    on = (PREFIX_VIEWS or getattr(args, "view_prefix", False)) and not getattr(args, "no_view_prefix", False)
    if not on:
        return {}
    v = getattr(args, "view", None)
    if v in VIEWS:
        return {"view": v}
    m = {str(k): x for k, x in (load_cfg().get("views") or {}).items() if x in VIEWS}
    return {"views": m} if m else {}


def prefix_view(comp) -> str | None:
    """The start view the completion's prefix was made under, or None (the AI's view)."""
    v = (comp or {}).get("view")
    return v if v in VIEWS else None


def prefix_view_report(view: str, cam_ref, expect=None) -> dict:
    """round.json "start_view" of a round on a prefix made under a start view: nothing was pressed by the client.
    expect: the camera quarter the prefix was recorded with at its hand-over (completion "ref_quarter"), if known."""
    q = ref_quarter(cam_ref[0]) if len(cam_ref) else -1
    off = off_quarter(cam_ref[:4])
    ok = q >= 0 and off < OFF_QUARTER_DEG and (expect is None or int(expect) == q)
    r = {"view": view, "by": "prefix", "done": bool(ok), "ref_quarter": q, "off_quarter_deg": off}
    if expect is not None:
        r["ref_quarter_expected"] = int(expect)
    return r


def view_name(v) -> str:
    return VIEWS.get(v, "AI 的视角（不转）")


def view_how(v, pview) -> str:
    """How this round gets the view v (for the line printed before the round)."""
    if v not in VIEWS:
        return ""
    if pview == v:
        return "，这条前缀生成时就转好了"
    if v in TURNS:
        return "，交接前的最后 0.25 秒自动转好，交接时不要按着 Shift"
    return "，交接前转一次、交接后马上再转一次，交接后 67 帧转好（正常速度 0.25 秒，0.25 倍慢放约 1 秒），这期间方向键按只转了 90° 算；交接时不要按着 Shift"


def get_view(spot: str):
    v = (load_cfg().get("views") or {}).get(str(spot))
    return v if v in VIEWS else None


def set_view(spot: str, v) -> None:
    c = load_cfg()
    views = dict(c.get("views") or {})
    if v in VIEWS:
        views[str(spot)] = v
    else:
        views.pop(str(spot), None)
    c["views"] = views
    save_cfg(c)


class ViewKeys:
    """F6 / F7: the start view of the next rounds at this spot, one step left / right (左转 - 不转 - 右转 - 掉头), saved."""

    def __init__(self, spot: str, args=None):
        self.spot, self.args = str(spot), args
        self.left, self.right = Edge("f6"), Edge("f7")

    def poll(self) -> None:
        d = (1 if self.right() else 0) - (1 if self.left() else 0)
        if not d:
            return
        i = _VIEW_ORDER.index(get_view(self.spot))
        v = _VIEW_ORDER[min(len(_VIEW_ORDER) - 1, max(0, i + d))]
        set_view(self.spot, v)
        if self.args is not None and getattr(self.args, "view", None):
            self.args.view = None  # a --view from the command line stops applying once the player chooses
        say(f"  下一局起步视角：{view_name(v)}")


OFF_QUARTER_DEG = 0.05  # Cam_OrientRef this far from a quarter turn counts as off (float32 rounding is 1e-4)


def off_quarter(cam_ref) -> float:
    """Largest distance in degrees of the Cam_OrientRef yaw from a quarter turn over the given rows (0.0 without a
    camera). With a start view the turn's last frame is the hand-over frame (press + 66): Shift + arrow newly down in
    that frame restarts the turn before Cam_OrientRef is set, and the camera stays 90 * frame time / 250 ms = 1.36
    degrees off the quarter for the whole round (retail: -88.6363 instead of -90)."""
    m = np.asarray(cam_ref, np.float64)
    if m.ndim != 3 or not len(m):
        return 0.0
    y = np.degrees(np.arctan2(m[:, 2, 0], m[:, 2, 2]))
    d = np.abs(y - 90.0 * np.round(y / 90.0))
    d = d[np.isfinite(d)]
    return round(float(d.max()), 4) if len(d) else 0.0


OFF_QUARTER_MSG = ("  注意：这一局的视角偏了 {:.2f}°。原因是交接的那一瞬间按着 Shift+方向键；"
                   "起步视角已经替你转好，交接时不要按 Shift（方向键可以提前按住）。")


def ref_quarter(m) -> int:
    """Quarter turn (0..3) of a Cam_OrientRef matrix (yaw of its z row), -1 without a camera."""
    m = np.asarray(m, np.float64)
    if not np.isfinite(m).all():
        return -1
    return int(round(float(np.degrees(np.arctan2(m[2][0], m[2][2]))) / 90.0)) % 4


class StartTurn:
    """Places the Shift + arrow press of a chosen start view while the client sends the last prefix frames one by one.
    frame(f, fr, s) before frame f is sent (returns fr or an edited copy), ran(f, s) after it ran. For "B" (180
    degrees) the press is a left one and after(f) gives the keys of the frames the client still sends after the
    hand-over (live_delay of them): the second press, in frame press + 67."""

    def __init__(self, view, tail, k: int):
        from ballrain import tas
        self.twice = view == "B"
        self.view = "L" if self.twice else (view if view in TURNS else None)
        self.k, self.press, self.on_step, self.why = int(k), None, None, None
        self._psi, self._t = {}, None
        if self.view is None:
            return
        last = np.asarray(tail["keys"][-(2 * TURN_FRAMES + 8):]).astype(np.int64)
        if len(tail) < TURN_FRAMES + 8:
            self._skip("交接前由工具送的帧太少")
        elif (last & (tas.KEY_SHIFT | tas.KEY_ESC)).any():
            self._skip("AI 在交接前自己转了视角或暂停过")

    def _skip(self, why: str) -> None:
        self.view, self.why = None, why

    @staticmethod
    def _last_psi(s):
        o = s.tracker.obs
        return float(o.time["last_psi"]) if (o is not None and o.time is not None) else None

    def frame(self, f: int, fr, s):
        if self._t is None:
            self._t = self._last_psi(s)
        if self.view is None or self.press is not None or f < self.k - TURN_FRAMES:
            return fr
        h = [self._psi.get(f - j) for j in range(1, 7)]  # did frames f-1 .. f-6 run a physics step
        if None in h or any(h[j] == h[j + 1] for j in range(5)):
            self._skip("物理步不是隔一帧一次（游戏暂停或卡住了）")
            return fr
        if h[1]:  # frame f - 2 ran a step, so frame f runs one too: the next frame does not
            if f > self.k - TURN_FRAMES:
                self._skip("没等到不算物理的那一帧")
            return fr
        from ballrain import tas
        a, b = (tas.KEY_LEFT, tas.KEY_RIGHT) if self.view == "L" else (tas.KEY_RIGHT, tas.KEY_LEFT)
        out = fr.copy()
        out["keys"][0] = (int(fr["keys"][0]) & ~b) | tas.KEY_SHIFT | a
        self.press = int(f)
        return out

    @property
    def press2(self):
        """Frame of the second press of "B": the frame the first turn ends in (the hand-over frame or the next)."""
        return self.press + TURN_FRAMES if (self.twice and self.press is not None) else None

    def after(self, f: int) -> int:
        """Keys of frame f >= k while the client still sends the frames (the game reads its keyboard from frame
        k + LIVE_DELAY on): Shift + arrow in the frame of the second press, nothing otherwise."""
        from ballrain import tas
        if self.press2 is not None and int(f) == self.press2:
            return tas.KEY_SHIFT | (tas.KEY_LEFT if self.view == "L" else tas.KEY_RIGHT)
        return 0

    def ran(self, f: int, s) -> None:
        t = self._last_psi(s)
        self._psi[f] = t != self._t
        self._t = t
        if f == self.press:
            self.on_step = bool(self._psi[f])

    def report(self, view, cam_ref, frames_done) -> dict | None:
        """round.json "start_view": what was asked, where the press went, and when Cam_OrientRef jumped (from the
        round's rows; rows[0] is the hand-over). None when no view was asked."""
        if view not in VIEWS:
            return None
        if self.press is None:
            return {"view": view, "done": False, "why": self.why or "没按下"}
        q = [ref_quarter(m) for m in cam_ref]
        j = next((i for i in range(1, len(q)) if q[i] != q[0] and q[i] >= 0), None)
        jump = int(frames_done[j]) - 1 if j is not None else None
        if self.twice:
            # the second turn: Cam_OrientRef changes again 67 frames after the second press
            j2 = next((i for i in range(j + 1, len(q)) if q[i] != q[j] and q[i] >= 0), None) if j is not None else None
            jump2 = int(frames_done[j2]) - 1 if j2 is not None else None
            off = off_quarter(cam_ref[:TURN_FRAMES + 6])
            ok = (jump == self.press + TURN_FRAMES and not self.on_step and jump2 == self.press2 + TURN_FRAMES
                  and q[j2] == (q[0] + 2) % 4 and off < OFF_QUARTER_DEG)
            r = {"view": view, "done": bool(ok), "press_frame": self.press, "press_on_physics_step": self.on_step,
                 "ref_jump_frame": jump, "press2_frame": self.press2, "ref_jump2_frame": jump2, "ref_quarter_before": q[0],
                 "ref_quarter_after": q[j2] if j2 is not None else (q[j] if j is not None else None), "off_quarter_deg": off}
            if jump2 is None and len(q) < TURN_FRAMES + 4:
                r["why"] = "这一局在第二次转完之前就结束了"
            return r
        off = off_quarter(cam_ref[:4])  # the frames around the jump: a fresh Shift + arrow in the hand-over frame
        return {"view": view, "done": bool(jump == self.press + TURN_FRAMES and not self.on_step and off < OFF_QUARTER_DEG),
                "press_frame": self.press, "press_on_physics_step": self.on_step, "ref_jump_frame": jump,
                "ref_quarter_before": q[0], "ref_quarter_after": q[j] if j is not None else None,
                "off_quarter_deg": off}


# ================================================================================================ one round
FIELDS = ("frames_done", "ball_pos", "ball_vel", "keys", "cam_ref", "n_contacts", "sr_ms", "sector", "ball_type",
          "ball_found", "wall_s", "act_ms")
DTYPES = (np.int64, np.float64, np.float64, np.int32, np.float32, np.int16, np.float64, np.int16, np.uint8, bool,
          np.float64, np.float32)
STOP = ("BallOff", "LevelFinish", "GameOver")


def ball_pos(s):
    o = s.tracker.obs
    b = o.ball if o is not None else None
    return np.asarray(b["pos"], np.float64) if (b is not None and b["found"]) else np.full(3, np.nan)


def snapshot(s, keys: int, t_wall: float, act_ms: float) -> tuple:
    o = s.tracker.obs
    b = o.ball if o is not None else None
    found = bool(b is not None and b["found"])
    pos = np.asarray(b["pos"], np.float64) if found else np.full(3, np.nan)
    vel = (np.asarray(b["speed"], np.float64) + np.asarray(b["speed_change"], np.float64)) if found else np.full(3, np.nan)
    btype = int(b["type"]) if b is not None else 255
    cam = (np.asarray(o.cams["cams"][0]["matrix"], np.float32).reshape(4, 3) if o is not None and o.cams is not None
           else np.full((4, 3), np.nan, np.float32))
    nc = (int((o.mind["gap"] < 0.1).sum()) if len(o.mind) else 0) if (o is not None and o.mind is not None) else -1
    sr = s.tracker.sr_ms
    return (int(s.frames_done), pos, vel, int(keys), cam, nc, float(sr) if sr is not None else np.nan,
            int(s.tracker.sector), btype, found, float(t_wall), float(act_ms))


LEAD_S = 3.0  # the last seconds before the hand-over run at normal speed, with the in-game countdown (BallrainIO 0.3.4)


def _progress(s, fast: int, lead_s: float, stop) -> None:
    """Console bar while the game replays the first part of the prefix at full speed (the mod's frame counter in the
    shared-memory header), with the time left until the hand-over."""
    t0, f0, t_f0, shown = time.perf_counter(), None, None, False
    while not stop.wait(0.25):
        fd = 0
        try:
            if s.chan is not None:
                fd = int(s.chan.header()["frames_done"])
        except Exception:  # noqa: BLE001  (the channel is not up yet)
            pass
        now = time.perf_counter()
        if fd <= 0 or fast <= 0:
            line = f"  启动游戏…… {now - t0:4.0f} 秒"
        else:
            if f0 is None:
                f0, t_f0 = fd, now
            rate = (fd - f0) / (now - t_f0) if now - t_f0 > 0.5 and fd > f0 else 0.0
            left = ((fast - fd) / rate if rate > 0 else 0.0) + lead_s
            done = min(1.0, fd / fast)
            bar = "#" * int(30 * done) + "-" * (30 - int(30 * done))
            line = f"  回放到交接点 [{bar}] {100 * done:3.0f}%  离接手还有约 {left:3.0f} 秒"
        sys.stdout.write(chr(13) + line + "   ")
        sys.stdout.flush()
        shown = True
    if shown:
        sys.stdout.write(chr(10))
        sys.stdout.flush()


def safe_split(frames, k: int, lead_frames: int, margin: int = 132) -> int:
    """Where the fast replay stops: lead_frames before the hand-over k, moved earlier while the game would be paused
    there. The prefixes pause with Esc (a press toggles the pause menu, e.g. to collect the following balls), and a
    replay stopped inside a pause cannot hand over (no game frame runs while the menu is open). Not paused = an even
    number of Esc presses before the split, and none in the margin before it. 0 = the whole prefix is sent at normal
    speed by the client."""
    from ballrain import tas
    esc = (np.asarray(frames["keys"][:k]) & tas.KEY_ESC) != 0
    press = np.flatnonzero(esc & ~np.concatenate([[False], esc[:-1]]))  # frames where Esc goes down
    j = max(0, k - max(0, int(lead_frames)))
    while j > 0:
        before = int(np.searchsorted(press, j))  # presses at frames < j
        near = before > 0 and press[before - 1] >= j - margin
        if before % 2 == 0 and not near and not esc[j - 1]:
            return j
        j = int(press[before - 1]) if before > 0 else 0  # jump back to just before that press, then re-check
    return 0


def start_game(comp: dict, prefix: Path, run_dir: Path, hidden: bool, lead_frames: int, live_delay: int = 0):
    """Launch the game and let the mod replay the prefix up to lead_frames before the hand-over (full speed, console
    progress bar). Returns (session, the remaining prefix frames, which the caller sends at normal speed).
    live_delay: the game reads its own keyboard from frame k + live_delay on (the mod's countdown ends there too);
    the frames before are the client's (StartTurn.after)."""
    import threading
    from ballrain import instances, tas
    from ballrain.client import AgentSession, GameLauncher, SessionConfig
    os.environ["BALLRAIN_VISIBLE"] = "0" if hidden else "1"
    if hidden:
        os.environ.pop("BALLRAIN_AUDIO", None)
        os.environ.pop("BALLRAIN_FOCUS", None)
    else:
        os.environ["BALLRAIN_AUDIO"] = "1"
        os.environ["BALLRAIN_FOCUS"] = "1"
    os.environ["BALLRAIN_NOFOCUS"] = "0"
    os.environ["BALLRAIN_LIVE_KEYS"] = "1"  # BallrainIO 0.3.7: from the hand-over frame on, the game reads its own keyboard
    instances.LAUNCH_RECIPE = instances.launch_direct
    gc = instances.get_copy("game", PLAY)
    if instances.running_in_copy(gc):
        raise RuntimeError("试玩用的游戏已经在运行，请先关掉它")
    frames = tas.load_raw(prefix)
    k = len(frames)
    lead = k - safe_split(frames, k, int(lead_frames))
    fast = run_dir / "prefix_fast.bin"
    tas.save_raw(fast, frames[:k - lead])
    os.environ["BALLRAIN_BANNER_FRAME"] = str(k + int(live_delay))   # BallrainIO 0.3.4 draws the countdown from frame k - lead on
    os.environ["BALLRAIN_BANNER_LEAD"] = str(lead)
    sc = SessionConfig(level=int(comp.get("level", 1)), out_dir=run_dir / "game", copy="game", timeout_ms=30 * 60 * 1000,
                       max_frames=400000, skip_render=False, prefix=fast, trace=False, launch="direct")
    s = AgentSession(sc, GameLauncher("game", runtime=PLAY, recipe=instances.launch_direct))
    stop = threading.Event()
    th = threading.Thread(target=_progress, args=(s, k - lead, lead / 264.0, stop), daemon=True)
    th.start()
    try:
        s.start()
        # the intro as BallanceEnv._intro (after a prefix past the spawn it has nothing to do)
        if not s.tracker.flags.started:
            s.run_until(0, ["StartLevel"], DELTA)
        if int(comp.get("level", 1)) == 1 and not s.tracker.flags.cam_nav and not s.ended:
            pulse = tas.make_frames([DELTA, DELTA], [tas.KEY_Q, 0])
            for _ in range(200):
                if s.ended or s.tracker.flags.cam_nav or s.tracker.flags.ball_nav:
                    break
                s.act(pulse, repeat=1, stop=["CamNavActive", "BallNavActive", "GameOver"])
        if not s.tracker.flags.ball_nav and not s.ended:
            s.run_until(0, ["BallNavActive", "GameOver", "LevelFinish"], DELTA)
    finally:
        stop.set()
        th.join(2.0)
    return s, frames[int(s.frames_done):k]


def mod_keys(s, frames, k: int):
    """The frames as the mod ran them (its frame log, BallrainIO 0.3.7): before the hand-over the same as sent, after
    it the keys the game read itself. Returns (frames, True), or (the sent frames, False) when the log is missing or
    its first k frames differ from what was sent."""
    from ballrain import tas
    p = s.mod_framelog()
    try:
        fl = tas.load_raw(p) if p else None
    except Exception:  # noqa: BLE001
        fl = None
    if fl is None or len(fl) != len(frames) or len(fl) < k or fl[:k].tobytes() != frames[:k].tobytes():
        return frames, False
    return fl.copy(), True


def play_round(comp: dict, prefix: Path, run_dir: Path, args, hashes: dict) -> dict:
    from ballrain import tas
    from ballrain.protocol import Ev
    from ballrain.transport import PeerGone, Timeout
    speed = float(args.speed) if args.speed is not None else 1.0  # normal speed; --speed is a debugging option
    period = (1.0 / (264.0 * speed)) if speed > 0 else 0.0
    lead_period = (1.0 / 264.0) if period else 0.0  # countdown always runs at 1.0x normal speed, even in slow-mo
    spot = str(comp.get("spot") or comp["task"])
    pview = prefix_view(comp)  # the prefix already has this view: nothing to press
    view = getattr(args, "view", None) or get_view(spot)
    view = None if pview else (view if view in VIEWS else None)
    say(f"启动游戏，回放到交接点（{comp['prefix_frames']} 帧）……")
    s, tail = start_game(comp, prefix, run_dir, args.hidden, int(LEAD_S * 264), LIVE_DELAY if view == "B" else 0)
    turn = StartTurn(view, tail, int(s.frames_done) + len(tail))
    # the last frames of the prefix at normal speed: the player sees the approach (and the mod's countdown), no pause
    if len(tail):
        say(f"  {len(tail) / 264.0:.0f} 秒后交给你，先看着……")
    t0 = time.perf_counter()
    f0 = int(s.frames_done)
    for i in range(len(tail)):
        if lead_period:
            wait_until(t0 + i * lead_period)
        try:
            s.act(turn.frame(f0 + i, tail[i:i + 1], s), repeat=1)
        except Exception as e:  # noqa: BLE001  (the game was closed during the approach)
            s.close(kill=True)
            raise RuntimeError(f"游戏在交接前退出了：{type(e).__name__}") from None
        turn.ran(f0 + i, s)
    k = int(s.frames_done)
    expect = np.asarray(comp["expect_pos"], np.float64)
    p = ball_pos(s)
    dev = float(np.max(np.abs(p - expect))) if np.isfinite(p).all() else float("inf")
    tries = [{"try": 0, "frame": k, "max_abs_dev": dev, "wall_s": round(time.perf_counter() - t0, 1)}]
    if k != int(comp["prefix_frames"]) or dev > float(comp.get("tol", 1e-6)):
        say(f"  提示：这次交接的状态和服务端记录的差了一点（偏差 {dev:.3g}），照样玩，记录会标出来。")
    rows = [snapshot(s, -1, 0.0, 0.0)]
    sr0 = rows[0][6]
    f5, f10, vkeys = Edge("f5"), Edge("f10"), ViewKeys(spot, args)
    if view and turn.press is None:
        say(f"  这一局没能提前转视角（{turn.why}），请自己按 Shift 转。")
    say("  开始！（F5 = 换一个交接点重来，F10 = 回任务列表，F6 / F7 = 改下一局的起步视角）")
    one = tas.make_frames([DELTA], [0])
    end, n, late = None, 0, 0
    restart = quit_ = False
    t0 = t_start = time.perf_counter()
    try:
        while True:
            if period:
                due = t0 + n * period
                now = time.perf_counter()
                if now - due > 0.1:
                    late += 1
                    t0 += now - due
                    due = now
                wait_until(due)
            if args.no_keyboard and time.perf_counter() - t_start > args.no_keyboard:
                restart, end = True, "restart"
                break
            if f10():
                quit_, end = True, "quit"
                break
            if f5():
                restart, end = True, "restart"
                break
            vkeys.poll()
            keys = 0  # the player's keys: the game reads them itself (its own key settings), the mod records them
            ev0 = len(s.tracker.events)
            ta = time.perf_counter()
            try:
                ka = turn.after(int(s.frames_done))  # the second press of a 180 view, in a frame the client still sends
                s.act(tas.make_frames([DELTA], [ka]) if ka else one, repeat=1, stop=STOP)
            except (PeerGone, Timeout) as e:
                end = f"game_lost: {type(e).__name__}"
                s.ended = True
                break
            tb = time.perf_counter()
            n += 1
            rows.append(snapshot(s, keys, ta - t_start, (tb - ta) * 1000))
            codes = {c for _, c, _ in s.tracker.events[ev0:]}
            if Ev.BallOff in codes:
                end = "BallOff"
                break
            if Ev.LevelFinish in codes:
                end = "LevelFinish"
                break
            if Ev.GameOver in codes:
                end = "GameOver"
                break
            if s.ended:
                end = f"ended:{s.end_reason_name}"
                break
    except KeyboardInterrupt:
        end, quit_ = "ctrl_c", True
    wall = time.perf_counter() - t_start
    sr_fin = s.sr_at_levelfinish
    frames = s.frame_log().copy()
    try:
        s.stop()
    except Exception:  # noqa: BLE001
        pass
    finally:
        s.close(kill=True)
    frames, keys_ok = mod_keys(s, frames, k)
    if keys_ok:
        kk = frames["keys"][k:k + len(rows) - 1]
        rows = rows[:1] + [r[:3] + (int(x),) + r[4:] for r, x in zip(rows[1:], kk)]
    else:
        say("  这一局的按键记录没拿到（游戏没有正常结束），不上传。")
    arr = {f: np.asarray(c, dt) for f, c, dt in zip(FIELDS, list(zip(*rows)), DTYPES)}
    np.savez_compressed(run_dir / "round.npz", **arr, start_frame=k, delta_ms=np.float32(DELTA), speed=speed,
                        end_reason=str(end), mode="handover", task=comp["task"], prefix_sha256=comp["prefix_sha256"])
    tas.save(run_dir / "round.tas", frames)
    last_sr = arr["sr_ms"][-1]
    sr_ms = (float(sr_fin) if (end == "LevelFinish" and sr_fin is not None) else float(last_sr)) - sr0
    fin = arr["ball_pos"][arr["ball_found"]][-1] if arr["ball_found"].any() else None
    summary = {"client_version": VERSION, "completion_id": comp["completion_id"], "task": comp["task"], "goal": comp.get("goal"),
               "prefix_sha256": comp["prefix_sha256"], "prefix_frames": int(comp["prefix_frames"]),
               "handover_frame": k, "expect_pos": comp["expect_pos"],
               "handover_pos": [round(float(x), 6) for x in arr["ball_pos"][0]], "replay_tries": tries,
               "replay_matched": bool(tries and tries[-1]["max_abs_dev"] <= float(comp.get("tol", 1e-6))),
               "end": end, "finished": end == "LevelFinish", "fell": end == "BallOff",
               "frames": n, "sr_s_from_handover": round(sr_ms / 1000, 3), "final_frame": int(arr["frames_done"][-1]),
               "final_pos": None if fin is None else [round(float(x), 3) for x in fin],
               "final_sector": int(arr["sector"][-1]), "speed": speed,
               "pacing": {"wall_s": round(wall, 3), "fps": round(n / wall, 1) if wall > 0 else None,
                          "target_fps": round(264.0 * speed, 1) if speed > 0 else None, "rebases_100ms": late},
               "game_files": hashes, "tas_frames": int(len(frames)),
               "keys_source": "game" if keys_ok else "missing",
               "files": ["round.npz", "round.json", "round.tas"]}
    sv = (prefix_view_report(pview, arr["cam_ref"], comp.get("ref_quarter")) if pview
          else turn.report(view, arr["cam_ref"], arr["frames_done"]))
    if sv is not None:
        summary["start_view"] = sv
        if sv.get("off_quarter_deg", 0.0) >= OFF_QUARTER_DEG:
            say(OFF_QUARTER_MSG.format(sv["off_quarter_deg"]))
    (run_dir / "round.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    res = "过关" if summary["finished"] else ("掉落" if summary["fell"] else end)
    say(f"=== {res}：交接后 {n} 帧，SR {summary['sr_s_from_handover']:.3f} 秒，实际 {summary['pacing']['fps']} 帧/秒"
        f"（目标 {summary['pacing']['target_fps']}）")
    summary["_restart"], summary["_quit"], summary["_upload"] = restart, quit_, keys_ok
    return summary


# ================================================================================================ upload
def pack(run_dir: Path, comp_id: str) -> Path:
    out = PLAY / "outbox"
    out.mkdir(parents=True, exist_ok=True)
    z = out / f"{run_dir.name}__{comp_id}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for name in ("round.npz", "round.json", "round.tas"):
            if (run_dir / name).is_file():
                f.write(run_dir / name, name)
    return z


def outbox_zips() -> list[Path]:
    d = PLAY / "outbox"
    return sorted(d.glob("*.zip")) if d.is_dir() else []


def flush_outbox(api: Api) -> None:
    """Upload the waiting records. A record the server refuses for good (HTTP 4xx other than 401 / 408 / 429: unknown
    hand-over, too many records, broken or too large) leaves the outbox (the round stays in runs/); on no answer, a
    5xx, 401, 408 or 429 the rest wait for the next try (after the next round or at the next start)."""
    zips = outbox_zips()
    for i, z in enumerate(zips):
        cid = z.stem.split("__")[-1]
        try:
            r = api._req("POST", "/records", z.read_bytes(), ctype="application/zip", headers={"X-Completion-Id": cid})
        except ServerError as e:
            if e.status is not None and 400 <= e.status < 500 and e.status not in (401, 408, 429):
                z.unlink(missing_ok=True)
                say(f"  服务端不收记录 {z.stem.split('__')[0]}（{e}），已从待上传里删掉（这一局在 runs 里还留着）")
                continue
            left = len(zips) - i
            say(f"  有 {left} 条记录暂时没传上去（{e}），下一局结束或下次启动时再传；不想再传可以在任务列表里输入 c 清空")
            return
        z.unlink(missing_ok=True)
        say(f"  记录已上传（{r.get('size', 0) // 1024} KB）")


def clear_outbox() -> None:
    zips = outbox_zips()
    if not zips:
        say("没有未上传的记录。")
        return
    v = ask(f"要删掉 {len(zips)} 条未上传的记录吗？删掉后不会再上传（本地 runs 里的记录还留着）。输入 y 确认：")
    if v.strip().lower() != "y":
        say("没删。")
        return
    for z in zips:
        z.unlink(missing_ok=True)
    say(f"已清空 {len(zips)} 条未上传的记录。")


# ================================================================================================ main menu
def get_completion(api: Api, task: str, args=None) -> tuple[dict, Path]:
    c = api.post_json("/completions", {"type": "completion_request", "task": task, "client_version": VERSION,
                                       **view_request(args)})
    c.setdefault("task", c.get("stretch", task))
    raw = zlib.decompress(base64.b64decode(c["prefix_zb64"]))
    if hashlib.sha256(raw).hexdigest() != c["prefix_sha256"] or len(raw) != 8 * int(c["prefix_frames"]):
        raise ServerError("下载的交接数据校验失败")
    cache = PLAY / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / f"{c['prefix_sha256']}.bin"
    p.write_bytes(raw)
    return c, p


def run_stretch(api: Api, st: dict, args, hashes: dict) -> None:
    n = 0
    while True:
        try:
            comp, prefix = get_completion(api, st["id"], args)
        except ServerError as e:
            say(f"领交接点失败：{e}")
            return
        cat_tag = comp.get("task") or st.get("category") or st["id"]
        spot_label = comp.get("spot_name") or st.get("name") or st["id"]
        say(f"已领交接点：【{cat_tag}】{spot_label}")
        spot = str(comp.get("spot") or comp["task"])
        v = prefix_view(comp) or getattr(args, "view", None) or get_view(spot)
        say(f"起步视角：{view_name(v)}" + view_how(v, prefix_view(comp)) + "（F6 / F7 = 往左 / 往右改，下一局生效）")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = PLAY / "runs" / f"{stamp}_{st['id']}_{n:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            sm = play_round(comp, prefix, run_dir, args, hashes)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as e:  # noqa: BLE001  (the game closed or failed before or during the round: back to the list)
            say(f"这一局没能进行下去（{type(e).__name__}：{str(e)[:120]}），回到任务列表。")
            try:  # a game still open from this round (ours: the play copy) is closed
                from ballrain import instances
                gc = instances.get_copy("game", PLAY)
                for pid in instances.running_in_copy(gc):
                    instances.stop_handle(instances.ProcessHandle(pid, gc.exe), 0.1)
            except Exception:  # noqa: BLE001
                pass
            return
        n += 1
        if sm["_upload"]:
            pack(run_dir, comp["completion_id"])
        flush_outbox(api)
        if sm["_quit"] or (args.no_keyboard and n >= 2):
            return
        if sm["_restart"] or args.no_keyboard:  # tests (--no-keyboard) cannot press F5: the next round at once
            continue
        say("  F5 = 再来一局（新的交接点），F10 = 回任务列表，F6 / F7 = 改起步视角")
        f5, f10, vkeys = Edge("f5"), Edge("f10"), ViewKeys(spot, args)
        while True:
            if f5():
                break
            if f10():
                return
            vkeys.poll()
            time.sleep(0.02)


def main() -> int:
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            try:
                st.reconfigure(encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass
    ap = argparse.ArgumentParser(description="Ballrain 试玩工具")
    ap.add_argument("--server", default=None, help="服务端地址（默认 config.json 里的，或 https://ballrain.swung0x48.com）")
    ap.add_argument("--proxy", default=None, help="HTTP 代理地址（如 http://127.0.0.1:7890；不填则跟随系统代理并自动回退直连）")
    ap.add_argument("--token", default=None, help="直接填入在网页领到的令牌（跳过自动浏览器轮询登录）")
    ap.add_argument("--ballance", type=Path, default=None, help="你的 Ballance 安装目录（只在第一次需要）")
    ap.add_argument("--task", "--stretch", dest="stretch", default=None, help="直接玩这个任务（任务列表里的编号或 id）")
    ap.add_argument("--speed", type=float, default=None, help="调试用：游戏速度倍数（默认 1 = 正常速度，0.25 = 1/4 慢动作）")
    ap.add_argument("--view", choices=("L", "R", "B"), default=None,
                    help="起步视角：L = 交接前自动左转 90°（Shift+←），R = 右转 90°；不填用上次按 F6 / F7 存下的")
    ap.add_argument("--view-prefix", action="store_true", help=argparse.SUPPRESS)     # see PREFIX_VIEWS
    ap.add_argument("--no-view-prefix", action="store_true",
                    help="起步视角只由工具自己按键来转，不向服务端要“生成时就转好视角”的交接点")
    ap.add_argument("--hidden", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no-keyboard", type=float, default=0.0, help=argparse.SUPPRESS)  # tests: no key reads, F5 after S s
    ap.add_argument("--token-stdin", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--reinstall", action="store_true", help="重新从 Ballance 目录复制游戏")
    ap.add_argument("--settings", action="store_true", help="只打开游戏调设置（不交接、不上传），关掉游戏后退出")
    args = ap.parse_args()
    global KEYBOARD_OFF
    if args.no_keyboard:
        KEYBOARD_OFF, args.hidden = True, True
    PLAY.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    server = args.server or cfg.get("server") or DEFAULT_SERVER
    say(f"Ballrain 试玩工具 {VERSION}    工作目录：{PLAY}")
    # 1. game copy
    game = PLAY / "game"
    if args.reinstall or not (game / "Bin" / "Player.exe").is_file():
        src = args.ballance or (Path(cfg["ballance_dir"]) if cfg.get("ballance_dir") else None)
        while src is None or check_ballance_dir(src):
            if src is not None:
                say(check_ballance_dir(src))
            if args.ballance is not None:
                return 2
            v = ask("请输入你的 Ballance 安装目录（有 base.cmo 的那个文件夹，可以把文件夹拖进来）：").strip('"')
            if not v:
                return 2
            src = Path(v)
        cfg["ballance_dir"] = str(src)
        save_cfg(cfg)
        setup_game(src)
    n_new = sync_overlay(game)
    if n_new:
        say(f"已更新游戏副本里的 {n_new} 个模组文件（随新版本一起来的）。")
    if args.settings:
        open_game_for_settings(game)
        return 0
    hashes = game_hashes(game)
    # 2. token
    proxy_arg = args.proxy or cfg.get("proxy")
    _, net_desc = _system_proxy_info()
    say(f"网络：{f'指定代理 {proxy_arg}' if proxy_arg else net_desc}")
    api = Api(server, None, proxy=proxy_arg)
    tok = args.token.strip() if args.token else (sys.stdin.readline().strip() if args.token_stdin else None)
    if tok:
        (PLAY / "token").write_text(tok, encoding="ascii")
    if not tok and (PLAY / "token").is_file():
        tok = (PLAY / "token").read_text(encoding="ascii").strip()
    if not tok:
        if sys.stdin.isatty():
            say("")
            say(f"尚未登录：直接按回车自动打开浏览器登录，或先在浏览器打开 {server}/v1/oauth/login 领取令牌并粘贴到这里：")
            pasted = ask("令牌（留空直接回车 = 自动登录）：")
            if pasted:
                tok = pasted.strip()
                (PLAY / "token").write_text(tok, encoding="ascii")
                say("已保存粘贴的令牌。")
    if not tok:
        try:
            tok = login(api)
        except ServerError as e:
            say(str(e))
            return 3
    api.token = tok
    flush_outbox(api)
    # 3. menu
    while True:
        try:
            m = api._req("GET", "/categories")
        except ServerError as e:
            say(f"读不到任务列表：{e}")
            if "token" in str(e).lower() or "令牌" in str(e):
                (PLAY / "token").unlink(missing_ok=True)
                say("令牌失效了，下次启动会重新登录。")
            return 4
        ref = m.get("game_files") or {}
        bad = [f for f, h in ref.items() if hashes.get(f) not in (None, h) and f in hashes and f != "Database.tdb"]
        if bad:
            say(f"提醒：你的游戏文件和我们的参照不完全一样（{', '.join(bad)}），回放可能对不上；照样可以玩。")
        items = m.get("tasks") or []
        # Build flat selectable list preserving category -> spot hierarchy (both random category and specific spot)
        choices: list[dict] = []
        for cat in items:
            choices.append(cat)
            for sp in (cat.get("spot_list") or []):
                choices.append(sp)
        if args.stretch:
            st = next((x for i, x in enumerate(choices, 1) if args.stretch in (x["id"], str(i))), None)
            if st is None:
                say(f"没有这个任务：{args.stretch}")
                return 5
            run_stretch(api, st, args, hashes)
            return 0
        say("")
        for line in m.get("notice") or []:  # the server's messages (tasks.json "notice")
            say(f"【通知】{line}")
        guide = m.get("guide_url")
        if guide:
            say(f"使用说明：{guide}（输入 h 在浏览器里打开）")
        try:
            me = api._req("GET", "/me")
            lb = bool(me.get("leaderboard"))
            say(f"动态起步排行榜：{'上榜' if lb else '不上榜'}（输入 s 切换；榜单在 {DEFAULT_SERVER}/rollingstart）")
        except ServerError:
            me, lb = None, None
        say("任务列表（选类别随机抽交接点，或直接指定该类别下的某一段交接点）：")
        if not items:
            say("  （服务端暂时没有可玩的任务）")
        idx_num = 1
        for cat in items:
            sp_list = cat.get("spot_list") or []
            cat_where = f" —— {cat['where']}" if cat.get("where") else ""
            cat_meta = f"（{len(sp_list)} 个分段，共 {cat['ready']} 个交接点）" if sp_list else (f"（{cat['ready']} 个交接点）" if cat.get("ready") else "")
            say(f"  【{cat['name']}】{cat_where}{cat_meta}")
            say(f"    {idx_num}. [随机] {cat['name']} 全部交接点随机抽")
            idx_num += 1
            for j, sp in enumerate(sp_list):
                branch = "└─" if j == len(sp_list) - 1 else "├─"
                sp_where = f" —— {sp['where']}" if sp.get("where") else ""
                sp_ready = f"（{sp['ready']} 个）" if sp.get("ready") else ""
                say(f"       {branch} {idx_num}. {sp['name']}{sp_where}{sp_ready}")
                idx_num += 1
        say("  g. 只打开游戏调设置（按键、声音、画面）")
        waiting = len(outbox_zips())
        if waiting:
            say(f"  c. 清空未上传的记录（现在有 {waiting} 条）")
        say("  0. 退出")
        v = ask("输入编号后按回车：")
        if v == "0" or (not v and not sys.stdin.isatty()):
            return 0
        if not v:
            continue
        if v.lower() == "g":
            open_game_for_settings(game)
            continue
        if v.lower() == "c":
            clear_outbox()
            continue
        if v.lower() == "s" and me is not None:
            try:
                r = api._req("PATCH", "/me", json.dumps({"leaderboard": not lb}).encode("utf-8"))
                say("已设为上榜：你的局会出现在排行榜上（显示论坛昵称和用户名）。" if r.get("leaderboard")
                    else "已设为不上榜：你的局和名字不会出现在排行榜上（约 1 分钟内生效）。")
            except ServerError as e:
                say(f"没改成：{e}")
            continue
        if v.lower() == "h" and guide and guide.startswith(("https://", "http://127.0.0.1")):
            try:
                webbrowser.open(guide)
            except Exception:  # noqa: BLE001
                say(f"打不开浏览器，请手动打开：{guide}")
            continue
        if v.isdigit() and 1 <= int(v) <= len(choices):
            say("提示：按键由游戏自己读（用你在游戏里设的键），游戏窗口要在最前面；F5 / F10 在哪都能按。")
            run_stretch(api, choices[int(v) - 1], args, hashes)


def _modcheck() -> None:
    """Tests (BALLRAIN_PLAY_MODCHECK=1): where every loaded module came from, and the interpreter."""
    d = PLAY / "logs"
    d.mkdir(parents=True, exist_ok=True)
    lines = [f"executable {sys.executable}", f"prefix {sys.prefix}", *("path " + p for p in sys.path)]
    lines += sorted(f"module {n} {getattr(m, '__file__', None)}" for n, m in list(sys.modules.items())
                    if getattr(m, "__file__", None))
    (d / "modules.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        if os.environ.get("BALLRAIN_PLAY_MODCHECK") == "1":
            _modcheck()
    sys.exit(rc)
