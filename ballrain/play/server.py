"""The hand-over play service (server side): expert players play stretches of level 1 from states our model (or a TAS
prefix) reached, at normal speed, and their runs come back as training demonstrations.

Public paths (behind the tunnel, under PATH = /v1/game, and the login under OAUTH = /v1/oauth):
- GET/POST /v1/oauth/login (the login pages; POST login_start / login_poll, also at /v1/game/login for 0.1.x clients),
  GET /v1/oauth (the OAuth redirect URI registered at the forum): the forum login of the pool gateway
  (ballrain.pool.server_app, same pages, rules and token format), with its own account / token store
  (runtime/play/state.sqlite3): a play token is not a pool token and logging in here does not end a pool login.
- GET  /v1/game/tasks (token): what the player chooses from: one entry per category, goal + level (HS01, SR01, HS02 ...;
  id = name), with the number of ready hand-overs, and the reference hashes of the game files. The hand-over spots
  (tasks.json tasks) are never listed: each completion of a category draws one (weighted by "weight").
  /v1/game/stretches is the same list under its 0.1.0 name.
- POST /v1/game/completions (token): {"type": "completion_request", "task": id, "client_version": v} -> one hand-over of
  that task: the prefix frames (zlib + base64 of the headerless 8-byte frames, ballrain.tas.save_raw), its sha256, the
  expected ball position at the hand-over, tolerance, retail replay tries, speed, countdown. Nothing is generated per
  request: the prefix is one of the task's prepared lives (the least served one; ballrain.play.keeper keeps a stock of
  fresh lives of the current checkpoint and retires used and outdated ones), or a TAS prefix. 0.1.0 clients send
  "stretch" for "task".
- GET  /leaderboard (public): the relay leaderboard page (tools/play/board_web) and its data (/leaderboard/api/index.json,
  /leaderboard/api/round/<id>.json, /leaderboard/api/geom_l1.json, /leaderboard/tas/<id>.tas), written by
  tools/play/scorer.py into runtime/play/board; a round is served only while the index lists it.
- GET/POST /v1/game/me (token): the account's leaderboard switch ({"type": "me_update", "leaderboard": bool}).
- GET  /v1/game/guide: the usage guide (public, HTML), linked from the task list (guide_url); runtime/play/guide.html
  overrides tools/play/guide_zh.html, so the guide changes without a client release. tasks.json "notice": lines the
  client prints above the task list.
- POST /v1/game/records (token, X-Completion-Id): one finished round as a zip (npz + json + .tas), stored under
  runtime/play/records/<forum id>/ and listed in records.jsonl. Never extracted here.

Data the backend decides (runtime/play/, never in git: the prefixes contain TAS frames):
  tasks.json  {"version": 2, "game_files": {name: sha256}, "tasks": [{"id", "name", "goal": "HS" | "SR", "where", "level", "speed",
               "countdown", "lives": "<dir relative to runtime/play>", "enabled": true,
               "generate": {...} (policy tasks: what ballrain.play.keeper generates)}]}
  <lives dir>/index.json  [{"file": "<sha256>.bin", "sha256", "frames", "expect_pos": [x, y, z], ...metadata}]
Both are re-read when their mtime changes (no restart to change what is served).

Run: python -m ballrain.play.server serve [--config runtime/play/config.toml]. config.toml:
  [play]
  public_base_url = "https://ballrain.swung0x48.com"
  port = 8097
  forum_config = "runtime/pool/config.toml"   # the forum application (client id / secret) is read from its [forum]
  redirect_uri = "https://ballrain.swung0x48.com/v1/oauth"   # registered at the forum
  min_account_days / min_replies: as the pool's [eligibility] unless set here
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import io
import json
import random
import re
import secrets
import sys
import threading
import time
import tomllib
import zipfile
import zlib
from pathlib import Path

from ballrain.pool import protocol as P
from ballrain.pool.reasons import Reason, payload
from ballrain.pool.server_app import PoolApp, Response, _error, _safe_error, make_server
from ballrain.pool.server_config import load_config
from ballrain.pool.server_oauth import ForumClient
from ballrain.pool.server_store import Store

PATH = "/v1/game"
OAUTH = "/v1/oauth"
LB = "/leaderboard"
STATIC = {"": ("index.html", "text/html; charset=utf-8"), "/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
BOARD_CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; font-src 'self'; "
             "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
LB_ROUND = re.compile(r"^/leaderboard/api/round/([A-Za-z0-9_-]{8,64})\.json$")
LB_TAS = re.compile(r"^/leaderboard/tas/([A-Za-z0-9_-]{8,64})\.tas$")
DL_RE = re.compile(r"^BallrainPlay-(\d+)\.(\d+)\.(\d+)-windows-x64\.(zip|rar|7z)$")
DL_NAMES = {"zip": "zip", "rar": "rar", "7z": "7z（中文文件名不会乱码）"}
CLIENT_MIN = "0.1.0"
MAX_RECORD = 16 * 1024 * 1024  # one round: npz ~0.2-1 MB, .tas, json
MAX_UNZIPPED = 96 * 1024 * 1024
JSON_LIMIT = 16 * 1024
RECORD_NAME = re.compile(r"[A-Za-z0-9_.\-]{1,120}")
RECORD_EXT = (".npz", ".json", ".tas", ".txt")
ID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")
REPO = Path(__file__).resolve().parents[2]

PLAY_SCHEMA = """
CREATE TABLE IF NOT EXISTS completions (
    completion_id TEXT PRIMARY KEY, forum_id INTEGER NOT NULL, stretch TEXT NOT NULL, prefix_sha TEXT NOT NULL,
    created INTEGER NOT NULL, client_version TEXT, records INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS life_served (
    lives TEXT NOT NULL, sha256 TEXT NOT NULL, served INTEGER NOT NULL DEFAULT 0, last INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (lives, sha256));
CREATE TABLE IF NOT EXISTS records (
    record_id TEXT PRIMARY KEY, completion_id TEXT NOT NULL, forum_id INTEGER NOT NULL, file TEXT NOT NULL,
    size INTEGER NOT NULL, sha256 TEXT NOT NULL, created INTEGER NOT NULL);
"""


def _json(kind: str, **fields) -> Response:
    """A play message (not one of the pool protocol's): {"protocol": 1, "type": kind, ...}."""
    body = json.dumps({"protocol": P.PROTOCOL_VERSION, "type": kind, **fields}, ensure_ascii=False).encode("utf-8")
    return Response(200, body, headers=[("Cache-Control", "no-store")])


GOALS = ("HS", "SR")


def goal(task: dict) -> str:
    """The task's goal: "HS" (high score: point and life balls, followers to the finish) or "SR" (fastest to the
    airship). Every task states it (tasks.json "goal"); a task without one is refused rather than guessed."""
    g = str(task.get("goal", "")).upper()
    if g not in GOALS:
        raise RuntimeError(f"task {task.get('id')!r} has no goal (HS or SR) in tasks.json")
    return g


CKPT_UPD = re.compile(r"_(\d+)\.pt$")


def ckpt_update(name) -> int:
    """The learner update in a checkpoint file name (mt53-ckpt_197500.pt -> 197500); 0 when none (a TAS prefix)."""
    m = CKPT_UPD.search(str(name or ""))
    return int(m.group(1)) if m else 0


def category(task: dict) -> str:
    """The player-facing category of a task: goal + two-digit level (HS01, SR01, HS02, ...)."""
    return f"{goal(task)}{int(task.get('level', 1)):02d}"


CATEGORY_TEXT = {}  # no description in the list: the category name says it (the guide explains the play)


class LoginApp(PoolApp):
    """The pool gateway's login (pages, OAuth, tokens): pages under /v1/oauth/login, redirect URI /v1/oauth."""
    PATH = OAUTH
    CALLBACK_PATH = OAUTH


class _Cached:
    """A JSON file re-read when its mtime changes."""

    def __init__(self, path: Path):
        self.path, self._m, self._v, self._l = Path(path), None, None, threading.Lock()

    def get(self):
        with self._l:
            try:
                m = self.path.stat().st_mtime_ns
            except FileNotFoundError:
                return None
            if m != self._m:
                self._v, self._m = json.loads(self.path.read_text(encoding="utf-8")), m
            return self._v


@dataclasses.dataclass
class PlayConfig:
    data_dir: Path
    public_base_url: str
    redirect_uri: str
    forum_config: Path
    port: int = 8097
    host: str = "127.0.0.1"
    eligibility: dict = dataclasses.field(default_factory=dict)


def load_play_config(path) -> PlayConfig:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    pl = raw.get("play", {})
    public = str(pl.get("public_base_url", "http://127.0.0.1:8097")).rstrip("/")
    data = Path(pl.get("data_dir", "runtime/play"))
    fc = Path(pl.get("forum_config", "runtime/pool/config.toml"))
    return PlayConfig(data_dir=data if data.is_absolute() else REPO / data, public_base_url=public,
                      redirect_uri=str(pl.get("redirect_uri", f"{public}{OAUTH}")),
                      forum_config=fc if fc.is_absolute() else REPO / fc, port=int(pl.get("port", 8097)),
                      host=str(pl.get("host", "127.0.0.1")), eligibility=dict(raw.get("eligibility", {})))


class PlayApp:
    def __init__(self, cfg: PlayConfig, forum: ForumClient | None = None, log=None, clock=time.time):
        self.cfg = cfg
        self.log = log or (lambda m: None)
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        pc = load_config(cfg.forum_config, pool_dir=cfg.data_dir)  # [forum] (+ eligibility) of the pool's config
        fcfg = dataclasses.replace(pc.forum, redirect_uri=cfg.redirect_uri,
                                   debug_log=str(cfg.data_dir / "forum-debug.jsonl") if pc.forum.debug_log else None)
        el = pc.eligibility
        if cfg.eligibility and el is not None:
            el = dataclasses.replace(el, **cfg.eligibility)
        self.pcfg = dataclasses.replace(pc, pool_dir=cfg.data_dir, public_base_url=cfg.public_base_url, forum=fcfg,
                                        eligibility=el, min_client_version=CLIENT_MIN,
                                        trust_forwarded=cfg.public_base_url.startswith("https://") or pc.trust_forwarded,
                                        learner_hub="", feature_module=None)
        self.store = Store(cfg.data_dir / "state.sqlite3", clock=clock)
        with self.store.lock:
            self.store.db.executescript(PLAY_SCHEMA)
        self.login = LoginApp(self.pcfg, self.store, None, forum or ForumClient(fcfg), clock=clock, log=self.log)
        self.tasks = _Cached(cfg.data_dir / "tasks.json")
        self._board_index = _Cached(cfg.data_dir / "board" / "index.json")
        self._sha_cache: dict = {}
        self._lives: dict = {}
        self.records_dir = cfg.data_dir / "records"
        self.rng = random.Random()

    # the HTTP layer (ballrain.pool.server_app.serve) calls body_limit, preauth and handle -----------------------
    @staticmethod
    def _inner(path: str) -> str | None:
        """The login routes as the pool app's paths, None otherwise."""
        return {f"{OAUTH}/login": "/pool/login", f"{PATH}/login": "/pool/login",  # /v1/game/login: 0.1.x clients
                OAUTH: "/pool/oauth/callback"}.get(path)

    def body_limit(self, method: str, path: str) -> int:
        if method != "POST":
            return 0
        inner = self._inner(path)
        if inner is not None:
            return PoolApp.body_limit(method, inner)
        return {f"{PATH}/completions": JSON_LIMIT, f"{PATH}/records": MAX_RECORD, f"{PATH}/me": JSON_LIMIT}.get(path, 0)

    def preauth(self, method, path, headers, client=""):
        if path not in (f"{PATH}/completions", f"{PATH}/records", f"{PATH}/me") or self.body_limit(method, path) == 0:
            return None
        try:
            self._auth(headers, client)
        except P.ProtocolError as e:
            return _safe_error(e.payload)
        return None

    def handle(self, method: str, target: str, headers: dict, body: bytes = b"", client: str = "") -> Response:
        import urllib.parse
        try:
            u = urllib.parse.urlsplit(target)
        except ValueError:
            return _error(payload(Reason.BAD_MESSAGE, detail="request target"), 400)
        inner = self._inner(u.path)
        if inner is not None:
            return self.login.handle(method, inner + (f"?{u.query}" if u.query else ""), headers, body, client)
        hl = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        try:
            if u.path in (f"{PATH}/tasks", f"{PATH}/stretches") and method == "GET":
                self._auth(hl, client)
                return self.menu(hl.get("user-agent", ""))
            if u.path == f"{PATH}/completions" and method == "POST":
                _, acct = self._auth(hl, client)
                return self.complete(acct, body)
            if u.path == f"{PATH}/records" and method == "POST":
                _, acct = self._auth(hl, client)
                return self.record(acct, hl, body)
            if u.path == f"{PATH}/me" and method in ("GET", "POST"):
                _, acct = self._auth(hl, client)
                return self.me(acct, body if method == "POST" else None)
            if u.path == LB or u.path.startswith(LB + "/"):
                if method != "GET":
                    return _error(payload(Reason.BAD_MESSAGE, detail="method not allowed"), 405)
                self.login._limit("public", client or "?")
                return self.board(u.path)
            if u.path.startswith(f"{PATH}/download/") and method == "GET":
                self.login._limit("public", client or "?")
                return self.download(u.path[len(f"{PATH}/download/"):])
            if u.path == f"{PATH}/guide" and method == "GET":
                self.login._limit("public", client or "?")
                return self.guide()
            if u.path in (PATH, f"{PATH}/") and method == "GET":
                return self.login._page("Ballrain 试玩", "<p>这是 Ballrain 试玩工具的服务端。请用试玩工具登录。</p>"
                                        f"<p><a href=\"{PATH}/guide\">使用说明</a> · "
                                        f"<a href=\"{OAUTH}/login\">用论坛账号登录</a></p>")
            return _error(payload(Reason.BAD_MESSAGE, detail="not found"), 404)
        except P.ProtocolError as e:
            return _safe_error(e.payload)
        except Exception as e:  # noqa: BLE001
            self.log(f"internal error on {method} {u.path[:80]}: {type(e).__name__}: {str(e)[:200]}")
            return _safe_error(lambda: payload(Reason.INTERNAL_ERROR), 500)

    def _auth(self, headers, client):
        headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        if self.pcfg.trust_forwarded and headers.get("cf-connecting-ip"):
            client = headers["cf-connecting-ip"][:64]
        tok, acct = self.login._auth(headers, client)
        self.login._limit("api", f"acct:{acct['forum_id']}")
        return tok, acct

    # ------------------------------------------------------------------------------------------ menu
    def _table(self) -> dict:
        t = self.tasks.get()
        if not t:
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail="没有可玩的任务（服务端还没有准备）")
        return t

    def _ready_tasks(self, t: dict) -> list:
        """(category, task, number of lives) of every enabled task that has lives, in tasks.json order."""
        out = []
        for s in t["tasks"]:
            n = len(self._life_list(s)) if s.get("enabled", True) else 0
            if n:
                out.append((category(s), s, n))
        return out

    def menu(self, user_agent: str = "") -> Response:
        """What players choose from: one entry per category (goal + level, e.g. HS01); the hand-over spot inside it is
        drawn by the server for each completion (completions with a category id)."""
        t = self._table()
        cats = {}
        for c, s, n in self._ready_tasks(t):
            e = cats.setdefault(c, {"id": c, "name": c, "goal": goal(s), "level": int(s.get("level", 1)),
                                    "where": CATEGORY_TEXT.get(goal(s), "").format(level=int(s.get("level", 1))),
                                    "speed": s.get("speed"), "countdown": s.get("countdown"), "ready": 0, "spots": 0})
            e["ready"] += n
            e["spots"] += 1
        items = list(cats.values())
        # notice: lines the client prints above the list (tasks.json "notice"), led by an update notice when the client
        # (its User-Agent, BallrainPlay/x.y.z) is older than the newest package on the download page
        notice = [str(x)[:200] for x in (t.get("notice") or [])][:10]
        latest = max((tuple(int(x) for x in v.split(".")) for _, _, v, _, _ in self.downloads()), default=None)
        m = re.match(r"BallrainPlay/(\d+)\.(\d+)\.(\d+)", user_agent or "")
        if latest and m and tuple(int(x) for x in m.groups()) < latest:
            lv = ".".join(map(str, latest))
            notice.insert(0, f"有新版本 {lv}（你在用 {'.'.join(m.groups())}），请到 {self.cfg.public_base_url}{PATH}/guide 下载更新"
                             "（输入 h 打开）。解压到新文件夹即可，登录和游戏副本不用重来。")
        # "stretches": the same list for 0.1.0 clients
        return _json("tasks", tasks=items, stretches=items, game_files=t.get("game_files", {}), client_min=CLIENT_MIN,
                     guide_url=f"{self.cfg.public_base_url}{PATH}/guide", notice=notice,
                     latest_version=".".join(map(str, latest)) if latest else None)

    def me(self, acct, body: bytes | None) -> Response:
        """GET: the account and its leaderboard switch; POST {"type": "me_update", "leaderboard": bool}."""
        if body is not None:
            o = P.loads_strict(body, JSON_LIMIT)
            if not isinstance(o, dict) or o.get("type") != "me_update" or not isinstance(o.get("leaderboard"), bool):
                raise P.ProtocolError(Reason.BAD_MESSAGE, detail="type me_update with leaderboard true / false")
            self.store.set_leaderboard(int(acct["forum_id"]), o["leaderboard"])
        a = self.store.account(int(acct["forum_id"]))
        return _json("me", forum_id=int(a["forum_id"]), username=a["username"], nickname=a["nickname"],
                     leaderboard=bool(a["leaderboard"]))

    def board(self, path: str) -> Response:
        """The public leaderboard: static page files (tools/play/board_web), the board data the scorer writes
        (runtime/play/board), a round or its .tas only when the current index lists it (opted-out players vanish)."""
        bdir = self.cfg.data_dir / "board"
        rest = path[len(LB):]
        if rest in STATIC:
            name, ctype = STATIC[rest]
            f = REPO / "tools/play/board_web" / name
            if f.is_file():
                body = f.read_bytes()
                if name == "index.html":  # the CDN keeps scripts a day: their URLs carry a content hash
                    body = body.replace(b"__V__", self._web_hash().encode())
                return Response(200, body, ctype, [("Cache-Control", "no-cache"), ("Content-Security-Policy", BOARD_CSP),
                                                             ("X-Content-Type-Options", "nosniff")])
        if rest in ("/api/index.json", "/api/geom_l1.json", "/api/buffer.json"):
            f = bdir / rest[len("/api/"):]
            if f.is_file():
                return Response(200, f.read_bytes(), "application/json; charset=utf-8", [("Cache-Control", "no-cache")])
        m = LB_ROUND.match(path) or LB_TAS.match(path)
        if m and m.group(1) in self._board_ids():
            if path.endswith(".json"):
                f, ctype, extra = bdir / "rounds" / f"{m.group(1)}.json", "application/json; charset=utf-8", []
            else:
                f, ctype = bdir / "tas" / f"{m.group(1)}.tas", "application/octet-stream"
                extra = [("Content-Disposition", f'attachment; filename="ballrain_{m.group(1)}.tas"')]
            if f.is_file():
                return Response(200, f.read_bytes(), ctype, [("Cache-Control", "public, max-age=300")] + extra)
        return _error(payload(Reason.BAD_MESSAGE, detail="not found"), 404)

    @staticmethod
    def _web_hash() -> str:
        return hashlib.sha256(b"".join((REPO / "tools/play/board_web" / n).read_bytes()
                                       for n in ("app.js", "style.css"))).hexdigest()[:12]

    def _board_ids(self) -> set:
        idx = self._board_index.get() or {}
        return {h["id"] for h in idx.get("history", [])}

    def downloads(self) -> list:
        """The newest package per archive type in runtime/play/downloads (zip, and 7z: names in UTF-8 whatever the unpacker):
        [(ext, name, version, bytes, sha256)]."""
        d = self.cfg.data_dir / "downloads"
        best = {}
        for f in (d.iterdir() if d.is_dir() else []):
            m = DL_RE.match(f.name)
            if m and f.is_file():
                v = tuple(int(x) for x in m.groups()[:3])
                if m.group(4) not in best or v > best[m.group(4)][0]:
                    best[m.group(4)] = (v, f)
        out = []
        for ext in ("zip", "rar", "7z"):
            if ext in best:
                v, f = best[ext]
                st = f.stat()
                key = (f.name, st.st_mtime_ns)
                if self._sha_cache.get(f.name, (None,))[0] != key:
                    self._sha_cache[f.name] = (key, hashlib.sha256(f.read_bytes()).hexdigest())
                out.append((ext, f.name, ".".join(map(str, v)), st.st_size, self._sha_cache[f.name][1]))
        return out

    def download(self, name: str) -> Response:
        if not DL_RE.match(name):
            return _error(payload(Reason.BAD_MESSAGE, detail="not found"), 404)
        f = self.cfg.data_dir / "downloads" / name
        if not f.is_file():
            return _error(payload(Reason.BAD_MESSAGE, detail="not found"), 404)
        r = Response(200, b"", "application/octet-stream",
                     [("Content-Disposition", f'attachment; filename="{name}"'), ("Cache-Control", "public, max-age=300")])
        r.file = f  # sent in blocks by the HTTP layer
        return r

    def _downloads_html(self) -> str:
        import html as _h
        items = self.downloads()
        if not items:
            return '<p>下载暂时不可用。</p>'
        btn = "".join(f'<a class="mbtn" href="{PATH}/download/{_h.escape(n)}" download><span>下载 {_h.escape(DL_NAMES[e])}</span></a>'
                      for e, n, v, b, h in items)
        rows = "".join(f'<tr><td><code>{_h.escape(n)}</code></td><td class="num">{b / 1e6:.1f} MB</td>'
                       f'<td><code>{h[:16]}…</code></td></tr>' for e, n, v, b, h in items)
        return (f'<p class="dl">{btn}</p><p>版本 {_h.escape(items[0][2])}。解压出来的内容完全一样，任选一个；'
                f'如果解压出来的文件名是乱码，换 7z 那个（用 7-Zip、WinRAR 或 Windows 11 自带的解压都可以）。</p><table class="files"><tr><th>文件</th><th class="num">大小</th>'
                f'<th>sha256（前 16 位）</th></tr>{rows}</table>')

    def guide(self) -> Response:
        """The usage guide: runtime/play/guide.html when present (edited live), else the repo's tools/play/guide_zh.html."""
        for f in (self.cfg.data_dir / "guide.html", REPO / "tools/play/guide_zh.html"):
            if f.is_file():  # styled like the leaderboard: its stylesheet (content-hashed URL) and the site's textures
                body = f.read_bytes().replace(b"__V__", self._web_hash().encode())
                body = body.replace(b"<!--DOWNLOADS-->", self._downloads_html().encode("utf-8"))
                return Response(200, body, "text/html; charset=utf-8",
                                [("Cache-Control", "no-cache"), ("X-Content-Type-Options", "nosniff"),
                                 ("Content-Security-Policy", "default-src 'none'; style-src 'self' 'unsafe-inline'; "
                                  "img-src 'self' data:; font-src 'self'; frame-ancestors 'none'; base-uri 'none'")])
        return _error(payload(Reason.BAD_MESSAGE, detail="not found"), 404)

    def _goal_of(self, task_id: str) -> str | None:
        t = self.tasks.get() or {}
        s = next((x for x in t.get("tasks", []) if x["id"] == task_id), None)
        return goal(s) if s else None

    def _life_list(self, s: dict) -> list:
        d = (self.cfg.data_dir / s["lives"]).resolve()
        c = self._lives.get(str(d))
        if c is None:
            c = self._lives[str(d)] = _Cached(d / "index.json")
        return c.get() or []

    def _pick(self, lives_dir: str, lives: list) -> dict:
        """The least served life, the newest checkpoint among those (random among equals); its served count goes up
        (the keeper retires lives by it)."""
        with self.store.lock:
            served = {r["sha256"]: r["served"] for r in self.store.q(
                "SELECT sha256, served FROM life_served WHERE lives = ?", (lives_dir,))}
            key = lambda x: (served.get(x["sha256"], 0), -ckpt_update(x.get("ckpt")))  # noqa: E731
            low = min(key(x) for x in lives)
            life = self.rng.choice([x for x in lives if key(x) == low])
            self.store.q("INSERT INTO life_served (lives, sha256, served, last) VALUES (?, ?, 1, ?) ON CONFLICT(lives, sha256) "
                         "DO UPDATE SET served = served + 1, last = excluded.last", (lives_dir, life["sha256"], self.store.now()))
        return life

    # ------------------------------------------------------------------------------------------ completions
    def complete(self, acct, body: bytes) -> Response:
        o = P.loads_strict(body, JSON_LIMIT)
        tid = o.get("task", o.get("stretch")) if isinstance(o, dict) else None
        if not isinstance(o, dict) or o.get("type") != "completion_request" or not isinstance(tid, str):
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail="type completion_request with a task id")
        t = self._table()
        ready = self._ready_tasks(t)
        pool = [(s, n) for c, s, n in ready if c == tid.upper()]
        if pool:  # a category: draw the hand-over spot (weight: tasks.json "weight", default 1)
            s = self.rng.choices([x[0] for x in pool], weights=[float(x[0].get("weight", 1.0)) for x in pool])[0]
        else:  # a task id (0.1.x clients that chose a task, tests)
            s = next((x for _, x, _n in ready if x["id"] == tid), None)
        lives = self._life_list(s) if s else []
        if not lives:
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail=f"没有这个任务，或者它暂时没有可用的交接：{tid[:40]}")
        life = self._pick(s["lives"], lives)
        d = (self.cfg.data_dir / s["lives"]).resolve()
        raw = (d / life["file"]).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != life["sha256"] or len(raw) != 8 * int(life["frames"]):
            raise RuntimeError(f"prefix {life['file']} does not match its index entry")
        cid = secrets.token_urlsafe(18)
        cv = str(o.get("client_version", ""))[:32]
        self.store.q("INSERT INTO completions (completion_id, forum_id, stretch, prefix_sha, created, client_version) "
                     "VALUES (?, ?, ?, ?, ?, ?)", (cid, int(acct["forum_id"]), s["id"], sha, self.store.now(), cv))
        return _json("completion", completion_id=cid, task=category(s), stretch=s["id"], spot=s["id"], spot_name=s["name"],
                     goal=goal(s), level=int(s.get("level", 1)),
                     prefix_frames=int(life["frames"]), prefix_sha256=sha,
                     prefix_zb64=base64.b64encode(zlib.compress(raw, 9)).decode("ascii"),
                     expect_pos=[float(x) for x in life["expect_pos"]], tol=float(s.get("tol", 1e-6)),
                     replay_tries=int(s.get("replay_tries", 4)), speed=float(s.get("speed", 1.0)),
                     countdown=float(s.get("countdown", 2)), delta_ms=float(s.get("delta_ms", 3.7878787517547607)))

    # ------------------------------------------------------------------------------------------ records
    def record(self, acct, headers: dict, body: bytes) -> Response:
        cid = headers.get("x-completion-id", "")
        row = self.store.one("SELECT * FROM completions WHERE completion_id = ?", (cid,)) if ID_RE.fullmatch(cid) else None
        if row is None or int(row["forum_id"]) != int(acct["forum_id"]):
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail="未知的交接编号（X-Completion-Id）")
        if row["records"] >= 50:
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail="这次交接的记录太多了")
        try:
            z = zipfile.ZipFile(io.BytesIO(body))
            infos = z.infolist()
        except zipfile.BadZipFile:
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail="记录不是 zip 文件")
        total = 0
        for i in infos:
            n = i.filename
            if (not RECORD_NAME.fullmatch(n) or n.startswith(".") or not n.endswith(RECORD_EXT)
                    or i.flag_bits & 0x1 or len(infos) > 16):
                raise P.ProtocolError(Reason.BAD_MESSAGE, detail=f"记录里有不认识的文件：{n[:60]}")
            total += i.file_size
        if total > MAX_UNZIPPED or z.testzip() is not None:
            raise P.ProtocolError(Reason.BAD_MESSAGE, detail="记录损坏或太大")
        rid = secrets.token_urlsafe(12)
        d = self.records_dir / str(int(acct["forum_id"]))
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.store.now()))
        f = d / f"{stamp}_{row['stretch']}_{cid[:10]}_{rid}.zip"
        f.write_bytes(body)
        sha = hashlib.sha256(body).hexdigest()
        self.store.q("INSERT INTO records (record_id, completion_id, forum_id, file, size, sha256, created) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?)", (rid, cid, int(acct["forum_id"]), str(f.relative_to(self.cfg.data_dir)),
                                                      len(body), sha, self.store.now()))
        self.store.q("UPDATE completions SET records = records + 1 WHERE completion_id = ?", (cid,))
        line = {"time": stamp, "record_id": rid, "completion_id": cid, "forum_id": int(acct["forum_id"]),
                "username": acct["username"], "task": row["stretch"], "goal": self._goal_of(row["stretch"]),
                "prefix_sha256": row["prefix_sha"],
                "file": str(f.relative_to(self.cfg.data_dir)).replace("\\", "/"), "size": len(body), "sha256": sha,
                "files": [i.filename for i in infos]}
        with (self.cfg.data_dir / "records.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.log(f"record {rid} from {acct['forum_id']} ({row['stretch']}, {len(body)} bytes)")
        return _json("record_ok", record_id=rid, size=len(body))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ballrain hand-over play service")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--config", default=str(REPO / "runtime/play/config.toml"))
    s.add_argument("--port", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_play_config(a.config)
    if a.port:
        cfg.port = a.port
    logf = (cfg.data_dir / "server.log")
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    def log(m):
        with logf.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")
    app = PlayApp(cfg, log=log)
    srv = make_server(app, cfg.host, cfg.port)
    log(f"serving {PATH} on {cfg.host}:{cfg.port} ({cfg.public_base_url})")
    print(f"serving {PATH} on {cfg.host}:{cfg.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
