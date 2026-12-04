"""Local end-to-end test of the play package: a mock forum, the play service (ballrain.play.server) on 127.0.0.1:8197
(a port the tunnel does not route), and the packaged client run from a clean folder with a scrubbed environment.

    .venv/Scripts/python.exe tools/play/e2e_local.py --zip runtime/play/dist/BallrainPlay-0.1.0-windows-x64.zip \
        --clean C:/ballrain-play-test --source-copy runtime/human-agent-01 --stretch spiral --seconds 4

Steps: unzip the package into <clean>/pkg; make <clean>/ballance = the source copy without anything we add (ModLoader,
BML+, BallancePlayer), as a player's plain install would be; run the client (setup -> forum login through BROWSER =
this script's browser mode -> menu -> one stretch with --no-keyboard: round 1 "F5" after S s, round 2 ends) with
BALLRAIN_WORK_DIR=<clean>/work; then check: the game copy holds our overlay, two records arrived at the server and
their zips hold only relative names, every module the client loaded came from the package.
The game runs hidden and muted. Never launches anything in runtime/human-agent-00 (or any runtime copy).
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools/pool"))
PORT = 8197
FORUM_PORT = 8198
BASE = f"http://127.0.0.1:{PORT}"


def browser(url: str) -> None:
    """The player's browser: confirmation page -> continue -> mock forum (eligible user) -> callback."""
    cj = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
    page = op.open(url, timeout=20).read().decode()
    href = page.split('<a href="')[1].split('"')[0].replace("&amp;", "&")
    target = urllib.parse.urljoin(url, href)

    class NoRedir(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    op2 = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj), NoRedir)
    try:
        op2.open(target, timeout=20)
        raise SystemExit("expected a redirect to the forum")
    except urllib.error.HTTPError as e:
        loc = e.headers["Location"]
    try:
        op2.open(loc + "&mock_user=eligible", timeout=20)
        raise SystemExit("expected a redirect back")
    except urllib.error.HTTPError as e:
        back = e.headers["Location"]
    txt = op.open(back, timeout=20).read().decode()
    assert "登录成功" in txt, txt[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path)
    ap.add_argument("--clean", type=Path)
    ap.add_argument("--source-copy", type=Path, default=REPO / "runtime/human-agent-01")
    ap.add_argument("--stretch", default="spiral")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--launcher", action="store_true", help="run the client through 试玩.cmd")
    ap.add_argument("--tdb", type=Path, default=None, help="the plain install gets this Database.tdb (key settings test)")
    ap.add_argument("--view", choices=("L", "R", "B"), default=None, help="start view of the rounds (client --view)")
    ap.add_argument("--view-lives", choices=("real", "empty"), default=None,
                    help="tasks.json view_lives on: the real stock (runtime/play/lives_view) or an empty one")
    ap.add_argument("--saved-view", choices=("L", "R", "B"), default=None,
                    help="the player's saved start view for the stretch (config.json views) instead of --view")
    ap.add_argument("--client-arg", action="append", default=[], help="one more client argument (repeatable)")
    ap.add_argument("--browser", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.browser:
        browser(a.browser)
        return
    if "human-agent-00" in str(a.source_copy):
        raise SystemExit("never human-agent-00")
    clean = a.clean.resolve()
    if clean.exists():
        shutil.rmtree(clean)
    (clean / "pkg").mkdir(parents=True)
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(clean / "pkg")
    pkg = next((clean / "pkg").iterdir())
    # a plain install: the source copy minus what we add
    src = clean / "ballance"
    skip = {"ModLoader", "help"}
    skip_files = {"BuildingBlocks/BMLPlus.dll", "BuildingBlocks/AngelScript.dll", "Bin/Player.exe", "Bin/Player.ini",
                  "Player.ini"}
    for p in a.source_copy.rglob("*"):
        rel = p.relative_to(a.source_copy)
        if rel.parts[0] in skip or rel.as_posix() in skip_files or not p.is_file():
            continue
        q = src / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
    if a.tdb:
        shutil.copy2(a.tdb, src / "Database.tdb")
    # mock forum + play service (in this process)
    from mock_forum import MockForum
    from ballrain.play.server import PlayApp, load_play_config
    from ballrain.pool.server_app import make_server
    forum = MockForum("cid", "dev-secret", f"{BASE}/v1/oauth").serve("127.0.0.1", FORUM_PORT)
    data = clean / "server"
    data.mkdir()
    (data / "pool.toml").write_text(f'[forum]\nbase_url = "{forum.base_url}"\nclient_id = "cid"\n'
                                    f'client_secret = "dev-secret"\n[pool]\npublic_base_url = "{BASE}"\n', encoding="utf-8")
    (data / "play.toml").write_text(f'[play]\npublic_base_url = "{BASE}"\nport = {PORT}\nforum_config = "{(data / "pool.toml").as_posix()}"\n'
                                    f'data_dir = "{(data / "d").as_posix()}"\n', encoding="utf-8")
    t = json.loads((REPO / "runtime/play/tasks.json").read_text(encoding="utf-8"))
    for s in t["tasks"]:
        s["lives"] = str((REPO / "runtime/play" / s["lives"]).resolve())
    (data / "d").mkdir()
    if a.view_lives:  # the stock of prefixes made under a start view (ballrain.play.views)
        vdir = (REPO / "runtime/play/lives_view") if a.view_lives == "real" else (data / "d" / "no_views")
        t["view_lives"] = {"dir": str(vdir.resolve()), "views": ["L", "R", "B"]}
    else:
        t.pop("view_lives", None)
    (data / "d" / "tasks.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    logs = []
    app = PlayApp(load_play_config(data / "play.toml"), log=logs.append)
    srv = make_server(app, "127.0.0.1", PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    # the client, scrubbed environment
    work = clean / "work"
    keep = ("SystemRoot", "SystemDrive", "WINDIR", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "COMSPEC",
            "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS", "PATHEXT", "HOMEDRIVE", "HOMEPATH", "USERNAME")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env["PATH"] = r"C:\Windows\System32;C:\Windows"
    env["BALLRAIN_WORK_DIR"] = str(work)
    env["BALLRAIN_PLAY_MODCHECK"] = "1"
    env["BROWSER"] = f'"{Path(sys.executable).as_posix()}" "{Path(__file__).resolve().as_posix()}" --browser %s'
    args = ["--server", BASE, "--ballance", str(src), "--stretch", a.stretch, "--no-keyboard", str(a.seconds)]
    if a.view:
        args += ["--view", a.view]
    args += list(a.client_arg)
    if a.saved_view:
        (work / "play").mkdir(parents=True, exist_ok=True)
        (work / "play" / "config.json").write_text(json.dumps({"views": {a.stretch: a.saved_view}}), encoding="utf-8")
    if a.launcher:  # the player's way in: the batch file (UTF-8, chcp 65001, %*), stdin = NUL so its pause returns
        cmd = f'cmd.exe /s /c ""{pkg / "试玩.cmd"}" {subprocess.list2cmdline(args)}"'
    else:
        cmd = [str(pkg / "runtime" / "python.exe"), "-I", "-X", "utf8", str(pkg / "app" / "ballrain_play.py"), *args]
    print("client:", cmd if isinstance(cmd, str) else " ".join(cmd[:3] + args[-6:]), flush=True)
    r = subprocess.run(cmd, cwd=str(clean), env=env, timeout=1800, capture_output=True, stdin=subprocess.DEVNULL)
    r.stdout = r.stdout.decode("utf-8", "replace")
    r.stderr = r.stderr.decode("utf-8", "replace")
    print(r.stdout[-6000:])
    print(r.stderr[-3000:])
    srv.shutdown()
    forum.shutdown()
    res = {"returncode": r.returncode}
    play = work / "play"
    game = play / "game"
    res["overlay"] = all((game / f).is_file() for f in ("Bin/Player.exe", "BuildingBlocks/BMLPlus.dll",
                                                        "ModLoader/Mods/BallrainIO.bmodp"))
    res["no_tassupport"] = not (game / "ModLoader/Mods/TASSupport.bmodp").exists()
    recs = sorted((data / "d" / "records").rglob("*.zip")) if (data / "d" / "records").is_dir() else []
    res["records"] = len(recs)
    names, leaks = set(), []
    for z in recs:
        with zipfile.ZipFile(z) as f:
            names |= set(f.namelist())
            for n in f.namelist():
                b = f.read(n)
                for needle in (str(Path.home()).encode(), str(REPO).encode(), Path.home().name.encode(),
                               str(clean).encode()):
                    if needle.lower() in b.lower():
                        leaks.append((z.name, n, needle.decode()))
    res["zip_names"] = sorted(names)
    res["leaks"] = leaks
    mods = (play / "logs" / "modules.txt").read_text(encoding="utf-8").splitlines() if (play / "logs" / "modules.txt").is_file() else []
    outside = [m for m in mods if m.startswith("module ") and not m.split(" ", 2)[2].lower().startswith(str(pkg).lower())
               and m.split(" ", 2)[2] != "None"]
    res["modules"] = len([m for m in mods if m.startswith("module ")])
    res["modules_outside_pkg"] = outside[:10]
    res["executable"] = next((m for m in mods if m.startswith("executable")), None)
    res["records_jsonl"] = (data / "d" / "records.jsonl").read_text(encoding="utf-8").splitlines() if (data / "d" / "records.jsonl").is_file() else []
    res["server_log"] = logs[-5:]
    res["start_view"] = [json.loads(p.read_text(encoding="utf-8")).get("start_view") for p in sorted((play / "runs").rglob("round.json"))]
    res["handover_dev"] = [json.loads(p.read_text(encoding="utf-8"))["replay_tries"][-1]["max_abs_dev"]
                           for p in sorted((play / "runs").rglob("round.json"))]
    res["game_keys"] = sorted({k.read_text(encoding="ascii").strip() for k in (play / "runs").rglob("game_keys.txt")})
    print(json.dumps(res, indent=1, ensure_ascii=False))
    ok = (r.returncode == 0 and res["overlay"] and res["no_tassupport"] and res["records"] == 2 and not leaks
          and not outside and res["modules"] > 0)
    print("E2E", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
