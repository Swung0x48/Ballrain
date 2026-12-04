"""Build the portable Ballrain play package (Windows x64): one folder + zip with its own Python runtime.

    .venv/Scripts/python.exe tools/play/build_package.py [--source-copy runtime/human-agent-01] [--out runtime/play/dist]

Layout:
  BallrainPlay-<v>/
    试玩.cmd              launcher (runtime\\python.exe app\\ballrain_play.py)
    说明.html             short Chinese start guide (tools/play/readme_local_zh.html); the full guide is served
                          online at /rollingstart/guide (tools/play/guide_zh.html)
    runtime/              CPython (copied from this interpreter's base install; python314._pth pins sys.path to
                          Lib, DLLs and ..\\app, so no installed Python, PYTHON* variable or user site is used)
    app/                  ballrain_play.py, the ballrain modules it needs (client, tas, protocol, transport, instances,
                          audio, state), numpy (+ numpy.libs)
    overlay/              put on top of the player's own Ballance copy: BML+ 0.3.12 (BMLPlus.dll, AngelScript.dll,
                          ModLoader fonts / themes / BML.cfg), BallancePlayer (Bin/Player.exe, Bin/Player.ini),
                          BallrainIO.bmodp
    licenses/
No Ballance game file, TAS record, prefix, token or path of this PC goes in (checked at the end).
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/play/client"))

APP_MODULES = ("__init__", "client", "tas", "protocol", "transport", "instances", "audio", "state")
OVERLAY_FILES = ("BuildingBlocks/BMLPlus.dll", "BuildingBlocks/AngelScript.dll", "Bin/Player.exe",
                 "ModLoader/Mods/BallrainIO.bmodp", "ModLoader/palette.ini", "ModLoader/Configs/BML.cfg")
OVERLAY_DIRS = ("ModLoader/Fonts", "ModLoader/Themes")
LIB_SKIP = {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "__pycache__", "lib2to3",
            "pydoc_data", "venv"}
DLL_SKIP = re.compile(r"(_tkinter|tcl\d+t?|tk\d+t?|_test.*|_ctypes_test|xxlimited.*|_testcapi.*)\.(pyd|dll)$", re.I)

PLAYER_INI = """[Startup]
LogMode=1
Verbose=0
ManualSetup=0
LoadAllManagers=1
LoadAllBuildingBlocks=1
LoadAllPlugins=1
[Graphics]
Driver=0
BitsPerPixel=32
Width=1024
Height=768
FullScreen=0
DisablePerspectiveCorrection=0
ForceLinearFog=0
ForceSoftware=0
DisableFilter=0
EnsureVertexShader=0
UseIndexBuffers=0
DisableDithering=0
Antialias=0
DisableMipmap=0
DisableSpecular=0
EnableScreenDump=0
EnableDebugMode=0
VertexCache=16
TextureCacheManagement=1
SortTransparentObjects=1
TextureVideoFormat=UNKNOWN_PF
SpriteVideoFormat=UNKNOWN_PF
[Window]
ChildWindowRendering=0
Borderless=0
ClipCursor=0
AlwaysHandleInput=0
[Game]
Language=1
SkipOpening=1
ApplyHotfix=1
UnlockFramerate=0
UnlockWidescreen=0
UnlockHighResolution=0
"""

BALLANCEPLAYER_LICENSE = """BallancePlayer (overlay/Bin/Player.exe), https://github.com/doyaGu/BallancePlayer

MIT License

Copyright (c) 2022 kakuty

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

LAUNCHER = ("@echo off\r\nchcp 65001 >nul\r\ntitle Ballrain 试玩\r\n"
            "\"%~dp0runtime\\python.exe\" -I -X utf8 \"%~dp0app\\ballrain_play.py\" %*\r\n"
            "echo.\r\npause\r\n")


def copy_tree(src: Path, dst: Path, skip_dir=lambda p: False, skip_file=lambda p: False) -> None:
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if any(skip_dir(Path(*rel.parts[:i + 1])) for i in range(len(rel.parts) - (0 if p.is_dir() else 1))):
            continue
        if p.is_file() and not skip_file(p):
            q = dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)


def build(source_copy: Path, out: Path, mod: Path | None = None) -> Path:
    import ballrain_play
    import numpy
    v = ballrain_play.VERSION
    root = out / f"BallrainPlay-{v}"
    if root.exists():
        # a tool started from this folder (the local slow-motion tool, a test) keeps its binaries mapped: deleting would
        # take away the files it has not loaded yet and then fail on the mapped ones. A mapped .exe / .dll / .pyd cannot
        # be opened for writing, so look before anything is deleted.
        for f in sorted(root.rglob("*")):
            if f.suffix.lower() in (".exe", ".dll", ".pyd") and f.is_file():
                try:
                    open(f, "r+b").close()
                except OSError:
                    raise SystemExit(f"{root} is in use ({f.name} is loaded by a running process); close what runs "
                                     "from it, or build under a new VERSION") from None
        shutil.rmtree(root)
    root.mkdir(parents=True)
    # runtime
    base = Path(sys.base_prefix)
    rt = root / "runtime"
    rt.mkdir()
    ver = f"{sys.version_info.major}{sys.version_info.minor}"
    for n in ("python.exe", f"python{ver}.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
        if (base / n).is_file():
            shutil.copy2(base / n, rt / n)
    copy_tree(base / "DLLs", rt / "DLLs", skip_file=lambda p: bool(DLL_SKIP.search(p.name)) or p.suffix == ".pdb")
    copy_tree(base / "Lib", rt / "Lib", skip_dir=lambda r: r.name in LIB_SKIP,
              skip_file=lambda p: p.suffix in (".pyc", ".pdb"))
    (rt / f"python{ver}._pth").write_text("Lib\nDLLs\n..\\app\n", encoding="ascii")
    # app
    app = root / "app"
    (app / "ballrain").mkdir(parents=True)
    shutil.copy2(REPO / "tools/play/client/ballrain_play.py", app / "ballrain_play.py")
    for m in APP_MODULES:
        shutil.copy2(REPO / "ballrain" / f"{m}.py", app / "ballrain" / f"{m}.py")
    npdir = Path(numpy.__file__).parent
    copy_tree(npdir, app / "numpy", skip_dir=lambda r: r.name in ("tests", "__pycache__", "f2py", "_pyinstaller", "typing"),
              skip_file=lambda p: p.suffix in (".pyc", ".pyi", ".pdb") or p.name.endswith((".h", ".lib")))
    if (npdir.parent / "numpy.libs").is_dir():
        copy_tree(npdir.parent / "numpy.libs", app / "numpy.libs")
    # overlay
    ov = root / "overlay"
    for f in OVERLAY_FILES:
        (ov / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_copy / f, ov / f)
    for d in OVERLAY_DIRS:
        copy_tree(source_copy / d, ov / d)
    if mod is not None:  # a newer BallrainIO than the source copy's (the play tool's hand-over countdown needs 0.3.4)
        shutil.copy2(mod, ov / "ModLoader" / "Mods" / "BallrainIO.bmodp")
    (ov / "Bin" / "Player.ini").write_text(PLAYER_INI.replace("\n", "\r\n"), encoding="ascii", newline="")
    # licenses, launcher, readme
    lic = root / "licenses"
    lic.mkdir()
    shutil.copy2(base / "LICENSE.txt", lic / "Python-LICENSE.txt")
    for di in npdir.parent.glob("numpy-*.dist-info"):
        for f in (x for x in di.rglob("LICENSE*") if x.is_file()):
            shutil.copy2(f, lic / f"NumPy-{f.name}")
    shutil.copy2(source_copy / "LICENSE", lic / "BMLPlus-LICENSE.txt")
    (lic / "BallancePlayer-LICENSE.txt").write_text(BALLANCEPLAYER_LICENSE.replace("\n", "\r\n"), encoding="utf-8",
                                                   newline="")
    (root / "试玩.cmd").write_bytes(LAUNCHER.encode("utf-8"))
    html = (REPO / "tools/play/readme_local_zh.html").read_text(encoding="utf-8").replace("__VERSION__", v)
    (root / "说明.html").write_text(html, encoding="utf-8")
    check(root)
    z = out / f"BallrainPlay-{v}-windows-x64.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(out).as_posix())
    return z


def check(root: Path) -> None:
    """Nothing private or not ours to give: no game files, TAS, prefixes, tokens, and no path of this PC in text."""
    bad = []
    forbidden_names = re.compile(r"(\.tas|\.bin|\.nmo|\.cmo|\.tdb|token|config\.toml|physics_RT\.dll|CK2\.dll|VxMath\.dll)$", re.I)
    home = str(Path.home())
    needles = [s.encode() for s in (home, home.replace("\\", "/"), str(REPO), REPO.as_posix(), Path.home().name)]
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if forbidden_names.search(p.name):
            bad.append(f"name: {rel}")
        if p.suffix.lower() in (".py", ".txt", ".cmd", ".ini", ".cfg", ".json", ".md", ".toml", ".html"):
            data = p.read_bytes()
            for n in needles:
                if n.lower() in data.lower():
                    bad.append(f"text {n.decode()!r} in {rel}")
    if bad:
        raise SystemExit("package check failed:\n  " + "\n  ".join(bad[:40]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-copy", type=Path, default=REPO / "runtime/human-agent-01",
                    help="a game copy to take BML+, BallancePlayer and BallrainIO from (read only)")
    ap.add_argument("--out", type=Path, default=REPO / "runtime/play/dist")
    ap.add_argument("--no-7z", action="store_true", help="skip the .7z (needs 7-Zip)")
    ap.add_argument("--mod", type=Path, default=REPO / "BallrainIO/build-play/BallrainIO.bmodp",
                    help="BallrainIO.bmodp to ship (default: BallrainIO/build-play, else the source copy's)")
    ap.add_argument("--publish", action="store_true", help="copy the archives to runtime/play/downloads (the guide's download buttons)")
    a = ap.parse_args()
    z = build(a.source_copy, a.out, a.mod if a.mod and a.mod.is_file() else None)
    size = z.stat().st_size
    folder = a.out / z.stem.replace("-windows-x64", "")
    tot = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    print(f"{z}  zip {size / 1e6:.1f} MB, unpacked {tot / 1e6:.1f} MB, sha256 {hashlib.sha256(z.read_bytes()).hexdigest()}")
    outs = [z]
    if not a.no_7z:  # the 7z: file names always in UTF-8, whatever unpacker the player uses
        exe = shutil.which("7z") or next((str(x) for x in (Path(r"C:/Program Files/7-Zip/7z.exe"),
                                                            Path(r"C:/Program Files (x86)/7-Zip/7z.exe")) if x.is_file()), None)
        if exe is None:
            print("7-Zip not found: no .7z")
        else:
            s7 = z.with_suffix(".7z")
            s7.unlink(missing_ok=True)
            subprocess.run([exe, "a", "-t7z", "-mx=9", "-bso0", "-bsp0", str(s7), folder.name], cwd=str(a.out), check=True)
            print(f"{s7}  7z {s7.stat().st_size / 1e6:.1f} MB, sha256 {hashlib.sha256(s7.read_bytes()).hexdigest()}")
            outs.append(s7)
    if a.publish:  # the play service offers the newest of each on /rollingstart/guide
        dl = REPO / "runtime/play/downloads"
        dl.mkdir(parents=True, exist_ok=True)
        for f in outs:
            shutil.copy2(f, dl / f.name)
            print(f"published {f.name}")


if __name__ == "__main__":
    main()
