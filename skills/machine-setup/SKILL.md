---
name: machine-setup
description: 每类机器（Windows 主机、Mac 学习器、Windows runner、Linux/WSL 引擎机）要装什么、目录怎么放、SSH 和优先级怎么配。新机器加入前、或者换机器时读。
---

# 机器配置

## 角色

| 角色 | 典型机器 | 跑什么 |
|---|---|---|
| 学习器 | Mac（Apple Silicon） | `scripts/train_m2.py`（PPO 学习器 + 本机无头 worker），`--remote-listen` 收远端 runner 的数据 |
| 主机 | Windows PC（有原版游戏、GPU） | 原版游戏副本（录像、核对）、看板、TensorBoard、动态起步服务、隧道、专项训练（GPU） |
| runner | 任意 Windows x86-64 | `remote_supervisor_m2.py` → 若干个无头引擎（原版 2002 `physics_RT.dll`）给学习器出数据 |
| 引擎机 | Linux / WSL2 x86-64 | 无头引擎的 x87-soft 构建：评测、专项、直播推理队列 |

不要用 Wine / Rosetta 跑原版游戏做训练；可移植的算力只走“无头引擎 + x87-soft 物理”（`docs/headless.md`）。

## 通用

- Python 环境一律 `uv sync`（CPython 3.12，`pyproject.toml` / `uv.lock`）。远端机器在仓库目录里跑 `uv run --offline ...` 或 `.venv` 里的 python。
- 只用 SSH 密钥登录，不用密码。远端机器的地址、用户、密钥文件名写在本机 `runtime/notes/`，不进仓库。
- 学习器和 runner 之间的共享密钥是环境变量 `BALLRAIN_REMOTE_KEY`。它只经 stdin 或进程环境传递，不写进命令行、文件或日志，也不打印。
- `runtime/` 整个不进 git（`.gitignore`）。游戏副本、模型、日志、媒体都在这下面；`BALLRAIN_RUNTIME` 可以改位置。
- 远端包要带上 `benchmarks/`（参考线 `refpaths-*`、`placements/` 等）。少了它们，观测会悄悄变样。新 runner 第一次连上之前，先在远端算一帧观测，和主机比对一致再接训练。

## Windows 主机

1. `uv sync`；`uv run pytest` 能过。
2. 原版游戏放到 `runtime/ref`（只装 TASSupport，做保真参照）和 `runtime/train-00`（只装 BallrainIO）。
   `BallrainIO/build-local.bat` 编出 mod，`uv run python scripts/make_copies.py` 建并校验其余副本，`--sync-mod` 同步新 mod，
   `--splash off` 去掉启动画面。细节见 `docs/setup-and-runtime.md`。
3. 录像副本 `runtime/video-00`：装录制版 BallrainIO（`BallrainIO/build-capture.bat`），`Bin/Player.ini` 设 `Width=1440`、`Height=1080`、
   `UnlockHighResolution=1`（见 highlight-video）。
4. 无头引擎（Windows x86，用原版 2002 DLL）：`headless/build_win.ps1 SRC_TAR WORK_DIR`（环境变量见脚本头），
   过 `docs/headless.md` 第 7、13 节的门禁后放到 `runtime/hl-win/bin-*`，`runtime/hl-win/game` 放一份游戏数据。
5. 后台 Python 会被调度到 E 核（EcoQoS），速度掉一半。长任务启动后，对**自己的** PID 关掉 EcoQoS（`SetProcessInformation` 的
   `ProcessPowerThrottling`，或者用 `Start-Process` 后改 `PriorityClass`），只改自己的进程。
6. 有挖矿等其他 GPU 程序时，训练前先停、训练完再开；只记录它的 PID，不写它的命令行。

## Mac 学习器（`headless/mac/`）

```sh
MAC_DIR=$HOME/ballrain headless/mac/setup_mac.sh SRC_TAR      # uv sync + 编引擎（新目录，不覆盖正在用的）
# 按 docs/headless.md 第 7 节过门禁
MAC_DIR=$HOME/ballrain headless/mac/setup_mac.sh --activate   # 记录到 $MAC_DIR/hl/ENGINE，新 run 才会用它
```

- 目录：`$MAC_DIR/repo`（仓库，`headless/mac/push_repo.sh` 从 PC 推过去）、`$MAC_DIR/game`（游戏数据）、`$MAC_DIR/hl/`（引擎）。
- 训练用 `caffeinate` 防睡眠（`train_mac.sh` 已处理）。从 `/bin/sh` 启动，不从 zsh 启动，保持正常优先级。
- PC 用 `headless/mac/pull_run.sh RUN 300` 把 run 目录（日志、TensorBoard、检查点）拉到 `runtime/m2-train-mac/RUN`，
  `pull_traced.sh` 拉带轨迹的回合。需要 `BALLRAIN_MAC=<user>@<mac>`，可选 `BALLRAIN_MAC_SSH="-i <key>"`。

## Windows runner

- 目录约定：`C:\ballrain\repo`（仓库 + `.venv`）、`C:\ballrain\hl\BallanceMMOSimTool.exe`（Windows 无头引擎）、`C:\ballrain\game`（游戏数据，
  `physics_RT.dll` 必须是 2002 原版）、`C:\ballrain\ops\`（start / status / stop 脚本，见 runner-join）。
- 需要 x86 的 VC++ 2015–2022 运行库。
- 开 OpenSSH Server，只允许密钥登录。
- 机器上有别人的东西（别的会话、BMMO、WSL 里的服务）时，只动 `C:\ballrain*` 下的进程。

## Linux / WSL2 引擎机

- 引擎：`docs/headless.md` 11.1（Linux x86-64 的 x87-soft 构建）。`BALLRAIN_HL_BIN` / `BALLRAIN_HL_ROOT` 指向引擎和游戏数据。
- Linux 上 `train_m2.py` 默认 `spawn` 启动 worker。
- 直播推理队列跑在 WSL 里，详见 live-stream。
