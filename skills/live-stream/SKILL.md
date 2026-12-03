---
name: live-stream
description: 跨机 24×7 直播：主机把最新主线权重同步到直播机（sync_ckpt.py），直播机的 WSL 里不停地用最新模型跑随机推理局、排进队列（live_runner.py），Windows 侧的舞台窗口用原版游戏按 1× 原速重放每一局，再配上中文面板（live_stage.py），供直播软件采集。要启动、恢复或修改直播时读。
---

# 跨机直播

## 三段

```
主机 (训练镜像所在)          直播机 WSL2 (Linux)                     直播机 Windows
sync_ckpt.py  ──scp──▶  /mnt/c/BallrainLive/ckpt/latest.pt
 每 5 分钟                pb.json
                          live_runner.py ──▶ /mnt/c/BallrainLive/queue/<bundle>/  ──▶ live_stage.py
                          （无头引擎，随机采样）   frames.bin + meta + 逐步数据          1920×1080 窗口 → 直播软件
```

| 部分 | 文件 | 说明 |
|---|---|---|
| 权重同步 | `tools/live/sync_ckpt.py` | 主机常驻。主线 `latest.pt`（`BALLRAIN_LIVE_CKPT`）有变化就先传成 `.tmp`，再原子改名；同时把看板 `highlight.json` 里的最佳成绩写成 `pb.json` 一起传过去 |
| 推理队列 | `tools/live/live_runner.py` | 直播机 WSL 常驻。`latest.pt` 一变就重新加载；队列里少于 `--queue-target`（默认 2）局时，用无头引擎从出生点跑一局完整的随机采样（不脚本化、不挑局）；每局写成一个原子的 bundle |
| 舞台 | `tools/live/live_stage.py` | 直播机 Windows 常驻。窗口 “Ballrain Live Stage”，固定 1920×1080：左边 1440×1080 是隐藏的原版 `Player.exe` 按 1× 原速重放 bundle 的画面（经录制版 BallrainIO 的命名管道），右边 480 宽是面板（按键、9 向策略、支持力、速度、小节计时、模型版本、本场统计）；两局之间显示 3.5 秒结果卡。`Player.exe` 退出或卡住时会自动恢复 |

## 直播机准备

- Windows 侧：`C:\BallrainLive\`（可以用 `BALLRAIN_LIVE_ROOT` 改）下放 `game\`（原版游戏，装录制版 BallrainIO、BML+，`physics_RT.dll` 是 2002 原版）、
  `queue\`、`state\`、`ckpt\`。Python 环境需要 `Pillow`、`numpy`（`uv sync` 会装好），另外要装 `pygame`（`uv pip install pygame`，它不在 `pyproject.toml` 里）。
- WSL 侧：仓库（`REPO` 默认是脚本所在的仓库），Linux x86-64 的无头引擎；引擎必须是带接触支持力（contact pressure）的构建，和主线的观测维数一致。
  环境变量 `BALLRAIN_HL_BIN` 和 `BALLRAIN_HL_ROOT` 指向引擎和游戏数据。
- WSL 里开 SSH 服务，只允许密钥登录，供主机的 `sync_ckpt.py` 使用。如果直播机在公网，它的公网 IP 可能会变；连接前先比对 host key。

## 启动

```powershell
# 主机：地址和密钥只放在环境变量里（真实值写在本机 runtime/notes/）
$env:BALLRAIN_LIVE_HOST = '<user>@<live-host>'; $env:BALLRAIN_LIVE_PORT = '<port>'; $env:BALLRAIN_LIVE_KEY = '<key file>'
Start-Process -WindowStyle Hidden -PassThru .venv\Scripts\python.exe -ArgumentList '-u','tools\live\sync_ckpt.py' `
  -RedirectStandardOutput runtime\live-sync.out -RedirectStandardError runtime\live-sync.err
```

```sh
# 直播机 WSL
cd <repo> && BALLRAIN_HL_BIN=<engine> BALLRAIN_HL_ROOT=<game> nohup uv run python tools/live/live_runner.py \
  --root /mnt/c/BallrainLive --copy hl-live-00 > ~/live_runner.log 2>&1 &
```

```powershell
# 直播机 Windows：在用户的桌面会话里启动（窗口需要可见，直播软件才能采集）
uv run python tools\live\live_stage.py
```

然后在直播软件里添加窗口采集，选 “Ballrain Live Stage”，音频采集选这个窗口的进程（游戏原声）。

## 检查与维护

- 主机：`live-sync.out` 里应该出现 `Synced latest.pt`。
- WSL：`~/live_runner.log`；`/mnt/c/BallrainLive/queue/` 里一般有 1–2 个 bundle。
- 舞台：面板上显示的模型更新次数应该跟着主线增长；`state/stats.json` 是本场统计。
- 舞台每分钟读一次看板 `/api/status`（`BALLRAIN_STATUS_URL`），把最新进展和最好成绩显示出来。
- 直播机上可能还有别人的程序和画面，只动自己记录的 PID。
- 改面板时注意：面板是公开直播的画面，规则和看板一样，不出现路径、主机、玩家名。
