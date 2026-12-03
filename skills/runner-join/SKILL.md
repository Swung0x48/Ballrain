---
name: runner-join
description: 把一台新机器作为 runner（远端 rollout worker）接到主线学习器上，或者停掉、暂停一台 runner。要加算力、换 runner 或 runner 出问题时读。
---

# 加入 runner

runner 是一台跑若干个无头引擎的机器。每个引擎对应一个 worker 进程，产出的数据块经局域网送给学习器
（`ballrain.train.remote`）。worker 用的环境模板、权重和课程都由学习器下发，runner 本机只决定用哪个引擎、开几个副本。

## 结构

```
remote_supervisor_m2.py --tag <tag> -- <remote_worker_m2.py 的参数>
  └─ remote_worker_m2.py（bridge）
       └─ 每个副本一个 worker 进程 → 一个 BallanceMMOSimTool 无头引擎
```

- supervisor 读 bridge 的 `heartbeat.json`（每 30 秒写一次）。遇到以下情况会重启 bridge，并且用的是当前代码：
  - 进程退出；
  - 心跳超过 180 秒没更新；
  - 已连上但 600 秒没有转发任何数据（静默文件存在时不算）；
  - worker 每分钟致命错误超过 5 次。
- 输出目录 `<runtime>/m2-train/remote-<tag>/`：`heartbeat.json`、`remote.log`、`supervisor.log`、`episodes/`。

## 步骤

1. 按 machine-setup 准备好机器（`C:\ballrain\repo`、`hl\`、`game\`、`.venv`）。repo 和主机一致，并且带上 `benchmarks/`。
2. **先核对观测**：在 runner 上用同一个检查点，从同一个 TAS 帧算第一帧观测，和主机对比，要求完全一致。
   少了数据目录时会悄悄算出不同的观测，这类数据之前作废过一次。
3. 在 runner 上放一个启动脚本 `C:\ballrain\ops\start.ps1`。它从 stdin 读密钥，再用 WMI（`Win32_Process.Create`）建进程，
   这样 SSH 断开后进程还在。密钥只放进新进程的环境变量：

   ```powershell
   param([int]$N = 8, [string]$Learner = "", [string]$Tag = "r10-runnerX")
   $key = [Console]::In.ReadLine().Trim(); if (-not $key) { throw "no key on stdin" }
   $copies = (0..($N - 1) | ForEach-Object { "hlw-{0:D2}" -f $_ }) -join ","
   $args = @("scripts\remote_supervisor_m2.py", "--tag", $Tag, "--", "--learner", $Learner, "--copies", $copies,
             "--backend", "headless", "--label", "headless2002", "--host-label", "runnerX",
             "--hl-bin", "C:/ballrain/hl/BallanceMMOSimTool.exe", "--hl-root", "C:/ballrain/game", "--hl-ball-order", "retail",
             "--quiet-file", "C:\ballrain-quiet", "--priority", "below_normal")
   $cmd = '"C:\ballrain\repo\.venv\Scripts\python.exe" ' + ($args -join " ")
   $envs = @(Get-ChildItem env: | Where-Object { $_.Name -ne "BALLRAIN_REMOTE_KEY" } | ForEach-Object { "$($_.Name)=$($_.Value)" })
   $envs += "BALLRAIN_REMOTE_KEY=$key"
   $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ EnvironmentVariables = [string[]]$envs; ShowWindow = [uint16]0 }
   $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = "C:\ballrain\repo"; ProcessStartupInformation = $si }
   "create: rc $($r.ReturnValue) pid $($r.ProcessId)"
   ```

4. 从持有密钥的地方通过管道启动，命令行和终端里都不出现密钥：
   `<取密钥> | ssh <user>@<runner> "powershell -File C:\ballrain\ops\start.ps1 -N 8 -Learner <learner-host>:<port>"`。
   记下返回的 PID，写进本机 `runtime/notes/`。
5. 副本数：每个引擎约占一个物理核和 0.5–1 GB 内存。给机器上的其他用途留出余量，先开少一点。
6. 在看板上显示这台机器：dashboard 的 `--source-labels` 里加 `runnerX=<通用机型名>`（不写主机名）。
7. 验证：学习器的 `train.log` 里出现这台 runner 的连接记录，sps 上升，`episodes*.csv` 的 `host` 列出现 `runnerX`（training-monitor）。

Linux / Mac 的 runner 做法一样：`--backend headless` 加上该平台的引擎和 `--hl-root`，用 `nohup` 或 `setsid` 让进程脱离 SSH。

## 暂停、停止

- 暂停：创建静默文件（`--quiet-file`，上例是 `C:\ballrain-quiet`）。worker 会停下，连接保留。删掉文件就恢复。
- 只停 bridge（supervisor 会再拉起来）：`remote-<tag>/STOP`。
- 整个停掉：`remote-<tag>/SUPERVISOR_STOP`。supervisor 会先停 bridge，再按路径停掉自己副本里残留的引擎。
- 强制停：只杀记录下来的 PID 及其进程树。不要用按进程名杀进程的脚本，机器上可能有别人的进程。
- runner 上的本地覆盖参数写在 `remote-<tag>/worker_overrides.json`（目前只允许 `skip_respawn_from_sector`），bridge 重启时读取。
