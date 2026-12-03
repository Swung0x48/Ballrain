---
name: training-monitor
description: 查看学习器和 runner 的运行状态：train.log 每行各字段的含义、episodes.csv 的从出生分支表、runner 的心跳和日志、哪些情况算异常。做例行检查、判断一次改动是好是坏、或者 sps 掉了时读。
---

# 监控学习器和 runner

## 学习器

`train.log` 每次更新写一行（PC 上的镜像位于 `runtime/m2-train-mac/<run>/`，由 `pull_run.sh` 每 5 分钟拉取一次）：

```
<unix 时间> u415990 steps 6699950080 sps 9711 frontier 936 band 0.88/40 eps 16 cp 0.88 fin 0.88 ret 689.56 deaths 0
stalls 2 fin_runs 14 sr_min 91473 ent 0.335 kl 0.0070 ev 1.00 upd 1.251s ... demo_acc 0.92 sil 129 +78 ... drops local:2=67,...
```

| 字段 | 含义 | 要注意 |
|---|---|---|
| `u` / `steps` | 更新次数 / 累计环境步数 | 不再增长：学习器停了（STOP、到 `--total-steps` 或出错），看日志末尾 |
| `sps` | 每秒环境步数 | 主线正常约 8k。掉一半通常是有 runner 掉线，或者后台进程被调到了 E 核 |
| `cp` / `fin` | 本次更新的回合中到达下一个盘点 / 通关的比例 | 只看单次更新噪声很大，看趋势要用分支表 |
| `ent` / `kl` | 策略熵 / 新旧策略 KL | 熵持续下降并接近 0 是坍缩；kl 突然变大说明更新不稳 |
| `ev` | 价值网络的解释方差 | 明显低于 0.9 时，价值网络没跟上（例如刚改过奖励） |
| `demo_acc` | 示范行上的动作准确率 | 加了示范之后跟踪它 |
| `drops` | 按来源统计、因过旧被丢弃的数据块 | 某个 `remote:` 来源持续很高：那台 runner 太慢或网络有问题 |

还要看：

- `WARNING remote`：10 分钟没收到远端数据。TensorBoard 里的 `remote/alive`、`remote/chunks_per_min` 也反映这个。
- `remote hub: <host> connected / disconnected`：runner 连上 / 断开。
- `STOPPED by the non-finite guard`：出现了非有限值，那一批数据存为 `nonfinite-u*.npz`。

## 判断好坏：从出生开局的分支表

只用从出生开局的命（`start_frame ≤ 1000`）判断。从 TAS 交接点开局的命，统计可能看起来很好，从出生开局却已经坍缩；之前出现过 12/20 → 1/20 的情况。

```powershell
uv run python tools/episode_table.py runtime/m2-train-mac/r10/episodes.1.csv --branch mt53:196371 --branch mt54:197638
uv run python tools/episode_table.py runtime/m2-train-mac/r10/episodes.1.csv --last 2000
```

每个分支（按启动脚本切换时的更新次数划分）输出：命数、通关率、小节1–4 分段的中位数和 p10、SR 的中位数 / 最快 10% 的中位数 / 最好成绩、HS 中位数和前 5。
进度报告里要写小节1–4 的分段中位数，并和 TAS、上一个分支对比。

一次改动要积累约 1,000 次更新的数据再下结论；在同一个检查点上比较两个模型时，用配对评测（specialist-merge）。

## runner

runner 上的 `<runtime>/m2-train/remote-<tag>/`：

- `heartbeat.json`：bridge 每 30 秒写一次，包含连接状态和各 worker 情况。超过 3 分钟没更新时，supervisor 会自动重启 bridge。
- `remote.log`：bridge 的日志，包括 `connected to`、`disconnected; reconnecting`、`worker i fatal`、静默文件状态。
- `supervisor.log`：每次重启的原因。

一条命令看 runner 状态，按路径只统计自己的进程：

```powershell
$eng = @(Get-CimInstance Win32_Process -Filter "Name='BallanceMMOSimTool.exe'" | Where-Object { $_.ExecutablePath -like "C:\ballrain\*" })
$py = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.ExecutablePath -like "C:\ballrain\*" })
"{0} engines, {1} python, free {2:N1} GB" -f $eng.Count, $py.Count, ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB)
Get-Content C:\ballrain\repo\runtime\m2-train\remote-<tag>\heartbeat.json
Get-Content C:\ballrain\repo\runtime\m2-train\remote-<tag>\remote.log -Tail 5
```

`episodes*.csv` 的 `host` 列和 `backend` 列可以反映每台机器贡献的数据比例。看板上的“数据来源”也是按这两列算的。

## 例行检查

- 一切正常时不发消息。只在有变化、出问题或需要决定时报告。
- 检查到问题立刻报告；重启了什么，要确认重启成功后再报告。
- 出现新的最高 HS 时，走 highlight-video 流程。
- 等待、拉取、长时间的统计都放在后台跑。
- 检查磁盘空间。可以自己清理可再生成的中间文件（视频采集、原始示范）；删除检查点或 run 目录前要先问。
