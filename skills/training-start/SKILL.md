---
name: training-start
description: 主线训练（学习器 scripts/train_m2.py）怎么启动、续训、重启换参数、停止和回滚。要开新 run、改主线参数、或学习器停了要接着跑时读。
---

# 主线训练：启动、重启、停止

## 构成

学习器 `scripts/train_m2.py` 在 Mac 上跑（`headless/mac/train_mac.sh`）。它自己带一组本机无头 worker，再用 `--remote-listen HOST:PORT`
接收 runner 的数据（runner-join）。每次更新后，它把新权重、观测统计和课程状态推给所有 worker。

输出在 `<runtime>/m2-train/<run>/`：`config.json`、`train.log`、`updates.csv`、`episodes*.csv`（一条命一行）、`runs*.csv`（一个游戏进程一行）、
`tb/`、`ckpt_<update>.pt`（每 `--ckpt-every` 次更新一个）、`latest.pt`、`anchor.csv`。

## 启动脚本

每个主线版本在 Mac 上有一份自己的启动脚本 `~/ballrain/mtNN_start.sh`（本机文件，不进仓库）。完整参数都写在脚本里：
示范、老师窗口、锚定、课程区、奖励、计数随机化等。改参数的做法是复制上一版，生成 `mt(NN+1)_start.sh`，只改要改的几处。
生成时用 assert 检查被替换的原文确实存在，防止 sed 静默不生效。上一版脚本保留，用来回滚。

脚本主体：

```sh
# 密钥从 stdin 读，只放进学习器进程的环境
read -r BALLRAIN_REMOTE_KEY; export BALLRAIN_REMOTE_KEY
MAC_DIR=$HOME/ballrain headless/mac/train_mac.sh r10 --resume \
  --remote-listen 0.0.0.0:<port> --total-steps <N> \
  --demo <demo.npz> --demo-coef ... \
  --teacher <ckpt> --teacher-extra '[{"ckpt": ..., "s_min": ..., "s_max": ...}]' \
  --anchor-mastered ... --counter-rand '{...}' --own-camera --reward '{"time_weight": 2.5, ...}' ...
```

- 新 run：`--run <name>`，不加 `--resume`。要从已有模型起步，用 `--init-from CKPT`；加上 `--init-full` 时，优化器、课程和计数器也一起接过来。
- 续训：`--resume`，从 `<run>/latest.pt` 接着跑。
- 换了奖励：先用 `--value-warmup N`，前 N 次更新只训练价值网络。
- 模型输入变了（例如加特征）：开新的 run，用 `--init-from` 加 `--init-full`，新增输入列初始化为零。不要直接 resume。

## 重启（换参数）

按顺序：

1. 从正在跑的学习器进程的环境里取出 `BALLRAIN_REMOTE_KEY`（不打印，直接通过管道交给后面的步骤）。
2. `touch <run>/STOP`。学习器会停掉所有 worker，worker 关掉自己的游戏进程。
3. 等学习器进程退出。
4. 用管道把密钥喂给新脚本：`printf '%s\n' "$KEY" | sh mtNN_start.sh`。`STOP` 文件在启动时会被自动删除。
5. 远端 runner 会自动重连，不用动。如果密钥换了，也通过 stdin 把新密钥发给每台 runner（runner-join）。

Mac 上用 `restart_mtNN.sh` 把这几步包成一个脚本。所有等待和重启都放在后台跑，不要阻塞会话。

## 停止

- 正常停：`touch <run>/STOP`。
- 到达 `--total-steps` 时学习器会自己停下。这时按上面的重启流程，提高 `--total-steps` 后再启动。
- 只停自己记录的 PID。不要按进程名（`python`、`BallanceMMOSimTool`）批量杀进程，机器上可能还有别的会话的任务。

## 回滚

- 换脚本回滚：用上一版的 `mt(NN-1)_start.sh` 按重启流程启动。
- 换权重回滚：先把 `latest.pt` 换成指定的 `ckpt_<u>.pt`，再 `--resume`。权重回滚要问负责人。
- 判断标准是从出生点开局的命，不能只看从 TAS 交接点开局的命（training-monitor）：通关率、小节1–4 分段中位数、SR 中位数和前 10%、HS 最高。
  合并或换参数后，如果通关率明显下降或某个小节变慢，就回滚。

## 规则

- 主线奖励里不加速度奖励、贴边奖励这类新塑形。不改 batch、staleness、fps。
- 不按关卡或小节拆网络头或模块。防遗忘只用通用手段：锚定已掌握的状态、重练。
- 路线配置（分支线、驱动流）跟着检查点走，不写死在代码里。
- 里程碑模型用 `tools/export_model.py`（会做脱敏）导出到 `models/`，走 LFS。
