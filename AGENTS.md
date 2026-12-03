# AGENTS.md

给在这个仓库里工作的 agent（和人）的说明：项目是什么，代码在哪，运维怎么做，哪些规则不能破。项目介绍见 `README.md`，
各子系统的启动和维护步骤见 `skills/`。

## 项目

Ballrain 在原版 *Ballance*（零售版 `Player.exe` + 2002 `physics_RT.dll`）上训练强化学习模型，目标是 SR（竞速）和 HS（高分）。
训练数据主要来自无头引擎（BallanceMMOSimTool 加 x87-soft 物理，或者加载原版 2002 DLL）。每一局都能导出 legacy `.tas`，
在原版游戏 + TASSupport 里逐帧复现。

## 代码结构

| 位置 | 内容 |
|---|---|
| `ballrain/` | Python 包：环境（`env.py`、`vecenv.py`）、协议（`protocol.py`、`transport.py`）、特征、奖励、训练（`train/`）、无头启动器（`headless.py`）、动态起步服务（`play/`）、算力池（`pool/`） |
| `scripts/` | 入口：`train_m2.py`（学习器）、`remote_worker_m2.py` / `remote_supervisor_m2.py`（runner）、`eval_m2.py`、`build_demo.py`、门禁 |
| `BallrainIO/` | C++ BML+ mod（回放、agent 锁步、录制） |
| `headless/` | 无头引擎的补丁、构建脚本，以及 Mac 训练脚本（`headless/mac/`） |
| `native/` | C++ 志愿者客户端 |
| `tools/` | 看板、试玩、直播、合并、分析工具（`tools/README.md`） |
| `benchmarks/` | 参考线、关卡物体、成绩基准。远端包必须带上 |
| `docs/` | 设计与机制文档 |
| `skills/` | 运维说明，一个子系统一份 |
| `runtime/` | 游戏副本、run、模型、日志、媒体、本机笔记。**整个目录不进 git** |

## 运维 skills

| 要做的事 | 读 |
|---|---|
| 准备新机器 | `skills/machine-setup` |
| 开始、重启、停止主线训练 | `skills/training-start` |
| 加入或停掉 runner | `skills/runner-join` |
| 看学习器和 runner 的状态，判断改动好坏 | `skills/training-monitor` |
| 专项训练，合进主线 | `skills/specialist-merge` |
| 看板和进展报告 | `skills/dashboard` |
| 新纪录视频 | `skills/highlight-video` |
| TensorBoard | `skills/tensorboard` |
| 动态起步服务和试玩包 | `skills/rollingstart` |
| 公网隧道 | `skills/cloudflare-tunnel` |
| 24×7 直播 | `skills/live-stream` |
| 离线路线搜索 | `.claude/skills/route-scout` |

## 开发

```powershell
uv sync
uv run pytest            # 离线测试，不启动游戏
```

- 游戏进程只能经 `ballrain.instances` 在 `runtime/<copy>/Bin` 里启动。
- 无头引擎要指定 `BALLRAIN_HL_BIN` / `BALLRAIN_HL_ROOT`（或 `--hl-bin` / `--hl-root`）。
- 志愿者客户端的功能只写 C++（`native/`），服务端保持 Python。客户端只能在 `BALLRAIN_WORK_DIR` 的子目录里写文件，不新增路径类环境变量。

## 规则

**隐私和公开**

- 仓库是公开的。提交前检查 diff，不能出现：IP、主机名、用户名、SSH 目标、密钥文件名、令牌、本机绝对路径、玩家数据。
  这些只放在本机 `runtime/notes/`（不提交）；即使在那里也不写密钥和密码。
- 学习器共享密钥 `BALLRAIN_REMOTE_KEY` 只通过 stdin 或进程环境传递，不打印、不写入文件。远程登录只用 SSH 密钥。
- 看板、直播面板、进展报告和视频都是公开的，面向玩家。不出现路径、地址、进程号、运维琐事、玩家名或人类录像数据。
  视频要在出现玩家名的输入界面之前停止。
- 只用自己训练出的检查点（加载时会反序列化）。

**进程**

- 只停自己记录的 PID，或者按自己的副本标签加自己的输出目录来停。不要按进程名（`python`、`Player.exe`、`BallanceMMOSimTool`）批量杀进程。
- 学习器重启、等待、拉取、长时间测试一律放后台运行。
- 删除检查点或 run 目录前要先问；可再生成的中间文件（视频采集、原始示范）可以自己清理。

**训练**

- 判断改动只看从出生开局的命（`tools/episode_table.py`）。从交接点开局的统计会掩盖从出生开局的坍缩。
- 主线奖励里不加速度、贴边一类的新塑形；不改 batch、staleness、fps；不按关卡或小节拆网络。
  新线路优先用示范行（`--demo`），其次用老师窗口。
- 路线配置跟着检查点走，不写死。
- 每条模拟规则都要有依据（引擎数据、游戏表格），否则明确标注“假设”。

**写作和画图**

- 中文里的 Ballance 名词按 `docs/terminology.md`（盘点、小节、飞船、重生、死亡、变球器……）。
- 俯视图 x 向右、z 向上，不要把 z 轴反过来（游戏是左手坐标系）。描述左右时以玩家的视角为准。
- README 只写介绍、设计、用法和简短的现状；机制、数字和结果放到 `docs/`。不写流水账。

**git**

- 直接在 `main` 上提交并推送，不开分支和 PR。提交前按上面的隐私规则检查 diff。
- 里程碑模型用 `tools/export_model.py` 导出到 `models/`（LFS）。
