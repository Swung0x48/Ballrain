# Ballrain

**在原版 *Ballance*（2004 零售版 `Player.exe` + 2002 `physics_RT.dll`）上训练强化学习 AI。**

所有训练与实跑轨迹均来自原版物理，并且每一局都能导出为标准 legacy `.tas`，在真正的原版游戏 + TASSupport（patched 0.3.12，`LegacyMode 1`）中逐帧实机复现。

- **在线训练看板 & 1080p60 带原声精彩回放**：https://ballrain.swung0x48.com/
- **动态起步（RollingStart）人类刷榜 & 示范贡献**：https://ballrain.swung0x48.com/rollingstart （[玩家使用说明](https://ballrain.swung0x48.com/rollingstart/guide)）

---

## 核心特性

1. **原版物理保真 + 2002-DLL 无头加速**
   - `BallrainIO`（C++ BML+ 0.3.12 Mod）与 `BallanceMMOSimTool` 无头后端共用同一套锁步协议，支持跨主机分布式训练与原版实机 100% 逐字节复现验收。
2. **双目标：SR（速通）与 HS（高分）**
   - **SR**：出生到登上飞船的最短游戏内时间（按 BML+ 0.3.12 SR 计时器）；
   - **HS**：完整拾取加分球与生命球的官方结算高分（如第 1 关已突破纯从出生 **`HS 4724` / `98.356s`**，向人类世界纪录 `4736` 与 TAS `4741` 推进）。
3. **349 维接触压力感知 + 专项教师蒸馏**
   - 观测涵盖球体运动、相机、地形高度、轨道边缘、可达性、分数球及真实 3D 接触压力；通过反向课程、自模仿（SIL）与分段专项教师配对评测持续迭代主线模型。
4. **动态起步（RollingStart）人机协作**
   - 服务端下发模型实跑交接点，人类玩家在原版游戏中无缝接手冲速/过关并自动上传逐帧记录；公开版客户端支持按「类别 → 分段（如 `HS01` 下的各交接点）」层级直接指定练习段或随机抽取。
5. **实时看板、带原声精彩回放 & 24×7 直播舞台**
   - 自动录制 1080p60 + 48 kHz 原声双版精彩回放（纯画面 + 决策/观测侧栏），并提供零 token 的 24×7 全真实随机局实时直播推流舞台。

---

## 仓库结构

| 目录 | 说明 |
|---|---|
| `BallrainIO/` | C++ BML+ 0.3.12 Mod（回放模式与 agent 锁步通信） |
| `ballrain/` | Python 核心包（环境、协议、特征、奖励、PPO 训练、无头启动器、段搜索、RollingStart 服务端） |
| `headless/` | BallanceMMO x87-soft 无头引擎补丁与跨平台编译/训练脚本 |
| `scripts/` | 训练、评估、M0 保真门禁、数据集与参考线构建脚本 |
| `tools/dashboard/` | 公开训练进度看板与 1080p60 决策侧栏渲染 |
| `tools/play/` | 动态起步（RollingStart）玩家端、打包脚本、自动计分与排行榜前端 |
| `tools/live/` | 24×7 实机直播舞台（`live_stage.py`）、随机推理队列（`live_runner.py`）与权重同步 |
| `docs/` | 全部技术设计、协议规范与操作文档（见下表） |
| `skills/` | 运维说明：训练启动、runner、监控、专项合并、看板、TensorBoard、动态起步、隧道、直播（另见 `AGENTS.md`） |
| `tests/` | 离线单元测试套件（`uv run pytest`，默认不启动游戏） |
| `reference/`、`legacy/` | 参考源码（TASSupport）与早期原型归档 |

---

## 快速开始

```bash
# 1. 安装依赖并运行离线单元测试
uv sync
uv run pytest

# 2. 启动本地训练进度看板
uv run python tools/dashboard/server.py --host 0.0.0.0 --port 8088
```

完整的本地游戏拷贝准备、Mod 编译、窗口隐藏/静音控制、Python `BallanceEnv` 调用示例与 M0 门禁验收见 **[docs/setup-and-runtime.md](docs/setup-and-runtime.md)**。

---

## 文档导航（`docs/`）

| 文档 | 内容 |
|---|---|
| [setup-and-runtime.md](docs/setup-and-runtime.md) | 环境搭建、`ballrain/` 模块清单、窗口/音频控制、Python API 与 M0 门禁 |
| [benchmarks.md](docs/benchmarks.md) | 各关 SR / HS 基准、人类世界纪录与 TAS 参考 |
| [observations.md](docs/observations.md) | 观测向量（含 349 维接触压力）、奖励设计、反向课程与录制规范 |
| [agent-protocol.md](docs/agent-protocol.md) | `BallrainIO` 与 Python 侧共享内存/Socket IPC 线格式契约 |
| [state-spec.md](docs/state-spec.md) | 游戏逐帧状态字段清单 |
| [headless.md](docs/headless.md) | 无头后端（BallanceMMO x87-soft / 2002-DLL）原理、编译与分布式训练 |
| [play-service.md](docs/play-service.md) | 动态起步（RollingStart）服务端、玩家端与打包机制 |
| [cut-specialists.md](docs/cut-specialists.md) | 分段专项训练、冻结配对评测门禁与主线合并流程 |
| [segsearch.md](docs/segsearch.md) | 段搜索（自动 TAS）设计与用法 |
| [policy-merge.md](docs/policy-merge.md) | 多策略合并与蒸馏记录 |
| [roadmap.md](docs/roadmap.md) | 里程碑规划与阶段目标 |
| [terminology.md](docs/terminology.md) | 项目术语表 |
| [tools/dashboard/README.md](tools/dashboard/README.md) | 训练进度看板配置与公开字段说明 |
