# 环境搭建、模块清单与运行细节

本文档收录原 `README.md` 中的详细环境准备、模块说明、窗口/音频控制、Python 环境接口与 M0 门禁验收细节。

## 1. `ballrain/` 核心模块

| 模块 | 作用 |
|---|---|
| `tas.py` | legacy `.tas` 编解码 |
| `trace.py`、`gates.py` | 逐字节轨迹比较、M0 门禁判定 |
| `instances.py` | 游戏拷贝管理与启动（仅在 `runtime/<copy>/Bin` 下启动并核对路径）、创建训练拷贝 |
| `synth.py` | 合成测试输入 |
| `protocol.py`、`transport.py`、`client.py` | agent 模式：线格式、共享内存 + 事件、单进程会话 |
| `state.py`、`geometry.py`、`path.py`、`features.py` | 状态累积、几何、参考路径（TAS 参考线 / 盘点折线）、特征提取 |
| `rewards.py`、`recording.py` | 奖励计算；每进程 `.tas` + 元数据（SR 按 BML+ 0.3.12 规则） |
| `env.py`、`vecenv.py` | Gymnasium 环境（每条命一回合，可从 TAS 第 k 帧起步、预启动下一进程）、N 拷贝向量环境 |
| `curriculum.py` | TAS 起点与反向课程 |
| `train/` | M2 训练：`ppo.py`（网络、观测归一化、GAE、PPO/SIL/CUDAGraph 更新）、`worker.py`（异步 rollout worker） |
| `play/` | 动态起步（RollingStart）服务端 `ballrain.play.server` |
| `dataset.py` | TAS 数据集构建 |
| `fakegame.py` | 模拟 mod（同一套传输和线格式），用于测试与离线开发 |
| `headless.py` | 无头后端启动器（`EnvConfig(backend="headless")`），详见 `docs/headless.md` |
| `segsearch/` | 段搜索（自动 TAS），详见 `docs/segsearch.md` |

## 2. 常用脚本（`scripts/`）

| 脚本 | 作用 |
|---|---|
| `scripts/m0_gates.py` | M0 保真门禁 G0–G5（启动游戏） |
| `scripts/make_copies.py` | 创建 / 校验训练拷贝 `runtime/train-01..07`，同步新编译的 mod |
| `scripts/build_tas_dataset.py` | 用 agent 模式回放全部 TAS，保存逐帧原始状态 |
| `scripts/build_refpaths.py` | 从 TAS 数据集离线生成各关参考线 `benchmarks/refpaths/L<nn>.npz` |
| `scripts/m2_start_states.py` | TAS 起点的开销、吞吐与导出验收 |
| `scripts/train_m2.py` | M2 训练主入口：PPO + 反向课程 + 分布式远端 worker Hub（详见 `docs/observations.md` §9） |
| `scripts/eval_m2.py` | M2 闭环评估与导出验收（真 TASSupport 回放校验） |

## 3. 本地环境与游戏拷贝

```bash
uv sync
uv run pytest
```

游戏拷贝默认放在 `runtime/` 下（可用环境变量 `BALLRAIN_RUNTIME` 修改）：
- `runtime/ref`：只装真 TASSupport，作为保真参照；
- `runtime/train-00`：只装 `BallrainIO`。

编译 mod：`BallrainIO/build-local.bat` 生成 `BallrainIO/build/BallrainIO.bmodp`，复制到 `runtime/train-00/ModLoader/Mods`，然后执行：

```bash
uv run python scripts/make_copies.py            # 创建并校验 train-01..07（physics_RT 哈希、二进制 sha256）
uv run python scripts/make_copies.py --sync-mod # 把新编译的 mod 装进全部拷贝
```

## 4. 游戏窗口（默认隐藏）与抢焦点处理

`instances.launch_direct` 使用 `STARTUPINFO(dwFlags=STARTF_USESHOWWINDOW, wShowWindow=SW_HIDE)` 启动 `Player.exe`，窗口模式下无可见窗口与任务栏图标，不修改 mod 本身（`ref` 同样适用）。

- **调试显示窗口**：设置 `BALLRAIN_VISIBLE=1`，或调用 `launch_direct(..., visible=True)`。
- **关闭启动画面（splash）**：`Player.exe` 会在主窗口前短暂弹出 `Bin/splash.bmp`（约 0.4 s）。运行：
  ```bash
  uv run python scripts/make_copies.py -n 16 --splash off --also ref
  ```
  可将 `Bin/splash.bmp` 改名为 `splash.bmp.off`（`--splash on` 还原），启动快约 0.5–0.8 s 且对轨迹保真零影响。
- **交还前台焦点（BallrainIO ≥ 0.3.2）**：隐藏窗口启动时 `Player.exe` 会调用 `SetFocus`，`BallrainIO` 在 `OnLoad` 与每 0.1 s 检查前台窗口是否属于本进程且不可见，若是则自动交还给 z 序最前的用户窗口，将前台占用率由 ~71% 压低至 ~7–9%。若需保留焦点，设 `BALLRAIN_FOCUS=1` 或 `launch_direct(..., keep_focus=True)`。
- **排查弹窗**：错误对话框同样会被隐藏并导致超时，遇到挂起可用 `BALLRAIN_VISIBLE=1` 重跑查看。

## 5. 游戏声音（默认静音）

`instances.launch_direct` 启动后通过 `ballrain/audio.py`（Windows Core Audio `IAudioSessionManager2` / `ISimpleAudioVolume`）按 PID 自动静音自己启动的 `Player.exe`，不影响系统其他程序与物理轨迹。

- **开启声音**：设置 `BALLRAIN_AUDIO=1` 或 `launch_direct(..., audio_on=True)`（由于 Windows 会按路径记住静音状态，开启时会主动取消静音）。
- **数据库音量工具**：`instances.tdb_volume` / `set_tdb_volume` 与 `scripts/make_copies.py --volume V` 保留作工具用途（注意 `DB_Options.Volume` 在原版引擎回放中不生效）。

## 6. Python 环境调用示例与 M0 门禁

```python
from ballrain.env import BallanceEnv, EnvConfig
from ballrain.vecenv import make_vec_env

env = BallanceEnv(EnvConfig(level=1, mode="sr", action_repeat=4))   # 单实例，runtime/train-00
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(1)               # 1 = 上

venv = make_vec_env(EnvConfig(level=1, mode="hs"), n=8)              # train-00..07，每拷贝一子进程

# 从 TAS 轨迹的第 k 帧起步，k 由反向课程抽取
cfg = EnvConfig(level=1, mode="sr", action_repeat=4, start_record="SR01_1_14_457_264", curriculum={},
                max_episode_frames=6000)
venv = make_vec_env(cfg, n=8)
```

- 每条命一个 RL 回合，`BallOff` 结束回合；进程结束时在 `runtime/episodes/<copy>/<run_id>/` 写出 `<run_id>.tas` 与 `<run_id>.json`。
- 离线开发与无游戏单测：`BallanceEnv(cfg, launcher=ballrain.fakegame.FakeLauncher())`。
- M0 保真门禁：`uv run python scripts/m0_gates.py --gates G0`（参考 TASSupport 回放 3 次，与多数结果逐字节一致即通过）。

## 7. 训练进度网页

```bash
uv run python tools/dashboard/server.py --host 0.0.0.0 --port 8088
```

详细配置、刷新周期与公开范围见 `tools/dashboard/README.md`。
