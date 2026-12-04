---
name: rollingstart
description: 动态起步（RollingStart）试玩服务：服务端（ballrain.play.server，:8097）、交接前缀库存（keeper.py）、榜单计分（scorer.py）、任务表 tasks.json、主模型指针、试玩包打包和发布。要启动或重启服务、换模型或交接点、发新版客户端时读。
---

# 动态起步服务

玩家从模型（或 TAS）开到的状态接手，玩完一局后逐帧记录并上传，作为示范数据和榜单成绩。完整设计、接口和数据格式见 `docs/play-service.md`。

## 三个常驻进程（都在主机上，工作目录是仓库根）

```powershell
$py = '.venv\Scripts\python.exe'
Start-Process -WindowStyle Hidden -PassThru $py -ArgumentList '-u','-m','ballrain.play.server','serve','--config','runtime\play\config.toml' `
  -RedirectStandardOutput runtime\play\server.out -RedirectStandardError runtime\play\server.err
Start-Process -WindowStyle Hidden -PassThru $py -ArgumentList '-u','tools\play\keeper.py','--every','60' `
  -RedirectStandardOutput runtime\play\keeper.out -RedirectStandardError runtime\play\keeper.err
Start-Process -WindowStyle Hidden -PassThru $py -ArgumentList '-u','tools\play\scorer.py','--every','60' `
  -RedirectStandardOutput runtime\play\scorer.out -RedirectStandardError runtime\play\scorer.err
```

把三个 PID 写进 `runtime/play/pids.txt`，以后只按这些 PID 停。

| 进程 | 作用 |
|---|---|
| `ballrain.play.server serve` | 127.0.0.1:8097。页面 `/rollingstart`，接口 `/v1/rollingstart/*`，登录 `/v1/oauth*`，另有旧的 `/v1/game/*` 和 `/leaderboard*`。请求进来时不生成任何东西，只从库存里取 |
| `tools/play/keeper.py` | 每分钟一轮：给每个带 `generate` 的任务补足当前检查点的交接前缀，退役用旧的。一次只跑一个无头引擎（标签 hlw-64..68），低优先级 |
| `tools/play/scorer.py` | 在原版副本里重放上传的记录，核对位置，读官方 HS，写榜单数据 `runtime/play/board/`。用专用副本（例如 `runtime/play-score-00`），这个副本不要放进别的副本列表 |

## 配置（`runtime/play/`，不进 git）

- `config.toml`：`public_base_url`、`port`、论坛应用配置（id 和密钥在 `[forum]` 里，不打印）、`redirect_uri`。
  论坛应用登记的回调地址是 `https://<公网域名>/v1/oauth`。
- `tasks.json`：任务表，改了立即生效。每个任务必须写 `goal`（`HS` 或 `SR`）。模型任务的 `generate` 里写：
  - `ckpt`：一般是 `@runtime/play/main_ckpt.txt`；
  - `handover_s`、`policy_from`、`label`、`fresh`、`max_served`、`max_lives`。
  - 顶层的 `view_lives`（可选）：起步视角前缀的总开关，`{"dir": "lives_view", "views": ["L", "R", "B"], "fresh": 4,
    "max_served": 3, "max_lives": 12}`。有它，服务端按玩家选的视角发 `lives_view/<视角>/<任务>/` 里的前缀，keeper 给每个任务每种视角补库存；
    删掉这一项就只发普通前缀（不用重启）。说明见 `docs/play-service.md` 的“起步视角”。
- `main_ckpt.txt`：主模型指针，第一行是冻结检查点的路径（`runtime/frozen-ckpts/<run>-ckpt_<u>.pt`）。主线出了新检查点后，
  先把检查点从训练机拷到 `runtime/frozen-ckpts/`，再改写这个文件。拷贝可以用后台循环每 250 次更新做一次；
  循环停了，指针就停在最后一个检查点。
- `board_refs.json`：榜单上的参照行（TAS、AI 的最好成绩）。AI 出新纪录时同步更新（highlight-video）。
- 玩家数据：`state.sqlite3`（账号、令牌、发放计数）、`records/`、`records.jsonl`。都是私有数据，不公开、不提交。

## 客户端发版

1. 改 `tools/play/client/` 和 BallrainIO。客户端版本号在客户端代码里。
2. 本机端到端测试：`uv run python tools/play/e2e_local.py`。它会起一个假论坛和 8197 端口上的本机服务（隧道不转发这个端口），
   在干净文件夹里装包跑一遍。
3. 打包并发布：`uv run python tools/play/build_package.py --publish`。会生成 zip 和 7z，放进 `runtime/play/downloads/`。
   说明页和更新提示都从这个目录读最新版本，页面里不写死版本号。
4. 说明页：默认是 `tools/play/guide_zh.html`；如果存在 `runtime/play/guide.html`，就用它，改了立即生效。

## 检查

- 本机：`http://127.0.0.1:8097/rollingstart`、`/v1/rollingstart/buffer`（每个类别的库存）。
- 公网：`https://<公网域名>/rollingstart`。
- 日志：`runtime/play/keeper.log`、server、scorer 的 `.out` / `.err` 文件。
- 记录分析：`tools/play/replay_records.py` 在原版里重放记录；`tools/play/segment_table.py` 按参考线给出分段时间，输出只带论坛 ID。

## 规则

- 公开页面和接口里只出现论坛 ID，不出现本机路径、Windows 用户名或令牌。
- 主线还在训练时，keeper 只能用一个引擎，而且要低优先级。
