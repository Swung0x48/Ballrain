---
name: dashboard
description: 训练进度网页（tools/dashboard/server.py，:8088）的启动、重启和公开安全规则，以及怎么写“最新进展”报告（report.py）。要启动或重启看板、发进展、改看板时读。
---

# 训练进度网页

## 启动

```powershell
Start-Process -WindowStyle Hidden -PassThru uv -ArgumentList 'run','python','tools/dashboard/server.py','--host','127.0.0.1','--port','8088',
  '--tensorboard-url','https://<公网域名>/tensorboard/','--train-machine','"Mac mini (M6)"','--eval-machine','"Windows PC (i7-14700KF)"',
  '--source-labels','"learner=Mac mini,retail=14700KF,runner1=14700KF,runner2=H 255"' `
  -RedirectStandardOutput runtime\dashboard.out -RedirectStandardError runtime\dashboard.err
```

- 走公网隧道时只监听 `127.0.0.1`（cloudflare-tunnel）。
- 机器名一律写通用型号。PowerShell 5.1 里用 `Start-Process` 传全角字符会出乱码，所以用 ASCII。
- 重启：只停**自己记录的** server PID 和它的 `--generator` 子进程，再按上面重新启动。
- 预览：仓库的 `.claude/launch.json` 里有一个 `dashboard` 配置。
- 选项、刷新周期和数据流程见 `tools/dashboard/README.md`。

## 数据从哪来

- 生成子进程（`--generator`）每 10 分钟读一次 `runtime/m2-train*/<run>/` 的训练输出，写成 `runtime/dashboard/*.json.gz`。服务进程只读这些结果。
- Mac 上的 run 要靠 PC 上的 `pull_run.sh` / `pull_traced.sh` 镜像到 `runtime/m2-train-mac/`（machine-setup）。
- 游戏贴图在启动时从本机游戏副本复制到 `runtime/dashboard/assets/`，不进 git。
- 媒体：`runtime/dashboard/media/highlight.json` 加上带版本号的 mp4。每个文件不超过 64 MB（`MEDIA_MAX`，不要调大）。

## 最新进展

```powershell
uv run python tools/dashboard/report.py add --title "标题" --item "要点 1" --item "要点 2" --next "下一步"
uv run python tools/dashboard/report.py list
```

- 有进展或有问题时及时写一条，此外每 3 小时写一份汇总。
- 页面是公开的，面向玩家。写入前 report.py 会过滤，遇到不能公开的内容会拒绝写入。自己写的时候就避开这些：
  - 路径、主机名、IP、用户名、进程号、实例名；
  - 运维琐事，例如窗口、重启、worker 数量；
  - 人类录像数据，以及玩家名；
  - “用户要求……”之类的措辞。
- 用词按 `docs/terminology.md`（盘点、小节、飞船、重生、死亡、变球器……）。时间注明 UTC 偏移。
- 公开接口：`/api/status` 可以看当前的高分条目。

## 改看板代码

- 服务端只响应固定的几个地址：文件名走白名单，不列目录，没有任意文件读取。新增接口时也要保持这一点。
- 画俯视图时 x 向右、z 向上，不要把 z 轴反过来。
- 改完重启看板，在浏览器里核对一次。
