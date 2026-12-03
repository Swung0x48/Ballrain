---
name: tensorboard
description: 本机 TensorBoard（看全部 run）和公开的脱敏 TensorBoard 镜像（只有标量、run 改成中性名字，:6007，经隧道 /tensorboard）的启动和重启。要看训练曲线、或者公开 TensorBoard 挂了时读。
---

# TensorBoard

## 本机（不公开）

```powershell
uv run tensorboard --logdir runtime/m2-train --port 6006 --reload_interval 15 --host 127.0.0.1
```

Mac 上的 run 经 `pull_run.sh` 镜像进来，在 `runtime/m2-train/<run>-mac` 有一个指过去的链接。这个实例**不要**接到公网：
事件文件里带主机名、配置和文本摘要。

## 公开镜像

两个进程：

```powershell
# 1. 镜像：只复制标量，run 改成中性名字（r10、r10-eval-…），事件文件名去掉主机名；每 300 秒一次
Start-Process -WindowStyle Hidden -PassThru uv -ArgumentList 'run','python','tools/tb_public_mirror.py','--src','runtime/tb-src-r10','--dst','runtime/tb-public-r10','--every','300' `
  -RedirectStandardOutput runtime\tb-mirror.out -RedirectStandardError runtime\tb-mirror.err
# 2. TensorBoard 只读镜像目录，挂在 /tensorboard 路径下（隧道按这个路径转发）
Start-Process -WindowStyle Hidden -PassThru uv -ArgumentList 'run','tensorboard','--logdir','runtime/tb-public-r10','--host','127.0.0.1','--port','6007','--reload_interval','120','--path_prefix','/tensorboard' `
  -RedirectStandardOutput runtime\tb-public.out -RedirectStandardError runtime\tb-public.err
```

- `--src` 只放当前 run：建一个只含当前 run 的目录，里面用 junction 指向 `runtime/m2-train-mac/<run>`。
  如果对整个 `runtime/m2-train` 做镜像，每一轮都要把所有旧 run 重读一遍，永远跑不完。
- `tb_public_mirror.py` 的 `run_label` 只发布 `rN`、`rN-mac`、`rN-sim2real` 这几类；smoke、probe 和临时 run 不发布。
- 看板的 `--tensorboard-url` 指向 `https://<公网域名>/tensorboard/`。
- 换主线 run 时：把 `--src` 的 junction 指向新 run，然后重启这两个进程（只停自己记录的 PID）。
- 检查：`http://127.0.0.1:6007/tensorboard/` 能打开，公网的 `/tensorboard/` 也能打开（cloudflare-tunnel）。
