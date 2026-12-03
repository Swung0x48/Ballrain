---
name: highlight-video
description: 出现新的最高 HS 时，在原版游戏里重放那一局，录成 1080p 视频（游戏画面 4:3 加右侧模型面板），发布到看板的“精彩回放”。主线出新纪录、或者要重录视频时读。
---

# 精彩回放

## 格式

- 输出 1920×1080：左边游戏画面 1440×1080（4:3），右边 480 宽的一列面板（`tools/dashboard/overlay.py`）。
  面板显示模型的全部输入（按键、策略、地形、路线图、运动、接触、奖励、观测条带），不加底部小字或说明文字。
- 另出一个只有游戏画面的普通版。两个文件都要小于 64 MB，码率按时长算（`ballrain.capture.maxrate_for`）。
- 录到结算界面显示出最终分数为止：通关后再录 15 + 0.5 × 剩余生命 + 4 秒。要在出现带玩家名的 “New highscore entry” 界面之前停。

## 录像副本

- 专用的原版副本 `runtime/video-00`，2002 物理。装录制版 BallrainIO：`BallrainIO/build-capture.bat`，产出在 `runtime/mod-builds/` 下。
  这一版每帧都渲染，只写出到点的帧；否则分数球的彗尾会变稀。
- `Bin/Player.ini`：`Width=1440`、`Height=1080`、`UnlockHighResolution=1`。旧的 1024×768 采集会用 lanczos 放大。
- 游戏窗口隐藏、静音、低优先级，不抢前台。

## 流程

1. 取局：从训练机镜像的 `episodes*.csv` / `runs*.csv` 找到新纪录那一局（HS = points_end + 200·lives_end + 100 + 2·r_pickup_followers_finish），
   再把它的目录（`.tas`、`.json`）从跑它的机器拷回来。
2. 取那一局之前最近的检查点，冻结到 `runtime/frozen-ckpts/`。
3. 用这个检查点给这一局建观测（obs.npz），面板上的数值靠它重算。
4. 后台录制：用这一局自己的 `.tas` 在 `video-00` 里重放，并逐项核对：
   - 发出的帧和 `.tas` 逐字节相同；
   - 在同一帧 LevelFinish；
   - 没有死亡；
   - SR 精确到毫秒相同。
   零售版的球-球接触顺序每个进程不同，对不上就换一个进程重试，上限 10 次。
5. 发布：把两个视频以带版本号的新文件名（`highlight-<v>.mp4`、`highlight-overlay-<v>.mp4`）放进 `runtime/dashboard/media/`，
   然后一次性替换 `highlight.json`（字段：v、video、overlay、files、hs、sr_ms、update、episode_at、recorded_at）。
   上一套保留，给正在播放的观众；更早的删掉。
6. 动态起步榜单上 AI 那一行（`runtime/play/board_refs.json`）也一起更新。
7. 在看板写一条进展（dashboard）。

自动版：`tools/dashboard/highlight.py --every 3600` 每小时挑一局无死亡通关的回合来录；`--once --force` 立即录一次；
`gate` 子命令比对录制版 mod 与普通版的轨迹。细节见 `tools/dashboard/README.md` 的“精彩回放”一节。

## 注意

- 不要对接近 TAS 的局反复核对；定位问题用俯视图和轨迹，不要靠看视频。
- 视频采集是可再生成的中间文件，发布后可以清掉；检查点不要删。
