# skills/

这里是运维用的说明，每个子系统一份 `SKILL.md`。人和 agent 都可以读，格式是带 `name` / `description` 头的 Markdown。
仓库约定和整体结构见根目录的 `AGENTS.md`。

| skill | 管什么 |
|---|---|
| [machine-setup](machine-setup/SKILL.md) | 每类机器要装什么、怎么配置：Windows 主机、Mac 学习器、Windows runner、Linux / WSL |
| [training-start](training-start/SKILL.md) | 主线训练的启动、重启、停止和回滚 |
| [runner-join](runner-join/SKILL.md) | 给学习器加一台 runner，以及停掉一台 |
| [training-monitor](training-monitor/SKILL.md) | 看学习器和 runner 的状态，读 train.log / episodes.csv / heartbeat |
| [specialist-merge](specialist-merge/SKILL.md) | 专项训练，以及怎么把专项合进主模型（老师窗口、示范行、锚定、蒸馏） |
| [dashboard](dashboard/SKILL.md) | 训练进度网页（:8088）和“最新进展”报告 |
| [highlight-video](highlight-video/SKILL.md) | 新纪录的精彩回放视频（1080p，带面板） |
| [tensorboard](tensorboard/SKILL.md) | 本机 TensorBoard 和公开的脱敏镜像（:6007） |
| [rollingstart](rollingstart/SKILL.md) | 动态起步试玩服务（:8097）、keeper、scorer、试玩包 |
| [cloudflare-tunnel](cloudflare-tunnel/SKILL.md) | 公网隧道和看门狗 |
| [live-stream](live-stream/SKILL.md) | 跨机 24×7 直播：权重同步、推理队列、直播舞台 |

route-scout（离线路线搜索）的说明在 `.claude/skills/route-scout/`。

文中的 `<learner-host>`、`<user>@<host>` 这类尖括号是占位符。真实地址、用户名、密钥只写在本机 `runtime/notes/`（不进 git）。
