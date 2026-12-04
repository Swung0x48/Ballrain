# 试玩服务和试玩包（专家玩家的交接示范）

专家玩家从模型（或 TAS）开到的状态接手，按正常速度玩一段（玩家端 `--speed 0.25` 是调试用的慢动作）；每局逐帧记录（和训练数据一样的字段）并自动上传，作为示范数据。
本机工具 `runtime/m2-train/s4u-work/handover_play/play_s4.py` 的便携版：玩家电脑上不跑模型、不跑无头引擎，交接前缀由服务端下发。

## 组成

| 部分 | 位置 | 说明 |
|---|---|---|
| 服务端 | `ballrain/play/server.py` | `python -m ballrain.play.server serve`，本机 127.0.0.1:8097，隧道转发 `/rollingstart*`、`/v1/rollingstart/*`、`/v1/oauth*`，还有旧的 `/v1/game/*`、`/leaderboard*` |
| 交接前缀 | `tools/play/make_lives.py` | 冻结检查点在无头引擎（contact-pressure，球序 retail）里从 TAS 第 968 帧开到 s ≥ S，存每条命的按键；或者 TAS 前 K 帧 |
| 滚动更新 | `tools/play/keeper.py` | 常驻：每个任务保持若干条当前检查点、没发出去过的交接，用旧了的和旧检查点的退役（见下） |
| 玩家端 | `tools/play/client/ballrain_play.py` | 登录、复制游戏、菜单、回放 + 核对交接点、键盘接管、记录、上传 |
| 打包 | `tools/play/build_package.py` | 自带 Python 运行时的文件夹 + zip（`runtime/play/dist/`） |
| 端到端测试 | `tools/play/e2e_local.py` | 假论坛 + 本机服务端（8197 端口，隧道不转发）+ 干净文件夹里的包，环境变量清空 |

## 地址（玩法名「动态起步」：页面在 `/rollingstart`，接口在 `/v1/rollingstart`，登录在 `/v1/oauth`）

页面和接口分开（用户 2026-11-30 定）：接口按 RESTful 资源命名，不带 `.json` 后缀；下载的文件（`.tas`、`.zip`、`.7z`）保留后缀。

页面（公开，同一个 `index.html`，脚本按路径画）：

- `/rollingstart`：每个类别的榜单（HS01 ……）和残局缓冲条；`/rollingstart/recent`：最近的记录；
  `/rollingstart/players/<论坛 ID>`：一个玩家的全部记录；`/rollingstart/rounds/<id>`：一局（俯视图 + 2D 回放、速度、按键、分段）。
- `/rollingstart/guide`：完整使用说明（含下载区）。默认 `tools/play/guide_zh.html`，有 `runtime/play/guide.html` 时用后者（改了立即生效）。
- `/rollingstart/static/{app.js,style.css}`：页面用 `?v=<内容哈希>` 引用（Cloudflare 会把缓存改成一天）。

玩家端接口（令牌）：

- 登录：`GET/POST /v1/oauth/login`（登录页；`POST` 是 login_start / login_poll，0.1.x 客户端发到 `/v1/game/login`，同样有效），
  `GET /v1/oauth` 是论坛 OAuth 的回调地址。和算力池网关同一套论坛 OAuth 登录代码（`PoolApp.PATH` / `CALLBACK_PATH`），
  但账号和令牌存在 `runtime/play/state.sqlite3`，和算力池令牌互不影响。
  论坛应用只需登记一个回调地址：`https://ballrain.swung0x48.com/v1/oauth`（用户 2026-11-30 定的统一地址）。
  算力池网关以后重开时，它的登录也要改到这个地址（现在它还用 `/pool/oauth/callback`，网关没在运行）。
- `GET /v1/rollingstart/categories`：玩家看到的只有类别：目标 + 关卡，HS01、SR01、HS02……（id 就是名字），附现成交接数；
  具体从哪个交接点开始（`tasks.json` 的任务）不列出，每次 completions 由服务端按 `weight`（默认 1）随机抽一个。
  附 `guide_url`、`notice`（`tasks.json` 的 `notice` 加上按 User-Agent 判断的新版本提醒）、`latest_version`。
- `POST /v1/rollingstart/completions`：`{"protocol": 1, "type": "completion_request", "task": 类别}` → 一个交接：
  前缀帧（zlib + base64）、sha256、交接点球位置 `expect_pos`、容差、回放次数、速度、倒数。前缀是哪一种（模型的命 / TAS）由服务端决定，
  请求进来时不生成任何东西：从抽到的任务现成的命里取被发出次数最少、检查点最新的一条（`life_served` 表计数）。
- `POST /v1/rollingstart/records`（`X-Completion-Id`）：一局的 zip（`round.npz`、`round.json`、`round.tas`），存到
  `runtime/play/records/<论坛 ID>/`，`runtime/play/records.jsonl` 记一行。服务端不解压。
- `GET /v1/rollingstart/me`、`PATCH /v1/rollingstart/me` `{"leaderboard": true | false}`：上不上排行榜（默认上）。

公开接口：

- `GET /v1/rollingstart/buffer`：残局缓冲（每个类别现成数 / 目标、百分比、生成速度）；`/leaderboard`：每个类别的榜单；
  `/players`；`/rounds`（`?player=<论坛 ID>`）；`/rounds/<id>`：一局的全部数据；`/rounds/<id>.tas`：这一局的 TAS 文件；
  `/levels/1/geometry`：俯视图用的第 1 关几何。数据由 `tools/play/scorer.py` 写在 `runtime/play/board/`，只有索引里列着的局才能取。
- `GET /v1/rollingstart/downloads/<BallrainPlay-x.y.z-windows-x64.zip|.7z>`：`runtime/play/downloads/` 里的试玩包；说明页的“下载”一节列出每种格式最新的一个（版本、大小、sha256）。`build_package.py --publish` 打 zip 和 7z（7z 的文件名一律 UTF-8，避免乱码）并放进去。

旧地址（0.1.x 客户端和旧链接）：`/leaderboard*` → 301 `/rollingstart`（`#r=` / `#p=` / `#recent` 由页面脚本换成新路径），
`/v1/game/guide` → `/rollingstart/guide`，`/v1/game/download/X` → `/v1/rollingstart/downloads/X`，`/v1/game` → `/rollingstart`；
`/v1/game/{tasks,stretches,completions,records,me}` 照旧可用，等 0.1.13 及更早的客户端没人用了再删。

## 服务端数据（`runtime/play/`，不进 git：前缀都以 HS01_4740 TAS 的帧开头）

- `config.toml`：`[play] public_base_url / port / forum_config（论坛应用的 id 和密钥从这个文件的 [forum] 读）/ redirect_uri`。
- `tasks.json`：任务表，改了立即生效（按修改时间重读）。每个任务必须写 `goal`：`HS`（高分）或 `SR`（竞速），列表里显示成「【HS】名称」，交接和上传记录里也带着它；没写的任务服务端拒绝而不是猜。`lives/<任务>/index.json` + `<sha256>.bin`：每条命。
- 模型任务带 `generate`：`ckpt`（文件、通配（取修改时间最新的），或 `@runtime/play/main_ckpt.txt`：指针文件，第一行是当前主线的冻结检查点，主线每次重启时由主线会话改写；现在所有任务都用它）、`handover_s`、
  `policy_from`、`label`（无头标签 hlw-64..68）、`fresh`（保持多少条当前检查点、还没发出去的命，默认 10）、`max_served`（发出这么多次后退役，
  默认 3）、`max_lives`（索引上限，默认 60）。`keeper.py` 每分钟一轮、一次只跑一个引擎、各任务轮流每轮最多生成 3 条；
  退役的条目立即离开 index.json，文件 10 分钟后才移到 `retired/`（正在读旧索引的请求还能读到文件）；任务至少留一条。
- 换模型、换交接点、加任务：改 `tasks.json`（keeper 自己生成），玩家端不用更新。

## 玩家端

- 工作目录 `BALLRAIN_WORK_DIR`（默认 `%USERPROFILE%\.ballrain`）下的 `play/`：`game/`（玩家自己的 Ballance 复制一份，再放上
  BML+ 0.3.12、BallancePlayer、BallrainIO）、`token`、`cache/`、`runs/`、`outbox/`（没传上的 zip，下次启动补传）、`logs/`。
- 复制游戏时检查 `physics_RT.dll` 是 2002 原版（sha256 e72e4afc…），不是就拒绝；其他文件和参照不同只提醒，并记进每局的 json。
- 不复制玩家的 `ModLoader/`（别的 mod、TASSupport、TAS 记录），也不复制 BMMO 留下的 protobuf / abseil / OpenSSL / GNS DLL。
- 回放前缀后比较球位置和 `expect_pos`，不同就换新进程重放（零售版的球-球接触顺序按进程不同），最多 `replay_tries` 次。
- 记录里只有相对路径，不含本机路径和 Windows 用户名。
- **起步视角**：玩家用 F6 / F7 给每个交接点分段选“左转 90° / 不转 / 右转 90° / 掉头 180°”（存在 `config.json` 的 `views`，
  `--view L|R|B` 只管这一次运行）。有两种来源，优先用第一种：
  - **生成时就转好的前缀**（0.1.25，`ballrain/play/views.py`，`make_lives.py --view`）。第 1 关开头（零售版，HS01 前缀逐帧回放）：
    关卡开始在第 103 帧，相机导航在第 142 帧生效，球在第 934 帧出现、第 936 帧可控。中间这 794 帧里 `Shift + 左 / 右` 照常转视角，
    没有球，所以不花任何代价。现有的每条前缀都在第 141 帧按了一次 `Shift + 左`（`Cam_OrientRef` 在第 208 帧从 90° 到 180°），
    这就是“AI 的视角”；147 条前缀的前 936 帧完全相同。视角前缀改的是这一次按键：右转 = 不按，掉头 = 改按 `Shift + 右`，
    左转 = 71 帧后再按一次；记录自己的那几十帧方向键跟着换，之后策略从接管的第一帧起就在这个视角下出键
    （动作是世界方向，环境每步按 `Cam_OrientRef` 换成方向键；观测里写的仍是训练时的相机）。这样的前缀是一条独立的记录，
    客户端一个键也不改，计分器照原样核对哈希。实测（房间交接点，三种视角各 2 条，无头引擎生成）：每条都一次跑到交接点，
    零售版回放到交接点的偏差是 0，`Cam_OrientRef` 分别是 −90°、+90°、0°；本地工具入口 3 局掉头的回合，`.tas` 在无头引擎和零售版
    里逐帧重放一致。交接后的按键（掉头的一条前缀，按键由测试注入，与不按键的一组相减）：上从第 k 帧按住，第 k+1 帧的物理步就推
    +z 0.2263（AI 的视角下是 −z），右推 +x，不少一步；真实键盘 1 局（上提前按住）录到的上也从第 k 帧开始。前缀里没有工具的按键，
    所以也没有交接帧上 `Shift` 的问题。索引项里的 `ref_quarter` 是生成时交接帧的相机朝向，客户端在回合里核对（`start_view.done`）。
    不能拿现有前缀改开头再换键来得到同样的效果：换键后的推力取自转过去的相机矩阵，13 种按法里没有一种和 AI 视角的矩阵互为镜像
    （最接近的在一个分量上差 8.7e-8），房间的一条前缀这样重放，第 3000 帧偏 1e-4，到交接点偏 80（另一种按法球掉了）。
    视角前缀放在 `runtime/play/lives_view/<视角>/<交接点>/`，索引项带 `"view"`；本地慢放版加 `--view-prefix` 时按选的视角取用。
    公开服务（0.1.27）：`tasks.json` 顶层的 `"view_lives": {"dir": "lives_view", "views": ["L", "R", "B"], "fresh": 4,
    "max_served": 3, "max_lives": 12}` 是总开关，改文件即生效，删掉就回到只发普通前缀。客户端领取交接时带上玩家选的视角
    （`"view"`：这一次运行的 `--view`；否则 `"views": {交接点: 视角}`，即存下的选择），服务端抽到交接点后，那个视角有库存就发视角前缀，
    回答里带 `view` 和 `ref_quarter`，客户端原样回放；没有库存、视角没开、请求里没有视角（旧客户端）都发普通前缀，客户端照下面的做法自己按。
    发放次数记在 `life_served` 的 `view/<视角>/<交接点>` 下。`keeper.py` 在普通库存不缺的那一轮里，按同样的规则给每个任务的每种视角补库存、
    退役用过的，每补一批就回头看普通库存；页面上的缓冲条只算普通库存。计分器不用改（前缀哈希原样核对）。
    没有视角前缀时用下面的做法。
  - **客户端自己按**（`StartTurn`；0.1.24 左转 / 右转，0.1.26 掉头）。掉头是左转的那一次按键，加上第一次转完的那一帧
    （按键后第 67 帧：交接帧或它的下一帧）再按一次 `Shift + 左`，现有前缀都能用，交接状态仍与不转逐位相同。交接后的帧本来由游戏自己读键盘，
    所以选了掉头时把这一点推迟 2 帧（`LIVE_DELAY`，`BALLRAIN_BANNER_FRAME = k + 2`，模组不用改）：第 k、k+1 帧由客户端送，其中一帧是第二次按键，
    玩家的键盘从第 k+2 帧开始。实测（零售版，房间 2 条、U 形弯、螺旋、小节2 房间 2 条，方塔，共 7 局，隐藏窗口）：交接偏差 0，`Cam_OrientRef` 在第 k+1 帧
    到 −90°、第 k+68 帧到 0°；4 局的 `.tas` 在无头引擎和零售版里逐帧重放一致（含第二次转完之后）。交接后的按键（房间一条，第 k+2 帧起注入，
    与不按键的一组相减）：上在第 k+3 到 k+67 帧的物理步推 −x（只转了 90° 的方向），第 k+68 帧不走物理步、不丢步，第 k+69 帧起推 +z；右先推 +z，
    之后推 +x。计分器把第二次按键认成掉头（`second_press`）。两次按键都放在交接前做不到逐位一致，见下面“两次按键为什么不能都放在交接前”一条。
    左转 / 右转：工具在自己逐帧送的最后一段前缀里，把某一帧的按键改成 `Shift + 左（或右）`，对侧的方向键在这一帧松开，
  其它帧不动。这是一次普通的按键，记在 `.tas` 里，原版游戏 + TASSupport 照样逐帧复现；BallrainIO 不用改。
  依据是在零售版上的实测（房间交接点的一条前缀，逐位比较球的位置和速度）：
  - 物理每 2 帧走一步（观测 `TIME.last_psi` 变化的帧；420 帧里 210 步，严格隔帧，球的位置和速度只在这些帧变）。
    方向键的推力只在走物理步时起作用：每步每个按着的键给球的速度，球在空中时是 0.226，在地面上滚动时是 0.162（正好 5/7，木球）。`Shift + 方向键` 按在**不走物理步**的那一帧，
    球直到转视角结束都逐位不变，前缀正按着左 / 右也一样（4 组，包括加按对侧方向键）；按键本身没有丢，视角从下一帧开始转。
    按在走物理步的那一帧，那一步所有方向键都不推球（2 组：只按着上的少了上的推力，按着上 + 右的两个都少了），球从这一步起就不同。
    不带 `Shift` 的单键也一样（4 组）：左只在不走步的帧点 1 帧、上在不走步的帧松 1 帧，球逐位不变；换到走步的帧，分别多推 / 少推一步（球在空中，±0.226）。
    也就是说，一个物理步的推力由走步那一帧按着的键决定；帧内先处理按键再走物理步（改走步帧的键，当帧的那一步就变）。
    其它帧长（交接后改喂 240 帧空键，各 1 组）：物理时钟每帧前进“平滑帧长 × 2”，每满 1/66 秒走一步，所以始终约 132 步/秒；
    300 帧/秒时每帧 0 或 1 步（多数隔一帧，偶尔隔两帧），240 时偶尔连续两帧都走步，60 时每帧 2 步、每 5 帧有一帧 3 步，
    帧长在 2–14 毫秒间随机时多数每帧 1 步。一帧里的几步用同一份按键：60 帧/秒下左只按 1 帧，落在 2 步的帧上球得到 0.33，
    落在 3 步的帧上得到 0.48；连按 5 帧（2+2+2+2+3 = 11 步）得到 1.75（球在地面，每步 0.162，略有衰减）。
  - 按下后第 67 帧里 `Cam_OrientRef`（方向键推球的方向）跳到新朝向，那一个物理步没有按键推力（球在空中时每个按着的键少 0.226 的速度）。
    所以在交接前转完、再把后面的 AI 方向键旋转 90° 的做法做不到一致：1.1 秒后球偏了 0.25。
  - 转视角本身（各 1 组，按键在第 p 帧）：`Cam_Orient`（画面）在第 p 到 p+66 帧匀速转过 90°，只影响显示；这 67 帧里按着的键和新按下的键
    都按原方向推。`Shift` 按着的每一帧，所有方向键都不推球（按住 15 帧，其间 7 个物理步都没有上的推力，单按 `Shift` 也一样），松开后的那一帧恢复。
    第 p+67 帧推力被撤掉、下一帧按新方向重建：这一帧有物理步就少推一步，没有就不丢（按键在走步的帧上时，转完的那一帧不走步，实测没有丢）。
    动画期间再按 `Shift + 方向键` 不叠加：目标是转之前的朝向 ±90°，以最后一次按键为准，并从那次按键起重新数 67 帧
    （同方向在第 30 帧再按：仍转 90°，共 97 帧；反方向在第 60 帧再按：改成反方向 90°）。
  - 非 90° 的视角（零售版复现，6 组）：脚本里动画每帧把 `Cam_Orient` 摆成 `Cam_OrientRef` + 进度 × 90°（250 ms，按时间），转完后**晚一帧**才执行
    `Cam_OrientRef := Cam_Orient`；每次重新按下 `Shift` 左右键立刻重新生效，再按左 / 右就从进度 0 重启动画（BallanceMMO 会话的 Gameplay_Ingame 导出：
    Bezier Progression → Interpolator → Set Euler Orientation，结束的那条链接 delay 1）。第二次按键正好落在第 p+66 帧（动画发出“转完”的那一帧）时，
    视角先被拉回起点并走一帧，下一帧这个值被抄进 `Cam_OrientRef`：刚转完的 90° 没记上，反而多了一帧的角度，90° × 帧长 / 250 ms
    （264 fps 实测 ±1.3636°，方向随第二次按的键；连中两次 2.7273°）。按在第 p+65、p+67、p+68 帧都还在四分之一圈上；`Shift` 一直按着时
    动画期间的左右键不生效，也转不出来。之后正常转视角都带着这个偏差。
  - 因此按键放在第 k−67 帧或第 k−66 帧（k 是交接帧，取不走物理步的那一帧）：视角在倒数的最后 0.25 秒转过去，
    球到交接点时和不转逐位相同（`expect_pos` 的比较不变），方向键从玩家的第 1 或第 2 帧起按新视角算。
  - 交接帧上的按键（零售版，房间交接点的一条前缀，交接后的按键由测试注入，各 1 组）：现有前缀的交接帧号都是偶数（11 个点位 147 条），
    实跑的 8 条（房间 7 条、U 形弯 1 条）物理步都在奇数帧，按键都落在第 k−66 帧；k−67 的分支只有单元测试。于是第 k 帧是动画转完的那一帧，
    不走物理步，`Cam_OrientRef` 在第 k+1 帧跳变。从第 k 帧起按住上：不转时第 k+1 帧的物理步就有推力（朝 −z，0.2263）；左转、右转都是
    第 k+1 帧那一步没有推力，第 k+3 帧起按新方向推（左转朝 −x，右转朝 +x），比不转少一步，没有朝旧方向的推力。
    第 k 帧新按下 `Shift + 方向键`（交接时手上正按着）正好是上面的 p+66：工具转的 90° 没记上，改成从原朝向按玩家的键转 90° 再偏 1.3636°
    （选左、玩家按左：−88.6363°；选右、玩家按左也是 −88.6363°；选左、玩家按右：+88.6364°），整局带着。第 k+1、k+2 帧才按下是干净的第二次转
    （共 180°）；交接时只按着 `Shift`（40 帧，同时按着上）不影响。不选起步视角时，第 k 帧按下的 `Shift + 左` 是一次普通的 90°。
    客户端把交接后前 4 帧 `Cam_OrientRef` 离四分之一圈的最大角度记在 `start_view.off_quarter_deg`，达到 0.05° 时 `done` 为假，并在局末提示玩家。
    真实键盘走的是同一条路（可见窗口 3 局，按键用 SendInput 在交接前 1 秒按下）：选左、上提前按住，游戏录到的上从第 k 帧开始，
    按住的 107 帧里球的位置与注入按键的那一组逐位相同；提前按住 `Shift + 左`（选左、选右各 1 局）都停在 −88.6363°，局末出了提示。
    不转时右键朝 −x 推，所以选左以后上推的就是原来右键的方向。
  - 不做的情况：最后 140 帧里前缀自己按过 `Shift` 或 `Esc`，或者物理步不是隔帧一次（暂停）。
  - 掉头的两次按键为什么不能都放在交接前（零售版）：第一次转完后前缀剩下的方向键就按转过的方向推。把第一次转完放在前缀没按方向键的
    物理步上、之后的方向键换成对应的键，不丢物理步，但推力方向差约 1e-6（相机矩阵的舍入），6 组在交接点的位置偏 2.8e-8 到 2.6e-6、
    速度偏 2.3e-7 到 2.5e-5；前缀最后 70 帧不按方向键时两次转视角与不转逐位相同（3 组），但现有 147 条前缀没有一条是这样。
  - `round.json` 的 `start_view` 记下：选的方向、按键帧、那一帧有没有走物理步、`Cam_OrientRef` 实际跳变的帧、前后的朝向。
    计分器核对前缀时，允许且只允许这一帧与服务端发的前缀不同（`scorer.prefix_check`）。

## 包里有什么

`runtime/`（CPython，从本机 Python 安装复制，`python3XX._pth` 把 sys.path 固定为 Lib、DLLs、..\app）、`app/`（玩家端、
`ballrain` 的 client / tas / protocol / transport / instances / audio / state、numpy）、`overlay/`、`licenses/`（Python、NumPy、
BML+ MIT、BallancePlayer MIT）、`试玩.cmd`、`说明.txt`。不含 Ballance 的游戏文件、TAS、前缀、令牌。打包脚本最后检查这些。

## 还没做 / 限制

- 只测过本机：跨机器的逐位回放（玩家电脑上的正式版回放和无头的交接点一致）没验证过；不一致时照样交接，记 `replay_matched = false`。
- 依赖 x86 的 VC++ 2015-2022 运行库（BML+ 和 BallrainIO 都要），包里不带。
- 没有代码签名；杀毒软件可能拦 BallrainIO / Player.exe。

## 分析

- `tools/play/replay_records.py`：在正式版副本里重放记录，逐帧核对位置，读官方 HS（分数、命、终点小球）。
- `tools/play/segment_table.py`：匹配的记录在 hs4741 参考线上的分段时间（SR 计时，只算玩家那段），附 TAS 自己的分段时间；输出 `runtime/play/analysis/segments.{csv,md}`，只带论坛 ID。走捷径的线投影到参考线上会让个别分段显得很快，比较时要看线。
