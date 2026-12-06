# 第 1 关主线 HS 模型 r10（u562500）

来源：训练 r10，第 562500 次更新。

349 维 f7（reach + contacts + pressure，actor_heads=ball_type，264 FPS，own-camera）主线高分模型。基于 Sum-of-Best（main-sob-v14）与第 4 小节末段防刹车教师训练，2002 无头物理从出生点实测达成 7 命零漏球 HS 4731（剔除第一小节限制教师后累计 17 次，最快 94.602 s；HS >= 4730 累计 104 次；纯出生通关率约 60–64%）。

## 文件

- `L01-r10-u562500.pt`：PyTorch 检查点（网络、观测归一化、训练参数、环境配置；无优化器状态，路径为仓库相对路径），可直接用于 `scripts/eval_m2.py --ckpt`。
- `refpaths/L01.npz`：模型观测里用到的参考线（sha256 `bdb7460a0a46`），检查点的 path_dir 已指向这里，所以这个目录本身就能运行。
- 没有 `plain/` 导出：这是 f7 检查点（观测含 fastreach reach 块，版本 `fastreach5.2-block1-mech1-1bf32100396953d4`），资源池格式和原生客户端只算 f6（`docs/f7-native-port.md`）。
