# L01 r10 u662949 (HS 4733 solo mainline)

来源：训练 r10，第 662949 次更新。

Strict spawn HS 4733 mainline checkpoint frozen prior to Track A/B 100x acceleration rollout.

## 文件

- `L01-r10-u662949.pt`：PyTorch 检查点（网络、观测归一化、训练参数、环境配置；无优化器状态，路径为仓库相对路径），可直接用于 `scripts/eval_m2.py --ckpt`。
- `refpaths/L01.npz`：模型观测里用到的参考线（sha256 `bdb7460a0a46`），检查点的 path_dir 已指向这里，所以这个目录本身就能运行。
- 没有 `plain/` 导出：这是 f7 检查点（观测含 fastreach reach 块，版本 `fastreach5.2-block1-mech1-1bf32100396953d4`），资源池格式和原生客户端只算 f6（`docs/f7-native-port.md`）。
