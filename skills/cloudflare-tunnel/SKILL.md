---
name: cloudflare-tunnel
description: 公网访问用的 Cloudflare 命名隧道：按路径把一个域名分给看板、TensorBoard、动态起步服务和算力池；还有一个看门狗，隧道断了会自动重启 cloudflared。公网访问不了、要加新路径、或者换机器时读。
---

# Cloudflare 隧道

## 结构

一条**命名隧道**，用一个域名，按路径转发到本机的几个端口。所有本机服务都只监听 `127.0.0.1`。不要开临时隧道（trycloudflare）。

`%USERPROFILE%\.cloudflared\ballrain-dash.yml`：

```yaml
tunnel: <TUNNEL-ID>
credentials-file: <用户目录>\.cloudflared\<TUNNEL-ID>.json
ingress:
  - hostname: <公网域名>
    path: ^/tensorboard(/.*)?$
    service: http://127.0.0.1:6007        # 公开 TensorBoard（--path_prefix /tensorboard）
  - hostname: <公网域名>
    path: ^/(v1/(game|oauth|rollingstart)|leaderboard|rollingstart)(/.*)?$
    service: http://127.0.0.1:8097        # 动态起步服务
  - hostname: <公网域名>
    path: ^/pool(/.*)?$
    service: http://127.0.0.1:8099        # 算力池网关（不运行时返回 502）
  - hostname: <公网域名>
    service: http://127.0.0.1:8088        # 看板（其余路径）
  - service: http_status:404
```

- 凭据文件（`<TUNNEL-ID>.json`）和 `cert.pem` 相当于密钥：不打印、不拷进仓库、不发给别人。
- 加新路径：先把配置备份一份（`ballrain-dash.yml.bak-<说明>`），新规则加在兜底的看板规则**之前**，然后重启 cloudflared（由看门狗重启）。
- DNS 里，域名指向这条隧道（`cloudflared tunnel route dns <tunnel> <域名>`），只需要做一次。

## 看门狗

`tools/ops/tunnel_watchdog.ps1`（参数 `-Config`、`-Exe`、`-Metrics`、`-Root`）做这几件事：

- 用 `--metrics 127.0.0.1:20241` 启动 cloudflared，每 60 秒请求一次 `http://127.0.0.1:20241/ready`。
- 连续 2 次失败，就只停自己启动的那个 cloudflared（PID 记在 `runtime/tunnels/pids.txt`），然后重新启动。
- 这台机器所在的网络里，本地 DNS 不回 SRV 查询，HTTP/2 也被拦。所以每次启动时，脚本用 DNS-over-HTTPS 查出
  `region1/region2.v2.argotunnel.com` 的地址，用 `--edge <ip>:7844` 显式传给 cloudflared，并保持默认的 QUIC。查询失败时用上次的地址。
- 日志：`runtime/tunnels/watchdog.log`、`cf-dash.err`。

启动看门狗（它会接管 cloudflared）：

```powershell
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','tools\ops\tunnel_watchdog.ps1'
```

同一台机器上只能有一个看门狗。换脚本前，先停掉旧看门狗和它启动的 cloudflared（PID 记在 `runtime/tunnels/pids.txt`），再启动新的。

## 排查

1. `Invoke-WebRequest http://127.0.0.1:20241/ready`，返回 200 说明隧道已连上。
2. 本机端口通不通：分别请求 `127.0.0.1:8088`、`:6007/tensorboard/`、`:8097/rollingstart`。
3. 本机很可能访问不到自己的公网域名（curl 返回 000），要从浏览器或别的网络验证。
4. 静态文件被 Cloudflare 缓存一天，所以页面引用脚本和样式时要带 `?v=<内容哈希>`。
