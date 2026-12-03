# Keeps the public Cloudflare named tunnel alive (skills/cloudflare-tunnel): cloudflared sometimes stops reconnecting
# after QUIC timeouts. Every 60 s it asks the tunnel's local readiness endpoint; after 2 failed checks in a row it
# restarts cloudflared (only the PID it started itself, kept in <runtime>/tunnels/pids.txt), with the default QUIC
# protocol. Edge addresses are resolved over DNS-over-HTTPS and passed with --edge (some networks refuse the SRV lookup
# cloudflared does itself); the last known addresses are the fallback.
#
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','tools\ops\tunnel_watchdog.ps1'
#
# Parameters: -Config (cloudflared config, default %USERPROFILE%\.cloudflared\ballrain-dash.yml), -Exe (cloudflared.exe),
# -Metrics (readiness address), -Root (state and logs, default <repo>\runtime\tunnels). Stop: by its PID.
param(
    [string]$Config = "$env:USERPROFILE\.cloudflared\ballrain-dash.yml",
    [string]$Exe = "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
    [string]$Metrics = '127.0.0.1:20241',
    [string]$Root = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'runtime\tunnels')
)
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Root | Out-Null
$log = Join-Path $Root 'watchdog.log'
$pids = Join-Path $Root 'pids.txt'

function Write-Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -Append -Encoding utf8 $log }

$edgeFallback = @('198.41.192.7', '198.41.192.27', '198.41.200.13', '198.41.200.33')
function Get-EdgeArgs {
    $ips = @()
    foreach ($h in 'region1.v2.argotunnel.com', 'region2.v2.argotunnel.com') {
        try {
            $j = Invoke-RestMethod -TimeoutSec 10 -Headers @{ accept = 'application/dns-json' } `
                "https://cloudflare-dns.com/dns-query?name=$h&type=A"
            $ips += @($j.Answer | Where-Object { $_.type -eq 1 } | Select-Object -First 2 | ForEach-Object { $_.data })
        } catch { }
    }
    if ($ips.Count -lt 2) { $ips = $edgeFallback; Write-Log "edge: DoH lookup failed, using fallback addresses" }
    $a = @(); foreach ($ip in $ips) { $a += @('--edge', "${ip}:7844") }
    return $a
}

function Start-Tunnel {
    $argv = @('tunnel', '--metrics', $Metrics) + (Get-EdgeArgs) + @('--config', $Config, 'run')
    $p = Start-Process -FilePath $Exe -ArgumentList $argv -WindowStyle Hidden -PassThru `
        -RedirectStandardError (Join-Path $Root 'cf-dash.err') -RedirectStandardOutput (Join-Path $Root 'cf-dash.out')
    "cf-dash=$($p.Id)" | Out-File -Encoding utf8 $pids
    Write-Log "started cloudflared pid $($p.Id)"
}

function Get-TunnelPid {
    $t = Get-Content $pids -ErrorAction SilentlyContinue
    if ($t -match 'cf-dash=(\d+)') { return [int]$Matches[1] }
    return $null
}

function Test-Ready {
    try { return (Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 "http://$Metrics/ready").StatusCode -eq 200 }
    catch { return $false }
}

Write-Log "watchdog start (pid $PID)"
# a cloudflared this watchdog started earlier (pids.txt) is restarted once under it, so --metrics is set
$cur = Get-TunnelPid
if ($cur -and (Get-Process -Id $cur -ErrorAction SilentlyContinue)) { Stop-Process -Id $cur -Confirm:$false; Start-Sleep 1 }
Start-Tunnel
Start-Sleep 20
$fails = 0
while ($true) {
    $cur = Get-TunnelPid
    $alive = $cur -and (Get-Process -Id $cur -ErrorAction SilentlyContinue)
    if ($alive -and (Test-Ready)) { $fails = 0 } else { $fails++ }
    if ($fails -ge 2) {
        Write-Log "not ready ($fails checks, alive=$([bool]$alive)): restarting"
        if ($alive) { Stop-Process -Id $cur -Confirm:$false; Start-Sleep 1 }
        Start-Tunnel
        $fails = 0
        Start-Sleep 20
    }
    Start-Sleep 60
}
