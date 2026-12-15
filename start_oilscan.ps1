$ErrorActionPreference = 'Stop'
$root = 'C:\OilScan-Camera'
$python = 'C:\Users\rubro\Documents\Codex\2026-11-26\referenced-chatgpt-conversation-this-is-an\.venv\Scripts\python.exe'
$localUrl = 'http://127.0.0.1:8000'
$requiredDashboardVersion = '2026.12.15-spotter-dashboard-v9'
$stdout = Join-Path $root 'spotter-service.log'
$stderr = Join-Path $root 'spotter-service-error.log'

if (-not (Test-Path -LiteralPath $python)) { throw "Python with the project packages was not found: $python" }
if (-not (Test-Path -LiteralPath (Join-Path $root 'best.pt'))) { throw 'best.pt is missing from C:\OilScan-Camera.' }
$env:OILSCAN_MODEL = Join-Path $root 'best.pt'
$env:OILSCAN_HOST = '0.0.0.0'
$env:OILSCAN_PORT = '8000'
$env:OILSCAN_IMAGE_DIR = Join-Path $root 'images'

# Restart only the known SPOTTER service that owns port 8000.
$existing = $null
try { $existing = Invoke-RestMethod -Uri "$localUrl/health" -TimeoutSec 2 } catch { }
if ($existing) {
    if ($existing.service -notin @('SPOTTER', 'OilScan API')) { throw 'Port 8000 is used by another application. Close it before starting SPOTTER.' }
    if ($existing.dashboard_version -ne $requiredDashboardVersion) {
        $ownerPid = $null
        try {
            $ownerPid = (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction Stop | Select-Object -First 1 -ExpandProperty OwningProcess)
        } catch {
            $line = netstat -ano -p tcp | Select-String ':8000\s+.*LISTENING\s+(\d+)'
            if ($line) { $ownerPid = [int]$line.Matches[0].Groups[1].Value }
        }
        if (-not $ownerPid) { throw 'SPOTTER is responding, but Windows did not reveal its process. Close the SPOTTER service window and retry.' }
        Stop-Process -Id $ownerPid -Force
        $deadline = (Get-Date).AddSeconds(10)
        do {
            Start-Sleep -Milliseconds 300
            try { $probe = Invoke-RestMethod -Uri "$localUrl/health" -TimeoutSec 1 } catch { $probe = $null }
        } until (-not $probe -or (Get-Date) -ge $deadline)
        if ($probe) { throw 'Could not restart the SPOTTER service on port 8000.' }
    }
}

$ready = $false
try {
    $status = Invoke-RestMethod -Uri "$localUrl/health" -TimeoutSec 2
    $ready = ($status.service -eq 'SPOTTER' -and $status.dashboard_version -eq $requiredDashboardVersion)
} catch { }
if (-not $ready) {
    Start-Process -FilePath $python -ArgumentList '-B oilscan_api.py' -WorkingDirectory $root -WindowStyle Normal | Out-Null
    $deadline = (Get-Date).AddSeconds(60)
    do {
        Start-Sleep -Seconds 1
        try {
            $status = Invoke-RestMethod -Uri "$localUrl/health" -TimeoutSec 2
            $ready = ($status.service -eq 'SPOTTER' -and $status.dashboard_version -eq $requiredDashboardVersion)
        } catch { }
    } until ($ready -or (Get-Date) -ge $deadline)
    if (-not $ready) {
        Write-Host 'SPOTTER could not start. Recent error log:' -ForegroundColor Red
        Get-Content -LiteralPath $stderr -Tail 30 -ErrorAction SilentlyContinue | Write-Host
        throw 'SPOTTER service did not start. Check Python, port 8000, and the error log.'
    }
}

$route = Get-NetRoute -AddressFamily IPv4 -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue | Sort-Object RouteMetric | Select-Object -First 1
$lanAddress = $null
if ($route) {
    $lanAddress = Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $route.InterfaceIndex -ErrorAction SilentlyContinue |
        Where-Object { $_.AddressState -eq 'Preferred' -and $_.IPAddress -notlike '169.254.*' } |
        Select-Object -First 1 -ExpandProperty IPAddress
}
Write-Host "SPOTTER service: $localUrl"
Write-Host "Dashboard on this laptop: $localUrl/"
if ($lanAddress) { Write-Host "Dashboard on Wi-Fi: http://${lanAddress}:8000/" }
Write-Host "AI model loaded: $($status.model_loaded)"
Write-Host 'Saved images: C:\OilScan-Camera\images'
Write-Host 'Saved observation history: C:\OilScan-Camera\observations.jsonl'
Start-Process $localUrl



