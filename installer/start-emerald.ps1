# start-emerald.ps1 - starts the Emerald server in this window and records its pid so stop-emerald.ps1 can stop it.
# Closing this window or pressing Ctrl+C also stops the server.
param([string]$Config = "basalt_config.json")
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$root = $script:EmeraldRoot
$exe = Join-Path $root "bin\basalt.exe"

$cfgPath = if ([IO.Path]::IsPathRooted($Config)) { $Config } else { Join-Path $root $Config }
$url = Get-ServerAddress $cfgPath

$running = Get-OurServer
if ($running -ne $null) {
    Write-Host "Emerald is already running (pid $($running.Id)). Open $url/ in your browser."
    Start-Sleep -Seconds 4
    exit 0
}
if (Test-Path -LiteralPath $script:PidFile) { Remove-Item -LiteralPath $script:PidFile -Force }   # stale
$stopFile = Join-Path $script:StateDir "stop.requested"
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }   # stale

$problem = $null
if (-not (Test-Path -LiteralPath $exe)) { $problem = "bin\basalt.exe is missing." }
elseif (-not (Test-Path -LiteralPath (Join-Path $root "bin\cublas64_13.dll"))) { $problem = "the cuBLAS libraries are missing from bin\. Run 'Install Emerald' again." }
elseif (-not (Test-Path -LiteralPath $cfgPath)) { $problem = "config file '$Config' was not found. Run 'Install Emerald' again." }
else {
    try {
        $cfg = Get-Content -LiteralPath $cfgPath -Raw | ConvertFrom-Json
        $missingModels = @()
        foreach ($m in $cfg.models) {
            $mp = [string]$m.model
            $full = if ([IO.Path]::IsPathRooted($mp)) { $mp } else { Join-Path $root $mp }
            if (-not (Test-Path -LiteralPath $full)) { $missingModels += $mp }
        }
        if ($missingModels.Count -gt 0) {
            $problem = "missing model pack(s): $($missingModels -join ', '). Run 'Install Emerald' again to download them."
        }
    } catch {
        $problem = "could not parse '$Config': $($_.Exception.Message)"
    }
}
if ($problem -ne $null) { Write-Host "Cannot start: $problem" -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

Set-Location -LiteralPath $root
Write-Host "Starting Emerald (loading the model takes about 15 to 25 seconds)..."
Write-Host "The web UI will be at $url/ . Close this window or press Ctrl+C to stop."
$argLine = 'serve --config "' + $Config.Replace('"', '\"') + '"'
$p = Start-Process -FilePath $exe -ArgumentList $argLine -WorkingDirectory $root -NoNewWindow -PassThru
New-Item -ItemType Directory -Force $script:StateDir | Out-Null
[IO.File]::WriteAllText($script:PidFile, ("{0}|{1}" -f $p.Id, $p.StartTime.ToFileTimeUtc()))
try { $p.WaitForExit() } finally {
    if (-not $p.HasExited) { try { Stop-Process -Id $p.Id -Force } catch { } }
    if (Test-Path -LiteralPath $script:PidFile) { Remove-Item -LiteralPath $script:PidFile -Force }
}
$asked = Test-Path -LiteralPath $stopFile
if ($asked) { Remove-Item -LiteralPath $stopFile -Force }
if ($asked) { Write-Host "Emerald stopped." } else { Write-Host "Emerald stopped (exit code $($p.ExitCode))." }
if ($p.ExitCode -ne 0 -and -not $asked) { Read-Host "Press Enter to close" }
