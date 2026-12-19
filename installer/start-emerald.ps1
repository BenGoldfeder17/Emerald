# start-emerald.ps1 - starts the Emerald server in this window and records its pid so stop-emerald.ps1 can stop it.
# Closing this window or pressing Ctrl+C also stops the server.
param([string]$Config = "basalt_config.json")
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$root = $script:EmeraldRoot
$exe = Join-Path $root "bin\basalt.exe"

$running = Get-OurServer
if ($running -ne $null) {
    Write-Host "Emerald is already running (pid $($running.Id)). Open http://127.0.0.1:8080/ in your browser."
    Start-Sleep -Seconds 4
    exit 0
}
if (Test-Path -LiteralPath $script:PidFile) { Remove-Item -LiteralPath $script:PidFile -Force }   # stale
# stop-emerald.ps1 leaves this file before it ends the server: the exit that follows was asked for, not an error
$stopFile = Join-Path $script:StateDir "stop.requested"
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }   # stale

$problem = $null
if (-not (Test-Path -LiteralPath $exe)) { $problem = "bin\basalt.exe is missing." }
elseif (-not (Test-Path -LiteralPath (Join-Path $root "bin\cublas64_13.dll"))) { $problem = "the cuBLAS libraries are missing from bin\. Run 'Install Emerald' again." }
elseif (-not (Test-Path -LiteralPath (Join-Path $root "models\$($script:ModelName)"))) { $problem = "the model pack is not in models\. Run 'Install Emerald' again (without -SkipModel)." }
if ($problem -ne $null) { Write-Host "Cannot start: $problem" -ForegroundColor Red; Read-Host "Press Enter to close"; exit 1 }

Set-Location $root
Write-Host "Starting Emerald (loading the model takes about 20 seconds)..."
Write-Host "The web UI will be at http://127.0.0.1:8080/ . Close this window or press Ctrl+C to stop."
$p = Start-Process -FilePath $exe -ArgumentList @("serve", "--config", $Config) -WorkingDirectory $root -NoNewWindow -PassThru
New-Item -ItemType Directory -Force $script:StateDir | Out-Null
[IO.File]::WriteAllText($script:PidFile, ("{0}|{1}" -f $p.Id, $p.StartTime.ToFileTimeUtc()))
try { $p.WaitForExit() } finally {
    if (-not $p.HasExited) { try { Stop-Process -Id $p.Id -Force } catch { } }
    if (Test-Path -LiteralPath $script:PidFile) { Remove-Item -LiteralPath $script:PidFile -Force }
}
$asked = Test-Path -LiteralPath $stopFile
if ($asked) { Remove-Item -LiteralPath $stopFile -Force }
if ($asked) { Write-Host "Emerald stopped." } else { Write-Host "Emerald stopped (exit code $($p.ExitCode))." }
if ($p.ExitCode -ne 0 -and -not $asked) { Read-Host "Press Enter to close" }   # an error stays on screen; a stop that was asked for closes the window
