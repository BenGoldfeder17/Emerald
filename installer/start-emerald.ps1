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
$null = Remove-Held $script:PidFile   # stale
$stopFile = Join-Path $script:StateDir "stop.requested"
$null = Remove-Held $stopFile   # stale

$problem = $null
if (-not (Test-Path -LiteralPath $exe)) { $problem = "bin\basalt.exe is missing." }
elseif (-not (Test-Path -LiteralPath (Join-Path $root "bin\cublas64_13.dll"))) { $problem = "the cuBLAS libraries are missing from bin\. Run 'Install Emerald' again." }
elseif (-not (Test-Path -LiteralPath $cfgPath)) {
    $problem = "config file '$Config' was not found. Run 'Install Emerald' again."
    if ($Config -eq "basalt_config.json") { $problem = "there is no basalt_config.json yet. Run 'Install Emerald' and choose a model; the installer writes the file. To set it up by hand, copy basalt_config.qwen4.json to basalt_config.json." }
}
else {
    try {
        $missingModels = @()
        foreach ($m in (Read-Config $cfgPath)["models"]) {
            if (Test-AdapterEntry $m) { continue }      # adapter entry: no pack of its own
            if (-not $m["model"] -or -not (Test-Path -LiteralPath (Resolve-ModelPath ([string]$m["model"])) -PathType Leaf)) { $missingModels += [string]$m["model"] }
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
Write-Host "Starting Emerald (loading the model takes about 8 to 20 seconds)..."
Write-Host "The web UI will be at $url/ . Close this window or press Ctrl+C to stop."
# Through .NET, in this window: Start-Process takes a folder with [ ] in its name for a pattern, and forgets the exit code.
$start = New-Object Diagnostics.ProcessStartInfo $exe, ('serve --config "' + $Config.Replace('"', '\"') + '"')
$start.WorkingDirectory = $root; $start.UseShellExecute = $false
try { $p = [Diagnostics.Process]::Start($start) }
catch {
    $code = (Get-StartError $_.Exception).Code; $sac = Get-SmartAppControl
    Write-Host "Cannot start: bin\basalt.exe does not start ($($_.Exception.Message))" -ForegroundColor Red
    if ((Test-Refused $code $null) -or $sac -eq 1) { Write-Host (Get-RefusalAdvice $sac) }
    Read-Host "Press Enter to close"; exit 1
}
[void][IO.Directory]::CreateDirectory($script:StateDir)
[IO.File]::WriteAllText($script:PidFile, ("{0}|{1}" -f $p.Id, $p.StartTime.ToFileTimeUtc()))
try { $p.WaitForExit() } finally {
    if (-not $p.HasExited) { try { Stop-Process -Id $p.Id -Force } catch { } }
    $null = Remove-Held $script:PidFile      # Stop Emerald does so at the same moment
    $pictures = Remove-OldPictures 3; if ($pictures) { Write-Host "Removed $pictures." }
}
$asked = Test-Path -LiteralPath $stopFile
$null = Remove-Held $stopFile
if ($asked) { Write-Host "Emerald stopped." } else { Write-Host "Emerald stopped (exit code $($p.ExitCode))." }
if ($p.ExitCode -ne 0 -and -not $asked) {
    if (Test-Refused $null $p.ExitCode) { Write-Host (Get-RefusalAdvice (Get-SmartAppControl)) }
    Show-PortHelp $cfgPath      # common.ps1: says nothing unless another program has the port
    Read-Host "Press Enter to close"
}
