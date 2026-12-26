# start-deskdive.ps1 - opens DeskDive v0.4.1 on the running Emerald, after checking that Emerald answers at the address of
# basalt_config.json and serves the model deskdive.toml names (a multi-model server would answer a wrong name with its
# home model).
#   -CheckOnly    only do the checks: exit 0 when DeskDive could start
#   -Run          text mode instead of the window
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Config = "deskdive.toml",
    [switch]$Run,
    [switch]$CheckOnly,
    [int]$WaitSeconds = 30      # how long to wait for an Emerald that is still starting
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$root = $script:EmeraldRoot
$dd = Join-Path $root "bin\deskdive.exe"
$cfgPath = if ([IO.Path]::IsPathRooted($Config)) { $Config } else { Join-Path $root $Config }

function Stop-Here([string]$Msg) {
    Write-Host "Cannot start DeskDive: $Msg" -ForegroundColor Red
    if (-not $CheckOnly) { [void](Read-Host "Press Enter to close") }
    exit 1
}
if (-not (Test-Path -LiteralPath $dd)) { Stop-Here "bin\deskdive.exe is missing." }
if (-not (Test-Path -LiteralPath $cfgPath)) { Stop-Here "'$Config' was not found. Run 'Install Emerald' with DeskDive enabled." }

# deskdive.toml's address follows basalt_config.json's (Test-FollowsConfig in common.ps1 says when).
$toml = [IO.File]::ReadAllText($cfgPath)
$endpoint = Get-TomlValue $toml "providers.emerald" "endpoint"
$model = Get-TomlValue $toml "providers.emerald" "model"
if (-not $endpoint -or -not $model) { Stop-Here "'$Config' has no [providers.emerald] endpoint and model." }
$want = (Get-ServerAddress (Join-Path $root "basalt_config.json")) + "/v1"
if (Test-FollowsConfig $endpoint $want) {
    [IO.File]::WriteAllText($cfgPath, (Set-TomlValue $toml "providers.emerald" "endpoint" "`"$want`""))
    Save-DeskDiveAddress $want
    Write-Host "$Config now uses the address of basalt_config.json: $want (it had $endpoint)"
    $endpoint = $want
}

$names = $null
$end = (Get-Date).AddSeconds($WaitSeconds)
while ($true) {
    try { $names = @((Invoke-RestMethod -UseBasicParsing -TimeoutSec 5 ($endpoint.TrimEnd('/') + "/models")).data | ForEach-Object { $_.id }); break } catch { }
    if ((Get-Date) -ge $end) { break }
    Start-Sleep -Seconds 1
}
if ($names -eq $null) { Stop-Here "Emerald does not answer at $endpoint. Click 'Start Emerald' in the Start Menu first." }
if ($names -inotcontains $model) {
    Stop-Here "$Config asks for the model '$model', and Emerald serves: $($names -join ', '). Run the installer again, or correct 'model' in $Config."
}
Write-Host "Emerald answers at $endpoint and serves $model."
if ($CheckOnly) { exit 0 }

$mode = Get-TomlValue $toml "control" "execution_mode"
Write-Host "Starting DeskDive (native Rust desktop controller), mode $mode..." -ForegroundColor Green
Write-Host "  Moving the mouse or pressing any key pauses it; Esc twice stops it."
if ($mode -eq "step_confirm") { Write-Host "  Every action waits for your confirmation." }
elseif ($mode -eq "standard") {
    Write-Host "  It asks only before risky keys, typed shell commands and buttons found by a label such as Send or Delete."
    Write-Host "  A click aimed by position on the screen is NOT confirmed."
}
Write-Host ""

Set-Location -LiteralPath $root
try {
    if ($Run) { & $dd --config $cfgPath run --text-only } else { & $dd --config $cfgPath ui }
}
catch {
    $why = Get-StartError $_.Exception; $sac = Get-SmartAppControl
    $rule = if ((Test-Refused $why.Code $null) -or $sac -eq 1) { " " + (Get-RefusalAdvice $sac) }
    Stop-Here "bin\deskdive.exe does not start ($($why.Text.TrimEnd('.'))).$rule"
}
if ($LASTEXITCODE -ne 0) {
    if (Test-Refused $null $LASTEXITCODE) { Write-Host "Windows ended DeskDive. $(Get-RefusalAdvice (Get-SmartAppControl))" }
    [void](Read-Host "Press Enter to close")
}
exit $LASTEXITCODE
