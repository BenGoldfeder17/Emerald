# start-deskdive.ps1 - opens DeskDive v0.4.1 wired to Emerald (http://127.0.0.1:8080/v1).
# Compatible models (vision): Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated, Muse-Glimmer-1.5-30B, Mistral-5-Nano-Preview.
# Text-only (not compatible with DeskDive screenshots): Nemotron-Labs-Cascade-3-30B-A3B.
param(
    [string]$Config = "deskdive.toml",
    [switch]$Run
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")
$root = $script:EmeraldRoot
$dd = Join-Path $root "bin\deskdive.exe"
$cfgPath = if ([IO.Path]::IsPathRooted($Config)) { $Config } else { Join-Path $root $Config }

if (-not (Test-Path -LiteralPath $dd)) {
    Write-Host "Cannot start DeskDive: bin\deskdive.exe is missing." -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}
if (-not (Test-Path -LiteralPath $cfgPath)) {
    Write-Host "Cannot start DeskDive: '$Config' was not found. Run 'Install Emerald' with DeskDive enabled." -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}

$emeraldUp = $false
try {
    $r = Invoke-RestMethod -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:8080/health"
    if ($r -ne $null) { $emeraldUp = $true }
} catch { }
if (-not $emeraldUp) {
    Write-Host "[WARN] Emerald does not appear to be listening on http://127.0.0.1:8080/ yet." -ForegroundColor Yellow
    Write-Host "       Start 'Start Emerald' from the Start Menu first so DeskDive can reach your local model."
    Write-Host ""
}

Write-Host "Starting DeskDive (native Rust desktop controller)..." -ForegroundColor Green
Write-Host "  Safety: move mouse or press any key to pause; press Esc twice to stop."
Write-Host "  Vision-capable models: Qwen4-35B-A3B, Qwen4 Abliterated, Muse Glimmer 1.5, Mistral 5 Nano."
Write-Host ""

Set-Location -LiteralPath $root
if ($Run) {
    & $dd --config $cfgPath run --text-only
} else {
    & $dd --config $cfgPath ui
}
if ($LASTEXITCODE -ne 0) { Read-Host "Press Enter to close" }
exit $LASTEXITCODE
