# uninstall.ps1 - removes what install.ps1 added: Start Menu shortcuts, .venv, downloaded uv and installer state
# (.emerald), deskdive.toml, and in bin\ the two cuBLAS DLLs and FFmpeg's libraries where the installer fetched them. Asks before deleting model packs or leftover downloads.
# Never deletes anything outside this folder and the Start Menu / Startup shortcuts it made.
param(
    [switch]$KeepModel,
    [switch]$RemoveModel,
    [switch]$Yes,
    [switch]$DryRun,
    [string]$StartMenuName = "",
    [switch]$Pause
)
$ErrorActionPreference = "Stop"
trap { Write-Host "[FAIL] $($_.Exception.Message)" -ForegroundColor Red; if ($Pause) { [void](Read-Host "Press Enter to close") }; exit 1 }
. (Join-Path $PSScriptRoot "common.ps1")
. (Join-Path $PSScriptRoot "video.ps1")
$root = $script:EmeraldRoot

if ((Get-OurServer) -ne $null) { Say-Fail "Emerald is running. Click 'Stop Emerald' first, then uninstall."; if ($Pause) { Read-Host "Press Enter to close" }; exit 1 }

$state = Get-StateInfo
if (-not $StartMenuName) { if ($state -ne $null -and $state.startMenuName) { $StartMenuName = $state.startMenuName } else { $StartMenuName = "Emerald" } }
if ($StartMenuName -match '[\\/:]' -or $StartMenuName -match '^\.+$') { Say-Fail "bad Start Menu folder name"; exit 1 }

Write-Host "This removes Emerald's shortcuts ('$StartMenuName' in the Start Menu), its Python environment, the downloaded uv, deskdive.toml, and the cuBLAS and FFmpeg libraries it downloaded."

$modelsDir = Join-Path $root "models"
$modelFiles = @()
$leftoverItems = @()
# a junction or symbolic link: what is behind it is another folder, which this script leaves alone
$modelsIsLink = (Test-Path -LiteralPath $modelsDir) -and [bool]((Get-Item -LiteralPath $modelsDir -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)
if ($modelsIsLink) { Say-Ok "models\ is a link to another folder: nothing in it is deleted" }
elseif (Test-Path -LiteralPath $modelsDir) {
    foreach ($m in $script:ModelCatalog) {
        $p = Join-Path $modelsDir $m.FileName
        if (Test-Path -LiteralPath $p) { $modelFiles += $p }
        $ng = $p + ".ngram"
        if (Test-Path -LiteralPath $ng) { $leftoverItems += $ng }
    }
    foreach ($pat in "*.part", "*.part.tmp", "*.copying", "*.converting", "*.partial", "*.bad-*", "*.other-*", "*.ngram.*.tmp", "*.ngram.same", ".dflash2-*.bin") {
        foreach ($f in (Get-ChildItem -LiteralPath $modelsDir -Filter $pat -File -ErrorAction SilentlyContinue)) {
            $leftoverItems += $f.FullName
        }
    }
    foreach ($dirName in ".cache", ".cascade3-bf16", ".cascade3-bf16.lock", ".cascade3-helper", ".hf-download") {
        $dp = Join-Path $modelsDir $dirName
        if (Test-Path -LiteralPath $dp) { $leftoverItems += $dp }
    }
}

$doRemoveModel = $false
if ($modelFiles.Count -gt 0 -or $leftoverItems.Count -gt 0) {
    if ($RemoveModel) { $doRemoveModel = $true }
    elseif ($KeepModel) { $doRemoveModel = $false }
    elseif ($Yes) { $doRemoveModel = $false }
    else {
        $listTxt = if ($modelFiles.Count -gt 0) { ($modelFiles | ForEach-Object { Split-Path -Leaf $_ }) -join ", " } else { "cached/partial downloads" }
        $doRemoveModel = Read-YesNo "Also delete model packs and download caches in models\ ($listTxt)? (Links only remove the link.) [y/N]" $false
    }
    if ($doRemoveModel) { Say-Do "model packs and download caches in models\ WILL be deleted" } else { Say-Do "model packs in models\ will be kept" }
}
if (-not $Yes -and -not $DryRun -and -not $RemoveModel -and -not $KeepModel) {
    if (-not (Read-YesNo "Continue? [y/N]" $false)) { Write-Host "Cancelled. Nothing was changed."; if ($Pause) { Start-Sleep -Seconds 3 }; exit 0 }
}

function Remove-Safe([string]$Path, [string]$Base, [switch]$Recurse) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Assert-Inside $Path $Base
    if ($DryRun) { Say-Dry "delete $Path"; return }
    try {
        if ($Recurse) { Remove-Item -LiteralPath $Path -Recurse -Force } else { Remove-Item -LiteralPath $Path -Force }
        Say-Ok "removed $Path"
    } catch { Say-Warn "could not remove all of $Path ($($_.Exception.Message)) A program is still using it: close it and delete the rest by hand, or run this again." }
}

# Start Menu: only the shortcuts we made, then the folder if that leaves it empty.
$menuDir = Join-Path ([Environment]::GetFolderPath("Programs")) $StartMenuName
foreach ($n in "Start Emerald", "Stop Emerald", "Start DeskDive", "Uninstall Emerald") {
    Remove-Safe (Join-Path $menuDir "$n.lnk") $menuDir
}
if ((Test-Path -LiteralPath $menuDir) -and -not $DryRun) {
    if (@(Get-ChildItem -LiteralPath $menuDir -Force).Count -eq 0) {
        Assert-Inside $menuDir ([Environment]::GetFolderPath("Programs"))
        Remove-Item -LiteralPath $menuDir -Force
        Say-Ok "removed folder $menuDir"
    } else {
        Say-Warn "left $menuDir because it holds other files"
    }
}
$startupDir = [Environment]::GetFolderPath("Startup")
Remove-Safe (Join-Path $startupDir ("Start " + $StartMenuName + ".lnk")) $startupDir

foreach ($d in "cublas64_13.dll", "cublasLt64_13.dll") { Remove-Safe (Join-Path $root "bin\$d") (Join-Path $root "bin") }
foreach ($f in (Get-OwnFFmpeg).Files) { Remove-Safe $f (Join-Path $root "bin") }      # not one that somebody else put there
Remove-Safe (Join-Path $root "deskdive.toml") $root
Remove-Safe (Join-Path $root ".venv") $root -Recurse
if ($doRemoveModel) {
    foreach ($p in $modelFiles) { Remove-Safe $p $modelsDir }
    foreach ($p in $leftoverItems) {
        if (Test-Path -LiteralPath $p -PathType Container) { Remove-Safe $p $modelsDir -Recurse }
        else { Remove-Safe $p $modelsDir }
    }
}

# State folder last (holds the uv copy and the install record).
Remove-Safe $script:StateDir $root -Recurse

Write-Host ""
if ($DryRun) { Write-Host "Dry run finished. Nothing was changed." }
else { Write-Host "Emerald is uninstalled. The folder $root is still there; delete it when you want." }
# What this script leaves outside the folder: other programs may use it.
$cache = Join-Path $env:USERPROFILE ".cache\basalt"
Write-Host "Left outside this folder:"
$size = ""
if (Test-Path -LiteralPath $cache) {
    $sum = (Get-ChildItem -LiteralPath $cache -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    $size = " ({0:N1} GB now)" -f ([double]$sum / 1GB)
}
Write-Host "  $cache$size"
Write-Host "    engine logs and conversations kept on disk, for every Emerald or Basalt folder of this user. If you use no other"
Write-Host "    one, delete it by hand."
Write-Host "  $(Join-Path $env:USERPROFILE '.config\deskdive')"
Write-Host "    DeskDive's own state (history, usage, recordings), if DeskDive ever ran. Other programs that use DeskDive share it."
if ($Pause) { Read-Host "Press Enter to close" }
exit 0
