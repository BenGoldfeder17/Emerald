# uninstall.ps1 - removes what install.ps1 added: Start Menu shortcuts, .venv, downloaded uv and installer state
# (.emerald), deskdive.toml, and the two cuBLAS DLLs in bin\. Asks before deleting model packs or leftover downloads.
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
. (Join-Path $PSScriptRoot "common.ps1")
$root = $script:EmeraldRoot

if ((Get-OurServer) -ne $null) { Say-Fail "Emerald is running. Click 'Stop Emerald' first, then uninstall."; if ($Pause) { Read-Host "Press Enter to close" }; exit 1 }

$state = Get-StateInfo
if (-not $StartMenuName) { if ($state -ne $null -and $state.startMenuName) { $StartMenuName = $state.startMenuName } else { $StartMenuName = "Emerald" } }
if ($StartMenuName -match '[\\/:]' -or $StartMenuName -match '^\.+$') { Say-Fail "bad Start Menu folder name"; exit 1 }

Write-Host "This removes Emerald's shortcuts ('$StartMenuName' in the Start Menu), its Python environment, the downloaded uv, deskdive.toml, and the cuBLAS DLLs."

$modelsDir = Join-Path $root "models"
$modelFiles = @()
$leftoverItems = @()
if (Test-Path -LiteralPath $modelsDir) {
    foreach ($m in $script:ModelCatalog) {
        $p = Join-Path $modelsDir $m.FileName
        if (Test-Path -LiteralPath $p) { $modelFiles += $p }
        $ng = $p + ".ngram"
        if (Test-Path -LiteralPath $ng) { $leftoverItems += $ng }
    }
    foreach ($pat in "*.part", "*.bad-*", "*.other-*") {
        foreach ($f in (Get-ChildItem -LiteralPath $modelsDir -Filter $pat -File -ErrorAction SilentlyContinue)) {
            $leftoverItems += $f.FullName
        }
    }
    foreach ($dirName in ".cache", ".cascade3-bf16") {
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
        $a = Read-Host "Also delete model packs and download caches in models\ ($listTxt)? (Links only remove the link.) [y/N]"
        $doRemoveModel = ($a -match '^[yY]')
    }
    if ($doRemoveModel) { Say-Do "model packs and download caches in models\ WILL be deleted" } else { Say-Do "model packs in models\ will be kept" }
}
if (-not $Yes -and -not $DryRun -and -not $RemoveModel -and -not $KeepModel) {
    $a = Read-Host "Continue? [y/N]"
    if ($a -notmatch '^[yY]') { Write-Host "Cancelled."; exit 0 }
}

function Remove-Safe([string]$Path, [string]$Base, [switch]$Recurse) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Assert-Inside $Path $Base
    if ($DryRun) { Say-Dry "delete $Path"; return }
    if ($Recurse) { Remove-Item -LiteralPath $Path -Recurse -Force } else { Remove-Item -LiteralPath $Path -Force }
    Say-Ok "removed $Path"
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
Write-Host "Emerald is uninstalled. The folder $root is still there; delete it when you want."
if ($Pause) { Read-Host "Press Enter to close" }
exit 0
