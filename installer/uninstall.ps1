# uninstall.ps1 - removes what install.ps1 added: Start Menu shortcuts, .venv, downloaded uv and installer state
# (.emerald), deskdive.toml, and in bin\ the two cuBLAS DLLs and FFmpeg's libraries where the installer fetched them. Asks before deleting model packs or leftover downloads.
# Never deletes anything outside this folder but the Start Menu / Startup shortcuts it made and the encoded pictures that servers
# left in the temp folder (Remove-OldPictures in common.ps1). The shortcuts of an Emerald in another folder stay, also when they
# have the same names (after an update into a new folder).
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
. (Join-Path $PSScriptRoot "install-shortcuts.ps1")
$root = $script:EmeraldRoot

if ((Get-OurServer) -ne $null) { Say-Fail "Emerald is running. Click 'Stop Emerald' first, then uninstall."; if ($Pause) { Read-Host "Press Enter to close" }; exit 1 }

$state = Get-StateInfo
if (-not $StartMenuName) { if ($state -ne $null -and $state.startMenuName) { $StartMenuName = $state.startMenuName } else { $StartMenuName = "Emerald" } }
if ($StartMenuName -match '[\\/:]' -or $StartMenuName -match '^\.+$') { Say-Fail "bad Start Menu folder name"; exit 1 }

Write-Host "This removes the Emerald in $root"
Write-Host "What goes: its shortcuts ('$StartMenuName' in the Start Menu), its Python environment, the downloaded uv, deskdive.toml, the cuBLAS and FFmpeg libraries it downloaded, and the encoded pictures its servers left in the temp folder."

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
        $doRemoveModel = Read-YesNo "Also delete model packs and download caches in $modelsDir ($listTxt)? (Links only remove the link.) [y/N]" $false
    }
    if ($doRemoveModel) { Say-Do "model packs and download caches in models\ WILL be deleted" } else { Say-Do "model packs in models\ will be kept" }
}
if (-not $Yes -and -not $DryRun -and -not $RemoveModel -and -not $KeepModel) {
    if (-not (Read-YesNo "Remove the Emerald in ${root}? [y/N]" $false)) { Write-Host "Cancelled. Nothing was changed."; if ($Pause) { Start-Sleep -Seconds 3 }; exit 0 }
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

# Only this folder's shortcuts, and dead ones: their script is gone, because that folder was moved or deleted.
$script:left = @()
function Remove-Shortcut([string]$Path, [string]$Base, [string]$Where) {
    $o = Get-LnkOwner $Path
    if ($o.Kind -notin "other", "else") { Remove-Safe $Path $Base; return }
    $script:left += Split-Path -Leaf $Path
    if ($o.Kind -eq "other") { Say-Ok "'$([IO.Path]::GetFileNameWithoutExtension($Path))' in the $Where belongs to the Emerald in $($o.Folder)$(if ($o.Away) { ' (its drive is not connected now)' }), left there" }
    else { Say-Ok "$Path runs something else, left there" }
}
$menuDir = Join-Path ([Environment]::GetFolderPath("Programs")) $StartMenuName
foreach ($n in "Start Emerald", "Stop Emerald", "Start DeskDive", "Uninstall Emerald") { Remove-Shortcut (Join-Path $menuDir "$n.lnk") $menuDir "Start Menu" }
if ((Test-Path -LiteralPath $menuDir) -and -not $DryRun) {
    $rest = @(Get-ChildItem -LiteralPath $menuDir -Force)
    if ($rest.Count -eq 0) {
        Assert-Inside $menuDir ([Environment]::GetFolderPath("Programs"))
        Remove-Item -LiteralPath $menuDir -Force
        Say-Ok "removed folder $menuDir"
    } elseif (@($rest | Where-Object { $_.Name -notin $script:left }).Count -gt 0) {
        Say-Warn "left $menuDir because it holds other files"
    }
}
$startupDir = Get-StartupFolder
Remove-Shortcut (Join-Path $startupDir "Start $StartMenuName.lnk") $startupDir "Startup folder"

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

$pictures = Remove-OldPictures 0 -DryRun:$DryRun
if ($pictures -and $DryRun) { Say-Dry "delete $pictures" } elseif ($pictures) { Say-Ok "removed $pictures" }

# State folder last (holds the uv copy and the install record).
Remove-Safe $script:StateDir $root -Recurse

Write-Host ""
if ($DryRun) { Write-Host "Dry run finished. Nothing was changed." }
else { Write-Host "Emerald is uninstalled. The folder $root is still there; delete it when you want." }
# What this script leaves outside the folder: other programs may use it.
function Write-Left([string]$Path, [string[]]$What) {
    Write-Host "  $Path" -NoNewline
    if (Test-Path -LiteralPath $Path) {
        $sum = [double](Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        Write-Host $(if ($sum -ge 1GB) { " ({0:N1} GB now)" -f ($sum / 1GB) } else { " ({0:N0} MB now)" -f [Math]::Ceiling($sum / 1MB) }) -NoNewline
    }
    Write-Host ""
    foreach ($l in $What) { Write-Host "    $l" }
}
Write-Host "Left outside this folder:"
Write-Left (Join-Path $env:USERPROFILE ".cache\basalt") @("engine logs and conversations kept on disk, for every Emerald or Basalt folder of this user. If you use no other", "one, delete it by hand.")
Write-Left (Join-Path $env:USERPROFILE ".config\deskdive") @("DeskDive's own state (history, usage, recordings), if DeskDive ever ran. Other programs that use DeskDive share it.")
# uv's own places: the packages it keeps for the next environment, and the Python it downloads when the computer has none
$uvCache = if ($env:UV_CACHE_DIR) { $env:UV_CACHE_DIR } else { Join-Path $env:LOCALAPPDATA "uv\cache" }
$uvPython = if ($env:UV_PYTHON_INSTALL_DIR) { $env:UV_PYTHON_INSTALL_DIR } else { Join-Path $env:APPDATA "uv\python" }
if (Test-Path -LiteralPath $uvCache) { Write-Left $uvCache @("Python packages that uv downloaded, for Emerald and for every other program that uses uv. If you use uv for nothing", "else, delete it by hand.") }
if (Test-Path -LiteralPath $uvPython) { Write-Left $uvPython @("the Python versions that uv downloaded. Other programs may run on them: delete it only if you use uv for nothing else.") }
if ($Pause) { Read-Host "Press Enter to close" }
exit 0
