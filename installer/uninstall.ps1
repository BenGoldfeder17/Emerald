# uninstall.ps1 - removes what install.ps1 added: the Start Menu shortcuts, .venv, the downloaded uv and installer state
# (.emerald), and the two cuBLAS DLLs in bin\. Asks before deleting the model pack. Never deletes anything outside this
# folder and the Start Menu / Startup shortcuts it made. The Emerald folder itself stays; delete it by hand if you like.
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

Write-Host "This removes Emerald's shortcuts ('$StartMenuName' in the Start Menu), its Python environment, the downloaded uv and the cuBLAS DLLs."
$doRemoveModel = $false
$modelPath = Join-Path $root "models\$($script:ModelName)"
if (Test-Path -LiteralPath $modelPath) {
    if ($RemoveModel) { $doRemoveModel = $true }
    elseif ($KeepModel) { $doRemoveModel = $false }
    elseif ($Yes) { $doRemoveModel = $false }
    else {
        $a = Read-Host "Also delete the 34 GB model pack in models\ ? (If it is a link, only the link goes.) [y/N]"
        $doRemoveModel = ($a -match '^[yY]')
    }
    if ($doRemoveModel) { Say-Do "the model pack WILL be deleted" } else { Say-Do "the model pack will be kept" }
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

# Start Menu: only the three shortcuts we made, then the folder if that leaves it empty.
$menuDir = Join-Path ([Environment]::GetFolderPath("Programs")) $StartMenuName
foreach ($n in "Start Emerald", "Stop Emerald", "Uninstall Emerald") { Remove-Safe (Join-Path $menuDir "$n.lnk") $menuDir }
if ((Test-Path -LiteralPath $menuDir) -and -not $DryRun) {
    if (@(Get-ChildItem -LiteralPath $menuDir -Force).Count -eq 0) { Assert-Inside $menuDir ([Environment]::GetFolderPath("Programs")); Remove-Item -LiteralPath $menuDir -Force; Say-Ok "removed folder $menuDir" }
    else { Say-Warn "left $menuDir because it holds other files" }
}
$startupDir = [Environment]::GetFolderPath("Startup")
Remove-Safe (Join-Path $startupDir ("Start " + $StartMenuName + ".lnk")) $startupDir

foreach ($d in "cublas64_13.dll", "cublasLt64_13.dll") { Remove-Safe (Join-Path $root "bin\$d") (Join-Path $root "bin") }
Remove-Safe (Join-Path $root ".venv") $root -Recurse
if ($doRemoveModel) { Remove-Safe $modelPath (Join-Path $root "models") }

# State folder last (holds the uv copy and the install record). If this script is running from inside it, nothing here is.
Remove-Safe $script:StateDir $root -Recurse

Write-Host ""
Write-Host "Emerald is uninstalled. The folder $root is still there; delete it when you want."
if ($Pause) { Read-Host "Press Enter to close" }
exit 0

