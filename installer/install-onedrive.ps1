# install-onedrive.ps1 - step 1 of install.ps1: whether the models would lie in a folder that OneDrive synchronizes.
# Dot-sourced after install-lib.ps1; ASCII only, Windows PowerShell 5.1. It reads install.ps1's variables: $root,
# $modelsDir, $modelPlan, $DryRun, $NonInteractive, $IgnoreChecks; and sets $script:fatal. The folders are a fact of
# common.ps1 (Get-SyncedFolders).

# The one of $Folders that $Path is, or is inside of; $null when none.
function Get-SyncedParent([string]$Path, $Folders) {
    $p = $Path.TrimEnd('\') + '\'
    foreach ($f in $Folders) { if ($f -and $p.StartsWith($f.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { return $f } }
    return $null
}

# Where the models really are: behind models\ when that is a link to another folder.
function Get-ModelsPlace {
    $item = Get-Item -LiteralPath $modelsDir -Force -ErrorAction SilentlyContinue
    if ($item -ne $null -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -and $item.Target) { return [string](@($item.Target)[0]) }
    return $modelsDir
}

# A warning while the folder is synchronized, and a question before anything large is put there.
function Test-OneDrive($Facts) {
    if ($modelPlan.Count -eq 0) { return }
    $place = Get-ModelsPlace
    $synced = Get-SyncedParent $place $Facts.Synced
    if ($synced -eq $null) { return }
    Say-Warn "The models go into $place, which is inside the OneDrive folder $synced."
    Write-Host "       The models are large (19 to 59 GB each). OneDrive would upload them to your cloud storage, and can later"
    Write-Host "       take a file it has uploaded off this computer to free space: the model then has to come back before it loads."
    $better = @("$env:SystemDrive\Emerald", (Join-Path $env:LOCALAPPDATA "Emerald")) | Where-Object { (Get-SyncedParent $_ $Facts.Synced) -eq $null } | Select-Object -First 1
    if ($better) { Write-Host "       Better: move the whole Emerald folder to $better and run the installer there (Emerald stopped)." }
    else { Write-Host "       Better: move the whole Emerald folder to a place that OneDrive does not synchronize." }
    $large = @($modelPlan | Where-Object { $_.Action -in "download", "convert", "copy", "link" }).Count
    if ($large -eq 0 -or $NonInteractive -or $DryRun -or $IgnoreChecks) { return }
    Write-Host "Put the models here all the same?"      # on a line of its own: a redirected window shows no prompt
    if ([string](Read-Host "[y/N]") -notmatch '^\s*[yY]') { $script:fatal = $true }
}
