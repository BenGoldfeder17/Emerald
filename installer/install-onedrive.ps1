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

# Where a link leads; "" when $Path is none, or one to a volume that has no letter.
function Get-LinkTarget([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    if ($item -eq $null -or -not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or -not $item.Target) { return "" }
    $to = [string](@($item.Target)[0])
    if ($to -like "Volume{*") { return "" }
    if ($to -like "UNC\*") { return "\" + $to.Substring(3) }
    if ($to -notmatch '^([A-Za-z]:|\\\\)') {      # a symbolic link relative to the folder it is in
        $from = [IO.Path]::GetDirectoryName($Path)
        if ($to.StartsWith("\")) { return [IO.Path]::GetFullPath([IO.Path]::GetPathRoot($from) + $to.TrimStart('\')) }
        return [IO.Path]::GetFullPath([IO.Path]::Combine($from, $to))
    }
    return $to
}
# Where the models really are: behind models\ when that is a link to another folder. A link to a volume that has no
# letter keeps the name models\, so that it is judged by this folder's drive.
function Get-ModelsPlace { $to = Get-LinkTarget $modelsDir; if ($to) { return $to }; return $modelsDir }
# A folder's path without links: the folder itself or one above it can be one. Get-Download (common.ps1) uses it too. Not Join-Path, which wants the drive to be there.
function Get-RealFolder([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    for ($i = 0; $i -lt 16; $i++) {      # two links can lead to each other
        $at = $full; $below = ""; $to = Get-LinkTarget $at
        while (-not $to) {
            $up = [IO.Path]::GetDirectoryName($at)
            if (-not $up) { return $full }
            $below = [IO.Path]::Combine([IO.Path]::GetFileName($at), $below); $at = $up; $to = Get-LinkTarget $at
        }
        $full = [IO.Path]::Combine($to, $below)
    }
    return $full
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
    if (-not (Read-YesNo "[y/N]" $false)) { $script:fatal = $true }
}
