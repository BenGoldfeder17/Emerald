# install-onedrive.ps1 - step 1 of install.ps1: whether the models would lie in a folder that OneDrive synchronizes.
# Dot-sourced after install-lib.ps1; ASCII only, Windows PowerShell 5.1. It reads install.ps1's variables: $root,
# $modelsDir, $modelPlan, $DryRun, $NonInteractive, $IgnoreChecks; and sets $script:fatal. The folders are a fact of
# common.ps1 (Get-SyncedFolders).

# The one of $Folders that $Path is, or is inside of; $null when none. By where both really are: the profile, OneDrive's folder or
# this one can be reached through a link. The folder is returned as it was given, because the user knows it by that name.
function Get-SyncedParent([string]$Path, $Folders) {
    $p = (Get-RealFolder $Path).TrimEnd('\') + '\'
    foreach ($f in $Folders) {
        if (-not $f) { continue }
        $real = try { Get-RealFolder $f } catch { $f }
        if ($p.StartsWith($real.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) { return $f }
    }
    return $null
}

# Resolves a Windows Volume{guid}\ target to its drive-letter mount path (e.g. D:\) when one exists, else "".
$script:VolumeCode = @"
using System; using System.Runtime.InteropServices;
public static class EmeraldVolume {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool GetVolumePathNamesForVolumeNameW(string volumeName, char[] buffer, uint len, out uint retLen);
    public static string Letter(string volName) {
        uint need = 0; var buf = new char[1024];
        if (!GetVolumePathNamesForVolumeNameW(volName, buf, (uint) buf.Length, out need)) {
            if (Marshal.GetLastWin32Error() != 234 || need == 0) return "";
            buf = new char[need];
            if (!GetVolumePathNamesForVolumeNameW(volName, buf, (uint) buf.Length, out need)) return "";
        }
        foreach (string p in new string(buf, 0, (int) Math.Min(need, (uint) buf.Length)).Split('\0')) {
            if (p.Length == 3 && char.IsLetter(p[0]) && p[1] == ':' && p[2] == '\\') return p;
        }
        return "";
    }
}
"@
function Get-VolumeLetterPath([string]$VolumeName) {
    try {
        if (-not ("EmeraldVolume" -as [type])) { Add-Type -TypeDefinition $script:VolumeCode }
        return [EmeraldVolume]::Letter($VolumeName)
    } catch { return "" }
}

# Where a link leads; "" when $Path is none, or one to a volume that has no letter.
function Get-LinkTarget([string]$Path) {
    $clean = if ($Path.Length -gt 3 -and -not $Path.EndsWith(':\')) { $Path.TrimEnd('\') } else { $Path }
    $item = Get-Item -LiteralPath $clean -Force -ErrorAction SilentlyContinue
    if ($item -eq $null -or -not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or -not $item.Target) { return "" }
    $to = [string](@($item.Target)[0])
    if ($to -match '^(?:\\\\\?\\)?(Volume\{[^\\}]+\})(.*)$') {
        $letter = Get-VolumeLetterPath ("\\?\" + $Matches[1] + "\")
        if (-not $letter) { return "" }
        $rest = $Matches[2].TrimStart('\')
        return $(if ($rest) { [IO.Path]::Combine($letter, $rest) } else { $letter })
    }
    if ($to -like "\\?\UNC\*") { return "\" + $to.Substring(7) }
    if ($to -match '^\\\\\?\\([A-Za-z]:.*)$') { return $Matches[1] }
    if ($to -like "UNC\*") { return "\" + $to.Substring(3) }
    if ($to -notmatch '^([A-Za-z]:|\\\\)') {      # a symbolic link relative to the folder it is in
        $from = [IO.Path]::GetDirectoryName($clean)
        if (-not $from) { return "" }
        if ($to.StartsWith("\")) { return [IO.Path]::GetFullPath([IO.Path]::GetPathRoot($from) + $to.TrimStart('\')) }
        return [IO.Path]::GetFullPath([IO.Path]::Combine($from, $to))
    }
    return $to
}
# A folder's path without links: the folder itself, chained links, or one above it ($root) can be links.
# Get-Download (common.ps1) uses it too. Not Join-Path, which wants the drive to be there.
function Get-RealFolder([string]$Path) {
    $full = [IO.Path]::GetFullPath($Path)
    $seen = @{}
    for ($i = 0; $i -lt 16; $i++) {      # two links can lead to each other
        $key = $full.TrimEnd('\').ToLowerInvariant()
        if ($seen.ContainsKey($key)) { return $full }
        $seen[$key] = $true
        $at = if ($full.Length -gt 3 -and -not $full.EndsWith(':\')) { $full.TrimEnd('\') } else { $full }
        $below = ""; $to = Get-LinkTarget $at
        while (-not $to) {
            $up = [IO.Path]::GetDirectoryName($at)
            if (-not $up -or $up -ieq $at) { return $full }
            $leaf = [IO.Path]::GetFileName($at)
            $below = if ($below) { [IO.Path]::Combine($leaf, $below) } else { $leaf }
            $at = if ($up.Length -gt 3 -and -not $up.EndsWith(':\')) { $up.TrimEnd('\') } else { $up }
            $to = Get-LinkTarget $at
        }
        $next = if ($below) { [IO.Path]::Combine($to, $below) } else { $to }
        if ($next.TrimEnd('\') -ieq $full.TrimEnd('\')) { return $next }
        $full = $next
    }
    return $full
}
# Where the models really are: follows chained links on models\ and any linked parent of $root.
# A link to a volume that has no letter keeps the name models\, whose volume is checked directly.
function Get-ModelsPlace { return (Get-RealFolder $modelsDir) }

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
