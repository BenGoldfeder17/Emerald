# install-helper.ps1 - the helper model that a pack takes in (Cascade-3's: common.ps1, Helper): a small second model that
# proposes the next words, which the first one checks. Dot-sourced by install.ps1 after install-lib.ps1; ASCII only, Windows
# PowerShell 5.1. It reads install.ps1's variables: $modelsDir, $root, $venvPy, $served, $targets, $picks, $DryRun, $NoHelper.
#
# It is fetched from its author's page and written into the pack by tools\convert\convert.py, as the last step of a run: whatever
# goes wrong or is cut off there, the rest of the installation is complete, and the pack is a whole model without it. So a
# failure here is said and is never the installation's.
#   A pack that has another hard link (-Source -Link, an update from 1.2.0) is never changed: 1.2.0's installer would take it for
#   a damaged one. This folder then gets a copy of its own, which takes the link's place when it is finished and checked.
#   Otherwise it is written in place. The converter first keeps what it replaces in .cascade3-helper\undo, and until the folder is
#   gone the next run knows that this one was cut off, and puts the pack back (Restore-CutPack). A pack that was cut off at any
#   moment still loads: the engine goes by its header, which is replaced last, with one write.
$script:helperDir = Join-Path $modelsDir ".cascade3-helper"      # the two downloaded files, and undo\
$script:helperUndo = Join-Path $script:helperDir "undo"
$script:helperNote = ""                                         # why it is missing, for the last screen
$script:helperSpare = [int64](64MB)                              # undo\ and the pack's new list of tensors

# How many names (hard links) a file has, and a rename onto a file that is there, in one step.
$script:FileCode = @"
using System; using System.ComponentModel; using System.IO; using System.Runtime.InteropServices; using Microsoft.Win32.SafeHandles;
public static class EmeraldFile {
    [StructLayout(LayoutKind.Sequential)] struct Info { public uint Attributes, C1, C2, A1, A2, W1, W2, Volume, SizeHigh, SizeLow, Links, IdHigh, IdLow; }
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetFileInformationByHandle(SafeFileHandle file, out Info info);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool MoveFileExW(string from, string to, uint flags);
    public static int Links(string path) {
        using (var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete)) {
            Info i; if (!GetFileInformationByHandle(f.SafeFileHandle, out i)) throw new Win32Exception(Marshal.GetLastWin32Error());
            return (int) i.Links;
        }
    }
    public static string Id(string path) {
        using (var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete)) {
            Info i; if (!GetFileInformationByHandle(f.SafeFileHandle, out i)) throw new Win32Exception(Marshal.GetLastWin32Error());
            return i.Volume + ":" + i.IdHigh + ":" + i.IdLow;
        }
    }
    public static void Replace(string from, string to) { if (!MoveFileExW(from, to, 1 | 8)) throw new Win32Exception(Marshal.GetLastWin32Error()); }
}
"@
function Initialize-FileCode { if (-not ("EmeraldFile" -as [type])) { Add-Type -TypeDefinition $script:FileCode } }
# Whether a pack may be used by another folder as well. When Windows does not tell, it counts as shared.
function Test-SharedPack([string]$Path) {
    try { Initialize-FileCode; return ([EmeraldFile]::Links($Path) -ne 1) } catch { return $true }
}
# Which file a path names, the same for each of its hard links and behind a linked folder; "" when Windows does not tell.
function Get-FileId([string]$Path) { try { Initialize-FileCode; return [EmeraldFile]::Id($Path) } catch { return "" } }
# Who uses the pack, in words, or "". The engine lets others write to a pack it has open, so Windows would not refuse it: asked are
# every Emerald server that runs, of this folder or another, because one whose model is unloaded after a pause has the pack closed
# and opens it with the next request, and the file itself (no program may have it open). In doubt the pack counts as used.
$script:packPatience = 30      # seconds: a virus scanner reads a file that was just written
function Get-PackUser([string]$Path) {
    $server = Get-PackServer $Path
    if ($server) { return $server }
    $clock = [Diagnostics.Stopwatch]::StartNew(); $said = $false
    while ($true) {
        try { [IO.File]::Open($Path, "Open", "Read", "None").Close(); return "" } catch { }
        if ($clock.Elapsed.TotalSeconds -ge $script:packPatience) { return "a program has the pack open, an Emerald or perhaps a virus scanner" }
        if (-not $said -and $clock.Elapsed.TotalSeconds -ge 3) { $said = $true; Say-Do "waiting for a program that has the pack open (up to $($script:packPatience) s)" }
        Start-Sleep -Milliseconds 400
    }
}
function Get-PackServer([string]$Path) {
    try { $all = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.Name -like "basalt*.exe" -or $_.CommandLine -match '\sserve\.server\s' }) }
    catch {
        if (@(Get-Process -Name "basalt*" -ErrorAction SilentlyContinue).Count -gt 0) { return "an Emerald is running, and Windows does not say with which models" }
        return ""
    }
    $id = Get-FileId $Path
    foreach ($p in $all) {
        $doubt = "an Emerald server is running (pid $($p.ProcessId)), and its models could not be found out"
        if (-not $p.CommandLine) {      # another user's, or one that has just ended
            if ((Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue) -ne $null) { return $doubt } else { continue }
        }
        if ($p.CommandLine -notmatch '\sserve(\s|$)|\s--serve(\s|$)|\sserve\.server(\s|$)') { continue }      # doctor and its like: over in a moment
        $words = @([regex]::Matches($p.CommandLine, '"([^"]*)"|\S+') | ForEach-Object { if ($_.Value.StartsWith('"')) { $_.Groups[1].Value } else { $_.Value } })
        $own = ""      # the server works in its own folder: basalt.exe is in bin\ there
        foreach ($w in @($p.ExecutablePath) + $words) { if ($w -match '^(.+)[\\/]bin[\\/]basalt[^\\/]*\.exe$') { $own = $Matches[1]; break } }
        $packs = @(); $unknown = $false
        foreach ($w in $words) {
            $w = $w -replace '^--?[a-z-]+=', ''
            if ($w -match '\.basalt$') { $packs += @(, @($w, "")) }
            elseif ($w -match '\.json$') {
                $file = @(Get-Places $w $own "" | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })[0]
                if (-not $file) { $unknown = $true; continue }
                try { $in = @([regex]::Matches([IO.File]::ReadAllText($file), '"model"\s*:\s*("(?:[^"\\]|\\.)*")') | ForEach-Object { ConvertFrom-Json $_.Groups[1].Value }) } catch { $in = @() }
                if ($in.Count -eq 0) { $unknown = $true }
                foreach ($x in $in) { $packs += @(, @($x, (Split-Path -Parent $file))) }
            }
        }
        foreach ($x in $packs) {
            foreach ($f in (Get-Places $x[0] $own $x[1])) {
                if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { continue }
                if ($f -ieq $Path -or ($id -and (Get-FileId $f) -eq $id)) { return "an Emerald is running that serves this pack (pid $($p.ProcessId)$(if ($own) { ", in $own" }))" }
            }
        }
        if ($unknown -or $packs.Count -eq 0) { return $doubt }
    }
    return ""
}
# Where a path in a server's command line or configuration can be.
function Get-Places([string]$Name, [string]$Own, [string]$Beside) {
    if ($Name.StartsWith("~")) { $Name = $env:USERPROFILE + $Name.Substring(1) }
    try {
        if ([IO.Path]::IsPathRooted($Name)) { return @([IO.Path]::GetFullPath($Name)) }
        return @(foreach ($d in $Own, $Beside) { if ($d) { [IO.Path]::GetFullPath((Join-Path $d $Name)) } })
    } catch { return @() }
}
function Get-HelperCopy([string]$Dest) { return $Dest + ".helper.copying" }
function Test-HelperCut([string]$Dest, $Model) {      # an earlier run was cut off while it wrote into the pack
    if ($Model.Helper -eq $null -or -not (Test-Path -LiteralPath $Dest -PathType Leaf)) { return $false }
    return ((Test-Path -LiteralPath (Join-Path $script:helperUndo "header.bin")) -and (Test-Path -LiteralPath (Join-Path $script:helperUndo "meta.bin")))
}
function Remove-HelperItem([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return }
    Assert-Inside $Path $modelsDir
    Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
}
# One installer at a time works on the helper. The lock is a file in its folder, which goes when it is closed; $null when another
# installer has it. Whoever changes anything there or in the pack has it first.
function Open-HelperLock {
    if (-not (Test-Path -LiteralPath $script:helperDir)) { New-Item -ItemType Directory -Force $script:helperDir | Out-Null }
    try { return (New-Object IO.FileStream((Join-Path $script:helperDir "lock"), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None, 4096, [IO.FileOptions]::DeleteOnClose)) } catch { return $null }
}
function Close-HelperLock($Lock) {      # and the folder, when nothing is left in it
    $Lock.Close()
    try { [IO.Directory]::Delete($script:helperDir) } catch { }
}
function Clear-HelperDir([string]$Dest) {      # all of it but the lock
    Remove-HelperRest $Dest
    foreach ($f in @(Get-ChildItem -LiteralPath $script:helperDir -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne "lock" })) { Remove-HelperItem $f.FullName }
}
$script:otherInstaller = "another installer is adding it at this moment; let it finish"
# What a run that was cut off left and the next one does not go on with: a copy that is not finished, and the converter's own file.
function Remove-HelperRest([string]$Dest) {
    Remove-HelperItem (Get-HelperCopy $Dest)
    Remove-HelperItem (Join-Path $script:helperDir "undo-copy")
    foreach ($f in @(Get-ChildItem -LiteralPath $modelsDir -Filter ".dflash2-*.bin" -File -Force -ErrorAction SilentlyContinue)) { Remove-HelperItem $f.FullName }
}

# Somebody ran the installer and added no model ("none", the default then): the packs are not looked at, but for one that lacks
# its helper model. With -SkipModel on the command line nothing is added.
function Test-HelperDue([string]$Dest, $Model) {
    if (-not $modelsAsked -or $NoHelper -or $Model.Helper -eq $null -or $Model.Hashes.Count -eq 0 -or -not (Test-Path -LiteralPath $Dest -PathType Leaf)) { return $false }
    return ((Test-HelperCut $Dest $Model) -or (Get-Item -LiteralPath $Dest).Length -eq $Model.Size)
}

# ---------------------------------------------------------------- step 1: what is to do, and its disk space
# Sets $Item.Helper for an item of the plan: "" (nothing to do), "add" (into the pack), "copy" (into a copy, because the pack is
# shared), "off" (-NoHelper), "folder" (models\ is a link to another folder, and nobody picked the model), and later "room".
# HelperBytes is what it takes on the drive at its fullest.
function Set-HelperWay($Item) {
    $m = $Item.Model; $h = $m.Helper; $act = $Item.Action
    $Item.Helper = ""; $Item.HelperBytes = [int64]0
    if ($h -eq $null -or $m.Hashes.Count -eq 0 -or $act -notin "verified", "unchecked", "cut", "link", "copy", "convert") { return }
    if ($act -ne "convert") {
        $from = if ($act -in "link", "copy") { $Item.Src } else { $Item.Dest }
        if ($act -ne "cut" -and (Test-HasHelper $from $m)) { return }      # it is in there
    }
    if ($NoHelper) { $Item.Helper = "off"; return }
    $here = $act -in "verified", "unchecked", "cut"
    if ($here -and (Test-ModelsIsLink) -and -not $picks.Contains($m)) { $Item.Helper = "folder"; return }
    $shared = $act -eq "link" -or ($here -and (Test-SharedPack $Item.Dest))
    $Item.Helper = if ($shared) { "copy" } else { "add" }
    # the checkpoint of a new Cascade-3 is gone by then, and gave back far more than this takes
    if ($act -eq "convert" -and -not (Test-PackSize ($Item.Dest + ".part") $m)) { return }
    $Item.HelperBytes = Get-HelperBytes $m $Item.Dest $shared
}
function Test-ModelsIsLink { return ((Test-Path -LiteralPath $modelsDir) -and [bool]((Get-Item -LiteralPath $modelsDir -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) }
# What is still to download, the converter's own file and the pack's growth, and the copy; less what is there already.
function Get-HelperBytes($Model, [string]$Dest, [bool]$Shared) {
    $h = $Model.Helper; $bytes = 2 * ($h.Packs[0].Size - $Model.Size) + $script:helperSpare
    foreach ($f in $h.Files) {
        $have = [int64]0
        foreach ($p in $f.Name, ($f.Name + ".part")) { $p = Join-Path $script:helperDir $p; if (Test-Path -LiteralPath $p) { $have = [Math]::Max($have, [int64](Get-Item -LiteralPath $p).Length) } }
        $bytes += [Math]::Max([int64]0, $f.Size - $have)
    }
    if ($Shared) { $bytes += $Model.Size }
    $left = Get-HelperCopy $Dest
    if (Test-Path -LiteralPath $left) { $bytes = [Math]::Max([int64]0, $bytes - [int64](Get-Item -LiteralPath $left).Length) }
    return [int64]$bytes
}
# The plan as a whole: the room for it after everything else, a line that names the helper, and what it needs when it has to
# wait. $OtherBytes: what else goes into the models' place. Returns the bytes it takes on the drive of this folder.
function Show-HelperPlan($Plan, [int64]$OtherBytes) {
    $sum = [int64]0
    foreach ($item in $Plan) {
        Set-HelperWay $item
        $m = $item.Model; $h = $m.Helper
        if ($h -eq $null) { continue }
        if ($item.Helper -in "add", "copy" -and $item.HelperBytes -gt 0) {
            $place = Get-ModelsPlace; $free = Get-FreeBytes $place
            $sameDrive = [IO.Path]::GetPathRoot($place) -ieq [IO.Path]::GetPathRoot($root)
            if ($free -ne $null -and $free - $OtherBytes -lt $item.HelperBytes) {
                Set-HelperNote $m ("adding it needs {0} of free disk space{1}{2}, and {3} are left" -f (Format-Size $item.HelperBytes), $(if ($item.Helper -eq "copy") { ", because the pack is shared with another folder and is not changed there: this folder needs a copy of its own" }),
                    $(if ($OtherBytes -gt 0) { " beside what this run and the first start take" }), (Format-Size ([Math]::Max([int64]0, $free - $OtherBytes))))
                $item.Helper = "room"; $item.HelperBytes = [int64]0
                continue
            }
        }
        if ($item.Helper -in "add", "copy") {
            Say-Ok "$($m.Alias) gets a helper model, which $($h.Gain): $($h.By)'s $($h.Name), a download of $(Format-Size (Get-HelperDownload $h)), under the $($h.License) license as well. To leave it out: -NoHelper"
            if ($item.Helper -eq "copy") { Say-Ok "  its pack is shared with another folder (a hard link) and is not changed there: this folder gets a copy of its own ($(Format-Size $h.Packs[0].Size))" }
            if ($item.HelperBytes -gt 0) {
                if ($sameDrive) { $sum += $item.HelperBytes }
                else { Say-Ok "  it needs $(Format-Size $item.HelperBytes) on the drive of the models, $([IO.Path]::GetPathRoot($place))$(if ($free -ne $null) { ", where $(Format-Size $free) are free" })" }
            }
        } elseif ($item.Helper -eq "folder") {
            Say "note" "models\ is a link to another folder, so $($m.Alias)'s pack stays without the helper model that $($h.Gain): another Emerald may use the same pack, and version 1.2.0 would take the changed one for damaged. To add it all the same: $(Get-InstallCommand "-Models $($m.Key)")"
        } elseif ($item.Helper -eq "off") {
            Say-Ok "$($m.Alias) stays without its helper model (-NoHelper). The next run without -NoHelper adds it."
        }
        if ($NoHelper -and (Test-HasHelper $item.Dest $m)) {
            Say "note" "the helper model is in $($m.Alias)'s pack already; -NoHelper does not take it out. `"spec`": 0 in the model's entry in basalt_config.json turns it off."
        }
    }
    return $sum
}
# A question of the advanced settings, for a model that would get one.
function Read-HelperAnswer {
    if ($NoHelper) { return }
    foreach ($s in $targets) {
        $h = $s.Model.Helper
        if ($h -eq $null -or (Test-HasHelper $s.Path $s.Model)) { continue }
        Write-Host "  A helper model proposes $(Get-ServedName $s)'s next words, which $($h.Gain) and leaves the text the same:"
        Write-Host "  $($h.By)'s $($h.Name), a download of $(Format-Size (Get-HelperDownload $h))."
        if (-not (Read-YesNo "Add the helper model to $(Get-ServedName $s)? [Y/n]" $true)) { $script:NoHelper = $true }
    }
}
function Get-HelperDownload($Helper) { $n = [int64]0; foreach ($f in $Helper.Files) { $n += $f.Size }; return $n }
function Format-Size([double]$Bytes) { return "{0:N1} GB" -f ($Bytes / 1e9) }      # as the list of models gives sizes
# The model works without it: the reason, and how to get it, now and on the last screen.
function Set-HelperNote($Model, [string]$Why) {
    $script:helperNote = "$($Model.Alias) works, without its helper model: $Why. New text is slower without it. To add it, run the installer again; it goes on from here and does not download or convert $($Model.Alias) again."
    Say-Warn $script:helperNote
}

# ---------------------------------------------------------------- the converter
# Runs tools\convert\convert.py and returns its exit code. It prints the pack's path, whose letters the console's code page may lack.
# It works for a minute before it writes, so the number of links is asked once more there, at the write itself.
function Invoke-PackConverter([string[]]$ArgList) {
    $boot = @"
import os, runpy, sys
for s in (sys.stdout, sys.stderr): s.reconfigure(errors='backslashreplace')
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.dirname(sys.argv[0])))
import model_file
append = model_file.append_section
def append_alone(path, *a, **k):
    if os.stat(path).st_nlink != 1: raise ValueError('another folder has got the same pack meanwhile (a hard link), so it is not changed')
    return append(path, *a, **k)
model_file.append_section = append_alone
runpy.run_path(sys.argv[0], run_name='__main__')
"@
    & $venvPy -I -c $boot (Join-Path $root "tools\convert\convert.py") $ArgList | Out-Host
    return $LASTEXITCODE
}
# The SHA-256 of a file, or a plain sentence as the error when it cannot be read now. Nothing is deleted then.
function Get-HelperHash([string]$Path, $Model = $null) { try { return (Get-LargeFileSha256 $Path) } catch { throw (Get-ReadFault $Path $Model $_.Exception) } }
# The SHA-256 of a pack when it is one of this model's, else "".
function Get-GoodPackHash([string]$Path, $Model) {
    if (-not (Test-PackSize $Path $Model)) { return "" }
    Say-Do "checking the pack's SHA-256, about a minute"
    $got = Get-HelperHash $Path $Model
    if ((Get-PackHashes $Model) -contains $got) { return $got }
    return ""
}

# A pack that is looked at only for its helper model (Test-HelperDue): a wrong one is said and left where it is.
function Confirm-DuePack([string]$Dest, $Model) {
    [void](Test-PackHeader $Dest $Model)
    try { $got = Get-GoodPackHash $Dest $Model } catch { Stop-Install $_.Exception.Message }
    if ($got) { Save-VerifiedStamp $Dest $got; Say-Ok "verified: the SHA-256 is the pinned one ($got)" }
    else { Say-Warn "the file in models\ is not the pinned pack, so nothing is added to it, and it stays as it is. To replace it: $(Get-InstallCommand "-Models $($Model.Key)")" }
}
# A pack that an earlier run was writing the helper into when it was cut off. True when the pack is a good one afterwards.
# -Locked: the caller has the lock.
function Restore-CutPack([string]$Dest, $Model, [string]$Why = "an earlier run was cut off while it added it", [switch]$Locked) {
    $lock = $null
    if (-not $Locked) {
        $lock = Open-HelperLock
        if ($lock -eq $null) { Set-HelperNote $Model $script:otherInstaller; return $false }
    }
    try { return (Restore-CutPackNow $Dest $Model $Why) }
    catch { Set-HelperNote $Model "$Why. The pack could not be put in order now ($($_.Exception.GetBaseException().Message.TrimEnd('. ')))"; return $false }
    finally { if ($lock -ne $null) { Close-HelperLock $lock } }
}
function Restore-CutPackNow([string]$Dest, $Model, [string]$Why) {
    $good = Get-PackState $Dest $Model
    if ($good -eq "verified") { Remove-HelperItem $script:helperUndo; Say-Ok "already installed and verified in models\"; return $true }      # it was not touched, or was finished, by another installer too
    if (Test-HasHelper $Dest $Model) {
        $got = Get-GoodPackHash $Dest $Model
        if ($got) { Save-VerifiedStamp $Dest $got; Remove-HelperItem $script:helperUndo; Say-Ok "an earlier run had finished writing the helper model into the pack ($got)"; return $true }
    }
    if (-not (Test-HelperCut $Dest $Model)) { Set-HelperNote $Model "$Why. The pack is not the expected one"; return $false }
    $user = Get-PackUser $Dest
    if ($user) { Set-HelperNote $Model "$Why. The pack could not be put back as it was, because $user. Stop Emerald first"; return $false }
    if (-not (Test-SharedPack $Dest)) {      # never into a pack that another folder uses, not even its own old bytes
        Say-Do "the helper model is not completely in the pack: putting the pack back as it was"
        [void](Invoke-PackConverter @("--into", $Dest, "--undo-dir", $script:helperUndo, "--roll-back"))
    }
    $got = Get-GoodPackHash $Dest $Model
    if ($got) { Save-VerifiedStamp $Dest $got; Remove-HelperItem $script:helperUndo; Say-Ok "the pack is as it was ($got)"; return $true }
    Set-HelperNote $Model "$Why. The pack could not be put back as it was: if $($Model.Alias) does not load, delete $Dest and $($script:helperDir), and pick the model again"
    return $false
}

# ---------------------------------------------------------------- step 8: fetching it and writing it into the pack
function Save-HelperFile($Helper, $File) {
    $dest = Join-Path $script:helperDir $File.Name; $part = $dest + ".part"
    if (Test-Path -LiteralPath $dest) {
        if ((Get-Item -LiteralPath $dest).Length -eq $File.Size -and (Get-HelperHash $dest) -eq $File.Hash) { Say-Ok "$($File.Name) is already here and has the pinned SHA-256"; return }
        Remove-Item -LiteralPath $dest -Force
    }
    $hash = @{}
    try { Get-Download "$($script:HubUrl)/$($Helper.Repo)/resolve/$($Helper.Revision)/$($File.Name)" $dest $File.Size -KeepPart -HashOut $hash }
    catch {
        if ($script:ProxyRefused -or $script:CertRefused -or $script:PageAnswered) { throw }
        if ((Test-Path -LiteralPath $part) -and (Get-Item -LiteralPath $part).Length -gt 0) { throw "its download was cut off ($($_.Exception.Message)); what arrived is kept" }
        Say-Warn "direct download failed ($($_.Exception.Message)); trying huggingface_hub"
        if ((Save-FromHub $Helper.Repo $File.Name $Helper.Revision $part) -ne 0) {
            if ($script:ProxyRefused) { throw (Get-ProxyAdvice) }
            throw "it could not be downloaded; the reason is above"
        }
        $hash = @{}
    }
    $got = if ($hash["sha256"]) { [string]$hash["sha256"] } else { Get-HelperHash $part }
    if ($got -ne $File.Hash) {
        Remove-Item -LiteralPath $part -Force
        throw "the downloaded $($File.Name) has SHA-256 $got, which is not the pinned one. It was deleted and not used"
    }
    Move-Item -LiteralPath $part -Destination $dest
}

# Whether the pack may be worked on now: throws when it may not, and returns whether it is shared. Asked before the download, which
# can take an hour, and again directly before the pack is copied or written.
function Assert-PackReady([string]$Dest, $Model) {
    if ((Get-Item -LiteralPath $Dest).IsReadOnly) { throw "the pack is marked read-only. Take that away in the file's properties" }
    $user = Get-PackUser $Dest
    if ($user) { throw "$user. Stop Emerald first" }
    $shared = Test-SharedPack $Dest
    $need = Get-HelperBytes $Model $Dest $shared; $free = Get-FreeBytes (Get-ModelsPlace)
    if ($free -ne $null -and $free -lt $need) { throw "adding it needs $(Format-Size $need) of free disk space$(if ($shared) { " (the pack is shared with another folder and is not changed there, so this folder needs a copy of its own)" }), and $(Format-Size $free) are free" }
    return $shared
}
# One pack. Everything that fails in here ends in Set-HelperNote, with the pack as it was before.
function Add-Helper($Item) {
    $m = $Item.Model; $h = $m.Helper; $dest = $Item.Dest
    if ($h -ne $null -and -not $DryRun -and (Test-Path -LiteralPath $script:helperDir)) {      # it is in the pack, or not wanted: its files can go
        if ((Get-PackState $dest $m) -eq "verified" -and ($Item.Helper -eq "off" -or (Test-HasHelper $dest $m))) {
            $lock = Open-HelperLock
            if ($lock -ne $null) { Clear-HelperDir $dest; Close-HelperLock $lock }
        }
    }
    if ($Item.Helper -notin "add", "copy") { return }
    if (-not $DryRun -and ((Get-PackState $dest $m) -ne "verified" -or (Test-HasHelper $dest $m))) { return }      # it has it by now, or the pack could not be put in order (said above)
    Write-Host ""
    Write-Host "Step 8: the helper model of $($m.Alias)" -ForegroundColor Cyan
    if ($DryRun) {
        Say-Dry "download $($h.Repo) @ $($h.Revision.Substring(0,8)) ($(Format-Size (Get-HelperDownload $h))), check its SHA-256 and write it into $(if ($Item.Helper -eq "copy") { "a copy of $dest ($(Format-Size $h.Packs[0].Size)), which then takes the place of the link" } else { $dest }) with tools\convert\convert.py"
        return
    }
    Write-Host "  Everything else is in place. If this is cut off, $($m.Alias) works without it, and the next run goes on."
    $lock = Open-HelperLock
    if ($lock -eq $null) { Set-HelperNote $m $script:otherInstaller; return }
    try {
        if ((Get-PackState $dest $m) -ne "verified" -or (Test-HasHelper $dest $m)) {      # another installer worked on it until now
            if (Test-HelperCut $dest $m) { if (-not (Restore-CutPack $dest $m -Locked)) { return } }
            if (Test-HasHelper $dest $m) { Clear-HelperDir $dest; Say-Ok "another installer has added it meanwhile"; return }
        }
        $why = ""
        try { Add-HelperNow $m $dest } catch { $why = $_.Exception.Message.TrimEnd('. ') }
        if (-not $why) { Clear-HelperDir $dest; return }
        Remove-HelperRest $dest
        if (Test-HelperCut $dest $m) { if (-not (Restore-CutPack $dest $m $why -Locked)) { return } }
        else { Remove-HelperItem $script:helperUndo }
        Set-HelperNote $m $why
    } finally { Close-HelperLock $lock }
}
function Add-HelperNow($Model, [string]$Dest) {
    $m = $Model; $h = $m.Helper; $copy = Get-HelperCopy $Dest
    try { Initialize-FileCode } catch { throw "this computer does not let the installer find out whether another folder shares the pack" }
    Remove-HelperRest $Dest
    [void](Assert-PackReady $Dest $m)
    Say-Do "downloading $($h.Name) from $($h.By)'s page on Hugging Face ($(Format-Size (Get-HelperDownload $h)), goes on where it stopped)"
    Start-Awake      # also when its files are here from a cut-off run: the pack is still to be written
    foreach ($f in $h.Files) { Save-HelperFile $h $f }
    Say-Ok "the helper model has the pinned SHA-256"
    Remove-HelperItem $script:helperUndo      # an unfinished one, of a run that had not touched the pack yet
    $shared = Assert-PackReady $Dest $m
    if ($shared) {
        Say-Do "copying the pack ($(Format-Size $m.Size)): it is shared with another folder and stays as it is there"
        Copy-Item -LiteralPath $Dest -Destination $copy -Force
        $undo = Join-Path $script:helperDir "undo-copy"; $into = $copy
    } else { $undo = $script:helperUndo; $into = $Dest }
    Say-Do "writing the helper model into the pack, about a minute"
    $rc = Invoke-PackConverter @("--drafter", $script:helperDir, "--into", $into, "--undo-dir", $undo)
    if ($rc -ne 0) { throw "writing it into the pack failed (converter exit code $rc); the reason is above" }
    $got = Get-GoodPackHash $into $m
    if ($got -ne $h.Packs[0].Hash) { throw "the pack with it is not the expected one, so it was not used" }
    if ($shared) {
        for ($i = 0; ; $i++) { try { [EmeraldFile]::Replace($copy, $Dest); break } catch { if ($i -ge 10) { throw "the finished copy could not take the pack's place ($($_.Exception.GetBaseException().Message)). Stop Emerald first" }; Start-Sleep -Milliseconds 500 } }
    }
    Save-VerifiedStamp $Dest $got
    Say-Ok "$($m.Alias) has its helper model now; the pack's SHA-256 is the pinned one ($got)"
}
# The last screen.
function Show-HelperResult {
    if ($script:helperNote) { Write-Host ""; Write-Host $script:helperNote -ForegroundColor Yellow; return }
    foreach ($s in $served) {
        if ($s.Model -eq $null -or -not (Test-HasHelper $s.Path $s.Model)) { continue }
        Write-Host ""
        Write-Host "$($s.Model.Alias) works with a helper model, $($s.Model.Helper.By)'s $($s.Model.Helper.Name) ($($s.Model.Helper.License))."
    }
}
