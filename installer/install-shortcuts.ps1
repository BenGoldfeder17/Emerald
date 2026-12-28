# install-shortcuts.ps1 - the shortcuts in the Start Menu and the Startup folder: writing them, and telling whose one is
# (dot-sourced by install.ps1 and uninstall.ps1; ASCII only, Windows PowerShell 5.1). Reads $root; install.ps1's part also
# $exe, $deskdiveExe, $enableDeskDive, $StartMenuName, $Autostart and $DryRun.

function Get-LnkArguments($Def) { return ("-NoProfile -ExecutionPolicy Bypass -File `"{0}`"{1}" -f (Join-Path $PSScriptRoot $Def.Script), $Def.Extra) }
# Windows Script Host writes only the letters of this Windows' code page. With others in the folder's or the user's name it
# throws, or stores "?" for them; the shortcut is then written through the shell's own interface, which takes them all.
function Set-Lnk([string]$Path, $Def) {
    try {
        $sh = New-Object -ComObject WScript.Shell
        $l = $sh.CreateShortcut($Path)
        $l.TargetPath = $ps; $l.Arguments = Get-LnkArguments $Def; $l.WorkingDirectory = $root; $l.IconLocation = "$($Def.Icon),0"
        $l.Description = $Def.Name
        $l.Save()
    } catch { }
    if (Test-Lnk $Path $Def) { Say-Ok "created '$($Def.Name)'"; return }
    try {
        if (-not ("EmeraldLink" -as [type])) { Add-Type -TypeDefinition $script:LinkCode }
        [EmeraldLink]::Save($Path, $ps, (Get-LnkArguments $Def), $root, $Def.Icon, $Def.Name)
        if (-not (Test-Lnk $Path $Def)) { throw "it reads back differently" }
        Say-Ok "created '$($Def.Name)'"
    } catch { Say-Warn "the shortcut '$($Def.Name)' could not be made ($($_.Exception.Message)). This command does the same: powershell -ExecutionPolicy Bypass -File $(Format-CommandPath (Join-Path $PSScriptRoot $Def.Script))" }
}
$script:LinkCode = @"
using System; using System.Text; using System.Runtime.InteropServices; using System.Runtime.InteropServices.ComTypes;
[ComImport, Guid("00021401-0000-0000-C000-000000000046")] class ShellLinkObject { }
[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")] interface IShellLinkW {
    void GetPath([MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size, IntPtr data, uint flags);
    void GetIDList(out IntPtr list); void SetIDList(IntPtr list);
    void GetDescription([MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size); void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
    void GetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] StringBuilder dir, int size); void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string dir);
    void GetArguments([MarshalAs(UnmanagedType.LPWStr)] StringBuilder args, int size); void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string args);
    void GetHotkey(out short key); void SetHotkey(short key); void GetShowCmd(out int show); void SetShowCmd(int show);
    void GetIconLocation([MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size, out int index); void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
    void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved); void Resolve(IntPtr window, uint flags);
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
}
public static class EmeraldLink {
    public static void Save(string file, string target, string args, string dir, string icon, string text) {
        var l = (IShellLinkW) new ShellLinkObject();
        l.SetPath(target); l.SetArguments(args); l.SetWorkingDirectory(dir); l.SetIconLocation(icon, 0); l.SetDescription(text);
        ((IPersistFile) l).Save(file, true);
    }
}
"@
# What a shortcut runs, and in which folder, as its file has it ([MS-SHLLINK]): Windows Script Host would give "?" for letters
# outside this Windows' code page. $null: it cannot be read.
function Read-Lnk([string]$Path) {
    try {
        $b = [IO.File]::ReadAllBytes($Path); $t = @{}
        if ($b.Length -lt 76 -or [BitConverter]::ToInt32($b, 0) -ne 76) { return $null }
        $flags = [BitConverter]::ToInt32($b, 20); $at = 76
        if ($flags -band 1) {
            if ($at + 2 -gt $b.Length) { return $null }
            $at += 2 + [BitConverter]::ToUInt16($b, $at)
        }
        if ($flags -band 2) {
            if ($at + 4 -gt $b.Length) { return $null }
            $step = [BitConverter]::ToInt32($b, $at)
            if ($step -lt 4) { return $null }
            $at += $step
        }
        foreach ($bit in 4, 8, 16, 32) {      # description, relative path, working folder, arguments: a length and the text, when there
            $t[$bit] = ""
            if (-not ($flags -band $bit)) { continue }
            if ($at + 2 -gt $b.Length) { return $null }
            $n = [BitConverter]::ToUInt16($b, $at); $at += 2
            $bytes = if ($flags -band 128) { 2 * $n } else { $n }
            if ($at + $bytes -gt $b.Length) { return $null }
            if ($flags -band 128) { $t[$bit] = [Text.Encoding]::Unicode.GetString($b, $at, $bytes) }
            else { $t[$bit] = [Text.Encoding]::Default.GetString($b, $at, $bytes) }
            $at += $bytes
        }
        return @{ Folder = $t[16]; Arguments = $t[32] }
    } catch { return $null }
}
# Whether it is the shortcut that this installer makes.
function Test-Lnk([string]$Path, $Def) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $l = Read-Lnk $Path
    return ($l -ne $null -and $l.Arguments -ieq (Get-LnkArguments $Def) -and $l.Folder -ieq $root)
}
# Whether two paths name one file, also when a folder is reached by a link, a subst drive or its short name.
function Test-SameFile([string]$A, [string]$B) {
    if ($A -ieq $B) { return $true }
    if (-not (Test-Path -LiteralPath $A) -or -not (Test-Path -LiteralPath $B)) { return $false }
    $idA = Get-FileId $A; $idB = Get-FileId $B
    if ($idA -and $idB) { return ($idA -ceq $idB) }
    # Not known: a drive without file numbers (some network drives), or a computer that refuses the class. Then they are one file only
    # when that is sure: their names lead to one place, or fsutil has the same number for both, and it is one.
    try { Initialize-FileCode; $to = $script:FileClass::FinalPath($A); if ($to -and $to -ieq $script:FileClass::FinalPath($B)) { return $true } } catch { }
    $ia = Get-Item -LiteralPath $A -Force; $ib = Get-Item -LiteralPath $B -Force
    if ($ia.CreationTimeUtc -ne $ib.CreationTimeUtc -or $ia.Length -ne $ib.Length) { return $false }
    $id1 = "$(& fsutil.exe file queryFileID $A 2>$null)"; if ($LASTEXITCODE -ne 0 -or -not $id1) { return $false }
    $id2 = "$(& fsutil.exe file queryFileID $B 2>$null)"; if ($LASTEXITCODE -ne 0 -or -not $id2 -or $id1 -ne $id2) { return $false }
    if ($id1 -match '0x(0+|0*f{16}|f{32})\s*$') { return $false }
    $ra = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($A)); $rb = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($B))
    if ($ra -ieq $rb) { return $true }
    # two drive letters: one volume (subst) by its serial number, which fsutil tells administrators only
    $v = @(Get-CimInstance Win32_LogicalDisk -ErrorAction SilentlyContinue | Where-Object { $_.DeviceID -in $ra.TrimEnd('\'), $rb.TrimEnd('\') } | ForEach-Object { "$($_.VolumeSerialNumber)" })
    return ($v.Count -eq 2 -and $v[0] -and $v[0] -ceq $v[1])
}
# Whose a shortcut is, by the script it runs: "own" (this folder's), "other" (an Emerald in another folder), "gone" (a script that
# is not there any more), "else" (it runs something else), "unread" or "none". Folder is that Emerald's; Plain: with no option added.
# Away: its drive is not there now (unplugged, locked, a network's). Nobody can say then that the script is gone, so it is "other".
function Get-LnkOwner([string]$Path) {
    $o = @{ Kind = "none"; Script = ""; Folder = ""; Plain = $false; Away = $false }
    if (-not (Test-Path -LiteralPath $Path)) { return $o }
    $l = Read-Lnk $Path
    if ($l -eq $null) { $o.Kind = "unread"; return $o }
    $m = [regex]::Match($l.Arguments, '(?i)"([^"<>|]+\\installer\\((?:start|stop)-emerald|start-deskdive|uninstall)\.ps1)"')
    if (-not $m.Success) { $o.Kind = "else"; return $o }
    $script = $m.Groups[1].Value; $o.Script = "$($m.Groups[2].Value).ps1"
    try {
        if ($script -match '[*?]' -or $script.IndexOfAny([IO.Path]::GetInvalidPathChars()) -ge 0) { $o.Kind = "else"; return $o }
        $rootPath = [IO.Path]::GetPathRoot($script)
        $instDir = [IO.Path]::GetDirectoryName($script)
        $folder = if ($instDir) { [IO.Path]::GetDirectoryName($instDir) } else { "" }
        if (-not $rootPath -or -not $folder) { $o.Kind = "else"; return $o }
        $o.Folder = $folder
    } catch { $o.Kind = "else"; return $o }
    $o.Plain = $l.Arguments.Trim() -ieq "-NoProfile -ExecutionPolicy Bypass -File `"$script`""
    if (Test-SameFile $script (Join-Path $PSScriptRoot $o.Script)) { $o.Kind = "own" }
    elseif (Test-Path -LiteralPath $script) { $o.Kind = "other" }
    else { $o.Away = -not [IO.Directory]::Exists($rootPath); $o.Kind = if ($o.Away) { "other" } else { "gone" } }
    return $o
}

# Whether Windows starts this Emerald at sign-in, by the shortcut as it is now: what the record of a run says.
function Test-Autostart {
    $o = Get-LnkOwner (Join-Path (Get-StartupFolder) "Start $StartMenuName.lnk")
    return ($o.Kind -eq "own" -and $o.Script -ieq "start-emerald.ps1" -and -not (Test-StartupOff "Start $StartMenuName.lnk"))
}
# What Windows starts at sign-in now, and what this run makes of it (after step 6, whose checks it goes by).
# An update into a new folder takes the start with Windows along: the old version would keep the port and the GPU's memory.
# Not while this one has no model or fails a check: nothing would start any more. The next run that finds it ready does it.
function Get-Autostart {
    $a = @{ Path = (Join-Path (Get-StartupFolder) "Start $StartMenuName.lnk"); Do = "nothing"; Off = (Test-StartupOff "Start $StartMenuName.lnk") }
    $a.Owner = Get-LnkOwner $a.Path
    if ($a.Owner.Script -and $a.Owner.Script -ine "start-emerald.ps1") { $a.Owner.Kind = "else" }
    $moved = $a.Owner.Kind -in "other", "gone"
    if ($a.Owner.Kind -eq "own" -and ($a.Owner.Plain -or -not $Autostart)) { $a.Do = "keep" }
    elseif ($a.Owner.Kind -eq "else") { if ($Autostart) { $a.Do = "refuse" } }      # a shortcut of the user's, under this name
    elseif ($Autostart -or ($moved -and $a.Owner.Plain)) { $a.Do = "write" }
    $a.From = if ($moved) { $a.Owner.Folder } else { "" }
    $a.Lacks = if ($served.Count -eq 0) { "has no model yet" } elseif (@($problems | Where-Object { $_.Blocks }).Count -gt 0) { "is not ready yet" } else { "" }
    if ($a.Do -eq "write" -and $a.Owner.Kind -eq "other" -and $a.Lacks) { $a.Do = "wait" }
    return $a
}
function Set-Autostart($A, $Def) {
    $off = "It is switched off in Windows, though: Settings > Apps > Startup switches it on."
    if ($A.Do -eq "keep") { if ($A.Off) { Say-Ok "already done: it is in the Startup folder. $off" } else { Say-Ok "already done: starts with Windows" }; return }
    if ($A.Do -eq "refuse") { Say-Warn "not starting with Windows: $($A.Path) runs something else, and was left as it is. Rename it and run this again."; return }
    if ($A.Do -eq "nothing") {
        if ($A.From) { Say-Warn "$($A.Path) is for the Emerald in $($A.From) and has options of its own, so it was left as it is. To have Windows start this one instead: $(Get-InstallCommand "-SkipModel -Autostart")" }
        else { Say-Ok "not starting with Windows. To change that: $(Get-InstallCommand "-SkipModel -Autostart")" }
        return
    }
    if ($A.Do -eq "wait") {
        $stays = if ($A.Off) { "The shortcut in the Startup folder stays with the Emerald in $($A.From)" } else { "Windows goes on starting the Emerald in $($A.From) when you sign in" }
        $then = if ($A.Owner.Plain) { "The next run of this installer that finds it ready changes that." } else { "When it is ready: $(Get-InstallCommand "-SkipModel -Autostart")" }
        Say-Warn "$stays, because this one $($A.Lacks). $then"
        return
    }
    if ($DryRun) {
        if ($A.From) { Say-Dry "change $($A.Path), which starts Emerald from $($A.From) when you sign in, so that it starts this one" }
        else { Say-Dry "create $($A.Path) so Emerald starts when you sign in" }
        return
    }
    Assert-StartMenuName $StartMenuName
    Assert-Inside $A.Path (Get-StartupFolder)
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $A.Path))
    Set-Lnk $A.Path $Def
    if (-not (Test-Lnk $A.Path $Def)) {      # Set-Lnk said why
        if ($A.Owner.Kind -eq "other" -and -not $A.Off) { Say-Warn "Windows goes on starting the Emerald in $($A.From) when you sign in. To have it start this one: delete $($A.Path), then run $(Get-InstallCommand "-SkipModel -Autostart")" }
        return
    }
    if ($A.From -and $A.Off) { Say-Ok "the shortcut in the Startup folder was for the Emerald in $($A.From); it is for this one now. $off" }
    elseif ($A.From) { Say-Ok "Emerald started with Windows from $($A.From); it now starts from this one" }
    else { Say-Ok "it is in the Startup folder: Emerald starts when you sign in to Windows. $(if ($A.Off) { $off })".TrimEnd() }
}

# Step 7 of install.ps1. $Record is what this run has written to install.json; its "autostart" follows what came of the shortcut.
function Install-Shortcuts($Record) {
    Assert-StartMenuName $StartMenuName
    $programs = [Environment]::GetFolderPath("Programs")
    $menuDir = Join-Path $programs $StartMenuName
    Assert-Inside $menuDir $programs
    $ps = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    $defs = @(
        @{ Name = "Start Emerald";     Script = "start-emerald.ps1"; Extra = ""; Icon = $exe },
        @{ Name = "Stop Emerald";      Script = "stop-emerald.ps1";  Extra = " -Pause"; Icon = $exe },
        @{ Name = "Uninstall Emerald"; Script = "uninstall.ps1";     Extra = " -StartMenuName `"$StartMenuName`" -Pause"; Icon = $exe }
    )
    if ($enableDeskDive) {
        $defs += @{ Name = "Start DeskDive"; Script = "start-deskdive.ps1"; Extra = ""; Icon = $deskdiveExe }
    }
    foreach ($d in $defs) {
        $p = Join-Path $menuDir ($d.Name + ".lnk")
        Assert-Inside $p $menuDir
        if (Test-Lnk $p $d) { Say-Ok "already done: $($d.Name)" }
        elseif ($DryRun) { Say-Dry "create shortcut '$($d.Name)' in $menuDir" }
        else { [void][IO.Directory]::CreateDirectory($menuDir); Set-Lnk $p $d }
    }
    if (-not $enableDeskDive) {
        $p = Join-Path $menuDir "Start DeskDive.lnk"
        Assert-Inside $p $menuDir
        $o = Get-LnkOwner $p; $from = if ($o.Kind -eq "other" -and -not $o.Away) { " of the Emerald in $($o.Folder)" } else { "" }
        # this one's, a dead one, or the old version's: the Start Menu is this version's from here on, and the old folder may be deleted
        if ((Test-Lnk $p @{ Script = "start-deskdive.ps1" }) -or $o.Kind -eq "gone" -or $from) {
            if ($DryRun) { Say-Dry "remove the shortcut 'Start DeskDive'$from" }
            elseif ($why = Remove-Held $p) { Say-Warn "'Start DeskDive' could not be removed from the Start Menu ($why) Delete $p by hand, or run this again." }
            elseif ($from) { Say-Ok "removed 'Start DeskDive'$from from the Start Menu: DeskDive is off in this one. To set it up here: $(Get-InstallCommand "-SkipModel -DeskDive")" }
            else { Say-Ok "removed 'Start DeskDive' (DeskDive is off)" }
        }
    }
    Set-Autostart (Get-Autostart) $defs[0]
    if ($DryRun -or $Record.autostart -eq (Test-Autostart)) { return }
    $Record.autostart = Test-Autostart
    [IO.File]::WriteAllText($script:StateFile, (ConvertTo-PlainJson $Record) + "`r`n")
}
