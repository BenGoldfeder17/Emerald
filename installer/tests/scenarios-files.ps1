# scenarios-files.ps1 - which file or folder a path means: OneDrive behind links, a drive without file numbers, hard links that
# Windows refuses, the class of an older installer in the same window, and the shell that a printed command is for. Dot-sourced by
# run-scenarios.ps1 after scenarios-fixes.ps1. ASCII only, Windows PowerShell 5.1.

# Runs a script of its own with the paths -I (the installer's folder under test) and -W (a fresh scratch folder without links).
function Invoke-Unit([string]$Name, [string]$Body, [string]$Installer = (Join-Path $script:root "installer")) {
    $w = Join-Path $Work "unit-$Name"
    if (Test-Path -LiteralPath $w) { Remove-Item -LiteralPath $w -Recurse -Force }
    [void][IO.Directory]::CreateDirectory($w)
    $t = Join-Path $out "$Name.ps1"; [IO.File]::WriteAllText($t, "param([string]`$I, [string]`$W)`r`n`$ErrorActionPreference = 'Stop'`r`n$Body")
    Invoke-Script $t @("-I", $Installer, "-W", $w)
}
function Test-Says([string]$What, [string]$Value) { return ($code -eq 0 -and $text -match "(?m)^$([regex]::Escape($What)): $([regex]::Escape($Value))\s*$") }

# ---- the OneDrive warning, when the profile, OneDrive's folder, the Emerald folder or models\ is reached through a link
Scenario "fix-onedrive-through-links" {
    Invoke-Unit "onedrive-links" @'
. "$I\common.ps1"; . "$I\install-onedrive.ps1"
$NonInteractive = $true; $DryRun = $false; $IgnoreChecks = $false; $modelPlan = @(@{ Action = "download" })
foreach ($d in "D\bob\OneDrive\Desktop\Emerald", "D\bob\Emerald", "D\packs", "D\bob\OneDrive\Linked models") { [void][IO.Directory]::CreateDirectory("$W\$d") }
function Join-Folder([string]$Link, [string]$To) { New-Item -ItemType Junction -Path "$W\$Link" -Target "$W\$To" | Out-Null; $script:made += "$W\$Link" }
$script:made = @()
Join-Folder "bob" "D\bob"                                        # the profile
Join-Folder "cloud" "D\bob\OneDrive"                             # OneDrive's folder
Join-Folder "Emerald" "D\bob\OneDrive\Desktop\Emerald"           # the Emerald folder, from outside
Join-Folder "D\bob\OneDrive\Away" "D\bob\Emerald"                # and one that leads out of OneDrive
Join-Folder "D\bob\OneDrive\Linked models\models" "D\packs"      # models\ that leads out of OneDrive
function Show([string]$What, [string]$Root, [string]$Synced) {
    $script:root = "$W\$Root"; $script:modelsDir = "$W\$Root\models"
    $said = (Test-OneDrive @{ Synced = @("$W\$Synced") } 6>&1 | Out-String) -replace '\s+', ' '
    "${What}: $(if ($said -notmatch 'inside the OneDrive folder') { 'silent' } elseif ($said.Contains("$W\$Synced.")) { 'warns' } else { "names another folder: $said" })"
}
try {
    Show "no link" "D\bob\OneDrive\Desktop\Emerald" "D\bob\OneDrive"
    Show "linked profile" "bob\OneDrive\Desktop\Emerald" "bob\OneDrive"
    Show "linked profile, Emerald by its real path" "D\bob\OneDrive\Desktop\Emerald" "bob\OneDrive"
    Show "linked profile, OneDrive by its real path" "bob\OneDrive\Desktop\Emerald" "D\bob\OneDrive"
    Show "linked OneDrive folder" "cloud\Desktop\Emerald" "cloud"
    Show "linked Emerald folder" "Emerald" "bob\OneDrive"
    Show "linked profile, Emerald beside OneDrive" "bob\Emerald" "bob\OneDrive"
    Show "Emerald folder that leads out" "bob\OneDrive\Away" "bob\OneDrive"
    Show "models that lead out" "bob\OneDrive\Linked models" "bob\OneDrive"
    Show "a drive that is not there" "bob\Emerald" "none\OneDrive"
    $env:LOCALAPPDATA = "$W\bob\OneDrive"; $env:SystemDrive = "$W\cloud"      # both places it could propose are synchronized
    $script:modelsDir = "$W\bob\OneDrive\Desktop\Emerald\models"
    "proposal: $((Test-OneDrive @{ Synced = @("$W\D\bob\OneDrive") } 6>&1 | Out-String) -match 'to a place that OneDrive does not synchronize')"
} finally { [Array]::Reverse($script:made); foreach ($l in $script:made) { [IO.Directory]::Delete($l) } }
'@
    foreach ($w in "no link", "linked profile", "linked profile, Emerald by its real path", "linked profile, OneDrive by its real path", "linked OneDrive folder", "linked Emerald folder") {
        Check "models in OneDrive, ${w}: a warning that names the folder as OneDrive does" (Test-Says $w "warns")
    }
    foreach ($w in "linked profile, Emerald beside OneDrive", "Emerald folder that leads out", "models that lead out", "a drive that is not there") {
        Check "models outside OneDrive, ${w}: no warning" (Test-Says $w "silent")
    }
    Check "it does not propose a place that is synchronized through a link" (Test-Says "proposal" "True")

    # the whole installer, with the tree in a OneDrive that is only known by the linked profile
    $keep = $script:root; $real = Join-Path $Work "od-real"; $prof = Join-Path $Work "od-profile"
    try {
        New-Tree (Join-Path $real "OneDrive\Emerald")
        New-Item -ItemType Junction -Path $prof -Target $real | Out-Null
        $script:root = Join-Path $prof "OneDrive\Emerald"
        Install-On (New-Synced (Join-Path $prof "OneDrive")) @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun")
        Check "the installer warns in step 1" ((Get-Step 1) -match "\[WARN\][^\n]*inside the OneDrive folder [^\n]*od-profile\\OneDrive")
    } finally {
        $script:root = $keep
        if (Test-Path -LiteralPath $prof) { [IO.Directory]::Delete($prof) }
        if (Test-Path -LiteralPath $real) { Remove-Item -LiteralPath $real -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

# ---- a drive that has no file numbers: Windows then answers 0 for every file, or all bits set
# The class as it is, with this answer from Windows, and fsutil with the same one.
$script:noNumbers = @'
function Set-Numbers([string]$To) { $script:FileCode = $script:FileCode.Replace("            return i;", "            i.IdHigh = i.IdLow = $To; return i;") }
function fsutil.exe { $global:LASTEXITCODE = 0; if ("$args" -match "queryFileID") { "File ID is 0x$($script:zeros)" } else { "Volume Serial Number : 0x12345678" } }
$script:zeros = "0" * 32
'@
Scenario "fix-drive-without-file-numbers" {
    $body = @'
. "$I\common.ps1"; . "$I\install-shortcuts.ps1"
foreach ($d in "a", "b") { [void][IO.Directory]::CreateDirectory("$W\$d"); [IO.File]::WriteAllText("$W\$d\f.txt", "same"); [IO.File]::SetCreationTimeUtc("$W\$d\f.txt", [DateTime]"2026-01-02") }
New-Item -ItemType Junction -Path "$W\link" -Target "$W\a" | Out-Null
New-Item -ItemType HardLink -Path "$W\b\hard.txt" -Target "$W\a\f.txt" | Out-Null
try {
    "two files: $(Test-SameFile "$W\a\f.txt" "$W\b\f.txt")"
    "one file through a linked folder: $(Test-SameFile "$W\a\f.txt" "$W\link\f.txt")"
    "hard links: $(Test-SameFile "$W\a\f.txt" "$W\b\hard.txt")"
    "number: '$(Get-FileId "$W\a\f.txt")'"
} finally { [IO.Directory]::Delete("$W\link") }
'@
    $stub = { param($Numbers, $More) $body.Replace('install-shortcuts.ps1"', "install-shortcuts.ps1`"`r`n$($script:noNumbers)`r`nSet-Numbers '$Numbers'; $More") }
    Invoke-Unit "numbers-real" $body
    Check "a drive with numbers: two files are two, a linked folder and a hard link are the same file" ((Test-Says "two files" "False") -and (Test-Says "one file through a linked folder" "True") -and (Test-Says "hard links" "True") -and $text -match "(?m)^number: '\d+:\d+:\d+'")
    Invoke-Unit "numbers-zero" (& $stub "0" "")
    Check "number 0 for every file: two files with one size and time are not the same" (Test-Says "two files" "False")
    Check "  one file reached in two ways still is" (Test-Says "one file through a linked folder" "True")
    Check "  and 0 is no number" (Test-Says "number" "''")
    Invoke-Unit "numbers-all-bits" (& $stub "0xFFFFFFFF" "`$script:zeros = 'f' * 32")
    Check "all bits set: the same" ((Test-Says "two files" "False") -and (Test-Says "one file through a linked folder" "True") -and (Test-Says "number" "''"))
    Invoke-Unit "numbers-no-class" (& $stub "0" "function Initialize-FileCode { throw 'refused' }")
    Check "a computer that refuses the class, and fsutil says 0: two files are not the same" (Test-Says "two files" "False")
    Invoke-Unit "numbers-no-class-real" $body.Replace('install-shortcuts.ps1"', "install-shortcuts.ps1`"`r`nfunction Initialize-FileCode { throw 'refused' }")
    Check "a computer that refuses the class, on a drive with numbers: fsutil tells them apart" ((Test-Says "two files" "False") -and (Test-Says "one file through a linked folder" "True") -and (Test-Says "hard links" "True"))

    # the uninstaller of one folder and the shortcuts of another, both on such a drive
    $keep = $script:root; $a = Join-Path $Work "Emerald one"; $b = Join-Path $Work "Emerald two"
    try {
        foreach ($t in $a, $b) {
            New-Tree $t
            $p = Join-Path $t "installer\common.ps1"
            [IO.File]::WriteAllText($p, [IO.File]::ReadAllText($p) + "`r`n$($script:noNumbers)`r`nSet-Numbers '0'`r`n")
            foreach ($f in Get-ChildItem -LiteralPath (Join-Path $t "installer") -File) { [IO.File]::SetCreationTimeUtc($f.FullName, [DateTime]"2026-01-02") }
        }
        [void][IO.Directory]::CreateDirectory($menuDir)
        foreach ($s in "Start Emerald", "Stop Emerald", "Uninstall Emerald") {
            New-Lnk (Join-Path $menuDir "$s.lnk") $psExe "-NoProfile -ExecutionPolicy Bypass -File `"$b\installer\$($s.Split(' ')[0].ToLower())$(if ($s -notlike 'Un*') { '-emerald' }).ps1`""
        }
        New-Lnk $script:startLnk $psExe "-NoProfile -ExecutionPolicy Bypass -File `"$b\installer\start-emerald.ps1`""
        Uninstall $a
        Check "the uninstaller leaves the shortcuts of the other folder" ($code -eq 0 -and (Test-MenuOf $b) -and (Test-Starts $b) -and ([regex]::Matches($text, "belongs to the Emerald in [^\n]*Emerald two, left there")).Count -eq 4)
        Uninstall $b
        Check "and the other's own uninstaller removes them" ($code -eq 0 -and -not (Test-Path -LiteralPath $menuDir) -and -not (Test-Path -LiteralPath $script:startLnk))
    } finally {
        $script:root = $keep
        foreach ($t in $a, $b) { if (Test-Path -LiteralPath $t) { Remove-Item -LiteralPath $t -Recurse -Force -ErrorAction SilentlyContinue } }
    }

    # the helper model: is the pack of a server that runs the one to be changed?
    Invoke-Unit "numbers-helper" (@'
. "$I\common.ps1"
$root = $W; $modelsDir = "$W\models"
. "$I\install-helper.ps1"
'@ + "`r`n" + $script:noNumbers + "`r`nSet-Numbers '0'`r`n" + @'
foreach ($f in "mine", "same-size") { [IO.File]::WriteAllText("$W\$f.basalt", "12345") }
[IO.File]::WriteAllText("$W\other.basalt", "1234567")
function Get-CimInstance { return New-Object psobject -Property @{ Name = "basalt.exe"; ProcessId = 1; ExecutablePath = "C:\x\bin\basalt.exe"; CommandLine = "`"C:\x\bin\basalt.exe`" serve --model `"$W\$($script:serves).basalt`"" } }
foreach ($s in "mine", "same-size", "other") { $script:serves = $s; "server with ${s}: '$(Get-PackServer "$W\mine.basalt")'" }
'@)
    Check "a server with this pack is seen" ($code -eq 0 -and $text -match "(?m)^server with mine: 'an Emerald is running that serves this pack")
    Check "one with a pack of the same size, perhaps this one under another name: the pack counts as used" ($text -match "(?m)^server with same-size: 'an Emerald server is running [^\n]*could not be found out")
    Check "one with a pack of another size is no reason to wait" ($text -match "(?m)^server with other: ''")
}

# ---- hard links: the class that an older installer loaded in the same window, and Windows' own words when it refuses
$script:olderClass = @'
Add-Type -TypeDefinition 'public static class EmeraldFile { public static int Links(string p) { return 1; } public static string Id(string p) { return "1:0:0"; } public static void Replace(string a, string b) { throw new System.Exception("old"); } public static string DriveFormat(string r) { return "old"; } }'
'@
Scenario "fix-hard-links" {
    $body = @'
. "$I\common.ps1"; . "$I\install-lib.ps1"; . "$I\install-onedrive.ps1"; . "$I\install-space.ps1"; . "$I\install-shortcuts.ps1"; $modelsDir = "$W\models"; . "$I\install-helper.ps1"
foreach ($f in "a", "b") { [IO.File]::WriteAllText("$W\$f.txt", "x") }
try { New-HardLink "$W\hard [1].txt" "$W\a.txt"; "link: $(Test-SameFile "$W\a.txt" "$W\hard [1].txt")" } catch { "link: $($_.Exception.Message)" }
"two files: $(Test-SameFile "$W\a.txt" "$W\b.txt")"
"shared: $(Test-SharedPack "$W\a.txt")"
"free space and drive: $((Get-FreeBytes $W) -gt 0) $(Get-VolumeRoot $W)"
"format: $(Get-DriveFormat $W)"
foreach ($c in @("no\folder\x.txt", 3), @("b.txt", 183)) {
    try { New-HardLink "$W\$($c[0])" "$W\a.txt"; "refused $($c[1]): no" } catch { "refused $($c[1]): $($_.Exception.Message -ceq (New-Object ComponentModel.Win32Exception $c[1]).Message)" }
}
'@
    foreach ($w in "a new window", "a window with an older installer's class") {
        Invoke-Unit "hard-links" $(if ($w -like "*older*") { "$($script:olderClass)`r`n$body" } else { $body })
        Check "${w}: hard links, file numbers and free space work" ((Test-Says "link" "True") -and (Test-Says "two files" "False") -and (Test-Says "shared" "True") -and (Test-Says "free space and drive" "True $([IO.Path]::GetPathRoot($Work))"))
        Check "${w}: the drive's format is this installer's own answer" (Test-Says "format" (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Work))).DriveFormat)
        Check "${w}: a refused link is reported with Windows' own sentence" ((Test-Says "refused 3" "True") -and (Test-Says "refused 183" "True"))
    }
    Invoke-Unit "older-after-this" ('. "$I\common.ps1"; Initialize-FileCode; "methods: $(@("Links", "Id", "Replace" | Where-Object { ("EmeraldFile" -as [type]).GetMethod($_) }).Count)"')
    Check "an older installer after this one in the same window finds what it needs in the class" (Test-Says "methods" "3")

    # the whole installer, as .\install.ps1 in such a window
    $t = Join-Path $out "same-window.ps1"
    [IO.File]::WriteAllText($t, "$($script:olderClass)`r`n& '$((Join-Path $script:root 'installer\install.ps1').Replace("'", "''"))' -Models muse -NoDeskDive -Source '$($packs.Replace("'", "''"))' -Link -NonInteractive -StartMenuName '$StartMenuName'; exit `$LASTEXITCODE")
    Invoke-Script $t
    Check "install.ps1 -Link in that window links the pack and copies nothing" ($code -eq 0 -and $text -match "hard-linked " -and $text -notmatch "hard link failed|copying ")
    Reset-Tree
    Install-On { param($f) $script:makeLink = ${function:New-HardLink}; function script:New-HardLink([string]$Path, [string]$Target) { & $script:makeLink "$Path.none\x" $Target } } (@("-Models", "muse", "-NoDeskDive") + $link)
    $why = (New-Object ComponentModel.Win32Exception 3).Message
    Check "a refused link in the installer: Windows' sentence, and the copy goes on" ($code -eq 0 -and $text.Contains("hard link failed ($why); copying instead") -and (Test-Pack "muse"))
}

# ---- a printed command runs where the text says: in both shells, or, for some letters in the folder's name, in PowerShell
Scenario "fix-command-says-its-shell" {
    $note = "\[note\] the commands printed here are for PowerShell, not for a command prompt"
    $print = '. "$I\common.ps1"; "1: $(Get-InstallCommand "-SkipModel")"; "2: $(Get-InstallCommand "-Verify")"'
    foreach ($c in @("plain", "Emerald [1] it's here", $true), @("dollar", 'Emerald $HOME', $false), @("backtick", 'Emerald `n', $false),
        @("curly", "Emerald $([char]0x201C)new$([char]0x201D)", $false), @("both", "it$([char]0x2019)s `$5", $false)) {
        $i = Join-Path $Work "$($c[1])\installer"; [void][IO.Directory]::CreateDirectory($i)
        try {
            Copy-Item -LiteralPath (Join-Path $script:root "installer\common.ps1") -Destination $i
            [IO.File]::WriteAllText((Join-Path $i "install.ps1"), 'param([switch]$SkipModel, [string]$StartMenuName) "reached $SkipModel"')
            # the command as the script has it: a redirected window would lose the letters outside the code page
            Invoke-Unit "shell-$($c[0])" "$print`r`n[IO.File]::WriteAllText(`"`$W\command.txt`", (Get-InstallCommand '-SkipModel'))" $i
            $cmd = [IO.File]::ReadAllText((Join-Path $Work "unit-shell-$($c[0])\command.txt"))
            if ($c[2]) { Check "$($c[0]): nothing is said about the shell" ($code -eq 0 -and $text -notmatch "command prompt") }
            else { Check "$($c[0]): it is said once, before the first command, that they are for PowerShell" ($code -eq 0 -and [regex]::Matches($text, $note).Count -eq 1 -and $text.IndexOf("[note]") -lt $text.IndexOf("1: ")) }
            Invoke-Typed $cmd $env:SystemRoot
            Check "$($c[0]): the command runs in PowerShell" ($code -eq 0 -and $text -match "reached True")
            if ($c[2]) { Invoke-Typed $cmd $env:SystemRoot -Cmd; Check "$($c[0]): and in a command prompt" ($code -eq 0 -and $text -match "reached True") }
        } finally { Remove-Item -LiteralPath (Join-Path $Work $c[1]) -Recurse -Force -ErrorAction SilentlyContinue }
    }
}
