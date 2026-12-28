# scenarios-space.ps1 - scenarios about the room on the drives, when models\ is a link to another one. Dot-sourced by
# run-scenarios.ps1 after scenarios-memory.ps1, whose New-PageFile they use.

# A drive letter that no other part of this test takes until it is given back (Dispose of .Hold). The parts run side by side, and a
# letter whose drive is "unplugged" for a moment looks free: another part put its own drive there, and the unplugged one was back.
function Get-OwnLetter([string[]]$Letters) {
    foreach ($l in $Letters) {
        $hold = New-Object Threading.Mutex $false, "Local\emerald-installer-test-drive-$l"
        $mine = try { $hold.WaitOne(0) } catch { $_.Exception.GetBaseException() -is [Threading.AbandonedMutexException] }      # its part was ended
        if ($mine -and -not (Test-Path "${l}:\")) { return @{ Letter = $l; Hold = $hold } }
        if ($mine) { $hold.ReleaseMutex() }
        $hold.Dispose()
    }
    throw "no drive letter is free for the test: $Letters"
}

# Runs $Body with models\ a link to a drive of its own: a subst drive over an empty folder, given to $Body as "R:".
# -NoLink: the drive is there, and models\ is not.
function Use-OtherDrive([scriptblock]$Body, [switch]$NoLink) {
    $own = Get-OwnLetter @("R", "S", "T", "U", "V", "W", "X", "Y"); $letter = $own.Letter
    $store = Join-Path $Work "other drive"
    if (Test-Path -LiteralPath $store) { Remove-Item -LiteralPath $store -Recurse -Force }
    New-Item -ItemType Directory -Force $store | Out-Null
    & subst.exe "${letter}:" $store
    $models = Join-Path $script:root "models"
    try {
        if (Test-Path -LiteralPath $models) { Remove-Item -LiteralPath $models -Recurse -Force }
        if (-not $NoLink) { New-Item -ItemType Junction -Path $models -Target "${letter}:\" | Out-Null }
        & $Body "${letter}:"
    } finally {
        if (Test-Path -LiteralPath $models) { [IO.Directory]::Delete($models) }      # the junction alone
        & subst.exe "${letter}:" /D
        $own.Hold.ReleaseMutex(); $own.Hold.Dispose()
    }
}
# Runs $Body with an older Emerald's folder whose models\ is a link to $To.
function Use-OldLinked([string]$To, [scriptblock]$Body) {
    $old = Join-Path $Work "Emerald with linked models"; New-Item -ItemType Directory -Force $old, $To | Out-Null
    New-Item -ItemType Junction -Path (Join-Path $old "models") -Target $To | Out-Null
    try { & $Body $old } finally { [IO.Directory]::Delete((Join-Path $old "models")) }
}
# What Windows would say is free: $Far on the drive $Other, $Near on every other one. The file is loaded where the catalog's
# changes of the test are (the hook that scenarios-helper.ps1 uses for its own).
function Get-FreeHook([string]$Other, [int64]$Near, [int64]$Far) {
    $p = Join-Path $out ("free-{0:000}.ps1" -f ($script:runNo + 1))
    [IO.File]::WriteAllText($p, "function Get-FreeBytes([string]`$Path) { if ([IO.Path]::GetFullPath(`$Path) -like '$Other*') { return [int64]$Far } else { return [int64]$Near } }")
    return @{ EMERALD_TEST_HELPER = $p }
}

Scenario "space-linked-models" {
    Use-OtherDrive {
        param($d)
        $sys = $script:root.Substring(0, 2)
        $e = Get-FreeHook $d 25GB 500GB; $e.EMERALD_TEST_SIZES = "real"
        Install @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive", "-DryRun") @() $e
        $s = Get-Step 1
        Check "25 GB on the program's drive and 500 GB behind the link: it fits" ($code -eq 0 -and $s -notmatch "\[FAIL\]" -and $s -match "need about \d+ GB" -and $s.Contains("on $d") -and $s.Contains("on $sys"))
        $e = Get-FreeHook $d 500GB 25GB; $e.EMERALD_TEST_SIZES = "real"
        Install @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive") @() $e
        Check "500 GB on the program's drive and 25 GB behind the link: it stops before the download and names that drive" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*Only 25\.0 GB is free on $d" -and (Get-Requests) -eq "")
        $e = Get-FreeHook $d 0.5GB 500GB; $e.EMERALD_TEST_SIZES = "real"
        Install @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive") @() $e
        Check "no room for the program on its own drive: it stops and names that one" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*Only 0\.5 GB is free on $sys" -and (Get-Requests) -eq "")
        # 50 GB free is room for the page file when the pack and its table go to the other drive
        Install-On ([scriptblock]::Create((New-PageFile -Auto -NowMiB 4096 -FreeGiB 50).ToString().Replace("Drive = 'C:'", "Drive = '$sys'"))) @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive", "-DryRun") @() @{ EMERALD_TEST_SIZES = "real" }
        Check "what goes to the other drive is not taken off this one's page file" ($code -eq 0 -and (Get-Step 1) -match "\[ok  \][^\n]*page file" -and (Get-Step 1) -notmatch "\[WARN\][^\n]*page file")
    }
}

Scenario "space-link-from-the-models-drive" {
    Use-OtherDrive {
        param($d)
        $source = "$d\packs kept here"; New-Item -ItemType Directory -Force $source | Out-Null
        foreach ($f in $names["qwen4"], ($names["qwen4"] + ".ngram")) { Copy-Item -LiteralPath (Join-Path $packs $f) -Destination $source }
        Install @("-Models", "qwen4", "-Source", $source, "-Link", "-NoDeskDive", "-NonInteractive")
        $n = @(& fsutil.exe hardlink list (Join-Path $script:root "models\$($names['qwen4'])")).Count
        Check "-Link from the drive the models are on links, and copies nothing" ($code -eq 0 -and $n -eq 2 -and $text -notmatch "copying")
    }
}

Scenario "space-both-models-linked" {      # an update where models\ of the old folder and of the new one lead to the same other drive
    Use-OtherDrive {
        param($d)
        $new = "$d\new packs"; New-Item -ItemType Directory -Force $new | Out-Null; $models = Join-Path $script:root "models"
        [IO.Directory]::Delete($models); New-Item -ItemType Junction -Path $models -Target $new | Out-Null
        Use-OldLinked "$d\old packs" {
            param($old)
            foreach ($f in $names["qwen4"], ($names["qwen4"] + ".ngram")) { Copy-Item -LiteralPath (Join-Path $packs $f) -Destination "$d\old packs" }
            Install @("-Models", "qwen4", "-Source", (Join-Path $old "models"), "-Link", "-NoDeskDive", "-NonInteractive") @() (Get-FreeHook $d 500GB 0.001GB)
            $n = @(& fsutil.exe hardlink list "$new\$($names['qwen4'])").Count
            Check "the pack is linked, also when that drive is full" ($code -eq 0 -and $n -eq 2 -and $text -match "hard-linked" -and $text -notmatch "will be copied")
        }
    }
}

Scenario "space-old-models-linked" {      # the old models\ is a link to another drive, the new one an ordinary folder
    Use-OtherDrive -NoLink {
        param($d)
        Use-OldLinked "$d\old packs" {
            param($old)
            New-SparsePack "$d\old packs\$($names['qwen4'])" $realSize["qwen4"]
            $e = Get-FreeHook $d 1.5GB 500GB; $e.EMERALD_TEST_SIZES = "real"
            $go = @("-Models", "qwen4", "-Source", (Join-Path $old "models"), "-Link", "-NoDeskDive", "-NonInteractive", "-DryRun")
            Install $go @() $e
            Check "step 1 plans a copy, and stops because it does not fit" ($code -eq 1 -and (Get-Step 1) -match "\[WARN\] -Link works only within one drive[^\n]*\($d\) and will be copied" -and (Get-Step 1) -match "\[FAIL\][^\n]*Only 1\.5 GB is free")
            $typed = [regex]::Match((Get-Step 1), 'mklink /J "([^"]+)" "([^"]+)"')
            Check "it says how to use the packs where they are" ($typed.Success -and $typed.Groups[2].Value -eq "$d\old packs")
            if ($typed.Success) { & cmd.exe /c "mklink /J `"$($typed.Groups[1].Value)`" `"$($typed.Groups[2].Value)`"" | Out-Null }
            $e = Get-FreeHook $d 1.5GB 500GB; $e.EMERALD_TEST_SIZES = "real"
            Install $go @() $e
            Check "and that command does it" ($code -eq 0 -and $text -match "would: check [^\n]*$([regex]::Escape($names['qwen4']))" -and $text -notmatch "will be copied")
        }
    }
    Use-OtherDrive -NoLink {
        param($d)
        Use-OldLinked "$d\old packs" {
            param($old)
            Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination "$d\old packs"
            Install @("-Models", "muse", "-Source", $old, "-Link", "-NoDeskDive", "-NonInteractive", "-DryRun")
            Check "-Source with the old folder itself finds the packs behind its models\" ($code -eq 0 -and $text -match "would: copy [^\n]*$([regex]::Escape($names['muse']))" -and $text -notmatch "is not in -Source")
        }
    }
}

Scenario "space-packs-in-the-old-folder" {      # the old Emerald is on another drive, and there is no room for copies on the new one's
    Use-OtherDrive -NoLink {
        param($d)
        $keep = $script:root; $a = "$d\Emerald old"; $b = Join-Path $Work "Emerald B"; $m = Join-Path $b "models"
        try {
            if (Test-Path -LiteralPath $b) { Remove-Item -LiteralPath $b -Recurse -Force }
            New-Tree $a; New-Tree $b; $script:root = $a
            Install (@("-Models", "muse") + $link) @() @{} 600
            New-Pack (Join-Path $a "models\My-Own.basalt") "mine"
            Edit-Cfg { param($c) $c.models += [pscustomobject]@{ model = "models/My-Own.basalt"; alias = "mine"; kv = "int8" } }
            $script:root = $b
            Install @() $enterAll (Get-FreeHook $d 1.001GB 500GB) 600
            $typed = [regex]::Match((Get-Step 1), 'mklink /J "([^"]+)" "([^"]+)"')
            Check "no room for copies: it says how to use the packs where they are, and that this folder must then stay" ($code -eq 1 -and $typed.Success -and (Get-Step 1) -match "do not delete $([regex]::Escape($a))")
            & cmd.exe /c "mklink /J `"$($typed.Groups[1].Value)`" `"$($typed.Groups[2].Value)`"" | Out-Null
            foreach ($way in "that command", "a repair run") {
                if ($way -eq "that command") { Install @() $enterAll (Get-FreeHook $d 1.001GB 500GB) 600 } else { Install @("-SkipModel", "-NonInteractive") @() (Get-FreeHook $d 1.001GB 500GB) 600 }
                Check "$way`: installed, and it names the folder that holds every model" ($code -eq 0 -and (Get-Entry "muse") -ne $null -and (Get-Step 1) -match "\[note\] models\\ here leads into another Emerald[^\n]*: $([regex]::Escape("$a\models"))[^\n]*do not delete")
            }
            # INSTALL.txt, "To get rid of the old folder"
            & cmd.exe /c "rmdir `"$m`"" | Out-Null
            & cmd.exe /c "move `"$a\models`" `"$d\Emerald models`"" | Out-Null
            & cmd.exe /c "mklink /J `"$m`" `"$d\Emerald models`"" | Out-Null
            Remove-Item -LiteralPath $a -Recurse -Force
            Install @("-SkipModel", "-NonInteractive") @() @{} 600
            Check "moved out as INSTALL.txt says, the models outlive the old folder" ($code -eq 0 -and (Test-Pack "muse") -and (Test-Path -LiteralPath (Join-Path $m "My-Own.basalt")) -and (Get-Aliases) -eq "$($alias['muse']),mine" -and $text -notmatch "leads into another Emerald")
        } finally { $script:root = $keep; if (Test-Path -LiteralPath $m) { & cmd.exe /c "rmdir `"$m`"" } }
    }
}

Scenario "space-models-drive-away" {
    Use-OtherDrive {
        param($d)
        & subst.exe $d /D      # the drive is unplugged
        Install @("-Models", "muse", "-NoDeskDive", "-NonInteractive")
        Check "models\ leads to a drive that is not connected: step 1 says so, and not that it is full" ($code -eq 1 -and (Get-Step 1).Contains("[FAIL] models\ is a link to $d\, which is not there now") -and (Get-Step 1) -notmatch "0\.0 GB" -and (Get-Requests) -eq "")
        [IO.Directory]::Delete((Join-Path $script:root "models"))
    }
}

Scenario "space-link-to-no-folder" {      # INSTALL.txt's mklink also works before the folder it leads to is made
    $to = Join-Path $Work "Emerald models"; $m = Join-Path $script:root "models"
    foreach ($d in $to, $m) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
    & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
    try {
        Install (@("-Models", "muse", "-NoDeskDive", "-DryRun") + $link)
        Check "a dry run says that it would make the folder, and does not" ($code -eq 0 -and (Get-Step 1) -match "would: make the folder [^\n]*Emerald models" -and -not [IO.Directory]::Exists($to))
        Install (@("-Models", "muse", "-NoDeskDive") + $link)
        Check "the drive is there and the folder is not: it is made, and the model goes into it" ($code -eq 0 -and (Get-Step 1) -match "made the folder [^\n]*Emerald models" -and (Test-Path -LiteralPath (Join-Path $to $names["muse"])))
        Remove-Item -LiteralPath $to -Recurse -Force
        Install (@("-Models", "qwen4", "-NoDeskDive") + $link)
        Check "gone from an installed Emerald, it is not made anew: the models may be on a drive that is away" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to [^\n]*Emerald models, which is not there now[^\n]*mkdir" -and -not [IO.Directory]::Exists($to))
    } finally { & cmd.exe /c "rmdir `"$m`"" }
}

Scenario "space-fat32" {
    $fat = { param($f) function script:Get-DriveFormat([string]$Path) { return "FAT32" } }
    $e = @{ EMERALD_TEST_SIZES = "real" } + (Get-FreeHook "Q:" 500GB 500GB)
    Install-On $fat @("-Models", "muse", "-NoDeskDive", "-NonInteractive") @() $e
    Check "a drive whose files end at 4 GB: it stops before the download and says why" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*formatted as FAT32[^\n]*4 GB[^\n]*NTFS" -and (Get-Requests) -eq "")
    Install-On $fat (@("-Models", "muse", "-NoDeskDive") + $link) @() (Get-FreeHook "Q:" 500GB 500GB)
    Check "before a copy too" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*formatted as FAT32" -and -not (Test-Pack "muse"))
}

Scenario "space-copy-cut-off" {
    New-SparsePack (Join-Path $script:root "models\$($names['muse']).copying") 15GB
    $from = Join-Path $Work "whole pack"; New-SparsePack (Join-Path $from $names["muse"]) $realSize["muse"]      # 18.0 GB
    foreach ($free in 5, 3) {
        $e = Get-FreeHook "Q:" ($free * 1GB) ($free * 1GB); $e.EMERALD_TEST_SIZES = "real"
        Install @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun", "-Source", $from) @() $e
        if ($free -eq 5) { Check "15 of 18 GB were copied and 5 are free: it fits, because the rest of that copy is overwritten" ($code -eq 0 -and (Get-Step 1) -match "need about 4 GB") }
        else { Check "with 3 GB free it does not" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*3\.0 GB is free") }
    }
}

Scenario "space-drive-fills-up" {      # another program fills the drive while the pack arrives
    Use-OtherDrive {
        param($d)
        Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
        Install-On { param($f) function script:Get-WrongAnswer { throw (New-Object IO.IOException "There is not enough space on the disk. (test)", -2147024784) } } $fetchMuse
        Check "the message names the drive the pack was written to" ($text -match "no room left on $d")
    }
}

Scenario "space-link-falls-back" {
    # Windows refuses the link: the function that makes it is replaced after all the installer's files are loaded
    $refuse = { param($f) function script:New-HardLink([string]$Path, [string]$Target) { throw "Windows refused the link (test)" } }
    $hook = Get-FreeHook "Q:" 1.5GB 1.5GB
    Install-On $refuse (@("-Models", "qwen4", "-NoDeskDive") + $link) @() $hook
    $left = @(Get-ChildItem -LiteralPath (Join-Path $script:root "models") -Force -ErrorAction SilentlyContinue)
    Check "no room for the copy: it stops, says why and leaves nothing half copied" ($code -eq 1 -and $text -match "a copy needs[^\n]*GB[^\n]*1\.5 GB[^\n]*free" -and $left.Count -eq 0)
    Reset-Tree
    $hook = Get-FreeHook "Q:" 100GB 100GB
    Install-On $refuse (@("-Models", "qwen4", "-NoDeskDive") + $link) @() $hook
    Check "with room it copies, as before" ($code -eq 0 -and (Test-Pack "qwen4") -and $text -match "copying instead")
}

Scenario "space-drive-without-links" {
    $exfat = { param($f) function script:Get-DriveFormat([string]$Path) { return "exFAT" } }
    Install-On $exfat (@("-Models", "qwen4", "-NoDeskDive") + $link)
    $n = @(& fsutil.exe hardlink list (Join-Path $script:root "models\$($names['qwen4'])")).Count
    Check "on a drive without hard links it plans a copy from the start and says why" ($code -eq 0 -and $n -eq 1 -and (Get-Step 1) -match "\[WARN\][^\n]*exFAT[^\n]*copied" -and $text -notmatch "hard link failed")
}

Scenario "space-models-place" {
    # where the link's own words lead: asked with a stand-in for Get-Item, because only an administrator may make a symbolic link
    $t = Join-Path $out "place.ps1"; $i = (Join-Path $root "installer").Replace("'", "''")
    [IO.File]::WriteAllText($t, @"
. '$i\install-onedrive.ps1'
`$modelsDir = 'C:\Emerald\models'
foreach (`$to in 'D:\store', '..\store', 'store', '\elsewhere', 'Volume{0}\', 'UNC\nas\models') {
    function Get-Item { return New-Object psobject -Property @{ Attributes = [IO.FileAttributes]::ReparsePoint; Target = @(`$to) } }
    "`$to -> `$(Get-ModelsPlace)"
}
"@)
    Invoke-Script $t
    foreach ($want in 'D:\store -> D:\store', '..\store -> C:\store', 'store -> C:\Emerald\store', '\elsewhere -> C:\elsewhere', 'Volume{0}\ -> C:\Emerald\models', 'UNC\nas\models -> \\nas\models') {
        Check "a link to $($want -replace ' -> ', ' leads to ')" ($text.Contains($want))
    }
}
