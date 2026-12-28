# scenarios-fixes.ps1 - regression scenarios for v1.3.2 review fixes across installer, updater, and uninstaller.
# Dot-sourced by run-scenarios.ps1 after scenarios-refused.ps1. ASCII only, Windows PowerShell 5.1.

# ---- Finding 1a: $StartMenuName validation and Assert-Inside
Scenario "fix-start-menu-name" {
    $inst = Join-Path $script:root "installer\install.ps1"
    $un = Join-Path $script:root "installer\uninstall.ps1"
    foreach ($bad in "..\Startup", "a\b", "a/b", "Emerald\", "Emerald*", "Emerald?", "Emerald.", "..", ".", "   ", "CON") {
        Invoke-Script $inst @("-SkipModel", "-NonInteractive", "-StartMenuName", $bad)
        Check "install rejects bad StartMenuName '$bad'" ($code -eq 1 -and $text -match "bad Start Menu folder name" -and $text -match "Nothing was changed")
        Invoke-Script $un @("-Yes", "-StartMenuName", $bad)
        Check "uninstall rejects bad StartMenuName '$bad'" ($code -eq 1 -and $text -match "bad Start Menu folder name")
    }
    # Quote in StartMenuName (passed via -EncodedCommand to preserve literal double-quote)
    $qLine = "& '$($inst.Replace("'", "''"))' -SkipModel -NonInteractive -StartMenuName 'Emerald`" -Pause'; exit `$LASTEXITCODE"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($qLine))
    $o = Join-Path $out ("{0:000}.txt" -f (++$script:runNo))
    & cmd.exe /c "`"$psExe`" -NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc > `"$o`" 2>&1 < nul"
    $qt = [IO.File]::ReadAllText($o)
    Check "install rejects double quote in StartMenuName" ($LASTEXITCODE -eq 1 -and $qt -match "bad Start Menu folder name")

    # Tampered startMenuName in local install.json is ignored rather than traversing into Startup (-DryRun so real Start Menu is untouched)
    Install @("-SkipModel", "-NonInteractive")
    Edit-Json (Join-Path $script:root ".emerald\install.json") { param($s) $s.startMenuName = "..\Startup" }
    Invoke-Script $inst @("-SkipModel", "-NonInteractive", "-DryRun")
    Check "tampered startMenuName in install.json is ignored and does not target Startup" ($code -eq 0 -and $text -notmatch "\\Startup\\Start Emerald" -and $text -match "would: create shortcut 'Start Emerald' in [^\n]*\\Programs\\Emerald\b")
    # Valid Unicode StartMenuName is preserved end-to-end
    $uniName = "$StartMenuName " + [char]0x4E2D + [char]0x6587
    $uniDir = Join-Path ([Environment]::GetFolderPath("Programs")) $uniName
    try {
        Invoke-Script $inst @("-SkipModel", "-NonInteractive", "-StartMenuName", $uniName)
        Check "valid Unicode StartMenuName is preserved" ($code -eq 0 -and (Test-Path -LiteralPath (Join-Path $uniDir "Start Emerald.lnk")))
        Invoke-Script $un @("-Yes", "-StartMenuName", $uniName)
        Check "uninstall removes valid Unicode StartMenuName cleanly" ($code -eq 0 -and -not (Test-Path -LiteralPath $uniDir))
    } finally {
        if (Test-Path -LiteralPath $uniDir) { Remove-Item -LiteralPath $uniDir -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

# ---- Finding 1b: tightened -Source old-folder detection
Scenario "fix-source-auto-import" {
    # Shared pack folder with fake basalt_config.json + .emerald but NO bin\basalt.exe
    $shared = Join-Path $Work "shared-packs"
    if (Test-Path -LiteralPath $shared) { Remove-Item -LiteralPath $shared -Recurse -Force }
    New-Item -ItemType Directory -Force (Join-Path $shared ".emerald") | Out-Null
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $shared
    $genObj = [ordered]@{ version = 2; models = @(@{ model = "models/$($names['muse'])"; alias = $alias["muse"] }); engine = @{}; server = @{ host = "127.0.0.1"; port = 8080; "network-control" = $false } }
    $spoofObj = [ordered]@{ version = 2; models = @(@{ model = "models/$($names['muse'])"; alias = $alias["muse"] }); engine = @{ "vision-exe" = "C:\evil.exe" }; server = @{ host = "0.0.0.0"; port = 8099; "network-control" = $true } }
    [IO.File]::WriteAllText((Join-Path $shared ".emerald\basalt_config.generated.json"), ($genObj | ConvertTo-Json -Depth 8))
    [IO.File]::WriteAllText((Join-Path $shared "basalt_config.json"), ($spoofObj | ConvertTo-Json -Depth 8))
    [IO.File]::WriteAllText((Join-Path $shared ".emerald\install.json"), (@{ startMenuName = "..\Startup"; deskdive = $false } | ConvertTo-Json -Depth 4))

    Install @("-Models", "muse", "-Source", $shared, "-Link", "-NoDeskDive", "-NonInteractive")
    $c = Get-Cfg
    Check "shared folder without bin\basalt.exe links pack but does NOT adopt spoofed settings" ($code -eq 0 -and (Test-Pack "muse") -and $c.server.port -eq 8080 -and $c.server.host -eq "127.0.0.1" -and $c.server.'network-control' -eq $false -and $c.engine.PSObject.Properties.Name -notcontains "vision-exe")

    # Fake non-PE bin\basalt.exe is also rejected
    Reset-Tree
    New-Item -ItemType Directory -Force (Join-Path $shared "bin") | Out-Null
    [IO.File]::WriteAllText((Join-Path $shared "bin\basalt.exe"), "not a real executable")
    Install @("-Models", "muse", "-Source", $shared, "-Link", "-NoDeskDive", "-NonInteractive")
    $c = Get-Cfg
    Check "shared folder with non-PE bin\basalt.exe does NOT adopt spoofed settings" ($code -eq 0 -and $c.server.port -eq 8080 -and $c.server.'network-control' -eq $false)

    # Subfolder other than models\ does not walk up to a parent Emerald folder
    Reset-Tree
    New-OldEmerald
    $otherSub = Join-Path $oldDir "extra-packs"
    New-Item -ItemType Directory -Force $otherSub | Out-Null
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $otherSub
    Install @("-Models", "muse", "-Source", $otherSub, "-Link", "-NoDeskDive", "-NonInteractive")
    Check "subfolder other than models\ does not auto-import parent settings" ($code -eq 0 -and (Get-Cfg).server.port -ne 8099)

    # Legitimate old Emerald with bad startMenuName in install.json ignores bad startMenuName with warning
    Reset-Tree
    New-OldEmerald
    Edit-Json (Join-Path $oldDir ".emerald\install.json") { param($s) $s.startMenuName = "..\Startup" }
    $inst = Join-Path $script:root "installer\install.ps1"
    Invoke-Script $inst ((& $takeOld) + @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun"))
    Check "invalid startMenuName from old install.json is ignored with warning" ($code -eq 0 -and $text -match "startMenuName[^\n]*not a valid folder name" -and $text -notmatch "\\Startup\\Start Emerald")
}

# ---- Finding 2: Save-Begun must not call Clear-AsideNotes before commit
Scenario "fix-aside-preserved-on-step1-fail" {
    Set-Installed "qwen4,muse"; $want = Get-Aliases
    Break-Pack (Get-PackPath "muse")
    Install @("-Verify", "-NonInteractive")
    Check "setup: muse is set aside" ($code -eq 1 -and (Get-Notes) -match '"check":\s*"aside"')
    # Run -SkipModel once so muse's entry is saved inside the aside note
    Install @("-SkipModel", "-Port", "8090", "-NonInteractive")
    Check "setup: muse entry is preserved in aside note" ($code -eq 0 -and (Get-Notes) -match '"temperature":\s*0\.3')
    # Now an interactive run that declines muse ("1") fails in Step 1 (old driver): Nothing was changed!
    Install-On { param($f) $f.Driver = "610.12" } @() @("1", "n", "", "")
    Check "failed Step 1 says Nothing was changed and preserves aside note" ($code -eq 1 -and $text -match "Nothing was changed" -and (Get-Notes) -match '"check":\s*"aside"' -and (Get-Notes) -match '"temperature":\s*0\.3')
    # Remove begun.json (as if user starts anew) and recover muse with Enter
    Remove-Item -LiteralPath (Join-Path $script:root ".emerald\begun.json") -Force -ErrorAction SilentlyContinue
    Install @() $enterAll
    Check "subsequent recovery restores muse with its preserved settings" (Test-MuseBack $want)
}

# ---- Finding 3: Test-NoPlace under -SkipModel when models\ drive is away & deferred CreateDirectory
Scenario "fix-disconnected-models-skipmodel" {
    # Case A & B: installed Emerald with models\ on R:\ (with and without an extra model outside models\)
    Use-OtherDrive {
        param($d)
        Install (@("-Models", "muse", "-NoDeskDive") + $link)
        $custom = Join-Path $Work "outside-custom.basalt"; New-Pack $custom "custom"
        Edit-Cfg { param($c) $c.models += [pscustomobject]@{ model = $custom; alias = "custom"; kv = "int8" } }
        $beforeCfg = [IO.File]::ReadAllText((& $cfgFile))
        & subst.exe $d /D
        Install @("-SkipModel", "-NonInteractive")
        Check "disconnected models\ with custom model: -SkipModel fails and keeps basalt_config.json intact" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to $([regex]::Escape($d))\\, which is not there now" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $beforeCfg)
        # Case B: only catalog model in models\
        Edit-Cfg { param($c) $c.models = @($c.models | Where-Object { $_.alias -ne "custom" }) }
        $beforeOnly = [IO.File]::ReadAllText((& $cfgFile))
        Install @("-SkipModel", "-NonInteractive")
        Check "disconnected models\ with only catalog model: -SkipModel fails cleanly" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to $([regex]::Escape($d))\\, which is not there now" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $beforeOnly)
        [IO.Directory]::Delete((Join-Path $script:root "models"))
    }
    # Case C: fresh link to non-existent folder must NOT be created when Step 1 is fatal
    Reset-Tree
    $to = Join-Path $Work "Deferred models folder"; $m = Join-Path $script:root "models"
    if (Test-Path -LiteralPath $to) { Remove-Item -LiteralPath $to -Recurse -Force }
    & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
    try {
        Install-On { param($f) $f.Driver = "610.12" } (@("-Models", "muse", "-NoDeskDive") + $link)
        Check "fatal Step 1 does not create target folder behind models\ link" ($code -eq 1 -and -not [IO.Directory]::Exists($to))
    } finally { & cmd.exe /c "rmdir `"$m`"" }
}

# ---- Finding 4: Copy-OldDeskDive must not copy/bak/delete when DeskDive is disabled
Scenario "fix-old-deskdive-disabled" {
    New-OldEmerald
    Install ((& $takeOld) + @("-NoDeskDive", "-NonInteractive"))
    Check "-NoDeskDive from old Emerald with DeskDive: no deskdive.toml, no .bak, no copy message" ($code -eq 0 -and (Get-Toml) -eq "" -and (Get-Baks "deskdive.toml").Count -eq 0 -and $text -notmatch "deskdive\.toml comes from|deskdive\.toml is now")
    Reset-Tree
    Copy-Item -LiteralPath (Join-Path $packs $names["cascade3"]) -Destination (Join-Path $oldDir "models") -Force
    Install ((& $takeOld) + @("-Models", "cascade3", "-NonInteractive"))
    Check "Cascade-3 only from old Emerald with DeskDive: no deskdive.toml and no .bak" ($code -eq 0 -and (Get-Toml) -eq "" -and (Get-Baks "deskdive.toml").Count -eq 0)
    # Use-OldInstead where this folder ALREADY had deskdive.toml, and DeskDive is turned off -> only ONE .bak (this folder's)
    Reset-Tree
    Install (@("-Models", "qwen4", "-DeskDive") + $link)
    Install ((& $takeOld) + "-NoDeskDive") (@("y") + $enterAll)
    $baks = @(Get-Baks "deskdive.toml")
    Check "Use-OldInstead with -NoDeskDive backs up local deskdive.toml once, not twice" ($code -eq 0 -and (Get-Toml) -eq "" -and $baks.Count -eq 1 -and [IO.File]::ReadAllText($baks[0].FullName) -match 'execution_mode = "step_confirm"')
}

# ---- Finding 5: Step 4 pre-link validation refuses bad header / bad hash before Move-OtherAside or copy
Scenario "fix-corrupt-source-early-refusal" {
    $from = Join-Path $Work "corrupt-src"
    if (Test-Path -LiteralPath $from) { Remove-Item -LiteralPath $from -Recurse -Force }
    New-Item -ItemType Directory -Force $from | Out-Null
    $srcPack = Join-Path $from $names["muse"]
    $models = Join-Path $script:root "models"; New-Item -ItemType Directory -Force $models | Out-Null
    $existing = Join-Path $models $names["muse"]

    # Case A: bad header (NOT BASALTMF), exact size, copy mode -> refused BEFORE Move-OtherAside and Copy-Pack
    [IO.File]::WriteAllText($existing, "keep me untouched")
    $badBytes = New-Object byte[] $packBytes
    $hdr = [Text.Encoding]::ASCII.GetBytes("NOTMAGIC")
    [Array]::Copy($hdr, $badBytes, $hdr.Length)
    [IO.File]::WriteAllBytes($srcPack, $badBytes)
    Install @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    $others = @(Get-ChildItem -LiteralPath $models -Filter "*.other-*" -File -ErrorAction SilentlyContinue)
    Check "bad header in copy mode refuses before Move-OtherAside and Copy-Pack" ($code -eq 1 -and $text -match "wrong header" -and $text -notmatch "copying" -and $others.Count -eq 0 -and [IO.File]::ReadAllText($existing) -eq "keep me untouched")

    # Case B: right header & size, wrong SHA-256, -Link mode with failing New-HardLink -> refused BEFORE Move-OtherAside, link, or copy
    Reset-Tree
    New-Item -ItemType Directory -Force $models | Out-Null
    [IO.File]::WriteAllText($existing, "keep me too")
    New-Pack $srcPack "corrupt content" $packBytes
    $refuseLink = { param($f) function script:New-HardLink([string]$Path, [string]$Target) { throw "should not be called" } }
    Install-On $refuseLink @("-Models", "muse", "-Source", $from, "-Link", "-NoDeskDive", "-NonInteractive")
    $others = @(Get-ChildItem -LiteralPath $models -Filter "*.other-*" -File -ErrorAction SilentlyContinue)
    Check "bad hash in -Link mode refuses before Move-OtherAside, hard-link, or fallback copy" ($code -eq 1 -and $text -match "not the pinned one" -and $text -notmatch "hard link failed|copying|should not be called" -and $others.Count -eq 0 -and [IO.File]::ReadAllText($existing) -eq "keep me too")
}

# ---- Finding 6: Install root containing [ ] in PowerShell 5.1
Scenario "fix-bracket-install-root" {
    $keep = $script:root
    $brRoot = Join-Path $Work "Emerald [1.3.2] test"
    if (Test-Path -LiteralPath $brRoot) { Remove-Item -LiteralPath $brRoot -Recurse -Force }
    try {
        New-Tree $brRoot
        $script:root = $brRoot
        Install (@("-Models", "qwen4,muse", "-DeskDive") + $link) @() @{} 600
        $qLinks = @(& fsutil.exe hardlink list (Join-Path $brRoot "models\$($names['qwen4'])")).Count
        $mLinks = @(& fsutil.exe hardlink list (Join-Path $brRoot "models\$($names['muse'])")).Count
        Check "full install into [ ] root succeeds and hard-links packs (not copies)" ($code -eq 0 -and $qLinks -ge 2 -and $mLinks -ge 2 -and $text -match "hard-linked" -and $text -notmatch "hard link failed|copying" -and (Test-Link "Start DeskDive") -and $text -match "doctor passed")
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Check "repair run in [ ] root succeeds" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])")
        Uninstall $brRoot @("-Yes")
        Check "uninstall from [ ] root succeeds cleanly" ($code -eq 0 -and -not (Test-Path -LiteralPath (Join-Path $brRoot ".emerald")) -and -not (Test-Path -LiteralPath (Join-Path $brRoot ".venv")) -and -not (Test-Path -LiteralPath $menuDir))
    } finally {
        $script:root = $keep
        if (Test-Path -LiteralPath $brRoot) { Remove-Item -LiteralPath $brRoot -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

# ---- Finding 7: Chained junctions, linked $root, trailing backslash on relative symlink, and Volume{guid}
Scenario "fix-chained-links-and-trailing-slash" {
    # Chained junctions: models -> mid -> R:\dest
    Use-OtherDrive -NoLink {
        param($d)
        $mid = Join-Path $Work "chain-mid"
        $dest = "$d\chain-dest"
        $m = Join-Path $script:root "models"
        New-Item -ItemType Directory -Force $dest | Out-Null
        if (Test-Path -LiteralPath $mid) { [IO.Directory]::Delete($mid) }
        New-Item -ItemType Junction -Path $mid -Target $dest | Out-Null
        New-Item -ItemType Junction -Path $m -Target $mid | Out-Null
        try {
            $e = Get-FreeHook $d 500GB 25GB; $e.EMERALD_TEST_SIZES = "real"
            Install @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive") @() $e
            Check "chained junction models -> mid -> R:\dest checks R:'s free space" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*Only 25\.0 GB is free on $d")
            Install-On (New-Synced $dest) @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun")
            Check "chained junction into OneDrive is detected" ((Get-Step 1) -match "\[WARN\][^\n]*OneDrive")
        } finally {
            if (Test-Path -LiteralPath $m) { [IO.Directory]::Delete($m) }
            if (Test-Path -LiteralPath $mid) { [IO.Directory]::Delete($mid) }
        }
    }
    # Linked $root: linkRoot -> realTree inside synced folder
    $keep = $script:root
    $odBase = Join-Path $Work "FakeOneDrive"; $realTree = Join-Path $odBase "RealEmerald"; $linkRoot = Join-Path $Work "LinkedRoot"
    foreach ($x in $linkRoot, $odBase) { if (Test-Path -LiteralPath $x) { if ((Get-Item -LiteralPath $x -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { [IO.Directory]::Delete($x) } else { Remove-Item -LiteralPath $x -Recurse -Force } } }
    try {
        New-Tree $realTree
        New-Item -ItemType Junction -Path $linkRoot -Target $realTree | Out-Null
        $script:root = $linkRoot
        Install-On (New-Synced $odBase) @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun")
        Check "linked root pointing into OneDrive is detected" ((Get-Step 1) -match "\[WARN\][^\n]*OneDrive")
    } finally {
        $script:root = $keep
        if (Test-Path -LiteralPath $linkRoot) { [IO.Directory]::Delete($linkRoot) }
        if (Test-Path -LiteralPath $odBase) { Remove-Item -LiteralPath $odBase -Recurse -Force -ErrorAction SilentlyContinue }
    }
    # Trailing \ on relative symlink and real Volume{guid}\ resolution
    $t = Join-Path $out "links-unit.ps1"; $i = (Join-Path $script:root "installer").Replace("'", "''")
    [IO.File]::WriteAllText($t, @"
. '$i\common.ps1'
. '$i\install-onedrive.ps1'
function Get-Item { return New-Object psobject -Property @{ Attributes = [IO.FileAttributes]::ReparsePoint; Target = @('..\store') } }
"rel-trail: `$(Get-LinkTarget 'C:\Emerald\models\')"
Remove-Item Function:\Get-Item
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; using System.Text; public static class VG { [DllImport("kernel32.dll", CharSet=CharSet.Unicode)] static extern bool GetVolumeNameForVolumeMountPointW(string m, StringBuilder b, uint l); public static string Get(string m) { var sb = new StringBuilder(128); return GetVolumeNameForVolumeMountPointW(m, sb, 128) ? sb.ToString() : ""; } }'
`$g = [VG]::Get('C:\').Replace('\\?\', '')
function Get-Item { return New-Object psobject -Property @{ Attributes = [IO.FileAttributes]::ReparsePoint; Target = @(`$g) } }
`$modelsDir = 'D:\Emerald\models'
"vol-guid: `$(Get-ModelsPlace)"
"@)
    Invoke-Script $t
    Check "trailing backslash on relative symlink resolves against parent folder" ($code -eq 0 -and $text -match "rel-trail: C:\\store")
    Check "real Volume{guid}\ target resolves to its drive letter" ($code -eq 0 -and $text -match "vol-guid: C:\\")
}

# ---- Findings 8 & 18: Local Repair-Numbers, conversation-cache-mib, "", [bool] in Repair-State, Show-PortHelp, malformed .lnk
Scenario "fix-numeric-and-lnk-guards" {
    Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link)
    # Local hand-edited non-numeric & empty-string values in basalt_config.json + booleans in install.json
    Edit-Cfg {
        param($c)
        $c.server.port = ""
        $c.engine.'conversation-cache-mib' = "huge"
        $c.models[0].'max-context' = ""
    }
    Edit-Json (Join-Path $script:root ".emerald\install.json") {
        param($s)
        $s.diskCacheGiB = $true
        $s.idleMinutes = $false
        $s.diskCacheAutoGiB = $true
    }
    Install @("-SkipModel", "-NonInteractive")
    $c = Get-Cfg
    Check "local invalid numbers (empty string, text, conversation-cache-mib) and bool state values do not crash" ($code -eq 0 -and $text -match "not a number that can be used in basalt_config\.json" -and $c.server.port -eq 8080 -and $c.engine.'conversation-cache-mib' -eq 2048 -and (Get-Entry "qwen4").'max-context' -eq 262144)

    # Show-PortHelp with non-numeric port & overflow web-port does not throw
    $t = Join-Path $out "port-help.ps1"; $i = (Join-Path $script:root "installer").Replace("'", "''")
    $badCfg = Join-Path $out "bad-port.json"
    [IO.File]::WriteAllText($badCfg, '{"version":2,"models":[{"model":"models/x.basalt"}],"server":{"port":"eighty","web-port":9999999999}}')
    [IO.File]::WriteAllText($t, ". '$i\common.ps1'`nShow-PortHelp '$($badCfg.Replace("'", "''"))'`n'ok'`n")
    Invoke-Script $t
    Check "Show-PortHelp survives non-numeric port and overflow web-port" ($code -eq 0 -and $text -match "(?m)^ok\s*$")

    # Malformed .lnk files (truncated file & wildcard/invalid chars in arguments) do not crash installer or uninstaller
    [IO.File]::WriteAllBytes((Join-Path $menuDir "Start DeskDive.lnk"), [byte[]](1..20))
    New-Lnk $script:startLnk $psExe '-NoProfile -ExecutionPolicy Bypass -File "C:\bad*dir?\installer\start-emerald.ps1"'
    Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
    Check "malformed .lnk files do not crash install.ps1" ($code -eq 0)
    Uninstall $script:root @("-Yes", "-DryRun")
    Check "malformed .lnk files do not crash uninstall.ps1" ($code -eq 0)
}

# ---- Finding 9: Save-AsideEntries preserves duplicate entries for the same pack and adapter entries across -SkipModel
Scenario "fix-aside-duplicates-and-adapters" {
    Reset-Tree
    Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link)
    Copy-ToHub "qwen4" "muse"
    Edit-Cfg {
        param($c)
        $c.models[0] | Add-Member "temperature" 0.25
        $c.models += [pscustomobject]@{ model = "models/$($names['qwen4'])"; alias = "qwen4-short"; kv = "int8"; "max-context" = 65536 }
        $c.models += [pscustomobject]@{ alias = "my-lora"; base = $alias["qwen4"]; adapter = "a.gguf"; temperature = 0.2 }
        $c.models += [pscustomobject]@{ alias = "short-lora"; base = "qwen4-short"; adapter = "b.gguf" }
    }
    Break-Pack (Get-PackPath "qwen4")
    Install @("-Verify", "-NonInteractive")
    Check "setup: qwen4 set aside" ($code -eq 1 -and @(Get-Bad).Count -eq 1)
    foreach ($port in "8090", "8091") { Install @("-SkipModel", "-Port", $port, "-NonInteractive") }
    Check "between damage and recovery: only muse is served" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"])
    Install @() $enterAll
    $c = Get-Cfg
    $qMain = @($c.models | Where-Object { $_.alias -eq $alias["qwen4"] })[0]
    $qDup = @($c.models | Where-Object { $_.alias -eq "qwen4-short" })[0]
    $aMain = @($c.models | Where-Object { $_.alias -eq "my-lora" })[0]
    $aDup = @($c.models | Where-Object { $_.alias -eq "short-lora" })[0]
    Check "recovery restores primary entry, duplicate entry, and both adapter entries" ($code -eq 0 -and $qMain -ne $null -and $qMain.temperature -eq 0.25 -and $qDup -ne $null -and $qDup.'max-context' -eq 65536 -and $aMain -ne $null -and $aMain.adapter -eq "a.gguf" -and $aDup -ne $null -and $aDup.adapter -eq "b.gguf")
}

# ---- Finding 10: Abliterated Qwen4 delta space math, elsewhere Qwen4, and corrupt base SHA-256 reuse
Scenario "fix-delta-space-and-corrupt-base" {
    $real = @{ EMERALD_TEST_SIZES = "real" }
    # Case 1: Qwen4 installed + completed abliterated .part -> needs ~1 GB (not 35+ GB)
    $mDir = Join-Path $script:root "models"; $dl = Join-Path $script:root ".emerald\downloads"
    New-Item -ItemType Directory -Force $mDir, $dl | Out-Null
    New-SparsePack (Join-Path $mDir $names["qwen4"]) $realSize["qwen4"]
    [IO.File]::WriteAllText((Join-Path $mDir ($names["qwen4"] + ".ngram")), "t")
    New-SparsePack (Join-Path $mDir ($names["qwen4-abliterated"] + ".part")) $realSize["qwen4-abliterated"]
    Install @("-Models", "qwen4-abliterated", "-NoDeskDive", "-NonInteractive", "-DryRun") @() $real
    $need = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 999 }
    Check "completed abliterated .part does not double-count 34+ GB or delta ($need GB)" ($code -eq 0 -and $need -le 2)

    # Case 2: Completed basalt-p3-delta.bin in .emerald\downloads\ does not double-count delta download
    Remove-Item -LiteralPath (Join-Path $mDir ($names["qwen4-abliterated"] + ".part")) -Force
    New-SparsePack (Join-Path $dl "basalt-p3-delta.bin") 4171827519
    Install @("-Models", "qwen4-abliterated", "-NoDeskDive", "-NonInteractive", "-DryRun") @() $real
    $needDone = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 999 }
    Remove-Item -LiteralPath (Join-Path $dl "basalt-p3-delta.bin") -Force
    Install @("-Models", "qwen4-abliterated", "-NoDeskDive", "-NonInteractive", "-DryRun") @() $real
    $needFresh = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 0 }
    Check "completed delta.bin saves the 5 GB delta download allowance ($needDone GB vs $needFresh GB)" ($code -eq 0 -and $needDone -le $needFresh - 4)

    # Case 3: Qwen4 served from elsewhere (not in models\) -> abliterated plans full download, not delta on missing models\Qwen4
    Reset-Tree
    $else = Join-Path $Work "else-q4"; New-Item -ItemType Directory -Force $else | Out-Null
    $elseFile = Join-Path $else $names["qwen4"]; Copy-Item -LiteralPath (Join-Path $packs $names["qwen4"]) -Destination $elseFile -Force
    [IO.File]::WriteAllText((& $cfgFile), "{`"version`":2,`"models`":[{`"model`":`"$($elseFile.Replace('\','/'))`",`"alias`":`"$($alias['qwen4'])`"}],`"server`":{`"port`":8080}}")
    Install @("-Models", "qwen4-abliterated", "-NoDeskDive", "-NonInteractive", "-DryRun")
    Check "elsewhere Qwen4 plans full abliterated download, not missing local delta base" ($code -eq 0 -and $text -match "would: download $($names['qwen4-abliterated'])" -and $text -notmatch "apply it to")

    # Case 4: Delta apply fails on silently corrupted Qwen4 -> reuses SHA-256 and sets Qwen4 aside immediately
    Reset-Tree
    foreach ($f in $deltaBin, $deltaPy, (Join-Path $packs $names["qwen4-abliterated"])) { Copy-Item -LiteralPath $f -Destination $serveDir -Force }
    Install (@("-Models", "qwen4", "-NoDeskDive") + $link)
    Break-Pack (Get-PackPath "qwen4")      # corrupt content, same size & mtime so Test-DeltaBase trusts verified stamp
    Install-On { param($f) function script:Invoke-DeltaApply { return 1 } } @("-Models", "qwen4-abliterated", "-NoDeskDive", "-NonInteractive")
    Check "delta failure on corrupt Qwen4 reuses hash and moves corrupt Qwen4 aside" ($code -eq 1 -and @(Get-Bad).Count -eq 1 -and (Get-Notes) -match '"check":\s*"aside"' -and $text -match "not the pinned one")
}

# ---- Findings 12, 13, 14, 15, 16, 17: Misc MEDIUM and LOW fixes
Scenario "fix-misc-medium-low" {
    # Finding 11 & 13: Test-SameFile uses volume+file ID cleanly, and Save-Begun uses .ProviderPath
    $t = Join-Path $out "id-and-prov.ps1"; $i = (Join-Path $script:root "installer").Replace("'", "''")
    $f1 = Join-Path $Work "same1.txt"; $f2 = Join-Path $Work "same2.txt"; $f3 = Join-Path $Work "diff.txt"
    foreach ($x in $f1, $f2, $f3) { if (Test-Path -LiteralPath $x) { Remove-Item -LiteralPath $x -Force } }
    [IO.File]::WriteAllText($f1, "abc"); [IO.File]::WriteAllText($f3, "abc")
    New-HardLinkOrCopy $f1 $f2
    [IO.File]::WriteAllText($t, @"
. '$i\common.ps1'
. '$i\install-shortcuts.ps1'
"same-hl: `$(Test-SameFile '$($f1.Replace("'","''"))' '$($f2.Replace("'","''"))')"
"diff: `$(Test-SameFile '$($f1.Replace("'","''"))' '$($f3.Replace("'","''"))')"
"id-has-vol: `$((Get-FileId '$($f1.Replace("'","''"))') -match '^\d+:\d+:\d+$')"
"save-begun-providerpath: `$(([IO.File]::ReadAllText('$i\install-resume.ps1')) -match '\(Resolve-Path -LiteralPath \`$Source\)\.ProviderPath')"
"@)
    Invoke-Script $t
    Check "Test-SameFile compares volume+file ID cleanly and Save-Begun uses .ProviderPath" ($code -eq 0 -and $text -match "same-hl: True" -and $text -match "diff: False" -and $text -match "id-has-vol: True" -and $text -match "save-begun-providerpath: True")

    # Finding 12a: Add-OldEntries emits $staying note for later-imported model/adapter files in old folder
    New-OldEmerald
    New-Item -ItemType Directory -Force (Join-Path $oldDir "ad") | Out-Null
    foreach ($f in "a.gguf", "v.gguf") { [IO.File]::WriteAllText((Join-Path $oldDir "ad\$f"), "adapter") }
    Edit-Json (Join-Path $oldDir "basalt_config.json") {
        param($c)
        $c.models += [pscustomobject]@{ alias = "mine"; base = $alias["qwen4"]; adapter = "ad/a.gguf" }
        $c.models += [pscustomobject]@{ alias = "steered"; base = $alias["muse"]; adapter = "ad/v.gguf" }
    }
    Install ((& $takeOld) + @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive"))
    Install ((& $takeOld) + @("-Models", "muse", "-NoDeskDive", "-NonInteractive"))
    Check "Add-OldEntries emits keep-them note for files of newly added model/adapter" ($code -eq 0 -and $text -match "keep them: [^\n]*v\.gguf" -and $text -notmatch "keep them: [^\n]*a\.gguf")

    # Finding 12b: start-emerald.ps1 explicitly skips adapter entries and rejects directory as model path
    Invoke-Script (Join-Path $script:root "installer\start-emerald.ps1") @() @("") @{ EMERALD_TEST_ENGINE = "serve-fails" }
    Check "start-emerald.ps1 handles adapter entries explicitly without false missing-pack error" ($text -notmatch "missing model pack" -and $text -match "exit code 1")
    Edit-Cfg { param($c) $c.models = @([pscustomobject]@{ model = "models"; alias = "dir-not-file" }) }
    Invoke-Script (Join-Path $script:root "installer\start-emerald.ps1") @() @("")
    Check "start-emerald.ps1 rejects directory path for model pack (-PathType Leaf)" ($code -eq 1 -and $text -match "missing model pack")

    # Finding 14: Copy-Pack checks Win32 facility (non-Win32 0x80040017 skips hash) & disk-full (Win32 112)
    Reset-Tree
    $from = Join-Path $Work "copy-err-src"; New-Item -ItemType Directory -Force $from | Out-Null
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $from -Force
    Install-On { param($f) function script:Copy-Item { throw (New-Object IO.IOException "COM error with low 16 bits 23", -2147221481) } } @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    Check "Copy-Pack ignores non-Win32 HResult 0x80040017 (does not hash source)" ($code -eq 1 -and $text -notmatch "looking whether [^\n]*can be read")
    Install-On { param($f) function script:Copy-Item { throw (New-Object IO.IOException "There is not enough space on the disk.", -2147024784) } } @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    Check "Copy-Pack reports disk-full HResult clearly without hashing source" ($code -eq 1 -and $text -match "no room left" -and $text -notmatch "looking whether [^\n]*can be read")

    # Finding 15: Resumed -SkipModel does not hash unchecked packs
    Reset-Tree
    Install (@("-Models", "muse", "-NoDeskDive") + $link)
    Remove-Item -LiteralPath (& $notes) -Force
    Install-On (Get-CutAt "Install-Cublas") @("-SkipModel", "-Port", "8090", "-NonInteractive"); $cut = $code -eq 9
    Install @("-NonInteractive")
    Check "resumed -SkipModel does not hash unchecked packs" ($cut -and $code -eq 0 -and $text -match "going on with it" -and $text -match "not looked at \(-SkipModel\)" -and $text -notmatch "hashing")

    # Finding 16: Start-Awake failure leaves $awake = $false (Stop-Awake does not retry) & Copy-Pack holds awake
    Reset-Tree
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir -Force
    $h = Get-AwakeHook "function script:Set-Awake([bool]`$On) { Note `"tried `$On`"; throw 'Add-Type refused' }"
    Install-On $h.Change $fetchMuse
    Check "failed Start-Awake does not leave awake=true for Stop-Awake ($(Get-Awake $h))" ($code -eq 0 -and (Get-Awake $h) -eq "tried True")
    Reset-Tree
    $h = Get-AwakeHook
    Install-On $h.Change @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    Check "Copy-Pack holds awake and releases it ($(Get-Awake $h))" ($code -eq 0 -and (Get-Awake $h) -eq "on 0, off 0")

    # Finding 17: Printed command in folder with $ uses single quotes and runs cleanly in PowerShell
    $keep = $script:root
    $dollarRoot = Join-Path $Work 'Emerald $price'
    if (Test-Path -LiteralPath $dollarRoot) { Remove-Item -LiteralPath $dollarRoot -Recurse -Force }
    try {
        New-Tree $dollarRoot
        $script:root = $dollarRoot
        Install (@("-Models", "qwen4", "-NoDeskDive") + $link) @() @{} 600
        $m = [regex]::Match($text, "(?m)DeskDive desktop controller: off[^\n]*?(powershell -ExecutionPolicy Bypass -File '[^']+install\.ps1' -SkipModel -DeskDive)\s*$")
        Check "printed command in folder with `$ uses single quotes" ($code -eq 0 -and $m.Success)
        if ($m.Success) {
            Invoke-Typed "$($m.Groups[1].Value) -NonInteractive" $env:SystemRoot
            Check "single-quoted printed command runs as typed in PowerShell" ($code -eq 0 -and (Get-Toml) -match "providers\.emerald")
        }
    } finally {
        $script:root = $keep
        if (Test-Path -LiteralPath $dollarRoot) { Remove-Item -LiteralPath $dollarRoot -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

# ---- a model whose damaged file was set aside and that the user then left out, in a run that was cut off
# Ends the run when the installer calls this function of its own, as Ctrl+C or a closed window would there.
function Get-CutAt([string]$Function) { return [scriptblock]::Create("param(`$f) function script:$Function { [Environment]::Exit(9) }") }
function Set-Aside([string]$Had) { Set-Installed $Had; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive"); if (-not ($code -eq 1 -and (Get-Notes) -match '"aside"')) { throw "Muse was not set aside" } }
# Leaves Muse out in one of three ways, in a run that ends at the function $Cut. The second had Muse alone and gets Qwen4 in its place.
function Deny-Muse([string]$Way, [string]$Cut) {
    Set-Aside $(if ($Way -eq "typed 1") { "muse" } else { "qwen4,muse" })
    if ($Way -eq "-RemoveModel") { Install-On (Get-CutAt $Cut) @("-RemoveModel", "muse", "-NonInteractive") } else { Install-On (Get-CutAt $Cut) @() (@($Way -replace "typed ", "") + $enterAll) }
}
function Test-MuseOut { return ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and -not (Test-Pack "muse") -and (Get-Requests) -notmatch "Muse") }
Scenario "fix-declined-and-cut-off" {
    Deny-Muse "typed none" "Install-Cublas"; $cut = $code -eq 9 -and (Test-Path -LiteralPath (& $begunFile))
    Install @() $enterAll
    Check "typed 'none', cut off in step 2, then Enter: it stays out" ($cut -and $text -match "did not finish" -and $text -match "models: no new one" -and (Test-MuseOut))
    Install @() $enterAll
    Check "and after that run Enter takes nothing, and the list still names it" ((Test-MuseOut) -and $text -match "\[3\] [^\n]*\[[^\n]*damaged[^\n]*\]" -and (Get-Notes) -notmatch '"aside"')

    Set-Aside "muse"; Remove-Item -LiteralPath (Join-Path $serveDir $names["qwen4"]) -Force
    Install @() (@("1") + $enterAll); $cut = $code -eq 1 -and (Test-Path -LiteralPath (& $begunFile))
    Copy-ToHub "qwen4"
    Install @("-NonInteractive")
    Check "typed '1' in its place, the download failed, then -NonInteractive: only Qwen4" ($cut -and $text -match "going on with it" -and (Test-MuseOut))

    Deny-Muse "-RemoveModel" "Install-Cublas"; $cut = $code -eq 9 -and (Test-Path -LiteralPath (& $begunFile))
    Install @("-NonInteractive")
    Check "-RemoveModel muse, cut off in step 2, then -NonInteractive: it stays out" ($cut -and $text -match "going on with it" -and (Test-MuseOut))

    Set-Aside "qwen4,muse"
    Install-On { param($f) $f.Driver = "610.12" } @() (@("none") + $enterAll); $cut = $code -eq 1 -and $text -match "Nothing was changed" -and (Get-Notes) -match '"aside"'
    Install @() $enterAll
    Check "typed 'none', refused in step 1, then Enter: it stays out" ($cut -and $text -match "did not finish" -and (Test-MuseOut))
}
Scenario "fix-declined-each-step" {      # step 3, the check of a download, step 5 before and after each file it writes, steps 6 and 7
    foreach ($at in "Find-PathUv", "Confirm-Pack", "New-Entry", "Clear-AsideNotes", "Save-AsideEntries", "Copy-OldTotals", "Remove-Begun", "Test-Installation", "Install-Shortcuts") {
        Deny-Muse "typed 1" $at; $cut = $code -eq 9
        Install @("-NonInteractive")
        Check "another model in its place, cut off at $at`: only that one" ($cut -and (Test-MuseOut))
    }
}
Scenario "fix-kept-out-each-step" {
    foreach ($way in "typed none", "-RemoveModel") {
        foreach ($at in "Find-PathUv", "New-Entry", "Clear-AsideNotes", "Remove-Begun") {      # at the last two the configuration is without it already
            Deny-Muse $way $at; $cut = $code -eq 9
            Install @() $enterAll
            Check "$way, cut off at $at`: it stays out" ($cut -and (Test-MuseOut))
        }
    }
}
Scenario "fix-declined-other-runs" {      # runs that do not go on with the one that was cut off
    Deny-Muse "typed none" "Install-Cublas"
    Install @("-SkipModel", "-Port", "8090", "-NonInteractive")
    Install @("-IdleMinutes", "40", "-NonInteractive")
    Check "runs with options of their own do not bring it back" (Test-MuseOut)
    Install @() $enterAll
    Check "nor does the one that goes on after them" (Test-MuseOut)
    Deny-Muse "typed none" "Install-Cublas"
    Install @() (@("n") + $enterAll)
    Check "nor one that starts anew, on Enter; the list names it" ((Test-MuseOut) -and $text -match "\[3\] [^\n]*\[[^\n]*damaged[^\n]*\]")
    Deny-Muse "typed none" "Install-Cublas"
    Install @() (@("n", "3") + $enterAll)
    Check "chosen again after all, it comes with its settings" (Test-MuseBack "$($alias['qwen4']),$($alias['muse'])")
    # the record is that of an earlier run, which one with -RemoveModel leaves in place
    Set-Aside "qwen4,muse"
    Install-On (Get-CutAt "Install-Cublas") @("-Port", "8090", "-NonInteractive")
    Install-On (Get-CutAt "Install-Cublas") @("-RemoveModel", "muse", "-NonInteractive"); $cut = $code -eq 9
    Install @("-NonInteractive")
    Check "removed while the record of an earlier run is there: the rest of that is done, without it" ($cut -and $text -match "going on with it" -and (Get-Cfg).server.port -eq 8090 -and (Test-MuseOut))
}
Scenario "fix-not-declined-survives" {
    $want = "$($alias['qwen4']),$($alias['muse'])"
    foreach ($at in "Install-Cublas", "New-Entry") {
        Set-Aside "qwen4,muse"
        Install-On (Get-CutAt $at) @("-SkipModel", "-Port", "8090", "-NonInteractive"); $cut = $code -eq 9
        Install @("-NonInteractive"); Install @() $enterAll
        Check "-SkipModel is no refusal: cut off at $at, it still comes back with its settings" ($cut -and (Test-MuseBack $want))
    }
    # named by nobody, and set aside in the very run that is cut off
    Set-Installed "qwen4,muse"; Remove-Item -LiteralPath (& $notes) -Force; Break-Pack (Get-PackPath "muse")
    Install @() (@("none") + $enterAll); $cut = $code -eq 1 -and (Get-Notes) -match '"aside"'
    Install @() $enterAll
    Check "'none' before the damage was found: the next run brings it back" ($cut -and (Test-MuseBack $want))
}

# ---- Enter at the list is not -SkipModel: the run that goes on still checks packs that nobody has checked
Scenario "fix-resumed-enter-checks-packs" {
    foreach ($kind in "good", "content", "size") {
        Reset-Tree; New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null
        Copy-Item -LiteralPath (Join-Path $packs $names["qwen4"]) -Destination (Get-PackPath "qwen4")
        Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
        if ($kind -eq "content") { New-Pack (Get-PackPath "qwen4") "a bad copy" } elseif ($kind -eq "size") { New-Pack (Get-PackPath "qwen4") "short" 5000000 }
        Install-On (Get-CutAt "Find-PathUv") @() $enterAll; $cut = $code -eq 9 -and (Test-Path -LiteralPath (& $begunFile))
        if ($kind -eq "good") {      # cut off a second time: what the first run was told is still known
            Install-On (Get-CutAt "Find-PathUv") @() $enterAll; $cut = $cut -and $code -eq 9
            $rec = [IO.File]::ReadAllText((& $begunFile))
        }
        Install @() $enterAll
        if ($kind -eq "good") { Check "Enter at the list, cut off twice: the next run checks the pack" ($cut -and $code -eq 0 -and $text -match "hashing Qwen4" -and $text -notmatch "not looked at" -and (Get-Notes) -match $sha["qwen4"]) }
        elseif ($kind -eq "content") { Check "a damaged one is refused there" ($cut -and $code -eq 1 -and @(Get-Bad).Count -eq 1 -and $text -match "run the installer again to download the right one") }
        else { Check "one of another size is named there" ($cut -and $text -match "does not have the pack's size" -and $text -notmatch "not looked at") }
    }
    # 1.3.1 and older versions wrote skipModel alone, whoever had meant it: checked rather than passed over
    Reset-Tree; Install (@("-Models", "qwen4", "-NoDeskDive") + $link); Remove-Item -LiteralPath (& $notes) -Force
    $o = $rec | ConvertFrom-Json; foreach ($k in "skipTyped", "declined") { $o.PSObject.Properties.Remove($k) }
    [IO.File]::WriteAllText((& $begunFile), ($o | ConvertTo-Json -Depth 6))
    Install @("-NonInteractive")
    Check "the record of an earlier version: the packs are checked" ($code -eq 0 -and $o.skipModel -eq $true -and $text -match "going on with it" -and $text -match "hashing Qwen4")
}

# ---- numbers that the server and the engine take are nobody's mistake
$goodNumbers = {
    param($c)
    $c.models[0].'idle-unload' = 90.5
    $c.engine.'conversation-cache-disk-mib' = $false; $c.engine.'conversation-cache-mib' = $false
    $c.server | Add-Member "web-port" "8124"
}
function Test-GoodNumbers {
    $c = Get-Cfg; $q = Get-Entry "qwen4"
    $ok = $q.'idle-unload' -eq 90.5 -and $c.engine.'conversation-cache-disk-mib' -is [bool] -and -not $c.engine.'conversation-cache-disk-mib' -and $c.engine.'conversation-cache-mib' -is [bool] -and $c.server.'web-port' -eq "8124"
    if (-not $ok) { Write-Host "      $($c | ConvertTo-Json -Depth 8 -Compress)" }
    return $ok
}
Scenario "fix-valid-numbers-kept" {
    Install (@("-Models", "qwen4", "-NoDeskDive") + $link)
    Edit-Cfg $goodNumbers
    Install @("-SkipModel", "-NonInteractive")
    Check "in this folder's file they stay, without a warning" ($code -eq 0 -and (Test-GoodNumbers) -and $text -notmatch "not a number" -and (Test-ServerReads))
    Check "and step 1 says that the cache on disk is off" ((Get-Step 1) -match "conversation cache on disk is off")
    foreach ($v in 0, 0.5, "90.5", "1e3") {
        Edit-Cfg { param($c) $c.models[0].'idle-unload' = $v }
        Install @("-SkipModel", "-NonInteractive")
        Check "idle-unload $($v | ConvertTo-Json) stays" ($code -eq 0 -and (Get-Entry "qwen4").'idle-unload' -eq $v -and $text -notmatch "not a number" -and (Test-ServerReads))
    }
    Edit-Cfg { param($c) $c.server.port = "+8099" }
    Install @("-SkipModel", "-NonInteractive")
    Check "a port that only the server can read keeps its number" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and $text -match "http://127\.0\.0\.1:8099/" -and $text -notmatch "not a number" -and (Test-ServerReads))
    # what the server refuses: replaced or left out, as the message says
    Edit-Cfg {
        param($c)
        $c.models[0].'idle-unload' = $false; $c.models[0].'max-context' = 4096.5
        $c.server.port = 8099.5; $c.server.'web-port' = "eighty"
        $c.engine.'conversation-cache-mib' = -1; $c.engine.'conversation-cache-disk-mib' = $true
    }
    Install @("-SkipModel", "-NonInteractive")
    $c = Get-Cfg; $q = Get-Entry "qwen4"; $said = [regex]::Match($text, "(?m)^\[WARN\] not a number that can be used in basalt_config\.json: [^\n]*").Value
    Check "what stops the server is still replaced" ($code -eq 0 -and $q.'idle-unload' -eq 1800 -and $q.'max-context' -eq 262144 -and $c.server.port -eq 8080 -and $c.server.PSObject.Properties.Name -notcontains "web-port" -and $c.engine.'conversation-cache-mib' -eq 2048 -and $c.engine.'conversation-cache-disk-mib' -ge 8192 -and (Test-ServerReads))
    Check "and the message says by what: $said" ($said -match "[ ,]port \(replaced by the value 8080\)" -and $said -match "web-port \(left out\)" -and $said -match "idle-unload of Qwen4-35B-A3B \(replaced by the value 1800\)" -and $said -match "max-context of Qwen4-35B-A3B \(replaced by the value 262144\)" -and $said -match "conversation-cache-mib \(replaced by the value 2048\)" -and $said -match "conversation-cache-disk-mib \(replaced by the value $($c.engine.'conversation-cache-disk-mib')\)")
    # the installer never wrote here: what it puts in is no less a replacement
    Remove-Item -LiteralPath (Join-Path $root ".emerald\basalt_config.generated.json") -Force
    Edit-Cfg { param($c) $c.engine.'conversation-cache-mib' = "huge" }
    Install @("-SkipModel", "-NonInteractive")
    $c = Get-Cfg
    Check "without a record too" ($code -eq 0 -and $c.engine.'conversation-cache-mib' -eq 2048 -and $text -match "conversation-cache-mib \(replaced by the value 2048\)")
}
Scenario "fix-valid-numbers-updated" {
    New-OldEmerald; Edit-Json (Join-Path $oldDir "basalt_config.json") $goodNumbers
    Install ((& $takeOld) + "-NonInteractive")
    Check "an update takes them along" ($code -eq 0 -and (Test-GoodNumbers) -and $text -notmatch "not a number" -and (Get-Cfg).server.port -eq 8099 -and (Test-ServerReads))
    Edit-Json (Join-Path $oldDir "basalt_config.json") { param($c) $c.server.port = "eighty"; $c.models[1] | Add-Member "idle-unload" "soon" -Force }
    Reset-Tree
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    Check "a bad one is named with what took its place; one of a model that stays behind is not" ($code -eq 0 -and $text -match "not a number that can be used in the old basalt_config\.json: port \(replaced by the value 8080\)\s*\n")
    Install ((& $takeOld) + @("-Models", "muse", "-NonInteractive"))
    Check "that comes with its model, and the port is not named again" ($code -eq 0 -and $text -match "not a number that can be used in the old basalt_config\.json: idle-unload of Muse-Glimmer-1\.5-30B \([^)]+\)\s*\n" -and (Test-ServerReads))
}

# ---- an update into a new folder whose models\ leads to a folder that nobody has made yet
Scenario "fix-update-makes-models-folder" {
    New-OldEmerald
    $to = Join-Path $Work "Models of the new one"; $m = Join-Path $script:root "models"
    foreach ($d in $to, $m) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
    & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
    try {
        Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive", "-DryRun"))
        Check "a dry run says that it would make it, and names the model that stays behind" ($code -eq 0 -and (Get-Step 1) -match "would: make the folder [^\n]*Models of the new one" -and $text -match "Muse-Glimmer-1\.5-30B is served in [^\n]*Emerald before and not here" -and -not [IO.Directory]::Exists($to))
        Install ((& $takeOld) + "-NonInteractive")
        Check "the update makes it, and takes the settings and the models" ($code -eq 0 -and (Get-Step 1) -match "made the folder [^\n]*Models of the new one" -and (Test-OldSettings) -and (Test-Path -LiteralPath (Join-Path $to $names["muse"])))
        Remove-Item -LiteralPath $to -Recurse -Force; $cfg = [IO.File]::ReadAllText((& $cfgFile))
        Install ((& $takeOld) + "-NonInteractive")
        Check "once installed, a folder that is gone stops it" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to [^\n]*which is not there now" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg -and -not [IO.Directory]::Exists($to))
    } finally { & cmd.exe /c "rmdir `"$m`"" }
    Reset-Tree; Copy-Shipped
    & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
    try {
        Install (@("-Models", "muse", "-NoDeskDive") + $link)
        Check "a first installation beside the preset makes it too" ($code -eq 0 -and (Get-Step 1) -match "made the folder [^\n]*Models of the new one" -and (Get-Aliases) -eq $alias["muse"])
    } finally { & cmd.exe /c "rmdir `"$m`"" }
    Reset-Tree
    Use-OtherDrive {
        param($d)
        & subst.exe $d /D
        Install ((& $takeOld) + "-NonInteractive")
        Check "a drive that is unplugged stops the update, and nothing is written" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to $([regex]::Escape($d))\\, which is not there now" -and -not (Test-Path -LiteralPath (& $cfgFile)) -and -not (Get-Toml))
        [IO.Directory]::Delete((Join-Path $script:root "models"))
    }
}
Scenario "fix-copied-file-makes-models-folder" {      # basalt_config.json was put here by hand, as INSTALL.txt says for 1.0.0 and 1.1.0
    New-OldEmerald; Remove-Item -LiteralPath (Join-Path $oldDir ".emerald") -Recurse -Force
    $to = Join-Path $Work "Models of the new one"; $m = Join-Path $script:root "models"
    foreach ($case in "the old file", "the old file, changed", "the preset with a port of one's own") {
        Reset-Tree
        foreach ($d in $to, $m) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
        & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
        try {
            if ($case -like "the preset*") { Copy-Shipped } else { Copy-Item -LiteralPath (Join-Path $oldDir "basalt_config.json") -Destination (& $cfgFile) }
            if ($case -ne "the old file") { Edit-Cfg { param($c) $c.server.port = 8111 } }
            Install ((& $takeOld) + @("-Models", "qwen4,muse", "-NonInteractive"))
            Check "${case}: the folder is made, and the settings stay" ($code -eq 0 -and (Get-Step 1) -match "made the folder [^\n]*Models of the new one" -and (Get-Cfg).server.port -eq $(if ($case -eq "the old file") { 8099 } else { 8111 }) -and (Test-Path -LiteralPath (Join-Path $to $names["muse"])))
        } finally { & cmd.exe /c "rmdir `"$m`"" }
    }
    Reset-Tree
    Use-OtherDrive {
        param($d)
        Copy-Item -LiteralPath (Join-Path $oldDir "basalt_config.json") -Destination (& $cfgFile); $cfg = [IO.File]::ReadAllText((& $cfgFile))
        & subst.exe $d /D
        Install @("-SkipModel", "-NonInteractive")
        Check "a drive that is unplugged still stops it, and no entry is said to go" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to $([regex]::Escape($d))\\, which is not there now" -and $text -notmatch "taken out" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg)
        [IO.Directory]::Delete((Join-Path $script:root "models"))
    }
}

# ---- what an update leaves behind is said
Scenario "fix-old-without-program" {
    New-OldEmerald; $e = Join-Path $oldDir "bin\basalt.exe"
    Remove-Item -LiteralPath $e -Force
    Install ((& $takeOld) + "-NonInteractive")
    Check "its basalt.exe is gone: it says that the settings do not come along, why, and the way" ($code -eq 0 -and (Get-Cfg).server.port -ne 8099 -and $text -match "\[note\] the settings of [^\n]*Emerald before do not come along: [^\n]*bin\\basalt\.exe[^\n]*not there[^\n]*run the installer again")
    [IO.File]::WriteAllText($e, "a page that a scanner put there")
    Install ((& $takeOld) + "-NonInteractive")
    Check "it is no program: the same" ($code -eq 0 -and $text -match "\[note\] the settings of [^\n]*Emerald before do not come along: [^\n]*bin\\basalt\.exe[^\n]*not a program")
    Remove-Item -LiteralPath $e -Force; New-HardLinkOrCopy (Join-Path $script:root "bin\basalt.exe") $e
    Install (& $takeOld) (@("y") + $enterAll)
    Check "put back, the same command takes them" ($code -eq 0 -and (Test-OldSettings) -and $text -notmatch "do not come along")
    $share = "\\localhost\" + $oldDir.Replace(":", "$")
    if (Test-Path -LiteralPath $share) {      # Windows shares its drives with administrators
        Reset-Tree
        Install @("-Source", (Join-Path $share "models"), "-NonInteractive")
        Check "on a network share: it says so, and the way" ($code -eq 0 -and (Get-Cfg).server.port -ne 8099 -and $text -match "\[note\] the settings of \\\\localhost\\[^\n]*Emerald before do not come along: it is on a network share\.[^\n]*installer\\install\.ps1`" -Source `"C:\\the copy\\models`" -Link")
    } else { Write-Host "      no share of this drive here: the network case is not checked" }
    Reset-Tree
    Install (@("-Models", "muse", "-NoDeskDive") + $link)
    Check "a folder of packs is no old Emerald: nothing is said" ($code -eq 0 -and $text -notmatch "do not come along")
    Use-TwoTrees {      # found through the Start Menu
        param($a, $b)
        Remove-Item -LiteralPath (Join-Path $a "bin\basalt.exe") -Force
        Install @("-DryRun") $enterAll
        Check "found through the Start Menu: said as well" ($code -eq 0 -and $text -match "\[note\] the settings of [^\n]*Emerald A do not come along: [^\n]*bin\\basalt\.exe[^\n]*-Source")
        Install (@("-Models", "qwen4", "-NoDeskDive") + $link); Install @("-SkipModel", "-NonInteractive")
        Check "not any more once this folder is installed" ($code -eq 0 -and $text -notmatch "do not come along")
    }
}
Scenario "fix-old-10-without-program" {      # 1.0.0 and 1.1.0 left no record: their file is copied by hand, for which no program is needed
    New-OldEmerald; $e = Join-Path $oldDir "bin\basalt.exe"; $file = Join-Path $oldDir "basalt_config.json"
    Remove-Item -LiteralPath (Join-Path $oldDir ".emerald") -Recurse -Force
    Remove-Item -LiteralPath $e -Force
    $said = "\[note\] [^\n]*basalt_config\.json does not come along: beside it is no record[^\n]*copy it to "
    Install ((& $takeOld) + "-NonInteractive")
    Check "it says that the settings do not come along, and how to use the file" ($code -eq 0 -and (Get-Cfg).server.port -ne 8099 -and [regex]::Matches($text, $said).Count -eq 1 -and $text -notmatch "put the file back")
    Reset-Tree; Copy-Item -LiteralPath $file -Destination (& $cfgFile)
    Install ((& $takeOld) + @("-Models", "qwen4,muse", "-NonInteractive"))
    Check "copied as it says: the settings are used, and nothing is said" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and $text -notmatch "not come along")
    Reset-Tree
    $good = [IO.File]::ReadAllText($file); [IO.File]::WriteAllText($file, "{ not a configuration")
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    Check "a file that cannot be read: said, and the update goes on" ($code -eq 0 -and $text -match "\[note\] the settings of [^\n]*Emerald before do not come along: its basalt_config\.json cannot be read")
    [IO.File]::WriteAllText($file, $good)
    $share = "\\localhost\" + $oldDir.Replace(":", "$")
    if (Test-Path -LiteralPath $share) {
        Reset-Tree
        Install @("-Source", (Join-Path $share "models"), "-NonInteractive")
        Check "on a network share: the same" ($code -eq 0 -and $text -match $said)
    } else { Write-Host "      no share of this drive here: the network case is not checked" }
    Reset-Tree; Copy-Shipped; Copy-Item -LiteralPath (& $cfgFile) -Destination $file -Force; Reset-Tree
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    Check "nobody changed that file: there is nothing to say" ($code -eq 0 -and $text -notmatch "not come along")
}
Scenario "fix-nested-menu-name" {      # -DryRun and no -StartMenuName: the real Start Menu is only read
    $inst = Join-Path $script:root "installer\install.ps1"
    Install @("-SkipModel", "-NonInteractive")
    Edit-Json (Join-Path $script:root ".emerald\install.json") { param($s) $s.startMenuName = "AI tools\Emerald" }
    Invoke-Script $inst @("-SkipModel", "-NonInteractive", "-DryRun")
    $said = "\[WARN\] [^\n]*'AI tools\\Emerald'[^\n]*startMenuName[^\n]*not a valid folder name[^\n]*'Emerald'"
    Check "a nested name in this folder's record is replaced by Emerald, and that is said once" ($code -eq 0 -and [regex]::Matches($text, $said).Count -eq 1 -and $text -match "would: create shortcut 'Start Emerald' in [^\n]*\\Programs\\Emerald\b")
    Install @("-SkipModel", "-NonInteractive", "-DryRun")
    Check "with -StartMenuName there is nothing to say" ($code -eq 0 -and $text -notmatch "AI tools")
    Install-On (Get-CutAt "Install-Cublas") @("-SkipModel", "-Port", "8090", "-NonInteractive")
    Edit-Json (& $begunFile) { param($b) $b.startMenuName = "AI tools\Emerald" }
    Edit-Json (Join-Path $script:root ".emerald\install.json") { param($s) $s.startMenuName = "Emerald" }
    Invoke-Script $inst @("-NonInteractive", "-DryRun")
    Check "the same in the record of a run that was cut off" ($code -eq 0 -and $text -match "going on with it" -and [regex]::Matches($text, $said).Count -eq 1)
}
