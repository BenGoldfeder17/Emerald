# scenarios-shortcuts.ps1 - whose the shortcuts are: two versions side by side, the start with Windows, folders that moved. Dot-sourced
# by run-scenarios.ps1, whose Startup folder is one in the scratch folder.

$script:startLnk = Join-Path $startupDir "Start $StartMenuName.lnk"
$script:markOff = Join-Path $startupDir "switched-off"      # stands in for Windows' note that the user switched the shortcut off
# Whether a shortcut's file names this text (UTF-16), read without the installer's own reader
function Test-LnkNames([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $l1 = [Text.Encoding]::GetEncoding(28591)
    return $l1.GetString([IO.File]::ReadAllBytes($Path)).ToLowerInvariant().Contains($l1.GetString([Text.Encoding]::Unicode.GetBytes($What)).ToLowerInvariant())
}
function Test-Starts([string]$Tree) { return (Test-LnkNames $script:startLnk "`"$Tree\installer\start-emerald.ps1`"") }
function Test-MenuOf([string]$Tree, [string[]]$Names = @("Start Emerald", "Stop Emerald", "Uninstall Emerald")) {
    return (@($Names | Where-Object { -not (Test-LnkNames (Join-Path $menuDir "$_.lnk") "`"$Tree\installer\") }).Count -eq 0)
}
function Get-Record { return ([IO.File]::ReadAllText((Join-Path $script:root ".emerald\install.json")) | ConvertFrom-Json) }
function New-Lnk([string]$Path, [string]$Target, [string]$Arguments) {
    $l = (New-Object -ComObject WScript.Shell).CreateShortcut($Path); $l.TargetPath = $Target; $l.Arguments = $Arguments; $l.Save()
}
function Uninstall([string]$Tree, [string[]]$ArgList = @("-Yes"), [string[]]$Answers = @(), [hashtable]$Env = @{}) {
    Invoke-Script (Join-Path $Tree "installer\uninstall.ps1") ($ArgList + @("-StartMenuName", $StartMenuName)) $Answers $Env
}
# the uninstaller with its questions in the text (Read-Host shows them in a console only), each answered with "n"
function Read-Questions([string]$Tree) {
    $line = "function Read-Host([string]`$Prompt) { Write-Host `"asked: `$Prompt`"; return 'n' }; & '$Tree\installer\uninstall.ps1' -StartMenuName '$StartMenuName'; exit `$LASTEXITCODE"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($line))
    $script:runNo++; $o = Join-Path $out ("{0:000}.txt" -f $script:runNo)
    & cmd.exe /c "`"$psExe`" -NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc > `"$o`" 2> nul < nul"
    $script:code = $LASTEXITCODE; $script:text = [IO.File]::ReadAllText($o)
}

# ---- the way INSTALL.txt describes an update: the new version in a new folder, the packs linked
Scenario "shortcuts-update-new-folder" {
    $keep = $script:root; $a = Join-Path $Work "Emerald old"; $b = Join-Path $Work "Emerald new"; $j = Join-Path $Work "linked"
    try {
        New-Tree $a; New-Tree $b
        $script:root = $a
        Install (@("-Models", "muse", "-DeskDive", "-Autostart") + $link) @() @{} 600
        Check "-Autostart: the old version starts with Windows, and its record says so" ($code -eq 0 -and (Test-Starts $a) -and (Get-Record).autostart -eq $true)
        $script:root = $b
        $update = @("-Models", "muse", "-DeskDive", "-Source", (Join-Path $a "models"), "-Link", "-NonInteractive")
        Install ($update + "-DryRun") @() @{} 600
        Check "a dry run says that the start with Windows would change, and changes nothing" ($code -eq 0 -and $text -match "would: change [^\n]*Emerald old when you sign in" -and (Test-Starts $a))
        Install $update @() @{} 600
        Check "the new version takes the start with Windows over" ($code -eq 0 -and (Test-Starts $b))
        Check "one line says so" ($text -match "Emerald started with Windows from [^\n]*Emerald old; it now starts from this one" -and $text -notmatch "not starting with Windows")
        Check "its record says that it starts with Windows" ((Get-Record).autostart -eq $true)
        Check "the Start Menu is the new version's" (Test-MenuOf $b @("Start Emerald", "Stop Emerald", "Uninstall Emerald", "Start DeskDive"))
        Install $update @() @{} 600
        Check "a second run finds it all done" ($text -match "already done: starts with Windows" -and ([regex]::Matches($text, "already done: (Start|Stop|Uninstall) ")).Count -eq 4)

        Uninstall $a @("-Yes", "-DryRun")
        Check "a dry run of the old folder's uninstaller names no shortcut of the new one" ($text -match "would: delete [^\n]*Emerald old\\\.venv" -and $text -notmatch "would: delete [^\n]*\.lnk")
        Uninstall $a
        Check "the old folder's uninstaller leaves the new version's shortcuts" ($code -eq 0 -and (Test-MenuOf $b @("Start Emerald", "Stop Emerald", "Uninstall Emerald", "Start DeskDive")) -and (Test-Starts $b))
        Check "and says whose they are" (([regex]::Matches($text, "belongs to the Emerald in [^\n]*Emerald new, left there")).Count -eq 5 -and $text -notmatch "holds other files")
        Check "and removes the old version's own things" (-not (Test-Path -LiteralPath (Join-Path $a ".venv")) -and -not (Test-Path -LiteralPath (Join-Path $a ".emerald")))

        New-Item -ItemType Junction -Path $j -Target $b | Out-Null
        Uninstall $j @("-Yes", "-DryRun")
        Check "a folder reached by a link is still the same Emerald" ($text -notmatch "belongs to the Emerald" -and ([regex]::Matches($text, "would: delete [^\n]*\.lnk")).Count -eq 5)
        Read-Questions $b
        Check "the first line and both questions name the folder" ($text -match "^This removes the Emerald in [^\n]*Emerald new\s" -and $text -match "asked: [^\n]*delete [^\n]*Emerald new\\models \(" -and $text -match "asked: Remove [^\n]*Emerald new\?")
        Check "n leaves everything" ($text -match "Nothing was changed" -and (Test-MenuOf $b) -and (Test-Starts $b))
        Uninstall $b @() @("n", "y")
        Check "the new version's uninstaller removes them all" ($code -eq 0 -and -not (Test-Path -LiteralPath $menuDir) -and -not (Test-Path -LiteralPath $script:startLnk) -and (Test-Path -LiteralPath (Join-Path $b ("models\" + $names["muse"]))))
    } finally { if (Test-Path -LiteralPath $j) { [IO.Directory]::Delete($j) }; $script:root = $keep }
}

# ---- a new version that cannot start yet: the one that works goes on starting with Windows
Scenario "shortcuts-new-one-not-ready" {
    $keep = $script:root; $a = Join-Path $Work "Emerald works"; $b = Join-Path $Work "Emerald unfinished"
    $stays = "Windows goes on starting the Emerald in [^\n]*Emerald works when you sign in"
    try {
        New-Tree $a; New-Tree $b; $script:root = $a
        Install (@("-Models", "muse", "-Autostart") + $link) @() @{} 600
        $was = $code -eq 0 -and (Test-Starts $a); $script:root = $b
        Install @("-SkipModel", "-NonInteractive", "-DryRun") @() @{} 600
        Check "a dry run without a model does not announce a change" ($was -and $text -match $stays -and $text -notmatch "would: change")
        Install @() @("none", "n", "", "") @{} 600
        Check "without a model it leaves the start with Windows to the one that works" ($code -eq 0 -and (Test-Starts $a))
        Check "it says so and why, and its record says no" ($text -match "$stays, because this one has no model yet\." -and $text -notmatch "it now starts from this one" -and (Get-Record).autostart -eq $false)
        Install @("-SkipModel", "-Autostart", "-NonInteractive") @() @{} 600
        Check "also with -Autostart" ($code -eq 0 -and (Test-Starts $a) -and $text -match $stays -and (Get-Record).autostart -eq $false)
        $update = @("-Models", "muse", "-Source", (Join-Path $a "models"), "-Link", "-NonInteractive")
        Install $update @() @{ EMERALD_TEST_ENGINE = "cublas" } 600
        Check "a check that fails (exit 2): the same" ($code -eq 2 -and (Test-Starts $a) -and $text -match "$stays, because this one is not ready yet\." -and (Get-Record).autostart -eq $false)
        Set-ItemProperty -LiteralPath $script:startLnk -Name IsReadOnly -Value $true
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Check "a shortcut that cannot be changed: it says what Windows goes on starting, and the record says no" ($code -eq 0 -and (Test-Starts $a) -and $text -match "WARN\][^\n]*could not be made" -and $text -match "$stays\. To have it start this one: delete " -and (Get-Record).autostart -eq $false)
        Set-ItemProperty -LiteralPath $script:startLnk -Name IsReadOnly -Value $false
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Check "the next run that finds it ready takes the start over, and the record follows" ($code -eq 0 -and (Test-Starts $b) -and $text -match "it now starts from this one" -and (Get-Record).autostart -eq $true)
        Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "cublas" } 600
        Check "its own shortcut stays when a later check fails" ($code -eq 2 -and (Test-Starts $b) -and (Get-Record).autostart -eq $true)
    } finally { $script:root = $keep }
}

# ---- the folder was renamed, or deleted by hand
Scenario "shortcuts-folder-moved" {
    $keep = $script:root; $a = Join-Path $Work "Emerald here"; $b = Join-Path $Work "Emerald there"
    try {
        New-Tree $a; $script:root = $a
        Install @("-SkipModel", "-Autostart", "-NonInteractive") @() @{} 600
        $was = Test-Starts $a
        Rename-Item -LiteralPath $a -NewName (Split-Path -Leaf $b); $script:root = $b
        Uninstall $b @("-Yes", "-DryRun")
        Check "from its new place the uninstaller finds the dead shortcuts" ($was -and ([regex]::Matches($text, "would: delete [^\n]*\.lnk")).Count -eq 4)
        New-Lnk (Join-Path $menuDir "Start DeskDive.lnk") $psExe "-NoProfile -ExecutionPolicy Bypass -File `"$a\installer\start-deskdive.ps1`""
        Install @("-SkipModel", "-NoDeskDive", "-NonInteractive") @() @{} 600
        Check "the installer brings the start with Windows along" ($code -eq 0 -and (Test-Starts $b) -and (Test-MenuOf $b) -and $text -match "started with Windows from [^\n]*Emerald here")
        Check "and takes a dead 'Start DeskDive' out" (-not (Test-Link "Start DeskDive"))
        Rename-Item -LiteralPath $b -NewName (Split-Path -Leaf $a); $script:root = $a
        Uninstall $a
        Check "the uninstaller removes shortcuts whose folder is gone" ($code -eq 0 -and -not (Test-Path -LiteralPath $menuDir) -and -not (Test-Path -LiteralPath $script:startLnk))
    } finally { $script:root = $keep }
}

# ---- the other Emerald is on a drive that is not there at the moment
Scenario "shortcuts-drive-away" {
    $free = @([char[]]"QRSTUVWXYZ" | Where-Object { -not [IO.Directory]::Exists("${_}:\") })[0]; $far = "${free}:\Emerald far\installer"
    New-Item -ItemType Directory -Force $menuDir | Out-Null
    $of = @{ "Start Emerald" = "start-emerald.ps1"; "Stop Emerald" = "stop-emerald.ps1"; "Uninstall Emerald" = "uninstall.ps1"; "Start DeskDive" = "start-deskdive.ps1" }
    foreach ($n in $of.Keys) { New-Lnk (Join-Path $menuDir "$n.lnk") $psExe "-NoProfile -ExecutionPolicy Bypass -File `"$far\$($of[$n])`"" }
    New-Lnk $script:startLnk $psExe "-NoProfile -ExecutionPolicy Bypass -File `"$far\start-emerald.ps1`""
    Uninstall $root @("-Yes", "-DryRun")
    Check "an uninstaller leaves the shortcuts of an Emerald whose drive is not connected" ($code -eq 0 -and $text -notmatch "would: delete [^\n]*\.lnk")
    Check "and says whose they are, and why nobody can look" (([regex]::Matches($text, "belongs to the Emerald in ${free}:\\Emerald far \(its drive is not connected now\), left there")).Count -eq 5)
    Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
    Check "the installer does not take its 'Start DeskDive' for a dead one" ($code -eq 0 -and (Test-Link "Start DeskDive"))
}

# ---- what the user did with the shortcut himself
Scenario "shortcuts-startup-is-yours" {
    $run = @("-SkipModel", "-NonInteractive")
    Install $run
    Check "without -Autostart nothing is put there" ($code -eq 0 -and -not (Test-Path -LiteralPath $script:startLnk) -and (Get-Record).autostart -eq $false -and $text -match "not starting with Windows\. To change that")
    Install ($run + "-Autostart")
    Check "-Autostart puts it there" ((Test-Starts $root) -and (Get-Record).autostart -eq $true -and $text -match "Emerald starts when you sign in")
    [IO.File]::WriteAllText($script:markOff, "")
    Install $run
    Check "switched off in Windows: the installer says so, and so does the record" ($text -match "switched off in Windows" -and $text -notmatch "starts with Windows" -and (Get-Record).autostart -eq $false)
    Remove-Item -LiteralPath $script:markOff -Force
    Remove-Item -LiteralPath $script:startLnk -Force
    Install $run
    Check "a shortcut you deleted does not come back" (-not (Test-Path -LiteralPath $script:startLnk) -and (Get-Record).autostart -eq $false)

    $other = Join-Path $Work "Emerald (other)"; $s = Join-Path $other "installer\start-emerald.ps1"
    New-Item -ItemType Directory -Force (Split-Path -Parent $s) | Out-Null; [IO.File]::WriteAllText($s, "")
    New-Lnk $script:startLnk $psExe "-NoProfile -ExecutionPolicy Bypass -File `"$s`" -Config mine.json"
    $before = [IO.File]::ReadAllBytes($script:startLnk)
    Install $run
    Check "one with an option of yours stays, and the installer names what starts" ("$([IO.File]::ReadAllBytes($script:startLnk))" -eq "$before" -and $text -match "is for the Emerald in [^\n]*Emerald \(other\) and has options" -and (Get-Record).autostart -eq $false)
    New-Lnk $script:startLnk "$env:SystemRoot\System32\notepad.exe" "notes.txt"
    $before = [IO.File]::ReadAllBytes($script:startLnk)
    Install ($run + "-Autostart")
    Check "one that runs something else stays, also with -Autostart" ($code -eq 0 -and "$([IO.File]::ReadAllBytes($script:startLnk))" -eq "$before" -and $text -match "runs something else" -and (Get-Record).autostart -eq $false)
    Uninstall $root @("-Yes", "-DryRun")
    Check "the uninstaller leaves it as well" ($text -match "runs something else, left there" -and ([regex]::Matches($text, "would: delete [^\n]*\.lnk")).Count -eq 3)
}

# ---- letters that Windows Script Host turns into "?"
Scenario "shortcuts-chinese-folder" {
    $keep = $script:root; $a = Join-Path $Work ("Emerald " + [char]0x4E2D + [char]0x6587); $b = Join-Path $Work ("Emerald " + [char]0x65E5 + [char]0x672C)
    try {
        New-Tree $a; $script:root = $a
        Install @("-SkipModel", "-Autostart", "-NonInteractive") @() @{} 600
        Check "the shortcuts name the folder" ($code -eq 0 -and (Test-MenuOf $a) -and (Test-Starts $a))
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Check "a second run finds them done" (([regex]::Matches($text, "already done: (Start|Stop|Uninstall) Emerald")).Count -eq 3 -and $text -match "already done: starts with Windows")
        New-Tree $b; $script:root = $b
        Install (@("-Models", "muse") + $link) @() @{} 600
        Check "another folder of that kind takes them over" ((Test-MenuOf $b) -and (Test-Starts $b))
        Uninstall $a
        Check "the first one's uninstaller leaves them" ((Test-MenuOf $b) -and (Test-Starts $b))
        $cache = Join-Path $Work "uv-cache"; $py = Join-Path $Work "uv-python"
        foreach ($d in $cache, $py) { New-Item -ItemType Directory -Force $d | Out-Null; [IO.File]::WriteAllBytes((Join-Path $d "x"), (New-Object byte[] 3000000)) }
        Uninstall $b @("-Yes") @() @{ UV_CACHE_DIR = $cache; UV_PYTHON_INSTALL_DIR = $py }
        Check "the second one's removes them all" ($code -eq 0 -and -not (Test-Path -LiteralPath $menuDir) -and -not (Test-Path -LiteralPath $script:startLnk))
        Check "uv's two folders are named where the variables put them, with their size, and stay" ($text -match "uv-cache \(3 MB now\)" -and $text -match "uv-python \(3 MB now\)" -and $text -match "every other program that uses uv" -and (Test-Path -LiteralPath (Join-Path $cache "x")) -and (Test-Path -LiteralPath (Join-Path $py "x")))
    } finally { $script:root = $keep }
}
