# scenarios-signing.ps1 - scenarios about computers that refuse unsigned programs or scripts: Smart App Control, application
# control and Group Policy. Dot-sourced by run-scenarios.ps1 after scenarios-computer.ps1, whose Install-On they use. The
# computer's protection is never changed: the installer is told what it would find.

function New-Sac($State) { return [scriptblock]::Create("param(`$f) `$f.SmartAppControl = $(if ($State -eq $null) { '$null' } else { $State })") }
# basalt.exe as a policy leaves it: Windows did not start it (-Code), or ended it (-Exit)
function New-Refused([string]$Exit = '$null', [string]$Code = '$null', [int]$Sac = 0) {
    return [scriptblock]::Create("param(`$f) `$f.SmartAppControl = $Sac; `$f.Engine = @{ Exit = $Exit; Code = $Code; Lines = @('Program basalt.exe failed to run'); Report = `$null; Checks = @() }")
}

Scenario "sac-on" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On (New-Sac 1) $fetchMuse
    $s = Get-Step 1
    Check "on: step 1 warns that unsigned programs can be blocked" ($s -match "\[WARN\][^\n]*Smart App Control is on" -and $s -match "not signed")
    Check "it says what can be done, and that one program cannot be allowed" ($s -match "App & browser control" -and $s -match "no exception for one program")
    Check "the engine started, so the installation goes on" ($code -eq 0 -and (Test-Pack "muse"))
}
Scenario "sac-evaluation-and-off" {
    Install-On (New-Sac 2) $dry
    Check "evaluation: said, without a warning" ($code -eq 0 -and (Get-Step 1) -match "\[ok  \][^\n]*Smart App Control[^\n]*evaluation" -and (Get-Step 1) -notmatch "\[WARN\][^\n]*Smart App")
    foreach ($state in @(0, $null)) {
        Install-On (New-Sac $state) $dry
        Check "off or absent ($state): nothing is said" ($code -eq 0 -and (Get-Step 1) -notmatch "Smart App Control")
    }
}
Scenario "engine-refused-by-policy" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    foreach ($case in @(@("Smart App Control, at the start", (New-Refused -Code 4551 -Sac 1), "Smart App Control is on"),
            @("Group Policy, at the start", (New-Refused -Code 1260), "policy"),
            @("a refused DLL", (New-Refused -Exit "-1058471934"), "policy"))) {
        Install-On $case[1] $fetchMuse
        Check "$($case[0]): stops before the download" ($code -eq 1 -and (Test-NothingDone))
        Check "$($case[0]): says that Windows refuses it because it is not signed" ($text -match "\[FAIL\][^\n]*refuses bin\\basalt\.exe" -and $text -match "not signed" -and $text -match $case[2])
        Check "$($case[0]): what to do, for one's own PC and a company's" ($text -match "IT department")
    }
    Install-On (New-Refused -Exit "-1073741515") $fetchMuse
    Check "a missing DLL is still named as that" ($text -match "vc_redist" -and $text -notmatch "not signed")
}
Scenario "engine-start-code" {
    Use-Program "basalt.exe" { param($p) [IO.File]::WriteAllText($p, "not a program") } {
        Install-On { param($f) Write-Host "code=$($f.Engine.Code)" } $fetchMuse
        Check "Windows' own error number is kept, whatever its language" ($text -match "code=(193|216)\b")
    }
}
Scenario "python-under-sac" {
    if (-not $StubEngine) { Write-Host "    (only with -StubEngine)"; return }
    Install-On (New-Sac 1) (@("-Models", "qwen4") + $link) @() @{ EMERALD_TEST_ENGINE = "python" }
    Check "a Python that fails under Smart App Control: the last screen names it" ($code -eq 2 -and (Get-LastScreen) -match "Smart App Control")
}
Scenario "start-refused" {
    Install (@("-Models", "qwen4") + $link)
    Use-Program "basalt.exe" { param($p) [IO.File]::WriteAllText($p, "not a program") } {
        Invoke-Script (Join-Path $root "installer\start-emerald.ps1") @() @("") @{ EMERALD_TEST_SAC = "1" }
        Check "Start Emerald says that basalt.exe did not start" ($code -eq 1 -and $text -match "Cannot start: bin\\basalt\.exe does not start")
        Check "with Smart App Control on, it names it" ($text -match "Smart App Control")
    }
    Check "no pid file is left" (-not (Test-Path -LiteralPath (Join-Path $root ".emerald\emerald.pid")))
}
# The real deskdive.exe is never started here: in its place stands a file that is no program, or the stand-in.
Scenario "start-refused-deskdive" {
    Install (@("-Models", "qwen4", "-DeskDive") + $link)
    Edit-Cfg { param($c) $c.server.port = $StubPort }
    [IO.File]::WriteAllText((Join-Path $serveDir "models.json"), '["Qwen4-35B-A3B"]')
    $start = Join-Path $root "installer\start-deskdive.ps1"
    Use-Program "deskdive.exe" { param($p) [IO.File]::WriteAllText($p, "not a program") } {
        Invoke-Script $start @() @("") @{ EMERALD_TEST_SAC = "1" }
        Check "Start DeskDive says that deskdive.exe did not start, and why" ($code -eq 1 -and $text -match "Cannot start DeskDive: bin\\deskdive\.exe does not start \([^\n]+\)")
        Check "with Smart App Control on, it names it" ($text -match "Smart App Control is on" -and $text -match "IT department")
        Check "no raw error of PowerShell" (Test-Plain)
        Invoke-Script $start @() @("") @{ EMERALD_TEST_SAC = "0" }
        Check "another cause: the reason alone, nothing about a rule" ($code -eq 1 -and $text -match "does not start \(" -and $text -notmatch "Smart App Control|IT department")
    }
    Use-Program "deskdive.exe" { param($p) Copy-Item -LiteralPath $script:stubExe -Destination $p } {
        Invoke-Script $start @() @("") @{ EMERALD_TEST_ENGINE = "dll-refused" }
        Check "ended by a rule of Windows: the exit code stays and the advice is there" ($code -eq -1058471934 -and $text -match "IT department")
        Invoke-Script $start @() @("")
        Check "a start that goes well says nothing of the kind" ($code -eq 0 -and $text -match "stub engine: --config \S+deskdive\.toml ui" -and $text -notmatch "IT department")
    }
}
Scenario "constrained-language" {
    # what PowerShell does to a script under an application control policy
    $script:runNo++
    $o = Join-Path $out ("{0:000}.txt" -f $script:runNo)
    $line = "`$ExecutionContext.SessionState.LanguageMode = 'ConstrainedLanguage'; & '$((Join-Path $root 'installer\install.ps1').Replace("'", "''"))' -SkipModel -NonInteractive -StartMenuName '$StartMenuName'; exit `$LASTEXITCODE"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($line))
    & cmd.exe /c "`"$psExe`" -NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc > `"$o`" 2>&1 < nul"
    $c = $LASTEXITCODE; $t = [IO.File]::ReadAllText($o)
    Check "the installer stops and says why" ($c -eq 1 -and $t -match "\[FAIL\][^\n]*restricted[^\n]*ConstrainedLanguage" -and $t -match "IT department")
    Check "no error text of PowerShell instead" ($t -notmatch "core types|CategoryInfo")
}
Scenario "script-policy" {
    # a Group Policy goes before the .cmd's -ExecutionPolicy; here the copy asks for AllSigned itself, which acts the same
    $cmd = Join-Path $root "installer\Install Emerald.cmd"
    $was = [IO.File]::ReadAllText($cmd)
    function Start-Cmd {
        $o = Join-Path $out ("{0:000}.txt" -f (++$script:runNo))
        [IO.File]::WriteAllText((Join-Path $out "none.in"), "`r`n")
        & cmd.exe /c "`"$cmd`" -Models gpt-4o -NonInteractive > `"$o`" 2>&1 < `"$(Join-Path $out 'none.in')`""
        $script:code = $LASTEXITCODE; $script:text = [IO.File]::ReadAllText($o)
    }
    try {
        Start-Cmd
        Check "a failure for another reason: nothing about a policy" ($code -eq 1 -and $text -notmatch "Group Policy")
        [IO.File]::WriteAllText($cmd, $was.Replace("-ExecutionPolicy Bypass", "-ExecutionPolicy AllSigned"))
        Start-Cmd
        Check "scripts refused: the window says that a Group Policy decides, and whom to ask" ($code -ne 0 -and $text -match "Group Policy[^\n]*AllSigned" -and $text -match "IT department")
    } finally { [IO.File]::WriteAllText($cmd, $was) }
}
