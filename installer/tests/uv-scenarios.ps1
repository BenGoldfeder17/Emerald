# uv-scenarios.ps1 - the scenarios of run-scenarios.ps1 (dot-sourced by it) about which uv builds the Python environment.
# A uv.cmd in front of PATH plays the computer's own uv: it says a version and fails at everything else.

function New-FakeUv([string]$Name, [string]$Version) {      # $Version "": it cannot even say its version
    $d = Join-Path $Work "uv-fake-$Name"; New-Item -ItemType Directory -Force $d | Out-Null
    $l = @("@echo off", "if not `"%~1`"==`"--version`" goto other")
    if ($Version) { $l += "echo uv $Version", "exit /b 0" }
    $l += ":other", "echo error: stand-in 1>&2", "exit /b 2"
    [IO.File]::WriteAllText("$d\uv.cmd", ($l -join "`r`n") + "`r`n")
    return $d
}
$script:arm = "(abcdef012 2026-11-12 aarch64-pc-windows-msvc)"
$script:x64 = "(abcdef012 2026-11-12 x86_64-pc-windows-msvc)"
# A dry run of step 3 with that uv first on PATH.
function Install-WithUv([string]$Name, [string]$Version, [string[]]$More = @()) {
    $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile); Remove-Item -LiteralPath $stampFile
    try { Install (@("-SkipModel", "-NonInteractive", "-DryRun") + $More) @() @{ PATH = "$(New-FakeUv $Name $Version);$env:PATH" } }
    finally { [IO.File]::WriteAllText($stampFile, $stamp) }
    $script:took = if ($text -match "would: run '[^']*uv-fake-$Name\\uv\.cmd sync") { "path" } elseif ($text -match "would: run '[^']*\\\.emerald\\uv\\uv\.exe sync") { "own" } else { "?" }
    $script:fetch = $text -match "would: download https://github\.com/astral-sh/uv/releases/download/0\.13\.8/uv-aarch64"
}

Scenario "uv-own-is-replaced" {
    foreach ($c in @(
            @("older-arm", "0.6.0 (591f38c25 2025-02-14)", "0\.6\.0 is older than the tested 0\.13\.8"),
            @("tested-x64", "0.13.8 $($script:x64)", "0\.13\.8 is not a build for Arm"),
            @("newer-x64", "0.14.0 $($script:x64)", "0\.14\.0 is not a build for Arm"),
            @("newer-unsaid", "0.14.0", "0\.14\.0 is not a build for Arm"),
            @("broken", "", "did not say its version"))) {
        Install-WithUv $c[0] $c[1]
        Check "$($c[0]): the installer says why and takes its own uv" ($code -eq 0 -and $script:took -eq "own" -and $script:fetch -and $text -match $c[2])
    }
}
Scenario "uv-own-is-used" {
    Install-WithUv "tested" "0.13.8 $($script:arm)"
    Check "the tested uv for Arm is used, with no note and no download" ($code -eq 0 -and $script:took -eq "path" -and -not $script:fetch -and $text -notmatch "newer than the tested|WARN\][^\n]*uv")
    Install-WithUv "newer" "0.14.0 $($script:arm)"
    Check "a newer uv for Arm is used, and the note names -ForceDownloadUv" ($code -eq 0 -and $script:took -eq "path" -and -not $script:fetch -and $text -match "0\.14\.0 is newer than the tested 0\.13\.8" -and $text -match "-ForceDownloadUv")
    Install-WithUv "forced" "0.13.8 $($script:arm)" @("-ForceDownloadUv")
    Check "-ForceDownloadUv leaves the uv on PATH alone" ($code -eq 0 -and $script:took -eq "own" -and $script:fetch)
}
Scenario "uv-newer-fails" {
    $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile); Remove-Item -LiteralPath $stampFile
    try {
        Install @("-SkipModel", "-NonInteractive") @() @{ PATH = "$(New-FakeUv 'fails-newer' "0.14.0 $($script:arm)");$env:PATH" }
        Check "when a newer uv fails, the message offers the installer's own" ($code -eq 1 -and $text -match "FAIL\][^\n]*uv sync[^\n]*-ForceDownloadUv")
        Install @("-SkipModel", "-NonInteractive") @() @{ PATH = "$(New-FakeUv 'fails-tested' "0.13.8 $($script:arm)");$env:PATH" }
        Check "when the tested uv fails, it does not" ($code -eq 1 -and $text -match "FAIL\][^\n]*uv sync" -and $text -notmatch "ForceDownloadUv")
    } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
}
Scenario "uv-listed" {
    Check "INSTALL.txt lists -ForceDownloadUv" ([IO.File]::ReadAllText((Join-Path $script:root "installer\INSTALL.txt")) -match "(?m)^\s+-ForceDownloadUv\s")
}
# From the internet, about 15 MB of uv and 20 MB of Python packages: an old uv on PATH, and a real run.
Scenario "uv-download" {
    $e = @{ PATH = "$(New-FakeUv 'old-real' '0.6.0 (591f38c25 2025-02-14)');$env:PATH"; UV_CACHE_DIR = (Join-Path $Work "uv-empty-own"); UV_PROJECT_ENVIRONMENT = (Join-Path $Work "uv-venv-own") }
    $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile); Remove-Item -LiteralPath $stampFile
    try {
        Install @("-SkipModel", "-NonInteractive") @() $e
        $py = Join-Path $e.UV_PROJECT_ENVIRONMENT "Scripts\python.exe"
        Check "the tested uv is downloaded and builds an environment for Arm" ($code -eq 0 -and $text -match "uv installed: uv 0\.13\.8 [^\n]*aarch64" -and (Test-Path -LiteralPath $py) -and (& $py -c "import sysconfig; print(sysconfig.get_platform())") -eq "win-arm64")
        Remove-Item -LiteralPath $stampFile -ErrorAction SilentlyContinue
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "the next run finds it there" ($code -eq 0 -and $text -match "already done: uv 0\.13\.8 in" -and $text -notmatch "uv\.zip|uv installed")
    } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
}
