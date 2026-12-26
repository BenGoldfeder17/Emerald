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
        Install @("-SkipModel", "-NonInteractive") @() @{ PATH = "$(New-FakeUv 'fails-proxy' "0.13.8 $($script:arm)");$env:PATH"; HTTPS_PROXY = ""; HTTP_PROXY = ""; ALL_PROXY = "socks5://me:s3cret@127.0.0.1:1" }
        Check "with an ALL_PROXY that only uv goes by, both messages say so" ($code -eq 1 -and $text -match "WARN\] ALL_PROXY[^\n]*uv, curl and huggingface_hub[^\n]*still use it" -and $text -match "FAIL\][^\n]*uv sync[^\n]*uv goes by the variable ALL_PROXY\." -and $text -notmatch "s3cret")
    } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
}
# A computer whose only Python is one for x64 (first on PATH, none in the registry, none that uv brought). In a tree of its
# own, because the stub runs from the other one's environment. From the internet: both Pythons, about 20 MB each. The one for x64
# goes into the scratch folder as well: `uv python install` makes the links of every Python in its folder anew, and in this user's own
# folder every program that starts through one at that moment, or after a link could not be made again, finds no Python.
Scenario "uv-x64-python" {
    $old = $env:UV_PYTHON_INSTALL_DIR
    try {
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $Work "uv-python-x64"
        & uv python install --quiet --no-bin --no-registry cpython-3.13-windows-x86_64
        $x64 = @(Get-ChildItem -LiteralPath $env:UV_PYTHON_INSTALL_DIR -Directory -Filter "cpython-3.13.*")[0].FullName + "\python.exe"
    } finally { $env:UV_PYTHON_INSTALL_DIR = $old }
    $e = @{ UV_PYTHON_INSTALL_DIR = (Join-Path $Work "uv-no-python"); UV_PYTHON_NO_REGISTRY = "1"
        PATH = "$(Split-Path -Parent $x64);$(Split-Path -Parent (Get-Command uv).Source);$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0" }
    $keep = $script:root; $script:root = Join-Path $Work "uv-x64-tree"
    try {
        New-Tree $script:root
        $py = Join-Path $script:root ".venv\Scripts\python.exe"; $stampFile = Join-Path $script:root ".emerald\venv.stamp"
        $kind = { "$(& $py -I -c "import sysconfig, numpy, huggingface_hub; print(sysconfig.get_platform())")" }
        New-Item -ItemType Directory -Force (Join-Path $script:root ".emerald") | Out-Null
        try { $env:UV_PYTHON_INSTALL_DIR = $e.UV_PYTHON_INSTALL_DIR; & uv sync --quiet --project $script:root --python $x64 --locked --group installer }      # as 1.2.0 could leave it
        finally { $env:UV_PYTHON_INSTALL_DIR = $old }
        Copy-Item -LiteralPath (Join-Path $keep ".emerald\venv.stamp") -Destination $stampFile
        Check "(the environment to begin with is one for x64)" ((& $kind) -eq "win-amd64")

        $p = Start-Process -FilePath $py -ArgumentList "-I -c `"import time; time.sleep(600)`"" -WindowStyle Hidden -PassThru
        try {
            Start-Sleep -Seconds 1
            Install @("-SkipModel", "-NonInteractive") @() $e
            Check "while Emerald runs from it, it stays whole, and the run says what to do" ($code -eq 0 -and (& $kind) -eq "win-amd64" -and $text -match "WARN\][^\n]*x64[^\n]*[Ss]top Emerald")
            [IO.File]::WriteAllText($stampFile, "of another version")
            Install @("-SkipModel", "-NonInteractive") @() $e
            Check "also when a new version needs another one: then the run stops before anything is deleted" ($code -eq 1 -and (& $kind) -eq "win-amd64" -and $text -match "FAIL\][^\n]*[Ss]top Emerald")
        } finally { & taskkill.exe /PID $p.Id /T /F | Out-Null; Start-Sleep -Seconds 1 }

        Copy-Item -LiteralPath (Join-Path $keep ".emerald\venv.stamp") -Destination $stampFile -Force
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "an environment for x64 that an earlier version built is replaced by one for Arm" ($code -eq 0 -and (& $kind) -eq "win-arm64" -and $text -match "x64")
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "and the next run leaves that one alone" ($code -eq 0 -and $text -match "already done: \.venv matches")

        Remove-Item -LiteralPath (Join-Path $script:root ".venv") -Recurse -Force; Remove-Item -LiteralPath $stampFile
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "a first install with only a Python for x64 builds one for Arm" ($code -eq 0 -and (& $kind) -eq "win-arm64")
    } finally { $script:root = $keep }
}
# A computer where uv may not download Python, and that has another one for Arm than the tested 3.13, or none. In a tree of
# its own, as above. From the internet: that Python, about 20 MB, into the scratch folder only.
Scenario "uv-other-python" {
    $py314 = Join-Path $Work "uv-python-314"; $old = $env:UV_PYTHON_INSTALL_DIR
    try { $env:UV_PYTHON_INSTALL_DIR = $py314; & uv python install --quiet --no-bin --no-registry cpython-3.14-windows-aarch64 } finally { $env:UV_PYTHON_INSTALL_DIR = $old }
    $e = @{ UV_PYTHON_INSTALL_DIR = $py314; UV_PYTHON_NO_REGISTRY = "1"; UV_PYTHON_DOWNLOADS = "never"
        PATH = "$(Split-Path -Parent (Get-Command uv).Source);$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0" }
    $keep = $script:root; $script:root = Join-Path $Work "uv-other-tree"
    try {
        New-Tree $script:root
        $py = Join-Path $script:root ".venv\Scripts\python.exe"; $stampFile = Join-Path $script:root ".emerald\venv.stamp"
        foreach ($f in (Join-Path $script:root ".venv"), $stampFile) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Recurse -Force } }
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "with only a Python 3.14 for Arm the installer uses it, and says so" ($code -eq 0 -and $text -match "could not get Python 3\.13 for Arm" -and (& $py -I -c "import sysconfig, numpy, huggingface_hub; print(sysconfig.get_platform(), sysconfig.get_python_version())") -eq "win-arm64 3.14")
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "and the next run leaves that environment alone" ($code -eq 0 -and $text -match "already done: \.venv matches")
        [IO.File]::WriteAllText($stampFile, "of another version")
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "a new version goes on with it as well" ($code -eq 0 -and $text -match "Python environment ready")
        Remove-Item -LiteralPath (Join-Path $script:root ".venv") -Recurse -Force; Remove-Item -LiteralPath $stampFile
        $e.UV_PYTHON_INSTALL_DIR = (Join-Path $Work "uv-python-none")
        Install @("-SkipModel", "-NonInteractive") @() $e
        Check "without any Python for Arm it stops at uv sync" ($code -eq 1 -and $text -match "FAIL\][^\n]*uv sync")
    } finally { $script:root = $keep }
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
# A wrong password in HTTPS_PROXY, on a computer that has a Python 3.14 for Arm and no 3.13: each further try signs in again.
Scenario "uv-refused-by-the-proxy" {
    $d = New-FakeUv "proxied" "0.13.8 $($script:arm)"; $syncs = Join-Path $d "syncs.txt"
    [IO.File]::WriteAllText("$d\uv.cmd", (@("@echo off", "if `"%~1`"==`"--version`" (echo uv 0.13.8 $($script:arm)& exit /b 0)",
        "if `"%~1`"==`"python`" (echo %*| findstr /c:`"cpython-3.14`" >nul && (echo C:\py314\python.exe& exit /b 0) || exit /b 2)",
        "echo %*>>`"$syncs`"", "`"$env:SystemRoot\System32\curl.exe`" -sS -o nul https://pypi.org/simple/ 1>&2", "exit /b 2") -join "`r`n") + "`r`n")
    $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile)
    With-Proxy "basic" -Name "user" -Password "right" {
        $e = New-ProxyEnv "user:wrong"; $e.PATH = "$d;$env:PATH"
        Remove-Item -LiteralPath $stampFile
        try { Install @("-SkipModel", "-NonInteractive") @() $e } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
        Check "the run stops with the advice about the password" ($code -eq 1 -and (& $script:adviceShown))
        Check "uv ran once, so the wrong password was not sent again" (@([IO.File]::ReadAllLines($syncs)).Count -eq 1 -and $text -notmatch "could not get Python")
    }
}
