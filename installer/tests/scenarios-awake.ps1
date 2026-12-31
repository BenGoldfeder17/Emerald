# scenarios-awake.ps1 - scenarios about keeping the computer awake while something is downloaded or converted. Dot-sourced by
# run-scenarios.ps1 after scenarios-space.ps1, whose Get-FreeHook they use.
#
# The call to Windows is never made in a test: every scratch tree gets a stand-in for it (and for "on battery") appended to
# its install-awake.ps1. A scenario that wants to see the call replaces that with one that writes a line into a log.
$script:awakeStandIn = @'

# ---- appended by run-scenarios.ps1 to this scratch copy only
function Set-Awake([bool]$On) { }
function Test-OnBattery { return $false }
'@

# The log of the calls and the hook that writes it. "on N" and "off N": N requests had reached the stub by then.
# $Extra: more stand-ins, in the same file; Note writes a line of its own into the log.
function Get-AwakeHook([string]$Extra = "") {
    $log = Join-Path $out ("awake-{0:000}.log" -f ($script:runNo + 1))
    $code = @'
param($f)
function script:Note([string]$Line) { [IO.File]::AppendAllText('LOG', "$Line`r`n") }
function script:Set-Awake([bool]$On) { Note "$(if ($On) { 'on' } else { 'off' }) $(if (Test-Path -LiteralPath 'REQUESTS') { @([IO.File]::ReadAllLines('REQUESTS')).Count } else { 0 })" }
'@
    $code = $code.Replace('LOG', $log.Replace("'", "''")).Replace('REQUESTS', $script:reqLog.Replace("'", "''")) + "`r`n" + $Extra
    return @{ Log = $log; Change = [scriptblock]::Create($code) }
}
function Get-Awake($Hook) { if (Test-Path -LiteralPath $Hook.Log) { return (@([IO.File]::ReadAllLines($Hook.Log)) -join ", ") } else { return "" } }

# The call itself, which no other scenario sees: the shipped code is compiled and looked at, but its function is never called.
# What Set-Awake hands to Windows is seen with the one line that names Windows' function replaced by one that notes the number.
Scenario "awake-the-call" {
    $t = Join-Path $out "awake-call.ps1"
    [IO.File]::WriteAllText($t, @'
$ErrorActionPreference = "Stop"
. 'FILE'
$shipped = $script:AwakeCode
$type = Add-Type -TypeDefinition $shipped.Replace("EmeraldAwake", "EmeraldAwakeShipped") -PassThru
$call = $type.GetMethod("SetThreadExecutionState", [Reflection.BindingFlags]"Static, NonPublic, Public")
$from = @($call.GetCustomAttributes([Runtime.InteropServices.DllImportAttribute], $false))[0]
"shipped: $($from.Value) $($from.EntryPoint) $($call.ReturnType.Name) $(@($call.GetParameters() | ForEach-Object { $_.ParameterType.Name }) -join ',')"
$noted = [regex]::Replace($shipped, '\[[^\]]*DllImport\([^\]]*\]\s*static extern uint SetThreadExecutionState\(uint flags\);', 'public static string Seen = ""; static uint SetThreadExecutionState(uint flags) { Seen += flags.ToString("X8") + " "; return 1; }')
if ($noted -match "DllImport|extern") { "still Windows' function"; exit 1 }
$script:AwakeCode = $noted
Set-Awake $true; Set-Awake $false
"handed over: $([EmeraldAwake]::Seen)"
'@.Replace("FILE", (Join-Path $InstallerDir "install-awake.ps1").Replace("'", "''")))
    Invoke-Script $t
    Check "it is Windows' own function in kernel32.dll" ($code -eq 0 -and $text -match "shipped: kernel32\.dll SetThreadExecutionState UInt32 UInt32")
    # ES_CONTINUOUS 80000000, ES_SYSTEM_REQUIRED 1; ES_DISPLAY_REQUIRED 2 would hold the screen
    Check "it holds the computer and not the screen, and takes that back" ($text -match "handed over: 80000001 80000000 ")
}
Scenario "awake-download" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    $h = Get-AwakeHook "function script:Add-Helper(`$Item) { Note 'step 8' }"
    Install-On $h.Change $fetchMuse
    Check "asked for before the first download, taken back after the last step that fetches ($(Get-Awake $h))" ($code -eq 0 -and (Get-Awake $h) -match "^on 0, step 8, off [1-9]\d*$")
}
Scenario "awake-download-fails" {
    $h = Get-AwakeHook
    Install-On $h.Change $fetchMuse
    Check "a download that fails: taken back all the same ($(Get-Awake $h))" ($code -eq 1 -and (Get-Awake $h) -match "^on 0, off [1-9]\d*$")
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Reset-Tree; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    $h = Get-AwakeHook "function script:Confirm-Pack { throw 'something broke (test)' }"
    Install-On $h.Change $fetchMuse
    Check "an error nobody caught: taken back all the same ($(Get-Awake $h))" ($code -ne 0 -and $text -match "something broke" -and (Get-Awake $h) -match "^on 0, off [1-9]\d*$")
}
Scenario "awake-stopped" {
    # Ctrl+C is PowerShell stopping the pipeline: the installer runs in a PowerShell of this script's own, which is stopped
    # while the downloaded pack is being checked
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    $h = Get-AwakeHook "function script:Confirm-Pack { Note 'checking'; Start-Sleep -Seconds 120; return `$true }"
    $facts = Join-Path $out "stopped-facts.ps1"; [IO.File]::WriteAllText($facts, $h.Change.ToString())
    $wrap = Join-Path $out "stopped.ps1"
    $run = "& '$((Join-Path $script:root 'installer\install.ps1').Replace("'", "''"))' -Models muse -NonInteractive -StartMenuName '$StartMenuName'"
    [IO.File]::WriteAllText($wrap, @"
`$ps = [powershell]::Create(); [void]`$ps.AddScript("$($run.Replace('"', '`"'))")
`$null = `$ps.BeginInvoke()
for (`$i = 0; `$i -lt 1200; `$i++) { if ((Test-Path -LiteralPath '$($h.Log.Replace("'", "''"))') -and [IO.File]::ReadAllText('$($h.Log.Replace("'", "''"))') -match 'checking') { break }; Start-Sleep -Milliseconds 100 }
`$ps.Stop()
"stopped: `$(`$ps.InvocationStateInfo.State)"
"@)
    Invoke-Script $wrap @() @() @{ EMERALD_TEST_FACTS = $facts }
    Check "a run stopped as by Ctrl+C: taken back ($(Get-Awake $h))" ($text -match "stopped: Stopped" -and (Get-Awake $h) -match "^on 0, checking, off [1-9]\d*$")
}
Scenario "awake-nothing-to-fetch" {
    $h = Get-AwakeHook
    Install-On $h.Change (@("-Models", "qwen4") + $link)
    Check "a pack linked from a folder, nothing to download: no call" ($code -eq 0 -and (Get-Awake $h) -eq "")
    Install-On $h.Change @("-SkipModel", "-NonInteractive")
    Check "a run that repairs: no call" ($code -eq 0 -and (Get-Awake $h) -eq "")
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On $h.Change ($fetchMuse + "-DryRun")
    Check "a dry run: no call" ($code -eq 0 -and (Get-Awake $h) -eq "")
}
Scenario "awake-python" {
    # uv fetches Python and the packages: stand-ins for it, and the stamp that says the environment is right is gone for this run
    $stamp = Join-Path $script:root ".emerald\venv.stamp"; $kept = [IO.File]::ReadAllText($stamp)
    Remove-Item -LiteralPath $stamp -Force
    $h = Get-AwakeHook "function script:Invoke-Uv { Note 'uv'; `$global:LASTEXITCODE = 1 }`r`nfunction script:Invoke-UvWithOtherPython { }"
    try { Install-On $h.Change @("-SkipModel", "-NonInteractive") } finally { [IO.File]::WriteAllText($stamp, $kept) }
    Check "asked for before uv fetches Python, taken back when that fails ($(Get-Awake $h))" ($code -eq 1 -and (Get-Awake $h) -match "^on 0, uv, uv, off 0$")      # the second one is the try without a network
}
Scenario "awake-conversion" {
    $h = Get-AwakeHook "function script:Invoke-ThroughProxy { Note 'fetch and convert'; `$global:LASTEXITCODE = 1 }"
    Install-On $h.Change @("-Models", "cascade3", "-NoDeskDive", "-NonInteractive") @() (Get-FreeHook "Q:" 500GB 500GB)
    Check "asked for before Cascade-3 is fetched and converted, taken back when that fails ($(Get-Awake $h))" ($code -eq 1 -and (Get-Awake $h) -match "^on 0, fetch and convert, off 0$")
}
Scenario "awake-refused" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    $h = Get-AwakeHook "function script:Set-Awake([bool]`$On) { Note `"tried `$On`"; throw 'Add-Type is refused (test)' }"
    Install-On $h.Change $fetchMuse
    Check "Windows refuses the call: the run goes on to the end" ($code -eq 0 -and (Test-Pack "muse"))
    Check "and says once what to do" ([regex]::Matches($text, "\[WARN\][^\n]*did not let the installer keep this computer awake[^\n]*charger[^\n]*lid open").Count -eq 1)
}
Scenario "awake-battery" {
    $battery = "function script:Test-OnBattery { return `$true }"
    $line = "\[WARN\][^\n]*battery[^\n]*charger[^\n]*lid open"
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On (Get-AwakeHook $battery).Change $fetchMuse
    Check "on battery with a download ahead: step 1 says to connect the charger, and asks nothing" ($code -eq 0 -and (Get-Step 1) -match $line -and $text -notmatch "\[Y/n\]|\[y/N\]")
    Reset-Tree
    $h = Get-AwakeHook $battery
    Install-On $h.Change @("-Models", "cascade3", "-NoDeskDive", "-NonInteractive", "-DryRun") @() (Get-FreeHook "Q:" 500GB 500GB)
    Check "with a conversion ahead too" ($code -eq 0 -and (Get-Step 1) -match $line)
    Install-On (Get-AwakeHook $battery).Change (@("-Models", "qwen4") + $link)
    Check "on battery with nothing large to fetch: no line" ($code -eq 0 -and $text -notmatch "charger")
    Reset-Tree; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On (Get-AwakeHook).Change $fetchMuse
    Check "on mains: no line" ($code -eq 0 -and $text -notmatch "charger")
}
