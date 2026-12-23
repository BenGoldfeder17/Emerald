# scenarios-idle.ps1 - scenarios about when an idle model is unloaded. Dot-sourced by run-scenarios.ps1.

# ---- the screen stays on while a model is loaded: an idle one leaves
function Get-Idle([string]$Key) { return (Get-Entry $Key).'idle-unload' }
# The command under the last screen's sentence on this, "" when there is none.
function Get-IdleCommand { return [regex]::Match($text, '(?m)^ *(powershell .*-IdleMinutes \d+)\s*$').Groups[1].Value }
# Types a command into a window as a user has it: PowerShell with Windows' default policy, which runs no script, or a command
# prompt. In the unzipped folder, or in another one. Only a whole command that goes to install.ps1 is run.
function Invoke-Typed([string]$Command, [string]$In, [switch]$Cmd) {
    $script:text = ""; $script:code = -1
    if ($Command -notmatch 'installer\\install\.ps1') { return }
    $script:runNo++
    $o = Join-Path $out ("{0:000}.txt" -f $script:runNo)
    $line = "$Command -StartMenuName `"$StartMenuName`""        # never the real Start Menu folder
    $old = $env:PSExecutionPolicyPreference; Push-Location -LiteralPath $In
    try {
        $env:PSExecutionPolicyPreference = $null
        if ($Cmd) {
            $f = Join-Path $out ("{0:000}.cmd" -f $script:runNo); [IO.File]::WriteAllText($f, "@$line`r`n")
            & cmd.exe /d /c "`"$f`" > `"$o`" 2>&1 < nul"
        } else {
            $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes("$line; exit `$LASTEXITCODE"))
            & cmd.exe /d /c "`"$psExe`" -NoProfile -ExecutionPolicy Restricted -EncodedCommand $enc > `"$o`" 2>&1 < nul"
        }
        $script:code = $LASTEXITCODE
    } finally { Pop-Location; $env:PSExecutionPolicyPreference = $old }
    $script:text = [IO.File]::ReadAllText($o)
}
Scenario "idle-unload" {
    Install (@("-Models", "qwen4") + $link)
    Check "a new config unloads the only model after 30 minutes, and says so" ((Get-Idle "qwen4") -eq 1800 -and $text -match "After 30 minutes without a request" -and $text -match "-IdleMinutes 0")
    Invoke-Typed (Get-IdleCommand) $env:SystemRoot
    Check "the command it prints runs as typed in a PowerShell with Windows' default policy, from any folder" ($code -eq 0 -and $null -eq (Get-Idle "qwen4"))
    Check "-IdleMinutes 0 keeps it loaded, and says what that means" ($text -match "stays on" -and $text -match "-IdleMinutes 30")
    Check "both say that Emerald has to be started again" ($text -match "stop and start Emerald")
    Invoke-Typed (Get-IdleCommand) $env:SystemRoot -Cmd
    Check "the command for the other way runs in a command prompt" ($code -eq 0 -and (Get-Idle "qwen4") -eq 1800 -and $text -match "stop and start Emerald")
    Install @("-SkipModel", "-IdleMinutes", "0", "-NonInteractive")
    Install (@("-Models", "muse") + $link)
    Check "the choice holds when a model is added" ($null -eq (Get-Idle "qwen4") -and (Get-Idle "muse") -eq 60)
    Install @("-SkipModel", "-IdleMinutes", "10", "-HomeModel", "muse", "-NonInteractive")
    Check "another time is for the home model alone" ((Get-Idle "muse") -eq 600 -and (Get-Idle "qwen4") -eq 60 -and (Test-ServerReads))
    Edit-Cfg { param($c) $c.models[0].'idle-unload' = 7200 }
    Install @("-SkipModel", "-NonInteractive")
    Check "a time of your own stays, and is the one it names" ((Get-Idle "muse") -eq 7200 -and $text -match "After 120 minutes without a request")
}
Scenario "idle-unload-existing" {     # made by an installer before this setting: nothing of it in the config and the records
    Install (@("-Models", "qwen4,muse") + $link)
    foreach ($f in "basalt_config.json", ".emerald\basalt_config.generated.json", ".emerald\install.json") {
        $c = [IO.File]::ReadAllText((Join-Path $root $f)) | ConvertFrom-Json
        if ($c.server) { $c.models[0].PSObject.Properties.Remove("idle-unload") } else { $c.PSObject.Properties.Remove("idleMinutes") }
        [IO.File]::WriteAllText((Join-Path $root $f), ($c | ConvertTo-Json -Depth 8))
    }
    foreach ($run in "stays as it is", "also on the run after that") {
        Install @("-SkipModel", "-NonInteractive")
        Check "an existing config $run, and the last screen names the switch" ($null -eq (Get-Idle "qwen4") -and (Get-Idle "muse") -eq 60 -and $text -match "-IdleMinutes 30")
    }
    Invoke-Typed "powershell -ExecutionPolicy Bypass -File installer\install.ps1 -SkipModel -IdleMinutes 30" $root      # docs/known-issues.md, docs/running.md
    Check "the command of the documentation sets it for the home model alone, without a question" ($code -eq 0 -and (Get-Idle "qwen4") -eq 1800 -and (Get-Idle "muse") -eq 60)
    Install @("-SkipModel", "-ResetConfig", "-NonInteractive")
    Check "-ResetConfig sets it as a new config" ((Get-Idle "qwen4") -eq 1800)
}
