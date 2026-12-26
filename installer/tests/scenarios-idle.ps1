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
# ---- an update keeps a configuration in which the model never leaves: the next run at a keyboard asks about it, once
$idleQuestion = 'Unloaded after a pause'      # the line before either question about it; a redirected Read-Host shows no prompt
# What an installer before this setting left: no time in the home model's entry, none in the records.
function Remove-IdleSetting {
    foreach ($f in "basalt_config.json", ".emerald\basalt_config.generated.json", ".emerald\install.json") {
        $c = [IO.File]::ReadAllText((Join-Path $root $f)) | ConvertFrom-Json
        if ($c.server) { $c.models[0].PSObject.Properties.Remove("idle-unload") } else { $c.PSObject.Properties.Remove("idleMinutes") }
        [IO.File]::WriteAllText((Join-Path $root $f), ($c | ConvertTo-Json -Depth 8))
    }
}
function Get-AskedCount { return [regex]::Matches($text, $idleQuestion).Count }
function Get-RecordedIdle { return [string]([IO.File]::ReadAllText((Join-Path $root ".emerald\install.json")) | ConvertFrom-Json).idleMinutes }
$enter = @("", "", "", "", "", "", "", "", "", "", "", "")      # every question gets its default
Scenario "idle-unload-asked" {
    Install (@("-Models", "qwen4,muse") + $link)
    Remove-IdleSetting
    Copy-Item -LiteralPath (Join-Path $src "basalt_config.json") -Destination (& $cfgFile) -Force      # unzipped over the folder
    Install @() $enter
    Check "after unzipping over an older folder it asks, once, and says why" ($code -eq 0 -and (Get-AskedCount) -eq 1 -and $text -match "In this configuration Qwen4-35B-A3B stays loaded[^\r\n]*screen stays on")
    Check "Enter sets 30 minutes for the home model and records it" ((Get-Idle "qwen4") -eq 1800 -and (Get-Idle "muse") -eq 60 -and (Get-RecordedIdle) -eq "30" -and (Test-ServerReads))
    Install @() $enter
    Check "the run after that does not ask" ($code -eq 0 -and (Get-AskedCount) -eq 0 -and (Get-Idle "qwen4") -eq 1800)
    Remove-IdleSetting
    Install @() @("", "", "", "", "0")
    Check "0 keeps the model loaded and is recorded" ($code -eq 0 -and (Get-AskedCount) -eq 1 -and $null -eq (Get-Idle "qwen4") -and (Get-RecordedIdle) -eq "0")
    Install @() $enter
    Check "and '0' is not asked again" ($code -eq 0 -and (Get-AskedCount) -eq 0 -and $null -eq (Get-Idle "qwen4"))
    Remove-IdleSetting
    Install @() @("", "", "", "y")
    Check "with the advanced settings open it is asked once as well" ($code -eq 0 -and $text -match "The conversation cache on disk keeps conversations" -and (Get-AskedCount) -eq 1 -and (Get-Idle "qwen4") -eq 1800 -and (Get-RecordedIdle) -eq "30")
    Remove-IdleSetting
    $before = [IO.File]::ReadAllText((& $cfgFile))
    Install @() @("", "", "", "", "quit")
    Check "'quit' at the question changes nothing" ($code -eq 1 -and $text -match "Stopped\. Nothing was changed" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $before)
    Install @("-SkipModel") $enter
    Check "-SkipModel asks nothing and changes nothing" ($code -eq 0 -and (Get-AskedCount) -eq 0 -and $null -eq (Get-Idle "qwen4") -and (Get-RecordedIdle) -eq "")
    Edit-Cfg { param($c) $c.engine | Add-Member -NotePropertyName "idle-unload" -NotePropertyValue 900 }
    Install @() $enter
    Check "a time under engine is an answer already" ($code -eq 0 -and (Get-AskedCount) -eq 0 -and $null -eq (Get-Idle "qwen4"))
    Edit-Cfg { param($c) $c.engine.PSObject.Properties.Remove("idle-unload"); $c.models[0] | Add-Member -NotePropertyName "idle-unload" -NotePropertyValue 0 }
    Install @() $enter
    Check "and so is one in the home model's entry, also 0" ($code -eq 0 -and (Get-AskedCount) -eq 0 -and (Get-Idle "qwen4") -eq 0)
}
