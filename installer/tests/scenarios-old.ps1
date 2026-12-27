# scenarios-old.ps1 - an update takes the settings of the old folder along (install-old.ps1), whichever way it is done. Dot-sourced by
# run-scenarios.ps1. The old folder is made from a real run in the test's tree: what that run left is moved into a folder of its own.
$script:oldDir = Join-Path $Work "Emerald before"
$takeOld = { @("-Source", (Join-Path $script:oldDir "models"), "-Link") }
$askOld = "Changed there by you|You changed nothing in its"      # a redirected Read-Host shows no prompt; these lines stand before it
$enterAll = @("", "", "", "", "", "", "", "", "")
function Save-AsOld {
    $o = $script:oldDir
    if (Test-Path -LiteralPath $o) { Remove-Item -LiteralPath $o -Recurse -Force }
    foreach ($d in "bin", ".emerald", "models") { New-Item -ItemType Directory -Force (Join-Path $o $d) | Out-Null }
    New-HardLinkOrCopy (Join-Path $script:root "bin\basalt.exe") (Join-Path $o "bin\basalt.exe")
    foreach ($f in "basalt_config.json", "deskdive.toml", ".emerald\basalt_config.generated.json", ".emerald\install.json", ".emerald\deskdive-address.txt") {
        $p = Join-Path $script:root $f; if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $o $f) }
    }
    foreach ($p in Get-ChildItem -LiteralPath (Join-Path $script:root "models") -File) { New-HardLinkOrCopy $p.FullName (Join-Path $o "models\$($p.Name)") }
    Reset-Tree
}
function Get-OldFiles { return ((Get-ChildItem -LiteralPath $script:oldDir -Recurse -File | Sort-Object FullName | ForEach-Object { "$($_.FullName) $($_.Length) $($_.LastWriteTimeUtc.Ticks)" }) -join "`n") }
function Edit-Json([string]$Path, [scriptblock]$Change) {
    $c = [IO.File]::ReadAllText($Path) | ConvertFrom-Json; & $Change $c
    [IO.File]::WriteAllText($Path, ($c | ConvertTo-Json -Depth 8))
}
# An older Emerald with Qwen4 and Muse (1M), DeskDive, values its installer wrote that are others today, and changes made by hand.
function New-OldEmerald {
    Install (@("-Models", "qwen4,muse", "-DeskDive", "-Context", "262k") + $link)
    Install (@("-SkipModel", "-DiskCacheGiB", "24", "-NonInteractive"))
    foreach ($f in (& $cfgFile), (Join-Path $root ".emerald\basalt_config.generated.json")) {
        Edit-Json $f { param($c) $c.engine.'conversation-cache-mib' = 1024; $c.models[1].'max-running' = 3 }
    }
    Edit-Cfg {
        param($c)
        $c.server.port = 8099; $c.server.'network-control' = $true
        $c.engine.'ram-reserve-mib' = 5120
        $c.engine | Add-Member "relaxed-drafting" $true
        $c.models[1] | Add-Member "temperature" 0.3
        $c.models[0].PSObject.Properties.Remove("spec")
    }
    [IO.File]::WriteAllText((& $tomlFile), ((Get-Toml).Replace('execution_mode = "step_confirm"', 'execution_mode = "standard"') + "# mine`r`n"))
    Save-AsOld
}
function Test-OldSettings {     # yours are there, and the installer's own are this version's
    $c = Get-Cfg; $m = Get-Entry "muse"; $q = Get-Entry "qwen4"
    $yours = $c.server.port -eq 8099 -and $c.server.'network-control' -eq $true -and $c.engine.'ram-reserve-mib' -eq 5120 -and $m.temperature -eq 0.3 -and $q.PSObject.Properties.Name -notcontains "spec"
    $its = $c.engine.'conversation-cache-mib' -eq 2048 -and $m.'max-running' -eq 4 -and $c.engine.'conversation-cache-disk-mib' -eq 24576
    if (-not ($yours -and $its)) { Write-Host "      yours $yours, the installer's $its`: $($c | ConvertTo-Json -Depth 8 -Compress)" }
    return ($yours -and $its)
}

Scenario "old-settings" {
    New-OldEmerald; $before = Get-OldFiles
    Install ((& $takeOld) + @("-NonInteractive", "-DryRun"))
    Check "a dry run names the settings and writes nothing" ($code -eq 0 -and $text -match "Changed there by you: [^\n]*port[^\n]*network-control[^\n]*ram-reserve-mib[^\n]*spec \(taken out\) of Qwen4" -and -not (Test-Path -LiteralPath (& $cfgFile)) -and -not (Get-Toml))
    Install ((& $takeOld) + "-NonInteractive")
    Check "without -Models the models of the old folder come along" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and (Test-Pack "qwen4") -and (Test-Pack "muse"))
    Check "what you changed is kept, what the installer had set is this version's" (Test-OldSettings)
    Check "a setting that is none any more is named and left out" ($text -match "left out of basalt_config\.json: relaxed-drafting" -and (Get-Cfg).engine.PSObject.Properties.Name -notcontains "relaxed-drafting")
    Check "DeskDive stays on with its own file, at the port" ((Get-Toml) -match 'execution_mode = "standard"' -and (Get-Toml) -match "# mine" -and (Get-Toml) -match ":8099/v1" -and (Test-Link "Start DeskDive"))
    Check "the server's reader accepts the config" (Test-ServerReads)
    $cfg = [IO.File]::ReadAllText((& $cfgFile)); $toml = Get-Toml; $n = (Get-Baks).Count
    Install ((& $takeOld) + "-NonInteractive")
    Check "the same command again changes nothing" ($code -eq 0 -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg -and (Get-Toml) -ceq $toml -and (Get-Baks).Count -eq $n -and $text -notmatch $askOld)
    Edit-Cfg { param($c) $c.server.port = 8101 }
    Install ((& $takeOld) + "-NonInteractive")
    Check "from then on this folder's own file counts" ($code -eq 0 -and (Get-Cfg).server.port -eq 8101)
    Check "nothing in the old folder was changed" ((Get-OldFiles) -ceq $before)
}
Scenario "old-settings-typed" {
    New-OldEmerald
    Install (& $takeOld) @("quit")
    Check "'quit' at the question changes nothing" ($code -eq 1 -and $text -match $askOld -and -not (Test-Path -LiteralPath (& $cfgFile)))
    Install (& $takeOld) $enterAll
    Check "Enter takes the settings and the models" ($code -eq 0 -and $text -match "Enter takes the models of [^\n]*Emerald before: 1 Qwen4[^\n]*, 3 Muse" -and (Test-OldSettings) -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and (Get-Toml) -match "# mine")
    Reset-Tree
    Install (& $takeOld) @("n", "1", "n", "")
    $c = Get-Cfg
    Check "'n' starts with new settings" ($code -eq 0 -and $c.server.port -ne 8099 -and $c.server.'network-control' -eq $false -and $c.engine.'ram-reserve-mib' -eq 4096 -and -not (Get-Toml) -and (Get-Aliases) -eq $alias["qwen4"])
    Reset-Tree
    Install ((& $takeOld) + @("-Models", "qwen4", "-ResetConfig", "-NonInteractive"))
    Check "so does -ResetConfig" ($code -eq 0 -and (Get-Cfg).server.port -ne 8099 -and $text -notmatch $askOld)
}
Scenario "old-file-copied-first" {     # what 1.3.1 told people to do
    New-OldEmerald
    foreach ($f in "basalt_config.json", "deskdive.toml") { Copy-Item -LiteralPath (Join-Path $oldDir $f) -Destination $root }
    Install ((& $takeOld) + "-NonInteractive")
    Check "the copied file gives the same as the old folder itself" ($code -eq 0 -and (Test-OldSettings) -and $text -match "basalt_config\.json is the one of [^\n]*Emerald before" -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and (Get-Toml) -match "# mine" -and (Test-ServerReads))
    Reset-Tree
    Copy-Item -LiteralPath (Join-Path $oldDir "basalt_config.json") -Destination $root
    Edit-Cfg { param($c) $c.server.port = 8102 }
    Install ((& $takeOld) + @("-Models", "qwen4,muse", "-NonInteractive"))
    Check "one that was changed after the copy is kept as it is" ($code -eq 0 -and (Get-Cfg).server.port -eq 8102 -and (Get-Cfg).engine.'conversation-cache-mib' -eq 1024 -and $text -match "is not the one of [^\n]*Emerald before")
}
Scenario "old-settings-late" {      # the new folder was installed with settings of its own before anybody named the old one
    New-OldEmerald
    Install (@("-Models", "cascade3,qwen4") + $link)
    Edit-Cfg { param($c) $c.server.port = 8105 }; $cfg = [IO.File]::ReadAllText((& $cfgFile))
    Install ((& $takeOld) + @("-SkipModel", "-NonInteractive"))
    Check "without a keyboard they stay, and it says that and how to take the old ones" ($code -eq 0 -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg -and $text -match "\[note\] the settings of [^\n]*Emerald before do not come along[^\n]*without -NonInteractive")
    Install (& $takeOld) $enterAll
    Check "at the keyboard it asks, and Enter leaves them" ($code -eq 0 -and $text -match "has settings of its own, not those of [^\n]*Emerald before" -and $text -match "Changed there by you: port" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg)
    Install (& $takeOld) (@("y") + $enterAll)
    Check "'y' takes them, with the old folder's models" ($code -eq 0 -and (Test-OldSettings) -and (Get-Entry "muse") -ne $null -and (Test-ServerReads))
    Check "what only this folder had stays, and its file is kept as .bak" ((Get-Entry "cascade3") -ne $null -and @(Get-Baks | Where-Object { [IO.File]::ReadAllText($_.FullName) -match '"port":\s+8105' }).Count -gt 0)
    $cfg = [IO.File]::ReadAllText((& $cfgFile))
    Install (& $takeOld) $enterAll
    Check "the same command again asks and changes nothing" ($code -eq 0 -and $text -notmatch "has settings of its own" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg)
}
Scenario "old-settings-late-deskdive" {      # both folders have a deskdive.toml
    New-OldEmerald; $before = Get-OldFiles
    Install (@("-Models", "qwen4", "-DeskDive") + $link)
    Check "this folder has one of its own" ((Get-Toml) -match 'execution_mode = "step_confirm"' -and (Get-Toml) -notmatch "# mine")
    Install (& $takeOld) (@("y") + $enterAll)
    $baks = @(Get-Baks "deskdive.toml" | Where-Object { [IO.File]::ReadAllText($_.FullName) -match 'execution_mode = "step_confirm"' })
    Check "'y' takes the old one with the settings, at the port, and keeps this folder's as .bak" ($code -eq 0 -and (Test-OldSettings) -and (Get-Toml) -match "# mine" -and (Get-Toml) -match 'execution_mode = "standard"' -and (Get-Toml) -match ":8099/v1" -and $baks.Count -eq 1)
    Check "the question names both files" ($text -match "basalt_config\.json and deskdive\.toml are kept")
    Check "nothing in the old folder has changed" ((Get-OldFiles) -ceq $before)
    $toml = Get-Toml; $n = (Get-Baks "deskdive.toml").Count
    Install (& $takeOld) $enterAll
    Check "the same command again changes nothing" ($code -eq 0 -and (Get-Toml) -ceq $toml -and (Get-Baks "deskdive.toml").Count -eq $n)
}
Scenario "old-model-later" {
    New-OldEmerald
    foreach ($f in "basalt_config.json", ".emerald\basalt_config.generated.json") { Edit-Json (Join-Path $oldDir $f) { param($c) $c.models[1].'max-context' = 1048576 } }
    Edit-Json (Join-Path $oldDir ".emerald\install.json") { param($c) $c.choices.muse.context = "1m"; $c.choices.muse.vision = $true }
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    Check "a model that is not chosen is named, with the command that brings it" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and $text -match "Muse-Glimmer-1\.5-30B is served in [^\n]*Emerald before and not here[^\n]*-Models muse -Source [^\n]*Emerald before\\models`" -Link")
    Install ((& $takeOld) + @("-Models", "muse", "-NonInteractive"))
    $m = Get-Entry "muse"
    Check "brought later, it has its settings: your change, its context and image input" ($code -eq 0 -and $m.temperature -eq 0.3 -and $m.'max-context' -eq 1048576 -and $m.vision -eq "dynamic" -and $m.'max-running' -eq 4 -and (Get-Cfg).server.port -eq 8099 -and (Test-ServerReads))
}
Scenario "old-file-broken" {
    New-OldEmerald
    $f = Join-Path $oldDir "basalt_config.json"; $good = [IO.File]::ReadAllText($f)
    [IO.File]::WriteAllText($f, $good.Substring(0, $good.Length - 20)); $before = Get-OldFiles
    Install ((& $takeOld) + "-NonInteractive")
    Check "a broken old file is named, and the installation goes on with new settings and the models that are there" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and $text -match "Emerald before\\basalt_config\.json cannot be read" -and (Get-Cfg).server.port -ne 8099 -and (Test-ServerReads) -and (Get-OldFiles) -ceq $before)
    Reset-Tree; Copy-Item -LiteralPath $f -Destination $root
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    Check "also when it was copied here; the copy is kept as .bak" ($code -eq 0 -and (Get-Cfg).engine.'ram-reserve-mib' -eq 4096 -and (Get-Baks).Count -eq 1)
    Reset-Tree; [IO.File]::WriteAllText($f, $good.Replace('8099', '"eighty"'))
    Install ((& $takeOld) + "-NonInteractive")
    Check "a port that is no number is left out, and the rest comes along" ($code -eq 0 -and $text -match "not a number that can be used in the old basalt_config\.json[^\n]*port" -and (Get-Cfg).server.port -eq 8080 -and (Get-Cfg).engine.'ram-reserve-mib' -eq 5120 -and (Test-ServerReads))
    Reset-Tree; [IO.File]::WriteAllText($f, $good.Replace('"port"', "// http://my.note `"quoted`"`r`n    `"port`""))
    Install ((& $takeOld) + "-NonInteractive")
    Check "a file with comments is not broken: the server takes them" ($code -eq 0 -and (Test-OldSettings))
}
Scenario "old-numbers" {      # numbers that Windows PowerShell cannot take for what they stand for
    New-OldEmerald
    Edit-Json (Join-Path $oldDir "basalt_config.json") { param($c) $c.server.port = 3000000000 }
    Edit-Json (Join-Path $oldDir ".emerald\install.json") { param($s) $s.diskCacheGiB = "x"; $s.idleMinutes = "y"; $s.diskCacheAutoGiB = 3000000000 }
    Install ((& $takeOld) + "-NonInteractive")
    Check "a port that no port can be, and an install.json with text for numbers: the update goes on without them" ($code -eq 0 -and $text -match "\[WARN\] not a number that can be used[^\n]*: port" -and (Get-Cfg).server.port -eq 8080 -and (Get-Cfg).engine.'ram-reserve-mib' -eq 5120 -and (Test-ServerReads))
    Edit-Json (Join-Path $root ".emerald\install.json") { param($s) $s.diskCacheGiB = "x"; $s.idleMinutes = "y"; $s.diskCacheAutoModels = -1 }
    Install @("-SkipModel", "-NonInteractive")
    Check "the same in this folder's own install.json" ($code -eq 0 -and (Get-Cfg).engine.'ram-reserve-mib' -eq 5120)
}
Scenario "old-adapters" {      # an entry with "base" has no pack: docs/configuration/adapters.md
    New-OldEmerald
    New-Item -ItemType Directory (Join-Path $oldDir "ad") | Out-Null
    foreach ($f in "a.gguf", "v.gguf") { [IO.File]::WriteAllText((Join-Path $oldDir "ad\$f"), "adapter") }
    Edit-Json (Join-Path $oldDir "basalt_config.json") {
        param($c)
        $c.models += [pscustomobject]@{ alias = "mine"; base = $alias["qwen4"]; adapter = "ad/a.gguf"; temperature = 0.2 }
        $c.models += [pscustomobject]@{ alias = "steered"; base = $alias["muse"]; adapter = @([pscustomobject]@{ file = "ad/v.gguf"; scale = 0.5 }) }
    }
    $adapter = { param($n) @((Get-Cfg).models | Where-Object { $_.alias -eq $n })[0] }
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    $m = & $adapter "mine"
    Check "the settings come along, and the adapter with its file's full path" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and $m.base -eq $alias["qwen4"] -and $m.temperature -eq 0.2 -and $m.adapter -eq (Join-Path $oldDir "ad\a.gguf") -and $m.PSObject.Properties.Name -notcontains "model" -and $text -match "keep them: [^\n]*a\.gguf" -and (Test-ServerReads))
    Check "one on a model that is not brought is named and left out" ((& $adapter "steered") -eq $null -and $text -match "\[WARN\] 'steered' is an adapter on Muse")
    Check "the last screen says that a request has to name a model" ($text -match "(?m)^  mine\s*$" -and $text -match "a request has to name one of them" -and $text -notmatch "it answers whatever name")
    Install ((& $takeOld) + @("-Models", "muse", "-NonInteractive"))
    Check "it comes when its model does" ($code -eq 0 -and (& $adapter "steered").adapter[0].file -eq (Join-Path $oldDir "ad\v.gguf") -and (& $adapter "mine") -ne $null -and (Test-ServerReads))
    # the new version unzipped over such a folder
    $before = [IO.File]::ReadAllText((& $cfgFile))
    Install @("-SkipModel", "-NonInteractive")
    Check "a run in place goes on and changes nothing in it" ($code -eq 0 -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $before)
    Install @("-RemoveModel", "muse", "-NonInteractive")
    Check "an adapter goes with its model, and is named" ($code -eq 0 -and (& $adapter "steered") -eq $null -and (& $adapter "mine") -ne $null -and $text -match "\[WARN\] 'steered' is an adapter on [^\n]*taken out" -and (Test-ServerReads))
}
Scenario "old-without-record" {
    New-OldEmerald
    Remove-Item -LiteralPath (Join-Path $oldDir ".emerald") -Recurse -Force      # as 1.0.0 and 1.1.0 left it
    Install ((& $takeOld) + @("-Models", "qwen4", "-NonInteractive"))
    Check "without a record nothing is mixed: new settings, and it says how to use the file" ($code -eq 0 -and (Get-Cfg).server.port -ne 8099 -and $text -match "does not come along: beside it is no record[^\n]*copy it to")
    # 1.0.0's and 1.2.0's own files, unzipped over: nobody's choice, so a first installation
    foreach ($v in "1.0.0", "1.2.0") {
        Reset-Tree; Copy-Shipped
        Edit-Cfg {
            param($c)
            $c.server.PSObject.Properties.Remove("network-control"); $c.models[0].PSObject.Properties.Remove("idle-unload")
            if ($v -eq "1.0.0") { foreach ($k in "alias", "embedding-gpu") { $c.models[0].PSObject.Properties.Remove($k) }; $c.engine.PSObject.Properties.Remove("spec") }
        }
        Install (@("-Models", "qwen4") + $link)
        Check "the untouched file of ${v}: this version's values" ($code -eq 0 -and (Get-Entry "qwen4").'idle-unload' -eq 1800 -and (Get-Entry "qwen4").vision -eq "dynamic" -and (Get-Entry "qwen4").spec -eq 64 -and (Get-Cfg).engine.PSObject.Properties.Name -notcontains "spec")
    }
}
Scenario "old-paths" {
    New-OldEmerald
    New-Pack (Join-Path $oldDir "models\My-Own.basalt") "mine"
    foreach ($d in "saved", "pictures") { New-Item -ItemType Directory (Join-Path $oldDir $d) | Out-Null }
    foreach ($f in "my.prof", "learned.prof") { [IO.File]::WriteAllText((Join-Path $oldDir $f), "profile") }
    Edit-Json (Join-Path $oldDir "basalt_config.json") {
        param($c)
        $c.engine | Add-Member "conversation-cache-dir" "saved"
        $c.server | Add-Member "image-dir" @("pictures", "docs")
        $c.models[0].model = Join-Path $oldDir "models\$($names['qwen4'])"
        $c.models[0] | Add-Member "expert-profile" "my.prof"; $c.models[0] | Add-Member "expert-profile-save" "learned.prof"
        $c.models += [pscustomobject]@{ model = "models/My-Own.basalt"; alias = "mine"; kv = "int8" }
        $c.models += [pscustomobject]@{ model = "models/$($names['muse'])"; alias = "second"; kv = "int8"; "max-context" = 65536 }
    }
    Install ((& $takeOld) + "-NonInteractive")
    $c = Get-Cfg
    Check "a folder and a pack of the old folder are named in full" ($code -eq 0 -and $c.engine.'conversation-cache-dir' -eq (Join-Path $oldDir "saved") -and $c.server.'image-dir'[0] -eq (Join-Path $oldDir "pictures") -and @($c.models | Where-Object { $_.alias -eq "mine" })[0].model -eq (Join-Path $oldDir "models\My-Own.basalt"))
    Check "so are the expert profiles" ((Get-Entry "qwen4").'expert-profile' -eq (Join-Path $oldDir "my.prof") -and (Get-Entry "qwen4").'expert-profile-save' -eq (Join-Path $oldDir "learned.prof") -and $text -match "keep them: [^\n]*my\.prof[^\n]*learned\.prof")
    Check "what the download brings stays relative" ($c.server.'image-dir'[1] -eq "docs")
    Check "it says what must not be deleted with the old folder" ($text -match "keep them: [^\n]*My-Own\.basalt[^\n]*saved")
    Check "a model named by its full path in the old models\ is brought here" ((Get-Entry "qwen4").model -eq "models/$($names['qwen4'])" -and (Test-Pack "qwen4"))
    Check "both entries for one pack stay" (@($c.models | Where-Object { $_.model -eq "models/$($names['muse'])" }).Count -eq 2 -and @($c.models | Where-Object { $_.alias -eq "second" })[0].'max-context' -eq 65536)
}
Scenario "old-cut-off" {
    New-OldEmerald
    Remove-Item -LiteralPath (Join-Path $oldDir "models\$($names['muse'])")      # so that Muse is downloaded, and cut off
    Set-Hub
    Install (& $takeOld) @("", "1,3", "", "", "", "")
    Check "the download is cut off, and nothing is written yet" ((Test-Cut) -and -not (Test-Path -LiteralPath (& $cfgFile)))
    Set-Hub -Whole
    Install @() @("")
    Check "the next run goes on with the old settings, without asking about them" ($code -eq 0 -and $text -match "settings: those of the Emerald you had before" -and (Test-OldSettings) -and (Get-Toml) -match "# mine")
}
# Cut off after the settings are written, and before install.json is: about 90 ms, in which both folders can have the same configuration.
Scenario "old-cut-off-late" {
    $cuts = @{
        "before deskdive.toml" = { param($f) function script:Copy-OldDeskDive { [Environment]::Exit(9) } }
        "after it"             = { param($f) $script:o = ${function:Copy-OldDeskDive}; function script:Copy-OldDeskDive { & $script:o; [Environment]::Exit(9) } }
    }
    $what = { $s = [IO.File]::ReadAllText((Join-Path $script:root ".emerald\install.json")) | ConvertFrom-Json; "$([IO.File]::ReadAllText((& $cfgFile)))$(Get-Toml)$($s.choices | ConvertTo-Json -Compress) $($s.diskCacheGiB) $($s.idleMinutes) $($s.deskdiveModel) $($s.settingsFrom)" }
    Use-TwoTrees {
        param($a, $b)
        $script:root = $a
        Install (@("-Models", "qwen4,muse", "-Context", "1m", "-NoVision", "-DiskCacheGiB", "40", "-IdleMinutes", "45") + $link) @() @{} 600
        $script:root = $b; $go = @("-Source", (Join-Path $a "models"), "-Link")
        foreach ($at in "never", "before deskdive.toml", "after it") {
            Reset-Tree
            if ($at -eq "never") { Install $go $enterAll @{} 600; $want = & $what; Check "in one go the choices come along" ($code -eq 0 -and $want -match "1m[^\n]* 40 45 " -and $want -match "# mine"); continue }
            Install-On $cuts[$at] $go $enterAll; $cut = $code
            Install @() $enterAll @{} 600
            Check "cut off $at`: the next run gives the same" ($cut -eq 9 -and $code -eq 0 -and (& $what) -ceq $want)
        }
        Reset-Tree; Install (@("-Models", "muse") + $link) @() @{} 600      # an installed folder, and "y" to the old settings
        Install-On $cuts["before deskdive.toml"] $go (@("y") + $enterAll); $cut = $code
        Install @() $enterAll @{} 600
        Check "'y' in an installed folder, cut off there: the choices come along too" ($cut -eq 9 -and $code -eq 0 -and (& $what) -match "1m[^\n]* 40 45 ")
    }
}
Scenario "old-video" {
    New-OldEmerald
    [IO.File]::WriteAllText((Join-Path $oldDir ".emerald\ffmpeg.json"), "{}"); [IO.File]::WriteAllText((Join-Path $oldDir "bin\avformat-63.dll"), "x")
    Install ((& $takeOld) + @("-NonInteractive", "-DryRun"))
    Check "video input comes along" ($code -eq 0 -and $text -match "video input is on in [^\n]*Emerald before" -and $text -match "would: download [^\n]*ffmpeg")
    Install ((& $takeOld) + @("-NonInteractive", "-DryRun", "-Models", "cascade3"))
    Check "not for a model that reads none" ($code -eq 0 -and $text -notmatch "video input is on in|would: download [^\n]*ffmpeg")
}
# Two whole trees, as after a double-click: the old one with Muse, DeskDive and port 8099, given to $Body with the new one, where
# $script:root is.
function Use-TwoTrees([scriptblock]$Body) {
    $keep = $script:root; $a = Join-Path $Work "Emerald A"; $b = Join-Path $Work "Emerald B"
    try {
        foreach ($d in $a, $b) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
        New-Tree $a; New-Tree $b; $script:root = $a
        Install (@("-Models", "muse", "-DeskDive") + $link) @() @{} 600
        Edit-Cfg { param($c) $c.server.port = 8099 }; [IO.File]::AppendAllText((& $tomlFile), "# mine`r`n")
        $script:root = $b
        & $Body $a $b
    } finally { $script:root = $keep }
}
Scenario "old-totals" {      # the counts and prices of "Pricing and totals" (serve\totals.py) lie beside basalt_config.json
    $one = "basalt_config.totals.json"; $each = "basalt_config.totals.qwen435ba3b.json", "basalt_config.totals.qwen3.8fn.json"; $prev = "basalt_config.totals.prev.json", "basalt_config.totals.qwen435ba3b.prev.json"
    $here = { @(Get-ChildItem -LiteralPath $root -File -Filter "basalt_config.totals*" | ForEach-Object { $_.Name } | Sort-Object) -join "," }
    $clear = { Get-ChildItem -LiteralPath $root -File -Filter "basalt_config.totals*" | Remove-Item -Force }
    New-OldEmerald
    foreach ($n in @($one) + $each + $prev) { [IO.File]::WriteAllText((Join-Path $oldDir $n), "{`"requests`": 812, `"file`": `"$n`"}") }
    $before = Get-OldFiles; $want = (@($one) + $each | Sort-Object) -join ","
    try {
        Install ((& $takeOld) + @("-NonInteractive", "-DryRun"))
        Check "a dry run says it and writes nothing" ($code -eq 0 -and $text -match "would: [^\n]*counts and prices" -and (& $here) -eq "")
        Install ((& $takeOld) + "-NonInteractive")
        Check "they come along with the settings, but not the closed ones, and one line says so" ($code -eq 0 -and (& $here) -eq $want -and [regex]::Matches($text, "(?m)^\[ok  \] [^\n]*counts and prices[^\n]*come from [^\n]*Emerald before").Count -eq 1 -and [IO.File]::ReadAllText((Join-Path $root $each[0])) -match $each[0])
        [IO.File]::WriteAllText((Join-Path $root $one), "{`"requests`": 900}")
        Install ((& $takeOld) + "-NonInteractive")
        Check "the same command again leaves this folder's alone" ($code -eq 0 -and [IO.File]::ReadAllText((Join-Path $root $one)) -match "900" -and $text -notmatch "counts and prices")
        & $clear; Reset-Tree; [IO.File]::WriteAllText((Join-Path $root $one), "{`"requests`": 5}")
        Install (& $takeOld) $enterAll
        Check "one that is here already is kept" ($code -eq 0 -and (& $here) -eq $want -and [IO.File]::ReadAllText((Join-Path $root $one)) -match ": 5")
        & $clear; Reset-Tree
        Install (& $takeOld) @("n", "1", "n", "")
        Check "'n' to the settings: they stay behind as well" ($code -eq 0 -and (& $here) -eq "" -and $text -notmatch "counts and prices")
        Reset-Tree
        $h = New-Object IO.FileStream((Join-Path $oldDir $each[0]), [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
        try { Install ((& $takeOld) + "-NonInteractive") } finally { $h.Close() }
        Check "one that cannot be copied is a warning, and the rest goes on" ($code -eq 0 -and (Test-OldSettings) -and $text -match "\[WARN\] [^\n]*basalt_config\.totals\.qwen435ba3b\.json[^\n]*copy" -and (& $here) -eq (($one, $each[1] | Sort-Object) -join ","))
        Check "nothing in the old folder has changed" ((Get-OldFiles) -ceq $before)
    } finally { & $clear }
}
Scenario "old-packs-without-settings" {
    Use-TwoTrees {
        param($a, $b)
        $f = Join-Path $a "basalt_config.json"; $good = [IO.File]::ReadAllText($f); [IO.File]::WriteAllText($f, $good.Substring(0, $good.Length - 20))
        Install @("-DryRun") $enterAll
        Check "the old file is broken: Enter takes the model that is there" ($code -eq 0 -and $text -match "cannot be read" -and $text -match "would: link [^\n]*Muse" -and $text -notmatch "would: download [^\n]*basalt")
        [IO.File]::WriteAllText($f, $good)
        Install @("-DryRun") @("n", "3", "n", "", "", "")
        Check "'n' to the settings: a model of the old folder is marked and linked all the same" ($code -eq 0 -and $text -match "Muse[^\n]*\[in the old folder\]" -and $text -match "would: link [^\n]*Muse" -and $text -notmatch "would: download [^\n]*basalt")
        Remove-Item -LiteralPath (Join-Path $a ".emerald\basalt_config.generated.json")
        Install @("-DryRun") @("3", "n", "", "", "", "")
        Check "no record beside the old file, as with 1.0.0: linked too" ($code -eq 0 -and $text -match "beside it is no record" -and $text -match "would: link [^\n]*Muse")
    }
}
# A wrong file of the model's name: of another size, or with other content. It must not stand in the way of the model for ever.
function New-WrongPack([string]$Path, [string]$Kind) {
    if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Force }      # a hard link of the test's pack
    New-Item -ItemType Directory -Force (Split-Path -Parent $Path) | Out-Null
    New-Pack $Path "another one" $(if ($Kind -eq "size") { 5000000 } else { $packBytes })
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir -Force
    return "$((Get-FileHash -LiteralPath $Path).Hash) $((Get-Item -LiteralPath $Path).LastWriteTimeUtc.Ticks)"
}
function Test-WrongPack([string]$Path) { return "$((Get-FileHash -LiteralPath $Path).Hash) $((Get-Item -LiteralPath $Path).LastWriteTimeUtc.Ticks)" }
Scenario "old-pack-damaged" {      # nobody named that folder: the installer found it by itself
    foreach ($answer in "n", "y") {
        Use-TwoTrees {
            param($a, $b)
            $p = Join-Path $a "models\$($names['muse'])"; $was = New-WrongPack $p "size"
            Install @() @($answer, "3", "n", "", "", "", "", "") @{} 600
            Check "'$answer', a pack of another size: step 1 says so and the model is downloaded, in the same run" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Step 1) -match "\[WARN\] [^\n]*Emerald A\\models\\[^\n]*damaged or another version[^\n]*downloaded")
            Check "the old file is as it was" ((Test-WrongPack $p) -eq $was)
        }
    }
    Use-TwoTrees {
        param($a, $b)
        $p = Join-Path $a "models\$($names['muse'])"; $was = New-WrongPack $p "content"
        Install @() @("y", "3", "n", "", "", "", "", "") @{} 600
        Check "right size, wrong SHA-256: refused, and it says that the next run downloads the model" ($code -eq 1 -and $text -match "not the pinned one" -and $text -match "Run the installer again[^\n]*download" -and -not (Test-Pack "muse"))
        Install @() $enterAll @{} 600
        Check "the next double-click does that" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Step 1) -match "\[WARN\] [^\n]*Emerald A\\models\\[^\n]*damaged or another version[^\n]*downloaded" -and (Get-Cfg).server.port -eq 8099)
        Check "the old file is as it was" ((Test-WrongPack $p) -eq $was)
    }
}
Scenario "old-pack-damaged-enter" {      # Enter at every question, or nobody at the keyboard: the old folder's model, not Qwen4
    $q = $names["qwen4"]; $m = $names["muse"]
    foreach ($kind in "size", "content") {
        foreach ($way in "double-click", "unattended") {
            Use-TwoTrees {
                param($a, $b)
                $p = Join-Path $a "models\$m"; $was = New-WrongPack $p $kind; Copy-Item -LiteralPath (Join-Path $packs $q) -Destination $serveDir
                $go = @{ ArgList = @(); Answers = $enterAll }
                if ($way -eq "unattended") { $go = @{ ArgList = @("-Source", (Join-Path $a "models"), "-Link", "-NonInteractive"); Answers = @() } }
                Install @go -Seconds 600
                if ($kind -eq "content") {
                    Check "$kind, $way`: refused, and it says that the next run downloads the model" ($code -eq 1 -and $text -match "Run the installer again[^\n]*download")
                    Install @go -Seconds 600
                }
                Check "$kind, $way`: the model is downloaded, with its settings, and no other" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Test-Pack "muse") -and -not (Test-Pack "qwen4") -and (Get-Cfg).server.port -eq 8099 -and (Get-Step 1) -match "\[WARN\] [^\n]*Emerald A\\models\\[^\n]*damaged or another version[^\n]*downloaded")
                if ($way -eq "double-click" -and $kind -eq "size") { Check "the list says so before the question" ($text -match "\[3\] [^\n]*\[in the old folder, but damaged[^\n]*downloaded\]") }
                Check "$kind, $way`: the old file is as it was" ((Test-WrongPack $p) -eq $was)
            }
        }
    }
    Use-TwoTrees {
        param($a, $b)
        $null = New-WrongPack (Join-Path $a "models\$m") "content"
        Install @() $enterAll @{} 600
        Install @() (@("n") + $enterAll) @{} 600
        Check "refused, and then begun anew: Enter takes the old folder's model all the same" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"])
    }
    Use-TwoTrees {
        param($a, $b)
        $script:root = $a; Install (@("-Models", "qwen4") + $link) @() @{} 600; $script:root = $b
        $null = New-WrongPack (Join-Path $a "models\$m") "size"
        Install @() @("", "1", "", "", "", "", "", "") @{} 600
        $typed = [regex]::Match($text, "is served in [^\n]*not here[^\n]*(-Models muse[^\n]*)")
        Check "left out by the user, it is named with a command" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and $typed.Success)
        Install @("-Models", "muse", "-Source", (Join-Path $a "models"), "-Link", "-NonInteractive") @() @{} 600
        Check "and that command, as it stands there, brings it" ($typed.Groups[1].Value -match "-Source `"$([regex]::Escape((Join-Path $a 'models')))`" -Link" -and $code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])")
    }
}
Scenario "source-pack-damaged" {      # named with -Source: refused as before, but not at every double-click after it
    foreach ($kind in "size", "content") {
        Reset-Tree
        $from = Join-Path $Work "wrong pack"; $p = Join-Path $from $names["muse"]; $was = New-WrongPack $p $kind
        Install @("-Models", "muse", "-Source", $from, "-Link", "-NoDeskDive", "-NonInteractive")
        Check "$kind`: refused, with the way out" ($code -eq 1 -and -not (Test-Pack "muse") -and $text -match "Run the installer again[^\n]*download")
        Install @("-Models", "muse", "-Source", $from, "-Link", "-NoDeskDive", "-NonInteractive")
        Check "$kind`: the same command again downloads it" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Step 1) -match "\[WARN\] [^\n]*wrong pack[^\n]*downloaded")
        Reset-Tree; $was = New-WrongPack $p $kind
        Install @("-Models", "muse", "-Source", $from, "-Link", "-NoDeskDive", "-NonInteractive")
        Install @() $enterAll
        Check "$kind`: the double-click after it downloads the model" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Requests) -match "muse|Muse")
        Check "$kind`: the file it came from is as it was" ((Test-WrongPack $p) -eq $was)
        [IO.File]::Copy((Join-Path $packs $names["muse"]), $p, $true); Reset-Tree
        Install @("-Models", "muse", "-Source", $from, "-Link", "-NoDeskDive", "-NonInteractive")
        Check "$kind`: a good file in its place is used" ($code -eq 0 -and $text -match "hard-linked" -and (Get-Requests) -eq "")
    }
}
Scenario "source-pack-replaced" {      # a good file took the place of a refused one. Windows keeps the time of a copied file, so size and time are the same
    foreach ($typed in $true, $false) {
        Reset-Tree
        $from = Join-Path $Work "wrong pack"; $p = Join-Path $from $names["muse"]; $null = New-WrongPack $p "content"
        $go = @("-Models", "muse", "-Source", $from, "-Link", "-NoDeskDive", "-NonInteractive")
        Install $go
        $time = (Get-Item -LiteralPath $p).LastWriteTimeUtc; [IO.File]::Copy((Join-Path $packs $names["muse"]), $p, $true); (Get-Item -LiteralPath $p).LastWriteTimeUtc = $time
        Install $(if ($typed) { $go + "-DryRun" } else { @("-DryRun") }) $enterAll
        $way = [regex]::Match((Get-Step 1), '\[WARN\] [^\n]*wrong pack[^\n]*good file[^\n]*install\.ps1" (-Verify)\b')
        Check "$(if ($typed) { 'the same command' } else { 'a double-click' }): it says how to have the file looked at again" ($code -eq 0 -and $way.Success)
        Install $(if ($typed) { $go + "-Verify" } else { @("-Verify") }) $enterAll
        Check "and that takes it, without a download" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "hard-linked" -and (Get-Requests) -eq "")
    }
    $null = New-WrongPack $p "content"; Reset-Tree; $null = New-WrongPack $p "content"
    Install $go; Install ($go + "-Verify")
    Check "a file that is still wrong is refused with -Verify too" ($code -eq 1 -and $text -match "not the pinned one" -and -not (Test-Pack "muse"))
}
Scenario "old-none-first" {      # the settings are taken, a model is not chosen yet, and the Start Menu is the new folder's from then on
    Use-TwoTrees {
        param($a, $b)
        Install @() @("y", "none", "", "", "", "") @{} 600
        Check "the run without a model says that the settings come with the first one" ($code -eq 0 -and $text -match "Changed there by you: port" -and -not (Test-Path -LiteralPath (& $cfgFile)) -and $text -match "your settings from [^\n]*Emerald A come along then")
        Install @() $enterAll @{} 600
        Check "the next double-click takes them without asking, and the model" ($code -eq 0 -and $text -notmatch "There is an Emerald in" -and $text -match "your settings come along from [^\n]*Emerald A" -and (Get-Cfg).server.port -eq 8099 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Toml) -match "# mine" -and (Get-Requests) -eq "")
        Install @() $enterAll @{} 600
        Check "after that this folder's own file counts" ($code -eq 0 -and $text -notmatch "come along from" -and $text -match "already right: basalt_config\.json")
    }
    Use-TwoTrees {
        param($a, $b)
        Install @() @("n", "none", "", "", "", "") @{} 600
        Install @() @("3", "n", "", "", "", "") @{} 600
        Check "'n' counts for the next run as well, and the old pack is still found" ($code -eq 0 -and $text -notmatch "There is an Emerald in|come along from" -and (Get-Cfg).server.port -ne 8099 -and $text -match "hard-linked" -and (Get-Requests) -eq "")
    }
    Use-TwoTrees {
        param($a, $b)
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Install @() $enterAll @{} 600
        Check "a first run that could not ask leaves the question to the next one" ($code -eq 0 -and $text -match "There is an Emerald in [^\n]*Emerald A\." -and (Get-Cfg).server.port -eq 8099)
    }
}
Scenario "old-folder-renamed" {      # and the new version unzipped in its place, or elsewhere
    Use-TwoTrees {
        param($a, $b)
        $was = "$a before"; if (Test-Path -LiteralPath $was) { Remove-Item -LiteralPath $was -Recurse -Force }
        Rename-Item -LiteralPath $a -NewName (Split-Path -Leaf $was)
        Install @("-DryRun") @("quit")
        Check "the folder the Start Menu names is gone: it says so before the first question" ($code -eq 1 -and $text -match "\[note\] The Start Menu names an Emerald in [^\n]*Emerald A, which is not there now[^\n]*-Source `"C:\\the old folder\\models`" -Link")
        New-Tree $a; $script:root = $a
        Install @("-DryRun") @("quit")
        Check "the new version stands in its place: the same" ($code -eq 1 -and $text -match "\[note\] An Emerald was installed in this folder before[^\n]*type quit[^\n]*-Source")
        Install @("-Source", (Join-Path $was "models"), "-Link", "-NonInteractive") @() @{} 600
        Check "the command it gives brings the settings and the model" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Requests) -eq "" -and $text -notmatch "was installed in this folder before")
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Check "a run in an installed folder says nothing of it" ($code -eq 0 -and $text -notmatch "was installed in this folder before|which is not there now")
    }
}
Scenario "old-by-start-menu" {      # unzipped into a new folder, and the installer started with a double-click
    $keep = $script:root; $a = Join-Path $Work "Emerald A"; $b = Join-Path $Work "Emerald B"
    try {
        foreach ($d in $a, $b) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
        New-Tree $a; New-Tree $b; $script:root = $a
        Install (@("-Models", "muse") + $link) @() @{} 600
        Edit-Cfg { param($c) $c.server.port = 8099 }
        $script:root = $b
        Install @("-SkipModel", "-NonInteractive", "-DryRun") @() @{} 600
        Check "without a keyboard and -Source it does not touch on them" ($code -eq 0 -and $text -notmatch "Emerald A")
        Install @() $enterAll @{} 600
        Check "it finds the old Emerald by the Start Menu and asks" ($code -eq 0 -and $text -match "There is an Emerald in [^\n]*Emerald A\." -and $text -match "Changed there by you: port\.")
        Check "Enter takes the settings and links the model" ((Get-Cfg).server.port -eq 8099 -and (Get-Aliases) -eq $alias["muse"] -and $text -match "hard-linked" -and (Get-Requests) -eq "")
        Install @() $enterAll @{} 600
        Check "the next run does not ask again" ($code -eq 0 -and $text -notmatch "There is an Emerald in")
        # back to the old version: its folder is as it was
        $script:root = $a
        Install @("-SkipModel", "-NonInteractive") @() @{} 600
        Check "the old folder still works as it did" ($code -eq 0 -and $text -match "already right: basalt_config\.json" -and (Get-Cfg).server.port -eq 8099)
    } finally { $script:root = $keep }
}
Scenario "old-unzip-over" {      # the new archive over the old folder: it has no basalt_config.json, so the user's stays
    Install (@("-Models", "qwen4,muse") + $link)
    Edit-Json (Join-Path $root ".emerald\basalt_config.generated.json") { param($c) $c.engine.'conversation-cache-mib' = 1024 }
    Edit-Cfg { param($c) $c.server.port = 8099; $c.engine.'conversation-cache-mib' = 1024; $c.models[1] | Add-Member "temperature" 0.3; $c.models[1] | Add-Member "dump-final-r" $true }
    Get-ChildItem -LiteralPath $src -File | Copy-Item -Destination $root -Force
    Install @("-SkipModel", "-NonInteractive")
    $c = Get-Cfg
    Check "your changes are kept, the installer's own values are new" ($code -eq 0 -and $c.server.port -eq 8099 -and (Get-Entry "muse").temperature -eq 0.3 -and $c.engine.'conversation-cache-mib' -eq 2048 -and $text -notmatch "the one of the download again")
    Check "a setting that is none any more is left out here too" ($text -match "left out of basalt_config\.json: dump-final-r" -and (Get-Entry "muse").PSObject.Properties.Name -notcontains "dump-final-r" -and (Test-ServerReads))
    Check "the archive holds no basalt_config.json" (-not (Test-Path -LiteralPath (Join-Path $src "basalt_config.json")))
}
