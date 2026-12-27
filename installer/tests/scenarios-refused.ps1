# scenarios-refused.ps1 - packs that are damaged, gone, never checked, or cannot be read at the moment, and the way on after each.
# Dot-sourced by run-scenarios.ps1 after scenarios-old.ps1, whose trees and answers it uses.
$notes = { Join-Path $script:root ".emerald\models.verified.json" }
function Get-Notes { $p = & $notes; if (Test-Path -LiteralPath $p) { return [IO.File]::ReadAllText($p) } else { return "" } }
function Get-Bad { return @(Get-ChildItem -LiteralPath (Join-Path $script:root "models") -Filter "*.bad-*" -File) }
function Get-PackPath([string]$Key, [string]$In = $script:root) { return (Join-Path $In "models\$($names[$Key])") }
function Copy-ToHub { foreach ($k in $args) { Copy-Item -LiteralPath (Join-Path $packs $names[$k]) -Destination $serveDir -Force } }
function Break-Pack([string]$Path) {      # other bytes, the same size and time: a file that went bad on the drive
    $t = (Get-Item -LiteralPath $Path).LastWriteTimeUtc; Remove-Item -LiteralPath $Path -Force
    New-Pack $Path "gone bad"; (Get-Item -LiteralPath $Path).LastWriteTimeUtc = $t
}
# Installed models, with a setting of the user's in the entry of the last one.
function Set-Installed([string]$Keys) {
    Reset-Tree; Install (@("-Models", $Keys, "-NoDeskDive") + $link); Copy-ToHub "qwen4" "muse"
    Edit-Cfg { param($c) $c.models[@($c.models).Count - 1] | Add-Member "temperature" 0.3 }
}
function Install-Way([string]$Way) { if ($Way -eq "unattended") { Install @("-NonInteractive") } else { Install @() $enterAll } }
function Test-MuseBack([string]$Want = $alias["muse"]) { return ($code -eq 0 -and (Get-Aliases) -eq $Want -and (Test-Pack "muse") -and (Get-Entry "muse").temperature -eq 0.3 -and $text -match "(?m)^Emerald is installed\.") }
$raw = "CategoryInfo|FullyQualifiedErrorId|At line:|At C:|Exception calling"      # PowerShell's own error text
$installed = "(?m)^Emerald is installed\."

# ---- a pack that the installer set aside
Scenario "refused-then-next-run" {
    foreach ($way in "double-click", "unattended") {
        foreach ($had in "muse", "qwen4,muse") {
            Set-Installed $had; $want = Get-Aliases
            Break-Pack (Get-PackPath "muse")
            Install @("-Verify", "-NonInteractive")
            Check "$way, $had`: -Verify sets the damaged pack aside and says that the next run downloads it" ($code -eq 1 -and @(Get-Bad).Count -eq 1 -and $text -match "run the installer again to download the right one")
            Install-Way $way
            Check "$way, $had`: that run brings it back, with its settings" (Test-MuseBack $want)
            Check "$way, $had`: and no model that nobody asked for" ($had -match "qwen4" -or -not (Test-Pack "qwen4"))
            if ($way -eq "double-click") { Check "$had`: the list says so" ($text -match "\[3\] [^\n]*\[[^\n]*damaged[^\n]*downloaded again\]") }
            $n = (Get-Requests).Length
            Install-Way $way
            Check "$way, $had`: after that it is a model like any other" ($code -eq 0 -and (Get-Requests).Length -eq $n -and $text -notmatch "downloaded again")
        }
    }
}
Scenario "refused-as-printed" {      # -Verify as the installer prints it, with its questions
    foreach ($had in "muse", "qwen4,muse") {
        Set-Installed $had; $want = Get-Aliases
        Break-Pack (Get-PackPath "muse")
        Install @("-Verify") $enterAll
        Check "$had`: -Verify finds it" ($code -eq 1 -and @(Get-Bad).Count -eq 1)
        Install @() $enterAll
        Check "$had`: one double-click with Enter brings it back, with its settings" ((Test-MuseBack $want) -and $text -match "models: [^\n]*Muse")
    }
}
Scenario "refused-declined" {      # another answer is followed, and Enter does not insist after it
    $after = {
        param($what)
        Check "$what`: it is followed" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and -not (Test-Pack "muse"))
        Install @() $enterAll
        Check "$what`: the list still names it, and Enter takes nothing" ($code -eq 0 -and $text -match "\[3\] [^\n]*\[[^\n]*damaged[^\n]*\]" -and (Get-Aliases) -eq $alias["qwen4"] -and (Get-Requests) -notmatch "Muse")
        Install @("-NonInteractive")
        Check "$what`: nor does a run without questions" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and (Get-Requests) -notmatch "Muse")
    }
    foreach ($what in "none", "-Models qwen4", "-RemoveModel muse") {
        Set-Installed "qwen4,muse"; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
        if ($what -eq "none") { Install @() (@("none") + $enterAll) } else { Install (($what -split " ") + "-NonInteractive") }
        & $after $what
    }
    Get-Bad | Remove-Item -Force
    Install @() $enterAll
    Check "with the file deleted the list says nothing more of it" ($code -eq 0 -and $text -notmatch "\[3\] [^\n]*damaged")
    Set-Installed "muse"; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
    Install @() (@("1") + $enterAll)
    Check "another model in its place" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"])
    & $after "another model"
}
Scenario "refused-file-deleted" {      # "delete it when you want"
    Set-Installed "qwen4,muse"; $want = Get-Aliases; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
    Get-Bad | Remove-Item -Force
    Install @() $enterAll
    Check "the file that was set aside is deleted first: the model comes all the same" (Test-MuseBack $want)
    Set-Installed "qwen4,muse"; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
    Edit-Cfg { param($c) $c.models[1] | Add-Member "adapter" @([pscustomobject]@{ file = "a.gguf"; scale = 0.5 }) }
    Install @("-SkipModel", "-IdleMinutes", "40", "-NonInteractive")
    Check "a run with -SkipModel in between leaves the model out" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"])
    Install @() $enterAll
    Check "and the next one brings it back, with its settings" ((Test-MuseBack $want) -and (Get-Entry "muse").adapter[0].scale -eq 0.5)
    # 1.3.1 set it aside: the file is there, and no note
    Set-Installed "qwen4,muse"; Rename-Item -LiteralPath (Get-PackPath "muse") -NewName "$($names['muse']).bad-20261225-120000"
    Install @() $enterAll
    Check "an earlier version had set it aside: the same" (Test-MuseBack $want)
    Remove-Item -LiteralPath (Get-PackPath "muse") -Force; $n = (Get-Requests).Length
    Install @() $enterAll
    Check "the good one is deleted by hand later, and the old .bad- file is still there: nothing comes back" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and (Get-Requests).Length -eq $n)
}
Scenario "refused-before-the-first-config" {      # packs that were copied into models\, and nothing was ever installed
    foreach ($way in "double-click", "unattended") {
        Reset-Tree; New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null; Copy-ToHub "qwen4" "muse"
        Copy-Item -LiteralPath (Join-Path $packs $names["qwen4"]) -Destination (Get-PackPath "qwen4"); New-Pack (Get-PackPath "muse") "a bad copy"
        Install-Way $way
        Check "$way`: the bad one is refused" ($code -eq 1 -and @(Get-Bad).Count -eq 1 -and $text -match "run the installer again to download the right one")
        Install-Way $way
        Check "$way`: the next run has both" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and (Get-Requests) -match "Muse" -and (Get-Requests) -notmatch "Qwen4")
    }
}
Scenario "refused-choices-of-others" {      # what was chosen for the model that was named is not for the one that comes back
    foreach ($way in "-Models", "typed") {
        Set-Installed "muse"; Remove-Item -LiteralPath (& $notes) -Force; Break-Pack (Get-PackPath "muse"); $was = Get-Entry "muse"
        if ($way -eq "typed") { Install @() @("1", "n", "", "y", "1m", "y", "n", "", "") } else { Install @("-Models", "qwen4", "-Context", "1m", "-Vision", "-NonInteractive") }
        $aside = $code -eq 1 -and @(Get-Bad).Count -eq 1
        Remove-Item -LiteralPath (Join-Path $serveDir $names["muse"]) -Force
        Install @() $enterAll; $cut = $code      # cut off once more, before the pack is there
        Copy-ToHub "muse"
        Install @() $enterAll
        $m = Get-Entry "muse"; $q = Get-Entry "qwen4"
        Check "$way`: both models are there after the second cut" ($aside -and $cut -eq 1 -and $code -eq 0 -and $m.temperature -eq 0.3 -and $q -ne $null)
        Check "$way`: 1M and image input are the named model's" ($q.'max-context' -eq 1048576 -and $q.vision -eq "dynamic")
        Check "$way`: the one that comes back keeps its own" ($m.'max-context' -eq $was.'max-context' -and $m.kv -eq $was.kv -and "$($m.vision)" -eq "$($was.vision)" -and $m.PSObject.Properties.Name -notcontains "prompt-a16")
    }
    Set-Installed "qwen4,muse"; Remove-Item -LiteralPath (& $notes) -Force; Break-Pack (Get-PackPath "muse")
    Install @("-Context", "1m", "-NonInteractive"); $aside = $code -eq 1 -and @(Get-Bad).Count -eq 1
    Install @() $enterAll
    Check "a run that named no model meant every installed one, this one too" ($aside -and $code -eq 0 -and (Get-Entry "qwen4").'max-context' -eq 1048576 -and (Get-Entry "muse").'max-context' -eq 1048576)
}
Scenario "refused-another-removed" {
    foreach ($name in "mistral5", $alias["mistral5"]) {
        Set-Installed "qwen4,muse,mistral5"; Edit-Cfg { param($c) $c.models[1] | Add-Member "temperature" 0.3 }; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
        Install @("-RemoveModel", $name, "-NonInteractive"); $removed = $code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"]
        Install @() $enterAll
        Check "-RemoveModel $name`: the model that was set aside is still brought back, with its settings, and the removed one is not" ($removed -and (Test-MuseBack "$($alias['qwen4']),$($alias['muse'])"))
    }
    Set-Installed "qwen4,muse"; Edit-Cfg { param($c) $c.models[1].alias = "my muse" }; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
    Install @("-RemoveModel", "my muse", "-NonInteractive"); $removed = $code -eq 0
    Install @() $enterAll
    Check "removed by the name it has in basalt_config.json, it stays away" ($removed -and $code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and (Get-Requests) -notmatch "Muse")
}
Scenario "refused-skipmodel-between" {
    foreach ($how in "downloaded", "put there by hand") {
        Reset-Tree; Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link); Copy-ToHub "qwen4" "muse"
        Install @("-SkipModel", "-NoVision", "-NonInteractive")
        Edit-Cfg { param($c) $c.models[0].PSObject.Properties.Remove("spec"); $c.models[0] | Add-Member "temperature" 0.3 }
        $was = Get-Entry "qwen4" | ConvertTo-Json -Compress; $gen = Join-Path $root ".emerald\basalt_config.generated.json"
        Break-Pack (Get-PackPath "qwen4"); Install @("-Verify", "-NonInteractive"); $aside = $code -eq 1
        foreach ($port in "8090", "8091") { Install @("-SkipModel", "-Port", $port, "-NonInteractive") }      # twice: it waits as long as it has to
        $between = (Get-Aliases) -eq $alias["muse"]
        if ($how -eq "downloaded") { Install @() $enterAll } else { Copy-Item -LiteralPath (Join-Path $packs $names["qwen4"]) -Destination (Get-PackPath "qwen4"); Install @("-Models", "qwen4", "-NonInteractive") }
        $is = Get-Entry "qwen4" | ConvertTo-Json -Compress
        if ($is -cne $was) { Write-Host "      was $was`n      is  $is" }
        Check "$how`: the entry is the one it had: what was turned off or taken out stays so" ($aside -and $between -and $code -eq 0 -and $is -ceq $was)
        Check "$how`: and the record knows the installer's own settings from the user's" ([IO.File]::ReadAllText($gen) -match '"spec"' -and [IO.File]::ReadAllText($gen) -notmatch '"temperature"')
    }
}
Scenario "refused-served-from-elsewhere" {
    Set-Installed "qwen4,muse"; Break-Pack (Get-PackPath "muse"); Install @("-Verify", "-NonInteractive")
    $d = Join-Path $Work "other place"; New-Item -ItemType Directory -Force $d | Out-Null; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $d -Force
    Edit-Cfg { param($c) $c.models[1].model = (Join-Path $d $names["muse"]).Replace("\", "/") }
    Install @() $enterAll
    Check "the configuration names a good pack in another folder: nothing is missing, and the note ends" ($code -eq 0 -and $text -match "\[3\] [^\n]*\[installed\]" -and $text -notmatch "Enter brings back" -and (Get-Notes) -notmatch "aside" -and (Get-Requests) -notmatch "Muse" -and (Get-Entry "muse").temperature -eq 0.3)
}
# ---- packs that somebody deleted by hand
Scenario "gone-by-hand" {
    foreach ($way in "double-click", "unattended") {
        Set-Installed "muse"; Remove-Item -LiteralPath (Get-PackPath "muse") -Force
        Install-Way $way
        Check "$way`: the only model is gone: it comes back with its settings, not Qwen4" ((Test-MuseBack) -and -not (Test-Pack "qwen4"))
        Set-Installed "qwen4,muse"; Remove-Item -LiteralPath (Get-PackPath "muse") -Force
        Install-Way $way
        Check "$way`: one of two is gone: that is how to get rid of a model" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and (Get-Requests) -notmatch "basalt")
    }
    Set-Installed "muse"; Copy-Item -LiteralPath (Join-Path $packs $names["qwen4"]) -Destination (Get-PackPath "qwen4"); Remove-Item -LiteralPath (Get-PackPath "muse") -Force
    Install @() $enterAll
    Check "also when the pack of a model that is not served lies there" (Test-MuseBack)
    foreach ($last in "-SkipModel", "none") {
        Set-Installed "muse"; Remove-Item -LiteralPath (Get-PackPath "muse") -Force; $cfg = [IO.File]::ReadAllText((& $cfgFile))
        if ($last -eq "none") { Install @() (@("none") + $enterAll) } else { Install @("-SkipModel", "-NonInteractive") }
        Check "$last`: nor does it send anybody to Start Emerald, or say that an entry goes" ($text -notmatch "click 'Start Emerald'|its entry is taken out")
        Check "$last without any pack does not end with 'Emerald is installed.'" ($text -notmatch $installed -and $text -match "run the installer again" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg)
    }
    Install @() $enterAll
    Check "and Enter brings the model back after it" (Test-MuseBack)
}
Scenario "gone-in-the-old-folder" {
    foreach ($way in "double-click", "unattended") {
        Use-TwoTrees {
            param($a, $b)
            Copy-ToHub "qwen4" "muse"; Remove-Item -LiteralPath (Get-PackPath "muse" $a) -Force
            if ($way -eq "unattended") { Install @("-Source", (Join-Path $a "models"), "-Link", "-NonInteractive") @() @{} 600 } else { Install @() $enterAll @{} 600 }
            Check "$way`: the old Emerald's only model is gone: it is downloaded, with the settings, and no Qwen4" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Test-Pack "muse") -and (Get-Cfg).server.port -eq 8099)
        }
    }
}

# ---- a pack that cannot be read at the moment is not a damaged one
function Use-Locked([string]$Path, [scriptblock]$Body) {      # open in another program that shares it with nobody
    $h = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
    try { & $Body } finally { $h.Close() }
}
function Use-Denied([string]$Path, [scriptblock]$Body) {
    & icacls.exe $Path /deny "*S-1-1-0:(RD)" | Out-Null
    try { & $Body } finally { & icacls.exe $Path /remove:d "*S-1-1-0" | Out-Null }
}
$badDrive = { param($f) function script:Get-LargeFileSha256([string]$x) { throw (New-Object IO.IOException "Data error (cyclic redundancy check).", -2147024873) } }
function Test-SaidOnly([string]$Path, [string]$Why) {      # a plain sentence with the file's name, and nothing was done about the file
    $line = @($text -split "`r?`n" | Where-Object { $_ -match "^\[FAIL\]" })
    $ok = $code -eq 1 -and $line.Count -eq 1 -and $line[0].Contains($Path) -and $line[0] -match $Why -and $text -notmatch $raw -and $text -notmatch "damaged|wrong header|not the pinned"
    $ok = $ok -and (Get-Notes) -notmatch "refused|aside" -and (Test-Path -LiteralPath $Path) -and (Get-Requests) -notmatch "NVFP4"
    if (-not $ok) { Write-Host "      exit $code; $($line -join ' / '); notes: $((Get-Notes) -replace '\s+', ' ')" }
    return $ok
}
$busy = "in use by another program[^\n]*run the installer again"
$noAccess = "(?i)access[^\n]*rights[^\n]*run the installer again"
$sick = "drive could not read[^\n]*[Rr]ename or delete[^\n]*downloads"
Scenario "unreadable-in-the-old-folder" {
    Use-TwoTrees {
        param($a, $b)
        Copy-ToHub "qwen4" "muse"; $p = Get-PackPath "muse" $a
        Use-Locked $p { Install @() $enterAll @{} 600 }
        Check "in use: said, and nothing else" (Test-SaidOnly $p $busy)
        Use-Denied $p { Install @() $enterAll @{} 600 }
        Check "no right to read it: the same" (Test-SaidOnly $p $noAccess)
        Install @() $enterAll @{} 600
        Check "when it is free again it is linked, and nothing is downloaded" ($code -eq 0 -and $text -match "hard-linked" -and (Get-Requests) -eq "" -and (Get-Cfg).server.port -eq 8099)
    }
    Use-TwoTrees {
        param($a, $b)
        Copy-ToHub "qwen4" "muse"; $p = Get-PackPath "muse" $a
        Install-On $badDrive @() $enterAll
        Check "the drive cannot read it: said, with the way on" ($code -eq 1 -and $text -match $sick -and $text -notmatch $raw -and (Get-Notes) -notmatch "refused|aside" -and (Test-Path -LiteralPath $p))
        Remove-Item -LiteralPath $p -Force; $here = Get-PackPath "muse" $b; if (Test-Path -LiteralPath $here) { Remove-Item -LiteralPath $here -Force }
        Install @() $enterAll @{} 600
        Check "and that way brings the model, with the settings" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Requests) -match "Muse" -and (Get-Cfg).server.port -eq 8099)
    }
}
Scenario "unreadable-in-models" {
    Set-Installed "qwen4,muse"; $want = Get-Aliases; $p = Get-PackPath "muse"
    Use-Locked $p { Install @("-Verify", "-NonInteractive") }
    Check "-Verify, in use: said, and nothing else" ((Test-SaidOnly $p $busy) -and @(Get-Bad).Count -eq 0)
    Use-Denied $p { Install @("-Verify", "-NonInteractive") }
    Check "-Verify, no right to read it: the same" ((Test-SaidOnly $p $noAccess) -and @(Get-Bad).Count -eq 0)
    Install @("-Verify", "-NonInteractive")
    Check "free again: it is verified" ($code -eq 0 -and $text -match $installed -and (Get-Aliases) -eq $want)
    Remove-Item -LiteralPath (& $notes) -Force      # Muse alone is unreadable: the stand-in is for one name
    Install-On { param($f) $script:h = ${function:Get-LargeFileSha256}; function script:Get-LargeFileSha256([string]$x) { if ($x -match "Muse") { throw (New-Object IO.IOException "Data error (cyclic redundancy check).", -2147024873) }; & $script:h $x } } @("-Verify", "-NonInteractive")
    $cmd = [regex]::Match($text, 'install\.ps1" (-Models \S+)').Groups[1].Value
    Check "the drive cannot read it: said, with a command that downloads it" ((Test-SaidOnly ([IO.Path]::GetFullPath($p)) $sick) -and $cmd)
    Remove-Item -LiteralPath $p -Force
    if ($cmd) { Install (($cmd -split " ") + "-NonInteractive") }
    Check "and that command does, with its settings" (Test-MuseBack $want)
    # nothing is installed yet, and the pack that was copied in is in use: not Qwen4 instead
    Reset-Tree; New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null; Copy-ToHub "qwen4" "muse"; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $p
    Use-Locked $p { Install @("-NonInteractive") }
    Check "before the first installation: said, and no other model" (Test-SaidOnly $p $busy)
}
Scenario "unreadable-from-source" {
    $from = Join-Path $Work "own packs"; New-Item -ItemType Directory -Force $from | Out-Null
    $p = Join-Path $from $names["muse"]; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $p -Force; Copy-ToHub "muse"
    foreach ($how in "copy", "link") {
        $go = @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive"); if ($how -eq "link") { $go += "-Link" }
        Use-Locked $p { Install $go }
        Check "$how`: in use" (Test-SaidOnly $p $busy)
        Install $go
        Check "$how`: free again it is taken" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Requests) -eq "")
        Reset-Tree; Copy-ToHub "muse"
    }
    Install-On { param($f) function script:Copy-Item { throw (New-Object IO.IOException "The request could not be performed because of an I/O device error.", -2147023779) } } @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    Check "copy: the drive that is written to fails: said, and the good source is not blamed" ($code -eq 1 -and $text -match "Writing to [^\n]*Muse[^\n]*did not work \([^\n]*I/O device error\)[^\n]*run the installer again" -and $text -notmatch "delete|damaged|$raw" -and (Get-Notes) -notmatch "refused|aside")
    Install-On { param($f) function script:Copy-Item { throw (New-Object IO.IOException "Data error (cyclic redundancy check).", -2147024873) }; function script:Get-LargeFileSha256([string]$x) { throw (New-Object IO.IOException "Data error (cyclic redundancy check).", -2147024873) } } @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    Check "copy: the drive cannot read all of it: said, with the way on" (Test-SaidOnly $p $sick)
    Remove-Item -LiteralPath $p -Force
    Install @() $enterAll
    Check "and that way brings the model" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Requests) -match "Muse")
}
Scenario "unreadable-download" {      # a virus scanner reads the 20 GB that have just arrived
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null; Copy-ToHub "muse"
    $p = (Get-PackPath "muse") + ".part"; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $p
    Use-Locked $p { Install @("-Models", "muse", "-NonInteractive") }
    Check "a finished download in use: said, and it stays" (Test-SaidOnly $p $busy)
    Install @("-Models", "muse", "-NonInteractive")
    Check "the next run takes it" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Requests) -notmatch "Muse")
    # the converted Cascade-3 of an earlier run: not 63 GB once more
    Reset-Tree; $p = (Get-PackPath "cascade3") + ".part"; New-SparsePack $p 1181116006
    Use-Locked $p { Install @("-Models", "cascade3", "-NonInteractive") }
    Check "a finished conversion in use: the same" (Test-SaidOnly $p $busy)
}
Scenario "unreadable-delta-source" {
    foreach ($f in $deltaBin, $deltaPy, (Join-Path $packs $names["qwen4-abliterated"])) { Copy-Item -LiteralPath $f -Destination $serveDir }
    Install (@("-Models", "qwen4") + $link); $p = Get-PackPath "qwen4"
    Use-Locked $p { Install @("-Models", "qwen4-abliterated", "-NonInteractive") }
    Check "the standard Qwen4 is in use: said, and the whole pack is not downloaded instead" ((Test-SaidOnly $p $busy) -and (Get-Requests) -notmatch "delta")
    Install-On { param($f) function script:Invoke-DeltaApply { return 1 }; function script:Get-LargeFileSha256([string]$x) { throw (New-Object IO.IOException "Data error (cyclic redundancy check).", -2147024873) } } @("-Models", "qwen4-abliterated", "-NonInteractive")
    Check "the drive cannot read all of it while the delta is applied: said, with a command for both" ((Test-SaidOnly $p $sick) -and $text -match "-Models qwen4-abliterated,qwen4\s")
    Install @("-Models", "qwen4-abliterated", "-NonInteractive")
    Check "free again the delta is applied" ($code -eq 0 -and (Test-Pack "qwen4-abliterated") -and (Get-Requests) -match "basalt-p3-delta\.bin" -and (Get-Requests) -notmatch "abliterated-NVFP4")
}
Scenario "unreadable-helper" {      # Cascade-3's: its own file and the pack; the installation stays whole
    Set-Pack120; New-Item -ItemType Directory -Force (& $hDir) | Out-Null
    $f = Join-Path (& $hDir) "model.safetensors"; Copy-Item -LiteralPath (Join-Path $hp "hub\model.safetensors") -Destination $f
    Use-Locked $f { Install-C3 }
    Check "its downloaded file in use: said, and the file stays" ((Test-Whole) -and (Test-Said "in use by another program") -and $text -notmatch $raw -and (Test-Path -LiteralPath $f) -and (Get-C3) -eq $script:before)
    Install-C3
    Check "free again it is added, without a second download" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Get-Requests) -notmatch "model\.safetensors")
}

# ---- packs in models\ that nobody has checked yet
Scenario "unchecked-with-enter" {
    foreach ($kind in "content", "size") {
        Set-Installed "qwen4,muse"; $want = Get-Aliases; Remove-Item -LiteralPath (Get-PackPath "muse") -Force
        New-Pack (Get-PackPath "muse") "a bad copy" $(if ($kind -eq "size") { 5000000 } else { $packBytes })
        Install @() $enterAll
        if ($kind -eq "size") { Check "another size: named, with a command, and not called installed" ($code -eq 2 -and $text -notmatch $installed -and (Get-LastScreen) -match "-Models muse"); continue }
        Check "wrong content: refused, and it says that the next run downloads the right one" ($code -eq 1 -and $text -match "run the installer again to download the right one")
        Install @() $enterAll
        Check "and it does" (Test-MuseBack $want)
    }
    Set-Installed "muse"; Remove-Item -LiteralPath (& $notes) -Force
    New-Pack (Join-Path $root "models\My-Own.basalt") "mine"; Edit-Cfg { param($c) $c.models += [pscustomobject]@{ model = "models/My-Own.basalt"; alias = "mine"; kv = "int8" } }
    Install @("-SkipModel", "-NonInteractive")
    Check "-SkipModel does not look at them" ($code -eq 0 -and $text -match "not looked at \(-SkipModel\)" -and $text -notmatch "hashing")
    Install @() $enterAll
    Check "Enter checks a pack without a note" ($code -eq 0 -and $text -match "hashing Muse" -and (Get-Notes) -match $sha["muse"])
    Check "a model of your own is not judged" ($text -notmatch "My-Own[^\n]*(damaged|pinned|hash)" -and (Get-Aliases) -match "mine")
    Install @() $enterAll
    Check "once" ($code -eq 0 -and $text -notmatch "hashing" -and $text -match "already installed and verified")
}
Scenario "unchecked-both-linked" {      # both models\ lead to one folder, as INSTALL.txt advises before an update
    foreach ($kind in "good", "good, never checked", "damaged") {
        Use-TwoTrees {
            param($a, $b)
            Copy-ToHub "qwen4" "muse"
            $store = Join-Path $Work "store"; if (Test-Path -LiteralPath $store) { Remove-Item -LiteralPath $store -Recurse -Force }
            [IO.Directory]::Move("$a\models", $store); foreach ($t in $a, $b) { & cmd.exe /c "mklink /J `"$t\models`" `"$store`"" | Out-Null }
            if ($kind -eq "good, never checked") { Remove-Item -LiteralPath "$a\.emerald\models.verified.json" -Force }
            if ($kind -eq "damaged") { $null = New-WrongPack (Join-Path $store $names["muse"]) "content" }
            try {
                Install @() $enterAll @{} 600
                if ($kind -eq "good") { Check "what the old Emerald has checked is not read again" ($code -eq 0 -and $text -notmatch "hashing" -and $text -match "verified" -and (Get-Notes) -match $sha["muse"]) }
                elseif ($kind -ne "damaged") { Check "without its note it is checked" ($code -eq 0 -and $text -match "hashing Muse" -and (Get-Notes) -match $sha["muse"]) }
                else {
                    Check "a damaged one is found" ($code -eq 1 -and $text -match "not the pinned one")
                    Install @() $enterAll @{} 600
                    Check "and the next run downloads it" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Requests) -match "Muse")
                }
            } finally { foreach ($t in $a, $b) { [IO.Directory]::Delete("$t\models") } }
        }
    }
}
Scenario "unchecked-copy-of-old" {      # copied by hand from the old folder, which keeps the time, and one copy went bad on the way
    foreach ($way in "double-click", "unattended") {
        Use-TwoTrees {
            param($a, $b)
            Copy-ToHub "qwen4" "muse"; New-Item -ItemType Directory -Force "$b\models" | Out-Null
            Copy-Item -LiteralPath (Get-PackPath "muse" $a) -Destination (Get-PackPath "muse" $b); Break-Pack (Get-PackPath "muse" $b)
            $go = { if ($way -eq "unattended") { Install @("-Source", "$a\models", "-Link", "-NonInteractive") @() @{} 600 } else { Install @() $enterAll @{} 600 } }
            & $go
            Check "$way`: the old folder's note is not for a copy: it is read, and refused" ($code -eq 1 -and $text -match "not the pinned one" -and $text -notmatch "already installed and verified")
            & $go
            Check "$way`: and the next run has a good one, with the settings" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Get-FileHash -LiteralPath (Get-PackPath "muse" $b)).Hash -ieq $sha["muse"] -and (Get-Cfg).server.port -eq 8099)
            if ($way -eq "double-click") { return }      # the Start Menu names the new folder by now, so nothing leads to the old one
            Remove-Item -LiteralPath (Get-PackPath "muse" $b) -Force; $n = Join-Path $b ".emerald\models.verified.json"; Remove-Item -LiteralPath $n -Force
            New-HardLinkOrCopy (Get-PackPath "muse" $a) (Get-PackPath "muse" $b)
            & $go
            Check "$way`: a hard link is the same file, and is not read again" ($code -eq 0 -and $text -match "already installed and verified" -and $text -notmatch "hashing")
        }
    }
}

# ---- DeskDive needs a DLL that Windows does not bring
Scenario "deskdive-dll-missing" {
    if (-not $StubEngine) { Write-Host "    (only with -StubEngine)"; return }
    Use-Program "deskdive.exe" { param($p) Copy-Item -LiteralPath $script:stubExe -Destination $p } {
        Install (@("-Models", "qwen4", "-DeskDive") + $link) @() @{ EMERALD_TEST_ENGINE = "deskdive-dll" }
        $last = Get-LastScreen
        Check "its self-check ends with 0xC0000135: the last screen names the Visual C++ runtime" ($code -eq 2 -and $last -match "0xC0000135" -and $last -match "What to do:[^\n]*Visual C\+\+ Redistributable for ARM64[^\n]*vc_redist\.arm64\.exe" -and $last -match "-NoDeskDive")
    }
}
