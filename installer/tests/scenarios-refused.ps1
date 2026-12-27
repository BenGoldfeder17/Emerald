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

# ---- a pack that cannot be read at the moment is not a damaged one
function Use-Held([string]$Path, [scriptblock]$Body) {      # open in another program that shares it with nobody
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
        Use-Held $p { Install @() $enterAll @{} 600 }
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
    Use-Held $p { Install @("-Verify", "-NonInteractive") }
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
    Use-Held $p { Install @("-NonInteractive") }
    Check "before the first installation: said, and no other model" (Test-SaidOnly $p $busy)
}
Scenario "unreadable-from-source" {
    $from = Join-Path $Work "own packs"; New-Item -ItemType Directory -Force $from | Out-Null
    $p = Join-Path $from $names["muse"]; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $p -Force; Copy-ToHub "muse"
    foreach ($how in "copy", "link") {
        $go = @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive"); if ($how -eq "link") { $go += "-Link" }
        Use-Held $p { Install $go }
        Check "$how`: in use" (Test-SaidOnly $p $busy)
        Install $go
        Check "$how`: free again it is taken" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Requests) -eq "")
        Reset-Tree; Copy-ToHub "muse"
    }
    Install-On { param($f) function script:Copy-Item { throw (New-Object IO.IOException "Data error (cyclic redundancy check).", -2147024873) } } @("-Models", "muse", "-Source", $from, "-NoDeskDive", "-NonInteractive")
    Check "copy: the drive cannot read all of it: said, with the way on" (Test-SaidOnly $p $sick)
    Remove-Item -LiteralPath $p -Force
    Install @() $enterAll
    Check "and that way brings the model" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Requests) -match "Muse")
}
Scenario "unreadable-download" {      # a virus scanner reads the 20 GB that have just arrived
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null; Copy-ToHub "muse"
    $p = (Get-PackPath "muse") + ".part"; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $p
    Use-Held $p { Install @("-Models", "muse", "-NonInteractive") }
    Check "a finished download in use: said, and it stays" (Test-SaidOnly $p $busy)
    Install @("-Models", "muse", "-NonInteractive")
    Check "the next run takes it" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Requests) -notmatch "Muse")
    # the converted Cascade-3 of an earlier run: not 63 GB once more
    Reset-Tree; $p = (Get-PackPath "cascade3") + ".part"; New-SparsePack $p 1181116006
    Use-Held $p { Install @("-Models", "cascade3", "-NonInteractive") }
    Check "a finished conversion in use: the same" (Test-SaidOnly $p $busy)
}
Scenario "unreadable-delta-source" {
    foreach ($f in $deltaBin, $deltaPy, (Join-Path $packs $names["qwen4-abliterated"])) { Copy-Item -LiteralPath $f -Destination $serveDir }
    Install (@("-Models", "qwen4") + $link); $p = Get-PackPath "qwen4"
    Use-Held $p { Install @("-Models", "qwen4-abliterated", "-NonInteractive") }
    Check "the standard Qwen4 is in use: said, and the whole pack is not downloaded instead" ((Test-SaidOnly $p $busy) -and (Get-Requests) -notmatch "delta")
    Install @("-Models", "qwen4-abliterated", "-NonInteractive")
    Check "free again the delta is applied" ($code -eq 0 -and (Test-Pack "qwen4-abliterated") -and (Get-Requests) -match "basalt-p3-delta\.bin" -and (Get-Requests) -notmatch "abliterated-NVFP4")
}
Scenario "unreadable-helper" {      # Cascade-3's: its own file and the pack; the installation stays whole
    Set-Pack120; New-Item -ItemType Directory -Force (& $hDir) | Out-Null
    $f = Join-Path (& $hDir) "model.safetensors"; Copy-Item -LiteralPath (Join-Path $hp "hub\model.safetensors") -Destination $f
    Use-Held $f { Install-C3 }
    Check "its downloaded file in use: said, and the file stays" ((Test-Whole) -and (Test-Said "in use by another program") -and $text -notmatch $raw -and (Test-Path -LiteralPath $f) -and (Get-C3) -eq $script:before)
    Install-C3
    Check "free again it is added, without a second download" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Get-Requests) -notmatch "model\.safetensors")
}
