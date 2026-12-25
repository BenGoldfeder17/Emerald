# scenarios-helper.ps1 - scenarios about Cascade-3's helper model (install-helper.ps1): added to a new pack and to one of 1.2.0,
# into a copy where the pack is shared, and every way it can fail. Dot-sourced by run-scenarios.ps1, whose functions they use.
# The pack and the helper are small ones that the release's own converter puts together (make_helper.py); the stub is the
# helper's author's page; cut_converter.py spoils a conversion.

$script:hp = Join-Path $Work "helper"; $script:c3Name = $names["cascade3"]
$script:c3Dest = { Join-Path $script:root "models\$($script:c3Name)" }
$script:hDir = { Join-Path $script:root "models\.cascade3-helper" }
function Set-HelperHub {      # what the author's page has
    if (-not (Test-Path -LiteralPath (Join-Path $script:hp "catalog.ps1"))) {
        New-Item -ItemType Directory -Force $script:hp | Out-Null
        $ErrorActionPreference = "Continue"
        & (Join-Path $script:root ".venv\Scripts\python.exe") -I (Join-Path $PSScriptRoot "make_helper.py") $script:root $script:hp 2>&1 | Out-File (Join-Path $logs "make_helper.log")
        if ($LASTEXITCODE -ne 0) { throw "make_helper.py failed; see $logs\make_helper.log. The release's converter has to know Cascade-3's helper model" }
        $ErrorActionPreference = "Stop"
        foreach ($p in "source", "source-with") { New-Item -ItemType Directory -Force (Join-Path $script:hp $p) | Out-Null }
        $script:catalogText = [IO.File]::ReadAllText((Join-Path $script:hp "catalog.ps1"))
    }
    $script:before = (Get-FileHash -LiteralPath (Join-Path $script:hp "before.basalt")).Hash; $script:after = (Get-FileHash -LiteralPath (Join-Path $script:hp "after.basalt")).Hash
    foreach ($f in "config.json", "model.safetensors") { Copy-Item -LiteralPath (Join-Path $script:hp "hub\$f") -Destination $serveDir -Force; Remove-Item -LiteralPath (Join-Path $serveDir "$f.faults") -Force -ErrorAction SilentlyContinue }
    Copy-Item -LiteralPath (Join-Path $script:hp "before.basalt") -Destination (Join-Path $script:hp "source\$($script:c3Name)") -Force
    Copy-Item -LiteralPath (Join-Path $script:hp "after.basalt") -Destination (Join-Path $script:hp "source-with\$($script:c3Name)") -Force
}
# One run with the small Cascade-3 in the catalog. $More is PowerShell that changes what the installer knows (common.ps1).
function Install-C3([string[]]$ArgList = @("-NonInteractive"), [string[]]$Answers = @(), [string]$More = "", [string]$Convert = "", [hashtable]$Env = @{}) {
    $p = Join-Path $out ("helper-{0:000}.ps1" -f ($script:runNo + 1)); [IO.File]::WriteAllText($p, $script:catalogText + "`r`n" + $More)
    $e = @{ EMERALD_TEST_HELPER = $p; EMERALD_TEST_CONVERT = $Convert }; foreach ($k in $Env.Keys) { $e[$k] = $Env[$k] }
    if ($Convert) {
        $d = Join-Path $script:root "tools\convert"; Move-Item -LiteralPath "$d\convert.py" -Destination "$d\convert_real.py"; Copy-Item -LiteralPath (Join-Path $PSScriptRoot "cut_converter.py") -Destination "$d\convert.py"
    }
    try { Install $ArgList $Answers $e } finally { if ($Convert) { Remove-Item -LiteralPath "$d\convert.py"; Move-Item -LiteralPath "$d\convert_real.py" -Destination "$d\convert.py" } }
}
# The pack as 1.2.0 left it: verified, in the configuration, without a helper.
function Set-Pack120([switch]$Shared) {
    Reset-Tree; Set-HelperHub
    if ($Shared) { Install-C3 @("-Models", "cascade3", "-Source", (Join-Path $script:hp "source"), "-Link", "-NoHelper", "-NonInteractive") }
    else { Install-C3 @("-Models", "cascade3", "-Source", (Join-Path $script:hp "source"), "-NoHelper", "-NonInteractive") }
    if ($code -ne 0 -or (Get-C3) -ne $script:before) { throw "the pack of 1.2.0 could not be set up" }
    if (Test-Path -LiteralPath $script:reqLog) { Remove-Item -LiteralPath $script:reqLog -Force }
}
function Get-C3 { $p = & $script:c3Dest; if (Test-Path -LiteralPath $p) { return (Get-FileHash -LiteralPath $p).Hash } else { return "" } }
function Get-Links([string]$Path) { return @(& fsutil.exe hardlink list $Path).Count }
function Test-Source([string]$Name = "source") { return ((Get-FileHash -LiteralPath (Join-Path $script:hp "$Name\$($script:c3Name)")).Hash -eq $(if ($Name -eq "source") { $script:before } else { $script:after })) }
function Test-Tidy { return (-not (Test-Path -LiteralPath (& $script:hDir)) -and @(Get-ChildItem -LiteralPath (Join-Path $script:root "models") -Force | Where-Object { $_.Name -ne $script:c3Name }).Count -eq 0) }
function Test-Whole { return ($code -eq 0 -and (Get-Aliases) -eq $alias["cascade3"] -and (Test-Link "Start Emerald") -and $text -match "Emerald is installed\." -and $text -notmatch "CategoryInfo|FullyQualifiedErrorId|At line:") }
function Test-Said([string]$Why) { return ([regex]::Matches($text, "works, without its helper model: [^\n]*$Why[^\n]*run the installer again").Count -ge 2) }      # when it happens, and on the last screen
function Test-Loads {      # the pack reads as a pack: the engine goes by the same header
    & (Join-Path $script:root ".venv\Scripts\python.exe") -I -c "import sys; sys.path.insert(0, sys.argv[1]); from model_file import ModelFile; m = ModelFile(sys.argv[2]); sys.exit(0 if all(m.verify(k) for k in m.names()) else 1)" (Join-Path $script:root "tools") (& $script:c3Dest)
    return $LASTEXITCODE -eq 0
}

Scenario "helper-fresh" {
    Set-HelperHub
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null      # NVIDIA's model, just converted
    Copy-Item -LiteralPath (Join-Path $script:hp "before.basalt") -Destination ((& $script:c3Dest) + ".part")
    Install-C3 @("-Models", "cascade3", "-NonInteractive")
    Check "a new Cascade-3 gets its helper model" ((Test-Whole) -and (Get-C3) -eq $script:after)
    Check "one line names it before the download, with its author, size and licence" ((Get-Step 1) -match "\[ok  \][^\n]*helper model[^\n]*45%[^\n]*leventct's Nemotron-Labs-Cascade-3-30B-A3B-DFlash2[^\n]*GB[^\n]*OpenMDW-1\.1[^\n]*-NoHelper")
    Check "and the last screen" ((Get-LastScreen) -match "(?s)Emerald is installed\..*works with a helper model, leventct's Nemotron-Labs-Cascade-3-30B-A3B-DFlash2")
    Check "only its two files are fetched, at the pinned revision" (@((Get-Requests).Trim() -split "`n").Count -eq 2 -and (Get-Requests) -match "leventct/\S+/resolve/1f5c1ff56801b2048ac8dbaecb8d7981dc857400/model\.safetensors 200")
    Check "nothing is left of it but the pack" (Test-Tidy)
    Check "the configuration has no word of it" ((Get-Entry "cascade3").PSObject.Properties.Name -notcontains "spec")
    $was = (Get-Item -LiteralPath (& $script:c3Dest)).LastWriteTimeUtc
    Install-C3
    Check "the next run leaves the pack alone and fetches nothing" ((Test-Whole) -and $text -match "already installed and verified" -and $text -notmatch "Step 8" -and (Get-Item -LiteralPath (& $script:c3Dest)).LastWriteTimeUtc -eq $was -and @((Get-Requests).Trim() -split "`n").Count -eq 2)
}
Scenario "helper-pack-of-1.2.0" {
    Set-Pack120
    $cfg = [IO.File]::ReadAllText((& $cfgFile))
    Install-C3 @("-NonInteractive", "-DryRun")
    Check "a dry run says it and changes nothing" ($code -eq 0 -and $text -match "would: download leventct/" -and (Get-C3) -eq $script:before -and (Get-Requests) -eq "" -and (Test-Tidy))
    Install-C3
    Check "a pack of 1.2.0 gets the helper when the installer runs again, in place" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Test-Tidy) -and $text -notmatch "copy of its own")
    Check "without NVIDIA's 63 GB" ((Get-Requests) -notmatch "nvidia" -and @((Get-Requests).Trim() -split "`n").Count -eq 2)
    Check "the configuration stays as it was" ([IO.File]::ReadAllText((& $cfgFile)) -eq $cfg)
    Set-Pack120
    Install-C3 @() @("", "", "")
    Check "somebody who starts it again and presses Enter at every question gets it" ($code -eq 0 -and $text -match "Step 8" -and (Get-C3) -eq $script:after -and (Test-Tidy))
    Set-Pack120
    Get-ChildItem -LiteralPath (Join-Path $root ".emerald") | Where-Object { $_.Name -ne "venv.stamp" } | Remove-Item -Force -Recurse
    Install-C3 @("-SkipModel", "-NonInteractive")
    Check "-SkipModel leaves the pack as it is" ($code -eq 0 -and (Get-C3) -eq $script:before -and (Get-Requests) -eq "")
    Install-C3 @() @("", "", "")
    Check "one whose SHA-256 was not checked here is checked first, then gets it" ($code -eq 0 -and $text -match "hashing" -and (Get-C3) -eq $script:after)
}
Scenario "helper-shared-pack" {
    Set-Pack120 -Shared
    $theirs = Join-Path $script:hp "source\$($script:c3Name)"; $time = (Get-Item -LiteralPath $theirs).LastWriteTimeUtc
    New-Pack ((& $script:c3Dest) + ".helper.copying") "a copy that was cut off"      # and what else a run left that was
    [IO.File]::WriteAllText((Join-Path $root "models\.dflash2-cut.bin"), "x"); New-Item -ItemType Directory -Force (Join-Path (& $script:hDir) "undo-copy") | Out-Null
    Install-C3
    Check "a pack that another folder has as well gets it in a copy" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Get-Links (& $script:c3Dest)) -eq 1 -and $text -match "copy of its own")
    Check "the other folder's pack is what it was, to the byte and the time" ((Test-Source) -and (Get-Item -LiteralPath $theirs).LastWriteTimeUtc -eq $time -and (Get-Links $theirs) -eq 1)
    Check "nothing is left beside it, also not of the run that was cut off" (Test-Tidy)
    Reset-Tree; Set-HelperHub
    Install-C3 @("-Models", "cascade3", "-Source", (Join-Path $script:hp "source"), "-Link", "-NonInteractive")
    Check "the update with -Source and -Link does both at once" ((Test-Whole) -and $text -match "hard-linked" -and (Get-C3) -eq $script:after -and (Test-Source) -and (Test-Tidy))
    Reset-Tree; Set-HelperHub
    Install-C3 @("-Models", "cascade3", "-Source", (Join-Path $script:hp "source"), "-Link", "-NonInteractive") @() "" "fail"
    Check "when the copy cannot be finished, the link stays" ((Test-Whole) -and (Test-Said "converter exit code 1") -and (Get-C3) -eq $script:before -and (Get-Links (& $script:c3Dest)) -eq 2 -and (Test-Source) -and -not (Test-Path -LiteralPath ((& $script:c3Dest) + ".helper.copying")))
}
Scenario "helper-no-room" {
    Set-Pack120 -Shared
    $full = "function Get-FreeBytes([string]`$Path) { return [int64](1GB + 3000000) }"
    Install-C3 @("-NonInteractive") @() $full
    Check "a shared pack without the room for a copy stays as it is, and the installation is whole" ((Test-Whole) -and (Get-C3) -eq $script:before -and (Get-Links (& $script:c3Dest)) -eq 2 -and (Get-Requests) -eq "")
    Check "it says what the helper needs, and why" ((Test-Said "needs [\d.,]+ GB of free disk space, because the pack is shared with another folder[^\n]*copy of its own") -and $text -notmatch "Step 8")
    Install-C3 @("-NonInteractive") @() "`$script:asked = 0; function Get-FreeBytes([string]`$Path) { `$script:asked++; if (`$script:asked -eq 1) { return [int64](100GB) } else { return [int64](1MB) } }"
    Check "the same when the drive filled up meanwhile" ((Test-Whole) -and (Test-Said "needs [\d.,]+ GB of free disk space") -and (Get-C3) -eq $script:before -and (Get-Links (& $script:c3Dest)) -eq 2)
    Install-C3
    Check "with the room it is added by a later run" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Test-Source))
    Set-Pack120
    Install-C3 @("-NonInteractive") @() $full
    Check "a pack of this folder alone needs no copy, but room as well" ((Test-Whole) -and (Test-Said "needs [\d.,]+ GB of free disk space") -and $text -notmatch "is shared" -and (Get-C3) -eq $script:before)
}
Scenario "helper-disk-plan" {
    $real = @{ EMERALD_TEST_SIZES = "real" }
    function Get-Need([string[]]$More) { Install (@("-Models", "cascade3", "-DryRun", "-NonInteractive") + $More) @() $real; if ($text -match "need about (\d+) GB") { return [int]$Matches[1] } else { return -1 } }
    New-SparsePack (& $script:c3Dest) $realSize["cascade3"]
    $need = Get-Need; Check "an installed Cascade-3: the download, the converter's file and the pack's growth ($need GB)" ($need -ge 3 -and $need -le 4)
    $need = Get-Need @("-NoHelper"); Check "nothing with -NoHelper ($need GB)" ($need -eq 1)
    New-Item -ItemType Directory -Force (& $script:hDir) | Out-Null; New-SparsePack (Join-Path (& $script:hDir) "model.safetensors") 1056256072
    $need = Get-Need; Check "what is downloaded already does not count ($need GB)" ($need -ge 2 -and $need -le 3)
    Remove-Item -LiteralPath (& $script:hDir) -Recurse -Force; Remove-Item -LiteralPath (& $script:c3Dest) -Force
    $big = Join-Path $Work "bigpacks-c3"; if (-not (Test-Path -LiteralPath $big)) { New-SparsePack (Join-Path $big $names["cascade3"]) $realSize["cascade3"] }
    $need = Get-Need @("-Source", $big, "-Link"); Check "a linked pack: the copy too ($need GB)" ($need -ge 21 -and $need -le 23)
}
Scenario "helper-wrong-checksum" {
    Set-Pack120
    $b = [IO.File]::ReadAllBytes((Join-Path $serveDir "model.safetensors")); $b[$b.Length - 9] = $b[$b.Length - 9] -bxor 1; [IO.File]::WriteAllBytes((Join-Path $serveDir "model.safetensors"), $b)
    Install-C3
    Check "another file than the pinned one is refused, and the installation is whole" ((Test-Whole) -and (Test-Said "not the pinned one") -and (Get-C3) -eq $script:before)
    Check "and it is not kept" (-not (Test-Path (Join-Path (& $script:hDir) "model.safetensors*")))
    Set-HelperHub
    Install-C3
    Check "the next run fetches it again and adds it" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Test-Tidy))
    Set-Pack120
    New-Item -ItemType Directory -Force (& $script:hDir) | Out-Null; [IO.File]::WriteAllBytes((Join-Path (& $script:hDir) "model.safetensors"), $b)
    Install-C3
    Check "one that is there already is checked as well" ((Test-Whole) -and (Get-C3) -eq $script:after)
}
Scenario "helper-download" {
    Set-Pack120
    [IO.File]::WriteAllText((Join-Path $serveDir "model.safetensors.faults"), "cut:100000`n403`n403`n")
    Install-C3
    Check "a download that is cut off: the installation is whole, and what arrived is kept" ((Test-Whole) -and (Test-Said "cut off") -and (Get-C3) -eq $script:before -and (Get-Item -LiteralPath (Join-Path (& $script:hDir) "model.safetensors.part")).Length -eq 100000)
    Install-C3
    Check "the next run goes on from there" ((Test-Whole) -and $text -match "resuming at" -and (Get-Requests) -match "model\.safetensors 206" -and (Get-C3) -eq $script:after -and (Test-Tidy))
    Set-Pack120
    foreach ($f in "config.json", "model.safetensors") { Remove-Item -LiteralPath (Join-Path $serveDir $f) -Force }
    Install-C3
    Check "a page that is gone: the installation is whole all the same" ((Test-Whole) -and (Test-Said "could not be downloaded") -and (Get-C3) -eq $script:before)
    Set-HelperHub; [IO.File]::WriteAllText((Join-Path $serveDir "model.safetensors.refuse"), "emerald-installer")
    Install-C3
    Check "huggingface_hub is the second way in, as for the packs" ((Test-Whole) -and $text -match "trying huggingface_hub" -and (Get-C3) -eq $script:after -and (Test-Tidy))
    Remove-Item -LiteralPath (Join-Path $serveDir "model.safetensors.refuse") -Force
}
Scenario "helper-proxy" {
    Set-Pack120
    $hub = "`$script:HubUrl = 'http://hub.test:$StubPort'"
    With-Proxy "basic" -Name "user" -Password "p@ss" {
        Install-C3 @("-NonInteractive") @() $hub "" (New-ProxyEnv)
        Check "a proxy that refuses the sign-in: said, with what to do, and the installation is whole" ((Test-Whole) -and (& $script:adviceShown) -and $text -notmatch "trying huggingface_hub" -and (Get-C3) -eq $script:before)
        Install-C3 @("-NonInteractive") @() $hub "" (New-ProxyEnv "user:p%40ss")
        Check "it comes through a proxy" ((Test-Whole) -and (Get-Proxied) -match "model\.safetensors 200 basic" -and (Get-C3) -eq $script:after)
    }
    Set-Pack120; New-Certs
    With-Proxy "none" -Inspect "$($script:certs)\site.pem" {
        $e = New-ProxyEnv; $e.SSL_CERT_FILE = ""
        Install-C3 @("-NonInteractive") @() $hub.Replace("http:", "https:") "" $e
        Check "a certificate that Windows does not trust: the same" ((Test-Whole) -and $text -match "certificate" -and $text -notmatch "trying huggingface_hub" -and (Get-C3) -eq $script:before)
    }
}
Scenario "helper-cut-off" {
    foreach ($at in 1..5) {
        Set-Pack120
        Install-C3 @("-NonInteractive") @() "" "kill:$at"
        $size = (Get-Item -LiteralPath (& $script:c3Dest)).Length
        Check "ended at point ${at}: the installation is there and the pack loads" ($code -ne 0 -and $text -notmatch "Emerald is installed" -and (Get-Aliases) -eq $alias["cascade3"] -and (Test-Link "Start Emerald") -and (Test-Path -LiteralPath (Join-Path (& $script:hDir) "undo")) -and (Test-Loads))
        if ($at -eq 3) {
            Check "  its new part is there, and not yet in its header" ($size -eq (Get-Item -LiteralPath (Join-Path $script:hp "after.basalt")).Length -and (Get-C3) -notin $script:before, $script:after)
            Install-C3 @("-SkipModel", "-NonInteractive")
            Check "  a run with -SkipModel leaves that to the next one" ($code -eq 0 -and (Test-Path -LiteralPath (Join-Path (& $script:hDir) "undo")))
            Install-C3 @("-NonInteractive", "-NoHelper")
            Check "  the next run without the helper puts the pack back as it was" ((Test-Whole) -and (Get-C3) -eq $script:before -and -not (Test-Path -LiteralPath (Join-Path (& $script:hDir) "undo")))
        }
        Remove-Item -LiteralPath $script:reqLog -Force -ErrorAction SilentlyContinue
        Install-C3
        Check "  the next run finishes it$(if ($at -ne 3) { ', without a new download' })" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Test-Tidy) -and ($at -eq 3 -or (Get-Requests) -eq ""))      # (-NoHelper had deleted the download)
    }
    Set-Pack120 -Shared
    Install-C3 @("-NonInteractive") @() "" "kill:4"
    Check "ended while it wrote into the copy: the shared pack is untouched" ((Test-Source) -and (Get-C3) -eq $script:before -and (Get-Links (& $script:c3Dest)) -eq 2)
    Install-C3
    Check "  and the next run makes a new copy" ((Test-Whole) -and (Test-Source) -and (Get-C3) -eq $script:after -and (Test-Tidy))
}
Scenario "helper-first-run-cut-off" {
    Set-HelperHub
    Install-C3 @("-Models", "cascade3", "-Source", (Join-Path $script:hp "source"), "-NonInteractive") @() "" "kill:3"
    $asked = Test-Path -LiteralPath (Join-Path $root ".emerald\begun.json")
    Check "a first installation that is ended there has everything else, and nothing to go on with but this" ((Get-Aliases) -eq $alias["cascade3"] -and (Test-Link "Start Emerald") -and -not $asked -and (Test-Loads))
    Remove-Item -LiteralPath (& $cfgFile) -Force
    Install-C3
    Check "a pack that was cut off is still known when the configuration is gone" ((Test-Whole) -and (Get-C3) -eq $script:after)
}
Scenario "helper-conversion-fails" {
    Set-Pack120
    foreach ($c in @("fail converter\ exit\ code", "full converter\ exit\ code", "wrong not\ the\ expected\ one")) {
        $how, $why = $c -split " ", 2
        Install-C3 @("-NonInteractive") @() "" $how
        Check "${how}: the pack is as it was, the installation is whole, and it is said" ((Test-Whole) -and (Test-Said ($why -replace '\\ ', ' ')) -and (Get-C3) -eq $script:before -and -not (Test-Path -LiteralPath (Join-Path (& $script:hDir) "undo")))
    }
    Check "the download is kept" (Test-Path -LiteralPath (Join-Path (& $script:hDir) "model.safetensors"))
    Install-C3
    Check "the next run adds it" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Test-Tidy))
}
Scenario "helper-in-use" {
    Set-Pack120
    $f = [IO.File]::Open((& $script:c3Dest), "Open", "Read", "Read")      # as a running Emerald has it
    try { Install-C3 } finally { $f.Close() }
    Check "a pack that is in use is left alone, and it says to stop Emerald" ((Test-Whole) -and (Test-Said "Stop Emerald first") -and (Get-C3) -eq $script:before -and (Get-Requests) -eq "")
}
Scenario "helper-left-out" {
    Set-HelperHub
    Install-C3 @("-Models", "cascade3", "-Source", (Join-Path $script:hp "source"), "-NoHelper", "-NonInteractive")
    Check "-NoHelper leaves it out" ((Test-Whole) -and (Get-C3) -eq $script:before -and (Get-Requests) -eq "" -and $text -match "without its helper model \(-NoHelper\)" -and $text -notmatch "Step 8|works with a helper")
    Install-C3
    Check "a later run without it adds it" ((Test-Whole) -and (Get-C3) -eq $script:after)
    Set-Pack120; New-Item -ItemType Directory -Force (& $script:hDir) | Out-Null; [IO.File]::WriteAllText((Join-Path (& $script:hDir) "model.safetensors.part"), "begun")
    Install-C3 @("-NoHelper", "-NonInteractive")
    Check "-NoHelper deletes what an earlier run downloaded of it" ((Test-Whole) -and (Get-C3) -eq $script:before -and (Test-Tidy))
    Install-C3
    Install-C3 @("-NoHelper", "-NonInteractive")
    Check "-NoHelper does not take it out again, and says how to turn it off" ((Test-Whole) -and (Get-C3) -eq $script:after -and $text -match "`"spec`": 0")
    Reset-Tree; Set-HelperHub
    Install-C3 @("-Source", (Join-Path $script:hp "source")) @("5", "n", "n")
    Check "the simple path asks no question about it" ($code -eq 0 -and $text -notmatch "A helper model proposes" -and (Get-C3) -eq $script:after)
    Reset-Tree; Set-HelperHub
    Install-C3 @("-Source", (Join-Path $script:hp "source")) @("5", "n", "y", "n", "", "")
    Check "the advanced questions do, and n leaves it out" ($code -eq 0 -and $text -match "A helper model proposes Nemotron-Labs-Cascade-3-30B-A3B's next words" -and (Get-C3) -eq $script:before)
}
Scenario "helper-good-packs" {
    Set-HelperHub
    $with = Join-Path $script:hp "source-with"
    Install-C3 @("-Models", "cascade3", "-Source", $with, "-Link", "-NonInteractive")
    Check "a pack from -Source that has the helper is right as it is" ((Test-Whole) -and (Get-C3) -eq $script:after -and (Get-Links (& $script:c3Dest)) -eq 2 -and (Get-Requests) -eq "" -and $text -match "works with a helper model")
    Install-C3 @("-Verify", "-NonInteractive")
    Check "-Verify finds it right" ((Test-Whole) -and (Get-C3) -eq $script:after -and $text -match "verified: the SHA-256 is the pinned one")
    Install-C3 @() @("", "", "")
    Check "the menu shows it as installed" ($code -eq 0 -and $text -match "\[5\][^\n]*\[installed\]")
    Remove-Item -LiteralPath (& $cfgFile), (Join-Path $root ".emerald\models.verified.json"), (Join-Path $root ".emerald\basalt_config.generated.json") -Force
    Install-C3
    Check "without a record of it, it is checked and counts" ((Test-Whole) -and $text -match "hashing" -and (Get-Links (& $script:c3Dest)) -eq 2)
    Reset-Tree; New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null
    New-Pack (& $script:c3Dest) "other content" ([int](Get-Item -LiteralPath (Join-Path $script:hp "after.basalt")).Length)
    Install-C3 @("-Models", "cascade3", "-NonInteractive")
    Check "another file of that size is refused" ($code -eq 1 -and -not (Test-Pack "cascade3") -and @(Get-ChildItem -LiteralPath (Join-Path $root "models") -Filter "*.bad-*").Count -eq 1)
}
Scenario "helper-behind-a-link" {
    Set-HelperHub
    $store = Join-Path $Work "c3 packs"; New-Item -ItemType Directory -Force $store | Out-Null
    Copy-Item -LiteralPath (Join-Path $script:hp "before.basalt") -Destination (Join-Path $store $script:c3Name) -Force
    $at = Join-Path $root "models"; & cmd.exe /c "mklink /J `"$at`" `"$store`"" | Out-Null
    try {
        Install-C3
        Check "models\ is a link to another folder: the pack there is left alone, and it is said" ((Test-Whole) -and (Get-C3) -eq $script:before -and $text -match "models\\ is a link to another folder[^\n]*-Models cascade3" -and (Get-Requests) -eq "")
        Install-C3 @("-Models", "cascade3", "-NonInteractive")
        Check "picked by name it gets the helper" ((Test-Whole) -and (Get-C3) -eq $script:after)
    } finally { [IO.Directory]::Delete($at) }
}
Scenario "helper-uninstall" {
    $un = Join-Path $root "installer\uninstall.ps1"; $e = @{ EMERALD_TEST_HELPER = (Join-Path $script:hp "catalog.ps1") }
    $keep = Join-Path $Work "venv-aside"; $venv = Join-Path $root ".venv"
    Set-Pack120 -Shared
    Install-C3 @("-NonInteractive") @() "" "kill:4"
    # the stub runs from .venv, so the uninstaller cannot remove all of it; the next scenarios need it whole
    & robocopy.exe $venv $keep /E /NFL /NDL /NJH /NJS /NP | Out-Null
    try {
        Invoke-Script $un @("-Yes", "-DryRun", "-StartMenuName", $StartMenuName) @() $e
        Check "without -RemoveModel nothing in models\ goes" ($code -eq 0 -and $text -notmatch "delete [^\n]*\\models\\")
        Invoke-Script $un @("-RemoveModel", "-StartMenuName", $StartMenuName) @() $e
        Check "-RemoveModel removes the pack and all that a run left that was cut off" ($code -eq 0 -and @(Get-ChildItem -LiteralPath (Join-Path $root "models") -Force).Count -eq 0)
        Check "the other folder's pack is still there" (Test-Source)
    } finally { & robocopy.exe $keep $venv /E /NFL /NDL /NJH /NJS /NP | Out-Null; $global:LASTEXITCODE = 0 }
}
Scenario "helper-listed" {
    $t = [IO.File]::ReadAllText((Join-Path $root "installer\INSTALL.txt"))
    Check "INSTALL.txt lists -NoHelper and names the helper model" ($t -match "(?m)^\s+-NoHelper\s" -and $t -match "leventct's Nemotron-Labs-Cascade-3-30B-A3B-DFlash2")
}
