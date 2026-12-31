# scenarios-w140.ps1 - scenarios of what came with 1.4.0. Dot-sourced by run-scenarios.ps1.

# ---- the advanced settings name as the default what Enter leaves, also where basalt_config.json was changed by hand
# A redirected Read-Host shows no prompt, so three unclear answers to every question make the installer say each default.
$unclear = @("zz") * 24
# The defaults taken, in the order of the questions.
function Get-Taken { return ([regex]::Matches($text, 'Taking the default: ([^\r\n]+)') | ForEach-Object { $_.Groups[1].Value.Trim() }) -join " | " }
# Qwen4 picked again at the list (so it is the one asked about), no DeskDive, the home model, "yes" to the advanced settings.
function Install-Advanced([string]$HomeAnswer = "") { Install @("-Source", $packs, "-Link") (@("1", "n", $HomeAnswer, "y") + $unclear) }
# context | image input of Qwen4 | cache on disk | idle time, with "video input" (no) between the middle two where it is asked
function Test-Taken([string]$Context, [string]$Vision, [string]$Idle) {
    $t = Get-Taken
    $ok = $t -match ("^" + [regex]::Escape($Context) + " \| $Vision( \| no)? \| [0-9.]+ GiB \| " + [regex]::Escape($Idle) + "$")
    if (-not $ok) { Write-Host "      taken: $t" }
    return $ok
}
Scenario "w140-advanced-defaults" {
    Install (@("-Models", "qwen4,muse") + $link)
    Install-Advanced
    Check "the installer's own file: its values are named" ($code -eq 0 -and (Test-Taken "262k" "yes" "30"))
    Remove-IdleSetting      # no record of a time, as before that setting
    Edit-Cfg { param($c) $c.models[0] | Add-Member -NotePropertyName "idle-unload" -NotePropertyValue 7200 -Force; $c.models[0].'max-context' = 1048576; $c.models[0].vision = "off" }
    Install-Advanced
    Check "values written by hand are named: 1m, no image input, 120 minutes" ($code -eq 0 -and (Test-Taken "1m" "no" "120"))
    Check "and Enter leaves them" ((Get-Entry "qwen4").'idle-unload' -eq 7200 -and (Get-Entry "qwen4").'max-context' -eq 1048576 -and (Get-Entry "qwen4").vision -eq "off" -and (Test-ServerReads))
    Edit-Cfg { param($c) $c.models[0].'idle-unload' = 90; $c.models[0].'max-context' = 524288 }
    Install-Advanced
    Check "a context that is neither of the two, and a time under two minutes" ($code -eq 0 -and (Test-Taken "524288" "no" "1.5") -and (Get-Entry "qwen4").'idle-unload' -eq 90 -and (Get-Entry "qwen4").'max-context' -eq 524288)
    Edit-Cfg { param($c) $c.models[0].PSObject.Properties.Remove("idle-unload"); $c.engine | Add-Member -NotePropertyName "idle-unload" -NotePropertyValue 900 -Force }
    Install-Advanced
    Check "a time under engine is named" ($code -eq 0 -and (Test-Taken "524288" "no" "15") -and $null -eq (Get-Entry "qwen4").'idle-unload')
    Edit-Cfg { param($c) $c.engine.PSObject.Properties.Remove("idle-unload"); $c.models[0] | Add-Member -NotePropertyName "idle-unload" -NotePropertyValue 7200 -Force }
    Install-Advanced "muse"      # the new home model gets this run's time, so that is what is named: not its 60 s as a guest
    Check "with another home model: the time it gets" ($code -eq 0 -and (Test-Taken "524288" "no" "0") -and $null -eq (Get-Entry "muse").'idle-unload')
}
Scenario "w140-advanced-time-taken-out" {
    Install (@("-Models", "qwen4,muse") + $link)
    Edit-Cfg { param($c) $c.models[0].PSObject.Properties.Remove("idle-unload") }      # the record still says 30
    Install-Advanced
    Check "a time taken out by hand is named as never, and stays out" ($code -eq 0 -and (Test-Taken "262k" "yes" "0") -and $null -eq (Get-Entry "qwen4").'idle-unload')
}

Scenario "w140-advanced-gpu-number" {
    Install (@("-Models", "qwen4") + $link)
    Edit-Cfg { param($c) $c.models[0].vision = 0 }
    Install @("-Source", $packs, "-Link") (@("1", "n", "y") + $unclear)
    Check "image input on a GPU given by its number, 0, is on" ($code -eq 0 -and (Test-Taken "262k" "yes" "30") -and (Get-Entry "qwen4").vision -eq 0 -and (Test-ServerReads))
}
Scenario "w140-advanced-two-seconds" {
    Install (@("-Models", "qwen4") + $link)
    Edit-Cfg { param($c) $c.models[0].'idle-unload' = 2 }
    Install @("-Source", $packs, "-Link") (@("1", "n", "y") + $unclear)
    Check "an idle time of two seconds is not named 0, which means never" ($code -eq 0 -and (Test-Taken "262k" "yes" "0.1") -and (Get-Entry "qwen4").'idle-unload' -eq 2)
    Check "nor on the last screen" ($text -match "After 0\.1 minutes without a request")
}

# ---- image input turned off by hand: the record still says on, the file counts for video too
Scenario "w140-video-image-input-off" {
    Reset-Video
    Install (@("-Models", "qwen4") + $link)
    Edit-Cfg { param($c) $c.models[0].vision = "off" }
    Install @("-Source", $packs, "-Link") (@("1", "n", "y") + $unclear)
    Check "left off, video is not offered for it" ($code -eq 0 -and (Test-Taken "262k" "no" "30") -and $text -notmatch "Video input needs FFmpeg" -and (Get-Entry "qwen4").vision -eq "off" -and (Get-VideoRequests) -eq 0)
    Install @("-Source", $packs, "-Link") (@("1", "n", "y", "", "y", "y") + $unclear)
    Check "switched on again, video is offered and works" ($code -eq 0 -and $text -match "Video input needs FFmpeg" -and (Get-Entry "qwen4").vision -eq "dynamic" -and ((Get-FFmpegFiles) -join ",") -eq $script:allSix)
    Remove-FFmpegFiles; Edit-Cfg { param($c) $c.models[0].vision = "off" }
    Install @("-SkipModel", "-WithVideo", "-NonInteractive")
    Check "-WithVideo switches image input on, and says so" ($code -eq 0 -and $text -match "video needs image input, so it is on now for Qwen4" -and (Get-Entry "qwen4").vision -eq "dynamic" -and ((Get-FFmpegFiles) -join ",") -eq $script:allSix)
    Remove-FFmpegFiles
}

# ---- the runtime alone first, then models\ made a link to a folder nobody has made: the folder is made, as before
Scenario "w140-link-after-runtime-alone" {
    $to = Join-Path $Work "Emerald models later"; $m = Join-Path $script:root "models"
    foreach ($d in $to, $m) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
    Copy-Shipped; Edit-Cfg { param($c) $c.server.port = 8123 }      # the preset with a port of one's own
    Install @("-SkipModel", "-NonInteractive")
    Check "the runtime alone installs" ($code -eq 0)
    & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
    try {
        Install (@("-Models", "muse", "-NoDeskDive") + $link)
        if ($code -ne 0) { Write-Host "      step 1: $(Get-Step 1)" }
        Check "the folder is made and the model goes into it" ($code -eq 0 -and (Get-Step 1) -match "made the folder [^\n]*Emerald models later" -and (Test-Path -LiteralPath (Join-Path $to $names["muse"])))
        Check "the port stays" ((Get-Cfg).server.port -eq 8123)
    } finally { & cmd.exe /c "rmdir `"$m`"" }
}
# The same record, but packs and entries put there by hand: they were in that folder, so it is away and not new.
Scenario "w140-link-own-models-by-hand" {
    $to = Join-Path $Work "Own packs"; $away = "$to away"; $m = Join-Path $script:root "models"
    foreach ($d in $to, $away, $m) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force } }
    New-Item -ItemType Directory -Force $to | Out-Null
    Install @("-SkipModel", "-NonInteractive")
    & cmd.exe /c "mklink /J `"$m`" `"$to`"" | Out-Null
    try {
        foreach ($k in "qwen4", "muse") { Copy-Item -LiteralPath (Join-Path $packs $names[$k]) -Destination $to; Copy-ToHub $k }
        $own = [ordered]@{ model = "models/$($names['qwen4'])"; alias = "mine"; temperature = 0.3 }; $second = [ordered]@{ model = "models/$($names['muse'])"; alias = "mine too" }
        Rename-Item -LiteralPath $to -NewName (Split-Path -Leaf $away)
        foreach ($case in @(@("one entry", @($own)), @("two entries", @($own, $second)), @("the least one can write", @([ordered]@{ model = $own.model })))) {
            [IO.File]::WriteAllText((& $cfgFile), ([ordered]@{ version = 2; models = $case[1]; engine = [ordered]@{}; server = [ordered]@{ port = 8123 } } | ConvertTo-Json -Depth 8))
            $cfg = [IO.File]::ReadAllText((& $cfgFile))
            foreach ($run in (@("-Models", "muse", "-NoDeskDive") + $link), @("-NonInteractive")) {
                Install $run
                Check "$($case[0]) by hand, $($run[0]): it stops, the file stays, nothing is made or fetched" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to [^\n]*which is not there now" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg -and -not [IO.Directory]::Exists($to) -and (Get-Requests) -eq "")
            }
        }
        Copy-Shipped; Edit-Cfg { param($c) $c.server.port = 8123; $c.models[0].PSObject.Properties.Remove("idle-unload") }
        Install (@("-Models", "muse", "-NoDeskDive", "-DryRun") + $link)
        Check "the preset of 1.2.0 with a port of one's own names nobody's packs: the folder would be made" ($code -eq 0 -and (Get-Step 1) -match "would: make the folder [^\n]*Own packs")
        Edit-Cfg { param($c) $c.models = @($c.models) + [pscustomobject]@{ model = (Join-Path $away $names["muse"]); alias = "elsewhere" } }
        Install (@("-Models", "muse", "-NoDeskDive", "-DryRun") + $link)
        Check "nor does an entry for a pack in another folder" ($code -eq 0 -and (Get-Step 1) -match "would: make the folder [^\n]*Own packs")
        # the folder behind the link, named by its real path beside the preset's own Qwen4: somebody's packs were there, so it is away
        Edit-Cfg { param($c) $c.models[1].model = (Join-Path $to $names["muse"]) }
        $cfg = [IO.File]::ReadAllText((& $cfgFile))
        foreach ($run in (@("-Models", "cascade3", "-NoDeskDive") + $link), @("-NonInteractive")) {
            Install $run
            Check "an entry with the folder's real path, $($run[0]): it stops, the file stays, nothing is made or fetched" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\] models\\ is a link to [^\n]*which is not there now" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $cfg -and -not [IO.Directory]::Exists($to) -and (Get-Requests) -eq "")
        }
    } finally { & cmd.exe /c "rmdir `"$m`""; if (Test-Path -LiteralPath $away) { Remove-Item -LiteralPath $away -Recurse -Force } }
}

# ---- the counts of a single model (serve\totals.py) get its name, so that the server takes them along when more models come
Scenario "w140-totals-name" {
    $f = Join-Path $root "basalt_config.totals.json"; $read = { [IO.File]::ReadAllText($f) }
    try {
        Install (@("-Models", "qwen4", "-NoDeskDive") + $link)
        $alias = (Get-Cfg).models[0].alias
        [IO.File]::WriteAllText($f, "{`"requests`": 812, `"day`": `"2026-12-28`"}")
        Install (@("-Models", "qwen4,muse", "-NoDeskDive", "-DryRun") + $link)
        Check "a dry run writes nothing into it" ($code -eq 0 -and (& $read) -ceq "{`"requests`": 812, `"day`": `"2026-12-28`"}")
        Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link)
        $now = (& $read) | ConvertFrom-Json
        Check "one model becomes two: the file names the one it was counted for, and the counts stay" ($code -eq 0 -and $alias -and $now.model -ceq $alias -and $now.requests -eq 812 -and $now.day -eq "2026-12-28" -and (Get-Cfg).models.Count -eq 2)
        # the model file's name as well: with it the server knows the counts of an only model that gets another name before it has answered
        Check "and it names the model file" ($now.pack -and $now.pack -ceq ((Get-Cfg).models[0].model -split '[\\/]')[-1])
        # an entry without "alias": this run gives it one, and the counts get that name
        Install @("-RemoveModel", "muse", "-NonInteractive")
        Edit-Cfg { param($c) $c.models[0].PSObject.Properties.Remove("alias") }
        [IO.File]::WriteAllText($f, "{`"requests`": 300}")
        Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link)
        $now = (& $read) | ConvertFrom-Json
        Check "nor is a name needed for it: the one this run gives the entry is taken" ($code -eq 0 -and $now.model -ceq (Get-Cfg).models[0].alias -and $now.model -ceq $alias -and $now.requests -eq 300)
        # replacing an alias-less single model with another model still stamps the replaced model's catalog alias
        Install @("-RemoveModel", "muse", "-NonInteractive")
        Edit-Cfg { param($c) $c.models[0].PSObject.Properties.Remove("alias") }
        [IO.File]::WriteAllText($f, "{`"requests`": 410}")
        Install (@("-RemoveModel", "qwen4", "-Models", "muse", "-NoDeskDive") + $link)
        $now = (& $read) | ConvertFrom-Json
        Check "replacing an alias-less model stamps the old model's name onto its totals" ($code -eq 0 -and $now.model -ceq $alias -and $now.requests -eq 410)
        Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link)
        [IO.File]::WriteAllText($f, "{`"requests`": 5}")
        Install @("-RemoveModel", "muse", "-NonInteractive")
        Check "two models before: nobody knows whose counts these are, the file stays" ($code -eq 0 -and (& $read) -ceq "{`"requests`": 5}")
        foreach ($odd in "", "{", "{`"requests`": 7, `"model`": `"mine`"}") {
            [IO.File]::WriteAllText($f, $odd)
            Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link); $same = (& $read) -ceq $odd
            Install @("-RemoveModel", "muse", "-NonInteractive")
            Check "'$odd' stays as it is, and the installation goes on" ($same -and $code -eq 0)
        }
        Check "nothing is left beside it" (@(Get-ChildItem -LiteralPath $root -File -Filter "basalt_config.totals*").Count -eq 1)
    } finally { Get-ChildItem -LiteralPath $root -File -Filter "basalt_config.totals*" | Remove-Item -Force }
}
# A name that could not be written: the counts are there all the same, and the warning says what follows. The file is write-protected,
# and so is its copy from an old folder.
Scenario "w140-totals-name-fails" {
    $one = "basalt_config.totals.json"; $f = Join-Path $root $one; $counts = "{`"requests`": 812}"; $follows = "the counts start at zero when a second model comes"
    $clear = { Get-ChildItem -LiteralPath $root -File -Filter "basalt_config.totals*" | Remove-Item -Force }
    try {
        Install (@("-Models", "qwen4", "-NoDeskDive") + $link)
        [IO.File]::WriteAllText($f, $counts); [IO.File]::SetAttributes($f, "ReadOnly")
        Install (@("-Models", "qwen4,muse", "-NoDeskDive") + $link)
        Check "in this folder: a warning with what follows, and the installation goes on" ($code -eq 0 -and $text -match "\[WARN\] [^\n]*$([regex]::Escape($one)) could not be updated with its model name[^\n]*$follows" -and [IO.File]::ReadAllText($f) -ceq $counts)
        & $clear; Reset-Tree
        Install (@("-Models", "qwen4", "-NoDeskDive") + $link); Save-AsOld
        $was = Join-Path $oldDir $one; [IO.File]::WriteAllText($was, $counts); [IO.File]::SetAttributes($was, "ReadOnly")
        try { Install ((& $takeOld) + "-NonInteractive") } finally { [IO.File]::SetAttributes($was, "Normal"); Remove-Item -LiteralPath $was -Force }
        Check "from an old folder: the warning, and the line that the counts came along" ($code -eq 0 -and $text -match "\[WARN\] [^\n]*could not be updated with its model name[^\n]*$follows" -and [regex]::Matches($text, "(?m)^\[ok  \] [^\n]*counts and prices[^\n]*come from [^\n]*Emerald before").Count -eq 1 -and [IO.File]::ReadAllText($f) -ceq $counts)
        Check "nothing is left beside it" (@(Get-ChildItem -LiteralPath $root -File -Filter "basalt_config.totals*").Count -eq 1)
    } finally { & $clear }
}

# ---- "vision": 0 is GPU number 0, on as "dynamic" is. Values that mean off are switched on for DeskDive, which needs to see the screen.
Scenario "w140-vision-gpu-number" {
    Install (@("-Models", "qwen4", "-DeskDive") + $link)
    Check "with DeskDive image input is on" ($code -eq 0 -and (Get-Entry "qwen4").vision -ceq "dynamic")
    foreach ($v in 0, 1, "0") {
        Edit-Cfg { param($c) $c.models[0].vision = $v }
        Install @("-SkipModel", "-NonInteractive")
        $now = (Get-Entry "qwen4").vision
        Check "$($v.GetType().Name) ${v}: the GPU's number stands in the written file" ($code -eq 0 -and $null -ne $now -and $now.GetType() -eq $v.GetType() -and "$now" -ceq "$v" -and (Test-ServerReads))
    }
    foreach ($v in "", "off", $false, $true, $null) {
        Edit-Cfg { param($c) if ($null -eq $v) { $c.models[0].PSObject.Properties.Remove("vision") } else { $c.models[0].vision = $v } }
        Install @("-SkipModel", "-NonInteractive")
        Check "$(if ($null -eq $v) { 'no value' } else { "$($v.GetType().Name) '$v'" }): switched on for DeskDive" ($code -eq 0 -and "dynamic" -ceq (Get-Entry "qwen4").vision)      # this way round: $true -ceq "dynamic" is true
    }
    # vision set under "engine" stays respected by DeskDive instead of being overwritten with "dynamic"
    Edit-Cfg { param($c) $c.models[0].PSObject.Properties.Remove("vision"); $c.engine | Add-Member -NotePropertyName vision -NotePropertyValue 0 -Force }
    Install @("-SkipModel", "-NonInteractive")
    $cfgNow = Get-Cfg
    Check "engine.vision=0 stays intact with DeskDive" ($code -eq 0 -and $null -eq (Get-Entry "qwen4").vision -and "$($cfgNow.engine.vision)" -ceq "0" -and (Test-ServerReads))
}

# ---- PDFium's file is gone from .venv, as after a virus scanner. uv goes by its record of the package, so a plain `uv sync` changes nothing.
# A stand-in for uv writes down what it is asked for, puts the file back when $PutsBack is among it, and fails when $Needs is not. $Does: a
# command it runs each time.
function New-PdfiumUv([string]$PutsBack, [string]$Needs = "sync", [string]$Does = "rem") {
    $d = New-FakeUv "pdfium" "0.13.8 $($script:arm)"
    [IO.File]::WriteAllText("$d\uv.cmd", (@("@echo off", "if `"%~1`"==`"--version`" (echo uv 0.13.8 $($script:arm)& exit /b 0)", "echo %*>>`"$d\asked.txt`"", $Does,
        "echo %*| findstr /c:`"$Needs`" >nul || (echo error: asked for %*& exit /b 2)", "echo %*| findstr /c:`"$PutsBack`" >nul && copy /y `"$d\kept.dll`" `"$($script:pdfium)`" >nul", "exit /b 0") -join "`r`n") + "`r`n")
    return $d
}
function Install-WithoutPdfium([string]$PutsBack, [string]$Needs = "sync", [string[]]$More = @()) {
    $d = New-PdfiumUv $PutsBack $Needs; [IO.File]::WriteAllText("$d\asked.txt", "")
    if (Test-Path -LiteralPath $script:pdfium) { Remove-Item -LiteralPath $script:pdfium }
    Install (@("-SkipModel", "-NonInteractive") + $More) @() @{ PATH = "$d;$env:PATH" }
    $script:asked = @([IO.File]::ReadAllLines("$d\asked.txt") | Where-Object { $_ -match "^sync" })
    $script:ready = $text -match "Python environment ready|already done: \.venv matches"
}
Scenario "w140-pdfium" {
    $script:pdfium = Join-Path $root ".venv\Lib\site-packages\pypdfium2_raw\pdfium.dll"
    $kept = Join-Path (New-FakeUv "pdfium" "") "kept.dll"; Copy-Item -LiteralPath $script:pdfium -Destination $kept
    $stampFile = Join-Path $root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile); $warned = "\[WARN\] PDFium [^\n]*could not be put back\. Emerald runs without it"
    $again = "--python `"?$([regex]::Escape((Join-Path $root ".venv\Scripts\python.exe")))`"? --locked --group installer --reinstall-package pypdfium2"
    $numpy = Join-Path $root ".venv\Lib\site-packages\numpy"; $raw = Split-Path -Parent $script:pdfium; $init = Join-Path $raw "__init__.py"
    try {
        Install-WithoutPdfium "--offline"
        Check "uv's cache has the file: it is put back from there, without a download, into the environment as it is" ($code -eq 0 -and $script:ready -and $text -notmatch $warned -and (Test-Path -LiteralPath $script:pdfium) -and $script:asked.Count -eq 1 -and $script:asked[0] -match "$again --offline")
        Install @("-SkipModel", "-NonInteractive") @() @{ PATH = "$(New-PdfiumUv 'never');$env:PATH" }
        Check "the next run asks uv for nothing" ($code -eq 0 -and $text -match "already done: \.venv matches" -and @([IO.File]::ReadAllLines((Join-Path $Work "uv-fake-pdfium\asked.txt"))).Count -eq 1)
        # another program holds the DLL while uv takes the package out: the folder stays, with the DLL and without the rest
        Rename-Item -LiteralPath $init "init-gone"
        Install @("-SkipModel", "-NonInteractive") @() @{ PATH = "$(New-PdfiumUv 'never');$env:PATH" }
        Check "a package that uv could only half remove does not pass for a whole one" ($code -eq 0 -and $text -match $warned)
        Rename-Item -LiteralPath "$raw\init-gone" "__init__.py"
        Install-WithoutPdfium "--no-cache"
        Check "it is gone there too: the package is downloaded again" ($code -eq 0 -and $script:ready -and $text -notmatch $warned -and (Test-Path -LiteralPath $script:pdfium) -and $script:asked.Count -eq 2 -and $script:asked[1] -match "$again --no-cache")
        Install-WithoutPdfium "never" "--offline"
        Check "without a network: a warning, the run goes on, and nothing says that the environment is ready" ($code -eq 0 -and -not $script:ready -and $text -match $warned -and $text -match "(?m)^Step 6")
        $d = New-PdfiumUv "never" "sync" "if exist `"$numpy`" ren `"$numpy`" numpy-gone"
        Install @("-SkipModel", "-NonInteractive") @() @{ PATH = "$d;$env:PATH" }
        Check "uv left the environment broken: the run stops, and does not say that Emerald runs without it" ($code -eq 1 -and $text -match "\[FAIL\] The Python environment \(\.venv\) does not work any more\." -and $text -notmatch "Emerald runs without it|Python environment ready")
        if (Test-Path -LiteralPath "$numpy-gone") { Rename-Item -LiteralPath "$numpy-gone" "numpy" }
        Install-WithoutPdfium "never" "sync" @("-DryRun")
        Check "a dry run says what it would do" ($code -eq 0 -and -not $script:ready -and $text -match "would: put PDFium" -and $script:asked.Count -eq 0)
        [IO.File]::WriteAllText($stampFile, "of another version")
        Install-WithoutPdfium "never" "--no-install-package pypdfium2"
        Check "an update without a network, where only this package is new, goes on as well" ($code -eq 0 -and -not $script:ready -and $text -match $warned -and [IO.File]::ReadAllText($stampFile) -ceq $stamp)
        [IO.File]::WriteAllText($stampFile, "of another version")
        Install-WithoutPdfium "never" "nothing"
        Check "nothing can be installed: the run stops, with uv's reason and not that of the try without a network" ($code -eq 1 -and $text -match "error: asked for sync" -and $text -notmatch "error: [^\n]*--offline" -and $script:asked[-1] -match "--offline --no-install-package pypdfium2")
    } finally { if (Test-Path -LiteralPath "$numpy-gone") { Rename-Item -LiteralPath "$numpy-gone" "numpy" }; if (Test-Path -LiteralPath "$raw\init-gone") { Rename-Item -LiteralPath "$raw\init-gone" "__init__.py" }; if (-not (Test-Path -LiteralPath $script:pdfium)) { Copy-Item -LiteralPath $kept -Destination $script:pdfium }; [IO.File]::WriteAllText($stampFile, $stamp) }
}
