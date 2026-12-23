# scenarios-resume.ps1 - scenarios about a run that was cut off and the one after it. Dot-sourced by run-scenarios.ps1, whose
# functions they use. The packs come from the stub, which ends Muse's download after 3 MB and then refuses it.

$script:begunFile = { Join-Path $script:root ".emerald\begun.json" }
function Set-Hub([switch]$Whole) {      # what the stub has; -Whole: the download goes through now
    foreach ($k in "qwen4", "muse") { Copy-Item -LiteralPath (Join-Path $packs $names[$k]) -Destination $serveDir -Force }
    $f = Join-Path $serveDir ($names["muse"] + ".faults")
    if ($Whole) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } } else { [IO.File]::WriteAllText($f, "cut:3000000`n403`n403`n") }
}
function Test-Cut { return ($code -eq 1 -and $text -match "What arrived is kept; run the installer again to go on" -and (Test-Pack "muse" ".part") -and (Test-Path -LiteralPath (& $begunFile))) }

Scenario "resume-with-enter" {
    Set-Hub
    # models, DeskDive, home model, advanced settings: context, image input for Muse, video, cache size, idle time
    Install @() @("1,3", "y", "3", "y", "1m", "y", "n", "24", "45")
    Check "the download is cut off, and the choices are kept" (Test-Cut)
    Set-Hub -Whole
    Install @() @("")
    Check "the next run says what the last one was setting up" ($text -match "did not finish" -and $text -match "models: Qwen4-35B-A3B \(downloaded\), Muse-Glimmer-1\.5-30B \([^)]*are here\)" -and $text -match "DeskDive: on" -and $text -match "context: 1m" -and $text -match "24 GiB per model" -and $text -match "45 minutes" -and $text -match "home model: Muse")
    Check "Enter goes on with the download and asks nothing else" ($code -eq 0 -and $text -match "resuming at" -and $text -notmatch "Select which tested models|Advanced settings")
    $c = Get-Cfg
    Check "both models are served, with Muse as the home model" (@($c.models).Count -eq 2 -and $c.server.'home-model' -eq $alias["muse"])
    Check "the context, the image input, the cache and the idle time are the chosen ones" ((Get-Entry "qwen4").'max-context' -eq 1048576 -and (Get-Entry "muse").'max-context' -eq 1048576 -and (Get-Entry "muse").vision -eq "dynamic" -and $c.engine.'conversation-cache-disk-mib' -eq 24576 -and (Get-Entry "muse").'idle-unload' -eq 2700)
    Check "DeskDive is set up" (Get-Toml)
    Check "a finished run leaves nothing to go on with" (-not (Test-Path -LiteralPath (& $begunFile)))
    $before = [IO.File]::ReadAllText((& $cfgFile))
    Install @() @("", "", "")
    Check "and the run after it asks its usual questions and changes nothing" ($code -eq 0 -and $text -match "Select which tested models" -and $text -notmatch "did not finish" -and [IO.File]::ReadAllText((& $cfgFile)) -eq $before)
}
Scenario "resume-changed-mind" {
    Set-Hub
    Install @() @("3", "n", "")
    Check "the download is cut off" (Test-Cut)
    Set-Hub -Whole
    Install @() @("n", "", "n", "")
    Check "'n' starts anew, with the usual default" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and -not (Test-Path -LiteralPath (& $begunFile)))
    Check "the list shows the begun download" ($text -match "\[3\][^\n]*\[download begun: [^\]]*are here\]")
    Install @() @("", "n", "", "")
    Check "later Enter at the list finishes the begun download" ($code -eq 0 -and $text -match "Enter goes on with the begun download: 3 Muse" -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and -not (Test-Pack "muse" ".part"))
}
Scenario "resume-after-1.2.0" {
    # 1.2.0 left the begun download and no record of the choices
    Set-Hub -Whole
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null
    $b = [IO.File]::ReadAllBytes((Join-Path $packs $names["muse"]))[0..2999999]
    [IO.File]::WriteAllBytes((Join-Path $root ("models\" + $names["muse"] + ".part")), [byte[]]$b)
    Install @() @("", "n", "")
    Check "Enter goes on with the model whose download was begun" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and $text -match "resuming at" -and -not (Test-Pack "qwen4"))
    [IO.File]::WriteAllText((& $begunFile), "{ cut off")
    Install @() @("", "", "")
    Check "a record that cannot be read is passed over" ($code -eq 0 -and $text -match "Select which tested models" -and -not (Test-Path -LiteralPath (& $begunFile)))
}
Scenario "resume-command-line" {
    Set-Hub
    Install @("-Models", "muse", "-Context", "1m", "-Port", "8123", "-IdleMinutes", "0", "-NonInteractive")
    Check "a run with options keeps them too" (Test-Cut)
    Install @("-NonInteractive", "-DryRun")
    Check "a dry run goes on with them and leaves them there" ($code -eq 0 -and $text -match "going on with it" -and $text -match "Muse-Glimmer" -and (Test-Path -LiteralPath (& $begunFile)))
    Install @("-SkipModel", "-DiskCacheGiB", "9", "-NonInteractive")
    Check "a run with choices of its own follows them, says that there is another, and leaves it there" ($code -eq 0 -and (Test-Path -LiteralPath (& $begunFile)) -and $text -match "did not finish\. This one follows its own options" -and $text -notmatch "going on with it")
    Set-Hub -Whole
    Install @("-NonInteractive")
    Check "without questions it goes on and says so" ($code -eq 0 -and $text -match "going on with it" -and (Get-Aliases) -eq $alias["muse"] -and (Get-Entry "muse").'max-context' -eq 1048576 -and (Get-Cfg).server.port -eq 8123)
    Check "the model stays loaded, as -IdleMinutes 0 said" (@((Get-Entry "muse").PSObject.Properties.Name) -notcontains "idle-unload")
}
Scenario "resume-after-step-1" {
    Set-Hub -Whole
    Install-On { param($f) $f.Driver = "610.12" } @() @("3", "n", "y", "", "n", "20", "")
    Check "a run that step 1 stops keeps the answers" ($code -eq 1 -and $text -match "Your answers are kept for the next run" -and (Get-Requests) -eq "" -and -not (Test-Path -LiteralPath (Join-Path $root "models")))
    Install @() @("")
    Check "with the driver put right, Enter goes on" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"] -and (Get-Cfg).engine.'conversation-cache-disk-mib' -eq 20480)
}
Scenario "resume-uninstall" {
    Set-Hub
    Install @("-Models", "muse", "-NonInteractive")
    Check "the download is cut off" (Test-Cut)
    $e = Join-Path $root ".emerald"; $stamp = [IO.File]::ReadAllText((Join-Path $e "venv.stamp")); $py = Join-Path $root ".venv"
    Invoke-Script (Join-Path $root "installer\uninstall.ps1") @("-StartMenuName", $StartMenuName, "-DryRun", "-RemoveModel")
    Check "the uninstaller finds the begun download and the record" ($code -eq 0 -and $text -match "would: delete [^\n]*\.part" -and $text -match "would: delete [^\n]*\.emerald")
}
Scenario "leftovers-are-named" {
    $d = Join-Path $root "models\.cascade3-bf16"; New-SparsePack (Join-Path $d "model-1.safetensors") 60000000000
    New-SparsePack (Join-Path $root ("models\" + $names["mistral5"] + ".part")) 20000000000
    Install (@("-Models", "qwen4") + $link)
    Check "step 1 names what earlier runs left in models\, with its size" ($code -eq 0 -and (Get-Step 1) -match "\.cascade3-bf16 \(55\.9 GB" -and (Get-Step 1) -match "Mistral-5[^\n]*\.part \(18\.6 GB\)")
    Install @("-Models", "cascade3", "-NonInteractive", "-DryRun")
    Check "but not what the run goes on with" ((Get-Step 1) -notmatch "\.cascade3-bf16 \(" -and (Get-Step 1) -match "Mistral-5[^\n]*\.part")
}
