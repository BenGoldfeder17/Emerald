# scenarios-answers.ps1 - scenarios about typed answers and about the size of the conversation cache on disk.
# Dot-sourced by run-scenarios.ps1, whose functions they use. Files stay ASCII: other letters are written as [char] codes.

$fresh = @("-Source", $packs, "-Link")      # with questions

# ---- yes and no in other languages, and a question that is asked again
Scenario "answers-words" {
    . (Join-Path $InstallerDir "common.ps1")
    $known = [bool](Get-Command ConvertTo-YesNo -ErrorAction SilentlyContinue)
    Check "there is one place that reads yes and no" $known
    if (-not $known) { return }
    function W([int[]]$c) { return -join ($c | ForEach-Object { [char]$_ }) }
    $yes = @("y", "Y", " yes ", "yep", "j", "Ja", "ja!", "oui", "si", ("s" + (W 0xED)), "sim", "tak", "ano", "evet",
        (W 0x0434, 0x0430), (W 0x03BD, 0x03B1, 0x03B9), (W 0x306F, 0x3044), (W 0x662F), (W 0x597D), (W 0xB124), (W 0xC608))
    $no = @("n", "N", "no", "nope", "nein", "Non", "nee", "nej", "nie", "nao", ("n" + (W 0xE3) + "o"), "hayir", ("hay" + (W 0x0131) + "r"),
        (W 0x043D, 0x0435, 0x0442), (W 0x03CC, 0x03C7, 0x03B9), (W 0x3044, 0x3044, 0x3048), (W 0x5426), (W 0x4E0D), (W 0xC544, 0xB2C8, 0xC624))
    # "ne" is no in Czech and yes in Greek written with Latin letters; "nai" likewise; "s" and "o" alone could mean anything
    $unclear = @("ne", "nai", "s", "o", "maybe", "1", "?", "ok", "x")
    Check "yes in several languages" (@($yes | Where-Object { (ConvertTo-YesNo $_) -ne $true }).Count -eq 0)
    Check "no in several languages" (@($no | Where-Object { (ConvertTo-YesNo $_) -ne $false }).Count -eq 0)
    Check "what could mean either is not understood" (@($unclear | Where-Object { (ConvertTo-YesNo $_) -ne $null }).Count -eq 0)
}
Scenario "answers-other-languages" {
    # model, DeskDive, advanced settings, context, video, cache size, idle time (image input is on for DeskDive's model)
    Install $fresh @("1", "ja", "oui", "", "", "16", "")
    Check "'ja' sets DeskDive up" ($code -eq 0 -and (Get-Toml))
    Check "'oui' opens the advanced settings" ((Get-Cfg).engine.'conversation-cache-disk-mib' -eq 16384)
}
Scenario "answers-asked-again" {
    Install $fresh @("qwen", "1", "maybe", "y", "sure", "si", "2m", "1m", "perhaps", "nein", "lots", "0", "48 GiB", "soon", "15")
    Check "each question is asked again until the answer is understood" ($code -eq 0 -and (Get-Toml) -and (Get-Entry "qwen4").'max-context' -eq 1048576 -and (Get-Cfg).engine.'conversation-cache-disk-mib' -eq 49152 -and (Get-Entry "qwen4").'idle-unload' -eq 900)
    Check "it says which answer it did not understand" ($text -match "'qwen' is not" -and $text -match "'maybe' is not" -and $text -match "'sure' is not" -and $text -match "'2m' is not" -and $text -match "'perhaps' is not" -and $text -match "'lots' is not" -and $text -match "'0' is not" -and $text -match "'soon' is not")
}
# ---- somebody who wants to leave, or types something else at the model list, does not get a 34 GB download
Scenario "answers-model-list-stops" {
    Install $fresh @("qwen", "x1", "x2", "n", "n")
    Check "three unclear answers at the model list stop the run" ($code -eq 1 -and $text -match "Unrecognized choice 'x2'" -and $text -match "Nothing was changed" -and $text -notmatch "Taking the default")
    Check "and nothing was fetched or written" (Test-NothingDone)
    Install (@("-Models", "qwen4") + $link)
    $before = [IO.File]::ReadAllText((& $cfgFile))
    Install $fresh @("x1", "x2", "x3", "n", "n")
    Check "also with a model installed" ($code -eq 1 -and $text -match "Unrecognized choice 'x3'" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $before)
}
Scenario "answers-quit" {
    foreach ($w in "quit", "Q", "exit", "cancel") {
        Install $fresh @($w, "n", "n")
        Check "'$w' at the model list stops the run" ($code -eq 1 -and $text -match "Stopped\. Nothing was changed" -and $text -notmatch "'$w' is not an answer" -and (Test-NothingDone))
    }
    Install $fresh @("1", "quit", "n")
    Check "so does 'quit' at the DeskDive question" ($code -eq 1 -and $text -match "Stopped\. Nothing was changed" -and (Test-NothingDone))
    Install $fresh @("1", "n", "y", "q", "", "")
    Check "and at the advanced settings" ($code -eq 1 -and $text -match "Stopped\. Nothing was changed" -and (Test-NothingDone))
    Install (@("-Models", "qwen4") + $link)
    Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-StartMenuName", $StartMenuName) @("quit", "y", "y")
    Check "'quit' leaves the uninstaller with everything in place" ($text -match "Stopped\. Nothing was changed" -and (Test-Pack "qwen4") -and (Test-Link "Start Emerald"))
}
Scenario "answers-three-times" {
    Install $fresh @("1", "x1", "x2", "x3", "n")
    Check "after three answers it takes the default and says which" ($code -eq 0 -and -not (Get-Toml) -and $text -match "Taking the default: no")
    Check "and goes on with the next question" ((Get-Cfg).engine.'conversation-cache-disk-mib' -eq 8192 -and (Test-Link "Start Emerald"))
}
Scenario "answers-three-times-values" {
    Install $fresh @("1", "n", "y", "x", "x", "x", "a", "a", "a", "v", "v", "v", "b", "b", "b", "c", "c", "c")
    Check "the context question ends at its default" ($code -eq 0 -and (Get-Entry "qwen4").'max-context' -eq 262144 -and $text -match "Taking the default: 262k")
    Check "so does the cache size question" ($text -match "Taking the default: 8 GiB" -and (Get-Cfg).engine.'conversation-cache-disk-mib' -eq 8192)
    Check "and the one on the idle time" ($text -match "Taking the default: 30" -and (Get-Entry "qwen4").'idle-unload' -eq 1800)
}
Scenario "answers-input-ends" {
    Install $fresh @("7")
    Check "input that ends after a wrong value stops the run, as before" ($code -eq 1 -and $text -match "Unrecognized choice '7'" -and (Test-NothingDone))
    Install $fresh @("1", "n", "y", "3m")
    Check "also at the context question" ($code -eq 1 -and $text -match "Unrecognized context '3m'" -and (Test-NothingDone))
}
Scenario "answers-no-model" {
    Install @() @("nein", "n")
    Check "'no' to the model list installs none" ($code -eq 0 -and -not (Test-Path -LiteralPath (Join-Path $root "models")))
}
Scenario "answers-uninstall" {
    Install (@("-Models", "qwen4") + $link)
    Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-StartMenuName", $StartMenuName) @("what", "oui", "hm", "ja")
    Check "uninstall asks again and reads 'oui' and 'ja'" ($code -eq 0 -and -not (Test-Pack "qwen4") -and -not (Test-Link "Start Emerald") -and $text -match "'what' is not" -and $text -match "'hm' is not")
    Install (@("-Models", "qwen4") + $link)
    Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-StartMenuName", $StartMenuName) @("a", "b", "c", "d", "e", "f")
    Check "three unclear answers twice: the defaults, nothing removed" ($code -eq 0 -and (Test-Pack "qwen4") -and (Test-Link "Start Emerald") -and $text -match "Taking the default: no" -and $text -match "Nothing was changed")
}

# ---- the size of the conversation cache on disk
function Set-Free([int]$GB) { return [scriptblock]::Create("param(`$f) `$f.CacheFreeBytes = [int64]$GB * 1GB") }
function Get-Disk { return [int]((Get-Cfg).engine.'conversation-cache-disk-mib' / 1024) }
$muse = @("-Models", "muse") + $link

Scenario "disk-cache-by-free-space" {
    foreach ($c in @(@(40, 8), @(100, 8), @(200, 16), @(900, 32))) {
        Reset-Tree
        Install-On (Set-Free $c[0]) $muse
        Check "$($c[0]) GB free, one model: $($c[1]) GiB" ($code -eq 0 -and (Get-Disk) -eq $c[1])
    }
    Check "it says how many conversations that holds, and what it means for the SSD" ($text -match "32 GiB[^\n]*about \d+ long conversations on Muse" -and $text -match "writes no more to the SSD")
    Reset-Tree
    Install-On (Set-Free 300) (@("-Models", "all") + $link)
    Check "five models share the room: 8 GiB each at 300 GB" ($code -eq 0 -and (Get-Disk) -eq 8)
}
Scenario "disk-cache-kept" {
    Install-On (Set-Free 40) $muse
    Install-On (Set-Free 900) @("-SkipModel", "-NonInteractive")
    Check "a size nobody chose grows when there is room (an update)" ((Get-Disk) -eq 32)
    Install-On (Set-Free 40) @("-SkipModel", "-NonInteractive")
    Check "it does not shrink when the drive fills, so nothing kept is deleted" ((Get-Disk) -eq 32)
    Install-On (Set-Free 900) @("-SkipModel", "-DiskCacheGiB", "12", "-NonInteractive")
    Install-On (Set-Free 900) @("-SkipModel", "-NonInteractive")
    Check "a size given once is kept" ((Get-Disk) -eq 12)
    Edit-Cfg { param($c) $c.engine.'conversation-cache-disk-mib' = 10240 }
    Install-On (Set-Free 900) @("-SkipModel", "-NonInteractive")
    Check "a size written by hand is kept" ((Get-Disk) -eq 10)
    Check "and it is the one the installer talks about" ($text -match "10 GiB[^\n]*about \d+ long conversations")
    Install-On (Set-Free 900) @("-SkipModel", "-NonInteractive") @("")
    Install-On (Set-Free 40) @("-SkipModel", "-ResetConfig", "-NonInteractive")
    Check "-ResetConfig chooses anew" ((Get-Disk) -eq 8)
}
Scenario "disk-cache-1m" {
    Install-On (Set-Free 40) (@("-Models", "qwen4", "-Context", "1m") + $link)
    Check "1M of context keeps its 32 GiB on a full drive" ((Get-Disk) -eq 32)
    Install-On (Set-Free 40) @("-Context", "262k", "-SkipModel", "-NonInteractive")
    Check "and goes back to 8 GiB with 262k" ((Get-Disk) -eq 8)
    Reset-Tree
    Install-On (Set-Free 40) @("-Models", "muse", "-Context", "1m", "-NoDeskDive", "-Source", $packs, "-Link")
    Check "1M of Muse gets 16 GiB, and the queue its chats go through" ((Get-Disk) -eq 16 -and (Get-Entry "muse").'conversation-cache-disk-queue-mib' -eq 8192)
    # as 1.3.0 wrote it: 8 GiB and no queue, in the config and in the record of what the installer wrote
    foreach ($f in (& $cfgFile), (Join-Path $root ".emerald\basalt_config.generated.json")) {
        $c = [IO.File]::ReadAllText($f) | ConvertFrom-Json
        $c.engine.'conversation-cache-disk-mib' = 8192
        foreach ($m in $c.models) { $m.PSObject.Properties.Remove("conversation-cache-disk-queue-mib") }
        [IO.File]::WriteAllText($f, ($c | ConvertTo-Json -Depth 9))
    }
    Install-On (Set-Free 40) @("-SkipModel", "-NonInteractive")
    Check "an update from 1.3.0 brings both" ((Get-Disk) -eq 16 -and (Get-Entry "muse").'conversation-cache-disk-queue-mib' -eq 8192)
}
Scenario "disk-cache-question" {
    Install-On (Set-Free 900) $fresh @("1", "n", "y", "", "", "")
    Check "the question says how many conversations a size holds, for the chosen model" ($text -match "8 GiB[^\n]*about 8 long conversations on Qwen4-35B-A3B" -and $text -match "32 GiB[^\n]*about 31")
    Check "and what a larger one means for the SSD" ($text -match "writes no more to the SSD")
    Check "Enter takes the size for this drive" ((Get-Disk) -eq 32)
    Install-On (Set-Free 40) @("-Source", $packs, "-Link") @("", "n", "y", "", "", "", "24")
    Check "a typed size is taken" ((Get-Disk) -eq 24)
}
