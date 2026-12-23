# scenarios-fit.ps1 - scenarios about the GPU's share of memory: whether a model fits it, the settings that follow from it, and
# which GPU is the N1X's own. Dot-sourced by run-scenarios.ps1 after scenarios-computer.ps1, whose Install-On they use.

# The facts of a laptop with this GPU share and RAM (GiB), as text for Install-On.
function New-Laptop([double]$Share, [double]$Ram = 26) {
    return [scriptblock]::Create("param(`$f) `$f.RamBytes = [int64]$([int64]($Ram * 1GB)); `$f.Gpus = @(@{ Index = 0; Name = 'NVIDIA RTX Spark N1X'; MemoryMiB = [int64]$([int64]($Share * 1024)); Arch = '12.1' })")
}

# ---- a model that does not start on this share is found before the download
Scenario "fit-cannot-start" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    $small = New-Laptop 16
    Install-On $small $fetchMuse
    Check "Muse on a 16 GB share, no questions: the run stops" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*Muse")
    Check "it names the share this laptop has and the one the model needs" ((Get-Step 1) -match "\[FAIL\][^\n]*Muse[^\n]*needs[^\n]*GB[^\n]*16\.0 GB")
    Check "before anything was downloaded or written" (Test-NothingDone)
    Install-On $small ($fetchMuse + "-IgnoreChecks")
    Check "-IgnoreChecks installs all the same, with a warning" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Step 1) -match "\[WARN\][^\n]*Muse")
    Reset-Tree
    Install-On $small @("-Models", "muse", "-NoDeskDive") @("")
    Check "with questions: it asks, and Enter means no" ($code -eq 1 -and $text -match "After the download" -and $text -match "Muse[^\n]*left out" -and (Test-NothingDone))
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On $small @("-Models", "muse", "-NoDeskDive") @("y")
    Check "yes goes on, and the warning is in step 1" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Step 1) -match "\[WARN\][^\n]*Muse")
}
Scenario "fit-one-of-two" {
    Install-On (New-Laptop 16) @("-Models", "qwen4,muse", "-NoDeskDive", "-Source", $packs, "-Link") @("y", "n")
    Check "the model that was declined is left out, the other one is installed" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and -not (Test-Pack "muse"))
}
Scenario "fit-declined-settings" {
    # -Context, -Vision and -NoVision are for the models named; with all of those declined they are for none
    Install (@("-Models", "qwen4") + $link)
    Edit-Cfg { param($c) $c.engine.'conversation-cache-disk-mib' = 4096 }
    Install @("-SkipModel", "-NonInteractive")
    $before = [IO.File]::ReadAllText((& $cfgFile))
    Install-On (New-Laptop 20) @("-Models", "muse", "-Context", "1m", "-NoVision", "-NoDeskDive", "-Source", $packs, "-Link") @("n")
    Check "Muse declined: Qwen4's context, image input and disk cache stay" ($code -eq 0 -and $text -match "Muse[^\n]*left out" -and [IO.File]::ReadAllText((& $cfgFile)) -ceq $before)
    Check "and it says that the switches were not used" ($text -match "\[WARN\][^\n]*-Context[^\n]*left out")
    Install-On (New-Laptop 20) @("-Models", "qwen4,muse", "-Context", "1m", "-NoDeskDive", "-Source", $packs, "-Link") @("n")
    Check "named together with Qwen4, they are for Qwen4" ($code -eq 0 -and -not (Test-Pack "muse") -and (Get-Entry "qwen4").'max-context' -eq 1048576)
    Install-On (New-Laptop 20) @("-Context", "262k", "-SkipModel", "-NonInteractive")
    Check "and without -Models for every installed model" ((Get-Entry "qwen4").'max-context' -eq 262144)
}
Scenario "fit-menu" {
    Install-On (New-Laptop 16) @("-DryRun") @("3", "n")
    Check "the menu says at each model whether it fits" ($text -match "(?s)\[3\] Muse.*?GPU memory:[^\n]*needs[^\n]*16\.0 GB.*?\[4\]")
    Check "declined, no model is left: it stops" ($code -eq 1 -and $text -match "Nothing was changed")
    Install @("-DryRun") @("1", "n", "")
    Check "on a share that is enough for all the menu is as it was" ($code -eq 0 -and $text -notmatch "GPU memory:")
}
Scenario "fit-tight" {
    Install-On (New-Laptop 24) (@("-Models", "muse") + $link)
    Check "a share that is enough to start, but tight: no questions, and it goes on" ($code -eq 0 -and (Test-Pack "muse"))
    Check "with a warning that says what it means" ((Get-Step 1) -match "\[WARN\][^\n]*Muse[^\n]*24\.0 GB" -and (Get-Step 1) -notmatch "\[FAIL\]")
    Check "and with a context it starts with" ((Get-Entry "muse").'max-context' -eq 131072)
    Install-On (New-Laptop 36.5) @("-SkipModel", "-NonInteractive")
    Check "36.5 GB: the whole context again" ((Get-Entry "muse").'max-context' -eq 262144)
    Check "and no warning about memory" ($code -eq 0 -and (Get-Step 1) -match "GPU memory share: 36\.5 GB" -and (Get-Step 1) -notmatch "\[WARN\]")
}
Scenario "fit-qwen38-27b" {
    $go = @("-Models", "qwen38-27b") + $link
    Install-On (New-Laptop 24) $go
    Check "Qwen3.8-27B on a 24 GB share: the run stops and names the share it needs" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*Qwen3\.8-27B[^\n]*30\.0 GB[^\n]*24\.0 GB" -and (Test-NothingDone))
    Install-On (New-Laptop 12) @("-Models", "muse", "-NoDeskDive", "-DryRun") @("n")
    Check "it is not among the models that start with a small share" ($text -match "These start with your share: [^\n]*Qwen4" -and $text -notmatch "These start with your share: [^\n]*Qwen3\.8")
    Install-On (New-Laptop 32) $go
    $e = Get-Entry "qwen38-27b"
    Check "32 GB: it goes on, with a warning and the context it starts with" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\][^\n]*Qwen3\.8-27B[^\n]*32\.0 GB" -and $e.'max-context' -eq 131072)
    Install-On (New-Laptop 36.5) @("-SkipModel", "-NonInteractive")
    $e = Get-Entry "qwen38-27b"
    Check "36.5 GB: the whole context and no warning" ($e.'max-context' -eq 262144 -and (Get-Step 1) -notmatch "\[WARN\]")
    Check "its own settings stay beside those of the share" ($e.'checkpoint-pool-mib' -eq 2048 -and $e.'max-running' -eq 4 -and $e.'embedding-gpu' -eq $true)
}
Scenario "fit-installed-already" {
    Install (@("-Models", "muse") + $link)
    Install-On (New-Laptop 16) @("-SkipModel", "-NonInteractive")
    Check "a repair with a smaller share than before is not stopped, only told" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\][^\n]*Muse")
}
Scenario "fit-one-million" {
    Install-On (New-Laptop 26) (@("-Models", "muse", "-Context", "1m") + $link)
    Check "Muse fits, but not with 1M of context: it stops and names -Context 262k" ($code -eq 1 -and (Get-Step 1) -match "\[FAIL\][^\n]*Muse[^\n]*1M" -and $text -match "-Context 262k")
}
Scenario "fit-the-engine-is-asked" {
    if (-not $StubEngine) { Write-Host "    (only with -StubEngine)"; return }
    Install (@("-Models", "muse") + $link)
    Check "step 6 asks the engine's own plan" ($code -eq 0 -and (Get-Step 6) -match "Muse[^\n]*fits")
    Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "plan-no" }
    Check "a plan that says no is a failed check, in the engine's words" ($code -eq 2 -and (Get-LastScreen) -match "Muse" -and (Get-LastScreen) -match "18985 MiB of weights" -and (Get-LastScreen) -match "What to do:[^\n]*GPU")
    Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "plan-busy" }
    Check "unless other programs hold the memory now: then it is only said" ($code -eq 0 -and (Get-Step 6) -match "\[WARN\][^\n]*Muse[^\n]*in use")
    Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "plan-none" }
    Check "an engine without an answer is no problem" ($code -eq 0)
}

# ---- the settings follow from the share and the RAM
Scenario "share-this-laptop" {
    Install-On (New-Laptop 36.5 26.2) (@("-Models", "qwen4,muse,mistral5,cascade3") + $link)
    $e = @((Get-Cfg).models)
    Check "36.5 GB and 26 GB of RAM: four conversations at once, a 2 GB cache, 6 GB of experts in RAM" (@($e | Where-Object { $_.'max-running' -ne 4 }).Count -eq 0 -and (Get-Cfg).engine.'conversation-cache-mib' -eq 2048 -and (Get-Entry "mistral5").'resident-budget-gib' -eq 6)
    Check "nothing is said about settings of its own" ($text -notmatch "not tried")
}
Scenario "share-large" {
    Install-On (New-Laptop 96 32) (@("-Models", "qwen4,muse,mistral5,cascade3") + $link)
    Check "96 GB: eight conversations at once for Qwen4, Muse and Cascade-3" ($code -eq 0 -and @("qwen4", "muse", "cascade3" | Where-Object { (Get-Entry $_).'max-running' -eq 8 }).Count -eq 3)
    Check "Mistral 5 stays at four: its pool holds one conversation" ((Get-Entry "mistral5").'max-running' -eq 4)
    Check "32 GB of RAM: the cache in RAM stays at 2 GB" ((Get-Cfg).engine.'conversation-cache-mib' -eq 2048)
    Check "the context stays, and the engine places Qwen4's table" ((Get-Entry "qwen4").'max-context' -eq 262144 -and (Get-Entry "qwen4").PSObject.Properties.Name -notcontains "ple-io")
    Check "the text says that this was worked out, not tried" ($text -match "worked out[^\n]*not tried")
    Check "the server's reader accepts the config" (Test-ServerReads)
    Edit-Cfg { param($c) ($c.models | Where-Object { $_.alias -like "Muse*" }).'max-running' = 6 }
    Install-On (New-Laptop 96 32) @("-SkipModel", "-NonInteractive")
    Check "a number of your own stays" ((Get-Entry "muse").'max-running' -eq 6)
    Install-On (New-Laptop 36.5 90) @("-SkipModel", "-NonInteractive")
    Check "a smaller share later: back to four, yours stays" ((Get-Entry "qwen4").'max-running' -eq 4 -and (Get-Entry "muse").'max-running' -eq 6)
    Check "more RAM: a larger cache and more experts in RAM" ((Get-Cfg).engine.'conversation-cache-mib' -eq 8192 -and (Get-Entry "mistral5").'resident-budget-gib' -eq 24)
}
Scenario "share-first-run" {
    # the download's own config is there from the start, with the numbers of a 64 GB laptop: they are nobody's choice
    Install-On (New-Laptop 96 32) (@("-Models", "qwen4") + $link)
    Check "the first run on a large laptop writes its settings, not the shipped file's" ((Get-Entry "qwen4").'max-running' -eq 8 -and @((Get-Cfg).models).Count -eq 1)
    Check "and says nothing about an entry that is taken out" ($text -notmatch "its entry is taken out")
    Install-On (New-Laptop 48 15) (@("-Models", "muse") + $link)
    Check "48 GB of a 64 GB laptop leave Windows 16: Muse stays at four" ((Get-Entry "muse").'max-running' -eq 4)
    Install-On (New-Laptop 48 48) (@("-Models", "qwen4") + $link)
    Check "48 GB: Qwen4 stays at four" ((Get-Entry "qwen4").'max-running' -eq 4 -and (Get-Entry "muse").'max-running' -eq 8 -and (Get-Cfg).engine.'conversation-cache-mib' -eq 4096)
}
Scenario "share-one-million" {
    Install-On (New-Laptop 96 32) (@("-Models", "qwen4", "-Context", "1m") + $link)
    $q = Get-Entry "qwen4"
    Check "1M with room for it: 8-bit cache as in basalt_config.128gb.json, the table where the engine puts it" ($q.'max-context' -eq 1048576 -and $q.kv -eq "int8" -and $q.'max-running' -eq 8 -and $q.PSObject.Properties.Name -notcontains "ple-io")
    Install-On (New-Laptop 36.5 26) @("-SkipModel", "-NonInteractive")
    $q = Get-Entry "qwen4"
    Check "on this laptop's share: 4 bits and the table on the SSD, as before" ($q.kv -eq "nvfp4" -and $q.'ple-io' -eq "direct" -and $q.'max-running' -eq 4)
}

# ---- which GPU
Scenario "second-gpu" {
    $two = { param($f) $f.Gpus = @(@{ Index = 0; Name = 'NVIDIA GeForce RTX 5070'; MemoryMiB = [int64]12288; Arch = '12.0' }, @{ Index = 1; Name = 'NVIDIA RTX Spark N1X'; MemoryMiB = [int64]37376; Arch = '12.1' }) }
    Install-On $two (@("-Models", "qwen4,muse") + $link)
    Check "the N1X's own GPU is number 1: its number goes into every entry" ($code -eq 0 -and (Get-Entry "qwen4").gpu -eq "1" -and (Get-Entry "muse").gpu -eq "1")
    Check "it is said, and the share is that GPU's" ((Get-Step 1) -match "GPU 1[^\n]*N1X" -and (Get-Step 1) -match "RTX 5070" -and (Get-Step 1) -match "GPU memory share: 36\.5 GB")
    Edit-Cfg { param($c) $c.models[1].gpu = "0" }
    Install-On $two @("-SkipModel", "-NonInteractive")
    Check "a number that names the other GPU is put right, and said" ((Get-Entry "muse").gpu -eq "1" -and $text -match "\[WARN\][^\n]*gpu[^\n]*RTX 5070")
    Install-On { param($f) $f.Gpus = @(@{ Index = 0; Name = 'NVIDIA GeForce RTX 5070'; MemoryMiB = [int64]12288; Arch = '' }, @{ Index = 1; Name = 'NVIDIA RTX Spark N1X'; MemoryMiB = [int64]37376; Arch = '' }) } @("-SkipModel", "-NonInteractive")
    Check "without the engine's word it goes by the name" ((Get-Entry "qwen4").gpu -eq "1")
    Install @("-SkipModel", "-NonInteractive")
    Check "with the second GPU gone it is number 0 again" ((Get-Entry "qwen4").gpu -eq "0" -and (Get-Entry "muse").gpu -eq "0")
}
Scenario "second-gpu-after" {
    Install-On { param($f) $f.Gpus = @(@{ Index = 0; Name = 'NVIDIA RTX Spark N1X'; MemoryMiB = [int64]37376; Arch = '12.1' }, @{ Index = 1; Name = 'NVIDIA GeForce RTX 5070'; MemoryMiB = [int64]12288; Arch = '12.0' }) } (@("-Models", "qwen4") + $link)
    Check "the N1X's own GPU is number 0: gpu stays 0, and the other one is named" ($code -eq 0 -and (Get-Entry "qwen4").gpu -eq "0" -and (Get-Step 1) -match "RTX 5070[^\n]*not used")
}
