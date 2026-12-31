# install-fit.ps1 - the GPU and its share of memory: which GPU Emerald runs on, whether a model starts in its share, and the
# settings that follow from the share and the RAM. Dot-sourced by install.ps1 after install-checks.ps1; ASCII only, Windows
# PowerShell 5.1. It reads install.ps1's variables: $facts, $served, $picks, $NonInteractive, $IgnoreChecks; the numbers of
# the models are in common.ps1 (Share). $script:gpu is the GPU of $facts.Gpus that Emerald uses.

# ---------------------------------------------------------------- which GPU
# The N1X's own GPU: the one of the compute capability this build is for, by the engine's word; else by its name; else the first.
function Test-OwnGpu($Gpu) {      # $true, $false, or $null when neither says
    if ($Gpu.Arch) { return ($Gpu.Arch -eq $script:EngineArch) }
    if ($Gpu.Name -match $script:OwnGpuName) { return $true }
    return $null
}
function Select-Gpu($Facts) {
    foreach ($want in $true, $null) { foreach ($g in $Facts.Gpus) { if ((Test-OwnGpu $g) -eq $want) { return $g } } }
    if ($Facts.Gpus.Count -gt 0) { return $Facts.Gpus[0] }
    return $null
}
function Get-GpuNumber { if ($script:gpu -ne $null) { return [string]$script:gpu.Index } else { return "0" } }
# With several: which one is used. Step 1 prints it.
function Show-GpuChoice($Facts) {
    if ($Facts.Gpus.Count -lt 2 -or $script:gpu -eq $null) { return }
    $others = @($Facts.Gpus | Where-Object { $_ -ne $script:gpu } | ForEach-Object { "GPU $($_.Index), $($_.Name)" }) -join "; "
    Say-Ok "several GPUs: Emerald runs on GPU $($script:gpu.Index), $($script:gpu.Name), and `"gpu`": `"$($script:gpu.Index)`" says so in basalt_config.json. $others is not used: Emerald is built for the N1X's own GPU alone. (Not tried on a computer with two.)"
}
# An entry's "gpu" that names a GPU Emerald cannot run on: that GPU, else $null.
function Get-WrongGpu($Value) {
    if ("$Value" -notmatch '^\d+$') { return $null }
    foreach ($g in $facts.Gpus) { if ("$($g.Index)" -eq "$Value" -and $g -ne $script:gpu -and (Test-OwnGpu $g) -ne $true -and (Test-OwnGpu $script:gpu) -eq $true) { return $g } }
    return $null
}

# ---------------------------------------------------------------- does a model fit
function Get-ShareMiB { if ($script:gpu -ne $null) { return [int64]$script:gpu.MemoryMiB } else { return [int64]0 } }
function Format-Share([double]$MiB) { return ("{0:N1} GB" -f ($MiB / 1024)) }
# The least share a model starts with at this context, in MiB.
function Get-LeastShare($Model, [string]$Context) {
    if ($Context -eq "1m" -and $script:LongContext.ContainsKey($Model.Key)) { return [int64]$script:LongContext[$Model.Key].LeastShare }
    return [int64]$Model.Share.Least
}
# "ok", "tight" (it starts; Share.Tight says what is missing), "no" (the engine refuses to start), "" when the share is not known.
function Get-Fit($Model, [string]$Context = "262k") {
    $have = Get-ShareMiB
    if ($have -le 0) { return "" }
    if ($have -lt (Get-LeastShare $Model $Context)) { return "no" }
    if ($have -lt [int64]$Model.Share.Good) { return "tight" }
    return "ok"
}
function Get-FitText($Model, [string]$Context = "262k") {
    $have = Format-Share (Get-ShareMiB)
    $at = if ($Context -eq "1m") { " with 1M of context" } else { "" }
    if ((Get-Fit $Model $Context) -eq "no") { return "$($Model.Alias)$at needs a GPU share of about $(Format-Share (Get-LeastShare $Model $Context)) to start, and this laptop's is $have" }
    return "$($Model.Alias) starts with this laptop's GPU share of $have, but $(Format-Share $Model.Share.Good) or more is comfortable: $($Model.Share.Tight)"
}
$script:shareHint = "The share is set in the BIOS or the NVIDIA Control Panel."

# Before anything is downloaded, for each picked model that is not installed yet: asks when it does not fit well. What is
# declined leaves $picks. Without questions step 1 decides (Test-ModelsFit). Asked once a model.
$script:fitAsked = @{}
function Confirm-Fit {
    if ($NonInteractive -or $IgnoreChecks) { return }
    foreach ($m in @($picks)) {
        if ($script:fitAsked[$m.Key] -or (Get-Served $m) -ne $null) { continue }
        $fit = Get-Fit $m
        if ($fit -notin "no", "tight") { continue }
        Write-Host ""
        Say-Warn "$(Get-FitText $m)."
        if ($fit -eq "no") {
            $others = @($script:ModelCatalog | Where-Object { (Get-Fit $_) -ne "no" } | ForEach-Object { $_.Alias })
            Write-Host "       After the download ($($m.SizeText)) it would stop at its first start. $($script:shareHint)"
            if ($others.Count -gt 0) { Write-Host "       These start with your share: $($others -join ', ')." }
            $yes = Read-YesNo "Install $($m.Alias) all the same? [y/N]" $false
        } else { $yes = Read-YesNo "Install $($m.Alias)? [Y/n]" $true }
        $script:fitAsked[$m.Key] = $true
        if (-not $yes) { $picks.Remove($m); Say-Ok "$($m.Alias) is left out" }
    }
}

# Step 1: a line for every model that does not fit well. One that cannot start stops the run when it was picked now and
# nobody was there to ask.
function Test-ModelsFit {
    if ((Get-ShareMiB) -le 0) { return }
    foreach ($s in $served) {
        if ($s.Model -eq $null) { continue }
        $fit = Get-Fit $s.Model $s.Context
        if ($fit -eq "tight") { Say-Warn "$(Get-FitText $s.Model)."; continue }
        if ($fit -ne "no") { continue }
        $text = "$(Get-FitText $s.Model $s.Context). $($script:shareHint)"
        if ($s.Context -eq "1m" -and (Get-Fit $s.Model) -ne "no") { $text += " With 262k of context it starts: $(Get-InstallCommand "-Models $($s.Model.Key) -Context 262k")" }
        if ($picks.Contains($s.Model) -and ($s.Context -eq "1m" -or -not $script:fitAsked[$s.Model.Key])) { Stop-OrWarn $text } else { Say-Warn $text }
    }
}

# ---------------------------------------------------------------- settings from the share and the RAM
# The share from which the settings are no longer those of a 64 GB laptop. Below it nothing changes: these were tested, and for
# shares of 12, 16 and 24 GB the engine's plan says that each of them starts (27 December 2026, scenario share-small).
$script:LargeShareMiB = 48 * 1024
# How many conversations of 262,144 tokens the card holds beside the whole model: Share.Whole is the model with everything the
# engine can keep on the card, Share.Talk one such conversation. 1.5 GB is for Windows and the other programs.
function Get-FullTalks($Model) {
    if (-not $Model.Share.Talk) { return 0 }
    return [int][Math]::Floor([Math]::Max(0, (Get-ShareMiB) - 1536 - $Model.Share.Whole) / $Model.Share.Talk)
}
# The context at 262k: smaller where a model starts with that, and with the whole one not.
function Get-Context262($Model) {
    if ($Model.Share.SmallContext -and (Get-Fit $Model) -in "no", "tight") { return $Model.Share.SmallContext }
    return $Model.MaxContext
}
# Conversations at once: eight where eight full ones fit, else the four of every tested laptop. Eight take 0.7 to 1.6 GB more
# of RAM, which a 64 GB laptop that gives 48 GB to the GPU does not have.
function Get-MaxRunning($Model) {
    if ((Get-ShareMiB) -ge $script:LargeShareMiB -and $facts.RamBytes -ge 24GB -and (Get-FullTalks $Model) -ge 8) { return 8 }
    return 4
}
# What 1M of context changes: with a card for two whole conversations of 1M (eight of 262,144) the cache keeps 8 bits and the
# engine places Qwen4's table itself, as in basalt_config.128gb.json; else what LongContext says.
function Get-LongContext($Model) {
    $x = $script:LongContext[$Model.Key]
    if (-not $x.LargeKv -or (Get-MaxRunning $Model) -lt 8) { return $x }
    $y = @{} + $x; $y.Kv = $x.LargeKv; $y.Extra = [ordered]@{}
    foreach ($k in $x.Extra.Keys) { if ($k -ne "ple-io") { $y.Extra[$k] = $x.Extra[$k] } }
    $y.Extra["conversation-cache-disk-queue-mib"] = $x.LargeQueue
    return $y
}
# RAM Windows has beside the GPU's share: 26 GB on the tested laptop. More of it holds more conversations that wait, and
# more of the experts that are not on the GPU. The engine keeps ram-reserve-mib free in any case.
function Get-RamStep { $gb = $facts.RamBytes / 1GB; if ($gb -ge 56) { return 2 } elseif ($gb -ge 40) { return 1 } else { return 0 } }
function Get-CacheMiB { return @(2048, 4096, 8192)[(Get-RamStep)] }
# What waits in RAM goes to the disk through the engine's write queue, so the queue is no smaller; 0: the engine's own 4,096 MiB do.
function Get-DiskQueueMiB { $c = Get-CacheMiB; if ($c -gt 4096) { return $c } else { return 0 } }
function Get-ExpertRamGiB($Model, [bool]$Sees) {
    $base = if ($Sees) { $Model.VisionBudget } else { $Model.ResidentBudget }
    if ($base -le 0) { return 0 }
    return $base + @(0, 6, 18)[(Get-RamStep)]
}
# Step 5: what was chosen for this laptop and not for the tested one.
function Show-ShareSettings {
    $eight = @($served | Where-Object { $_.Model -ne $null -and (Get-MaxRunning $_.Model) -gt 4 } | ForEach-Object { $_.Model.Alias })
    $what = @()
    if ($eight.Count -gt 0) { $what += "eight conversations at once instead of four for $($eight -join ', ')" }
    if ((Get-CacheMiB) -gt 2048) {
        $what += "$([int]((Get-CacheMiB) / 1024)) GB of RAM for conversations that wait"
        if (@($served | Where-Object { $_.Model -ne $null -and $_.Model.ResidentBudget -gt 0 }).Count -gt 0) { $what += "more RAM for experts that are not on the GPU" }
    }
    if ($what.Count -eq 0) { return }
    Say-Ok ("settings for a GPU share of {0} and {1:N0} GB of RAM: {2}. They are worked out from what the models take on a 64 GB laptop, not tried on one like yours. What you change in basalt_config.json stays. Whether they are right only a laptop like yours can show: in Emerald's folder, bin\basalt.exe doctor --report prints a short text without private data for https://github.com/BenGoldfeder17/Emerald/discussions" -f (Format-Share (Get-ShareMiB)), ($facts.RamBytes / 1GB), ($what -join "; "))
}

# ---------------------------------------------------------------- step 6: the engine's own plan
# `basalt.exe --gpu-plan` lays out a start and loads nothing: the memory section of its answer, or $null when it has none.
function Get-MemoryPlan($Entry, $Engine) {
    $ErrorActionPreference = "Continue"
    $m = Get-ModelByFile ([string]$Entry["model"])
    $a = @("--model", (Resolve-ModelPath ([string]$Entry["model"])), "--serve")
    foreach ($k in "gpu", "max-context", "max-running", "kv", "spec", "embedding-gpu", "ple-io", "prompt-a16", "vision", "resident-budget-gib", "vram-reserve-mib", "ram-reserve-mib") {
        $v = if ($Entry.Contains($k)) { $Entry[$k] } `
             elseif ($Engine -ne $null -and $Engine.Contains($k) -and (-not $script:OnlyFor[$k] -or ($m -ne $null -and $m.Key -like $script:OnlyFor[$k])) -and ($k -ne "vision" -or $m -eq $null -or $m.DeskDive)) { $Engine[$k] } `
             else { $null }
        if ($v -eq $null -or ($v -is [bool] -and -not $v) -or "$v" -in "", "off") { continue }
        if ($k -eq "vision") {
            $vt = "$v".Trim()
            if ($vt -ieq "dynamic") { $a += "--vision" }
            elseif ($vt -ieq "cpu" -or $vt -match '^\d+$') { $a += "--vision-external" }
            continue
        }
        $a += "--$k"
        if ($v -isnot [bool]) { $a += "$v" }
    }
    try {
        $out = @(& $exe @a "--gpu-plan" 2>$null | ForEach-Object { "$_" } | Where-Object { $_.StartsWith("{") })
        if ($out.Count -eq 0) { return $null }
        return ($out[-1] | ConvertFrom-Json).memory
    } catch { return $null }
}
function Test-MemoryPlans {
    if ($finalCfg -eq $null) { return }
    if ((Get-OurServer) -ne $null) { Say-Ok "Emerald is running and holds GPU memory, so the engine was not asked whether the models fit"; return }
    foreach ($e in $finalCfg.models) {
        $m = Get-ModelByFile ([string]$e["model"])
        if ($m -eq $null -or -not (Test-PackSize (Resolve-ModelPath ([string]$e["model"])) $m)) { continue }
        $p = Get-MemoryPlan $e $finalCfg.engine
        if ($p -eq $null -or -not $p.verdict) { continue }
        if ($p.verdict -eq "fits") { Say-Ok "$($m.Alias) fits into the GPU's memory (the engine's own plan of a start)"; continue }
        if ($p.verdict -ne "no") { Say-Ok "$($m.Alias) starts, with a part of it in RAM or on the SSD (the engine's own plan of a start)"; continue }
        $c = @($p.cards)[0]; $inUse = if ($c -ne $null) { ([double]$c.total - [double]$c.free) / 1GB } else { 0 }
        if ($inUse -gt 3) { Say-Warn ("$($m.Alias) would not start now: {0:N1} GB of the GPU's memory is in use by other programs. Close them before you start Emerald." -f $inUse); continue }
        Say-Warn "$($m.Alias) does not fit into the GPU's memory; the end of this run says what to do"
        $first = $e -eq $finalCfg.models[0]
        Add-Problem "$($m.Alias) does not fit into the GPU's share of memory: $($p.why)" "Emerald's engine refuses to start this model." "Give the GPU a larger share (in the BIOS or the NVIDIA Control Panel), or lower `"max-context`" in its entry in basalt_config.json; the installer keeps the change. Or take it out: $(Get-InstallCommand "-RemoveModel $($m.Key)")" -Blocks:$first
    }
}
