# install-cache.ps1 - the advanced settings' questions, and the size of the conversation cache on disk.
# Dot-sourced after install-lib.ps1; ASCII only, Windows PowerShell 5.1. It reads install.ps1's variables: $facts, $state,
# $current, $generated, $served, $targets, $deskDiveItem, $diskGiB, $askedVision, $Context, $ResetConfig; and sets
# $script:Context and $script:DiskCacheGiB.

$script:DiskKey = "conversation-cache-disk-mib"
$script:DiskWritesNote = "A larger size keeps more of them. Emerald writes no more to the SSD for it: a long conversation that leaves RAM is written whatever the size."

function Get-CacheModels { return @($served | Where-Object { $_.Model -ne $null }) }

# What this run still puts on the drive of the cache: the packs that are not there yet, and their table copies.
function Get-PendingBytes {
    $sum = [int64]0
    $place = Get-ModelsPlace; $prof = Get-RealFolder $env:USERPROFILE
    if ((Get-DriveName $place) -ine (Get-DriveName $prof) -or (Get-VolumeRoot $place) -ine (Get-VolumeRoot $prof)) { return $sum }
    $tables = @()      # the models that hold the same table share one copy
    foreach ($s in (Get-CacheModels)) {
        if (Test-Path -LiteralPath $s.Path) { continue }
        $sum += $s.Model.Size
        if ($tables -notcontains $s.Model.NgramTable) { $sum += $s.Model.NgramBytes; if ($s.Model.NgramTable) { $tables += $s.Model.NgramTable } }
    }
    return $sum
}

# The size per model by what is free: 32 or 16 GiB where all the models' caches together take at most an eighth of it,
# else 8. A size an earlier run chose this way is not made smaller, or a fuller drive would delete conversations.
function Get-AutoDiskGiB {
    $n = @(Get-CacheModels).Count
    $gib = $script:DefaultDiskGiB
    if ($n -gt 0 -and $facts.CacheFreeBytes -ne $null) {
        $spare = $facts.CacheFreeBytes - (Get-PendingBytes)
        foreach ($g in 32, 16) { if ([int64]$g * 1GB * $n -le $spare / 8) { $gib = $g; break } }
    }
    # with more models than then, the room is shared anew
    if (-not $ResetConfig -and $state -ne $null -and $state.diskCacheAutoGiB -and $n -le [int]$state.diskCacheAutoModels) {
        $gib = [Math]::Max($gib, [int]$state.diskCacheAutoGiB)
    }
    return $gib
}

# The least a model's context takes: 1M of Qwen4 needs 32 GiB, of Muse 16.
function Get-DiskFloorGiB {
    $floor = $script:DefaultDiskGiB
    foreach ($s in (Get-CacheModels)) {
        $length = if ($Context -and $targets -contains $s -and $script:LongContext.ContainsKey($s.Model.Key)) { $Context } else { $s.Context }
        if ($length -eq "1m") { $floor = [Math]::Max($floor, $script:LongContext[$s.Model.Key].DiskCacheGiB) }
    }
    return $floor
}

# The size written by hand into basalt_config.json, in MiB (0: turned off); $null when the installer may choose.
function Get-OwnDiskMiB {
    if ($ResetConfig -or $current -eq $null) { return $null }
    $recorded = $generated -ne $null -and $generated["engine"] -ne $null -and $generated["engine"].Contains($script:DiskKey)
    if (-not $current["engine"].Contains($script:DiskKey)) { if ($recorded) { return 0 } else { return $null } }      # taken out, or never there
    $now = if ($current["engine"][$script:DiskKey] -is [bool]) { 0 } else { ConvertTo-SafeInt64 $current["engine"][$script:DiskKey] }      # false: off
    if ($now -eq $null) { return $null }
    if ($recorded -and (ConvertTo-SafeInt64 $generated["engine"][$script:DiskKey]) -eq $now) { return $null }
    return $now
}

# The size this run means for every model, in GiB: the one asked for, else by the free space; never under the context's need.
function Get-DiskGiB {
    if ($DiskCacheGiB -gt 0) { return $DiskCacheGiB }
    if ($diskGiB) { return $diskGiB }
    return [Math]::Max((Get-AutoDiskGiB), (Get-DiskFloorGiB))
}
# Whether this run's size replaces one written by hand: -DiskCacheGiB, or a new context that needs more.
function Test-DiskForced {
    if ($DiskCacheGiB -gt 0) { return $true }
    $own = Get-OwnDiskMiB
    $need = if ($diskGiB) { $diskGiB } else { Get-DiskFloorGiB }
    return [bool]($Context -and $own -ne $null -and $own -gt 0 -and $own -lt $need * 1024)
}
# What basalt_config.json will hold, in GiB.
function Get-EffectiveDiskGiB {
    $own = Get-OwnDiskMiB
    if ($own -ne $null -and -not (Test-DiskForced)) { return $own / 1024 }
    return Get-DiskGiB
}

# "32 GiB holds about 31 long conversations on Qwen4-35B-A3B, 50 on ...": 70,000 tokens each, from the engine's logs.
function Get-CacheHolds([double]$GiB) {
    $parts = @(Get-CacheModels | ForEach-Object { "{0} on {1}" -f [Math]::Round($GiB * 1024 / $_.Model.SavedTalkMiB), $_.Model.Alias })
    if ($parts.Count -eq 0) { return "" }
    $parts[0] = $parts[0] -replace ' on ', ' long conversations on '
    return ("{0:0.#} GiB holds about {1}" -f $GiB, ($parts -join ", "))
}

# The context Enter leaves a model with: "262k", "1m", or the number of tokens written by hand.
function Get-LeftContext($Item) {
    $n = ConvertTo-SafeInt64 (Get-LeftSetting $Item "max-context")
    if ($n -eq $null) { return $Item.Context }
    if ($n -eq 1048576) { return "1m" }
    if ($n -eq 262144 -or $n -eq (Get-Context262 $Item.Model)) { return "262k" }
    return "$n"
}

# Whether Enter leaves a model with image input: "dynamic", "cpu" or the number of a GPU, 0 too, which PowerShell takes for false.
function Test-LeftSees($Item) { $v = Get-LeftSetting $Item "vision"; return ($v -ne $null -and "$v".Trim() -notin "", "off", "False", "True") }

# "Advanced settings": context size, image input, cache size. Enter leaves what there is.
function Read-AdvancedSettings {
    $long = @($targets | Where-Object { $script:LongContext.ContainsKey($_.Model.Key) })
    if ($long.Count -gt 0) {
        Write-Host "  1m: conversations of up to 1M tokens. Qwen4 then keeps each token's cache in 4 bits instead of 8, a little less"
        Write-Host "  accurate, with a 32 GiB conversation cache on disk. Muse reads prompts 15 to 30% slower and a little more accurately,"
        Write-Host "  with a 16 GiB cache on disk."
        $left = @($long | ForEach-Object { Get-LeftContext $_ })
        $shown = if (@($left | Sort-Object -Unique).Count -eq 1) { $left[0] } else { (0..($long.Count - 1) | ForEach-Object { "$(Get-ServedName $long[$_]) $($left[$_])" }) -join ", " }
        $a = Read-Answer ("Context for {0}: 262k or 1m [default: {1}]" -f (($long | ForEach-Object { Get-ServedName $_ }) -join ", "), $shown) `
            { param($t) if ($t -in "262k", "1m") { $t.ToLowerInvariant() } } "Enter 262k or 1m." $shown "Unrecognized context '{0}': 262k or 1m. Nothing was changed."
        if ($a) { $script:Context = $a }
    }
    foreach ($s in $targets) {
        if (-not $s.Model.VisionCost -or $s -eq $deskDiveItem) { continue }
        $sees = Test-LeftSees $s
        $yn = if ($sees) { "[Y/n]" } else { "[y/N]" }
        $a = Read-Answer "Image input for $(Get-ServedName $s) (takes $($s.Model.VisionCost))? $yn" { param($t) ConvertTo-YesNo $t } $script:YesNoHint $(if ($sees) { "yes" } else { "no" })
        if ($a -ne $null) { $askedVision[$s.Model.Key] = $a }
    }
    Read-VideoAnswer      # video.ps1
    Read-HelperAnswer      # install-helper.ps1
    if (@(Get-CacheModels).Count -eq 0) { return }
    $default = Get-EffectiveDiskGiB
    Write-Host "  The conversation cache on disk keeps conversations that no longer fit in RAM, each model its own."
    Write-Host "  A long conversation here is one of 70,000 tokens."
    foreach ($g in @(@(8, 16, 32) + $default | Where-Object { $_ -gt 0 } | Sort-Object -Unique)) { Write-Host "    $(Get-CacheHolds $g)" }
    Write-Host "  $($script:DiskWritesNote)"
    if ($facts.CacheFreeBytes -ne $null) { Write-Host ("  The drive of the cache has {0:N0} GB free." -f ($facts.CacheFreeBytes / 1GB)) }
    $shown = "{0:0.#} GiB" -f $default
    $a = Read-Answer "Conversation cache on disk in GiB, per model [default: $('{0:0.#}' -f $default)]" `
        { param($t) if ($t -match '^(\d{1,4})\s*(g|gb|gib)?$' -and [int]$Matches[1] -ge 1 -and [int]$Matches[1] -le 4096) { [int]$Matches[1] } } `
        "Enter a whole number of GiB, 1 to 4096." $shown "Unrecognized size '{0}': a whole number of GiB. Nothing was changed."
    if ($a -ne $null) { $script:DiskCacheGiB = $a }
}

# Step 1: what the cache may take, and whether the drive has it. $Want says what the install itself needs on each drive ("C:").
function Show-DiskCache($Want) {
    $count = @(Get-CacheModels).Count
    if ($count -eq 0) { return }
    $gib = Get-EffectiveDiskGiB
    if ($gib -le 0) { Say-Ok "the conversation cache on disk is off, as basalt_config.json has it"; return }
    $line = "the conversation cache may grow to {0:0.#} GiB per model in {1} ({2:0.#} GiB for {3} model(s))" -f $gib, (Join-Path $env:USERPROFILE ".cache\basalt"), ($gib * $count), $count
    if ($gib -gt $script:DefaultDiskGiB -and $facts.CacheFreeBytes -ne $null) {
        $left = $facts.CacheFreeBytes / 1GB
        $left -= [int64]$Want[(Get-DriveName $env:USERPROFILE)] / 1GB
        if ($left -lt $gib * $count) {
            Say-Warn "$line, and only $("{0:N0}" -f [Math]::Max(0, $left)) GB is left for it. A smaller one: $(Get-InstallCommand "-SkipModel -DiskCacheGiB 8")"
            return
        }
    }
    Say-Ok $line
    Say-Ok "  $(Get-CacheHolds $gib). $($script:DiskWritesNote)"
}
