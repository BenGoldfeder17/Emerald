# install-memory.ps1 - Windows' memory beside the GPU: what step 1 says when Windows sees little RAM, and whether the page
# file is large enough. Dot-sourced by install.ps1 after install-fit.ps1; ASCII only, Windows PowerShell 5.1. It reads
# install.ps1's variables: $served, $current, $deskDiveItem; the numbers of the models are in common.ps1 (Commit).

# ---------------------------------------------------------------- little RAM
# The settings that free Windows RAM, for the installed and picked models. max-context is none of them: it is where
# conversations are held, and that is the GPU's memory.
function Show-RamAdvice {
    Write-Host "       What gives RAM back:"
    $sees = @($served | Where-Object { $_.Model -ne $null -and $_.Vision -and $_.Model.VisionCost -and $_ -ne $deskDiveItem })
    if ($sees.Count -gt 0) {
        $each = ($sees | ForEach-Object { "$($_.Model.Alias) gets $(($_.Model.VisionCost -split ' ')[0]) GB back" }) -join ", "
        Write-Host "       - image input off, with $(Get-InstallCommand "-SkipModel -NoVision"): $each"
    }
    $mib = Get-CacheMiB
    if ($current -ne $null -and $current["engine"].Contains("conversation-cache-mib")) {
        $cm = ConvertTo-SafeInt64 $current["engine"]["conversation-cache-mib"]
        if ($current["engine"]["conversation-cache-mib"] -is [bool]) { $mib = 0 }      # false: off
        elseif ($cm -ne $null -and $cm -ge 0) { $mib = $cm }
    }
    if ($mib -gt 0) {
        Write-Host ("       - a smaller `"conversation-cache-mib`" under `"engine`" in basalt_config.json: conversations that wait take up to {0:0.#} GB" -f ($mib / 1024))
    }
    foreach ($s in $served) {     # experts that are not on the GPU: Mistral 5's always, another model's on a small share
        $m = $s.Model
        if ($m -eq $null -or $m.ResidentBudget -le 0 -or ($m.Share.Whole -gt 0 -and (Get-ShareMiB) -ge $m.Share.Whole)) { continue }
        $gib = Get-ExpertRamGiB $m ([bool]$s.Vision)
        Write-Host "       - a smaller `"resident-budget-gib`" in the entry of $($m.Alias): its experts in RAM take up to $gib GB, and with less it answers more slowly"
    }
    $most = 0; foreach ($s in $served) { if ($s.Model -ne $null) { $most = [Math]::Max($most, [int]$s.Model.Share.Good) } }
    if ((Get-ShareMiB) -ge $most + 4096) { Write-Host "       - a smaller GPU share: what the GPU gives up, Windows gets. $($script:shareHint)" }
}

# ---------------------------------------------------------------- the page file
# Windows counts the GPU's memory and locked RAM against RAM plus page file, and refuses memory past that although RAM is
# free. What Windows and the other programs take of it beside Emerald is an allowance, not a measurement. The engine leaves the
# same free when it holds Qwen4's n-gram table in GPU memory nobody uses (kOtherProgramsCommit in memory.hpp), so that table
# needs no place in this sum.
$script:OtherCommitMiB = 8 * 1024
$script:ManagePageFile = "Let Windows manage the page file: press the Windows key, type 'advanced system settings' and open it, then Performance: Settings, Advanced, Virtual memory: Change. Tick 'Automatically manage paging file size for all drives', choose OK and restart Windows."

# What a model needs of the page file and RAM together: what its server was measured to charge (Commit) and the
# conversations that wait in RAM, which come on top as they arrive.
function Get-CommitMiB($Model) { return [int64]($Model.Commit + (Get-CacheMiB)) }

# The greatest size all page files together can reach, in MiB. A file Windows sizes may grow to three times the RAM, at most
# an eighth of its drive, as far as the drive has room; -Taken says what the installation is about to write to each drive ("C:").
function Get-PageFileReachMiB($Facts, $Taken) {
    $reach = [int64]0
    foreach ($f in $Facts.PageFile.Files) {
        $free = [int64]$f.FreeBytes
        $free -= [int64]$Taken[[string]$f.Drive]
        $room = [int64]$f.NowMiB + [int64]([Math]::Max([int64]0, $free - 1GB) / 1MB)
        $cap = if ($f.MaxMiB -gt 0) { [int64]$f.MaxMiB } else { [int64][Math]::Min([Math]::Max(3 * $Facts.RamBytes, 4GB) / 1MB, $f.DriveBytes / 8MB) }
        $reach += [Math]::Max([int64]$f.NowMiB, [Math]::Min($cap, $room))
    }
    return $reach
}

# Step 1: the page file against what the largest of the models needs (one is on the GPU at a time). A warning, repeated on
# the last screen; the run goes on. Says nothing when Windows did not tell.
function Test-PageFile($Facts, $Taken) {
    if ($Facts.PageFile -eq $null -or $Facts.RamBytes -le 0) { return }
    $model = $null
    foreach ($s in $served) { if ($s.Model -ne $null -and ($model -eq $null -or (Get-CommitMiB $s.Model) -gt (Get-CommitMiB $model))) { $model = $s.Model } }
    if ($model -eq $null) { return }
    $need = [int64]((Get-CommitMiB $model) + $script:OtherCommitMiB - $Facts.RamBytes / 1MB)
    if ($need -le 0) { return }
    $needGB = [int][Math]::Ceiling($need / 1024)
    $files = @($Facts.PageFile.Files)
    $reach = Get-PageFileReachMiB $Facts $Taken
    $reachGB = [int][Math]::Floor($reach / 1024)
    $fixed = $files.Count -gt 0 -and @($files | Where-Object { $_.MaxMiB -le 0 }).Count -eq 0
    if ($reach -ge $need) {
        $how = if ($fixed) { "its set size allows $reachGB GB" } else { "Windows sizes it, up to about $reachGB GB" }
        Say-Ok "page file: $how; $($model.Alias) needs about $needGB GB of it"
        return
    }
    $why = "Windows counts the GPU's memory against RAM plus page file, so a model can fail to load or Emerald can stop, although RAM looks free."
    $do = $script:ManagePageFile
    if ($files.Count -eq 0) { $what = "The page file is turned off, and $($model.Alias) needs a page file of about $needGB GB on this laptop." }
    elseif ($fixed) { $what = "The page file is set to a size of at most $reachGB GB, and $($model.Alias) needs a page file of about $needGB GB on this laptop." }
    else {
        $drives = (@($files | ForEach-Object { $_.Drive }) -join " and ")
        $free = [int64]0; $after = ""
        foreach ($f in $files) { $free += $f.FreeBytes; if ($Taken[[string]$f.Drive] -gt 1GB) { $free -= $Taken[[string]$f.Drive]; $after = " after the installation" } }
        $what = "The page file can only grow to about $reachGB GB: drive $drives has {0:N0} GB free$after. $($model.Alias) needs a page file of about $needGB GB on this laptop." -f ([Math]::Max([int64]0, $free) / 1GB)
        $do = "Free space on $drives so that the page file can grow to $needGB GB."
    }
    Say-Warn "$what $why"
    Write-Host "       $do"
    Add-Problem $what $why "$do Then run the installer again, which looks at it anew."
}
