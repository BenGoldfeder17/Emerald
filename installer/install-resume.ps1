# install-resume.ps1 - an installation that was cut off goes on with the same choices. Dot-sourced after install-lib.ps1; ASCII
# only, Windows PowerShell 5.1. A run writes its choices to .emerald\begun.json before step 2, where the downloads begin (one
# that asked questions also when step 1 stops it), and deletes the file once the configuration holds them (step 5). The next run
# without such parameters asks whether to go on. It reads and sets install.ps1's parameters and variables.
$script:BegunPath = Join-Path $script:StateDir "begun.json"
$script:begunDeclined = $false      # the user did not want to go on
# Parameters that say what to install or how: a run with one of them follows its command line, not the run before it.
$script:ChoiceParams = "Models", "RemoveModel", "HomeModel", "Context", "Vision", "NoVision", "WithVideo", "DiskCacheGiB", "IdleMinutes",
    "DeskDive", "NoDeskDive", "DeskDiveModel", "DeskDiveMode", "Port", "SkipModel", "ResetConfig"

# What a run that did not finish left, or $null. A record this installer cannot read counts as none.
function Get-Begun {
    if (-not (Test-Path -LiteralPath $script:BegunPath)) { return $null }
    try { $b = [IO.File]::ReadAllText($script:BegunPath) | ConvertFrom-Json } catch { return $null }
    if ($b -eq $null -or $b.version -ne 1) { return $null }
    return $b
}
# Its models, and those whose pack was set aside in it. $begunOthers: the keys of these, which nobody named in that run. When it named
# others, -Context and the like were not for these (install.ps1's $targets).
$script:begunOthers = @()
function Get-BegunModels($Begun) {
    $keys = @(@($Begun.models) + @($Begun.brought) | Where-Object { $_ })
    return @($script:ModelCatalog | Where-Object { @($Begun.declined) -notcontains $_.Key -and ($keys -contains $_.Key -or (Test-AsideNote $_)) })
}

# ---- models that a run brings back unasked. A pack that was wrong is renamed to .bad-<time> (Confirm-Pack), and a note under its
# name in models.verified.json says that the model is still wanted. It ends by itself: the right pack writes its own there, and a
# choice without the model deletes it. The list then names the model as long as the .bad- file is there, and Enter leaves it out.
function Write-VerifiedStore($Store) {
    [void][IO.Directory]::CreateDirectory($script:StateDir)
    [IO.File]::WriteAllText($script:VerifiedFile, ($Store | ConvertTo-Json -Depth 8))
}
function Save-AsideNote($Model) {
    $store = Get-VerifiedStore
    $store[$Model.FileName] = [ordered]@{ size = [int64]0; mtimeUtc = ""; sha256 = ""; check = "aside" }
    Write-VerifiedStore $store
}
# -SkipModel between the two runs writes the configuration without the model. Its entries (including any duplicate entries
# for the same pack) and its adapters wait in the note, with what tells the user's settings from the installer's.
function Save-AsideEntries {
    $store = Get-VerifiedStore; $n = 0
    foreach ($m in $script:ModelCatalog) {
        if (-not (Test-AsideNote $m)) { continue }
        $mine = @($lost | Where-Object { $_.Model -eq $m } | ForEach-Object { $_.Now })
        if ($mine.Count -eq 0) { continue }
        $myNames = @($mine | ForEach-Object { if ($_["alias"]) { [string]$_["alias"] } else { $m.Alias } })
        $myAdapters = @($script:allAdapters | Where-Object { $myNames -ccontains [string]$_.Now["base"] } | ForEach-Object { $_.Now })
        $rec = $store[$m.FileName]
        $updated = [ordered]@{
            size      = [int64]$rec.size
            mtimeUtc  = [string]$rec.mtimeUtc
            sha256    = [string]$rec.sha256
            check     = [string]$rec.check
            entry     = $mine[0]
            entries   = @($mine)
            adapters  = @($myAdapters)
            generated = (Get-GeneratedEntry $m)
            choices   = $(if ($state -ne $null -and $state.choices -ne $null) { $state.choices.($m.Key) } else { $null })
        }
        $store[$m.FileName] = $updated
        $n++
    }
    if ($n -gt 0) { Write-VerifiedStore $store }
}
function Get-AsideEntries {      # also for a good pack that somebody has put there by now
    $store = Get-VerifiedStore
    foreach ($m in $script:ModelCatalog) {
        $rec = $store[$m.FileName]
        if ($rec -eq $null -or [string]$rec.check -ne "aside" -or ($rec.entry -eq $null -and $rec.entries -eq $null) -or (Get-Served $m) -ne $null -or @($lost | Where-Object { $_.Model -eq $m }).Count -gt 0) { continue }
        if ($rec.generated -ne $null -and $generated -ne $null -and (Get-GeneratedEntry $m) -eq $null) { [void]$generated["models"].Add((ConvertTo-Ordered $rec.generated)) }
        if ($rec.choices -ne $null -and $state -ne $null -and $state.choices -ne $null) { $state.choices | Add-Member -Force -NotePropertyName $m.Key -NotePropertyValue $rec.choices }
        $list = if ($rec.entries -ne $null) { @($rec.entries) } else { @($rec.entry) }
        foreach ($e in $list) { @{ Model = $m; Now = (ConvertTo-Ordered $e); Later = $true } }
        if ($rec.adapters -ne $null) {
            foreach ($a in @($rec.adapters)) {
                $ord = ConvertTo-Ordered $a
                if (@($script:adapters | Where-Object { [string]$_.Now["alias"] -ceq [string]$ord["alias"] -and [string]$_.Now["base"] -ceq [string]$ord["base"] }).Count -eq 0) {
                    $script:adapters += @{ Now = $ord; Later = $true }
                }
            }
        }
    }
}
function Test-PackThere($Model) { return (Test-Path -LiteralPath (Join-Path $modelsDir $Model.FileName) -PathType Leaf) }
function Test-AsideNote($Model) {
    $rec = (Get-VerifiedStore)[$Model.FileName]
    return ($rec -ne $null -and [string]$rec.check -eq "aside" -and -not (Test-PackThere $Model))
}
function Test-BadFile($Model) {
    return (-not (Test-PackThere $Model) -and @(Get-ChildItem -LiteralPath $modelsDir -Filter "$($Model.FileName).bad-*" -File -ErrorAction SilentlyContinue).Count -gt 0)
}
# A run whose models somebody chose ends the notes of the others, and -RemoveModel those of the models it names: in step 5, with the
# configuration, because a run that fails before has changed nothing. Until then begun.json has these models as "declined", so that no
# run brings one back when this one is cut off. A model that the configuration has in another folder by now needs no note.
function Test-Declined($Model) { return (@((Get-Begun).declined) -contains $Model.Key) }
function Get-Declined {      # the models with a note that this run leaves out, or an earlier one that did not finish
    $chosen = $modelsAsked -or ($modelTokens.Count -gt 0 -and -not $SkipModel)
    foreach ($m in $script:ModelCatalog) {
        if ($picks.Contains($m) -or -not (Test-AsideNote $m)) { continue }
        if ((Test-Declined $m) -or (-not $resumed -and ($chosen -or (Test-Removed $m)))) { $m }
    }
}
function Clear-AsideNotes {
    $declined = @(Get-Declined)
    $store = Get-VerifiedStore; $n = $store.Count
    foreach ($m in $script:ModelCatalog) {
        if (-not (Test-AsideNote $m)) { continue }
        $s = Get-Served $m; $elsewhere = $s -ne $null -and $s.Path -ine (Join-Path $modelsDir $m.FileName)
        if ($elsewhere -or $declined -contains $m) { $store.Remove($m.FileName) }
    }
    if ($store.Count -ne $n) { Write-VerifiedStore $store }
}
function Test-Removed($Model) {      # -RemoveModel names it, by any of its names or the one its entry has
    foreach ($tok in ($RemoveModel | ForEach-Object { $_ -split ',' } | Where-Object { $_.Trim() })) {
        if ((Get-ModelEntry $tok) -eq $Model -or @($lost | Where-Object { $_.Model -eq $Model -and $_.Now["alias"] -ieq $tok.Trim() }).Count -gt 0) { return $true }
    }
    return $false
}
# All models of the configuration have lost their packs, and nothing brings them from an old folder. (One of several that is gone was
# deleted to get rid of it.)
function Test-AllGone {
    if ($served.Count -gt 0 -or $firstRun) { return $false }
    $gone = @($lost | Where-Object { $_.Model -ne $null -and -not $_.Later })
    return ($gone.Count -gt 0 -and @($gone | Where-Object { Test-PackThere $_.Model }).Count -eq 0 -and @(Get-OldModels).Count -eq 0)
}
# 1.3.1 renamed the pack and left no note. What was checked last is then the .bad- file, and not a pack that took its place later.
function Test-AsideBefore($Model) {
    if (-not (Test-BadFile $Model)) { return $false }
    $rec = (Get-VerifiedStore)[$Model.FileName]
    if ($rec -eq $null) { return $true }
    return @(Get-ChildItem -LiteralPath $modelsDir -Filter "$($Model.FileName).bad-*" -File | Where-Object { [int64]$rec.size -eq $_.Length -and [string]$rec.mtimeUtc -eq $_.LastWriteTimeUtc.ToString("o") }).Count -gt 0
}
# The models that Enter and -NonInteractive bring back.
function Get-ModelsAgain([bool]$AllGone) {
    foreach ($m in $script:ModelCatalog) {
        if ((Get-Served $m) -ne $null) { continue }      # from another folder
        $entry = @($lost | Where-Object { $_.Model -eq $m -and -not $_.Later }).Count -gt 0
        if (((Test-AsideNote $m) -and -not (Test-Declined $m)) -or ($entry -and ($AllGone -or (Test-AsideBefore $m)))) { $m }
    }
}
function Get-AgainTag($Model) {      # for the list; "" when there is nothing to say
    $back = if ($again -contains $Model) { "; it is downloaded again" }
    if ((Test-AsideNote $Model) -or (Test-BadFile $Model)) { return " [the file was damaged and is set aside$back]" }
    if ($back) { return " [the file is gone$back]" }
    return ""
}

# How much of a model's download an earlier run left in models\: "12.0 of 18.0 GB are here", or "" when there is none.
function Get-BegunDownload($Model) {
    $have = [int64]0; $want = [int64]$Model.Size
    $part = Join-Path $modelsDir ($Model.FileName + ".part")
    if (Test-Path -LiteralPath $part -PathType Leaf) { $have = [int64](Get-Item -LiteralPath $part).Length }
    if ($Model.Kind -eq "convert" -and -not (Test-PackSize $part $Model)) {
        $have = Get-FolderBytes (Join-Path $modelsDir ".cascade3-bf16"); $want = [int64]$Model.SourceBytes
    } elseif ($Model.DeltaFile -and $have -eq 0) {
        foreach ($f in ($Model.DeltaFile + ".part"), $Model.DeltaFile) {
            $p = Join-Path $dlDir (Split-Path -Leaf $f)
            if (Test-Path -LiteralPath $p -PathType Leaf) { $have = [int64](Get-Item -LiteralPath $p).Length; $want = [int64]$Model.DeltaSize }
        }
    }
    if ($have -le 0) { return "" }
    return "{0:N1} of {1:N1} GB are here" -f ([Math]::Min($have, $want) / 1e9), ($want / 1e9)      # as the list gives the sizes
}
function Get-FolderBytes([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return [int64]0 }
    return [int64]((Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum)
}

# The choices of that run, a line for each.
function Write-Begun($Begun) {
    $names = @(Get-BegunModels $Begun | ForEach-Object {
        $here = Get-BegunDownload $_
        if (Test-PackSize (Join-Path $modelsDir $_.FileName) $_) { "$($_.Alias) (downloaded)" } elseif ($here) { "$($_.Alias) ($here)" } else { $_.Alias }
    })
    if ($names.Count -gt 0) { Write-Host "  models: $($names -join ', ')" } else { Write-Host "  models: no new one" }
    if (@($Begun.removeModel).Count -gt 0) { Write-Host "  taken out of the configuration: $(@($Begun.removeModel) -join ', ')" }
    if ($Begun.oldSettings) { Write-Host "  settings: those of the Emerald you had before" }
    if ($Begun.deskDive -ne $null) { Write-Host "  DeskDive: $(if ($Begun.deskDive) { "on" } else { "off" })" }
    if ($Begun.homeModel) { Write-Host "  home model: $($Begun.homeModel)" }
    if ($Begun.context) { Write-Host "  context: $($Begun.context)" }
    $see = @($Begun.vision.PSObject.Properties | ForEach-Object { "$($_.Name) $(if ($_.Value) { "on" } else { "off" })" })
    if ($Begun.allVision -ne $null) { $see = @(if ($Begun.allVision) { "on" } else { "off" }) }
    if ($see.Count -gt 0) { Write-Host "  image input: $($see -join ', ')" }
    if ($Begun.withVideo) { Write-Host "  video input: on" }
    if ($Begun.noHelper) { Write-Host "  helper model of Cascade-3: left out" }
    if ($Begun.diskCacheGiB) { Write-Host "  conversation cache on disk: $($Begun.diskCacheGiB) GiB per model" }
    if ($Begun.idleMinutes -ne $null) { Write-Host "  an idle model is unloaded after: $(if ($Begun.idleMinutes) { "$($Begun.idleMinutes) minutes" } else { "never" })" }
    if ($Begun.port) { Write-Host "  port: $($Begun.port)" }
    if ($Begun.resetConfig) { Write-Host "  the configuration is written anew" }
}

# Asks whether to go on, and then sets the parameters as if this run had been given them. Returns whether it goes on.
$script:skipTyped = $false      # -SkipModel was typed, in this run or the one it goes on with. $SkipModel is also set by "none" at the list
function Resume-Begun($Given) {
    $script:skipTyped = [bool]$Given["SkipModel"]
    if ($CheckModelOnHub) { return $false }
    $b = Get-Begun
    if ($b -eq $null) { return $false }
    if (@($script:ChoiceParams | Where-Object { $Given.ContainsKey($_) }).Count -gt 0) {
        Say "note" "The last run of this installer did not finish. This one follows its own options; to go on with the other, run the installer without options."
        return $false
    }
    Write-Host "The last run of this installer ($(([string]$b.at) -replace 'T', ' ')) did not finish. It was setting up:" -ForegroundColor Cyan
    Write-Begun $b
    if ($NonInteractive) { Say-Ok "going on with it" }
    elseif (-not (Read-YesNo "Go on with these choices? 'n' starts anew; what is already downloaded is kept. [Y/n]" $true)) { $script:begunDeclined = $true; Write-Host ""; return $false }
    $script:Models = @(Get-BegunModels $b | ForEach-Object { $_.Key })
    $script:begunOthers = @($script:Models | Where-Object { @($b.models) -notcontains $_ })
    foreach ($k in $script:Models) { $script:fitAsked[$k] = $true }      # it was asked, or is only warned about
    $script:RemoveModel = @($b.removeModel | Where-Object { $_ } | ForEach-Object { [string]$_ })
    $script:SkipModel = [bool]$b.skipModel -and $script:Models.Count -eq 0
    $script:skipTyped = $script:SkipModel -and $b.skipTyped -eq $true      # 1.3.1 and older did not write it: then the packs are checked
    if ($b.deskDive -ne $null) { if ($b.deskDive) { $script:DeskDive = $true } else { $script:NoDeskDive = $true } }
    if ($b.deskDiveModel) { $script:DeskDiveModel = [string]$b.deskDiveModel }
    if ($b.deskDiveMode) { $script:DeskDiveMode = [string]$b.deskDiveMode }
    if ($b.homeModel) { $script:HomeModel = [string]$b.homeModel }
    if ($b.context) { $script:Context = [string]$b.context }
    if ($b.allVision -ne $null) { if ($b.allVision) { $script:Vision = $true } else { $script:NoVision = $true } }
    foreach ($p in $b.vision.PSObject.Properties) { $askedVision[$p.Name] = [bool]$p.Value }
    if ($b.withVideo) { $script:WithVideo = $true }
    if ($b.noHelper) { $script:NoHelper = $true }
    $nDisk = ConvertTo-SafeInt64 $b.diskCacheGiB; if ($nDisk -ne $null -and $nDisk -ge 1 -and $nDisk -le 4096) { $script:DiskCacheGiB = [int]$nDisk }
    $nIdle = ConvertTo-SafeInt64 $b.idleMinutes; if ($nIdle -ne $null -and $nIdle -ge 0 -and $nIdle -le 10080) { $script:IdleMinutes = [int]$nIdle; $script:idleGiven = $true }
    $nPort = ConvertTo-SafeInt64 $b.port; if ($nPort -ne $null -and $nPort -ge 1 -and $nPort -le 65535) { $script:Port = [int]$nPort }
    if ($b.resetConfig) { $script:ResetConfig = $true }
    if ($b.oldSettings -ne $null) { $script:oldAnswer = [bool]$b.oldSettings }
    if ($b.autostart) { $script:Autostart = $true }
    if (-not $Source -and $b.source -and (Test-Path -LiteralPath $b.source)) { $script:Source = [string]$b.source; $script:ownSource = $true; if ($b.link) { $script:Link = $true } }
    if ($b.startMenuName -and -not $Given.ContainsKey("StartMenuName") -and (Test-StartMenuName ([string]$b.startMenuName))) { $script:StartMenuName = [string]$b.startMenuName }
    Write-Host ""
    return $true
}

# Writes this run's choices down. A run that only repairs has none; one that sets something without adding a model (-SkipModel
# -Port 8090) leaves the record of a download that was cut off alone, also when it has finished.
$script:ownRecord = $false
function Save-Begun($Given) {
    if ($DryRun) { return }
    $chosen = @($script:ChoiceParams | Where-Object { $_ -ne "SkipModel" -and $Given.ContainsKey($_) }).Count -gt 0 -and (Get-Begun) -eq $null
    $script:ownRecord = $modelsAsked -or $resumed -or $chosen -or $picks.Count -gt 0
    $declined = @(Get-Declined | ForEach-Object { $_.Key })
    if (-not $script:ownRecord) {
        if ($declined.Count -eq 0) { return }      # else -RemoveModel beside the record of another run: that one is not to bring the model back
        $b = ConvertTo-Ordered (Get-Begun); $b["declined"] = $declined
        [IO.File]::WriteAllText($script:BegunPath, (ConvertTo-PlainJson $b) + "`r`n")
        return
    }
    $see = [ordered]@{}; foreach ($k in $askedVision.Keys) { $see[$k] = [bool]$askedVision[$k] }
    $record = [ordered]@{
        version       = 1
        at            = (Get-Date).ToString("s")
        models        = @($picks | Where-Object { $begunOthers -notcontains $_.Key } | ForEach-Object { $_.Key })
        brought       = @($begunOthers)
        removeModel   = @($RemoveModel | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
        skipModel     = [bool]$SkipModel
        deskDive      = $(if ($deskDiveAsked -or $DeskDive -or $NoDeskDive) { [bool]$enableDeskDive } else { $null })
        skipTyped     = [bool]$script:skipTyped
        declined      = $declined
        deskDiveModel = $(if ($enableDeskDive) { $DeskDiveModel } else { "" })
        deskDiveMode  = $(if ($enableDeskDive) { $DeskDiveMode } else { "" })
        homeModel     = $(if ($homeChosen -and $homeItem -ne $null) { Get-ServedName $homeItem } else { "" })
        context       = $Context
        allVision     = $(if ($Vision) { $true } elseif ($NoVision) { $false } else { $null })
        vision        = $see
        withVideo     = [bool]$WithVideo
        noHelper      = [bool]$NoHelper
        diskCacheGiB  = [int]$DiskCacheGiB
        idleMinutes   = $(if ($idle.Given) { [int]$idle.Minutes } else { $null })
        port          = $(if ($script:forcePort) { [int]$script:serverPort } elseif ($Port) { [int]$Port } else { 0 })
        resetConfig   = [bool]$ResetConfig
        oldSettings   = $script:oldAnswer      # install-old.ps1; $null: there was no question
        autostart     = [bool]$Autostart
        startMenuName = $StartMenuName
        source        = $(if ($Source) { (Resolve-Path -LiteralPath $Source).ProviderPath } else { "" })
        link          = [bool]$Link
    }
    [void][IO.Directory]::CreateDirectory($script:StateDir)
    [IO.File]::WriteAllText($script:BegunPath, (ConvertTo-PlainJson $record) + "`r`n")
}
function Remove-Begun { if ($script:ownRecord -and (Test-Path -LiteralPath $script:BegunPath)) { Remove-Item -LiteralPath $script:BegunPath -Force } }

# Step 1: what earlier runs left in models\ that this one does not use. It can be 60 GB, and only the uninstaller names it.
function Show-Leftovers {
    if (-not (Test-Path -LiteralPath $modelsDir)) { return }
    $used = @($picks | ForEach-Object { $_.FileName + ".part" }); $c3 = $null
    foreach ($m in $script:ModelCatalog) { if ($m.Kind -eq "convert") { $c3 = $m } }
    $left = @()
    foreach ($f in (Get-ChildItem -LiteralPath $modelsDir -File -Force -ErrorAction SilentlyContinue)) {
        if ($f.Name -notmatch '\.part$|\.copying$|\.converting|\.bad-|\.other-' -or $f.Length -lt 100MB -or $used -contains $f.Name) { continue }
        if ($f.Name -match '\.converting' -and $picks.Contains($c3)) { continue }
        if ($f.Name -like "*.helper.copying") { continue }      # install-helper.ps1 deletes it
        $left += "$($f.Name) ($(Format-GB $f.Length))"
    }
    if (-not $picks.Contains($c3)) {
        $bytes = Get-FolderBytes (Join-Path $modelsDir ".cascade3-bf16")
        if ($bytes -ge 100MB) { $left += ".cascade3-bf16 ($(Format-GB $bytes), the begun download of $($c3.Alias))" }
    }
    if ($left.Count -eq 0) { return }
    Say "note" "left in models\ by earlier runs and not used by this one: $($left -join ', '). A begun download (.part) goes on when you pick its model; what you do not want you can delete."
}
