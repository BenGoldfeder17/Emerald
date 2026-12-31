# install-old.ps1 - the settings of the Emerald that this one replaces. Dot-sourced by install.ps1 after install-shortcuts.ps1;
# ASCII only, Windows PowerShell 5.1.
#
# An update into a new folder finds the old one through -Source or the Start Menu. From there come basalt_config.json, the record of
# what its installer had written into it (.emerald\basalt_config.generated.json), that installer's choices (.emerald\install.json)
# and deskdive.toml. With the record, install.ps1's three-way rule works as after an update in place: what differs from it is yours
# and is kept, the rest gets this version's values. Nothing in the old folder is changed.
# It reads install.ps1's variables, and sets $current, $generated, $state, and $Source and $Link when it found the folder itself.
$script:oldFolder = ""; $script:oldByMenu = $false      # the old folder, and whether the Start Menu named it (not -Source)
$script:oldAnswer = $null      # whether its settings come along; $null: not asked (install-resume.ps1 keeps the answer)
$script:tookOld = $false
$script:oldBroken = $false     # its basalt_config.json cannot be read
$script:oldEntries = @()       # entries of the old file for models that a later run adds
$script:oldAdapters = @()      # and for adapters on those
$script:oldInstead = $false    # its settings take the place of those this folder has
$script:oldToml = $false       # $tomlText is the text of its deskdive.toml

# Settings of earlier versions that are none any more; the server ignores them with a warning (REMOVED_SETTINGS in serve\config.py).
$script:GoneSettings = "relaxed-drafting", "dump-final-r", "control-vector", "control-vector-scaled", "control-vector-layer-range", "cvec-mode", "cvec-dir"
# Settings that name a file or a folder, but the model itself (data\flags.toml; tools\test_installer_settings.py compares both lists).
$script:PathSettings = "image-dir", "vision-exe", "tokenizer", "totals-file", "tokens-file", "ple-file", "kv-disk", "conversation-cache-dir", "draft-vocab",
    "expert-profile", "expert-profile-save", "adapter", "loop-adapter", "shared-expert-arena", "trace-dir", "draft-log", "dump-residual", "dump-routing", "dump-mixed", "ppl-base", "ppl-out",
    "diag-dump", "diag-gpu-ref", "diag-gpu-trace", "diag-logits", "image", "spec-oracle"

function Copy-Config($Cfg) { return (ConvertTo-Ordered ((ConvertTo-PlainJson $Cfg) | ConvertFrom-Json)) }
function Get-Groups($Cfg) { $Cfg["engine"]; $Cfg["server"]; foreach ($e in $Cfg["models"]) { $e } }

# ---------------------------------------------------------------- a file that nobody changed
# The Qwen4 preset, which archives before 1.3.2 held as basalt_config.json: 1.0.0's and 1.2.0's by the SHA-256 of what follows, that of
# 1.3.0 and 1.3.1 is still the shipped one. "network-control" is left out: it is there to be changed, and 1.3.0's file did not have it.
$script:ShippedBefore = "e6e2b390129a0b72a18781c334fd1aa350f42e570fbaf3ab26c9cf87e89b2deb", "a04b0a8330bd2ca5133acd80d7b724f4ea76c5a428e609e992fbd85a4f21b099"
function Get-ShippedText($Cfg) {
    $srv = [ordered]@{}; foreach ($k in $Cfg["server"].Keys) { if ($k -ne "network-control") { $srv[$k] = $Cfg["server"][$k] } }
    return (ConvertTo-PlainJson ([ordered]@{ models = $Cfg["models"]; engine = $Cfg["engine"]; server = $srv }))
}
function Get-TextHash([string]$Text) {
    $h = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($h.ComputeHash([Text.Encoding]::UTF8.GetBytes($Text))) -replace "-", "").ToLowerInvariant() } finally { $h.Dispose() }
}
function Test-Shipped($Cfg) {
    $text = Get-ShippedText $Cfg
    return ($script:ShippedBefore -contains (Get-TextHash $text)) -or ((Test-Path -LiteralPath $shippedCfg) -and $text -ceq (Get-ShippedText (Read-Config $shippedCfg)))
}
# Takes out what is no setting any more, and says so.
function Remove-GoneSettings($Cfg) {
    $gone = @(foreach ($g in (Get-Groups $Cfg)) { foreach ($k in @($g.Keys)) { if ($script:GoneSettings -contains $k) { $g.Remove($k); $k } } }) | Select-Object -Unique
    if (-not $gone) { return }
    $how = if (@($gone) -match "vec") { " docs\configuration\adapters.md says what takes the place of a control vector." }
    Say-Warn "no longer a setting of Emerald, and left out of basalt_config.json: $(@($gone) -join ', ').$how"
}

# ---------------------------------------------------------------- the old folder
function Test-PeFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        $fs = [IO.File]::Open($Path, "Open", "Read", "ReadWrite, Delete")
        try {
            $b = New-Object byte[] 4096; $n = $fs.Read($b, 0, $b.Length)
            if ($n -lt 64 -or $b[0] -ne 0x4D -or $b[1] -ne 0x5A) { return $false }
            $pe = [BitConverter]::ToInt32($b, 60)
            if ($pe -lt 0 -or $pe + 4 -gt $n) { return $false }
            return ($b[$pe] -eq 0x50 -and $b[$pe + 1] -eq 0x45 -and $b[$pe + 2] -eq 0 -and $b[$pe + 3] -eq 0)
        } finally { $fs.Close() }
    } catch { return $false }
}
function Test-OldFolder([string]$Path) {
    if (-not $Path -or $Path.StartsWith("\\")) { return $false }
    if (-not (Test-Path -LiteralPath (Join-Path $Path "basalt_config.json") -PathType Leaf)) { return $false }
    if (-not (Test-PeFile (Join-Path $Path "bin\basalt.exe"))) { return $false }
    $realPath = (Get-RealFolder $Path).TrimEnd('\'); $realRoot = (Get-RealFolder $root).TrimEnd('\')
    return ($Path.TrimEnd('\') -ine $root.TrimEnd('\') -and $realPath -ine $realRoot -and -not (Test-SameFile (Join-Path $Path "installer\common.ps1") (Join-Path $PSScriptRoot "common.ps1")))
}
# 1.0.0 and 1.1.0 left no record beside basalt_config.json, so it can only be used as it is.
function Show-NoRecord([string]$File) {
    Say "note" "$File does not come along: beside it is no record of what its installer had written, so nobody can tell your changes from the settings of that version. To use the file as it is, stop this run, copy it to $root and run the installer again."
}
# An Emerald whose settings stay behind because Test-OldFolder does not take it for one: says so and why. A folder of packs alone has none.
function Show-NotOld([string]$Path) {
    $file = Join-Path $Path "basalt_config.json"; $exe = Join-Path $Path "bin\basalt.exe"
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { return }
    if (-not (Test-Path -LiteralPath (Join-Path $Path ".emerald\basalt_config.generated.json") -PathType Leaf)) {      # its program would not help
        if (-not $Path.StartsWith("\\") -and (Test-PeFile $exe)) { return }      # this folder itself
        try { if ((Test-Path -LiteralPath $cfgPath) -and -not (Test-Shipped (Read-Config $cfgPath))) { return } } catch { return }      # this folder has its own
        try { if (-not (Test-Shipped (Read-Config $file))) { Show-NoRecord $file } }
        catch { Say "note" "the settings of $Path do not come along: its basalt_config.json cannot be read" }
        return
    }
    $again = Get-InstallCommand "-Source $(Format-CommandPath (Join-Path $Path "models")) -Link"
    if ($Path.StartsWith("\\")) { $why = "it is on a network share. To take them, copy that folder to a drive of this computer and run this with the copy's name: $(Get-InstallCommand '-Source "C:\the copy\models" -Link')" }
    elseif (-not (Test-PeFile $exe)) {
        $what = if (Test-Path -LiteralPath $exe) { "is not a program, or cannot be read" } else { "is not there; it was deleted, or a virus scanner took it away" }
        $why = "$exe $what. To take them, put the file back from the download of that version and run the installer again: $again"
    } else { return }      # this folder itself
    Say "note" "the settings of $Path do not come along: $why"
}
# -Source names it, its folder models or a pack in that; else a run that installed no model here, and took the Start Menu over, noted
# it in install.json with the answer about its settings; else the Start Menu, when "Start Emerald" is still another folder's.
function Find-OldFolder {
    $noted = if ($state -ne $null -and -not (Test-Path -LiteralPath $generatedPath)) { ([string]$state.oldFolder).TrimEnd('\') } else { "" }
    if ($Source) {
        $p = (Resolve-Path -LiteralPath $Source).ProviderPath.TrimEnd('\')
        $candidates = @()
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            $parent = [IO.Path]::GetDirectoryName($p)
            if ($parent -and [IO.Path]::GetFileName($parent) -ieq "models") {
                $grand = [IO.Path]::GetDirectoryName($parent)
                if ($grand) { $candidates += $grand }
            }
        } else {
            $candidates += $p
            if ([IO.Path]::GetFileName($p) -ieq "models") {
                $parent = [IO.Path]::GetDirectoryName($p)
                if ($parent) { $candidates += $parent }
            }
        }
        foreach ($cand in $candidates) {
            if (Test-OldFolder $cand) { if ($cand -ieq $noted -and $state.oldSettings) { $script:oldAnswer = $true }; return $cand }
            Show-NotOld $cand
        }
    }
    if ($noted) {
        if ($oldAnswer -eq $null -and $state.oldSettings -ne $null) { $script:oldAnswer = [bool]$state.oldSettings }
        if (Test-OldFolder $noted) { $script:oldByMenu = $true; return $noted }
    }
    $o = Get-LnkOwner (Join-Path (Join-Path ([Environment]::GetFolderPath("Programs")) $StartMenuName) "Start Emerald.lnk")
    if ($o.Kind -ne "other" -or $o.Away) { return "" }
    if (-not (Test-OldFolder $o.Folder)) { if (-not $Source -and -not (Test-Path -LiteralPath $generatedPath)) { Show-NotOld $o.Folder }; return "" }
    $script:oldByMenu = $true
    return $o.Folder
}
# Before the models are chosen: the Start Menu knows of an Emerald whose folder was renamed or moved, so that nobody can find it.
# With this folder's own name that is one whose files are gone from here, because this version was unzipped in its place.
function Show-OldGone {
    if ($oldFolder -or $ResetConfig -or $resumed -or $current -ne $null -or $generated -ne $null -or $state -ne $null) { return }
    $o = Get-LnkOwner (Join-Path (Join-Path ([Environment]::GetFolderPath("Programs")) $StartMenuName) "Start Emerald.lnk")
    if ($o.Kind -eq "own") { $what = "An Emerald was installed in this folder before, and its files are not here any more." }
    elseif ($o.Kind -eq "gone" -or $o.Away) { $what = "The Start Menu names an Emerald in $($o.Folder), which is not there now." }
    else { return }
    Say "note" "$what If you renamed or moved that folder, its settings and models can still come along, instead of new settings and a new download: $(if ($NonInteractive) { "run" } else { "type quit at the next question and run" }) this with the folder's present name: $(Get-InstallCommand '-Source "C:\the old folder\models" -Link')"
}
# Its packs serve whatever becomes of its settings: without -Source they are linked from there, not downloaded again.
function Use-OldPacks {
    if ($Source -or -not (Test-Path -LiteralPath (Join-Path $oldFolder "models"))) { return }
    $script:Source = Join-Path $oldFolder "models"; $script:Link = $true; $script:ownSource = $true
}
function Test-InOldFolder($Model) {
    $f = if ($oldFolder) { Find-SourcePack $Model }
    return [bool]($f -and $f.StartsWith($oldFolder + "\", [StringComparison]::OrdinalIgnoreCase) -and (Test-PackSize $f $Model))
}
# Get-PackState of a pack in models\. It can be the old Emerald's own file, through a link: what the old one has checked (same size
# and time, a pinned SHA-256) is not read again. A copy is: it keeps the time, and can go bad on the way.
function Get-KnownState([string]$Dest, $Model) {
    $now = Get-PackState $Dest $Model
    $notes = if ($oldFolder) { Join-Path $oldFolder ".emerald\models.verified.json" }
    if ($now -or -not $notes -or (Get-PackState $Dest $Model $notes) -ne "verified" -or -not (Test-SameFile (Join-Path $oldFolder "models\$($Model.FileName)") $Dest)) { return $now }
    if (-not $DryRun) { Save-VerifiedStamp $Dest ([string](Get-VerifiedStore $notes)[$Model.FileName].sha256) }
    return "verified"
}
function Test-OldDamaged($Model) {
    if (-not $oldFolder -or (Find-SourcePack $Model)) { return $false }
    return ([string]$script:sourceBad).StartsWith($oldFolder + "\", [StringComparison]::OrdinalIgnoreCase)
}
function Read-OldRecord { try { return (Read-Config (Join-Path $oldFolder ".emerald\basalt_config.generated.json")) } catch { return $null } }
function Read-OldState { try { return (Repair-State ([IO.File]::ReadAllText((Join-Path $oldFolder ".emerald\install.json")) | ConvertFrom-Json)) } catch { return $null } }
# An install.json, the old folder's or this one's, without numbers that are none: as if nothing had been chosen there.
function Repair-State($State) {
    if ($State -eq $null) { return $null }
    foreach ($k in "diskCacheGiB", "diskCacheAutoGiB", "diskCacheAutoModels", "idleMinutes") {
        if ($State.PSObject.Properties.Name -notcontains $k) { continue }
        $v = $State.$k
        if ($v -eq $null -or "$v" -eq "") { continue }
        $n = ConvertTo-SafeInt64 $v
        if ($n -eq $null -or $n -lt 0 -or $n -gt [int]::MaxValue) { $State.PSObject.Properties.Remove($k) }
    }
    return $State
}
# The unreadable basalt_config.json of this folder is only a copy of the old folder's.
function Test-OldCopy {
    try { return ($oldFolder -and [IO.File]::ReadAllText($cfgPath) -ceq [IO.File]::ReadAllText((Join-Path $oldFolder "basalt_config.json"))) } catch { return $false }
}

function Find-Entry($Cfg, [string]$Model) { $leaf = ($Model -split '[\\/]')[-1]; foreach ($e in $Cfg["models"]) { if ((([string]$e["model"]) -split '[\\/]')[-1] -ieq $leaf) { return $e } }; return $null }
function Get-ChangedKeys($Now, $Was) {
    foreach ($k in $Now.Keys) { if (-not $Was.Contains($k) -or (ConvertTo-PlainJson $Was[$k]) -cne (ConvertTo-PlainJson $Now[$k])) { $k } }
    foreach ($k in $Was.Keys) { if (-not $Now.Contains($k)) { "$k (taken out)" } }
}
# What the user changed there, by name only: "port, network-control, max-running of Muse-Glimmer-1.5-30B".
function Get-OwnChanges($Cfg, $Was) {
    Get-ChangedKeys $Cfg["server"] $Was["server"]
    Get-ChangedKeys $Cfg["engine"] $Was["engine"]
    foreach ($e in $Cfg["models"]) {
        $name = if ($e["alias"]) { $e["alias"] } else { ([string]$e["model"] -split '[\\/]')[-1] }
        $w = Find-Entry $Was ([string]$e["model"])
        if ($w -eq $null) { "the entry $name" } else { Get-ChangedKeys $e $w | ForEach-Object { "$_ of $name" } }
    }
}

# The Start Menu folder that the record $From names, unless this run was given one. Earlier versions took names that are none.
function Use-MenuName($Name, [string]$From, $Given) {
    if (-not $Name -or $Given.ContainsKey("StartMenuName")) { return }
    if (Test-StartMenuName ([string]$Name)) { $script:StartMenuName = [string]$Name; return }
    Say-Warn "the Start Menu folder '$Name' (startMenuName in $From) is not a valid folder name: it has to be a single folder. The shortcuts go into '$StartMenuName' instead. Those that an earlier version made in '$Name' stay; delete them there."
}

# Whether the server and the engine take this value: they get the text of the JSON. A port is read by Python's int(), the seconds of
# idle-unload by its float(), the others by the engine, in plain digits. false leaves a setting of the engine out, which is off (or its
# default); for the others it is an error.
function Test-NumberTaken([string]$Key, $Value) {
    if ($Value -is [bool]) { return ($Key -notlike "*port" -and $Key -ne "idle-unload" -and -not $Value) }
    $t = if ($Value -is [string]) { $Value } else { ConvertTo-PlainJson $Value }
    if ($Key -eq "idle-unload") { return ($t -match '^\s*\+?(([0-9]+(_[0-9]+)*\.?[0-9]*|\.[0-9]+)(e[+-]?[0-9]+)?|inf|infinity)\s*$') }
    if ($Key -like "*port") { return ($t -match '^\s*\+?[0-9]+(_[0-9]+)*\s*$' -and [double]($t -replace '[\s+_]') -le 65535) }
    return ($t -match '^[0-9]+$' -and [double]$t -le $(if ($Key -eq "max-context") { [int64]::MaxValue } else { [int64]::MaxValue / 1MB }))
}
# A number that is none would stop this installer later on, and does not let Emerald start: back to what its installer had set. What
# comes of it is said in step 5 (Show-BadNumbers), when it is known. $EntriesOnly: nothing else of this file is used.
$script:badNumbers = @()
function Repair-Numbers($Cfg, $Was, [switch]$EntriesOnly) {
    foreach ($g in (Get-Groups $Cfg)) {
        $w = if ($Was -eq $null) { $null } elseif ($g.Contains("model")) { Find-Entry $Was ([string]$g["model"]) } elseif ($g -eq $Cfg["server"]) { $Was["server"] } else { $Was["engine"] }
        foreach ($k in "port", "web-port", "max-context", "idle-unload", "conversation-cache-mib", $script:DiskKey) {
            if (-not $g.Contains($k)) { continue }
            if (Test-NumberTaken $k $g[$k]) {
                if ($k -like "*port" -and [string]$g[$k] -match '[\s+_]') { $g[$k] = [int]($g[$k] -replace '[\s+_]') }      # "+8099", which only Python reads
                continue
            }
            if ($w -ne $null -and $w.Contains($k)) { $g[$k] = $w[$k] } else { $g.Remove($k) }
            $in = if ($g -eq $Cfg["server"]) { "server" } elseif ($g -eq $Cfg["engine"]) { "engine" } else { "" }
            if (-not $in -or -not $EntriesOnly) { $script:badNumbers += @{ Key = $k; In = $in; Entry = $g; Old = $Cfg -ne $script:current } }
        }
    }
}
function Show-BadNumbers($Final) {
    foreach ($old in $true, $false) {
        $said = @(foreach ($b in @($badNumbers | Where-Object { $_.Old -eq $old })) {
            $now = if ($b.In) { $Final[$b.In] }
                   elseif ($b.Entry["model"]) { Find-Entry @{ models = @($Final["models"] | Where-Object { $_["alias"] -eq $b.Entry["alias"] }) + @($Final["models"]) } ([string]$b.Entry["model"]) }
                   else { $Final["models"] | Where-Object { $_["base"] -and $_["alias"] -eq $b.Entry["alias"] } | Select-Object -First 1 }
            if ($now -eq $null) { continue }      # the entry of a model that is not here
            $of = if (-not $b.In) { " of $(if ($now["alias"]) { $now["alias"] } else { ([string]$now["model"] -split '[\\/]')[-1] })" }
            "$($b.Key)$of $(if ($now.Contains($b.Key)) { "(replaced by the value $(ConvertTo-PlainJson $now[$b.Key]))" } else { "(left out)" })"
        })
        if ($said.Count -gt 0) { Say-Warn "not a number that can be used in $(if ($old) { "the old " })basalt_config.json: $(@($said | Select-Object -Unique) -join ', ')" }
    }
}

# ---- paths. A relative one meant the old folder. What came with the download is here too; anything else stays where it is, and the
# setting names it in full.
function Get-OldPath([string]$Value) {
    try {
        if ($Value.StartsWith("~")) { return [IO.Path]::GetFullPath($env:USERPROFILE + $Value.Substring(1)) }
        return [IO.Path]::GetFullPath([IO.Path]::Combine($oldFolder, $Value))
    } catch { return "" }
}
function Convert-OldPath($Value) {
    if ($Value -is [string] -and $Value.Trim()) {
        $full = Get-OldPath $Value
        if (-not $full -or -not (Test-Path -LiteralPath $full)) { return $Value }      # "auto", "off", or a folder that was never made
        $relative = -not $Value.StartsWith("~") -and -not [IO.Path]::IsPathRooted($Value)
        if ($relative -and (Test-Path -LiteralPath (Join-Path $root $Value))) { return $Value }
        if ($full.StartsWith($oldFolder + "\", [StringComparison]::OrdinalIgnoreCase)) { $script:staying += $full }
        if ($relative) { return $full }
        return $Value
    }
    if ($Value -is [Collections.IDictionary]) { if ($Value["file"]) { $Value["file"] = Convert-OldPath $Value["file"] }; return $Value }      # an adapter with its strength
    if ($Value -is [Collections.IList]) { for ($i = 0; $i -lt $Value.Count; $i++) { $Value[$i] = Convert-OldPath $Value[$i] }; return ,$Value }
    return $Value
}
function Move-OldPaths($Cfg) {
    $script:staying = @()
    foreach ($e in $Cfg["models"]) {
        if (Test-AdapterEntry $e) { continue }
        $m = Get-ModelByFile ([string]$e["model"]); $full = Get-OldPath ([string]$e["model"])
        # one of ours in the old models\: it is picked anew, and gets this entry back (Add-Picks)
        if ($m -ne $null -and $full -and [IO.Path]::GetDirectoryName($full) -ieq (Join-Path $oldFolder "models")) { $e["model"] = "models/" + $m.FileName }
        else { $e["model"] = Convert-OldPath $e["model"] }
    }
    foreach ($g in (Get-Groups $Cfg)) { foreach ($k in @($g.Keys)) { if ($script:PathSettings -contains $k) { $g[$k] = Convert-OldPath $g[$k] } } }
}

# ---------------------------------------------------------------- taking the settings along
function Use-OldSettings($Given) {
    if ($ResetConfig) { return }
    if (-not $oldFolder) {
        if ($oldAnswer) { Say-Warn "the Emerald whose settings were to come along is not there any more, so this one starts with new ones" }
        return
    }
    if ($generated -ne $null) { if ($current -ne $null -and -not (Use-OldInstead $Given)) { Add-OldEntries }; return }      # this folder is installed already
    $there = Join-Path $oldFolder "basalt_config.json"; $quiet = $oldByMenu -and $NonInteractive -and $oldAnswer -eq $null
    if (-not $quiet) { Use-OldPacks }      # also when the settings stay behind
    $mine = $current -ne $null -and -not (Test-Shipped $current)      # somebody put this file here: the old one's, or one of their own
    try { $c = Read-Config $there }
    catch {
        $script:oldBroken = -not $mine
        if (-not $mine -and -not $quiet) { Say-Warn "$there cannot be read: $($_.Exception.Message.TrimEnd(".")). Its settings do not come along, and this Emerald starts with new ones. Make the changes you had there again when this run is done." }
        return
    }
    if ($mine -and (ConvertTo-PlainJson $current) -cne (ConvertTo-PlainJson $c)) {
        if (-not $quiet) { Say-Ok "basalt_config.json in this folder is not the one of ${oldFolder}: it is kept, and everything in it counts as yours" }
        return
    }
    $was = Read-OldRecord
    if ($was -eq $null) {      # 1.0.0 and 1.1.0 left none
        if (-not $mine -and -not $quiet -and -not (Test-Shipped $c)) { Show-NoRecord $there }
        return
    }
    if ($mine) { Say-Ok "basalt_config.json is the one of ${oldFolder}: what you changed is kept, what its installer had set gets this version's values" }
    elseif ($oldAnswer -eq $false -or $quiet) { return }
    else {
        $own = @(Get-OwnChanges $c $was)
        $what = if ($own.Count -gt 0) { "Changed there by you: $($own -join ', ')." } else { "You changed nothing in its basalt_config.json by hand." }
        if ($oldAnswer -or $NonInteractive) { Say-Ok "your settings come along from $oldFolder. $what$(if (-not $oldAnswer) { " For new ones instead: -ResetConfig." })" }
        else {
            Write-Host "There is an Emerald in $oldFolder." -ForegroundColor Cyan
            Write-Host "  $what"
            Write-Host "  What you chose in its installer comes along as well (context, image input, DeskDive ...). Nothing is changed there."
            $script:oldAnswer = Read-YesNo "Take your settings from ${oldFolder}? [Y/n]" $true
            Write-Host ""
            if (-not $oldAnswer) { return }
        }
    }
    Set-OldSettings $c $was $Given
}
function Set-OldSettings($c, $was, $Given) {
    Repair-Numbers $c $was
    Move-OldPaths $c
    if ($staying.Count -gt 0) { Say "note" "Emerald goes on using these from the old folder, so keep them: $(@($staying | Select-Object -Unique) -join ', '). To delete that folder, move them first and change their paths in basalt_config.json." }
    $script:current = $c; $script:generated = $was; $script:tookOld = $true; $script:oldAnswer = $true
    $s = Read-OldState
    if ($s -ne $null) {
        $script:state = $s
        if (-not $resumed) { Use-MenuName $s.startMenuName "$oldFolder\.emerald\install.json" $Given }
    }
}
# -Source names an old Emerald, and this folder is installed already with settings that are not from there. They are replaced only
# when somebody says so. What this folder serves and the old one did not stays. Returns whether the old settings are taken.
function Use-OldInstead($Given) {
    # A yes from before the question below is that of a run that was cut off (install-resume.ps1). Perhaps it had written the settings,
    # and nothing yet of the choices and deskdive.toml: all of it is taken again.
    if (($oldByMenu -and -not $oldAnswer) -or $oldAnswer -eq $false -or [string]$state.settingsFrom -ieq $oldFolder) { return $false }
    $c = $null; $was = Read-OldRecord
    try { $c = Read-Config (Join-Path $oldFolder "basalt_config.json") } catch { }
    if (-not $oldAnswer -and $c -ne $null -and (ConvertTo-PlainJson $c) -ceq (ConvertTo-PlainJson $current)) { return $false }
    if ($c -eq $null -or $was -eq $null) {
        Say "note" "the settings of $oldFolder do not come along: this folder has its own, and $(if ($c -eq $null) { "the old basalt_config.json cannot be read" } else { "beside the old basalt_config.json is no record of what its installer had written" })."
        return $false
    }
    if (-not $oldAnswer) {
        if ($NonInteractive) {
            Say "note" "the settings of $oldFolder do not come along: this folder is installed already and has its own. To take the old ones in their place, run the same command without -NonInteractive and answer y."
            return $false
        }
        $own = @(Get-OwnChanges $c $was)
        Write-Host "This Emerald is installed already and has settings of its own, not those of $oldFolder." -ForegroundColor Cyan
        Write-Host "  $(if ($own.Count -gt 0) { "Changed there by you: $($own -join ', ')." } else { "You changed nothing in its basalt_config.json by hand." })"
        Write-Host "  With y they take the place of this folder's. Its basalt_config.json and deskdive.toml are kept as .bak files, and its models stay."
        $script:oldAnswer = Read-YesNo "Take the settings from $oldFolder instead? [y/N]" $false
        Write-Host ""
        if (-not $oldAnswer) { return $false }
    }
    $script:oldInstead = $true
    $here = $current; $hereWas = $generated; $hereState = $state; $menu = $StartMenuName
    Set-OldSettings $c $was $Given
    $script:StartMenuName = $menu
    $names = @($current["models"] | ForEach-Object { [string]$_["alias"] })
    foreach ($e in $here["models"]) {
        if (Test-AdapterEntry $e) { if ($names -cnotcontains [string]$e["alias"]) { [void]$current["models"].Add($e) }; continue }
        if ((Find-Entry $current ([string]$e["model"])) -ne $null) { continue }
        [void]$current["models"].Add($e)
        $w = Find-Entry $hereWas ([string]$e["model"]); if ($w -ne $null) { [void]$generated["models"].Add($w) }
        $m = Get-ModelByFile ([string]$e["model"])
        if ($m -ne $null -and $hereState.choices.($m.Key) -ne $null -and $state.choices -ne $null) { $state.choices | Add-Member -Force -NotePropertyName $m.Key -NotePropertyValue $hereState.choices.($m.Key) }
    }
    return $true
}
# A later run that brings another model from the same old folder: its entry and what was chosen for it come along too.
function Add-OldEntries {
    if ($oldByMenu -or [string]$state.settingsFrom -ine $oldFolder) { return }
    try { $c = Read-Config (Join-Path $oldFolder "basalt_config.json") } catch { return }
    $was = Read-OldRecord; $s = Read-OldState
    if ($was -eq $null) { return }
    Repair-Numbers $c $was -EntriesOnly
    foreach ($e in $c["models"]) {
        if (Test-AdapterEntry $e) { continue }
        $m = Get-ModelByFile ([string]$e["model"]); $full = Get-OldPath ([string]$e["model"])
        if ($m -ne $null -and $full -and [IO.Path]::GetDirectoryName($full) -ieq (Join-Path $oldFolder "models")) { $e["model"] = "models/" + $m.FileName }
        if ($m -eq $null -or $e["model"] -cne "models/$($m.FileName)" -or (Find-Entry $current $m.FileName) -ne $null) { continue }
        foreach ($k in $script:GoneSettings) { $e.Remove($k) }
        $script:staying = @()
        foreach ($k in @($e.Keys)) { if ($script:PathSettings -contains $k) { $e[$k] = Convert-OldPath $e[$k] } }
        $script:oldEntries += @{ Model = $m; Now = $e; Later = $true; Staying = @($script:staying) }
        $w = Find-Entry $was $m.FileName
        if ($w -ne $null -and (Find-Entry $generated $m.FileName) -eq $null) { [void]$generated["models"].Add($w) }
        if ($state.choices -ne $null -and $s -ne $null -and $s.choices.($m.Key) -ne $null) { $state.choices | Add-Member -Force -NotePropertyName $m.Key -NotePropertyValue $s.choices.($m.Key) }
    }
    $names = @($oldEntries | ForEach-Object { [string]$_.Now["alias"] })
    foreach ($e in $c["models"]) {
        if ((Test-AdapterEntry $e) -and $names -ccontains [string]$e["base"]) {
            $script:staying = @()
            foreach ($k in @($e.Keys)) { if ($script:PathSettings -contains $k) { $e[$k] = Convert-OldPath $e[$k] } }
            $script:oldAdapters += @{ Now = $e; Later = $true; Staying = @($script:staying) }
        }
    }
}
# Notes any files in the old folder that newly added models or adapters still refer to.
function Show-AddedOldStaying {
    $used = @()
    foreach ($o in $oldEntries) { if ($o.Staying -and (Get-Served $o.Model) -ne $null) { $used += $o.Staying } }
    foreach ($a in $oldAdapters) {
        if ($a.Staying -and @($adapters | Where-Object { [object]::ReferenceEquals($_, $a.Now) }).Count -gt 0) { $used += $a.Staying }
    }
    if ($used.Count -gt 0) {
        Say "note" "Emerald goes on using these from the old folder, so keep them: $(@($used | Select-Object -Unique) -join ', '). To delete that folder, move them first and change their paths in basalt_config.json."
    }
}
# The models the old folder serves whose packs are in -Source: what Enter takes, and -NonInteractive without -Models. One whose pack
# there is damaged is downloaded. When the old file cannot be read, every good pack that is there.
function Get-OldModels {
    if (-not $tookOld -and -not $oldBroken) { return }
    foreach ($m in $script:ModelCatalog) {
        if ($tookOld -and @($lost | Where-Object { $_.Model -eq $m }).Count -eq 0) { continue }
        $f = Find-SourcePack $m
        if (($f -and (Test-PackSize $f $m)) -or ($tookOld -and ($f -or $script:sourceBad))) { $m }
    }
}
# After the choice: a model of the old folder that this one does not get.
function Write-OldLeft($Lost) {
    if ($Lost.Model -eq $null -or -not (Test-Path -LiteralPath (Join-Path $oldFolder "models\$($Lost.Model.FileName)"))) { return $false }
    $from = if ($Source) { " -Source $(Format-CommandPath ((Resolve-Path -LiteralPath $Source).ProviderPath))$(if ($Link) { " -Link" })" } else { "" }
    Say "note" "$($Lost.Model.Alias) is served in $oldFolder and not here. To bring it along, before you delete that folder: $(Get-InstallCommand "-Models $($Lost.Model.Key)$from")"
    return $true
}
# For install.json while no model is installed here: the old folder, for the run that installs the first one.
function Get-NotedFolder {
    if ($ResetConfig -or $served.Count -gt 0) { return "" }
    return $(if ($oldFolder) { $oldFolder } else { [string]$state.oldFolder })
}
# For install.json: the folder whose settings this one has, so that a later run can bring another of its models with them.
function Get-SettingsFrom {
    if ($ResetConfig -or ($tookOld -and $served.Count -eq 0)) { return "" }
    return $(if ($tookOld) { $oldFolder } else { [string]$state.settingsFrom })
}
# FFmpeg's libraries were in the old bin\: they are fetched for this folder too, when a model here reads video.
function Use-OldVideo {
    if (-not $tookOld -or $WithVideo -or $NoVision -or $script:videoAsked -or (Get-OwnFFmpeg).Files.Count -gt 0) { return }
    if (-not (Test-Path -LiteralPath (Join-Path $oldFolder ".emerald\ffmpeg.json")) -or @(Get-ChildItem -LiteralPath (Join-Path $oldFolder "bin") -Filter "avformat-*.dll" -ErrorAction SilentlyContinue).Count -eq 0) { return }
    if (@(Get-VideoItems $served | Where-Object { Test-Sees $_ }).Count -eq 0) { return }
    $script:WithVideo = $true
    Say-Ok "video input is on in ${oldFolder}, so it is set up here too"
}
# deskdive.toml: this folder's, else the old one's, which step 5 copies before it changes anything in it. The old one's as well when
# somebody said that the old settings take the place of this folder's.
function Get-DeskDiveText {
    $here = if (Test-Path -LiteralPath $deskdiveToml) { [IO.File]::ReadAllText($deskdiveToml) } else { "" }
    if (-not $tookOld -or ($here -and -not $oldInstead)) { return $here }
    $f = Join-Path $oldFolder "deskdive.toml"
    if (-not (Test-Path -LiteralPath $f)) { return $here }
    try { $t = [IO.File]::ReadAllText($f) } catch { Say-Warn "$f cannot be read and does not come along: $($_.Exception.Message)"; return $here }
    if (-not $t.Trim()) { return $here }
    $script:oldToml = $true
    return $t
}
# The counts and prices of "Pricing and totals" on Emerald's page: basalt_config.totals.json, and one for each model when there are
# several (serve\totals.py). Not .prev.json, a count that was closed. One that this folder has stays.
# With one model the server's counts and prices lie in basalt_config.totals.json. Since 1.4.0 the file names its model, and the server
# takes it along when more models come (serve\totals.py). A file of 1.3.2 or older has no name yet: $Config, the settings it was
# counted under, gives it, or for an entry without "alias" the name it gets in this run. Without that the counts would start at zero.
# "pack", the model's file, tells the server whose they are when an only model gets another name before it has answered here.
function Save-TotalsModel([string]$Config) {
    $f = Join-Path $root "basalt_config.totals.json"; $new = "$f.new"
    try {
        if (-not (Test-Path -LiteralPath $f) -or -not (Test-Path -LiteralPath $Config)) { return $true }
        $m = @((Read-Config $Config)["models"] | Where-Object { -not (Test-AdapterEntry $_) }); $text = [IO.File]::ReadAllText($f)
        if ($m.Count -ne 1 -or $text -notmatch '"requests"' -or $text -match '"model"\s*:' -or $text -match '"pack"\s*:') { return $true }
        $brace = $text.IndexOf("{")
        if ($brace -lt 0) {
            Say-Warn "$f does not look like a JSON object; its model name was not updated."
            return $false
        }
        $file = { ([string]$args[0]["model"] -split '[\\/]')[-1] }; $named = @(@($m[0]) + @($finalCfg.models | Where-Object { (& $file $_) -ieq (& $file $m[0]) }) | Where-Object { $_["alias"] })
        $alias = if ($named.Count -gt 0) { [string]$named[0]["alias"] } else { $cat = Get-ModelByFile ([string]$m[0]["model"]); if ($cat -ne $null) { $cat.Alias } else { "" } }
        if (-not $alias) { return $true }
        $parts = @()
        if ($text -notmatch '"model"\s*:') { $parts += "`r`n  `"model`": $(ConvertTo-JsonString $alias)," }
        if ($text -notmatch '"pack"\s*:') { $parts += "`r`n  `"pack`": $(ConvertTo-JsonString (& $file $m[0]))," }
        if ($parts.Count -eq 0) { return $true }
        [IO.File]::WriteAllText($new, $text.Insert($brace + 1, ($parts -join "")))
        [IO.File]::Replace($new, $f, [NullString]::Value)      # whole or not at all
        return $true
    } catch {
        Say-Warn "$f could not be updated with its model name: $($_.Exception.GetBaseException().Message) Without the name the counts start at zero when a second model comes."
        return $false
    } finally { if (Test-Path -LiteralPath $new) { Remove-Item -LiteralPath $new -Force -ErrorAction SilentlyContinue } }
}
function Copy-OldTotals {
    if (-not $tookOld -or $served.Count -eq 0) { return }      # no model yet: a later run takes them
    $come = @(Get-ChildItem -LiteralPath $oldFolder -Filter "basalt_config.totals*.json" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^basalt_config\.totals(\..+)?\.json$' -and $_.Name -notlike "*.prev.json" -and -not (Test-Path -LiteralPath (Join-Path $root $_.Name)) })
    if ($come.Count -eq 0) { return }
    if ($DryRun) { Say-Dry "copy the counts and prices of `"Pricing and totals`" from $oldFolder"; return }
    $n = 0; $copiedSingle = $false
    foreach ($f in $come) {
        try {
            [IO.File]::Copy($f.FullName, (Join-Path $root $f.Name)); $n++
            if ($f.Name -ieq "basalt_config.totals.json") { $copiedSingle = $true }
        }
        catch { Say-Warn "$($f.FullName), with counts and prices of Emerald's page, could not be copied: $($_.Exception.GetBaseException().Message) Before you start Emerald, copy it into $root yourself if you want to keep them." }
    }
    if ($n -gt 0) {
        if ($copiedSingle) { [void](Save-TotalsModel (Join-Path $oldFolder "basalt_config.json")) }      # it warns by itself; the file has come along all the same
        Say-Ok "the counts and prices of `"Pricing and totals`" come from $oldFolder"
    }
}
function Copy-OldDeskDive {
    if (-not $oldToml -or -not $enableDeskDive) { return }
    if ($served.Count -eq 0) { $script:tomlText = ""; return }      # no model yet: a later run takes it
    $have = Test-Path -LiteralPath $deskdiveToml
    if ($have -and [IO.File]::ReadAllText($deskdiveToml) -ceq $tomlText) { return }
    if ($DryRun) { Say-Dry "copy deskdive.toml from $oldFolder$(if ($have) { ", keeping the present one as a .bak file" })"; return }
    $kept = if ($have) { Backup-File $deskdiveToml }
    [IO.File]::WriteAllText($deskdiveToml, $tomlText)
    $a = Join-Path $oldFolder ".emerald\deskdive-address.txt"      # so that the address goes on following basalt_config.json
    try { if (Test-Path -LiteralPath $a) { Save-DeskDiveAddress ([IO.File]::ReadAllText($a).Trim()) } } catch { }
    Say-Ok "deskdive.toml comes from $oldFolder$(if ($kept) { "; this folder's is now $kept" })"
}
