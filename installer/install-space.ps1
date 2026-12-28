# install-space.ps1 - whether the drives have room for what step 1 of install.ps1 plans, and a copy that was not planned.
# models\ can be a link to another drive: the program then needs its room on this folder's drive, and the packs, the
# Cascade-3 checkpoint, the table copies and the helper model on that one. Dot-sourced after install-onedrive.ps1; ASCII
# only, Windows PowerShell 5.1. It reads install.ps1's variables $root, $modelsDir, $cfgPath, $shippedCfg and $state, and sets $script:fatal.

# "C:" of a path.
function Get-DriveName([string]$Path) { return [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Path)).TrimEnd('\') }
# "NTFS", "exFAT", ... (handles letterless volume mount points too); $null when Windows does not say (a network folder).
function Get-DriveFormat([string]$Path) {
    try {
        $vr = Get-VolumeRoot $Path
        if ($vr) {
            try { Initialize-FileCode; $fmt = $script:FileClass::DriveFormat($vr); if ($fmt) { return $fmt } } catch { }
        }
        return (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($Path)))).DriveFormat
    } catch { return $null }
}

# Why -Link cannot link this file into the models' place, as a sentence; $null when it can. Either side can lie behind a link
# or a volume mount point, as when models\ of the old folder and of this one lead to the same other drive.
$script:packsAway = ""      # the folder of a pack that -Link cannot link because it is on another drive
function Get-NoLinkReason([string]$From, [string]$Name) {
    $place = Get-ModelsPlace
    $real = [IO.Path]::GetDirectoryName((Get-RealFolder $From))
    $rFrom = Get-VolumeRoot $real; $rTo = Get-VolumeRoot $place
    if ((Get-DriveName $real) -ine (Get-DriveName $place) -or ($rFrom -and $rTo -and $rFrom -ine $rTo)) {
        $script:packsAway = $real
        $where = if ((Get-DriveName $real) -ine (Get-DriveName $place)) { Get-DriveName $real } else { $rFrom.TrimEnd('\') }
        return "-Link works only within one drive; $Name is on another one ($where) and will be copied."
    }
    $format = Get-DriveFormat $place
    if ($format -and $format -notin "NTFS", "ReFS") { return "-Link needs a drive formatted as NTFS or ReFS, and $(Get-DriveName $place) is ${format}: $Name will be copied." }
}

# What a copy of $From to $Dest still takes: what is left of one that was cut off is overwritten.
function Get-CopyBytes([string]$From, [string]$Dest) {
    $left = $Dest + ".copying"
    $have = if (Test-Path -LiteralPath $left -PathType Leaf) { [int64](Get-Item -LiteralPath $left).Length } else { [int64]0 }
    return [Math]::Max([int64]0, [int64](Get-Item -LiteralPath $From).Length - $have)
}
# A copy that step 1 did not count, after a link that Windows refused: it starts only when it fits.
function Assert-CopyFits([string]$From, [string]$Dest, [string]$Why) {
    $place = Get-ModelsPlace; $free = Get-FreeBytes $place
    $need = (Get-CopyBytes $From $Dest) + [int64](2GB)
    if ($free -ne $null -and $free -lt $need) {
        Stop-Install "The hard link could not be made ($Why), and a copy needs $(Format-GB $need) on $(Get-DriveName $place), where $(Format-GB $free) are free. Free some space there and run the installer again."
    }
}

# The other Emerald whose folder $Path is in, or "".
function Get-EmeraldAround([string]$Path) {
    if (-not [IO.Directory]::Exists($Path)) { return "" }      # a drive that is away
    for ($p = $Path.TrimEnd('\'); $p -and $p -ine $root.TrimEnd('\'); $p = [IO.Path]::GetDirectoryName($p)) { if (Test-OldFolder $p) { return $p } }
    return ""
}
# models\ is a link into the old Emerald, as after the command below: who deletes that folder deletes every model of this one.
function Show-ModelsAway {
    $real = Get-ModelsPlace
    if ($real -ieq $modelsDir -or $real -ieq (Join-Path (Get-RealFolder $root) "models")) { return }
    $other = Get-EmeraldAround $real
    if ($other) { Say "note" "models\ here leads into another Emerald, and the models of this one are only there: $real. So do not delete $other before you have moved them out. INSTALL.txt says how, under `"To get rid of the old folder`"." }
}
# For packs on another drive that do not fit as copies: they can be used where they are.
function Write-PacksAway {
    if (-not $script:packsAway) { return }
    Write-Host "       Or use the packs where they are, without a copy: make models\ here a link to their folder, with this command in"
    Write-Host "       Terminal, and run the installer again (a models\ that is there already has to be renamed first):"
    Write-Host "       cmd /c mklink /J $(Format-CommandPath $modelsDir) $(Format-CommandPath $script:packsAway)"
    $other = Get-EmeraldAround $script:packsAway
    if ($other) { Write-Host "       They then stay in the folder of that Emerald, so do not delete $other after it. INSTALL.txt says how to move them out." }
}
# Whether basalt_config.json names at most the Qwen4 of the download's own preset in models\ (1.2.0's had no "idle-unload").
function Test-OnlyPresetNamed {
    if (-not (Test-Path -LiteralPath $cfgPath)) { return $true }
    $text = { param($e) $o = [ordered]@{}; foreach ($k in $e.Keys) { if ($k -ne "idle-unload") { $o[$k] = $e[$k] } }; ConvertTo-PlainJson $o }
    try {
        $shipped = Read-Config $shippedCfg; $now = Read-Config $cfgPath
        $preset = & $text $shipped["models"][0]
        foreach ($e in $now["models"]) {
            # in models\ is also what names the folder behind the link by its own path
            $at = if ($e["model"]) { Resolve-ModelPath ([string]$e["model"]) } else { "" }
            if ($at -and -not @(@($modelsDir, (Get-ModelsPlace)) | Where-Object { $at.StartsWith($_.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase) })) { continue }
            if ((& $text $e) -cne $preset) { return $false }
        }
        return $true
    } catch { return $false }      # not to be read: nobody knows
}
# What makes every pack fail in the models' place, whatever is free there: a link that leads nowhere now, or a format whose
# files end at 4 GB. Says so and returns $true.
# In an update into a new folder, beside the download's own preset, and with a file put here by hand before the first run, no model of
# basalt_config.json was ever in this models\; nor after runs that installed the runtime alone, unless an entry written by hand says that
# somebody put packs there. An unplugged drive is none of these: nothing can be made there.
function Test-NewModelsPlace {
    return (-not (Test-Path -LiteralPath $generatedPath) -and ($tookOld -or $firstRun -or -not (Test-Path -LiteralPath $script:StateFile) -or (@($state.models).Count -eq 0 -and (Test-OnlyPresetNamed))) -and [IO.Directory]::Exists([IO.Path]::GetPathRoot((Get-ModelsPlace))))
}
$script:makeModelsPlace = ""
function Test-NoPlace($Plan) {
    $script:makeModelsPlace = ""
    $place = Get-ModelsPlace
    $modelsPrefix = $modelsDir.TrimEnd('\') + '\'
    $lostInModels = @($lost | Where-Object { -not $_.Later -and $_.Now["model"] -and (Resolve-ModelPath ([string]$_.Now["model"])).StartsWith($modelsPrefix, [StringComparison]::OrdinalIgnoreCase) }).Count -gt 0
    $needPlace = @($Plan).Count -gt 0 -or $lostInModels -or (Test-Path -LiteralPath $generatedPath)
    $realOwn = Join-Path (Get-RealFolder $root) "models"
    if ($needPlace -and $place -ine $modelsDir -and $place -ine $realOwn -and -not [IO.Directory]::Exists($place)) {
        # mklink also works before the folder is made. In an installed Emerald the models were in it: then a drive is away.
        $drive = [IO.Directory]::Exists([IO.Path]::GetPathRoot($place)); $new = $drive -and -not (Test-Path -LiteralPath $generatedPath) -and (-not $lostInModels -or (Test-NewModelsPlace))
        if ($new -and $DryRun) { Say-Dry "make the folder $place, where models\ leads" }
        elseif ($new) { $script:makeModelsPlace = $place }
        else {
            $again = if ($drive) { " If the folder was deleted, make it again: mkdir $(Format-CommandPath $place)" }
            Say-Fail "models\ is a link to $place, which is not there now. Connect that drive, or let models\ lead to another folder.$again"
            return $true
        }
    }
    if (@($Plan | Where-Object { $_.Action -in "download", "convert", "copy" }).Count -eq 0) { return $false }
    $format = Get-DriveFormat $place
    if ($format -notin "FAT", "FAT32") { return $false }
    Say-Fail "$(Get-DriveName $place), where the models go, is formatted as ${format}: no file on it can be larger than 4 GB, and every model is. Use a drive formatted as NTFS."
    return $true
}

# Step 1: the room on the drives. $Program: bytes for this folder's drive; $Models: bytes for the models' place; $Table: the
# table copies the first start writes (too little room for them is a warning) of the models $TableFor. Returns what goes to
# each drive, as tables by "C:": Want with everything, for the cache's sum, and Taken without the floor, for the page file.
function Test-DiskSpace($Plan, [int64]$Program, [int64]$Models, [int64]$Table, $TableFor) {
    if (Test-NoPlace $Plan) { $script:fatal = $true; return @{ Want = @{}; Taken = @{} } }
    $realRoot = Get-RealFolder $root; $place = Get-ModelsPlace
    $rootVol = Get-VolumeRoot $realRoot; $placeVol = Get-VolumeRoot $place
    $here = Get-DriveName $realRoot; $there = Get-DriveName $place
    $split = ($here -ine $there) -or ($rootVol -and $placeVol -and $rootVol -ine $placeVol)
    if ($split -and $here -ieq $there) { $there = $placeVol.TrimEnd('\') }
    $floor = if ($Table -gt 0) { $script:TableFloorBytes } else { [int64]0 }
    $modelsWant = $Models + $Table + $floor
    $null = Show-HelperPlan $Plan $(if ($split) { $modelsWant } else { $Program + $modelsWant })      # install-helper.ps1
    $helper = [int64]0
    foreach ($item in $Plan) { if ($item.Helper -in "add", "copy") { $helper += $item.HelperBytes } }
    $modelsWant += $helper
    $result = @{ Want = @{}; Taken = @{} }
    $result.Want[$here] = $Program; $result.Taken[$here] = $Program
    $result.Want[$there] = [int64]$result.Want[$there] + $modelsWant; $result.Taken[$there] = [int64]$result.Taken[$there] + $Models + $Table + $helper
    $tableNote = { param($on) "It will run, but $($TableFor -join " and ") reads new text 21 to 34% slower when $on has no room for its table (11.5 GB, written at the first start while 4 GB stay free)." }
    if (-not $split -or ($Models -eq 0 -and $modelsWant -eq 0)) {
        $need = $Program + $Models; $want = $Program + $modelsWant
        $free = Get-FreeBytes $realRoot
        if ($free -eq $null) { return $result }
        $needGB = [Math]::Ceiling($want / 1GB)
        if ($free -lt $need) {
            Say-Fail ("Only {0:N1} GB is free on {1} and this selection needs about {2} GB. Free some space, pick fewer models, or move the Emerald folder to a bigger drive." -f ($free / 1GB), $here, $needGB)
            Write-PacksAway
            $script:fatal = $true
            return $result
        }
        if ($free -lt $want) { Say-Warn ("Only {0:N1} GB is free on {1} and this selection needs about {2} GB. {3}" -f ($free / 1GB), $here, $needGB, (& $tableNote "the disk")) }
        else { Say-Ok ("free disk space: {0:N0} GB (need about {1} GB)" -f ($free / 1GB), $needGB) }
    } else {
        $freeHere = Get-FreeBytes $realRoot; $freeThere = Get-FreeBytes $place
        $short = $false      # not $fatal: another check of step 1 may have set that already
        $hereGB = [Math]::Ceiling($Program / 1GB); $thereGB = [Math]::Ceiling($modelsWant / 1GB)
        if ($freeHere -ne $null -and $freeHere -lt $Program) {
            Say-Fail ("Only {0:N1} GB is free on {1}, where the Emerald folder is, and the program needs about {2} GB there (the models go to {3}). Free some space on {1}." -f ($freeHere / 1GB), $here, $hereGB, $there)
            $script:fatal = $true; $short = $true
        }
        if ($freeThere -ne $null -and $freeThere -lt $Models) {
            Say-Fail ("Only {0:N1} GB is free on {1}, where models\ leads, and this selection needs about {2} GB there. Free some space there, pick fewer models, or let models\ lead to a bigger drive." -f ($freeThere / 1GB), $there, $thereGB)
            Write-PacksAway
            $script:fatal = $true; $short = $true
        }
        if ($short) { return $result }
        if ($freeThere -ne $null -and $freeThere -lt $modelsWant) { Say-Warn ("Only {0:N1} GB is free on {1}, where models\ leads, and this selection needs about {2} GB there. {3}" -f ($freeThere / 1GB), $there, $thereGB, (& $tableNote $there)) }
        elseif ($freeThere -ne $null) { Say-Ok ("free disk space on {0}, where models\ leads: {1:N0} GB (need about {2} GB)" -f $there, ($freeThere / 1GB), $thereGB) }
        if ($freeHere -ne $null) { Say-Ok ("free disk space on {0}, for the program: {1:N0} GB (need about {2} GB)" -f $here, ($freeHere / 1GB), $hereGB) }
    }
    if ($Table -gt 0) { Say-Ok ("  of that, {0:N1} GB is written beside the pack at the first start (the table copy of {1}), and 4 GB stay free" -f ($Table / 1e9), ($TableFor -join " and ")) }
    return $result
}
