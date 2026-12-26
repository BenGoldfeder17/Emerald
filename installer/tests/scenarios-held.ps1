# scenarios-held.ps1 - files that somebody else holds open or deletes at the same time, and what an update takes over from the
# old folder. Dot-sourced by run-scenarios.ps1; the helpers for shortcuts are in scenarios-shortcuts.ps1, those for pictures in
# scenarios-pictures.ps1.

# runs $Body while another process holds the file open as Windows does with a new shortcut: it can be read, not deleted
function Use-Held([string]$Path, [double]$Seconds, [scriptblock]$Body) {
    $ready = Join-Path $Work "held.ready"; if (Test-Path -LiteralPath $ready) { [IO.File]::Delete($ready) }
    $line = "`$f = New-Object IO.FileStream('$($Path.Replace("'", "''"))', 'Open', 'Read', 'ReadWrite'); [IO.File]::WriteAllText('$ready', ''); Start-Sleep -Milliseconds $([int]($Seconds * 1000)); `$f.Close()"
    $p = Start-Process -FilePath $psExe -WindowStyle Hidden -PassThru -ArgumentList "-NoProfile -EncodedCommand $([Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($line)))"
    for ($i = 0; $i -lt 100 -and -not (Test-Path -LiteralPath $ready); $i++) { Start-Sleep -Milliseconds 100 }
    try { & $Body } finally { if (-not $p.HasExited) { & taskkill.exe /PID $p.Id /T /F | Out-Null }; $p.WaitForExit() }
}
# what a line of code gives that uses the scripts' own functions, with these variables of the environment
function Get-Said([string]$Line, [hashtable]$Env = @{}) {
    $f = Join-Path $Work "said.ps1"
    [IO.File]::WriteAllText($f, "`$ErrorActionPreference = 'Stop'; . '$((Join-Path $script:root 'installer\common.ps1').Replace("'", "''"))'`r`n$Line`r`n")
    Invoke-Script $f @() @() $Env
    return $text.Trim()
}

Scenario "held-shortcut" {
    New-Item -ItemType Directory -Force $menuDir | Out-Null
    $l = Join-Path $menuDir "Start DeskDive.lnk"; $dead = "-NoProfile -ExecutionPolicy Bypass -File `"$Work\deleted\installer\start-deskdive.ps1`""
    New-Lnk $l $psExe $dead
    Use-Held $l 1 { $script:said = Get-Said "`"[`$(Remove-Held '$l')]`"" }
    Check "a shortcut that is held for a second is deleted when it is free" ($said -eq "[]" -and -not (Test-Path -LiteralPath $l))
    Check "one that is not there is no error" ((Get-Said "`"[`$(Remove-Held '$l')]`"") -eq "[]")
    New-Lnk $l $psExe $dead
    Use-Held $l 120 {
        Check "one that stays held is left after some seconds, with the reason" ((Get-Said "`"[`$(Remove-Held '$l' -Seconds 1)]`"") -match "^\[.{20,}\]$" -and (Test-Path -LiteralPath $l))
        Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
        Check "the installer names it and comes to its end" ($code -eq 0 -and $text -match "WARN\] 'Start DeskDive' could not be removed" -and (Test-MenuOf $root) -and $text -match "not starting with Windows")
    }
    Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
    Check "the next run removes it" ($code -eq 0 -and -not (Test-Path -LiteralPath $l) -and $text -match "removed 'Start DeskDive' \(DeskDive is off\)")
}

# ---- Stop Emerald and the server's window end at the same moment and delete the same file
Scenario "held-pid-file" {
    Install (@("-Models", "muse") + $link)
    $stop = 0; $window = 0; $left = 0; $n = 12
    for ($k = 0; $k -lt $n; $k++) {
        $r = Start-Script (Join-Path $root "installer\start-emerald.ps1") @() @("") @{ EMERALD_TEST_ENGINE = "serve-stays" }
        for ($i = 0; $i -lt 100 -and -not (Test-Path -LiteralPath (Join-Path $root ".emerald\server.pid")); $i++) { Start-Sleep -Milliseconds 200 }
        Start-Sleep -Milliseconds 400
        Invoke-Script (Join-Path $root "installer\stop-emerald.ps1")
        if ($code -eq 0 -and $text -match "Emerald stopped\.") { $stop++ } else { Write-Host "      exit ${code}: $($text.Trim())" }
        if ($r.Process.WaitForExit(20000) -and (Read-Shared "$($r.Base).txt") -match "Emerald stopped\." -and -not (Read-Shared "$($r.Base).err").Trim()) { $window++ }
        if (Test-Path -LiteralPath (Join-Path $root ".emerald\stop.requested")) { $left++ }
    }
    Check "Stop Emerald says that it stopped, $n times of $n ($stop)" ($stop -eq $n)
    Check "and so does the server's window ($window)" ($window -eq $n)
    Check "and nothing stays of the request to stop" ($left -eq 0)
}

Scenario "pictures-forward-slashes" {
    $slashes = $script:picTemp.Replace("\", "/")
    foreach ($v in "TMPDIR", "TEMP") {
        Clear-Pictures; New-Pictures "basalt-vision-slash000" -Lock
        $said = Get-Said "Remove-OldPictures" @{ $v = $slashes }
        Check "$v written with forward slashes: the pictures are found" ($said -match "^1 folder with encoded pictures" -and @(Get-PictureFolders).Count -eq 0)
    }
    Clear-Pictures
}

# ---- unzipped over an older version without putting the changed file back: what the installer then says to do brings the changes
# back and leaves what is new in this version
Scenario "unzipped-over-own-changes" {
    Install (@("-Models", "muse", "-Context", "1m") + $link) @() @{} 600
    $queue = "conversation-cache-disk-queue-mib"; $disk = "conversation-cache-disk-mib"
    # as 1.3.0 wrote it: a smaller cache on the disk, and no size for its queue
    foreach ($f in (& $cfgFile), (Join-Path $root ".emerald\basalt_config.generated.json")) {
        $c = [IO.File]::ReadAllText($f) | ConvertFrom-Json
        foreach ($o in @($c.engine) + @($c.models)) { $o.PSObject.Properties.Remove($queue) }
        $c.engine.$disk = 8192
        [IO.File]::WriteAllText($f, ($c | ConvertTo-Json -Depth 8))
    }
    Edit-Cfg { param($c) $c.server.port = 8099 }
    $old = [IO.File]::ReadAllText((& $cfgFile))
    $room = { $n = if ((Get-Entry "muse").$queue) { (Get-Entry "muse").$queue } else { (Get-Cfg).engine.$queue }; $n -eq 8192 -and (Get-Cfg).engine.$disk -ge 16384 }
    Copy-Item -LiteralPath (Join-Path $src "basalt_config.json") -Destination (& $cfgFile) -Force
    Install @("-SkipModel", "-NonInteractive") @() @{} 600
    Check "the new version's sizes are there, the change made by hand is not" ($code -eq 0 -and (& $room) -and (Get-Cfg).server.port -ne 8099)
    Check "it says to make the changes again, not to put the old file back" ($text -match "make the same changes again in the new basalt_config\.json when this run is done\. Do not put the old file in its place" -and $text -notmatch "put your file back")
    Edit-Cfg { param($c) $c.server.port = 8099 }
    Install @("-SkipModel", "-NonInteractive") @() @{} 600
    Check "made again as it says, they stay, and so does what is new" ($code -eq 0 -and (& $room) -and (Get-Cfg).server.port -eq 8099 -and $text -notmatch "the one of the download again" -and (Test-ServerReads))
    [IO.File]::WriteAllText((& $cfgFile), $old)
    Install @("-SkipModel", "-NonInteractive") @() @{} 600
    Check "the old file in its place would lose what is new, as it says" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and -not (& $room))
}

# ---- an update as INSTALL.txt describes it: into a new folder, with the settings of the old one copied first; without DeskDive
Scenario "update-new-folder-settings" {
    $keep = $script:root; $a = Join-Path $Work "Emerald before"; $b = Join-Path $Work "Emerald after"
    try {
        New-Tree $a; New-Tree $b; $script:root = $a
        Install (@("-Models", "muse", "-DeskDive", "-DeskDiveMode", "step_confirm", "-Context", "1m") + $link) @() @{} 600
        Edit-Cfg { param($c) $c.server.port = 8099 }
        $script:root = $b
        foreach ($f in "basalt_config.json", "deskdive.toml") { Copy-Item -LiteralPath (Join-Path $a $f) -Destination $b -Force }
        $update = @("-Models", "muse", "-Source", (Join-Path $a "models"), "-Link", "-NonInteractive")
        Install $update @() @{} 600
        Check "the port, the context and DeskDive's mode of the old folder are there" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and (Get-Entry "muse").'max-context' -eq 1048576 -and (Get-Toml) -match "step_confirm" -and (Test-ServerReads))
        Check "DeskDive stays on, and its shortcut is the new folder's" (Test-MenuOf $b @("Start DeskDive"))

        $script:root = $a; Install @("-SkipModel", "-NonInteractive") @() @{} 600      # the menu is the old folder's again
        $was = Test-MenuOf $a @("Start DeskDive"); $script:root = $b
        Install ($update + @("-NoDeskDive", "-DryRun")) @() @{} 600
        Check "a dry run without DeskDive names the old folder's shortcut and leaves it" ($was -and $text -match "would: remove the shortcut 'Start DeskDive' of the Emerald in [^\n]*Emerald before" -and (Test-Link "Start DeskDive"))
        Install ($update + "-NoDeskDive") @() @{} 600
        Check "without DeskDive the old folder's 'Start DeskDive' goes, and it is said" ($code -eq 0 -and -not (Test-Link "Start DeskDive") -and $text -match "removed 'Start DeskDive' of the Emerald in [^\n]*Emerald before from the Start Menu" -and (Test-MenuOf $b))
        Check "the old folder keeps its DeskDive" (Test-Path -LiteralPath (Join-Path $a "deskdive.toml"))
    } finally { $script:root = $keep }
}
