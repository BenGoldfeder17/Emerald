# scenarios-control.ps1 - "network-control" under "server": whether other devices may load, unload, pause and clear while no API key
# is set. A new file shows it switched off, an update adds it where it is missing and keeps what a person has set. Dot-sourced by
# run-scenarios.ps1.
$generatedFile = { Join-Path $script:root ".emerald\basalt_config.generated.json" }
function Get-ServerKeys { return ((Get-Cfg).server.PSObject.Properties.Name) -join "," }
function Test-Control($Want) { $s = (Get-Cfg).server; return ($s.PSObject.Properties.Name -contains "network-control" -and $s.'network-control' -is [bool] -and $s.'network-control' -eq $Want) }
# the file and the installer's record as 1.2.0 and 1.3.0 wrote them
function Remove-Control([switch]$FileOnly) {
    foreach ($f in @((& $cfgFile)) + @(if (-not $FileOnly) { & $generatedFile })) {
        $c = [IO.File]::ReadAllText($f) | ConvertFrom-Json
        $c.server.PSObject.Properties.Remove("network-control")
        [IO.File]::WriteAllText($f, ($c | ConvertTo-Json -Depth 8))
    }
}

Scenario "control-new" {
    Check "the download's own file shows it, switched off" (Test-Control $false)
    Install (@("-Models", "qwen4") + $link)
    Check "a new installation has it after the port, switched off" ($code -eq 0 -and (Get-ServerKeys) -eq "host,port,network-control" -and (Test-Control $false))
    Check "the server's reader accepts the config" (Test-ServerReads)
    Install @("-SkipModel", "-NonInteractive")
    Check "a second run changes nothing" ($code -eq 0 -and $text -match "already right: basalt_config\.json" -and (Get-Baks).Count -eq 1)
    Install (@("-Models", "muse") + $link)
    Check "a second model leaves it in its place" ($code -eq 0 -and (Get-ServerKeys) -eq "host,port,network-control,home-model" -and (Test-Control $false))
}
Scenario "control-yours" {
    Install (@("-Models", "qwen4") + $link)
    Edit-Cfg { param($c) $c.server.'network-control' = $true }
    Install @("-SkipModel", "-NonInteractive")
    Check "switched on by you, it stays on" ($code -eq 0 -and (Test-Control $true) -and $text -match "already right: basalt_config\.json")
    Install (@("-Models", "muse") + $link)
    Check "also when a model is added" ($code -eq 0 -and (Test-Control $true) -and (Test-ServerReads))
    Edit-Cfg { param($c) $c.server.PSObject.Properties.Remove("network-control"); $c.server | Add-Member "network_control" $true }
    Install @("-SkipModel", "-NonInteractive")
    Check "written with an underscore, it stays on, and no second line contradicts it" ($code -eq 0 -and (Get-Cfg).server.network_control -eq $true -and (Get-ServerKeys) -notmatch "network-control" -and (Test-ServerReads))
    Install @("-SkipModel", "-ResetConfig", "-NonInteractive")
    Check "-ResetConfig switches it off, and the file before it is kept" ($code -eq 0 -and (Test-Control $false) -and @(Get-Baks | Where-Object { [IO.File]::ReadAllText($_.FullName) -match '"network-control":\s*true' }).Count -gt 0)
    Edit-Cfg { param($c) $c.server.PSObject.Properties.Remove("network-control") }
    Install @("-SkipModel", "-NonInteractive")
    Check "a line you deleted stays away, which means off" ($code -eq 0 -and (Get-ServerKeys) -notmatch "network" -and (Test-ServerReads))
}
Scenario "control-older-file" {
    Install (@("-Models", "qwen4,muse") + $link)
    Remove-Control
    Edit-Cfg { param($c) $c.server.port = 8099 }
    Install @("-SkipModel", "-NonInteractive")
    Check "an update over the old folder adds it, switched off, and keeps your settings" ($code -eq 0 -and (Test-Control $false) -and (Get-Cfg).server.port -eq 8099 -and (Test-ServerReads))
    Remove-Control -FileOnly; $old = Get-Cfg
    Set-UnrecordedCfg $old
    Install @("-SkipModel", "-NonInteractive")
    Check "and so without the installer's own record" ($code -eq 0 -and (Test-Control $false) -and (Get-Cfg).server.port -eq 8099)

    # 1.3.1 unzipped over an installed 1.3.0: the file is the download's, the record is the old one
    Remove-Control
    Copy-Item -LiteralPath (Join-Path $src "basalt_config.json") -Destination (& $cfgFile) -Force
    Install @("-SkipModel", "-NonInteractive")
    Check "unzipped over the old folder: the models are back, and it is there" ($code -eq 0 -and $text -match "the one of the download again" -and @((Get-Cfg).models).Count -eq 2 -and (Test-Control $false) -and (Test-ServerReads))
    # and over one where it was switched on: off is the safe side, and the run says that changes by hand have to be made again
    Edit-Cfg { param($c) $c.server.'network-control' = $true }
    Copy-Item -LiteralPath (Join-Path $src "basalt_config.json") -Destination (& $cfgFile) -Force
    Install @("-SkipModel", "-NonInteractive")
    Check "unzipped over a file with your true: off again, and it says so" ($code -eq 0 -and (Test-Control $false) -and $text -match "make the same changes again in the new basalt_config\.json")
}
Scenario "control-new-folder" {
    $keep = $script:root; $a = Join-Path $Work "Emerald old"; $b = Join-Path $Work "Emerald new"; $c = Join-Path $Work "Emerald bare"
    try {
        New-Tree $a; New-Tree $b; New-Tree $c; $script:root = $a
        Install (@("-Models", "muse") + $link) @() @{} 600
        $update = @("-Models", "muse", "-Source", (Join-Path $a "models"), "-Link", "-NonInteractive")
        Edit-Cfg { param($x) $x.server.port = 8099 }
        Remove-Control
        $script:root = $b
        Copy-Item -LiteralPath (Join-Path $a "basalt_config.json") -Destination $b -Force
        Install $update @() @{} 600
        Check "a file of 1.3.0 copied first: its port, and the new line switched off" ($code -eq 0 -and (Get-Cfg).server.port -eq 8099 -and (Test-Control $false) -and (Test-ServerReads))
        $script:root = $a; Edit-Cfg { param($x) $x.server | Add-Member "network-control" $true }; $script:root = $c
        Install $update @() @{} 600
        Check "without the old file: a new one, switched off" ($code -eq 0 -and (Test-Control $false) -and (Get-Cfg).server.port -ne 8099)
        Copy-Item -LiteralPath (Join-Path $a "basalt_config.json") -Destination $c -Force
        Install $update @() @{} 600
        Check "a file with your true copied first: it stays on" ($code -eq 0 -and (Test-Control $true) -and (Get-Cfg).server.port -eq 8099 -and (Test-ServerReads))
    } finally { $script:root = $keep }
}
# the archive's file says false where everybody sees it, so it is changed to true there, before the installer has run
Scenario "control-before-the-run" {
    Edit-Cfg { param($c) $c.server.'network-control' = $true }
    Install (@("-Models", "muse") + $link)
    Check "a first installation: on, and all else as without it" ($code -eq 0 -and (Test-Control $true) -and (Get-Entry "muse").'idle-unload' -eq 1800 -and (Test-ServerReads))
    Install (@("-Models", "qwen4") + $link)
    Copy-Item -LiteralPath (Join-Path $src "basalt_config.json") -Destination (& $cfgFile) -Force
    Edit-Cfg { param($c) $c.server.'network-control' = $true }
    Install @("-SkipModel", "-NonInteractive")
    Check "unzipped over the old folder: the models are back, and it is on" ($code -eq 0 -and $text -match "the one of the download again" -and $text -match "network-control stays as you set it" -and @((Get-Cfg).models).Count -eq 2 -and (Test-Control $true) -and (Test-ServerReads))
    Install @("-SkipModel", "-NonInteractive")
    Check "and the next run leaves it" ($code -eq 0 -and (Test-Control $true) -and $text -match "already right: basalt_config\.json")
}
Scenario "control-archive-file-of-1-3-0" {     # unzipped, its installer never run, then its file carried over: nobody's choice
    Remove-Control -FileOnly
    Install (@("-Models", "muse") + $link)
    Check "it counts as the download's own: the idle time is set, and the new line is there" ($code -eq 0 -and (Get-Entry "muse").'idle-unload' -eq 1800 -and (Test-Control $false) -and (Test-ServerReads))
}
Scenario "control-with-dashes" {
    Install (@("-Models", "qwen4") + $link)
    Remove-Control
    Edit-Cfg { param($c) $c.server | Add-Member "--network-control" $true }
    Install @("-SkipModel", "-NonInteractive")
    Check "written as on the command line, which the server takes: it stays on, and no second line contradicts it" ($code -eq 0 -and (Get-Cfg).server.'--network-control' -eq $true -and (Get-ServerKeys) -notmatch "(^|,)network-control" -and (Test-ServerReads))
}
