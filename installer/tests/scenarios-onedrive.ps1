# scenarios-onedrive.ps1 - scenarios about an Emerald folder that OneDrive synchronizes. Dot-sourced by run-scenarios.ps1 after
# scenarios-computer.ps1, whose Install-On they use. Nothing of the real OneDrive is touched: the installer is told that a
# folder of the scratch tree is synchronized, by the variable OneDrive or by its facts.

# The facts: these folders are the synchronized ones.
function New-Synced([string[]]$Folders) {
    $list = (@($Folders | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }) -join ", ")
    return [scriptblock]::Create("param(`$f) `$f.Synced = @($list)")
}

Scenario "onedrive-warns" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    # the variable that the OneDrive program sets, read as it is on a user's computer
    Install $fetchMuse @() @{ OneDrive = $Work }
    $s = Get-Step 1
    Check "step 1 warns and names the OneDrive folder" ($s -match "\[WARN\][^\n]*OneDrive" -and $s.Contains($Work))
    Check "it says what that costs: the models are uploaded" ($s -match "upload")
    Check "and proposes a place outside" ($s -match [regex]::Escape("$env:SystemDrive\Emerald"))
    Check "without questions the installation goes on" ($code -eq 0 -and (Test-Pack "muse"))
}
Scenario "onedrive-asks" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On (New-Synced $Work) @("-Models", "muse", "-NoDeskDive") @("")
    Check "asked before the download; Enter or n stops with nothing done" ($code -eq 1 -and $text -match "Put the models here all the same\?" -and (Test-NothingDone))
    Install-On (New-Synced $Work) @("-Models", "muse", "-NoDeskDive") @("y")
    Check "y goes on" ($code -eq 0 -and (Test-Pack "muse"))
    Install-On (New-Synced $Work) @("-SkipModel", "-NoDeskDive")
    Check "a later run with the models there warns and does not ask" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\][^\n]*OneDrive" -and $text -notmatch "all the same\?")
}
Scenario "onedrive-not-inside" {
    # a neighbour whose name only begins the same
    Install-On (New-Synced "$($root)x", (Join-Path $Work "other")) $dry
    Check "a folder that is only named alike is not the Emerald folder" ($code -eq 0 -and (Get-Step 1) -notmatch "OneDrive")
    Install-On (New-Synced @()) $dry
    Check "no OneDrive: nothing is said" ($code -eq 0 -and (Get-Step 1) -notmatch "OneDrive")
}
Scenario "onedrive-models-linked" {
    $outside = Join-Path $Work "models-elsewhere"; $link = Join-Path $root "models"
    New-Item -ItemType Directory -Force $outside | Out-Null
    New-Item -ItemType Junction -Path $link -Target $outside | Out-Null
    try {
        Install-On (New-Synced $root) $dry
        Check "models\ that is a link to a folder outside OneDrive: no warning" ($code -eq 0 -and (Get-Step 1) -notmatch "OneDrive")
        Install-On (New-Synced $outside) $dry
        Check "a link into OneDrive: a warning" ((Get-Step 1) -match "\[WARN\][^\n]*OneDrive")
    } finally { & cmd.exe /c "rmdir `"$link`"" }
}
