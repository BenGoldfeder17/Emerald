# scenarios-files.ps1 - which file or folder a path means: OneDrive behind links, a drive without file numbers, hard links that
# Windows refuses, the class of an older installer in the same window, and the shell that a printed command is for. Dot-sourced by
# run-scenarios.ps1 after scenarios-fixes.ps1. ASCII only, Windows PowerShell 5.1.

# Runs a script of its own with the paths -I (the installer's folder under test) and -W (a fresh scratch folder without links).
function Invoke-Unit([string]$Name, [string]$Body, [string]$Installer = (Join-Path $script:root "installer")) {
    $w = Join-Path $Work "unit-$Name"
    if (Test-Path -LiteralPath $w) { Remove-Item -LiteralPath $w -Recurse -Force }
    [void][IO.Directory]::CreateDirectory($w)
    $t = Join-Path $out "$Name.ps1"; [IO.File]::WriteAllText($t, "param([string]`$I, [string]`$W)`r`n`$ErrorActionPreference = 'Stop'`r`n$Body")
    Invoke-Script $t @("-I", $Installer, "-W", $w)
}
function Test-Says([string]$What, [string]$Value) { return ($code -eq 0 -and $text -match "(?m)^$([regex]::Escape($What)): $([regex]::Escape($Value))\s*$") }

# ---- the OneDrive warning, when the profile, OneDrive's folder, the Emerald folder or models\ is reached through a link
Scenario "fix-onedrive-through-links" {
    Invoke-Unit "onedrive-links" @'
. "$I\common.ps1"; . "$I\install-onedrive.ps1"
$NonInteractive = $true; $DryRun = $false; $IgnoreChecks = $false; $modelPlan = @(@{ Action = "download" })
foreach ($d in "D\bob\OneDrive\Desktop\Emerald", "D\bob\Emerald", "D\packs", "D\bob\OneDrive\Linked models") { [void][IO.Directory]::CreateDirectory("$W\$d") }
function Join-Folder([string]$Link, [string]$To) { New-Item -ItemType Junction -Path "$W\$Link" -Target "$W\$To" | Out-Null; $script:made += "$W\$Link" }
$script:made = @()
Join-Folder "bob" "D\bob"                                        # the profile
Join-Folder "cloud" "D\bob\OneDrive"                             # OneDrive's folder
Join-Folder "Emerald" "D\bob\OneDrive\Desktop\Emerald"           # the Emerald folder, from outside
Join-Folder "D\bob\OneDrive\Away" "D\bob\Emerald"                # and one that leads out of OneDrive
Join-Folder "D\bob\OneDrive\Linked models\models" "D\packs"      # models\ that leads out of OneDrive
function Show([string]$What, [string]$Root, [string]$Synced) {
    $script:root = "$W\$Root"; $script:modelsDir = "$W\$Root\models"
    $said = (Test-OneDrive @{ Synced = @("$W\$Synced") } 6>&1 | Out-String) -replace '\s+', ' '
    "${What}: $(if ($said -notmatch 'inside the OneDrive folder') { 'silent' } elseif ($said.Contains("$W\$Synced.")) { 'warns' } else { "names another folder: $said" })"
}
try {
    Show "no link" "D\bob\OneDrive\Desktop\Emerald" "D\bob\OneDrive"
    Show "linked profile" "bob\OneDrive\Desktop\Emerald" "bob\OneDrive"
    Show "linked profile, Emerald by its real path" "D\bob\OneDrive\Desktop\Emerald" "bob\OneDrive"
    Show "linked profile, OneDrive by its real path" "bob\OneDrive\Desktop\Emerald" "D\bob\OneDrive"
    Show "linked OneDrive folder" "cloud\Desktop\Emerald" "cloud"
    Show "linked Emerald folder" "Emerald" "bob\OneDrive"
    Show "linked profile, Emerald beside OneDrive" "bob\Emerald" "bob\OneDrive"
    Show "Emerald folder that leads out" "bob\OneDrive\Away" "bob\OneDrive"
    Show "models that lead out" "bob\OneDrive\Linked models" "bob\OneDrive"
    Show "a drive that is not there" "bob\Emerald" "none\OneDrive"
    $env:LOCALAPPDATA = "$W\bob\OneDrive"; $env:SystemDrive = "$W\cloud"      # both places it could propose are synchronized
    $script:modelsDir = "$W\bob\OneDrive\Desktop\Emerald\models"
    "proposal: $((Test-OneDrive @{ Synced = @("$W\D\bob\OneDrive") } 6>&1 | Out-String) -match 'to a place that OneDrive does not synchronize')"
} finally { [Array]::Reverse($script:made); foreach ($l in $script:made) { [IO.Directory]::Delete($l) } }
'@
    foreach ($w in "no link", "linked profile", "linked profile, Emerald by its real path", "linked profile, OneDrive by its real path", "linked OneDrive folder", "linked Emerald folder") {
        Check "models in OneDrive, ${w}: a warning that names the folder as OneDrive does" (Test-Says $w "warns")
    }
    foreach ($w in "linked profile, Emerald beside OneDrive", "Emerald folder that leads out", "models that lead out", "a drive that is not there") {
        Check "models outside OneDrive, ${w}: no warning" (Test-Says $w "silent")
    }
    Check "it does not propose a place that is synchronized through a link" (Test-Says "proposal" "True")

    # the whole installer, with the tree in a OneDrive that is only known by the linked profile
    $keep = $script:root; $real = Join-Path $Work "od-real"; $prof = Join-Path $Work "od-profile"
    try {
        New-Tree (Join-Path $real "OneDrive\Emerald")
        New-Item -ItemType Junction -Path $prof -Target $real | Out-Null
        $script:root = Join-Path $prof "OneDrive\Emerald"
        Install-On (New-Synced (Join-Path $prof "OneDrive")) @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun")
        Check "the installer warns in step 1" ((Get-Step 1) -match "\[WARN\][^\n]*inside the OneDrive folder [^\n]*od-profile\\OneDrive")
    } finally {
        $script:root = $keep
        if (Test-Path -LiteralPath $prof) { [IO.Directory]::Delete($prof) }
        if (Test-Path -LiteralPath $real) { Remove-Item -LiteralPath $real -Recurse -Force -ErrorAction SilentlyContinue }
    }
}

# ---- a printed command runs where the text says: in both shells, or, for some letters in the folder's name, in PowerShell
Scenario "fix-command-says-its-shell" {
    $note = "\[note\] the commands printed here are for PowerShell, not for a command prompt"
    $print = '. "$I\common.ps1"; "1: $(Get-InstallCommand "-SkipModel")"; "2: $(Get-InstallCommand "-Verify")"'
    foreach ($c in @("plain", "Emerald [1] it's here", $true), @("dollar", 'Emerald $HOME', $false), @("backtick", 'Emerald `n', $false),
        @("curly", "Emerald $([char]0x201C)new$([char]0x201D)", $false), @("both", "it$([char]0x2019)s `$5", $false)) {
        $i = Join-Path $Work "$($c[1])\installer"; [void][IO.Directory]::CreateDirectory($i)
        try {
            Copy-Item -LiteralPath (Join-Path $script:root "installer\common.ps1") -Destination $i
            [IO.File]::WriteAllText((Join-Path $i "install.ps1"), 'param([switch]$SkipModel, [string]$StartMenuName) "reached $SkipModel"')
            # the command as the script has it: a redirected window would lose the letters outside the code page
            Invoke-Unit "shell-$($c[0])" "$print`r`n[IO.File]::WriteAllText(`"`$W\command.txt`", (Get-InstallCommand '-SkipModel'))" $i
            $cmd = [IO.File]::ReadAllText((Join-Path $Work "unit-shell-$($c[0])\command.txt"))
            if ($c[2]) { Check "$($c[0]): nothing is said about the shell" ($code -eq 0 -and $text -notmatch "command prompt") }
            else { Check "$($c[0]): it is said once, before the first command, that they are for PowerShell" ($code -eq 0 -and [regex]::Matches($text, $note).Count -eq 1 -and $text.IndexOf("[note]") -lt $text.IndexOf("1: ")) }
            Invoke-Typed $cmd $env:SystemRoot
            Check "$($c[0]): the command runs in PowerShell" ($code -eq 0 -and $text -match "reached True")
            if ($c[2]) { Invoke-Typed $cmd $env:SystemRoot -Cmd; Check "$($c[0]): and in a command prompt" ($code -eq 0 -and $text -match "reached True") }
        } finally { Remove-Item -LiteralPath (Join-Path $Work $c[1]) -Recurse -Force -ErrorAction SilentlyContinue }
    }
}
