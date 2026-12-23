# scenarios-memory.ps1 - scenarios about Windows' memory: what step 1 says when Windows sees little RAM, and about the page
# file. Dot-sourced by run-scenarios.ps1 after scenarios-computer.ps1 and scenarios-fit.ps1, whose Install-On and New-Laptop
# they use.

# A laptop as the tested one, with this page file: its greatest size in MiB (0: Windows chooses), what is allocated now, and
# the free GiB on its drive. -Off: no page file.
function New-PageFile([int]$MaxMiB = 0, [int]$NowMiB = 4096, [double]$FreeGiB = 500, [switch]$Auto, [switch]$Off) {
    $files = if ($Off) { "@()" } else { "@(@{ Drive = 'C:'; MaxMiB = $MaxMiB; NowMiB = $NowMiB; FreeBytes = [int64]$([int64]($FreeGiB * 1GB)); DriveBytes = [int64]$(1800GB) })" }
    return [scriptblock]::Create("param(`$f) `$f.RamBytes = [int64]$(26GB); `$f.Gpus = @(@{ Index = 0; Name = 'NVIDIA RTX Spark N1X'; MemoryMiB = [int64]37376; Arch = '12.1' }); `$f.PageFile = @{ Auto = `$$([bool]$Auto); Files = $files }")
}
$dry = @("-Models", "qwen4", "-NoDeskDive", "-NonInteractive", "-DryRun")

# ---- the page file
Scenario "pagefile-enough" {
    foreach ($case in @(@("Windows manages it", (New-PageFile -Auto)), @("Windows chooses its size on one drive", (New-PageFile)), @("fixed and large", (New-PageFile -MaxMiB 98304 -NowMiB 98304)))) {
        Install-On $case[1] $dry
        Check "$($case[0]): said in one line, no warning" ($code -eq 0 -and (Get-Step 1) -match "\[ok  \][^\n]*page file" -and (Get-Step 1) -notmatch "\[WARN\][^\n]*page file")
    }
    Install-On { param($f) $f.PageFile = $null } $dry
    Check "a page file that could not be read: nothing is claimed about it" ($code -eq 0 -and (Get-Step 1) -notmatch "page file")
}
Scenario "pagefile-off" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On (New-PageFile -Off) $fetchMuse
    Check "no page file: step 1 warns and names what needs it" ((Get-Step 1) -match "\[WARN\][^\n]*page file is turned off" -and (Get-Step 1) -match "Muse[^\n]*needs a page file of about \d+ GB")
    Check "it says how to let Windows manage it" ((Get-Step 1) -match "Automatically manage paging file size" -and (Get-Step 1) -match "restart")
    Check "the installation goes on, and the last screen says it again (exit code 2)" ($code -eq 2 -and (Test-Pack "muse") -and (Get-LastScreen) -match "page file" -and (Get-LastScreen) -match "What to do:[^\n]*Automatically manage")
}
Scenario "pagefile-fixed-small" {
    Install-On (New-PageFile -MaxMiB 8192 -NowMiB 8192) $dry
    Check "a fixed page file of 8 GB: a warning with its size and the size needed" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\][^\n]*page file[^\n]*at most 8 GB[^\n]*about \d+ GB" -and (Get-Step 1) -match "Automatically manage")
}
Scenario "pagefile-drive-full" {
    # a page file on a drive that gets nothing of the installation
    Install-On ([scriptblock]::Create((New-PageFile -Auto -NowMiB 4096 -FreeGiB 3).ToString().Replace("Drive = 'C:'", "Drive = 'Q:'"))) $dry
    Check "managed by Windows on a nearly full drive: a warning that names the drive and its free space" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\][^\n]*drive Q: has 3 GB free" -and (Get-Step 1) -match "Free space on Q:")
    # 50 GB free is room enough for the page file, but not after a download of 34 GB and the table of 11.5 GB on the same drive
    $sys = $root.Substring(0, 2)
    Install-On ([scriptblock]::Create((New-PageFile -Auto -NowMiB 4096 -FreeGiB 50).ToString().Replace("Drive = 'C:'", "Drive = '$sys'"))) $dry @() @{ EMERALD_TEST_SIZES = "real" }
    Check "what the download takes on that drive counts" ((Get-Step 1) -match "\[WARN\][^\n]*page file[^\n]*drive $sys")
}

# ---- little RAM: the settings that free RAM are named, not max-context
Scenario "ram-little" {
    $little = New-Laptop 48 15
    Install-On $little @("-Models", "qwen4,mistral5", "-NoDeskDive", "-NonInteractive", "-DryRun")
    $s = Get-Step 1
    Check "the warning is there" ($s -match "\[WARN\] Windows sees only 15 GB of RAM")
    Check "it names image input with the option and what that gives back" ($s -match "-NoVision[^\n]*Qwen4[^\n]*0\.9 GB")
    Check "it names the conversation cache" ($s -match "conversation-cache-mib[^\n]*up to 2 GB")
    Check "and Mistral 5's experts" ($s -match "resident-budget-gib[^\n]*Mistral[^\n]*up to 6 GB")
    Check "max-context is not offered for it" ($s -notmatch "max-context")
    Install-On $little @("-Models", "muse", "-NoDeskDive", "-NonInteractive", "-DryRun")
    $s = Get-Step 1
    Check "only what applies: no image input that is off, no experts" ($s -match "conversation-cache-mib" -and $s -notmatch "-NoVision|resident-budget-gib")
    Install-On $little @("-Models", "mistral5", "-Vision", "-NoDeskDive", "-NonInteractive", "-DryRun")
    Check "Mistral 5 with images: 3.1 GB, and 2 GB of experts" ((Get-Step 1) -match "-NoVision[^\n]*Mistral[^\n]*3\.1 GB" -and (Get-Step 1) -match "resident-budget-gib[^\n]*up to 2 GB")
}
