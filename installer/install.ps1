# install.ps1 - unified interactive installer for Emerald (Windows 11 on Arm, RTX Spark N1X). Windows PowerShell 5.1, no admin needed.
#
#   Install Emerald.cmd                                 double-click: interactive model picker + optional DeskDive controller
#   install.ps1 -Models qwen4,muse -DeskDive            install these models + DeskDive without questions
#   install.ps1 -DryRun                                 print what each step would do, change nothing
#   install.ps1 -Source D:\packs -Link                  take model packs from a folder (hard link when on the same drive); from the
#                                                       models folder of an older Emerald its settings come along (install-old.ps1)
#   install.ps1 -SkipModel                              repair the runtime, the config and the shortcuts; no model is added
#   install.ps1 -RemoveModel muse                       take a model out of the config (its pack stays on the disk)
#   install.ps1 -HomeModel muse                         the model that is loaded at the start and answers unnamed requests
#   install.ps1 -Context 1m                             1M context for Qwen4, Qwen4 abliterated or Muse (262k goes back)
#   install.ps1 -Vision / -NoVision                     image input on or off
#   install.ps1 -WithVideo                              video input: fetches FFmpeg's libraries (video.ps1)
#   install.ps1 -Models cascade3 -NoHelper              Cascade-3 without its helper model (install-helper.ps1); a later run adds it
#   install.ps1 -DiskCacheGiB 32 -IdleMinutes 30        conversation cache on disk, per model; the home model leaves after this pause (0: never)
#   install.ps1 -Port 8090                              the port of the server (a new config: 8080, or the next free one)
#   install.ps1 -ResetConfig                            write the config anew, without the changes made by hand
#   install.ps1 -Verify                                 hash the model packs again (minutes)
#   install.ps1 -Autostart                              also start Emerald when you sign in to Windows
#
# Running it again repairs or updates: every step that is already right is skipped, installed models stay installed, and
# what you changed in basalt_config.json or deskdive.toml stays changed. The rule for basalt_config.json: the installer
# keeps the config it generated last (.emerald\basalt_config.generated.json). A setting that differs from it is yours and
# is kept, also one you added or deleted; the others follow the installer. A switch given on the command line wins. When
# the installer has no such record, everything in the file counts as yours. What you have under "engine" is not overruled by
# an entry's. The preset that archives before 1.3.2 held as basalt_config.json is nobody's change. A
# file is copied to <name>.bak-<time> before it is changed.
#
# Exit code: 0 when all is well, 1 when the run stopped, 2 when everything is in place and a check of step 6 failed.
#
# A run that is cut off keeps its choices, and the next one without options asks whether to go on with them (install-resume.ps1).
#
# -Context, -Vision and -NoVision are for the models named by -Models (or picked in the menu); without any, for every
# installed model.
[CmdletBinding(PositionalBinding = $false)]
param(
    [switch]$DryRun,
    [string[]]$Models = @(),
    [string[]]$RemoveModel = @(),
    [string]$HomeModel = "",
    [ValidateSet("", "262k", "1m")][string]$Context = "",
    [switch]$Vision,
    [switch]$NoVision,
    [switch]$WithVideo,
    [switch]$NoHelper,
    [ValidateRange(0, 4096)][int]$DiskCacheGiB = 0,
    [ValidateRange(0, 10080)][int]$IdleMinutes = 30,
    [switch]$DeskDive,
    [switch]$NoDeskDive,
    [string]$DeskDiveModel = "",
    [ValidateRange(1, 65535)][int]$Port,
    [ValidateSet("", "standard", "step_confirm")][string]$DeskDiveMode = "",
    [string]$Source = "",
    [switch]$Link,
    [switch]$SkipModel,
    [switch]$ResetConfig,
    [switch]$Verify,
    [switch]$Autostart,
    [switch]$NonInteractive,
    [string]$StartMenuName = "Emerald",
    [switch]$ForceDownloadUv,        # use the downloaded uv even when the one on PATH would do
    [switch]$IgnoreChecks,           # go on although a picked model does not fit the GPU, or bin\basalt.exe did not start
    [switch]$CheckModelOnHub,        # only ask Hugging Face for each pack's size and compare it with expected sizes
    [string]$CublasVersion = "13.4.2"
)
$ErrorActionPreference = "Stop"
# Application control takes most of .NET from unsigned scripts: say so, using nothing it refuses, instead of PowerShell's errors.
if ($ExecutionContext.SessionState.LanguageMode -ne "FullLanguage") { Write-Host "[FAIL] PowerShell runs this script restricted ($($ExecutionContext.SessionState.LanguageMode)), as it does when a rule of this computer allows only signed scripts. Emerald's scripts are not signed, so the installer cannot work here. On a computer of your organisation, ask the IT department; do not try to get around the rule. Nothing was changed." -ForegroundColor Red; exit 1 }
. (Join-Path $PSScriptRoot "common.ps1")
. (Join-Path $PSScriptRoot "install-lib.ps1")
. (Join-Path $PSScriptRoot "install-checks.ps1")
. (Join-Path $PSScriptRoot "install-fit.ps1")
. (Join-Path $PSScriptRoot "install-memory.ps1")
. (Join-Path $PSScriptRoot "install-port.ps1")
. (Join-Path $PSScriptRoot "install-onedrive.ps1")
. (Join-Path $PSScriptRoot "install-space.ps1")
. (Join-Path $PSScriptRoot "install-signing.ps1")
. (Join-Path $PSScriptRoot "install-cache.ps1")
. (Join-Path $PSScriptRoot "install-resume.ps1")
. (Join-Path $PSScriptRoot "install-shortcuts.ps1")
. (Join-Path $PSScriptRoot "install-old.ps1")
. (Join-Path $PSScriptRoot "install-cublas.ps1")
. (Join-Path $PSScriptRoot "install-awake.ps1")

$root = $script:EmeraldRoot
$bin = Join-Path $root "bin"
$exe = Join-Path $bin "basalt.exe"
$deskdiveExe = Join-Path $bin "deskdive.exe"
$deskdiveToml = Join-Path $root "deskdive.toml"
$modelsDir = Join-Path $root "models"
. (Join-Path $PSScriptRoot "install-helper.ps1")
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
$uvDir = Join-Path $script:StateDir "uv"
$dlDir = Join-Path $script:StateDir "downloads"
$cfgPath = Join-Path $root "basalt_config.json"
$generatedPath = Join-Path $script:StateDir "basalt_config.generated.json"
$shippedCfg = Join-Path $PSScriptRoot "basalt_config.shipped.json"

# Pinned: official standalone uv for Windows ARM64 (github.com/astral-sh/uv releases; the .sha256 file there says the same).
$uvVersion = "0.13.8"
$uvUrl = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-aarch64-pc-windows-msvc.zip"
$uvSha = "59e6d919bed1f72035e622a7c930058f08a8931c4c78ceaf9f56e7fb74dd2c48"

Write-Host ""
Write-Host "Emerald installer" -ForegroundColor Green
Write-Host "  folder: $root"
if ($DryRun) { Write-Host "  DRY RUN: nothing will be changed." -ForegroundColor Cyan }
Write-Host ""

# Ends the run with a message. Only for problems found before anything was changed, or where a re-run goes on.
function Stop-Install([string]$Msg) { Say-Fail $Msg; exit 1 }

if (-not (Test-Path -LiteralPath $exe)) {
    Stop-Install "bin\basalt.exe is not in $root. Run this installer from inside the unzipped Emerald folder (the one that holds bin, serve and data)."
}
if ($DeskDive -and $NoDeskDive) { Stop-Install "Do not pass both -DeskDive and -NoDeskDive." }
if ($NoDeskDive -and ($DeskDiveModel -or $DeskDiveMode)) { Stop-Install "-DeskDiveModel and -DeskDiveMode turn DeskDive on; do not pass them with -NoDeskDive." }
if ($Vision -and $NoVision) { Stop-Install "Do not pass both -Vision and -NoVision." }
if ($WithVideo -and $NoVision) { Stop-Install "-WithVideo needs image input; do not pass it with -NoVision." }
if ($DeskDiveModel -or $DeskDiveMode) { $DeskDive = $true }
if ($Source -and -not (Test-Path -LiteralPath $Source)) { Stop-Install "-Source '$Source' does not exist. Nothing was changed." }
if ($Link -and -not $Source) { Say-Warn "-Link does nothing without -Source." }
try { Assert-StartMenuName $StartMenuName } catch { Stop-Install "$($_.Exception.Message) Nothing was changed." }

# ---------------------------------------------------------------- hub check only
if ($CheckModelOnHub) { exit (Test-Hub) }

# ---------------------------------------------------------------- what is installed now
$state = Repair-State (Get-StateInfo)      # install-old.ps1
if ($state -ne $null) { Use-MenuName $state.startMenuName $script:StateFile $PSBoundParameters }      # install-old.ps1
$askedVision = @{}; $idleGiven = $PSBoundParameters.ContainsKey("IdleMinutes")
$resumed = Resume-Begun $PSBoundParameters      # install-resume.ps1: a run that was cut off goes on with its choices

$current = $null; $generated = $null
if (-not $ResetConfig) { $oldFolder = Find-OldFolder }      # install-old.ps1: the Emerald that this one replaces
if (Test-Path -LiteralPath $cfgPath) {
    try { $current = Read-Config $cfgPath }
    catch {
        if (-not $ResetConfig -and -not (Test-OldCopy)) { Stop-Install "basalt_config.json cannot be read: $($_.Exception.Message) Correct it, or have a new one written (yours is kept as a .bak file): $(Get-InstallCommand "-SkipModel -ResetConfig"). Nothing was changed." }
        Say-Warn "basalt_config.json cannot be read; it is written anew (yours is kept as a .bak file)."
    }
}
if (Test-Path -LiteralPath $generatedPath) { try { $generated = Read-Config $generatedPath } catch { } }
$facts = Get-ComputerFacts; $gpu = Select-Gpu $facts      # what this computer is (common.ps1), and the GPU Emerald uses (install-fit.ps1)
$onDiskText = if ($current -ne $null) { ConvertTo-PlainJson $current } else { "" }
Use-OldSettings $PSBoundParameters
Show-OldGone
if ($current -ne $null -and -not $ResetConfig) {
    Remove-GoneSettings $current
    if (-not $tookOld) { Repair-Numbers $current $generated }
}

# The preset that an archive before 1.3.2 put over the user's file (unzipped again to repair or update it): what was installed comes back.
# What its "network-control" says is taken over.
$pristine = $current -ne $null -and (Test-Path -LiteralPath $shippedCfg) -and (Test-Shipped $current)
$control = if ($pristine) { $current["server"]["network-control"] }
$controlSet = $control -ne $null -and $control -ne $false
if ($pristine -and $generated -ne $null -and -not $ResetConfig) {
    $current = Copy-Config $generated
    if ($controlSet) { $current["server"]["network-control"] = $control; Say-Ok "network-control stays as you set it in the new basalt_config.json" }
    Say-Warn "basalt_config.json is the one of the download again, as after unzipping it over this folder. The installed models and the installer's settings are put back; changes you had made by hand are only in a basalt_config.json.bak-<time>, if there is one, or in the copy you made. To have them, make the same changes again in the new basalt_config.json when this run is done. Do not put the old file in its place: the settings that are new in this version are missing in it."
}
# Before the first run it stands for what the installer wrote last: its numbers are nobody's choice.
$firstRun = $pristine -and $generated -eq $null
if ($firstRun) {
    $generated = Read-Config $shippedCfg; $current = Read-Config $shippedCfg
    if ($controlSet) { $current["server"]["network-control"] = $control }
}

# In a file with one model and no record of ours (the shipped presets have this shape) the model's own settings may stand
# under "engine". They mean the same in its entry, and there they do not spread to the models added now.
if ($current -ne $null -and $generated -eq $null -and $current["models"].Count -eq 1) {
    $only = Get-ModelByFile ([string]$current["models"][0]["model"])
    foreach ($k in $script:EntryKeys) {
        if ($only -eq $null -or -not $current["engine"].Contains($k) -or ($script:OnlyFor[$k] -and $only.Key -notlike $script:OnlyFor[$k])) { continue }
        if (-not $current["models"][0].Contains($k)) { $current["models"][0][$k] = $current["engine"][$k] }
        $current["engine"].Remove($k)
    }
}
$held = @(if ($current -ne $null) { $current["engine"].Keys | Where-Object { $generated -eq $null -or -not $generated["engine"].Contains($_) } })      # yours, for every model

# One item per model of the new config: Model (its catalog entry, $null for a pack this installer does not know),
# Now (its present entry in the config, $null for a new one), Path (its pack).
$served = New-Object System.Collections.ArrayList; $sourceIndex = $null
$lost = @(); $adapters = @()
if ($current -ne $null) {
    foreach ($e in $current["models"]) {
        if (Test-AdapterEntry $e) { $adapters += @{ Now = $e }; continue }
        $path = Resolve-ModelPath ([string]$e["model"])
        $m = Get-ModelByFile $path
        if ($m -ne $null -and @($served | Where-Object { $_.Model -eq $m }).Count -gt 0) { $m = $null }     # a second entry for one pack: left as it is
        if (Test-Path -LiteralPath $path -PathType Leaf) { [void]$served.Add(@{ Model = $m; Now = $e; Path = $path }) }
        else { $lost += @{ Model = $m; Now = $e } }
    }
}
$lost += $oldEntries; $adapters += $oldAdapters      # install-old.ps1
$lost += @(Get-AsideEntries)      # install-resume.ps1
$allGone = Test-AllGone      # install-resume.ps1
if ($served.Count -eq 0 -and (-not $allGone -or $SkipModel -or $RemoveModel.Count -gt 0)) {     # no working config: the packs that are in models\ are the installed ones
    foreach ($m in $script:ModelCatalog) {
        $path = Join-Path $modelsDir $m.FileName
        if (((Test-PackSize $path $m) -or (Test-HelperCut $path $m)) -and $(try { Test-BasaltMagic $path } catch { $true })) {      # one that cannot be read now counts; step 4 says so
            [void]$served.Add(@{ Model = $m; Now = $null; Path = $path }) }
    }
}
$again = @(Get-ModelsAgain $allGone)      # install-resume.ps1: set aside as damaged, or all that the configuration has
foreach ($tok in ($RemoveModel | ForEach-Object { $_ -split ',' } | Where-Object { $_.Trim() })) {
    $s = Find-Served $tok
    if ($s -eq $null -and @($lost | Where-Object { $_.Now["alias"] -ieq $tok.Trim() -or ($_.Model -ne $null -and $_.Model -eq (Get-ModelEntry $tok)) }).Count -gt 0) { continue }     # its pack is gone, so its entry goes anyway
    if ($s -eq $null) { if ($resumed) { continue }; Stop-Install "-RemoveModel: '$tok' is not in basalt_config.json. Nothing was changed." }      # resumed: that run had taken it out
    $served.Remove($s)
    Say-Ok "$(Get-ServedName $s) will no longer be served. Its pack stays; to free the space delete $($s.Path)"
}

# ---------------------------------------------------------------- 0. choose models, DeskDive, home model, settings
$picks = New-Object System.Collections.ArrayList
function Add-Pick([string]$Token) {     # $false when no model has that name
    if ($Token -ieq "all") { foreach ($m in $script:ModelCatalog) { if (-not $picks.Contains($m)) { [void]$picks.Add($m) } }; return $true }
    $m = Get-ModelEntry $Token
    if ($m -eq $null) { return $false }
    if (-not $picks.Contains($m)) { [void]$picks.Add($m) }
    return $true
}
$modelTokens = @($Models | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$modelsAsked = (-not $NonInteractive) -and (-not $SkipModel) -and ($modelTokens.Count -eq 0) -and ($RemoveModel.Count -eq 0) -and -not $resumed

if ($modelsAsked) {
    Write-Host "Select which tested models to install for Emerald:" -ForegroundColor Cyan
    Write-Host ""
    $begun = @()      # models whose download an earlier run began, for the default
    $olds = @(Get-OldModels)      # and those that come from the old folder
    foreach ($m in $script:ModelCatalog) {
        $tag = ""
        if ((Get-Served $m) -ne $null) { $tag = " [installed]" }
        elseif (Test-Path -LiteralPath (Join-Path $modelsDir $m.FileName)) { $tag = " [in models\, not in the config]" }
        elseif (Test-InOldFolder $m) { $tag = " [in the old folder]" }
        elseif (Get-BegunDownload $m) { $tag = " [download begun: $(Get-BegunDownload $m)]"; if (-not $begunDeclined) { $begun += $m } }
        elseif (Get-AgainTag $m) { $tag = Get-AgainTag $m }
        elseif (Test-OldDamaged $m) { $tag = " [in the old folder, but damaged or another version: it is downloaded]" }
        $ddTag = if (-not $m.DeskDive) { "DeskDive: NO (text-only)" } elseif ($m.DeskDiveNote) { "DeskDive: YES ($($m.DeskDiveNote))" } else { "DeskDive: YES" }
        Write-Host ("  [{0}] {1}{2}" -f $m.Number, $m.Label, $tag) -ForegroundColor White
        Write-Host ("      Size: {0}  |  {1}" -f $m.SizeText, $ddTag)
        Write-Host ("      {0}" -f $m.Summary) -ForegroundColor DarkGray
        if ((Get-Fit $m) -in "no", "tight") { Write-Host "      GPU memory: $(Get-FitText $m)" -ForegroundColor Yellow }
    }
    Write-Host ""
    $orDefault = if ($served.Count -gt 0) { "none" } else { "1" }
    if ($served.Count -gt 0) {
        Write-Host "Enter numbers separated by commas (e.g. 1 or 1,3) or 'all' to add models. Installed models stay installed."
        $prompt = "Models to add [default: none]"
    } else {
        Write-Host "Enter numbers separated by commas (e.g. 1 or 1,3), 'all', or 'none' to skip models."
        $prompt = "Models to install [default: 1 (Qwen4-35B-A3B)]"
    }
    if ($begun.Count + $olds.Count + $again.Count -gt 0) {
        $orDefault = (@($begun) + @($olds) + $again | ForEach-Object { $_.Number } | Sort-Object -Unique) -join ","
        $prompt = "$($prompt -replace ' \[.*$', '') [default: $orDefault]"
        if ($begun.Count -gt 0) { Write-Host "Enter goes on with the begun download: $(($begun | ForEach-Object { "$($_.Number) $($_.Alias)" }) -join ', ')." }
        $back = @($again | Where-Object { $begun -notcontains $_ -and $olds -notcontains $_ } | ForEach-Object { "$($_.Number) $($_.Alias)" })
        if ($back.Count -gt 0) { Write-Host "Enter brings back what is missing: $($back -join ', ')." }
        if ($olds.Count -gt 0) { Write-Host "Enter $(if ($begun.Count -gt 0) { "also " })takes the models of ${oldFolder}: $(($olds | ForEach-Object { "$($_.Number) $($_.Alias)" }) -join ', ')." }
    }
    $pick = Read-Answer $prompt {
        param($t)
        if ($t -match '^(none|skip|no|n|nein|non|nee|nej|nie)$') { return "none" }
        if (@($t -split '[,\s]+' | Where-Object { $_ -and $_ -ine "all" -and (Get-ModelEntry $_) -eq $null }).Count -eq 0) { $t }
    } "Enter numbers from 1 to $($script:ModelCatalog.Count), 'all', or 'none'; 'quit' stops the installer." $orDefault "Unrecognized choice '{0}'. Run the installer again and enter 1-$($script:ModelCatalog.Count), 'all', or 'none'. Nothing was changed." -Strict
    if ($pick -eq $null) { $pick = $orDefault }
    if ($pick -eq "none") { $SkipModel = $true }
    else { foreach ($t in ($pick -split '[,\s]+' | Where-Object { $_ })) { [void](Add-Pick $t) } }
} elseif (-not $SkipModel) {
    foreach ($t in $modelTokens) {
        if (-not (Add-Pick $t)) { Stop-Install "Unknown model '$t'. Valid names: $(($script:ModelCatalog | ForEach-Object { $_.Key }) -join ', '), all" }
    }
    if ($modelTokens.Count -eq 0 -and $RemoveModel.Count -eq 0) {
        foreach ($m in @(Get-OldModels) + $again) { [void](Add-Pick $m.Key) }
        if ($served.Count -eq 0 -and $picks.Count -eq 0) { [void](Add-Pick "qwen4") }
    }
}
if ($RemoveModel.Count -gt 0 -and $served.Count -eq 0 -and $picks.Count -eq 0) { Stop-Install "That would leave no model. Add another one first, or uninstall. Nothing was changed." }
# The picks join in the order of preference, after what is there. (Catalog order when they are fetched: the abliterated
# Qwen4 is built from the standard one.)
function Add-Picks {
    Confirm-Fit      # install-fit.ps1: asks about a model that does not fit the GPU's share of memory
    foreach ($k in $script:HomeOrder) {
        foreach ($m in $picks) {
            if ($m.Key -ne $k -or (Get-Served $m) -ne $null) { continue }
            $had = @($lost | Where-Object { $_.Model -eq $m } | ForEach-Object { $_.Now })      # its entry was there, its pack was not
            [void]$served.Add(@{ Model = $m; Now = $(if ($had.Count -gt 0) { $had[0] }); Path = (Join-Path $modelsDir $m.FileName) })
            foreach ($e in ($had | Select-Object -Skip 1)) { [void]$served.Add(@{ Model = $null; Now = $e; Path = (Join-Path $modelsDir $m.FileName) }) }      # a second entry for one pack
        }
    }
}
$hadPicks = $picks.Count -gt 0
Add-Picks
if ($hadPicks -and $served.Count -eq 0) { Stop-Install "No model is left to install. Nothing was changed." }

# DeskDive: on when asked for, else as it was.
$tomlText = Get-DeskDiveText      # install-old.ps1
$deskDiveWas = ($state -ne $null -and [bool]$state.deskdive) -or ($state -eq $null -and $tomlText -ne "")
$haveDeskDive = Test-Path -LiteralPath $deskdiveExe
$enableDeskDive = $deskDiveWas
$deskDiveAsked = $false
if ($DeskDive) { $enableDeskDive = $true }
elseif ($NoDeskDive) { $enableDeskDive = $false }
elseif ((-not $NonInteractive) -and (-not $PSBoundParameters.ContainsKey("SkipModel")) -and $RemoveModel.Count -eq 0 -and $haveDeskDive -and $served.Count -gt 0) {
    $deskDiveAsked = $true
    Write-Host ""
    Write-DeskDiveOffer
    if ($deskDiveWas) { $enableDeskDive = Read-YesNo "Keep DeskDive set up? [Y/n]" $true }
    else { $enableDeskDive = Read-YesNo "Set up DeskDive with Emerald? [y/N]" $false }
}
if ($enableDeskDive -and -not $haveDeskDive) {
    Say-Warn "bin\deskdive.exe is not in this folder, so DeskDive is not set up."
    $enableDeskDive = $false
}
if ($enableDeskDive -and @(Get-Sighted).Count -eq 0) {
    Say-Warn "DeskDive needs a model that can see, and none is installed or picked (Qwen4-35B-A3B, Qwen4 Abliterated, Muse Glimmer 1.5 or Mistral 5 Nano)."
    if ($deskDiveAsked -and (Read-YesNo "Add #1 (Qwen4-35B-A3B) for DeskDive? [Y/n]" $true)) {
        [void](Add-Pick "qwen4"); Add-Picks
    }
    if (@(Get-Sighted).Count -eq 0) {
        Say-Warn "DeskDive stays off. Add one of these models, then run: $(Get-InstallCommand "-SkipModel -DeskDive")"
        $enableDeskDive = $false
    }
}
$deskDiveItem = $null; $deskDiveChosen = $false
if ($enableDeskDive) {
    $sighted = @(Get-Sighted)
    if ($DeskDiveModel) {
        $deskDiveItem = Find-Served $DeskDiveModel
        if ($deskDiveItem -eq $null) { Stop-Install "-DeskDiveModel '$DeskDiveModel' is not installed or picked. Nothing was changed." }
        if (-not $sighted.Contains($deskDiveItem)) { Stop-Install "-DeskDiveModel '$DeskDiveModel' cannot see (text-only). Nothing was changed." }
        $deskDiveChosen = $true
    } else {
        # a model chosen earlier, or written into deskdive.toml by hand, stays; otherwise the best one installed
        $named = Get-TomlValue $tomlText "providers.emerald" "model"
        if ($named -and ($state -eq $null -or [bool]$state.deskdiveModelChosen -or $named -cne [string]$state.deskdiveModel)) {
            $s = Find-Served $named
            if ($s -ne $null -and $sighted.Contains($s)) { $deskDiveItem = $s; $deskDiveChosen = $true }
        }
        if ($deskDiveItem -eq $null) { $deskDiveItem = $sighted[0] }
    }
}

# The home model: -HomeModel, else one set in the config by hand, else one chosen earlier, else DeskDive's model, else the
# order of preference.
$homeItem = $null; $homeChosen = $false
$homeNow = if ($current -ne $null) { [string]$current["server"]["home-model"] } else { "" }
if ($HomeModel) {
    $homeItem = Find-Served $HomeModel
    if ($homeItem -eq $null) { Stop-Install "-HomeModel '$HomeModel' is not installed or picked. Nothing was changed." }
    $homeChosen = $true
}
if ($homeItem -eq $null -and $homeNow -and -not $ResetConfig -and ($generated -eq $null -or $homeNow -cne [string]$generated["server"]["home-model"])) {
    $homeItem = Find-Served $homeNow; $homeChosen = ($homeItem -ne $null)
}
if ($homeItem -eq $null -and $state -ne $null -and $state.homeChosen -and -not $ResetConfig) { $homeItem = Find-Served ([string]$state.homeChosen); $homeChosen = ($homeItem -ne $null) }
if ($homeItem -eq $null) { $homeItem = $deskDiveItem }
if ($homeItem -eq $null) { foreach ($k in $script:HomeOrder) { if ($homeItem -eq $null) { $homeItem = Find-Served $k } } }
if ($homeItem -eq $null -and $served.Count -gt 0) { $homeItem = $served[0] }
if ($modelsAsked -and -not $HomeModel -and $served.Count -gt 1) {
    Write-Host ""
    Write-Host "Home model: loaded at the start, and the one that answers when a request names no model." -ForegroundColor Cyan
    Write-Host ("  Installed or picked: " + (($served | ForEach-Object { if ($_.Model -ne $null) { "$($_.Model.Number) $(Get-ServedName $_)" } else { Get-ServedName $_ } }) -join ", "))
    $s = Read-Answer "Home model [default: $(Get-ServedName $homeItem)]" { param($t) Find-Served $t } "Enter the number or name of one of them." (Get-ServedName $homeItem) "Unrecognized home model '{0}'. Nothing was changed."
    if ($s -ne $null) { $homeItem = $s; $homeChosen = $true }
}
if ($enableDeskDive -and $served.Count -gt 1 -and $homeItem -ne $deskDiveItem) {
    $wait = if ($deskDiveItem.Model -ne $null -and $deskDiveItem.Model.Key -eq "mistral5") { "about 17 s" } else { "6 to 11 s" }   # Mistral 5 is the slow one to load
    Say-Warn "DeskDive uses $(Get-ServedName $deskDiveItem), which is not the home model: after a pause of 60 s it is unloaded, and the next step waits $wait for it."
}

# Context and image input per model: what was chosen before, then this run's switches or answers.
# The switches are for the models this run named, for every installed one when it named none; a named model that was
# declined (Confirm-Fit) counts as named, or its settings would go to the others.
# Not when the installer brings one back unasked, nor for that one ($begunOthers in install-resume.ps1).
$anyNamed = ($hadPicks -or $picks.Count -gt 0) -and ($modelsAsked -or @($modelTokens | Where-Object { $begunOthers -notcontains $_ }).Count -gt 0)
$targets = @($served | Where-Object { $_.Model -ne $null -and (-not $anyNamed -or ($picks.Contains($_.Model) -and $begunOthers -notcontains $_.Model.Key)) })
if ($anyNamed -and $targets.Count -eq 0 -and ($Context -or $Vision -or $NoVision)) {
    Say-Warn "-Context, -Vision and -NoVision are not used: they were for a model that is left out. The installed models keep their settings."
    $Context = ""; $Vision = $false; $NoVision = $false
}
foreach ($s in $served) {
    if ($s.Model -eq $null) { continue }
    $s.Context = "262k"; $s.Vision = [bool]$s.Model.Vision; $s.Forced = @()
    if ($ResetConfig) { continue }
    $old = if ($state -ne $null -and $state.choices -ne $null) { $state.choices.($s.Model.Key) } else { $null }
    if ($old -ne $null -and $old.context) { $s.Context = [string]$old.context }
    elseif ($s.Now -ne $null -and $script:LongContext.ContainsKey($s.Model.Key)) {
        $mc = ConvertTo-SafeInt64 $s.Now["max-context"]
        if ($mc -ne $null -and $mc -ge 1048576) { $s.Context = "1m" }
    }
    if ($old -ne $null -and $old.vision -ne $null) { $s.Vision = [bool]$old.vision }
}
$diskGiB = if ($ResetConfig -or $state -eq $null -or -not $state.diskCacheGiB) { 0 } else { [int]$state.diskCacheGiB }      # 0: not chosen
$idle = Get-IdleChoice $idleGiven
$idleUnasked = Test-IdleUnasked $idle $PSBoundParameters.ContainsKey("SkipModel")
if ($modelsAsked -and $targets.Count -gt 0 -and -not ($Context -or $Vision -or $NoVision -or $DiskCacheGiB)) {
    Write-Host ""
    Write-Host "Advanced settings: context size, image input, video input, conversation cache on disk, unloading an idle model." -ForegroundColor Cyan
    if (Read-YesNo "Change them? [y/N]" $false) { Read-AdvancedSettings; if (-not $idleUnasked) { Read-IdleChoice $idle } }
}
if ($idleUnasked) { Read-IdleOnce $idle }      # install-lib.ps1: an update is asked about an idle model
foreach ($s in $targets) {
    if ($Context) {
        if ($script:LongContext.ContainsKey($s.Model.Key)) {
            $s.Context = $Context
            $s.Forced += @("max-context", "kv", "spec", "embedding-gpu") + @($script:LongContext[$s.Model.Key].Extra.Keys)
        } elseif ($Context -eq "1m") { Say-Warn "$(Get-ServedName $s) has no 1M setting here; it stays at 262K." }
    }
    $v = $null
    if ($Vision) { $v = $true } elseif ($NoVision) { $v = $false } elseif ($askedVision.ContainsKey($s.Model.Key)) { $v = $askedVision[$s.Model.Key] }
    if ($v -ne $null) {
        if (-not $s.Model.VisionCost) { if ($v) { Say-Warn "$(Get-ServedName $s) is text-only: no image input." } }
        else { $s.Vision = $v; $s.Forced += Get-VisionKeys $s }
    }
}
Use-OldVideo
Set-VideoTargets
if ($deskDiveItem -ne $null -and $NoVision -and $targets.Contains($deskDiveItem)) { Say-Warn "DeskDive needs image input on $(Get-ServedName $deskDiveItem), so it stays on there." }
if ($DiskCacheGiB -gt 0) { $diskGiB = $DiskCacheGiB }
$autoDisk = Get-AutoDiskGiB
$diskCache = Get-DiskGiB

Write-Host ""
if ($served.Count -eq 0) {
    Say-Ok "Models: none (runtime setup only)"
} else {
    Say-Ok ("Models: " + (($served | ForEach-Object {
        $n = Get-ServedName $_
        if ($picks.Contains($_.Model)) { "$n (picked)" } else { "$n (installed)" }
    }) -join ", "))
}
$modelsPrefix = $modelsDir.TrimEnd('\') + '\'
$modelsPlaceNow = Get-ModelsPlace
$modelsPlaceAway = $modelsPlaceNow -ine $modelsDir -and $modelsPlaceNow -ine (Join-Path (Get-RealFolder $root) "models") -and -not [IO.Directory]::Exists($modelsPlaceNow) -and -not (Test-NewModelsPlace)
if (-not $firstRun) {      # the download's own config names a Qwen4 that nobody has installed yet
    foreach ($l in $lost) {
        if ($l.Later -or ($l.Model -ne $null -and (Get-Served $l.Model) -ne $null)) { continue }
        if ($modelsPlaceAway -and $l.Now["model"] -and (Resolve-ModelPath ([string]$l.Now["model"])).StartsWith($modelsPrefix, [StringComparison]::OrdinalIgnoreCase)) { continue }
        if ($tookOld -and (Write-OldLeft $l)) { continue }
        Say-Warn "'$($l.Now['model'])' is in basalt_config.json but not on the disk$(if ($served.Count -gt 0) { "; its entry is taken out" }). Pick the model again to download it."
    }
}
$script:allAdapters = @($adapters)
$adapters = @(Select-Adapters)      # install-lib.ps1
Show-AddedOldStaying                # install-old.ps1
foreach ($m in $script:ModelCatalog) {
    if ((Get-Served $m) -eq $null -and $served.Count -gt 0 -and (Test-PackSize (Join-Path $modelsDir $m.FileName) $m)) {
        Say-Ok "$($m.Alias) is in models\ but not served; to add it without a download: $(Get-InstallCommand "-Models $($m.Key)")"
    }
}
foreach ($m in $picks) { if ($m.LicenseLine) { Say-Ok $m.LicenseLine } }
if ($enableDeskDive) { Say-Ok "DeskDive desktop controller: on, with $(Get-ServedName $deskDiveItem)" }
else { Say-Ok "DeskDive desktop controller: off. To turn it on: $(Get-InstallCommand "-SkipModel -DeskDive")" }
Write-Host ""

# ---------------------------------------------------------------- 1. checks
Write-Host "Step 1: checking this computer" -ForegroundColor Cyan
$fatal = $false

Test-Computer $facts      # install-checks.ps1 judges what common.ps1 found out
if (-not $fatal) { Test-ModelsFit }

# What is still to do for each pack, and the disk space it takes: what is there already, partial downloads, hard links,
# the abliterated delta, the checkpoint Cascade-3 is converted from, and the table copy the engine writes at the first start.
$needBytes = [int64](1GB)   # on this folder's drive: runtime + cuBLAS + .venv + safety margin
$modelBytes = [int64]0      # in the models' place, which can be another drive (install-space.ps1)
$tableBytes = [int64]0; $tableFor = @(); $tables = @()
$modelPlan = @()
$q4 = $script:ModelCatalog[0]
$q4Path = Join-Path $modelsDir $q4.FileName
foreach ($m in $script:ModelCatalog) {     # in catalog order: the abliterated Qwen4 is built from the standard one
    $s = Get-Served $m
    if ($s -eq $null) { continue }
    $dest = Join-Path $modelsDir $m.FileName
    $picked = $picks.Contains($m)
    $partPath = $dest + ".part"
    $partBytes = if (Test-Path -LiteralPath $partPath) { [int64](Get-Item -LiteralPath $partPath).Length } else { [int64]0 }
    $srcFile = $null; $addBytes = [int64]0
    if ($s.Path -ine $dest) { $action = "elsewhere" }                     # the config names the pack in another folder
    elseif ($SkipModel -and $skipTyped -and -not $Verify) { $action = "keep" }      # install-resume.ps1; Enter at the list has them checked
    elseif (Test-HelperCut $dest $m) { $action = "cut" }                  # an earlier run was writing its helper model into it
    elseif (Test-PackSize $dest $m) {
        $action = switch (Get-KnownState $dest $m) { "verified" { "verified" } "header" { "header" } default { "unchecked" } }
    } elseif (-not $picked) { $action = "wrong-size" }
    else {
        $srcFile = Find-SourcePack $m
        if ($Source -and $srcFile -eq $null) { Say-Warn (Get-NoSourceText $m) }
        if ($srcFile -ne $null) {
            $noLink = if ($Link) { Get-NoLinkReason $srcFile $m.FileName }
            if ($noLink) { Say-Warn $noLink }
            if ($Link -and -not $noLink) { $action = "link" }
            else { $action = "copy"; $addBytes = Get-CopyBytes $srcFile $dest }
        } elseif ($m.Kind -eq "convert") {
            $action = "convert"
            if (Test-Converted $partPath $m) { $addBytes = [int64]0 }      # converted by an earlier run
            else {
                $bf16Dir = Join-Path $modelsDir ".cascade3-bf16"
                $haveBf16 = [int64]0
                if (Test-Path -LiteralPath $bf16Dir) {
                    $haveBf16 = [int64]((Get-ChildItem -LiteralPath $bf16Dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum)
                }
                # what a conversion that was cut off left behind is deleted before the next one writes
                $cutOff = [int64]((Get-ChildItem -LiteralPath $modelsDir -File -Force -ErrorAction SilentlyContinue |
                    Where-Object { $_.Name -like "*$($m.FileName).part.converting*" } | Measure-Object -Property Length -Sum).Sum)
                $addBytes = [Math]::Max([int64]0, [Math]::Max([int64]0, $m.SourceBytes - $haveBf16) + $m.Size + [int64](2GB) - $cutOff)
            }
        } else {
            $action = "download"
            $partComplete = Test-PackSize $partPath $m
            $addBytes = if ($partComplete) { [int64]0 } else { [Math]::Max([int64]0, $m.Size - $partBytes) + [int64](2GB) }
            $q4Served = Get-Served $q4
            $q4InModels = ($q4Served -ne $null -and $q4Served.Path -ieq $q4Path) -or (Test-PackSize $q4Path $q4)
            if ($m.Key -eq "qwen4-abliterated" -and -not $partComplete -and $q4InModels) {
                # the delta writes the 34.4 GB pack from the installed Qwen4 and a temporary 4.2 GB file; any existing .part is deleted first
                $deltaBin = Join-Path $dlDir "basalt-p3-delta.bin"
                $deltaPart = $deltaBin + ".part"
                $deltaHave = if (Test-Path -LiteralPath $deltaBin -PathType Leaf) { [int64](Get-Item -LiteralPath $deltaBin).Length }
                             elseif (Test-Path -LiteralPath $deltaPart -PathType Leaf) { [int64](Get-Item -LiteralPath $deltaPart).Length }
                             else { [int64]0 }
                $addBytes = [Math]::Max([int64]0, $m.Size - $partBytes)
                $deltaNeed = [Math]::Max([int64]0, $m.DeltaSize - $deltaHave)
                if ($deltaNeed -gt 0) { $needBytes += $deltaNeed + [int64](1GB) }      # the delta stays in .emerald
            }
        }
    }
    $modelBytes += $addBytes
    # one copy for the models that hold the same table: nothing more where any of them has it in models\ already
    $tableHere = @($script:ModelCatalog | Where-Object { $m.NgramTable -and $_.NgramTable -eq $m.NgramTable -and (Test-Path -LiteralPath ((Join-Path $modelsDir $_.FileName) + ".ngram")) }).Count -gt 0
    if ($m.NgramBytes -gt 0 -and $action -ne "elsewhere" -and -not $tableHere -and
        -not ($action -eq "link" -and (Test-Path -LiteralPath ($srcFile + ".ngram")))) {
        if ($tables -notcontains $m.NgramTable) { $tableBytes += $m.NgramBytes; $tables += $m.NgramTable }
        $tableFor += $m.Alias
    }
    $modelPlan += @{ Model = $m; Dest = $dest; Src = $srcFile; Action = $action }
}
Show-Leftovers      # install-resume.ps1
Show-ModelsAway     # install-space.ps1
$space = Test-DiskSpace $modelPlan $needBytes $modelBytes $tableBytes $tableFor      # install-space.ps1
if (-not $fatal) { Test-OneDrive $facts }      # install-onedrive.ps1
if (-not $fatal) { Test-PageFile $facts $space.Taken }      # install-memory.ps1
if (-not $fatal) { Show-DiskCache $space.Want }      # install-cache.ps1
if ($served.Count -eq 0) { if ($Port) { Say-Warn "-Port does nothing without a model." } }
elseif (-not $fatal) { Select-Port }      # install-port.ps1
if (-not $fatal) { Show-BatteryHint $modelPlan }      # install-awake.ps1
if (-not $fatal -and -not $DryRun -and $script:makeModelsPlace) {
    try { [void][IO.Directory]::CreateDirectory($script:makeModelsPlace); Say-Ok "made the folder $($script:makeModelsPlace), where models\ leads" }
    catch { Say-Fail "models\ is a link to $($script:makeModelsPlace), which is not there and cannot be made: $($_.Exception.Message)"; $fatal = $true }
}
if ($fatal) {
    if ($modelsAsked) { Save-Begun $PSBoundParameters }
    Write-Host ""
    Say-Fail "Fix the problems above and run the installer again. Nothing was changed.$(if (($modelsAsked -or $resumed) -and -not $DryRun) { " Your answers are kept for the next run." })"
    if ($ignorable) { Write-Host "To install all the same: $(Get-InstallCommand "-IgnoreChecks")" }
    exit 1
}

Save-Begun $PSBoundParameters      # install-resume.ps1: a run that is cut off from here on can go on with these choices

# From here to the end of step 8 the computer is kept awake once something is downloaded or converted (install-awake.ps1).
# The finally also runs after exit and Ctrl+C. The steps inside it are not indented.
$script:OnFetch = { Start-Awake }      # common.ps1's Get-Download calls it
try {

# ---------------------------------------------------------------- 2. cuBLAS, and FFmpeg
Install-Cublas     # install-cublas.ps1
Install-Video      # video.ps1

# ---------------------------------------------------------------- 3. python
Write-Host ""
Write-Host "Step 3: Python environment" -ForegroundColor Cyan
$uv = $null; $UvHint = ""
$localUv = Join-Path $uvDir "uv.exe"
if (-not $ForceDownloadUv) { $uv = Find-PathUv $uvVersion }
if ($uv) { }
elseif ((Test-Path -LiteralPath $localUv) -and ((& $localUv --version) -match [regex]::Escape($uvVersion))) {
    $uv = $localUv; Say-Ok "already done: uv $uvVersion in $uvDir"
} else {
    Say-Do "downloading the official uv $uvVersion for Windows ARM64"
    if ($DryRun) { Say-Dry "download $uvUrl, check SHA-256 $uvSha, extract uv.exe into $uvDir"; $uv = $localUv }
    else {
        $uvZip = Join-Path $dlDir "uv.zip"
        Save-Download $uvUrl $uvZip 15590791
        $h = (Get-FileHash -LiteralPath $uvZip -Algorithm SHA256).Hash
        if ($h -ine $uvSha) { Remove-Item -LiteralPath $uvZip -Force; throw "SHA-256 of the uv download does not match the pinned value ($h)." }
        Say-Ok "uv SHA-256 matches the pinned value"
        [void][IO.Directory]::CreateDirectory($uvDir)
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $za = [IO.Compression.ZipFile]::OpenRead($uvZip)
        try {
            $ent = $za.Entries | Where-Object { $_.Name -ieq "uv.exe" } | Select-Object -First 1
            [IO.Compression.ZipFileExtensions]::ExtractToFile($ent, $localUv, $true)
        } finally { $za.Dispose() }
        Remove-Item -LiteralPath $uvZip -Force
        $uv = $localUv
        Say-Ok "uv installed: $(& $uv --version)"
    }
}

$stampFile = Join-Path $script:StateDir "venv.stamp"
$stamp = ((Get-FileHash -LiteralPath (Join-Path $root "pyproject.toml") -Algorithm SHA256).Hash + (Get-FileHash -LiteralPath (Join-Path $root "uv.lock") -Algorithm SHA256).Hash)
$venvOk = $false; $noPdfium = $false
if ((Test-Path -LiteralPath $venvPy) -and (Test-Path -LiteralPath $stampFile) -and ((Get-Content -LiteralPath $stampFile -Raw).Trim() -eq $stamp)) {
    $has = Test-Venv $venvPy; $venvOk = $has -in 0, 3; $noPdfium = $has -eq 3
}
# Another kind of environment makes uv delete .venv first. While Emerald runs from it that would stop half way.
$venvKind = Get-VenvKind $venvPy
$venvBusy = $venvKind -and $venvKind -ne "win-arm64 3.13" -and (Test-Running $venvPy)
if ($venvOk -and $venvKind -notlike "win-arm64*") {
    if ($venvBusy) { Say-Warn "the Python environment is one for x64, which Windows has to emulate. It is in use: stop Emerald and run the installer again to replace it." }
    else { Say-Do "the Python environment is one for x64, which Windows has to emulate; it is built again for Arm"; $venvOk = $false }
}
$uvArgs = @("sync", "--python", $script:UvPython, "--locked", "--group", "installer")
if ($venvOk -and $noPdfium) {
    if ($DryRun) { Say-Dry "put PDFium, which draws scanned PDF pages, back into .venv" }
    elseif (Restore-Pdfium $uv $venvPy $root) { Say-Ok "Python environment ready" }
}
elseif ($venvOk) { Say-Ok "already done: .venv matches uv.lock (with locked huggingface_hub)" }
elseif ($DryRun) { Say-Dry "run '$uv $uvArgs' in $root" }
else {
    if ($venvBusy) { Stop-Install "The Python environment (.venv, $venvKind) has to be replaced, and it is in use. Stop Emerald and run the installer again." }
    Say-Do "building .venv from uv.lock (including pinned huggingface_hub)"
    Start-Awake
    Push-Location -LiteralPath $root
    try {
        Invoke-Uv $uv $uvArgs
        # not after a proxy or a certificate refused: a second try signs in again, and too many wrong passwords lock an account
        if ($LASTEXITCODE -ne 0 -and -not $script:ProxyRefused -and -not $script:CertRefused) { Invoke-UvWithOtherPython $uv $uvArgs }
        # an update without a network: when only the package with PDFium is new, Emerald runs without it. Without a word: the reason is above
        if ($LASTEXITCODE -ne 0 -and -not $script:ProxyRefused -and -not $script:CertRefused) { Invoke-Uv $uv ($uvArgs + "--offline" + "--no-install-package" + "pypdfium2") 6>$null }
        if ($LASTEXITCODE -ne 0) { Stop-Install $(if ($script:ProxyRefused) { Get-ProxyAdvice "https://pypi.org/" } elseif ($script:CertRefused) { Get-CertificateAdvice $script:CertUrl } else { "uv sync --locked --group installer failed (exit $LASTEXITCODE). Check your internet connection and run the installer again.$(Get-UnusedProxyHint)$UvHint" }) }
    } finally { Pop-Location }
    [void][IO.Directory]::CreateDirectory($script:StateDir)
    [IO.File]::WriteAllText($stampFile, $stamp)
    if ((Test-Venv $venvPy) -ne 3 -or (Restore-Pdfium $uv $venvPy $root)) { Say-Ok "Python environment ready" }
}

# ---------------------------------------------------------------- 4. model packs
Write-Host ""
Write-Host "Step 4: model packs" -ForegroundColor Cyan

if ($modelPlan.Count -eq 0) { Say-Ok "skipped (no models). Run the installer again anytime to add models." }
foreach ($item in $modelPlan) {
    $m = $item.Model; $dest = $item.Dest; $srcFile = $item.Src; $act = $item.Action
    $part = $dest + ".part"
    Write-Host ""
    Write-Host ("  -> {0} ({1})" -f $m.Label, $m.FileName) -ForegroundColor White

    if ($act -eq "elsewhere") { Say-Ok "served from $((Get-Served $m).Path) (your setting); not checked"; continue }
    if ($act -eq "keep") { Say-Ok "in models\, not looked at (-SkipModel)"; continue }
    if ($act -eq "wrong-size") { Say-Warn "the file in models\ does not have the pack's size, so it is damaged or another version. To replace it: $(Get-InstallCommand "-Models $($m.Key)")"; continue }
    if ($act -eq "verified" -and -not $Verify) { Say-Ok "already installed and verified in models\"; continue }
    if ($act -eq "header" -and -not $Verify) { Say-Ok "already in models\ (only its header was checked: there is no pinned hash for it yet)"; continue }
    if ($act -eq "cut") {
        if ($DryRun) { Say-Dry "put $dest back as it was before an earlier run was cut off while it wrote the helper model into it, and check its SHA-256" }
        else { [void](Restore-CutPack $dest $m) }
        continue
    }
    if ($act -in "verified", "header", "unchecked") {
        if ($DryRun) { Say-Dry "check $dest (header, size and pinned SHA-256)" }
        elseif (-not (Confirm-Pack $dest $dest $m "aside")) { exit 1 }
        continue
    }

    if ($act -in "link", "copy") {
        $table = $srcFile + ".ngram"
        $linkTable = $act -eq "link" -and $m.NgramBytes -gt 0 -and (Test-Path -LiteralPath $table) -and -not (Test-Path -LiteralPath ($dest + ".ngram"))
        if ($DryRun) {
            Say-Dry "$act $srcFile -> $dest, then check its SHA-256"
            if ($linkTable) { Say-Dry "link $table as well" }
            continue
        }
        $good = Test-PackHeader $srcFile $m; $srcHash = ""      # read before anything is linked or copied: when that fails, nothing is left here
        if (-not $good) { Say-Fail "$srcFile is not a .basalt pack (wrong header)."; Stop-RefusedPack $srcFile }
        if (-not (Test-PackSize $srcFile $m)) { Say-Fail "$srcFile has $((Get-Item -LiteralPath $srcFile).Length) bytes, so it is not the $($m.FileName) this installer expects ($($m.Size) bytes)."; Stop-RefusedPack $srcFile }
        if ($act -eq "link" -and $m.Hashes.Count -gt 0) {
            $srcHash = Read-PackHash $srcFile $m
            if ((Get-PackHashes $m) -notcontains $srcHash) { Say-Fail "$($m.FileName) has SHA-256 $srcHash, which is not the pinned one."; Stop-RefusedPack $srcFile }
        }
        [void][IO.Directory]::CreateDirectory($modelsDir)
        Move-OtherAside $dest
        if ($act -eq "link") {
            try {
                New-HardLink $dest $srcFile
                Say-Ok "hard-linked $srcFile (no extra disk space)"
            } catch {
                Assert-CopyFits $srcFile $dest $_.Exception.Message      # step 1 did not count this copy
                Say-Warn "hard link failed ($($_.Exception.Message)); copying instead"
                $act = "copy"
            }
        }
        if ($act -eq "copy") {
            $tmp = $dest + ".copying"
            Say-Do ("copying {0}, please wait" -f (Format-GB (Get-Item -LiteralPath $srcFile).Length))
            Copy-Pack $srcFile $tmp $m
            if (-not (Confirm-Pack $tmp $dest $m "delete")) { Stop-RefusedPack $srcFile }
        } elseif (-not (Confirm-Pack $dest $dest $m "unlink" $srcHash)) { Stop-RefusedPack $srcFile }
        if ($linkTable -and $act -eq "link") {
            try { New-HardLink ($dest + ".ngram") $table; Say-Ok "hard-linked its table copy too (saves 11.5 GB and writing it at the first start)" }
            catch { Say-Warn "the table copy $table could not be linked ($($_.Exception.Message)); the first start writes a new one" }
        }
        continue
    }

    if ($act -eq "convert") {
        if ($DryRun) {
            if (Test-Converted $part $m) { Say-Dry "check the converted pack an earlier run left ($part) and give it its name" }
            else { Say-Dry "download $($m.Repo) @ $($m.Revision.Substring(0,8)) (63 GB BF16), convert it with tools\convert\convert.py to $dest (19.7 GB), then delete the download" }
            continue
        }
        [void][IO.Directory]::CreateDirectory($modelsDir)
        Move-OtherAside $dest
        $preSha = ""
        if (Test-Converted $part $m) { Say-Ok "the conversion was finished by an earlier run" }
        else {
            Say-Do "downloading $($m.Repo) (63 GB, goes on where it stopped) and converting it to NVFP4 (about 8 minutes)..."
            $fetch = @("-I", (Join-Path $PSScriptRoot "cascade3-fetch.py"), $m.Repo, $m.Revision, $root, $part)
            if ($m.Hashes.Count -gt 0) { $fetch += @("--sha256", $m.Hashes[0]) }      # checked before the 63 GB are deleted
            Start-Awake
            Invoke-ThroughProxy { & $venvPy $fetch }
            if ($LASTEXITCODE -ne 0) { Stop-Install $(if ($script:ProxyRefused) { Get-ProxyAdvice } else { "The Cascade-3 download or conversion did not finish; the reason is above. Run the installer again to go on." }) }
            if ($m.Hashes.Count -gt 0) { $preSha = $m.Hashes[0] }
        }
        if (-not (Confirm-Pack $part $dest $m "aside" $preSha)) { exit 1 }
        continue
    }

    # A pack from Hugging Face: the abliterated one as a delta on the installed Qwen4 when that is the right revision.
    $url = "https://huggingface.co/$($m.Repo)/resolve/$($m.Revision)/"
    $q4Served = Get-Served $q4
    $q4InModels = ($q4Served -ne $null -and $q4Served.Path -ieq $q4Path) -or (Test-PackSize $q4Path $q4)
    if ($DryRun) {
        if ($m.Key -eq "qwen4-abliterated" -and -not (Test-PackSize $part $m) -and $q4InModels) { Say-Dry "download the 4.2 GB delta from $($m.Repo) and apply it to $q4Path (the whole 34.4 GB pack when that is another revision)" }
        else { Say-Dry "download $($m.FileName) ($(Format-GB $m.Size)) from $($m.Repo) @ $($m.Revision.Substring(0,8)) into models\ (resumable), then check its SHA-256" }
        continue
    }
    [void][IO.Directory]::CreateDirectory($modelsDir); [void][IO.Directory]::CreateDirectory($dlDir)
    Move-OtherAside $dest
    $partDone = Test-PackSize $part $m
    if ($m.Key -eq "qwen4-abliterated" -and -not $partDone -and (Test-DeltaBase $m)) {
        Say-Do "the standard Qwen4 is installed: using the 4.2 GB delta instead of the 34.4 GB download"
        $deltaBin = Join-Path $dlDir "basalt-p3-delta.bin"
        $deltaPy = Join-Path $dlDir "apply_basalt_delta.py"
        foreach ($f in $deltaPy, ($deltaPy + ".part")) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
        Save-Download ($url + $m.DeltaScript) $deltaPy 0
        $h = (Get-FileHash -LiteralPath $deltaPy -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($h -ine $m.DeltaScriptHash) {
            Remove-Item -LiteralPath $deltaPy -Force
            Stop-Install "apply_basalt_delta.py from $($m.Repo) has SHA-256 $h, not the pinned one. It was not run and is deleted."
        }
        $deltaHashOut = @{}
        if (-not (Test-Path -LiteralPath $deltaBin) -or (Get-Item -LiteralPath $deltaBin).Length -ne $m.DeltaSize) { Save-Download ($url + $m.DeltaFile) $deltaBin $m.DeltaSize -HashOut $deltaHashOut }
        $h = if ($deltaHashOut["sha256"]) { [string]$deltaHashOut["sha256"] } else { (Get-FileHash -LiteralPath $deltaBin -Algorithm SHA256).Hash.ToLowerInvariant() }
        if ($h -ine $m.DeltaHash) {
            Remove-Item -LiteralPath $deltaBin -Force
            Stop-Install "The delta has SHA-256 $h, not the pinned one. It was deleted; run the installer again."
        }
        Say-Ok "delta and its script have the pinned SHA-256"
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }      # a cut-off download of the whole pack
        Say-Do "building $($m.FileName) from $($q4.FileName) and the delta, about 2 minutes..."
        $outHash = @{}
        $dRc = Invoke-DeltaApply $venvPy $deltaPy $q4Path $deltaBin $part $m.Size $outHash
        if ($dRc -ne 0) {
            Say-Do "looking whether $($q4.FileName) can be read, 1 to 3 minutes"
            try { $q4Hash = Get-LargeFileSha256 $q4Path } catch { Stop-Unreadable $q4Path $q4 $_.Exception }
            if ($q4Hash -ine $m.DeltaBaseHash) {
                if ((Get-PackHashes $q4) -notcontains $q4Hash) {
                    if (-not (Confirm-Pack $q4Path $q4Path $q4 "aside" $q4Hash)) { exit 1 }
                }
                Save-VerifiedStamp $q4Path $q4Hash
                Stop-Install "$($q4.FileName) has SHA-256 $q4Hash, not the revision the delta was made from. Run the installer again."
            }
            Stop-Install "Applying the delta failed (exit $dRc); the reason is above. Run the installer again."
        }
        if (-not (Confirm-Pack $part $dest $m "delete" ([string]$outHash["sha256"]))) { exit 1 }
        Remove-Item -LiteralPath $deltaBin, $deltaPy -Force -ErrorAction SilentlyContinue
        continue
    }
    if (-not $partDone) { Say-Do ("downloading {0} ({1}) from Hugging Face (Ctrl+C is safe; running this again goes on)" -f $m.FileName, (Format-GB $m.Size)) }
    $dlHash = @{}
    try { Get-Download ($url + $m.FileName) $dest $m.Size -KeepPart -HashOut $dlHash }
    catch {
        if ($script:ProxyRefused -or $script:CertRefused -or $script:PageAnswered) { Stop-Install $_.Exception.Message }
        # huggingface_hub starts the file from the beginning, so it only steps in when nothing arrived the plain way.
        if ((Test-Path -LiteralPath $part) -and (Get-Item -LiteralPath $part).Length -gt 0) { Stop-Install "The download was cut off ($($_.Exception.Message)). What arrived is kept; run the installer again to go on." }
        Say-Warn "direct download failed ($($_.Exception.Message)); trying huggingface_hub"
        $hfExit = Save-FromHub $m.Repo $m.FileName $m.Revision $part
        if ($hfExit -ne 0) { Stop-Install "The download of $($m.FileName) did not finish. Check your internet connection and run the installer again." }
    }
    if (-not (Confirm-Pack $part $dest $m "delete" ([string]$dlHash["sha256"]))) { exit 1 }
    if ($m.DeltaFile) {      # left by a run that was cut off after it had built this pack
        foreach ($f in $m.DeltaFile, $m.DeltaScript) { Remove-Item -LiteralPath (Join-Path $dlDir (Split-Path -Leaf $f)) -Force -ErrorAction SilentlyContinue }
    }
}

# ---------------------------------------------------------------- 5. basalt_config.json & DeskDive config
Write-Host ""
Write-Host "Step 5: configuration (basalt_config.json & DeskDive)" -ForegroundColor Cyan

$finalCfg = $null
if ($served.Count -eq 0) {
    Say-Ok $(if (Test-Path -LiteralPath $cfgPath) { "no model is installed, so basalt_config.json stays as it is" } else { "no model is installed yet, so there is no basalt_config.json; the installer writes it with the first model$(if ($tookOld) { ", and your settings from $oldFolder come along then" })" })
    if (-not $DryRun) { Clear-AsideNotes }
} else {
    if ($homeItem -ne $null -and $served.IndexOf($homeItem) -ne 0) { $served.Remove($homeItem); $served.Insert(0, $homeItem) }      # clients that take the first model get this one
    $newEntries = New-Object System.Collections.ArrayList; $entries = New-Object System.Collections.ArrayList
    foreach ($s in $served) {
        $isHome = ($s -eq $homeItem)
        if ($s.Model -eq $null) { [void]$entries.Add($s.Now); continue }      # not one of ours: as it is
        $new = New-Entry $s $isHome
        [void]$newEntries.Add($new)
        $forced = @($s.Forced)
        $wrong = if ($s.Now -ne $null) { Get-WrongGpu $s.Now["gpu"] }
        if ($wrong -ne $null) { $forced += "gpu"; Say-Warn "`"gpu`" of $(Get-ServedName $s) named GPU $($wrong.Index), $($wrong.Name), which cannot run Emerald. It is $(Get-GpuNumber) now." }
        $curVision = if ($s.Now -ne $null -and $s.Now.Contains("vision")) { $s.Now["vision"] } elseif (-not $ResetConfig -and $current -ne $null -and $current["engine"].Contains("vision")) { $current["engine"]["vision"] } else { $null }
        if ($s -eq $deskDiveItem -and ("$curVision".Trim() -in "", "off", "False", "True")) { $forced += Get-VisionKeys $s }
        if ($s.Now -ne $null -and -not $s.Now["alias"]) { $forced += "alias" }
        if ($isHome -and ($idle.Given -or ($homeNow -and (Get-ServedName $s) -cne $homeNow))) { $forced += "idle-unload" }
        $now = if ($ResetConfig) { $null } else { $s.Now }
        $own = Join-Path $modelsDir $s.Model.FileName
        if ($s.Now -ne $null -and $s.Path -ine $own) { $new["model"] = $s.Now["model"] }                                      # its pack is in another folder
        elseif ($now -ne $null -and (Resolve-ModelPath ([string]$now["model"])) -ine $own) { $forced += "model" }      # was there; it is in models\ now
        [void]$entries.Add((Merge-Settings $now (Get-GeneratedEntry $s.Model) $new $forced $held))
    }
    foreach ($a in $adapters) { [void]$entries.Add($a) }      # as they are
    $homeName = [string]$entries[0]["alias"]; if (-not $homeName) { $homeName = ([string]$entries[0]["model"] -split '[\\/]')[-1] }

    $newEngine = [ordered]@{
        "vram-reserve-mib"            = 1024
        "ram-reserve-mib"             = 4096
        "conversation-cache-mib"      = (Get-CacheMiB)
        "conversation-cache-disk-mib" = $diskCache * 1024
        "gpu-wait"                    = "lazy"
    }
    if ((Get-DiskQueueMiB) -gt 0) { $newEngine["conversation-cache-disk-queue-mib"] = Get-DiskQueueMiB }
    if ($served.Count -gt 1 -or @($served | Where-Object { $_.Model -ne $null -and $_.Model.Key -eq "mistral5" }).Count -gt 0) {
        $newEngine["conversation-cache-disk-min-tokens"] = 2048
    }
    # What is recorded as the installer's: the port this run chose, else the one it chose before (yours is kept by the merge).
    $recorded = if ($generated -ne $null -and $generated["server"] -ne $null -and $generated["server"]["port"]) { $generated["server"]["port"] } else { $script:DefaultPort }
    if ($script:forcePort -or $current -eq $null -or $firstRun -or $ResetConfig) { $recorded = $script:serverPort }
    $newServer = [ordered]@{ host = "127.0.0.1"; port = $recorded; "network-control" = $false }
    if ($served.Count -gt 1) { $newServer["home-model"] = $homeName }

    $nowEngine = $null; $nowServer = $null; $wasEngine = $null; $wasServer = $null
    if ($current -ne $null -and -not $ResetConfig) { $nowEngine = $current["engine"]; $nowServer = $current["server"] }
    if ($generated -ne $null) { $wasEngine = $generated["engine"]; $wasServer = $generated["server"] }
    # a size of your own stays when the context changes, unless the new context needs more (0 turns the cache off)
    $forcedEngine = @(); if (Test-DiskForced) { $forcedEngine += $script:DiskKey }
    $finalCfg = [ordered]@{
        version = 2
        models  = $entries
        engine  = (Merge-Settings $nowEngine $wasEngine $newEngine $forcedEngine)
        server  = (Merge-Settings $nowServer $wasServer $newServer @(@("home-model") + @(if ($script:forcePort) { "port" })))
    }
    Show-ShareSettings; Show-BadNumbers $finalCfg      # install-old.ps1
    $newText = (ConvertTo-PlainJson $finalCfg) + "`r`n"
    $nowText = $onDiskText + "`r`n"
    $what = "{0} model(s){1}{2}" -f $served.Count, $(if ($served.Count -gt 1) { ", home model $homeName" } else { ": $homeName" }), $(if ($adapters.Count -gt 0) { ", $($adapters.Count) adapter(s)" })
    if (-not $DryRun) { [void](Save-TotalsModel $cfgPath) }
    if ($newText -ceq $nowText) { Say-Ok "already right: basalt_config.json ($what)" }
    elseif ($DryRun) { Say-Dry "write basalt_config.json ($what)$(if ($current -ne $null) { ", with what you changed in it" })$(if (Test-Path -LiteralPath $cfgPath) { "; the present file is kept as a .bak file" })" }
    else {
        $kept = if (Test-Path -LiteralPath $cfgPath) { "; the file before it is $(Backup-File $cfgPath)" } else { "" }
        [IO.File]::WriteAllText($cfgPath, $newText)
        Say-Ok "wrote basalt_config.json ($what)$kept"
    }
    if (-not $DryRun) {
        [void][IO.Directory]::CreateDirectory($script:StateDir)
        $record = [ordered]@{ version = 2; models = $newEntries; engine = $newEngine; server = $newServer }
        [IO.File]::WriteAllText($generatedPath, (ConvertTo-PlainJson $record) + "`r`n")
        Clear-AsideNotes
        Save-AsideEntries
    }
}

Copy-OldTotals; Copy-OldDeskDive      # install-old.ps1

# deskdive.toml: written once; afterwards only the settings that follow from the config or this run's switches change.
$deskDiveName = ""
if ($enableDeskDive) {
    $at = -1; for ($i = 0; $i -lt $served.Count; $i++) { if ($served[$i] -eq $deskDiveItem) { $at = $i } }
    $deskDiveName = [string]$finalCfg.models[$at]["alias"]
    $slow = $deskDiveItem.Model.Key -eq "mistral5"
    $endpoint = (Format-ServerAddress $finalCfg.server) + "/v1"
    if (-not $tomlText) {
        $mode = if ($DeskDiveMode) { $DeskDiveMode } else { "step_confirm" }
        if ($DryRun) { Say-Dry "write deskdive.toml ($endpoint, model $deskDiveName, $mode) and run bin\deskdive.exe --config deskdive.toml self-check" }
        else {
            [IO.File]::WriteAllText($deskdiveToml, (New-DeskDiveToml $endpoint $deskDiveName $mode $slow))
            Save-DeskDiveAddress $endpoint
            Say-Ok "wrote deskdive.toml (model $deskDiveName, mode $mode)"
        }
    } elseif ((Get-TomlValue $tomlText "providers.emerald" "endpoint") -eq $null) {
        Say-Warn "deskdive.toml has no [providers.emerald] endpoint, so it is left as it is. For a new one, delete it and run: $(Get-InstallCommand "-SkipModel -DeskDive")"
        $deskDiveName = ""
    } else {
        $t = $tomlText
        $ep = Get-TomlValue $t "providers.emerald" "endpoint"
        $follows = Test-FollowsConfig $ep $endpoint
        if ($follows) { $t = Set-TomlValue $t "providers.emerald" "endpoint" "`"$endpoint`"" } else { $endpoint = $ep }
        if ((Get-TomlValue $t "providers.emerald" "model") -cne $deskDiveName) { $t = Set-TomlValue $t "providers.emerald" "model" "`"$deskDiveName`"" }
        $timeout = Get-TomlValue $t "providers.emerald" "timeout_secs"
        if ($slow -and $timeout -eq $null) { $t = Set-TomlValue $t "providers.emerald" "timeout_secs" "120" }
        elseif (-not $slow -and $timeout -eq "120") { $t = Set-TomlValue $t "providers.emerald" "timeout_secs" $null }
        if ($DeskDiveMode -and (Get-TomlValue $t "control" "execution_mode") -cne $DeskDiveMode) { $t = Set-TomlValue $t "control" "execution_mode" "`"$DeskDiveMode`"" }
        if ($t -ceq $tomlText) { Say-Ok "already right: deskdive.toml (model $deskDiveName)" }
        elseif ($DryRun) { Say-Dry "change deskdive.toml (model $deskDiveName, $endpoint), keeping the present one as a .bak file" }
        else {
            $kept = Backup-File $deskdiveToml
            [IO.File]::WriteAllText($deskdiveToml, $t)
            if ($follows) { Save-DeskDiveAddress $endpoint }
            Say-Ok "changed deskdive.toml (model $deskDiveName, $endpoint); the file before it is $kept"
        }
    }
    if ($deskDiveItem.Model.DeskDiveNote) { Say-Ok "note: with DeskDive $(Get-ServedName $deskDiveItem) is $($deskDiveItem.Model.DeskDiveNote); Qwen4 is the fastest" }
} elseif ($tomlText -and (Test-Path -LiteralPath $deskdiveToml)) {
    if ($DryRun) { Say-Dry "put deskdive.toml away as a .bak file (DeskDive is off)" }
    else {
        $kept = Backup-File $deskdiveToml
        Remove-Item -LiteralPath $deskdiveToml -Force
        Say-Ok "DeskDive is off: deskdive.toml is now $kept"
    }
}

# This run's choices, for the next one. With the config they belong to, before anything else can be cut off.
if (-not $DryRun) {
    [void][IO.Directory]::CreateDirectory($script:StateDir)
    $keys = New-Object System.Collections.ArrayList; $choices = [ordered]@{}
    foreach ($s in $served) {
        if ($s.Model -eq $null) { continue }
        [void]$keys.Add($s.Model.Key)
        $choices[$s.Model.Key] = [ordered]@{ context = $s.Context; vision = [bool]$s.Vision }
    }
    $record = [ordered]@{
        startMenuName       = $StartMenuName
        autostart           = (Test-Autostart)    # step 7 corrects it
        deskdive            = [bool]$enableDeskDive
        deskdiveModel       = $deskDiveName
        deskdiveModelChosen = [bool]$deskDiveChosen
        homeChosen          = $(if ($homeChosen -and $homeItem -ne $null) { Get-ServedName $homeItem } else { "" })
        diskCacheGiB        = $diskGiB
        idleMinutes         = $idle.Saved
        diskCacheAutoGiB    = $autoDisk           # chosen by the free space, for so many models
        diskCacheAutoModels = @(Get-CacheModels).Count
        models              = $keys
        choices             = $choices
        settingsFrom        = (Get-SettingsFrom)
        oldFolder           = (Get-NotedFolder)
        oldSettings         = $script:oldAnswer      # $null: not asked
        installedAt         = (Get-Date).ToString("s")
    }
    [IO.File]::WriteAllText($script:StateFile, (ConvertTo-PlainJson $record) + "`r`n")
    Remove-Begun      # the configuration and this record hold the choices now
}

# ---------------------------------------------------------------- 6. doctor + config check
Write-Host ""
Write-Host "Step 6: checking the install" -ForegroundColor Cyan
if ($DryRun) {
    Say-Dry "run bin\basalt.exe doctor --config basalt_config.json and bin\basalt.exe config check basalt_config.json"
    if ($enableDeskDive) { Say-Dry "run bin\deskdive.exe --config deskdive.toml self-check" }
} else { Test-Installation }

# ---------------------------------------------------------------- 7. shortcuts
Write-Host ""
Write-Host "Step 7: Start Menu shortcuts" -ForegroundColor Cyan
Install-Shortcuts $record      # install-shortcuts.ps1

# ---------------------------------------------------------------- 8. the helper model of Cascade-3, when there is one to add
$blocked = @($problems | Where-Object { $_.Blocks }).Count -gt 0
if (-not $blocked) { foreach ($item in $modelPlan) { Add-Helper $item } }      # install-helper.ps1; last, because the installation is whole without it

} finally { Stop-Awake }

Write-Host ""
if ($DryRun) { Write-Host "Dry run finished. Nothing was changed." -ForegroundColor Cyan; exit 0 }
if ($blocked) {      # the shortcuts and the record of this run are there all the same: Uninstall and the next run need them
    Write-Host "Emerald is not ready yet: a check of the installation failed." -ForegroundColor Red
    Show-Problems
    Write-Host ""
    Write-Host "The models, the configuration and the shortcuts are in place. The next run keeps them and checks again."
    exit 2
}
if ($served.Count -eq 0) { Write-Host "Emerald is set up, but it has no model yet." -ForegroundColor Yellow }
elseif ($problems.Count -gt 0) { Write-Host "Emerald is installed, but a check failed; it is named at the end." -ForegroundColor Yellow }
else { Write-Host "Emerald is installed." -ForegroundColor Green }
if ((Get-OurServer) -ne $null) { Say-Warn "Emerald is running with its earlier settings. Stop and start it to use the new ones." }
if ($finalCfg -ne $null) {
    Write-Host "Open the Start Menu, find '$StartMenuName', and click 'Start Emerald'."
    Write-Host "Then open $(Get-ServerAddress $cfgPath)/ in your browser."
    Write-Host ""
    Write-Host "Model names to put in the `"model`" field of an API request (spell them exactly like this):"
    foreach ($e in $finalCfg.models) {
        $n = if ($e["alias"]) { [string]$e["alias"] } else { ([string]$e["model"] -split '[\\/]')[-1] }
        Write-Host ("  {0}{1}" -f $n, $(if ($finalCfg.models.Count -gt 1 -and $adapters.Count -eq 0 -and $n -ceq [string]$finalCfg.server["home-model"]) { "   (home model: also answers a request with another name, or with none)" } else { "" }))
    }
    if ($finalCfg.models.Count -eq 1) { Write-Host "  (with one model installed it answers whatever name is sent)" }
    if ($adapters.Count -gt 0) { Write-Host "  (with an adapter in basalt_config.json a request has to name one of them)" }
    Write-IdleNote $finalCfg
} else {
    if ($allGone) { Write-Host "The files of the models in basalt_config.json are not there any more: run the installer again and press Enter at the list, which brings them back." }
    else { Write-Host "No model is installed yet: run the installer again and pick one before you start Emerald." }
}
if ($enableDeskDive) {
    Write-Host ""
    if ($problems.Count -gt 0) { Write-Host "DeskDive desktop controller:" } else { Write-Host "DeskDive desktop controller is ready:" -ForegroundColor Green }
    Write-Host "  1. Start Emerald first, then click 'Start DeskDive' in the Start Menu."
    Write-Host "  2. For MCP clients (Claude Code, Cursor, OpenCode), run:"
    Write-Host "     bin\deskdive.exe --config deskdive.toml mcp --print-config"
    Write-Host "  Moving the mouse or pressing any key pauses it; Esc twice stops it."
    Write-DeskDiveModes "  "
}
Show-HelperResult
Show-VideoResult
if ($problems.Count -gt 0) { Show-Problems; exit 2 }
exit 0
