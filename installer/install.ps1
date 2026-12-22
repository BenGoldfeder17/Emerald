# install.ps1 - unified interactive installer for Emerald (Windows 11 on Arm, RTX Spark N1X). Windows PowerShell 5.1, no admin needed.
#
#   Install Emerald.cmd                                 double-click: interactive model picker + optional DeskDive controller
#   install.ps1 -Models qwen4,muse -DeskDive            install these models + DeskDive without questions
#   install.ps1 -DryRun                                 print what each step would do, change nothing
#   install.ps1 -Source D:\packs -Link                  take model packs from a folder (hard link when on the same drive)
#   install.ps1 -SkipModel                              repair the runtime, the config and the shortcuts; no model is added
#   install.ps1 -RemoveModel muse                       take a model out of the config (its pack stays on the disk)
#   install.ps1 -HomeModel muse                         the model that is loaded at the start and answers unnamed requests
#   install.ps1 -Context 1m                             1M context for Qwen4, Qwen4 abliterated or Muse (262k goes back)
#   install.ps1 -Vision / -NoVision                     image input on or off
#   install.ps1 -DiskCacheGiB 32                        conversation cache on disk, per model
#   install.ps1 -ResetConfig                            write the config anew, without the changes made by hand
#   install.ps1 -Verify                                 hash the model packs again (minutes)
#   install.ps1 -Autostart                              also start Emerald when you sign in to Windows
#
# Running it again repairs or updates: every step that is already right is skipped, installed models stay installed, and
# what you changed in basalt_config.json or deskdive.toml stays changed. The rule for basalt_config.json: the installer
# keeps the config it generated last (.emerald\basalt_config.generated.json). A setting that differs from it is yours and
# is kept, also one you added or deleted; the others follow the installer. A switch given on the command line wins. When
# the installer has no such record, everything in the file counts as yours. A file is copied to <name>.bak-<time> before
# it is changed.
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
    [ValidateRange(0, 4096)][int]$DiskCacheGiB = 0,
    [switch]$DeskDive,
    [switch]$NoDeskDive,
    [string]$DeskDiveModel = "",
    [ValidateSet("", "standard", "step_confirm")][string]$DeskDiveMode = "",
    [string]$Source = "",
    [switch]$Link,
    [switch]$SkipModel,
    [switch]$ResetConfig,
    [switch]$Verify,
    [switch]$Autostart,
    [switch]$NonInteractive,
    [string]$StartMenuName = "Emerald",
    [switch]$ForceDownloadUv,        # use the downloaded uv even when one is on PATH
    [switch]$CheckModelOnHub,        # only ask Hugging Face for each pack's size and compare it with expected sizes
    [string]$CublasVersion = "13.4.2"
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$root = $script:EmeraldRoot
$bin = Join-Path $root "bin"
$exe = Join-Path $bin "basalt.exe"
$deskdiveExe = Join-Path $bin "deskdive.exe"
$deskdiveToml = Join-Path $root "deskdive.toml"
$modelsDir = Join-Path $root "models"
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
$uvDir = Join-Path $script:StateDir "uv"
$dlDir = Join-Path $script:StateDir "downloads"
$cfgPath = Join-Path $root "basalt_config.json"
$generatedPath = Join-Path $script:StateDir "basalt_config.generated.json"

# Pinned: official standalone uv for Windows ARM64 (github.com/astral-sh/uv releases; the .sha256 file there says the same).
$uvVersion = "0.13.8"
$uvUrl = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-aarch64-pc-windows-msvc.zip"
$uvSha = "59e6d919bed1f72035e622a7c930058f08a8931c4c78ceaf9f56e7fb74dd2c48"

# Pinned cuBLAS archive SHA-256 for CUDA 13.4.2 (libcublas 13.8.0.4 windows-arm64), checked alongside NVIDIA's manifest.
$redistBase = "https://developer.download.nvidia.com/compute/cuda/redist/"
$pinnedCublasSha = @{
    "13.4.2" = "ec79698528f64361a370d1b0254a927e369b57525831fadcb2cdb7732d8ab621"
}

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
if ($DeskDiveModel -or $DeskDiveMode) { $DeskDive = $true }
if ($Source -and -not (Test-Path -LiteralPath $Source)) { Stop-Install "-Source '$Source' does not exist. Nothing was changed." }
if ($Link -and -not $Source) { Say-Warn "-Link does nothing without -Source." }

# ---------------------------------------------------------------- hub check only
if ($CheckModelOnHub) {
    $allOk = $true
    foreach ($m in $script:ModelCatalog) {
        if ($m.Kind -ne "pack") { continue }
        $url = "https://huggingface.co/$($m.Repo)/resolve/$($m.Revision)/$($m.FileName)"
        Say-Do "checking $($m.FileName) at $($m.Repo) @ $($m.Revision.Substring(0,8))"
        $req = [Net.HttpWebRequest]::Create($url)
        $req.Method = "HEAD"; $req.UserAgent = "emerald-installer"; $req.AllowAutoRedirect = $true
        $resp = $req.GetResponse()
        $len = $resp.ContentLength
        $resp.Close()
        if ($len -eq $m.Size) { Say-Ok ("{0}: {1} bytes matches" -f $m.Key, $len) }
        else { Say-Fail ("{0}: expected {1}, Hub reported {2}" -f $m.Key, $m.Size, $len); $allOk = $false }
    }
    if ($allOk) { exit 0 } else { exit 1 }
}

# ---------------------------------------------------------------- what is installed now
$state = Get-StateInfo
if ($state -ne $null -and $state.startMenuName -and -not $PSBoundParameters.ContainsKey("StartMenuName")) { $StartMenuName = [string]$state.startMenuName }

$current = $null; $generated = $null
if (Test-Path -LiteralPath $cfgPath) {
    try { $current = Read-Config $cfgPath }
    catch {
        if (-not $ResetConfig) { Stop-Install "basalt_config.json cannot be read: $($_.Exception.Message) Correct it, or add -ResetConfig to write a new one (yours is kept as a .bak file). Nothing was changed." }
        Say-Warn "basalt_config.json cannot be read; it is written anew (yours is kept as a .bak file)."
    }
}
if (Test-Path -LiteralPath $generatedPath) { try { $generated = Read-Config $generatedPath } catch { } }

# In a file with one model and no record of ours (the shipped presets have this shape) the model's own settings may stand
# under "engine". They mean the same in its entry, and there they do not spread to the models added now.
if ($current -ne $null -and $generated -eq $null -and $current["models"].Count -eq 1) {
    foreach ($k in "spec", "resident-budget-gib", "embedding-gpu", "ple-io", "ple-file", "prompt-a16", "kv", "route-coprune", "drift-guard") {
        if ($current["engine"].Contains($k)) {
            if (-not $current["models"][0].Contains($k)) { $current["models"][0][$k] = $current["engine"][$k] }
            $current["engine"].Remove($k)
        }
    }
}

function Get-ModelByFile([string]$PathText) {
    $leaf = ($PathText -split '[\\/]')[-1]
    foreach ($m in $script:ModelCatalog) { if ($m.FileName -ieq $leaf) { return $m } }
    return $null
}
function Get-GeneratedEntry($Model) {
    if ($generated -eq $null) { return $null }
    foreach ($e in $generated["models"]) { if ((($e["model"] -split '[\\/]')[-1]) -ieq $Model.FileName) { return $e } }
    return $null
}

# One item per model of the new config: Model (its catalog entry, $null for a pack this installer does not know),
# Now (its present entry in the config, $null for a new one), Path (its pack).
$served = New-Object System.Collections.ArrayList
$lost = @()
if ($current -ne $null) {
    foreach ($e in $current["models"]) {
        $path = Resolve-ModelPath ([string]$e["model"])
        $m = Get-ModelByFile $path
        if ($m -ne $null -and @($served | Where-Object { $_.Model -eq $m }).Count -gt 0) { $m = $null }     # a second entry for one pack: left as it is
        if (Test-Path -LiteralPath $path -PathType Leaf) { [void]$served.Add(@{ Model = $m; Now = $e; Path = $path }) }
        else { $lost += @{ Model = $m; Now = $e } }
    }
}
if ($served.Count -eq 0) {     # no working config: the packs that are in models\ are the installed ones
    foreach ($m in $script:ModelCatalog) {
        $path = Join-Path $modelsDir $m.FileName
        if ((Test-PackSize $path $m) -and (Test-BasaltMagic $path)) { [void]$served.Add(@{ Model = $m; Now = $null; Path = $path }) }
    }
}
function Get-Served($Model) { foreach ($s in $served) { if ($s.Model -eq $Model) { return $s } }; return $null }
function Get-ServedName($Item) {     # what clients call it
    if ($Item.Now -ne $null -and $Item.Now["alias"]) { return [string]$Item.Now["alias"] }
    if ($Item.Model -ne $null) { return $Item.Model.Alias }
    return ($Item.Path -split '[\\/]')[-1]
}
# A model named on the command line or typed: catalog key, number, name or file, or the name a config entry has.
function Find-Served([string]$Token) {
    foreach ($s in $served) { if ((Get-ServedName $s) -ieq $Token.Trim()) { return $s } }
    $m = Get-ModelEntry $Token
    if ($m -ne $null) { return (Get-Served $m) }
    return $null
}

foreach ($tok in ($RemoveModel | ForEach-Object { $_ -split ',' } | Where-Object { $_.Trim() })) {
    $s = Find-Served $tok
    if ($s -eq $null -and @($lost | Where-Object { $_.Now["alias"] -ieq $tok.Trim() -or ($_.Model -ne $null -and $_.Model -eq (Get-ModelEntry $tok)) }).Count -gt 0) { continue }     # its pack is gone, so its entry goes anyway
    if ($s -eq $null) { Stop-Install "-RemoveModel: '$tok' is not in basalt_config.json. Nothing was changed." }
    $served.Remove($s)
    Say-Ok "$(Get-ServedName $s) will no longer be served. Its pack stays; to free the space delete $($s.Path)"
}

# ---------------------------------------------------------------- helper: find pack in -Source
$sourceIndex = $null
function Find-SourcePack($Model) {
    if (-not $Source) { return $null }
    if ($script:sourceIndex -eq $null) {
        if (Test-Path -LiteralPath $Source -PathType Leaf) { $script:sourceIndex = @(Get-Item -LiteralPath $Source) }
        else {     # five levels down; the file nearest to the top wins
            $script:sourceIndex = @(Get-ChildItem -LiteralPath $Source -Filter "*.basalt" -File -Recurse -Depth 5 -ErrorAction SilentlyContinue |
                Sort-Object { ($_.FullName -split '\\').Count }, FullName)
        }
    }
    $dest = Join-Path $modelsDir $Model.FileName
    foreach ($f in $script:sourceIndex) { if ($f.Name -ieq $Model.FileName -and $f.FullName -ine $dest) { return $f.FullName } }
    return $null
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
$modelsAsked = (-not $NonInteractive) -and (-not $SkipModel) -and ($modelTokens.Count -eq 0) -and ($RemoveModel.Count -eq 0)

if ($modelsAsked) {
    Write-Host "Select which tested models to install for Emerald:" -ForegroundColor Cyan
    Write-Host ""
    foreach ($m in $script:ModelCatalog) {
        $tag = ""
        if ((Get-Served $m) -ne $null) { $tag = " [installed]" }
        elseif (Test-Path -LiteralPath (Join-Path $modelsDir $m.FileName)) { $tag = " [in models\, not in the config]" }
        $ddTag = if (-not $m.DeskDive) { "DeskDive: NO (text-only)" } elseif ($m.Key -in "muse", "mistral5") { "DeskDive: YES (slower: it still thinks before each step)" } else { "DeskDive: YES" }
        Write-Host ("  [{0}] {1}{2}" -f $m.Number, $m.Label, $tag) -ForegroundColor White
        Write-Host ("      Size: {0}  |  {1}" -f $m.SizeText, $ddTag)
        Write-Host ("      {0}" -f $m.Summary) -ForegroundColor DarkGray
    }
    Write-Host ""
    if ($served.Count -gt 0) {
        Write-Host "Enter numbers separated by commas (e.g. 1 or 1,3) or 'all' to add models. Installed models stay installed."
        $pick = Read-Host "Models to add [default: none]"
    } else {
        Write-Host "Enter numbers separated by commas (e.g. 1 or 1,3), 'all', or 'none' to skip models."
        $pick = Read-Host "Models to install [default: 1 (Qwen4-35B-A3B)]"
        if ([string]::IsNullOrWhiteSpace($pick)) { $pick = "1" }
    }
    if ($pick -match '^\s*(none|skip)\s*$') { $SkipModel = $true }
    else {
        foreach ($t in ($pick -split '[,\s]+' | Where-Object { $_ })) {
            if (-not (Add-Pick $t)) { Stop-Install "Unrecognized choice '$t'. Run the installer again and enter 1-5, 'all', or 'none'." }
        }
    }
} elseif (-not $SkipModel) {
    foreach ($t in $modelTokens) {
        if (-not (Add-Pick $t)) { Stop-Install "Unknown model '$t'. Valid names: $(($script:ModelCatalog | ForEach-Object { $_.Key }) -join ', '), all" }
    }
    if ($modelTokens.Count -eq 0 -and $served.Count -eq 0 -and $RemoveModel.Count -eq 0) { [void](Add-Pick "qwen4") }
}
if ($RemoveModel.Count -gt 0 -and $served.Count -eq 0 -and $picks.Count -eq 0) { Stop-Install "That would leave no model. Add another one first, or uninstall. Nothing was changed." }
# The picks join in the order of preference, after what is there. (Catalog order when they are fetched: the abliterated
# Qwen4 is built from the standard one.)
function Add-Picks {
    foreach ($k in $script:HomeOrder) {
        foreach ($m in $picks) {
            if ($m.Key -ne $k -or (Get-Served $m) -ne $null) { continue }
            $old = $null; foreach ($l in $lost) { if ($l.Model -eq $m) { $old = $l.Now } }      # its entry was there, its pack was not
            [void]$served.Add(@{ Model = $m; Now = $old; Path = (Join-Path $modelsDir $m.FileName) })
        }
    }
}
Add-Picks

# DeskDive: on when asked for, else as it was.
function Get-Sighted { foreach ($k in $script:DeskDiveOrder) { foreach ($s in $served) { if ($s.Model -ne $null -and $s.Model.Key -eq $k) { $s } } } }
function Write-DeskDiveModes([string]$Indent) {
    Write-Host "${Indent}Mode step_confirm (set for a new DeskDive): it shows every action and waits for you to confirm it."
    Write-Host "${Indent}Mode standard: it asks only before risky keys (Enter, Delete, Alt+F4), typed shell commands, and buttons it"
    Write-Host "${Indent}finds by a label such as Send or Delete. A click aimed by position on the screen is NOT confirmed."
    Write-Host "${Indent}To change it: install.ps1 -DeskDiveMode standard (or step_confirm), or execution_mode in deskdive.toml."
}
$deskDiveWas = ($state -ne $null -and [bool]$state.deskdive) -or ($state -eq $null -and (Test-Path -LiteralPath $deskdiveToml))
$haveDeskDive = Test-Path -LiteralPath $deskdiveExe
$enableDeskDive = $deskDiveWas
$deskDiveAsked = $false
if ($DeskDive) { $enableDeskDive = $true }
elseif ($NoDeskDive) { $enableDeskDive = $false }
elseif ((-not $NonInteractive) -and (-not $PSBoundParameters.ContainsKey("SkipModel")) -and $RemoveModel.Count -eq 0 -and $haveDeskDive -and $served.Count -gt 0) {
    $deskDiveAsked = $true
    Write-Host ""
    Write-Host "Optional: DeskDive v0.4.1, a desktop controller (native Rust; command line, window and MCP server)" -ForegroundColor Cyan
    Write-Host "  The model looks at your screen, moves the mouse and types."
    Write-Host "  Moving the mouse or pressing a key pauses it; Esc twice stops it."
    Write-DeskDiveModes "  "
    Write-Host "  It needs a model that can see: Qwen4-35B-A3B, Qwen4 Abliterated, Muse Glimmer 1.5 or Mistral 5 Nano."
    Write-Host "  Muse and Mistral 5 still think briefly before every step. Cascade-3 is text-only and does not work."
    if ($deskDiveWas) { $enableDeskDive = ((Read-Host "Keep DeskDive set up? [Y/n]") -notmatch '^\s*[nN]') }
    else { $enableDeskDive = ((Read-Host "Set up DeskDive with Emerald? [y/N]") -match '^\s*[yY]') }
}
if ($enableDeskDive -and -not $haveDeskDive) {
    Say-Warn "bin\deskdive.exe is not in this folder, so DeskDive is not set up."
    $enableDeskDive = $false
}
if ($enableDeskDive -and @(Get-Sighted).Count -eq 0) {
    Say-Warn "DeskDive needs a model that can see, and none is installed or picked (Qwen4-35B-A3B, Qwen4 Abliterated, Muse Glimmer 1.5 or Mistral 5 Nano)."
    if ($deskDiveAsked -and (Read-Host "Add #1 (Qwen4-35B-A3B) for DeskDive? [Y/n]") -notmatch '^\s*[nN]') {
        [void](Add-Pick "qwen4"); Add-Picks
    } else {
        Say-Warn "DeskDive stays off. Add one of these models, then run the installer with -DeskDive."
        $enableDeskDive = $false
    }
}
$tomlText = if (Test-Path -LiteralPath $deskdiveToml) { [IO.File]::ReadAllText($deskdiveToml) } else { "" }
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
    $a = [string](Read-Host "Home model [default: $(Get-ServedName $homeItem)]")
    if ($a.Trim()) {
        $s = Find-Served $a
        if ($s -eq $null) { Stop-Install "Unrecognized home model '$a'. Nothing was changed." }
        $homeItem = $s; $homeChosen = $true
    }
}
if ($enableDeskDive -and $served.Count -gt 1 -and $homeItem -ne $deskDiveItem) {
    Say-Warn "DeskDive uses $(Get-ServedName $deskDiveItem), which is not the home model: after a pause of 60 s it is unloaded, and the next step waits 7 to 15 s for it."
}

# Context and image input per model: what was chosen before, then this run's switches or answers.
$targets = @($served | Where-Object { $_.Model -ne $null -and ($picks.Count -eq 0 -or $picks.Contains($_.Model)) })
foreach ($s in $served) {
    if ($s.Model -eq $null) { continue }
    $s.Context = "262k"; $s.Vision = [bool]$s.Model.Vision; $s.Forced = @()
    if ($ResetConfig) { continue }
    $old = if ($state -ne $null -and $state.choices -ne $null) { $state.choices.($s.Model.Key) } else { $null }
    if ($old -ne $null -and $old.context) { $s.Context = [string]$old.context }
    elseif ($s.Now -ne $null -and $script:LongContext.ContainsKey($s.Model.Key) -and [int64]$s.Now["max-context"] -ge 1048576) { $s.Context = "1m" }
    if ($old -ne $null -and $old.vision -ne $null) { $s.Vision = [bool]$old.vision }
}
$diskGiB = if ($ResetConfig -or $state -eq $null -or -not $state.diskCacheGiB) { 0 } else { [int]$state.diskCacheGiB }      # 0: not chosen
$askedVision = @{}
if ($modelsAsked -and $targets.Count -gt 0 -and -not ($Context -or $Vision -or $NoVision -or $DiskCacheGiB)) {
    Write-Host ""
    Write-Host "Advanced settings: context size, image input, conversation cache on disk." -ForegroundColor Cyan
    if ((Read-Host "Change them? [y/N]") -match '^\s*[yY]') {
        $long = @($targets | Where-Object { $script:LongContext.ContainsKey($_.Model.Key) })
        if ($long.Count -gt 0) {
            Write-Host "  1m: conversations of up to 1M tokens. The cache of each token is then stored in 4 bits (nvfp4) instead of 8, which"
            Write-Host "  costs a little accuracy, and Qwen4 gets a 32 GiB conversation cache on disk."
            $a = ([string](Read-Host ("Context for {0}: 262k or 1m [default: {1}]" -f (($long | ForEach-Object { Get-ServedName $_ }) -join ", "), $long[0].Context))).Trim()
            if ($a -and $a -notin "262k", "1m") { Stop-Install "Unrecognized context '$a': 262k or 1m. Nothing was changed." }
            if ($a) { $Context = $a.ToLowerInvariant() }
        }
        foreach ($s in $targets) {
            if (-not $s.Model.VisionCost -or $s -eq $deskDiveItem) { continue }
            $yn = if ($s.Vision) { "[Y/n]" } else { "[y/N]" }
            $a = Read-Host "Image input for $(Get-ServedName $s) (takes $($s.Model.VisionCost))? $yn"
            if ($a -match '^\s*[yYnN]') { $askedVision[$s.Model.Key] = ($a -match '^\s*[yY]') }
        }
        $a = ([string](Read-Host "Conversation cache on disk in GiB, per model [default: $(if ($diskGiB) { $diskGiB } else { "$($script:DefaultDiskGiB), 32 with Qwen4 at 1m" })]")).Trim()
        if ($a) {
            if ($a -notmatch '^\d{1,4}$' -or [int]$a -lt 1) { Stop-Install "Unrecognized size '$a': a whole number of GiB. Nothing was changed." }
            $DiskCacheGiB = [int]$a
        }
    }
}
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
        else { $s.Vision = $v; $s.Forced += @("vision", "resident-budget-gib") }
    }
}
if ($deskDiveItem -ne $null -and $NoVision -and $targets.Contains($deskDiveItem)) { Say-Warn "DeskDive needs image input on $(Get-ServedName $deskDiveItem), so it stays on there." }
if ($DiskCacheGiB -gt 0) { $diskGiB = $DiskCacheGiB }
$diskCache = $diskGiB
if ($diskCache -eq 0) {
    $diskCache = $script:DefaultDiskGiB
    foreach ($s in $served) { if ($s.Model -ne $null -and $s.Context -eq "1m") { $diskCache = [Math]::Max($diskCache, $script:LongContext[$s.Model.Key].DiskCacheGiB) } }
}

Write-Host ""
if ($served.Count -eq 0) {
    Say-Ok "Models: none (runtime setup only)"
} else {
    Say-Ok ("Models: " + (($served | ForEach-Object {
        $n = Get-ServedName $_
        if ($picks.Contains($_.Model)) { "$n (picked)" } else { "$n (installed)" }
    }) -join ", "))
}
if ($state -ne $null -or $generated -ne $null) {
    foreach ($l in $lost) {
        if ($l.Model -ne $null -and (Get-Served $l.Model) -ne $null) { continue }
        Say-Warn "'$($l.Now['model'])' is in basalt_config.json but not on the disk; its entry is taken out. Pick the model again to download it."
    }
}
foreach ($m in $script:ModelCatalog) {
    if ((Get-Served $m) -eq $null -and $served.Count -gt 0 -and (Test-PackSize (Join-Path $modelsDir $m.FileName) $m)) {
        Say-Ok "$($m.Alias) is in models\ but not served; -Models $($m.Key) adds it without a download"
    }
}
foreach ($m in $picks) { if ($m.LicenseLine) { Say-Ok $m.LicenseLine } }
if ($enableDeskDive) { Say-Ok "DeskDive desktop controller: on, with $(Get-ServedName $deskDiveItem)" }
else { Say-Ok "DeskDive desktop controller: off (install.ps1 -DeskDive turns it on)" }
Write-Host ""

# ---------------------------------------------------------------- 1. checks
Write-Host "Step 1: checking this computer" -ForegroundColor Cyan
$fatal = $false

# The machine's own architecture. PROCESSOR_ARCHITECTURE and OSArchitecture both say x64 under an x64 terminal on ARM64.
$arch = ""
try { $arch = (Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment").PROCESSOR_ARCHITECTURE } catch { }
if (-not $arch) { $arch = $env:PROCESSOR_ARCHITECTURE }
if ($arch -match "ARM64") { Say-Ok "Windows on ARM64" }
else { Say-Fail "This is Windows for $arch. Emerald needs Windows 11 on Arm (the RTX Spark N1X laptops). It will not run here."; $fatal = $true }

$gpuRows = @()
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi -eq $null) {
    Say-Fail "nvidia-smi was not found, so no NVIDIA driver is installed. Install the current NVIDIA driver for your RTX Spark laptop, restart, and run this again."
    $fatal = $true
} else {
    $rows = & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits
    foreach ($r in $rows) { $c = $r -split ',\s*'; if ($c.Count -ge 3 -and $c[2] -match '^\d+$') { $gpuRows += ,$c } }
    if ($gpuRows.Count -eq 0) {
        Say-Fail "nvidia-smi ran but listed no GPU with memory. Update or reinstall the NVIDIA driver, restart, and run this again."
        $fatal = $true
    } else {
        $g = $gpuRows[0]
        Say-Ok ("GPU: {0}, driver {1}" -f $g[0], $g[1])
        $gpuGB = [double]$g[2] / 1024
        if ($gpuGB -lt 32) { Say-Warn ("The GPU can use only {0:N1} GB of memory. Emerald's default setup wants about 32 GB or more; it may not load. On N1X laptops the share is set in the BIOS or NVIDIA Control Panel." -f $gpuGB) }
        else { Say-Ok ("GPU memory share: {0:N1} GB" -f $gpuGB) }
    }
}

$ramBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
if ($ramBytes / 1GB -lt 20) { Say-Warn ("Windows sees only {0:N0} GB of RAM (the GPU's share is not counted). Emerald needs roughly 20 GB or more for itself; with less, lower max-context in basalt_config.json." -f ($ramBytes / 1GB)) }
else { Say-Ok ("RAM: {0:N0} GB" -f ($ramBytes / 1GB)) }

# What is still to do for each pack, and the disk space it takes: what is there already, partial downloads, hard links,
# the abliterated delta, the checkpoint Cascade-3 is converted from, and the table copy the engine writes at the first start.
$needBytes = [int64](1GB)   # runtime + cuBLAS + .venv + safety margin
$tableBytes = [int64]0; $tableFor = @()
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
    elseif ($SkipModel -and -not $Verify) { $action = "keep" }
    elseif (Test-PackSize $dest $m) {
        $action = switch (Get-PackState $dest $m) { "verified" { "verified" } "header" { "header" } default { "unchecked" } }
    } elseif (-not $picked) { $action = "wrong-size" }
    else {
        $srcFile = Find-SourcePack $m
        if ($Source -and $srcFile -eq $null) { Say-Warn "$($m.FileName) is not in -Source '$Source'; it will be downloaded." }
        if ($srcFile -ne $null) {
            $sameVol = ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($srcFile)) -ieq [IO.Path]::GetPathRoot($root))
            if ($Link -and -not $sameVol) { Say-Warn "-Link works only within one drive; $($m.FileName) is on another one and will be copied." }
            if ($Link -and $sameVol) { $action = "link" }
            else { $action = "copy"; $addBytes = (Get-Item -LiteralPath $srcFile).Length }
        } elseif ($m.Kind -eq "convert") {
            $action = "convert"
            $bf16Dir = Join-Path $modelsDir ".cascade3-bf16"
            $haveBf16 = [int64]0
            if (Test-Path -LiteralPath $bf16Dir) {
                $haveBf16 = [int64]((Get-ChildItem -LiteralPath $bf16Dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum)
            }
            $addBytes = [Math]::Max([int64]0, $m.SourceBytes - $haveBf16) + $m.Size + [int64](2GB)
        } else {
            $action = "download"
            $addBytes = [Math]::Max([int64]0, $m.Size - $partBytes) + [int64](2GB)
            if ($m.Key -eq "qwen4-abliterated" -and ((Get-Served $q4) -ne $null -or (Test-PackSize $q4Path $q4))) {
                # the delta writes the 34.4 GB pack from the installed Qwen4 and a temporary 4.2 GB file
                $deltaPart = Join-Path $dlDir "basalt-p3-delta.bin.part"
                $deltaHave = if (Test-Path -LiteralPath $deltaPart) { [int64](Get-Item -LiteralPath $deltaPart).Length } else { [int64]0 }
                $addBytes = $m.Size + [Math]::Max([int64]0, $m.DeltaSize - $deltaHave) + [int64](1GB)
            }
        }
    }
    $needBytes += $addBytes
    if ($m.NgramBytes -gt 0 -and $action -ne "elsewhere" -and -not (Test-Path -LiteralPath ($dest + ".ngram")) -and
        -not ($action -eq "link" -and (Test-Path -LiteralPath ($srcFile + ".ngram")))) { $tableBytes += $m.NgramBytes; $tableFor += $m.Alias }
    $modelPlan += @{ Model = $m; Dest = $dest; Src = $srcFile; Action = $action }
}

$wantBytes = $needBytes
if ($tableBytes -gt 0) { $wantBytes += $tableBytes + $script:TableFloorBytes }
$needGB = [Math]::Ceiling($wantBytes / 1GB)
$drive = Get-PSDrive -Name ([IO.Path]::GetPathRoot($root).Substring(0, 1)) -ErrorAction SilentlyContinue
if ($drive -ne $null) {
    $freeGB = $drive.Free / 1GB
    if ($drive.Free -lt $needBytes) {
        Say-Fail ("Only {0:N1} GB is free on {1}: and this selection needs about {2} GB. Free some space, pick fewer models, or move the Emerald folder to a bigger drive." -f $freeGB, $drive.Name, $needGB)
        $fatal = $true
    } else {
        if ($drive.Free -lt $wantBytes) {
            Say-Warn ("Only {0:N1} GB is free on {1}: and this selection needs about {2} GB. It will run, but {3} reads new text 21 to 34% slower when the disk has no room for its table (11.5 GB, written at the first start while 4 GB stay free)." -f $freeGB, $drive.Name, $needGB, ($tableFor -join " and "))
        } else { Say-Ok ("free disk space: {0:N0} GB (need about {1} GB)" -f $freeGB, $needGB) }
        if ($tableBytes -gt 0) { Say-Ok ("  of that, {0:N1} GB is written beside the pack at the first start (the table copy of {1}), and 4 GB stay free" -f ($tableBytes / 1e9), ($tableFor -join " and ")) }
    }
}
$cacheModels = @($served | Where-Object { $_.Model -ne $null }).Count
if ($cacheModels -gt 0 -and $diskCache -gt $script:DefaultDiskGiB) {
    $cacheDrive = Get-PSDrive -Name $env:USERPROFILE.Substring(0, 1) -ErrorAction SilentlyContinue
    if ($cacheDrive -ne $null) {
        $left = $cacheDrive.Free / 1GB
        if ($drive -ne $null -and $cacheDrive.Name -ieq $drive.Name) { $left -= $wantBytes / 1GB }
        $line = "the conversation cache may grow to {0} GiB per model in {1} ({2} for {3} model(s))" -f $diskCache, (Join-Path $env:USERPROFILE ".cache\basalt"), "$($diskCache * $cacheModels) GiB", $cacheModels
        if ($left -lt $diskCache * $cacheModels) { Say-Warn ("$line, and only {0:N0} GB is left for it on {1}:. A smaller one: -DiskCacheGiB 8" -f [Math]::Max(0, $left), $cacheDrive.Name) }
        else { Say-Ok $line }
    }
}
if ($fatal) { Write-Host ""; Say-Fail "Fix the problems above and run the installer again. Nothing was changed."; exit 1 }

# ---------------------------------------------------------------- 2. cuBLAS
Write-Host ""
Write-Host "Step 2: NVIDIA cuBLAS libraries" -ForegroundColor Cyan
$dlls = @("cublas64_13.dll", "cublasLt64_13.dll")
$missing = @($dlls | Where-Object { -not (Test-Path -LiteralPath (Join-Path $bin $_)) -or ((Get-Item -LiteralPath (Join-Path $bin $_)).Length -lt 1MB) })
if ($missing.Count -eq 0) { Say-Ok "already done: both DLLs are in bin\" }
else {
    Say-Do ("missing: " + ($missing -join ", "))
    if ($DryRun) { Say-Dry "read ${redistBase}redistrib_$CublasVersion.json, download the libcublas windows-arm64 archive (~150 MB), verify SHA-256, copy $($dlls -join ' and ') into bin\" }
    else {
        $m = Invoke-RestMethod -UseBasicParsing "${redistBase}redistrib_$CublasVersion.json"
        $e = $m.libcublas.'windows-arm64'
        if ($e -eq $null) { throw "the NVIDIA manifest has no libcublas windows-arm64 entry" }
        $expectedSha = $e.sha256
        if ($pinnedCublasSha.ContainsKey($CublasVersion) -and ($expectedSha -ine $pinnedCublasSha[$CublasVersion])) {
            throw "NVIDIA manifest SHA-256 ($expectedSha) does not match pinned SHA-256 for CUDA $CublasVersion ($($pinnedCublasSha[$CublasVersion]))."
        }
        Say-Do ("manifest redistrib_{0}.json: libcublas {1}, sha256 {2}" -f $CublasVersion, $m.libcublas.version, $expectedSha)
        $zip = Join-Path $dlDir (Split-Path -Leaf $e.relative_path)
        $okZip = $false
        if (Test-Path -LiteralPath $zip) {
            if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ieq $expectedSha) { $okZip = $true; Say-Ok "archive already downloaded and verified" }
            else { Remove-Item -LiteralPath $zip -Force }
        }
        if (-not $okZip) {
            Say-Do ("downloading {0:N0} MB (resumes if cut off)" -f ([int64]$e.size / 1MB))
            Get-Download ($redistBase + $e.relative_path) $zip ([int64]$e.size)
            $h = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
            if ($h -ine $expectedSha) { Remove-Item -LiteralPath $zip -Force; throw "SHA-256 of the cuBLAS archive does not match expected value ($h). The file was deleted; run the installer again." }
            Say-Ok "SHA-256 matches NVIDIA's manifest and pinned hash"
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $za = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            foreach ($d in $missing) {
                $ent = $za.Entries | Where-Object { $_.Name -ieq $d -and $_.FullName -match 'arm64' } | Select-Object -First 1
                if ($ent -eq $null) { $ent = $za.Entries | Where-Object { $_.Name -ieq $d } | Select-Object -First 1 }
                if ($ent -eq $null) { throw "$d is not in the archive" }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($ent, (Join-Path $bin $d), $true)
                Say-Ok ("extracted {0} ({1:N0} MB)" -f $d, ($ent.Length / 1MB))
            }
        } finally { $za.Dispose() }
        Remove-Item -LiteralPath $zip -Force
    }
}

# ---------------------------------------------------------------- 3. python
Write-Host ""
Write-Host "Step 3: Python environment" -ForegroundColor Cyan
$uv = $null
$localUv = Join-Path $uvDir "uv.exe"
$pathUv = Get-Command uv -ErrorAction SilentlyContinue
if ($pathUv -ne $null -and -not $ForceDownloadUv) { $uv = $pathUv.Source; Say-Ok "using uv from PATH: $uv" }
elseif ((Test-Path -LiteralPath $localUv) -and ((& $localUv --version) -match [regex]::Escape($uvVersion))) {
    $uv = $localUv; Say-Ok "already done: uv $uvVersion in $uvDir"
} else {
    Say-Do "uv is not on PATH; downloading the official uv $uvVersion for Windows ARM64"
    if ($DryRun) { Say-Dry "download $uvUrl, check SHA-256 $uvSha, extract uv.exe into $uvDir"; $uv = $localUv }
    else {
        $uvZip = Join-Path $dlDir "uv.zip"
        Get-Download $uvUrl $uvZip 15590791
        $h = (Get-FileHash -LiteralPath $uvZip -Algorithm SHA256).Hash
        if ($h -ine $uvSha) { Remove-Item -LiteralPath $uvZip -Force; throw "SHA-256 of the uv download does not match the pinned value ($h)." }
        Say-Ok "uv SHA-256 matches the pinned value"
        New-Item -ItemType Directory -Force $uvDir | Out-Null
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
$venvOk = $false
if ((Test-Path -LiteralPath $venvPy) -and (Test-Path -LiteralPath $stampFile) -and ((Get-Content -LiteralPath $stampFile -Raw).Trim() -eq $stamp)) {
    $LASTEXITCODE = 1
    try { & $venvPy -I -c "import numpy, jinja2, psutil, huggingface_hub" 2>$null } catch { }
    if ($LASTEXITCODE -eq 0) { $venvOk = $true }
}
if ($venvOk) { Say-Ok "already done: .venv matches uv.lock (with locked huggingface_hub)" }
elseif ($DryRun) { Say-Dry "run '$uv sync --locked --group installer' in $root" }
else {
    Say-Do "building .venv from uv.lock (including pinned huggingface_hub)"
    Push-Location -LiteralPath $root
    try {
        & $uv sync --locked --group installer
        if ($LASTEXITCODE -ne 0) { throw "uv sync --locked --group installer failed (exit $LASTEXITCODE). Check your internet connection and run the installer again." }
    } finally { Pop-Location }
    New-Item -ItemType Directory -Force $script:StateDir | Out-Null
    [IO.File]::WriteAllText($stampFile, $stamp)
    Say-Ok "Python environment ready"
}

# ---------------------------------------------------------------- 4. model packs
Write-Host ""
Write-Host "Step 4: model packs" -ForegroundColor Cyan

# A pack counts as installed only after this. $Path is the file to look at, $Dest its place in models\; a file that has
# another name so far gets its own here, after its hash was right. $OnBad says what becomes of a wrong one: "delete" (this
# run fetched it), "unlink" (this run linked it; the source stays) or "aside" (it was there: renamed to .bad-<time>).
function Confirm-Pack([string]$Path, [string]$Dest, $Model, [string]$OnBad) {
    $why = ""
    if (-not (Test-BasaltMagic $Path)) { $why = "is not a .basalt pack (wrong header)" }
    elseif (-not (Test-PackSize $Path $Model)) { $why = "has $((Get-Item -LiteralPath $Path).Length) bytes instead of $($Model.Size)" }
    elseif ($Model.Hashes.Count -gt 0) {
        $gb = (Get-Item -LiteralPath $Path).Length / 1GB
        $low = [Math]::Max(1, [Math]::Round($gb / 40))
        Say-Do ("hashing {0} ({1}) to compare it with its pinned SHA-256: once, about {2} to {3} minutes" -f $Model.FileName, (Format-GB ($gb * 1GB)), $low, ($low * 3))
        $h = Get-LargeFileSha256 $Path
        if ($Model.Hashes -notcontains $h) { $why = "has SHA-256 $h, which is not the pinned one" }
    }
    if ($why) {
        if ($OnBad -eq "aside") {
            $bad = (Split-Path -Leaf $Dest) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
            Rename-Item -LiteralPath $Path -NewName $bad
            $then = "Moved aside as $bad (delete it when you want); run the installer again to download the right one."
        } else {
            Remove-Item -LiteralPath $Path -Force
            $then = if ($OnBad -eq "unlink") { "The link was removed; the file it came from was not touched." } else { "It was deleted; run the installer again." }
        }
        Say-Fail "$($Model.FileName) $why. $then"
        return $false
    }
    if ($Path -ine $Dest) { Move-Item -LiteralPath $Path -Destination $Dest }
    if ($Model.Hashes.Count -gt 0) {
        Save-VerifiedStamp $Dest $h
        Say-Ok "verified: the SHA-256 is the pinned one ($h)"
    } else {
        Save-VerifiedStamp $Dest "" "header"
        Say-Ok "header and size look right; there is no pinned hash for $($Model.FileName) yet, so its content was not checked"
    }
    return $true
}
# Another file has the pack's name (it is not the pack: its size is wrong). It is renamed, not deleted.
function Move-OtherAside([string]$Dest) {
    if (-not (Test-Path -LiteralPath $Dest)) { return }
    $aside = (Split-Path -Leaf $Dest) + ".other-" + (Get-Date -Format "yyyyMMdd-HHmmss")
    Rename-Item -LiteralPath $Dest -NewName $aside
    Say-Warn "models\ already held another file named $(Split-Path -Leaf $Dest); renamed to $aside"
}
# The installed standard Qwen4 is the one the abliterated delta was made from.
function Test-DeltaBase($Model) {
    if (-not (Test-PackSize $q4Path $q4)) { return $false }
    if ((Get-PackState $q4Path $q4) -eq "verified") { $h = [string](Get-VerifiedStore)[$q4.FileName].sha256 }
    else {
        Say-Do "hashing $($q4.FileName) (a few minutes) to see whether the 4.2 GB delta applies to it"
        $h = Get-LargeFileSha256 $q4Path
        if ($q4.Hashes -contains $h) { Save-VerifiedStamp $q4Path $h }
    }
    if ($h -ieq $Model.DeltaBaseHash) { return $true }
    Say-Warn "the installed Qwen4 is not the revision the 4.2 GB delta was made from, so the whole pack is downloaded"
    return $false
}

if ($modelPlan.Count -eq 0) { Say-Ok "skipped (no models). Run the installer again anytime to add models." }
foreach ($item in $modelPlan) {
    $m = $item.Model; $dest = $item.Dest; $srcFile = $item.Src; $act = $item.Action
    $part = $dest + ".part"
    Write-Host ""
    Write-Host ("  -> {0} ({1})" -f $m.Label, $m.FileName) -ForegroundColor White

    if ($act -eq "elsewhere") { Say-Ok "served from $((Get-Served $m).Path) (your setting); not checked"; continue }
    if ($act -eq "keep") { Say-Ok "in models\, not looked at (-SkipModel)"; continue }
    if ($act -eq "wrong-size") { Say-Warn "the file in models\ does not have the pack's size, so it is damaged or another version. To replace it: -Models $($m.Key)"; continue }
    if ($act -eq "verified" -and -not $Verify) { Say-Ok "already installed and verified in models\"; continue }
    if ($act -eq "header" -and -not $Verify) { Say-Ok "already in models\ (only its header was checked: there is no pinned hash for it yet)"; continue }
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
        if (-not (Test-PackSize $srcFile $m)) { Stop-Install "$srcFile has $((Get-Item -LiteralPath $srcFile).Length) bytes, so it is not the $($m.FileName) this installer expects ($($m.Size) bytes)." }
        New-Item -ItemType Directory -Force $modelsDir | Out-Null
        Move-OtherAside $dest
        if ($act -eq "link") {
            try {
                New-Item -ItemType HardLink -Path $dest -Target $srcFile | Out-Null
                Say-Ok "hard-linked $srcFile (no extra disk space)"
            } catch {
                Say-Warn "hard link failed ($($_.Exception.Message)); copying instead"
                $act = "copy"
            }
        }
        if ($act -eq "copy") {
            $tmp = $dest + ".copying"
            Say-Do ("copying {0}, please wait" -f (Format-GB (Get-Item -LiteralPath $srcFile).Length))
            Copy-Item -LiteralPath $srcFile -Destination $tmp -Force
            if (-not (Confirm-Pack $tmp $dest $m "delete")) { exit 1 }
        } elseif (-not (Confirm-Pack $dest $dest $m "unlink")) { exit 1 }
        if ($linkTable -and $act -eq "link") {
            try { New-Item -ItemType HardLink -Path ($dest + ".ngram") -Target $table | Out-Null; Say-Ok "hard-linked its table copy too (saves 11.5 GB and writing it at the first start)" }
            catch { Say-Warn "the table copy $table could not be linked ($($_.Exception.Message)); the first start writes a new one" }
        }
        continue
    }

    if ($act -eq "convert") {
        if ($DryRun) {
            Say-Dry "download $($m.Repo) @ $($m.Revision.Substring(0,8)) (63 GB BF16), convert it with tools\convert\convert.py to $dest (19.7 GB), then delete the download"
            continue
        }
        New-Item -ItemType Directory -Force $modelsDir | Out-Null
        Move-OtherAside $dest
        if ((Test-PackSize $part $m) -and (Test-BasaltMagic $part)) { Say-Ok "the conversion was finished by an earlier run" }
        else {
            Say-Do "downloading $($m.Repo) (63 GB, goes on where it stopped) and converting it to NVFP4 (about 8 minutes)..."
            $fetch = @("-I", (Join-Path $PSScriptRoot "cascade3-fetch.py"), $m.Repo, $m.Revision, $root, $part)
            if ($m.Hashes.Count -gt 0) { $fetch += @("--sha256", $m.Hashes[0]) }      # checked before the 63 GB are deleted
            & $venvPy $fetch
            if ($LASTEXITCODE -ne 0) { Stop-Install "The Cascade-3 download or conversion did not finish; the reason is above. Run the installer again to go on." }
        }
        if (-not (Confirm-Pack $part $dest $m "aside")) { exit 1 }
        continue
    }

    # A pack from Hugging Face: the abliterated one as a delta on the installed Qwen4 when that is the right revision.
    $url = "https://huggingface.co/$($m.Repo)/resolve/$($m.Revision)/"
    if ($DryRun) {
        if ($m.Key -eq "qwen4-abliterated" -and ((Get-Served $q4) -ne $null -or (Test-PackSize $q4Path $q4))) { Say-Dry "download the 4.2 GB delta from $($m.Repo) and apply it to $q4Path (the whole 34.4 GB pack when that is another revision)" }
        else { Say-Dry "download $($m.FileName) ($(Format-GB $m.Size)) from $($m.Repo) @ $($m.Revision.Substring(0,8)) into models\ (resumable), then check its SHA-256" }
        continue
    }
    New-Item -ItemType Directory -Force $modelsDir, $dlDir | Out-Null
    Move-OtherAside $dest
    $partDone = Test-PackSize $part $m
    if ($m.Key -eq "qwen4-abliterated" -and -not $partDone -and (Test-DeltaBase $m)) {
        Say-Do "the standard Qwen4 is installed: using the 4.2 GB delta instead of the 34.4 GB download"
        $deltaBin = Join-Path $dlDir "basalt-p3-delta.bin"
        $deltaPy = Join-Path $dlDir "apply_basalt_delta.py"
        foreach ($f in $deltaPy, ($deltaPy + ".part")) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
        Get-Download ($url + $m.DeltaScript) $deltaPy 0
        $h = (Get-FileHash -LiteralPath $deltaPy -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($h -ine $m.DeltaScriptHash) {
            Remove-Item -LiteralPath $deltaPy -Force
            Stop-Install "apply_basalt_delta.py from $($m.Repo) has SHA-256 $h, not the pinned one. It was not run and is deleted."
        }
        if (-not (Test-Path -LiteralPath $deltaBin) -or (Get-Item -LiteralPath $deltaBin).Length -ne $m.DeltaSize) { Get-Download ($url + $m.DeltaFile) $deltaBin $m.DeltaSize }
        $h = (Get-FileHash -LiteralPath $deltaBin -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($h -ine $m.DeltaHash) {
            Remove-Item -LiteralPath $deltaBin -Force
            Stop-Install "The delta has SHA-256 $h, not the pinned one. It was deleted; run the installer again."
        }
        Say-Ok "delta and its script have the pinned SHA-256"
        if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }      # a cut-off download of the whole pack
        Say-Do "building $($m.FileName) from $($q4.FileName) and the delta, about 2 minutes..."
        # hashlib in this Python for ARM64 does 110 MB/s and Python's own SHA-256 380, so the script is given that one, and
        # it need not hash the source again (its SHA-256 was compared above): 2 minutes instead of 10. It checks the result.
        $boot = "import sys, runpy, hashlib`ntry:`n    import _sha2`n    hashlib.sha256 = _sha2.sha256`nexcept ImportError:`n    pass`nsys.argv = sys.argv[1:]`nrunpy.run_path(sys.argv[0], run_name='__main__')"
        & $venvPy -I -c $boot $deltaPy --src $q4Path --patch $deltaBin --dst $part --skip-src-hash
        if ($LASTEXITCODE -ne 0) { Stop-Install "Applying the delta failed (exit $LASTEXITCODE); the reason is above. Run the installer again." }
        if (-not (Confirm-Pack $part $dest $m "delete")) { exit 1 }
        Remove-Item -LiteralPath $deltaBin, $deltaPy -Force -ErrorAction SilentlyContinue
        continue
    }
    if (-not $partDone) { Say-Do ("downloading {0} ({1}) from Hugging Face (Ctrl+C is safe; running this again goes on)" -f $m.FileName, (Format-GB $m.Size)) }
    try { Get-Download ($url + $m.FileName) $dest $m.Size -KeepPart }
    catch {
        # huggingface_hub starts the file from the beginning, so it only steps in when nothing arrived the plain way.
        if ((Test-Path -LiteralPath $part) -and (Get-Item -LiteralPath $part).Length -gt 0) { Stop-Install "The download was cut off ($($_.Exception.Message)). What arrived is kept; run the installer again to go on." }
        Say-Warn "direct download failed ($($_.Exception.Message)); trying huggingface_hub"
        $hfDir = Join-Path $modelsDir ".hf-download"
        New-Item -ItemType Directory -Force $hfDir | Out-Null
        & $venvPy -I (Join-Path $PSScriptRoot "hf-fetch.py") $m.Repo $m.FileName $m.Revision $hfDir
        $hfExit = $LASTEXITCODE
        if ($hfExit -eq 0) { Move-Item -LiteralPath (Join-Path $hfDir $m.FileName) -Destination $part -Force }
        Assert-Inside $hfDir $modelsDir
        Remove-Item -LiteralPath $hfDir -Recurse -Force -ErrorAction SilentlyContinue
        if ($hfExit -ne 0) { Stop-Install "The download of $($m.FileName) did not finish. Check your internet connection and run the installer again." }
    }
    if (-not (Confirm-Pack $part $dest $m "delete")) { exit 1 }
}

# ---------------------------------------------------------------- 5. basalt_config.json & DeskDive config
Write-Host ""
Write-Host "Step 5: configuration (basalt_config.json & DeskDive)" -ForegroundColor Cyan

# The three-way rule of the header, for one group of settings: $Now is the file's, $Was what the installer generated last
# ($null: no record), $New what it generates now, $Forced the settings this run was told to set.
function Merge-Settings($Now, $Was, $New, [string[]]$Forced = @()) {
    $o = [ordered]@{}
    if ($Now -eq $null) { foreach ($k in $New.Keys) { $o[$k] = $New[$k] }; return $o }
    foreach ($k in $Now.Keys) {
        $yours = $Was -eq $null -or -not $Was.Contains($k) -or (ConvertTo-PlainJson $Was[$k]) -cne (ConvertTo-PlainJson $Now[$k])
        if ($yours -and $Forced -notcontains $k) { $o[$k] = $Now[$k] }
        elseif ($New.Contains($k)) { $o[$k] = $New[$k] }
    }
    foreach ($k in $New.Keys) {
        if ($Now.Contains($k)) { continue }
        $removed = $Was -ne $null -and $Was.Contains($k)      # you deleted it
        if (-not $removed -or $Forced -contains $k) { $o[$k] = $New[$k] }
    }
    return $o
}
function New-Entry($Item, [bool]$IsHome) {
    $m = $Item.Model
    $x = if ($Item.Context -eq "1m") { $script:LongContext[$m.Key] } else { @{ MaxContext = $m.MaxContext; Kv = $m.Kv; Spec = $m.Spec; EmbeddingGpu = $m.EmbeddingGpu; Extra = [ordered]@{} } }
    $sees = $Item.Vision -or $Item -eq $deskDiveItem
    $e = [ordered]@{
        model            = "models/" + $m.FileName
        alias            = $m.Alias
        gpu              = "0"
        "max-context"    = $x.MaxContext
        kv               = $x.Kv
        "fit-max-tokens" = $true
        "max-running"    = 4
    }
    if ($x.Spec -gt 0) { $e["spec"] = $x.Spec }
    if ($x.EmbeddingGpu) { $e["embedding-gpu"] = $true }
    foreach ($k in $x.Extra.Keys) { $e[$k] = $x.Extra[$k] }
    if ($m.ReasoningEffort) { $e["reasoning-effort"] = $m.ReasoningEffort }
    if ($sees) { $e["vision"] = "dynamic" }
    $budget = if ($sees) { $m.VisionBudget } else { $m.ResidentBudget }
    if ($budget -gt 0) { $e["resident-budget-gib"] = $budget }
    if ($served.Count -gt 1 -and -not $IsHome) { $e["idle-unload"] = 60 }
    return $e
}

$finalCfg = $null
if ($served.Count -eq 0) {
    Say-Ok "no model is installed, so basalt_config.json stays as it is"
} else {
    if ($homeItem -ne $null -and $served.IndexOf($homeItem) -ne 0) { $served.Remove($homeItem); $served.Insert(0, $homeItem) }      # clients that take the first model get this one
    $newEntries = New-Object System.Collections.ArrayList; $entries = New-Object System.Collections.ArrayList
    foreach ($s in $served) {
        $isHome = ($s -eq $homeItem)
        if ($s.Model -eq $null) { [void]$entries.Add($s.Now); continue }      # not one of ours: as it is
        $new = New-Entry $s $isHome
        [void]$newEntries.Add($new)
        $forced = @($s.Forced)
        if ($s -eq $deskDiveItem) { $forced += "vision" }
        if ($s.Now -ne $null -and -not $s.Now["alias"]) { $forced += "alias" }
        if ($isHome -and $homeNow -and (Get-ServedName $s) -cne $homeNow) { $forced += "idle-unload" }
        $now = if ($ResetConfig) { $null } else { $s.Now }
        if ($now -ne $null -and $s.Path -ine (Join-Path $modelsDir $s.Model.FileName)) { $new["model"] = $now["model"] }
        [void]$entries.Add((Merge-Settings $now (Get-GeneratedEntry $s.Model) $new $forced))
    }
    $homeName = [string]$entries[0]["alias"]; if (-not $homeName) { $homeName = ([string]$entries[0]["model"] -split '[\\/]')[-1] }

    $newEngine = [ordered]@{
        "vram-reserve-mib"            = 1024
        "ram-reserve-mib"             = 4096
        "conversation-cache-mib"      = 2048
        "conversation-cache-disk-mib" = $diskCache * 1024
        "gpu-wait"                    = "lazy"
    }
    if ($served.Count -gt 1 -or @($served | Where-Object { $_.Model -ne $null -and $_.Model.Key -eq "mistral5" }).Count -gt 0) {
        $newEngine["conversation-cache-disk-min-tokens"] = 2048
    }
    $newServer = [ordered]@{ host = "127.0.0.1"; port = 8080 }
    if ($served.Count -gt 1) { $newServer["home-model"] = $homeName }

    $nowEngine = $null; $nowServer = $null; $wasEngine = $null; $wasServer = $null
    if ($current -ne $null -and -not $ResetConfig) { $nowEngine = $current["engine"]; $nowServer = $current["server"] }
    if ($generated -ne $null) { $wasEngine = $generated["engine"]; $wasServer = $generated["server"] }
    $forcedEngine = @(); if ($DiskCacheGiB -gt 0 -or $Context) { $forcedEngine += "conversation-cache-disk-mib" }
    $finalCfg = [ordered]@{
        version = 2
        models  = $entries
        engine  = (Merge-Settings $nowEngine $wasEngine $newEngine $forcedEngine)
        server  = (Merge-Settings $nowServer $wasServer $newServer @("home-model"))
    }
    $newText = (ConvertTo-PlainJson $finalCfg) + "`r`n"
    $nowText = if ($current -ne $null) { (ConvertTo-PlainJson $current) + "`r`n" } else { "" }
    $what = "{0} model(s){1}" -f $entries.Count, $(if ($entries.Count -gt 1) { ", home model $homeName" } else { ": $homeName" })
    if ($newText -ceq $nowText) { Say-Ok "already right: basalt_config.json ($what)" }
    elseif ($DryRun) { Say-Dry "write basalt_config.json ($what), keeping the present one as a .bak file and what you changed in it" }
    else {
        $kept = if (Test-Path -LiteralPath $cfgPath) { "; the file before it is $(Backup-File $cfgPath)" } else { "" }
        [IO.File]::WriteAllText($cfgPath, $newText)
        Say-Ok "wrote basalt_config.json ($what)$kept"
    }
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force $script:StateDir | Out-Null
        $record = [ordered]@{ version = 2; models = $newEntries; engine = $newEngine; server = $newServer }
        [IO.File]::WriteAllText($generatedPath, (ConvertTo-PlainJson $record) + "`r`n")
    }
}

# deskdive.toml: written once; afterwards only the settings that follow from the config or this run's switches change.
$deskDiveName = ""
if ($enableDeskDive) {
    $at = -1; for ($i = 0; $i -lt $served.Count; $i++) { if ($served[$i] -eq $deskDiveItem) { $at = $i } }
    $deskDiveName = [string]$finalCfg.models[$at]["alias"]
    $slow = $deskDiveItem.Model.Key -eq "mistral5"
    $port = if ($finalCfg.server["port"]) { [int]$finalCfg.server["port"] } else { 8080 }
    $endpoint = "http://127.0.0.1:$port/v1"
    if (-not $tomlText) {
        $mode = if ($DeskDiveMode) { $DeskDiveMode } else { "step_confirm" }
        $lines = @(
            "# Written by the Emerald installer for DeskDive v0.4.1. Your changes are kept when it runs again."
            "version = 1"
            ""
            "[providers.emerald]"
            'kind = "openai-compat"'
            "# start-deskdive.ps1 and the installer keep the port equal to basalt_config.json's"
            "endpoint = `"$endpoint`""
            "# a model of basalt_config.json that can see (not Cascade-3)"
            "model = `"$deskDiveName`""
            "# Qwen4 then answers without thinking; Muse and Mistral 5 still think briefly before every step"
            "thinking = false"
        )
        if ($slow) { $lines += "timeout_secs = 120" }
        $lines += @(
            ""
            "[routing]"
            'speech = "disabled"'
            'brain = "emerald"'
            'decide = "local"'
            'motor = "direct"'
            'verify = "os"'
            ""
            "[control]"
            '# "step_confirm": every action waits for your confirmation. "standard": only risky keys (Enter, Delete, Alt+F4),'
            "# typed shell commands and buttons found by a label such as Send do; a click aimed by position does not."
            "execution_mode = `"$mode`""
            'pacing = "standard"'
            "action_block_enabled = false"
            ""
            "[ui]"
            'locale = "en"'
            "hud_scale = 1.0"
            ""
        )
        if ($DryRun) { Say-Dry "write deskdive.toml ($endpoint, model $deskDiveName, $mode) and run bin\deskdive.exe --config deskdive.toml self-check" }
        else {
            [IO.File]::WriteAllText($deskdiveToml, ($lines -join "`r`n"))
            Say-Ok "wrote deskdive.toml (model $deskDiveName, mode $mode)"
        }
    } elseif ((Get-TomlValue $tomlText "providers.emerald" "endpoint") -eq $null) {
        Say-Warn "deskdive.toml has no [providers.emerald] endpoint, so it is left as it is. For a new one, delete it and run the installer with -DeskDive."
        $deskDiveName = ""
    } else {
        $t = $tomlText
        $ep = Get-TomlValue $t "providers.emerald" "endpoint"
        if ($ep -ne $endpoint -and $ep -match '^http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/v1/?$') { $t = Set-TomlValue $t "providers.emerald" "endpoint" "`"$endpoint`"" }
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
            Say-Ok "changed deskdive.toml (model $deskDiveName, $endpoint); the file before it is $kept"
        }
    }
    if ($deskDiveItem.Model.Key -in "muse", "mistral5") { Say-Ok "note: Muse and Mistral 5 still think briefly before every DeskDive step; Qwen4 does not" }
} elseif ($tomlText) {
    if ($DryRun) { Say-Dry "put deskdive.toml away as a .bak file (DeskDive is off)" }
    else {
        $kept = Backup-File $deskdiveToml
        Remove-Item -LiteralPath $deskdiveToml -Force
        Say-Ok "DeskDive is off: deskdive.toml is now $kept"
    }
}

# ---------------------------------------------------------------- 6. doctor + config check
Write-Host ""
Write-Host "Step 6: checking the install" -ForegroundColor Cyan
if ($DryRun) {
    Say-Dry "run bin\basalt.exe doctor and bin\basalt.exe config check basalt_config.json"
    if ($enableDeskDive) { Say-Dry "run bin\deskdive.exe --config deskdive.toml self-check" }
} else {
    Push-Location -LiteralPath $root
    try {
        Write-Host "> bin\basalt.exe doctor"
        $o = & cmd.exe /c "`"$exe`" doctor 2>&1"
        $docExit = $LASTEXITCODE
        $o | ForEach-Object { Write-Host "  $_" }
        if ($served.Count -gt 0) {
            Write-Host "> bin\basalt.exe config check basalt_config.json"
            $o = & cmd.exe /c "`"$exe`" config check basalt_config.json 2>&1"
            $cfgExit = $LASTEXITCODE
            $o | ForEach-Object { Write-Host "  $_" }
            if (@($o).Count -eq 0) { Write-Host "  (no output: the config has no problems)" }
        }
    } finally { Pop-Location }
    if ($docExit -eq 0) { Say-Ok "doctor passed" } else { Say-Warn "doctor reported a problem (exit $docExit); read its output above" }
    if ($served.Count -eq 0) { Say-Ok "config check skipped: no model is installed yet" }
    elseif ($cfgExit -eq 0) { Say-Ok "config check passed (it reads the settings; it does not load a model)" }
    else { Say-Warn "config check failed (exit $cfgExit); read its output above" }

    if ($enableDeskDive) {
        Write-Host "> bin\deskdive.exe --config deskdive.toml self-check"
        $o = & cmd.exe /c "`"$deskdiveExe`" --config `"$deskdiveToml`" self-check 2>&1"
        $ddExit = $LASTEXITCODE
        $o | ForEach-Object { Write-Host "  $_" }
        if ($ddExit -eq 0) { Say-Ok "DeskDive self-check passed (it looks at this computer only, not at the model)" } else { Say-Warn "DeskDive self-check reported warnings (exit $ddExit)" }
    }
}

# ---------------------------------------------------------------- 7. shortcuts
Write-Host ""
Write-Host "Step 7: Start Menu shortcuts" -ForegroundColor Cyan
$programs = [Environment]::GetFolderPath("Programs")
$menuDir = Join-Path $programs $StartMenuName
$ps = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$icon = $exe
$defs = @(
    @{ Name = "Start Emerald";     Script = "start-emerald.ps1"; Extra = ""; Icon = $exe },
    @{ Name = "Stop Emerald";      Script = "stop-emerald.ps1";  Extra = " -Pause"; Icon = $exe },
    @{ Name = "Uninstall Emerald"; Script = "uninstall.ps1";     Extra = " -StartMenuName `"$StartMenuName`""; Icon = $exe }
)
if ($enableDeskDive) {
    $defs += @{ Name = "Start DeskDive"; Script = "start-deskdive.ps1"; Extra = ""; Icon = $deskdiveExe }
}
function Set-Lnk([string]$Path, $Def) {
    $args2 = "-NoProfile -ExecutionPolicy Bypass -File `"{0}`"{1}" -f (Join-Path $PSScriptRoot $Def.Script), $Def.Extra
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($Path)
    $l.TargetPath = $ps; $l.Arguments = $args2; $l.WorkingDirectory = $root; $l.IconLocation = "$($Def.Icon),0"
    $l.Description = $Def.Name
    $l.Save()
}
function Test-Lnk([string]$Path, $Def) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($Path)
    $expectedScript = Join-Path $PSScriptRoot $Def.Script
    return ($l.Arguments.IndexOf($expectedScript, [StringComparison]::OrdinalIgnoreCase) -ge 0 -and $l.WorkingDirectory -ieq $root)
}
foreach ($d in $defs) {
    $p = Join-Path $menuDir ($d.Name + ".lnk")
    if (Test-Lnk $p $d) { Say-Ok "already done: $($d.Name)" }
    elseif ($DryRun) { Say-Dry "create shortcut '$($d.Name)' in $menuDir" }
    else { New-Item -ItemType Directory -Force $menuDir | Out-Null; Set-Lnk $p $d; Say-Ok "created '$($d.Name)'" }
}
if (-not $enableDeskDive) {
    $p = Join-Path $menuDir "Start DeskDive.lnk"
    if (Test-Lnk $p @{ Script = "start-deskdive.ps1" }) {
        if ($DryRun) { Say-Dry "remove the shortcut 'Start DeskDive'" } else { Remove-Item -LiteralPath $p -Force; Say-Ok "removed 'Start DeskDive' (DeskDive is off)" }
    }
}
$startupLnk = Join-Path ([Environment]::GetFolderPath("Startup")) ("Start " + $StartMenuName + ".lnk")
$d = $defs[0]
if (Test-Lnk $startupLnk $d) { Say-Ok "already done: starts with Windows" }
elseif (-not $Autostart) { Say-Ok "not starting with Windows (add -Autostart to change that)" }
elseif ($DryRun) { Say-Dry "create $startupLnk so Emerald starts when you sign in" }
else { Set-Lnk $startupLnk $d; Say-Ok "Emerald will start when you sign in to Windows" }

if (-not $DryRun) {
    New-Item -ItemType Directory -Force $script:StateDir | Out-Null
    $keys = New-Object System.Collections.ArrayList; $choices = [ordered]@{}
    foreach ($s in $served) {
        if ($s.Model -eq $null) { continue }
        [void]$keys.Add($s.Model.Key)
        $choices[$s.Model.Key] = [ordered]@{ context = $s.Context; vision = [bool]$s.Vision }
    }
    $record = [ordered]@{
        startMenuName       = $StartMenuName
        autostart           = [bool]($Autostart -or ($state -ne $null -and $state.autostart))
        deskdive            = [bool]$enableDeskDive
        deskdiveModel       = $deskDiveName
        deskdiveModelChosen = [bool]$deskDiveChosen
        homeChosen          = $(if ($homeChosen -and $homeItem -ne $null) { Get-ServedName $homeItem } else { "" })
        diskCacheGiB        = $diskGiB
        models              = $keys
        choices             = $choices
        installedAt         = (Get-Date).ToString("s")
    }
    [IO.File]::WriteAllText($script:StateFile, (ConvertTo-PlainJson $record) + "`r`n")
}

Write-Host ""
if ($DryRun) { Write-Host "Dry run finished. Nothing was changed." -ForegroundColor Cyan; exit 0 }
Write-Host "Emerald is installed." -ForegroundColor Green
if ((Get-OurServer) -ne $null) { Say-Warn "Emerald is running with its earlier settings. Stop and start it to use the new ones." }
Write-Host "Open the Start Menu, find '$StartMenuName', and click 'Start Emerald'."
Write-Host "Then open $(Get-ServerAddress $cfgPath)/ in your browser."
if ($finalCfg -ne $null) {
    Write-Host ""
    Write-Host "Model names to put in the `"model`" field of an API request (spell them exactly like this):"
    foreach ($e in $finalCfg.models) {
        $n = if ($e["alias"]) { [string]$e["alias"] } else { ([string]$e["model"] -split '[\\/]')[-1] }
        Write-Host ("  {0}{1}" -f $n, $(if ($finalCfg.models.Count -gt 1 -and $n -ceq [string]$finalCfg.server["home-model"]) { "   (home model: also answers a request with another name, or with none)" } else { "" }))
    }
    if ($finalCfg.models.Count -eq 1) { Write-Host "  (with one model installed it answers whatever name is sent)" }
} else {
    Write-Host "No model is installed yet: run the installer again and pick one before you start Emerald."
}
if ($enableDeskDive) {
    Write-Host ""
    Write-Host "DeskDive desktop controller is ready:" -ForegroundColor Green
    Write-Host "  1. Start Emerald first, then click 'Start DeskDive' in the Start Menu."
    Write-Host "  2. For MCP clients (Claude Code, Cursor, OpenCode), run:"
    Write-Host "     bin\deskdive.exe --config deskdive.toml mcp --print-config"
    Write-Host "  Moving the mouse or pressing any key pauses it; Esc twice stops it."
    Write-DeskDiveModes "  "
}
exit 0
