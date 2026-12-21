# install.ps1 - unified interactive installer for Emerald (Windows 11 on Arm, RTX Spark N1X). Windows PowerShell 5.1, no admin needed.
#
#   Install Emerald.cmd                                 double-click: interactive model picker + optional DeskDive controller
#   install.ps1 -Models qwen4,muse -DeskDive            non-interactive: install selected models + DeskDive
#   install.ps1 -DryRun                                 print what each step would do, change nothing
#   install.ps1 -Source D:\packs -Link                  take model packs from a folder (hard link when on the same drive)
#   install.ps1 -SkipModel                              set up runtime only (add models later by running this again)
#   install.ps1 -Verify                                 also hash already-present model packs (several minutes)
#   install.ps1 -Autostart                              also start Emerald when you sign in to Windows
#
# Running it again repairs or updates: every step that is already right is skipped.
param(
    [switch]$DryRun,
    [string[]]$Models = @(),
    [switch]$DeskDive,
    [switch]$NoDeskDive,
    [string]$Source = "",
    [switch]$Link,
    [switch]$SkipModel,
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

if (-not (Test-Path -LiteralPath $exe)) {
    Say-Fail "bin\basalt.exe is not in $root. Run this installer from inside the unzipped Emerald folder (the one that holds bin, serve and data)."
    exit 1
}

if ($DeskDive -and $NoDeskDive) {
    Say-Fail "Do not pass both -DeskDive and -NoDeskDive."
    exit 1
}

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

# ---------------------------------------------------------------- helper: find pack in -Source
function Find-SourcePack([string]$SourceArg, $Model) {
    if (-not $SourceArg) { return $null }
    if (Test-Path -LiteralPath $SourceArg -PathType Leaf) {
        if ((Split-Path -Leaf $SourceArg) -ieq $Model.FileName) { return $SourceArg }
        return $null
    }
    if (-not (Test-Path -LiteralPath $SourceArg -PathType Container)) { return $null }
    # Check flat folder and common subdirectories (models\muse, models\mistral5, models\nemotronh).
    $candidates = @(
        (Join-Path $SourceArg $Model.FileName),
        (Join-Path (Join-Path $SourceArg $Model.Key) $Model.FileName),
        (Join-Path (Join-Path $SourceArg "nemotronh") $Model.FileName)
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c -PathType Leaf) { return $c }
    }
    return $null
}

# ---------------------------------------------------------------- 0. select models and DeskDive
$flatModels = @()
foreach ($item in $Models) {
    foreach ($tok in ($item -split ',')) {
        $t = $tok.Trim()
        if ($t) { $flatModels += $t }
    }
}

$interactive = (-not $NonInteractive) -and (-not $SkipModel) -and ($flatModels.Count -eq 0) -and (-not $DeskDive) -and (-not $NoDeskDive)
$selectedModels = @()
$enableDeskDive = $false

if ($SkipModel) {
    $selectedModels = @()
    $enableDeskDive = [bool]$DeskDive
} elseif ($flatModels.Count -gt 0) {
    $seen = @{}
    foreach ($tok in $flatModels) {
        if ($tok -ieq "all") {
            foreach ($m in $script:ModelCatalog) {
                if (-not $seen[$m.Key]) { $seen[$m.Key] = $true; $selectedModels += $m }
            }
            continue
        }
        $m = Get-ModelEntry $tok
        if ($m -eq $null) {
            $valid = ($script:ModelCatalog | ForEach-Object { $_.Key }) -join ", "
            Say-Fail "Unknown model '$tok'. Valid names: $valid, all"
            exit 1
        }
        if (-not $seen[$m.Key]) { $seen[$m.Key] = $true; $selectedModels += $m }
    }
    if ($DeskDive) { $enableDeskDive = $true }
    elseif ($NoDeskDive) { $enableDeskDive = $false }
    elseif (-not $NonInteractive) {
        Write-Host ""
        Write-Host "Optional: DeskDive v0.4.1 (native Rust desktop controller)" -ForegroundColor Cyan
        Write-Host "  Lets Emerald observe your screen and click/type with local safety gates."
        Write-Host "  Works with: Qwen4-35B-A3B, Qwen4-35B-A3B Abliterated, Muse Glimmer 1.5, Mistral 5 Nano."
        Write-Host "  Does NOT work with: Nemotron-Labs Cascade-3 30B A3B (text-only, no vision encoder)."
        $ans = Read-Host "Enable DeskDive desktop controller? [y/N]"
        $enableDeskDive = ($ans -match '^[yY]')
    }
} elseif ($NonInteractive) {
    $selectedModels = @($script:ModelCatalog[0])
    $enableDeskDive = [bool]$DeskDive
} else {
    Write-Host "Select which tested models to install for Emerald:" -ForegroundColor Cyan
    Write-Host ""
    foreach ($m in $script:ModelCatalog) {
        $present = Test-Path -LiteralPath (Join-Path $modelsDir $m.FileName)
        $tag = if ($present) { " [already in models\]" } else { "" }
        $ddTag = if ($m.DeskDive) { "DeskDive: YES" } else { "DeskDive: NO (text-only)" }
        Write-Host ("  [{0}] {1}{2}" -f $m.Number, $m.Label, $tag) -ForegroundColor White
        Write-Host ("      Size: {0}  |  {1}" -f $m.SizeText, $ddTag)
        Write-Host ("      {0}" -f $m.Summary) -ForegroundColor DarkGray
    }
    Write-Host ""
    Write-Host "Enter numbers separated by commas (e.g. 1 or 1,3), 'all', or 'none' to skip models."
    $pick = Read-Host "Models to install [default: 1 (Qwen4-35B-A3B)]"
    if ([string]::IsNullOrWhiteSpace($pick)) { $pick = "1" }
    if ($pick.Trim() -ieq "none" -or $pick.Trim() -ieq "skip") {
        $SkipModel = $true
        $selectedModels = @()
    } else {
        $seen = @{}
        foreach ($tok in ($pick -split '[,\s]+')) {
            $t = $tok.Trim()
            if (-not $t) { continue }
            if ($t -ieq "all") {
                foreach ($m in $script:ModelCatalog) {
                    if (-not $seen[$m.Key]) { $seen[$m.Key] = $true; $selectedModels += $m }
                }
                continue
            }
            $m = Get-ModelEntry $t
            if ($m -eq $null) {
                Say-Fail "Unrecognized choice '$t'. Run the installer again and enter 1-5, 'all', or 'none'."
                exit 1
            }
            if (-not $seen[$m.Key]) { $seen[$m.Key] = $true; $selectedModels += $m }
        }
    }

    Write-Host ""
    Write-Host "Optional: DeskDive v0.4.1 (native Rust desktop controller)" -ForegroundColor Cyan
    Write-Host "  Gives Emerald local desktop observation and control (CLI/TUI + MCP server)"
    Write-Host "  with physical takeover (move mouse/key to pause, Esc-Esc to stop, Confirm gate)."
    Write-Host "  Compatible models (vision):  1. Qwen4-35B-A3B, 2. Qwen4 Abliterated,"
    Write-Host "                               3. Muse Glimmer 1.5, 4. Mistral 5 Nano"
    Write-Host "  Not compatible (text-only):  5. Nemotron-Labs Cascade-3 30B A3B"
    $ddAns = Read-Host "Set up DeskDive desktop controller with Emerald? [y/N]"
    $enableDeskDive = ($ddAns -match '^[yY]')
}

# Check DeskDive compatibility against the selected models.
$visionModels = @($selectedModels | Where-Object { $_.DeskDive })
$textOnlyModels = @($selectedModels | Where-Object { -not $_.DeskDive })
if ($enableDeskDive) {
    if (-not (Test-Path -LiteralPath $deskdiveExe)) {
        Say-Warn "bin\deskdive.exe is not bundled in this folder. DeskDive config will be skipped."
        $enableDeskDive = $false
    } elseif ($selectedModels.Count -gt 0 -and $visionModels.Count -eq 0) {
        Write-Host ""
        Say-Warn "You enabled DeskDive, but only selected text-only model(s): $(($textOnlyModels | ForEach-Object { $_.Alias }) -join ', ')."
        Say-Warn "DeskDive requires a vision-capable model (Qwen4-35B-A3B, Qwen4 Abliterated, Muse Glimmer 1.5, or Mistral 5 Nano)."
        if ($interactive) {
            $addQ4 = Read-Host "Add #1 (Qwen4-35B-A3B) so DeskDive has a vision model? [Y/n]"
            if ($addQ4 -notmatch '^[nN]') {
                $selectedModels = @($script:ModelCatalog[0]) + $selectedModels
                $visionModels = @($selectedModels | Where-Object { $_.DeskDive })
            }
        }
    }
}

Write-Host ""
if ($selectedModels.Count -eq 0) {
    Say-Ok "Selected models: none (runtime setup only)"
} else {
    $names = ($selectedModels | ForEach-Object {
        $dd = if ($_.DeskDive) { "DeskDive OK" } else { "text-only" }
        "$($_.Alias) [$dd]"
    }) -join ", "
    Say-Ok "Selected models: $names"
}
if ($enableDeskDive) {
    $ddTargets = if ($visionModels.Count -gt 0) { ($visionModels | ForEach-Object { $_.Alias }) -join ", " } else { "none selected yet" }
    Say-Ok "DeskDive desktop controller: ENABLED (compatible selected models: $ddTargets)"
} else {
    Say-Ok "DeskDive desktop controller: not enabled (re-run installer with -DeskDive anytime)"
}
Write-Host ""

# ---------------------------------------------------------------- 1. checks
Write-Host "Step 1: checking this computer" -ForegroundColor Cyan
$fatal = $false

$arch = $env:PROCESSOR_ARCHITECTURE
try { $arch = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString() } catch { }
if ($arch -match "Arm64|ARM64") { Say-Ok "Windows on ARM64" }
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

# Compute disk space needed across all selected models, accounting for already-complete packs, partial .part files,
# hard-links on the same volume, SC117 delta patching, and Cascade-3 temporary BF16 conversion headroom.
$needBytes = [int64](1GB)   # runtime + cuBLAS + .venv + safety margin
$modelPlan = @()
$qwen4SelectedOrPresent = @($selectedModels | Where-Object { $_.Key -eq "qwen4" }).Count -gt 0 -or (Test-Path -LiteralPath (Join-Path $modelsDir "Qwen4-35B-A3B-NVFP4.basalt"))

foreach ($m in $selectedModels) {
    $dest = Join-Path $modelsDir $m.FileName
    $verified = Test-VerifiedStamp $dest $m
    $existsRightSize = (Test-Path -LiteralPath $dest) -and (
        ($m.Kind -eq "pack" -and (Get-Item -LiteralPath $dest).Length -eq $m.Size) -or
        ($m.Kind -eq "convert" -and (Get-Item -LiteralPath $dest).Length -ge 1GB -and (Test-BasaltMagic $dest))
    )
    $srcFile = Find-SourcePack $Source $m
    $action = "download"
    $addBytes = [int64]0
    $partPath = $dest + ".part"
    $partBytes = if (Test-Path -LiteralPath $partPath) { [int64](Get-Item -LiteralPath $partPath).Length } else { [int64]0 }

    if ($verified) {
        $action = "present-verified"
    } elseif ($existsRightSize) {
        $action = "present-unverified"
    } elseif ($srcFile) {
        $sameVol = ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($srcFile)) -ieq [IO.Path]::GetPathRoot($root))
        if ($Link -and $sameVol) { $action = "link"; $addBytes = 0 }
        else { $action = "copy"; $addBytes = (Get-Item -LiteralPath $srcFile).Length }
    } elseif ($m.Kind -eq "convert") {
        $action = "convert"
        $bf16Dir = Join-Path $modelsDir ".cascade3-bf16"
        $haveBf16 = [int64]0
        if (Test-Path -LiteralPath $bf16Dir) {
            $haveBf16 = [int64]((Get-ChildItem -LiteralPath $bf16Dir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum)
        }
        $remBf16 = [Math]::Max([int64]0, $m.SourceBytes - $haveBf16)
        $addBytes = $remBf16 + $m.Size + [int64](2GB)
    } else {
        $action = "download"
        $addBytes = [Math]::Max([int64]0, $m.Size - $partBytes) + [int64](2GB)
        if ($m.Key -eq "qwen4-abliterated" -and $qwen4SelectedOrPresent) {
            # Delta patch writes the 34.4 GB destination plus temporary 4.2 GB delta file.
            $deltaPart = Join-Path $dlDir "basalt-p3-delta.bin.part"
            $deltaHave = if (Test-Path -LiteralPath $deltaPart) { [int64](Get-Item -LiteralPath $deltaPart).Length } else { [int64]0 }
            $addBytes = $m.Size + [Math]::Max([int64]0, $m.DeltaSize - $deltaHave) + [int64](1GB)
        }
    }
    $needBytes += $addBytes
    $modelPlan += [ordered]@{ Model = $m; Dest = $dest; Src = $srcFile; Action = $action; NeedBytes = $addBytes }
}

if ($Source -and ($selectedModels.Count -gt 0)) {
    $anyFound = @($modelPlan | Where-Object { $_.Src -ne $null -or $_.Action -like "present-*" }).Count -gt 0
    if (-not $anyFound) {
        Say-Warn "-Source '$Source' did not contain any of the selected pack files; missing models will be downloaded from Hugging Face."
    }
}

$needGB = [Math]::Ceiling($needBytes / 1GB)
$drive = Get-PSDrive -Name ([IO.Path]::GetPathRoot($root).Substring(0, 1)) -ErrorAction SilentlyContinue
if ($drive -ne $null) {
    $freeGB = $drive.Free / 1GB
    if ($freeGB -lt $needGB) {
        Say-Fail ("Only {0:N1} GB is free on {1}: and this selection needs about {2} GB. Free some space, pick fewer models, or move the Emerald folder to a bigger drive." -f $freeGB, $drive.Name, $needGB)
        $fatal = $true
    } else {
        Say-Ok ("free disk space: {0:N0} GB (need about {1} GB)" -f $freeGB, $needGB)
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

function Verify-And-Quarantine([string]$Path, $Model) {
    if ($Model.Hashes.Count -eq 0) {
        if (-not (Test-BasaltMagic $Path)) {
            $bad = (Split-Path -Leaf $Path) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
            Rename-Item -LiteralPath $Path -NewName $bad
            Say-Fail "$($Model.FileName) does not have a valid BASALTMF header. Moved aside as $bad."
            return $false
        }
        $h = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
        Save-VerifiedStamp $Path $h
        Say-Ok "verified $($Model.FileName) (sha256 $($h.Substring(0,12))...)"
        return $true
    }
    Say-Do ("hashing {0} ({1}): this may take a few minutes, please wait" -f $Model.FileName, (Format-GB (Get-Item -LiteralPath $Path).Length))
    $h = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Model.Hashes -contains $h) {
        Save-VerifiedStamp $Path $h
        Say-Ok "SHA-256 verified ($h)"
        return $true
    }
    # Quarantine damaged/wrong pack so a re-run never accepts it by size alone.
    $bad = (Split-Path -Leaf $Path) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
    Rename-Item -LiteralPath $Path -NewName $bad
    Say-Fail "SHA-256 is $h, which does not match the pinned hash for $($Model.FileName). Moved aside as $bad; run the installer again to re-download."
    return $false
}

if ($modelPlan.Count -eq 0) {
    Say-Ok "skipped (no models selected). Run the installer again anytime to download models."
} else {
    foreach ($item in $modelPlan) {
        $m = $item.Model
        $dest = $item.Dest
        $srcFile = $item.Src
        $act = $item.Action
        Write-Host ""
        Write-Host ("  -> {0} ({1})" -f $m.Label, $m.FileName) -ForegroundColor White

        if ($act -eq "present-verified") {
            if ($Verify) {
                if (-not $DryRun) { if (-not (Verify-And-Quarantine $dest $m)) { exit 1 } }
                else { Say-Dry "re-hash $dest" }
            } else {
                Say-Ok "already installed and verified in models\"
            }
            continue
        }

        if ($act -eq "present-unverified") {
            if ($DryRun) {
                if ($Verify -or $m.Hashes.Count -gt 0) { Say-Dry "verify existing $dest (hash check) and record stamp" }
                else { Say-Dry "check BASALTMF header on existing $dest" }
            } else {
                if ($Verify) {
                    if (-not (Verify-And-Quarantine $dest $m)) { exit 1 }
                } else {
                    # Unstamped existing file with matching size: check magic header; recommend -Verify for full SHA-256.
                    if (-not (Test-BasaltMagic $dest)) {
                        $bad = (Split-Path -Leaf $dest) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                        Rename-Item -LiteralPath $dest -NewName $bad
                        Say-Fail "$($m.FileName) in models\ is not a valid BASALTMF pack (moved aside as $bad). Re-run to download."
                        exit 1
                    }
                    Say-Ok "already present in models\ with expected size and header (add -Verify to hash it)"
                }
            }
            continue
        }

        if ($act -eq "link" -or $act -eq "copy") {
            if ($DryRun) {
                Say-Dry "$act $srcFile -> $dest"
                continue
            }
            if ($m.Kind -eq "pack" -and (Get-Item -LiteralPath $srcFile).Length -ne $m.Size) {
                Say-Fail "$srcFile is not $($m.Size) bytes, so it is not the expected $($m.FileName) pack."
                exit 1
            }
            New-Item -ItemType Directory -Force $modelsDir | Out-Null
            if (Test-Path -LiteralPath $dest) {
                $aside = (Split-Path -Leaf $dest) + ".other-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                Rename-Item -LiteralPath $dest -NewName $aside
                Say-Warn "models\ already held another file named $($m.FileName); renamed to $aside"
            }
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
                Say-Do ("copying {0}, please wait" -f (Format-GB (Get-Item -LiteralPath $srcFile).Length))
                Copy-Item -LiteralPath $srcFile -Destination $dest
                Say-Ok "copied"
            }
            if ($Verify) {
                if (-not (Verify-And-Quarantine $dest $m)) { exit 1 }
            } elseif (Test-BasaltMagic $dest) {
                if ($m.Hashes.Count -eq 0) { Save-VerifiedStamp $dest "source-magic-ok" }
            } else {
                $bad = (Split-Path -Leaf $dest) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                Rename-Item -LiteralPath $dest -NewName $bad
                Say-Fail "Copied file is not a valid BASALTMF pack (moved aside as $bad)."
                exit 1
            }
            continue
        }

        if ($act -eq "convert") {
            if ($DryRun) {
                Say-Dry "download $($m.Repo) @ $($m.Revision.Substring(0,8)) (~58.8 GB BF16), convert locally via tools\convert\convert.py to $dest (19.7 GB), then delete temporary BF16 shards"
                continue
            }
            New-Item -ItemType Directory -Force $modelsDir | Out-Null
            if (Test-Path -LiteralPath $dest) {
                $aside = (Split-Path -Leaf $dest) + ".other-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                Rename-Item -LiteralPath $dest -NewName $aside
                Say-Warn "models\ already held another file named $($m.FileName); renamed to $aside"
            }
            Say-Do "downloading $($m.Repo) BF16 checkpoint (~58.8 GB, resumable) and converting to NVFP4 .basalt (~8 min)..."
            & $venvPy -I (Join-Path $PSScriptRoot "cascade3-fetch.py") $m.Repo $m.Revision $root $dest
            if ($LASTEXITCODE -ne 0) {
                Say-Fail "Cascade-3 download/conversion did not finish. Run the installer again to resume."
                exit 1
            }
            if (-not (Verify-And-Quarantine $dest $m)) { exit 1 }
            continue
        }

        # Standard pack download (with SC117 delta optimization when standard Qwen4 e986e975 is already present!)
        $usedDelta = $false
        $q4Path = Join-Path $modelsDir "Qwen4-35B-A3B-NVFP4.basalt"
        if ($m.Key -eq "qwen4-abliterated" -and (Test-Path -LiteralPath $q4Path)) {
            $store = Get-VerifiedStore
            $q4CanDelta = $false
            if ($store.ContainsKey("Qwen4-35B-A3B-NVFP4.basalt") -and ([string]$store["Qwen4-35B-A3B-NVFP4.basalt"].sha256 -ieq $m.DeltaBaseHash)) {
                $q4CanDelta = $true
            }
            if ($q4CanDelta) {
                $usedDelta = $true
                if ($DryRun) {
                    Say-Dry "download 4.2 GB SC117 delta patch from $($m.Repo) @ $($m.Revision.Substring(0,8)) and patch $q4Path -> $dest"
                    continue
                }
                Say-Do "standard Qwen4 (e986e975) is installed: using 4.2 GB delta patch instead of 34.4 GB full download"
                New-Item -ItemType Directory -Force $dlDir | Out-Null
                $deltaBin = Join-Path $dlDir "basalt-p3-delta.bin"
                $deltaPy = Join-Path $dlDir "apply_basalt_delta.py"
                $deltaUrl = "https://huggingface.co/$($m.Repo)/resolve/$($m.Revision)/$($m.DeltaFile)"
                $scriptUrl = "https://huggingface.co/$($m.Repo)/resolve/$($m.Revision)/$($m.DeltaScript)"
                Get-Download $scriptUrl $deltaPy 0
                Get-Download $deltaUrl $deltaBin $m.DeltaSize
                $dh = (Get-FileHash -LiteralPath $deltaBin -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($dh -ine $m.DeltaHash) {
                    Remove-Item -LiteralPath $deltaBin -Force
                    Say-Fail "SC117 delta SHA-256 mismatch ($dh). Deleted delta; run the installer again."
                    exit 1
                }
                Say-Ok "SC117 delta SHA-256 verified"
                Say-Do "applying binary delta to build $($m.FileName)..."
                & $venvPy -I $deltaPy --src $q4Path --patch $deltaBin --dst $dest
                if ($LASTEXITCODE -ne 0) {
                    Say-Fail "Applying SC117 delta failed (exit $LASTEXITCODE)."
                    exit 1
                }
                Remove-Item -LiteralPath $deltaBin -Force -ErrorAction SilentlyContinue
                Remove-Item -LiteralPath $deltaPy -Force -ErrorAction SilentlyContinue
                if (-not (Verify-And-Quarantine $dest $m)) { exit 1 }
            }
        }

        if (-not $usedDelta) {
            $url = "https://huggingface.co/$($m.Repo)/resolve/$($m.Revision)/$($m.FileName)"
            if ($DryRun) {
                Say-Dry "download $($m.FileName) ($($m.SizeText)) from $($m.Repo) @ $($m.Revision.Substring(0,8)) into models\ (resumable), then verify size & SHA-256"
                continue
            }
            Say-Do ("downloading {0} ({1}) from Hugging Face (Ctrl+C safe; re-running resumes)" -f $m.FileName, $m.SizeText)
            New-Item -ItemType Directory -Force $modelsDir | Out-Null
            if (Test-Path -LiteralPath $dest) {
                $aside = (Split-Path -Leaf $dest) + ".other-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                Rename-Item -LiteralPath $dest -NewName $aside
                Say-Warn "models\ already held a file of another size named $($m.FileName); renamed to $aside"
            }
            try {
                Get-Download $url $dest $m.Size
            } catch {
                Say-Warn "direct download failed ($($_.Exception.Message)); falling back to huggingface_hub"
                # Delete partial HTTP file before fallback so disk usage does not double (D6).
                $part = $dest + ".part"
                if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue }
                & $venvPy -I (Join-Path $PSScriptRoot "hf-fetch.py") $m.Repo $m.FileName $m.Revision $modelsDir
                if ($LASTEXITCODE -ne 0) {
                    Say-Fail "download of $($m.FileName) did not finish. Check your internet connection and run the installer again."
                    exit 1
                }
            }
            if ((Get-Item -LiteralPath $dest).Length -ne $m.Size) {
                $bad = (Split-Path -Leaf $dest) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
                Rename-Item -LiteralPath $dest -NewName $bad
                Say-Fail "downloaded $($m.FileName) has the wrong size (moved aside as $bad)."
                exit 1
            }
            if (-not (Verify-And-Quarantine $dest $m)) { exit 1 }
        }
    }
}

# ---------------------------------------------------------------- 5. generate basalt_config.json & DeskDive config
Write-Host ""
Write-Host "Step 5: configuration (basalt_config.json & DeskDive)" -ForegroundColor Cyan

# Decide which models go into basalt_config.json: selected models, or fall back to default Qwen4 when -SkipModel.
$cfgModels = New-Object System.Collections.ArrayList
if ($selectedModels.Count -gt 0) {
    foreach ($sm in $selectedModels) { [void]$cfgModels.Add($sm) }
} else {
    [void]$cfgModels.Add($script:ModelCatalog[0])
}
$isMulti = ($cfgModels.Count -gt 1)
$modelEntries = New-Object System.Collections.ArrayList
for ($idx = 0; $idx -lt $cfgModels.Count; $idx++) {
    $m = $cfgModels[$idx]
    $entry = [ordered]@{
        model            = "models/" + $m.FileName
        alias            = $m.Alias
        gpu              = "0"
        "max-context"    = $m.MaxContext
        kv               = $m.Kv
        "fit-max-tokens" = $true
        "max-running"    = 4
    }
    if ($m.Spec -gt 0) { $entry["spec"] = $m.Spec }
    if ($m.ReasoningEffort) { $entry["reasoning-effort"] = $m.ReasoningEffort }
    if ($enableDeskDive -and $m.DeskDive) {
        $entry["vision"] = "dynamic"
        if ($m.VisionBudget -gt 0) { $entry["resident-budget-gib"] = $m.VisionBudget }
    } elseif ($m.ResidentBudget -gt 0) {
        $entry["resident-budget-gib"] = $m.ResidentBudget
    }
    if ($isMulti -and $idx -gt 0) {
        $entry["idle-unload"] = 60
    }
    [void]$modelEntries.Add($entry)
}

$engineBlock = [ordered]@{
    "vram-reserve-mib"            = 1024
    "ram-reserve-mib"             = 4096
    "conversation-cache-mib"      = 2048
    "conversation-cache-disk-mib" = 8192
    "gpu-wait"                    = "lazy"
}
if ($isMulti -or @($cfgModels | Where-Object { $_.Key -eq "mistral5" }).Count -gt 0) {
    $engineBlock["conversation-cache-disk-min-tokens"] = 2048
}
$serverBlock = [ordered]@{
    host = "127.0.0.1"
    port = 8080
}
if ($isMulti) {
    $serverBlock["home-model"] = $cfgModels[0].Alias
}

$cfgObj = [ordered]@{
    version = 2
    models  = $modelEntries
    engine  = $engineBlock
    server  = $serverBlock
}
$cfgPath = Join-Path $root "basalt_config.json"

if ($DryRun) {
    Say-Dry ("write basalt_config.json for: " + (($cfgModels | ForEach-Object { $_.Alias }) -join ", "))
} else {
    [IO.File]::WriteAllText($cfgPath, ($cfgObj | ConvertTo-Json -Depth 8) + "`r`n")
    Say-Ok ("wrote basalt_config.json ({0} model(s), home={1})" -f $cfgModels.Count, $cfgModels[0].Alias)
}

if ($enableDeskDive) {
    $ddModel = if ($visionModels.Count -gt 0) { $visionModels[0].Alias } else { "Qwen4-35B-A3B" }
    $tomlLines = @(
        "# Generated by the Emerald installer for DeskDive v0.4.1."
        "# Vision-capable models compatible with DeskDive:"
        "#   Qwen4-35B-A3B, Qwen4-35B-A3B-abliterated, Muse-Glimmer-1.5-30B, Mistral-5-Nano-Preview"
        "# Text-only (NOT compatible with DeskDive screenshots):"
        "#   Nemotron-Labs-Cascade-3-30B-A3B"
        "version = 1"
        ""
        "[providers.emerald]"
        'kind = "openai-compat"'
        'endpoint = "http://127.0.0.1:8080/v1"'
        ('model = "{0}"' -f $ddModel)
        "thinking = false"
        ""
        "[routing]"
        'speech = "disabled"'
        'brain = "emerald"'
        'decide = "local"'
        'motor = "direct"'
        'verify = "os"'
        ""
        "[control]"
        'execution_mode = "standard"'
        'pacing = "standard"'
        "action_block_enabled = false"
        ""
        "[ui]"
        'locale = "en"'
        "hud_scale = 1.0"
        ""
    )
    if ($DryRun) {
        Say-Dry "write deskdive.toml wired to http://127.0.0.1:8080/v1 (model: $ddModel) and run bin\deskdive.exe --config deskdive.toml self-check"
    } else {
        [IO.File]::WriteAllText($deskdiveToml, ($tomlLines -join "`r`n"))
        Say-Ok "wrote deskdive.toml (provider=emerald, model=$ddModel)"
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
        Write-Host "> bin\basalt.exe config check basalt_config.json"
        $o = & cmd.exe /c "`"$exe`" config check basalt_config.json 2>&1"
        $cfgExit = $LASTEXITCODE
        $o | ForEach-Object { Write-Host "  $_" }
        if (@($o).Count -eq 0) { Write-Host "  (no output: the config has no problems)" }
    } finally { Pop-Location }
    if ($docExit -eq 0) { Say-Ok "doctor passed" } else { Say-Warn "doctor reported a problem (exit $docExit); read its output above" }
    if ($cfgExit -eq 0) { Say-Ok "config check passed" }
    elseif ($SkipModel) { Say-Warn "config check failed (exit $cfgExit), expected while models were skipped" }
    else { Say-Warn "config check failed (exit $cfgExit); read its output above" }

    if ($enableDeskDive -and (Test-Path -LiteralPath $deskdiveExe)) {
        Write-Host "> bin\deskdive.exe --config deskdive.toml self-check"
        $o = & cmd.exe /c "`"$deskdiveExe`" --config `"$deskdiveToml`" self-check 2>&1"
        $ddExit = $LASTEXITCODE
        $o | ForEach-Object { Write-Host "  $_" }
        if ($ddExit -eq 0) { Say-Ok "DeskDive self-check passed" } else { Say-Warn "DeskDive self-check reported warnings (exit $ddExit)" }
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
$startupLnk = Join-Path ([Environment]::GetFolderPath("Startup")) ("Start " + $StartMenuName + ".lnk")
if ($Autostart) {
    $d = $defs[0]
    if (Test-Lnk $startupLnk $d) { Say-Ok "already done: starts with Windows" }
    elseif ($DryRun) { Say-Dry "create $startupLnk so Emerald starts when you sign in" }
    else { Set-Lnk $startupLnk $d; Say-Ok "Emerald will start when you sign in to Windows" }
} else { Say-Ok "not starting with Windows (add -Autostart to change that)" }

if (-not $DryRun) {
    New-Item -ItemType Directory -Force $script:StateDir | Out-Null
    $stateModels = New-Object System.Collections.ArrayList
    foreach ($sm in $selectedModels) { [void]$stateModels.Add($sm.Key) }
    $state = [ordered]@{
        startMenuName = $StartMenuName
        autostart     = [bool]$Autostart
        deskdive      = [bool]$enableDeskDive
        models        = $stateModels
        installedAt   = (Get-Date).ToString("s")
    }
    if ((-not $Autostart) -and (Test-Path -LiteralPath $script:StateFile)) {
        $old = Get-StateInfo; if ($old -ne $null -and $old.autostart) { $state.autostart = $true }
    }
    [IO.File]::WriteAllText($script:StateFile, ($state | ConvertTo-Json -Depth 4))
}

Write-Host ""
if ($DryRun) { Write-Host "Dry run finished. Nothing was changed." -ForegroundColor Cyan }
else {
    Write-Host "Emerald is installed." -ForegroundColor Green
    Write-Host "Open the Start Menu, find '$StartMenuName', and click 'Start Emerald'."
    Write-Host "Then open http://127.0.0.1:8080/ in your browser."
    if ($enableDeskDive) {
        Write-Host ""
        Write-Host "DeskDive desktop controller is ready:" -ForegroundColor Green
        Write-Host "  1. Start Emerald first, then click 'Start DeskDive' in the Start Menu (or run:"
        Write-Host "     bin\deskdive.exe --config deskdive.toml ui)"
        Write-Host "  2. For MCP clients (Claude Code, Cursor, OpenCode), run:"
        Write-Host "     bin\deskdive.exe --config deskdive.toml mcp --print-config"
        Write-Host "  Safety: move mouse or press any key to pause, press Esc twice to stop."
    }
}
exit 0
