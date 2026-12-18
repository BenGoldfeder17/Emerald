# install.ps1 - one-step installer for Emerald (Windows 11 on Arm, RTX Spark N1X). Windows PowerShell 5.1, no admin needed.
#
#   Install Emerald.cmd                      double-click: everything below with the defaults
#   install.ps1 -DryRun                      print what each step would do, change nothing
#   install.ps1 -Source D:\packs -Link       take the model pack from a folder (hard link when on the same drive)
#   install.ps1 -SkipModel                   leave the 34 GB model out (add it later by running this again)
#   install.ps1 -Verify                      also hash the model pack (several minutes)
#   install.ps1 -Autostart                   also start Emerald when you sign in to Windows
#
# Running it again repairs or updates: every step that is already right is skipped.
param(
    [switch]$DryRun,
    [string]$Source = "",
    [switch]$Link,
    [switch]$SkipModel,
    [switch]$Verify,
    [switch]$Autostart,
    [string]$StartMenuName = "Emerald",
    [switch]$ForceDownloadUv,        # use the downloaded uv even when one is on PATH
    [switch]$CheckModelOnHub,        # only ask Hugging Face for the pack's size and compare it with the expected size
    [string]$CublasVersion = "13.4.2"
)
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "common.ps1")

$root = $script:EmeraldRoot
$bin = Join-Path $root "bin"
$exe = Join-Path $bin "basalt.exe"
$modelsDir = Join-Path $root "models"
$modelPath = Join-Path $modelsDir $script:ModelName
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
$uvDir = Join-Path $script:StateDir "uv"
$dlDir = Join-Path $script:StateDir "downloads"

# Pinned: official standalone uv for Windows ARM64 (github.com/astral-sh/uv releases; the .sha256 file there says the same).
$uvVersion = "0.13.8"
$uvUrl = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-aarch64-pc-windows-msvc.zip"
$uvSha = "59e6d919bed1f72035e622a7c930058f08a8931c4c78ceaf9f56e7fb74dd2c48"

$redistBase = "https://developer.download.nvidia.com/compute/cuda/redist/"
$modelUrl = "https://huggingface.co/$($script:ModelRepo)/resolve/$($script:ModelRevision)/$($script:ModelName)"

Write-Host ""
Write-Host "Emerald installer" -ForegroundColor Green
Write-Host "  folder: $root"
if ($DryRun) { Write-Host "  DRY RUN: nothing will be changed." -ForegroundColor Cyan }
Write-Host ""

if (-not (Test-Path -LiteralPath $exe)) {
    Say-Fail "bin\basalt.exe is not in $root. Run this installer from inside the unzipped Emerald folder (the one that holds bin, serve and data)."
    exit 1
}

# ---------------------------------------------------------------- hub check only
if ($CheckModelOnHub) {
    Say-Do "asking Hugging Face for the size of $($script:ModelName) at revision $($script:ModelRevision) (no download)"
    $req = [Net.HttpWebRequest]::Create($modelUrl)
    $req.Method = "HEAD"; $req.UserAgent = "emerald-installer"; $req.AllowAutoRedirect = $true
    $resp = $req.GetResponse()
    $len = $resp.ContentLength
    $linked = $resp.Headers["X-Linked-Size"]
    $resp.Close()
    Write-Host "  final Content-Length: $len   X-Linked-Size: $linked   expected: $($script:ModelSize)"
    if ($len -eq $script:ModelSize) { Say-Ok "the Hub's file has the expected size"; exit 0 }
    Say-Fail "the Hub reports a different size than the README (the pinned revision may have changed)"; exit 1
}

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
    Say-Fail "nvidia-smi was not found, so no NVIDIA driver is installed. Install the current NVIDIA driver for your RTX Spark laptop (GeForce Experience, the NVIDIA app, or your laptop maker's driver page), restart, and run this again."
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
        if ($gpuGB -lt 32) { Say-Warn ("The GPU can use only {0:N1} GB of memory. Emerald's default setup wants about 32 GB or more; it may not load. On N1X laptops the share is set in the BIOS or the NVIDIA settings; raise it if you can." -f $gpuGB) }
        else { Say-Ok ("GPU memory share: {0:N1} GB" -f $gpuGB) }
    }
}

$ramBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
if ($ramBytes / 1GB -lt 20) { Say-Warn ("Windows sees only {0:N0} GB of RAM (the GPU's share is not counted). Emerald needs roughly 20 GB or more for itself; with less, lower the context in basalt_config.json." -f ($ramBytes / 1GB)) }
else { Say-Ok ("RAM: {0:N0} GB" -f ($ramBytes / 1GB)) }

$modelPresent = (Test-Path -LiteralPath $modelPath) -and ((Get-Item -LiteralPath $modelPath).Length -eq $script:ModelSize)
$needGB = 1
$srcFile = ""
if (-not $SkipModel -and -not $modelPresent) {
    $needGB = 38
    if ($Source) {
        if (Test-Path -LiteralPath $Source -PathType Container) { $srcFile = Join-Path $Source $script:ModelName } else { $srcFile = $Source }
        if (-not (Test-Path -LiteralPath $srcFile)) {
            Say-Fail "-Source: '$srcFile' does not exist. Point -Source at the folder that holds $($script:ModelName), or leave it out to download the pack."
            $fatal = $true
        } elseif ($Link -and ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($srcFile)) -ieq [IO.Path]::GetPathRoot($root))) { $needGB = 1 }
    }
}
$drive = Get-PSDrive -Name ([IO.Path]::GetPathRoot($root).Substring(0, 1)) -ErrorAction SilentlyContinue
if ($drive -ne $null) {
    $freeGB = $drive.Free / 1GB
    if ($freeGB -lt $needGB) { Say-Fail ("Only {0:N1} GB is free on {1} and this step needs about {2} GB. Free some space or move the Emerald folder to a bigger drive." -f $freeGB, $drive.Name + ":", $needGB); $fatal = $true }
    else { Say-Ok ("free disk space: {0:N0} GB (need about {1} GB)" -f $freeGB, $needGB) }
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
    if ($DryRun) { Say-Dry "read ${redistBase}redistrib_$CublasVersion.json, download the libcublas windows-arm64 archive (~150 MB), check its SHA-256, copy $($dlls -join ' and ') into bin\" }
    else {
        $m = Invoke-RestMethod -UseBasicParsing "${redistBase}redistrib_$CublasVersion.json"
        $e = $m.libcublas.'windows-arm64'
        if ($e -eq $null) { throw "the NVIDIA manifest has no libcublas windows-arm64 entry" }
        Say-Do ("manifest redistrib_{0}.json: libcublas {1}, sha256 {2}" -f $CublasVersion, $m.libcublas.version, $e.sha256)
        $zip = Join-Path $dlDir (Split-Path -Leaf $e.relative_path)
        $okZip = $false
        if (Test-Path -LiteralPath $zip) {
            if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ieq $e.sha256) { $okZip = $true; Say-Ok "archive already downloaded and verified" }
            else { Remove-Item -LiteralPath $zip -Force }
        }
        if (-not $okZip) {
            Say-Do ("downloading {0:N0} MB (resumes if cut off)" -f ([int64]$e.size / 1MB))
            Get-Download ($redistBase + $e.relative_path) $zip ([int64]$e.size)
            $h = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
            if ($h -ine $e.sha256) { Remove-Item -LiteralPath $zip -Force; throw "SHA-256 of the cuBLAS archive does not match NVIDIA's manifest ($h). The file was deleted; run the installer again." }
            Say-Ok "SHA-256 matches NVIDIA's manifest"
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
        Remove-Item -LiteralPath $zip -Force      # inside .emerald\downloads; the DLLs are all we keep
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
if ($venvOk) { Say-Ok "already done: .venv matches uv.lock and has huggingface_hub" }
elseif ($DryRun) { Say-Dry "run '$uv sync --locked' in $root, then add huggingface_hub to .venv" }
else {
    Say-Do "building .venv from uv.lock (uv may fetch Python 3.12 or newer first)"
    Push-Location $root
    try {
        & $uv sync --locked
        if ($LASTEXITCODE -ne 0) { throw "uv sync --locked failed (exit $LASTEXITCODE). Check your internet connection and run the installer again." }
        Say-Do "adding huggingface_hub (for the model download)"
        & $uv pip install --python $venvPy huggingface_hub
        if ($LASTEXITCODE -ne 0) { throw "installing huggingface_hub failed (exit $LASTEXITCODE)." }
    } finally { Pop-Location }
    New-Item -ItemType Directory -Force $script:StateDir | Out-Null
    [IO.File]::WriteAllText($stampFile, $stamp)
    Say-Ok "Python environment ready"
}

# ---------------------------------------------------------------- 4. model pack
Write-Host ""
Write-Host "Step 4: model pack ($($script:ModelName), 34.4 GB)" -ForegroundColor Cyan
function Test-ModelHash {
    Say-Do "hashing the 34 GB pack: this takes a few minutes, please wait"
    $h = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash.ToLower()
    if ($script:ModelHashes -contains $h) { Say-Ok "SHA-256 matches a listed value ($h)"; return $true }
    Say-Fail "SHA-256 is $h, which is not one of the two values in the README. The file is damaged or a different pack."
    return $false
}
if ($SkipModel) { Say-Ok "skipped (-SkipModel). Run the installer again without it to add the pack." }
elseif ($modelPresent) {
    if ($Verify) { if (-not (Test-ModelHash)) { exit 1 } } else { Say-Ok "already done: the pack is in models\ with the right size (add -Verify to hash it)" }
}
elseif ($Source) {
    $sameVol = ([IO.Path]::GetPathRoot([IO.Path]::GetFullPath($srcFile)) -ieq [IO.Path]::GetPathRoot($root))
    $how = "copy"; if ($Link -and $sameVol) { $how = "hard-link" }
    if ($Link -and -not $sameVol) { Say-Warn "-Link needs the same drive; copying instead." }
    if ($DryRun) { Say-Dry "$how $srcFile into models\ (after checking its size is $($script:ModelSize))" }
    else {
        if ((Get-Item -LiteralPath $srcFile).Length -ne $script:ModelSize) { Say-Fail "$srcFile is not $($script:ModelSize) bytes, so it is not the right pack."; exit 1 }
        New-Item -ItemType Directory -Force $modelsDir | Out-Null
        if (Test-Path -LiteralPath $modelPath) {   # a file of another size under the pack's name: kept under a new name, never deleted
            $aside = "$modelPath.other-" + (Get-Date -Format "yyyyMMdd-HHmmss")
            Rename-Item -LiteralPath $modelPath -NewName ([IO.Path]::GetFileName($aside))
            Say-Warn "models\ already held a file of another size under the pack's name; it is now $([IO.Path]::GetFileName($aside))"
        }
        if ($how -eq "hard-link") {
            try { New-Item -ItemType HardLink -Path $modelPath -Target $srcFile | Out-Null; Say-Ok "hard-linked $srcFile (no extra disk space)" }
            catch { Say-Warn "hard link failed ($($_.Exception.Message)); copying"; $how = "copy" }
        }
        if ($how -eq "copy") { Say-Do "copying 34 GB, takes a few minutes"; Copy-Item -LiteralPath $srcFile -Destination $modelPath; Say-Ok "copied" }
        if ((Get-Item -LiteralPath $modelPath).Length -ne $script:ModelSize) { Say-Fail "size is wrong after the transfer"; exit 1 }
        if ($Verify) { if (-not (Test-ModelHash)) { exit 1 } }
    }
}
else {
    if ($DryRun) { Say-Dry "download $($script:ModelName) from huggingface.co/$($script:ModelRepo) at revision $($script:ModelRevision) into models\ (resumable), then check size and SHA-256" }
    else {
        Say-Do "downloading 34.4 GB from Hugging Face (you can stop with Ctrl+C and run this again: it resumes)"
        New-Item -ItemType Directory -Force $modelsDir | Out-Null
        if (Test-Path -LiteralPath $modelPath) {   # a file of another size under the pack's name: kept under a new name, never deleted
            $aside = [IO.Path]::GetFileName($modelPath) + ".other-" + (Get-Date -Format "yyyyMMdd-HHmmss")
            Rename-Item -LiteralPath $modelPath -NewName $aside
            Say-Warn "models\ already held a file of another size under the pack's name; it is now $aside"
        }
        # Plain HTTP with Range resume (writes models\<pack>.part, keeps it after a cut-off). If that fails, the Hugging Face
        # library (huggingface_hub in .venv) is the fallback.
        $viaHttp = $true
        try { Get-Download $modelUrl $modelPath $script:ModelSize }
        catch {
            $viaHttp = $false
            Say-Warn "direct download failed ($($_.Exception.Message)); trying the Hugging Face library"
            & $venvPy -I (Join-Path $PSScriptRoot "hf-fetch.py") $script:ModelRepo $script:ModelName $script:ModelRevision $modelsDir
            if ($LASTEXITCODE -ne 0) { Say-Fail "the download did not finish. Check your internet connection and run the installer again; it continues where it stopped."; exit 1 }
        }
        if ((Get-Item -LiteralPath $modelPath).Length -ne $script:ModelSize) { Say-Fail "the downloaded file has the wrong size"; exit 1 }
        if (-not (Test-ModelHash)) { exit 1 }
    }
}

# ---------------------------------------------------------------- 5. doctor + config check
Write-Host ""
Write-Host "Step 5: checking the install" -ForegroundColor Cyan
if ($DryRun) { Say-Dry "run bin\basalt.exe doctor and bin\basalt.exe config check basalt_config.json" }
else {
    Push-Location $root
    try {
        # cmd /c merges stderr into stdout so the output is shown here, in order, whatever stream basalt writes to.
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
    elseif ($SkipModel) { Say-Warn "config check failed (exit $cfgExit), expected while the model pack is left out" }
    else { Say-Warn "config check failed (exit $cfgExit); read its output above" }
}

# ---------------------------------------------------------------- 6. shortcuts
Write-Host ""
Write-Host "Step 6: Start Menu shortcuts" -ForegroundColor Cyan
$programs = [Environment]::GetFolderPath("Programs")
$menuDir = Join-Path $programs $StartMenuName
$ps = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$icon = $exe
$defs = @(
    @{ Name = "Start Emerald";     Script = "start-emerald.ps1"; Extra = "" },
    @{ Name = "Stop Emerald";      Script = "stop-emerald.ps1";  Extra = " -Pause" },
    @{ Name = "Uninstall Emerald"; Script = "uninstall.ps1";     Extra = " -StartMenuName `"$StartMenuName`"" }
)
function Set-Lnk([string]$Path, $Def) {
    $args2 = "-NoProfile -ExecutionPolicy Bypass -File `"{0}`"{1}" -f (Join-Path $PSScriptRoot $Def.Script), $Def.Extra
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($Path)
    $l.TargetPath = $ps; $l.Arguments = $args2; $l.WorkingDirectory = $root; $l.IconLocation = "$icon,0"
    $l.Description = $Def.Name
    $l.Save()
}
function Test-Lnk([string]$Path, $Def) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($Path)
    return ($l.Arguments -like ("*" + (Join-Path $PSScriptRoot $Def.Script) + "*") -and $l.WorkingDirectory -ieq $root)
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
    $state = @{ startMenuName = $StartMenuName; autostart = [bool]$Autostart; installedAt = (Get-Date).ToString("s") }
    if ((-not $Autostart) -and (Test-Path -LiteralPath $script:StateFile)) {
        $old = Get-StateInfo; if ($old -ne $null -and $old.autostart) { $state.autostart = $true }
    }
    [IO.File]::WriteAllText($script:StateFile, ($state | ConvertTo-Json))
}

Write-Host ""
if ($DryRun) { Write-Host "Dry run finished. Nothing was changed." -ForegroundColor Cyan }
else {
    Write-Host "Emerald is installed." -ForegroundColor Green
    Write-Host "Open the Start Menu, find '$StartMenuName', and click 'Start Emerald'."
    Write-Host "Then open http://127.0.0.1:8080/ in your browser."
}
exit 0
