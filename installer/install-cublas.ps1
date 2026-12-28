# install-cublas.ps1 - step 2 of install.ps1: NVIDIA's cuBLAS, without which the engine does not compute. Dot-sourced after
# install-lib.ps1; ASCII only, Windows PowerShell 5.1. Emerald does not ship the two DLLs; they are fetched into bin\.
#
# NVIDIA publishes the same two files in two places. Its package on PyPI (a wheel, which is a zip) comes first, because NVIDIA's
# own server is not always quick: on 24 December 2026 it cut the connection 26 times and took four minutes, a day later 5 s.
# That server is the second way, and the only one for another version (-CublasVersion). The package, the archive and the DLLs
# have a pinned SHA-256 each, so both ways have to give the same files. install.ps1 -CheckModelOnHub says whether the package is
# still there.
$script:CublasWheel = @{
    Version = "13.4.2"      # the CUDA release it belongs to, cuBLAS 13.8.0.4
    Url     = "https://files.pythonhosted.org/packages/96/38/723c97681824250b261c91761de3f1a1899111a9b1dda65eec5b2daa1d58/nvidia_cublas-13.8.0.4-py3-none-win_arm64.whl"
    Size    = [int64]153856980
    Sha     = "a2ffda7a27d8315e6b75c1ced526d5a68c7a2a50adfe866235401c9592d3c9e4"      # https://pypi.org/pypi/nvidia-cublas/13.8.0.4/json says the same
}
$script:CublasDlls = [ordered]@{      # as they are in both archives of that release
    "cublas64_13.dll"   = "65bd0e1934afa5e462401e8a65b731548fc831f0ddb1580e369a57403a4a79e3"
    "cublasLt64_13.dll" = "7d1d73d3e0f1b458b7ba78bad8a07d189e90fbfe20db16adf8a78b644c9971e4"
}
$script:CublasBase = "https://developer.download.nvidia.com/compute/cuda/redist/"
$script:CublasZipSha = @{ "13.4.2" = "ec79698528f64361a370d1b0254a927e369b57525831fadcb2cdb7732d8ab621" }      # libcublas 13.8.0.4 windows-arm64, checked alongside NVIDIA's list

# One of the two archives in .emerald\downloads, with the right SHA-256. Returns its path; throws when it does not come.
function Get-CublasArchive([string]$Url, [int64]$Size, [string]$Sha, [int]$Tries = 8) {
    $zip = Join-Path $dlDir (Split-Path -Leaf $Url)
    if (Test-Path -LiteralPath $zip) {
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ieq $Sha) { Say-Ok "archive already downloaded and verified"; return $zip }
        Remove-Item -LiteralPath $zip -Force
    }
    Say-Do ("downloading {0:N0} MB from {1} (resumes if cut off)" -f ($Size / 1MB), ([Uri]$Url).Host)
    Get-Download $Url $zip $Size -Tries $Tries
    $h = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    if ($h -ine $Sha) { Remove-Item -LiteralPath $zip -Force; throw "SHA-256 of the cuBLAS archive does not match the expected value ($h). The file was deleted" }
    Say-Ok "the archive has the expected SHA-256"
    return $zip
}
# From NVIDIA's own server, whose list of the release names the archive and its SHA-256.
function Get-CublasFromNvidia {
    $m = Get-WebJson "$($script:CublasBase)redistrib_$CublasVersion.json" (Join-Path $dlDir "redistrib.json")
    $e = $m.libcublas.'windows-arm64'
    if ($e -eq $null) { throw "NVIDIA's list of CUDA $CublasVersion has no libcublas for windows-arm64" }
    $pin = $script:CublasZipSha[$CublasVersion]
    if ($pin -and $e.sha256 -ine $pin) { throw "NVIDIA's list gives SHA-256 $($e.sha256) for the cuBLAS archive of CUDA $CublasVersion, not the pinned $pin" }
    Say-Do ("redistrib_{0}.json: libcublas {1}, sha256 {2}" -f $CublasVersion, $m.libcublas.version, $e.sha256)
    return (Get-CublasArchive ($script:CublasBase + $e.relative_path) ([int64]$e.size) $e.sha256)
}
# The missing DLLs out of the archive. They get their place in bin\ only when all of them are whole and right.
function Expand-Cublas([string]$Zip, [string[]]$Names) {
    $new = Join-Path $dlDir "cublas-new"
    if (Test-Path -LiteralPath $new) { Remove-Item -LiteralPath $new -Recurse -Force }
    [void][IO.Directory]::CreateDirectory($new)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $za = [IO.Compression.ZipFile]::OpenRead($Zip)
    try {
        foreach ($d in $Names) {
            $ent = $za.Entries | Where-Object { $_.Name -ieq $d -and $_.FullName -match 'arm64' } | Select-Object -First 1
            if ($ent -eq $null) { $ent = $za.Entries | Where-Object { $_.Name -ieq $d } | Select-Object -First 1 }
            if ($ent -eq $null) { throw "$d is not in the archive" }
            $f = Join-Path $new $d
            [IO.Compression.ZipFileExtensions]::ExtractToFile($ent, $f, $true)
            if ($CublasVersion -ne $script:CublasWheel.Version) { continue }
            $h = (Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash
            if ($h -ine $script:CublasDlls[$d]) { throw "$d in the archive has SHA-256 $h, not the pinned one. It was not used" }
        }
    } finally { $za.Dispose() }
    foreach ($d in $Names) {
        $f = Join-Path $new $d; $mb = (Get-Item -LiteralPath $f).Length / 1MB
        Move-Item -LiteralPath $f -Destination (Join-Path $bin $d) -Force
        Say-Ok ("extracted {0} ({1:N0} MB)" -f $d, $mb)
    }
}

# Whether a DLL ends before its own header says it does: what a run of 1.3.0 or older leaves that was cut off while unpacking.
# Not compared with the pinned release: a whole one of another version may have been put there on purpose (-CublasVersion).
function Test-CutDll([string]$Path) {
    try {
        $f = [IO.File]::Open($Path, "Open", "Read", "ReadWrite, Delete")
        try {
            $b = New-Object byte[] 4096; $n = $f.Read($b, 0, 4096)
            if ($n -lt 4096 -or $b[0] -ne 0x4D -or $b[1] -ne 0x5A) { return $false }      # no program file at all: not from a cut
            $pe = [BitConverter]::ToInt32($b, 60); $opt = $pe + 24; $at = $opt + [BitConverter]::ToUInt16($b, $pe + 20)
            $end = [int64][BitConverter]::ToUInt32($b, $opt + 144) + [BitConverter]::ToUInt32($b, $opt + 148)      # the signature, which comes last
            for ($i = 0; $i -lt [BitConverter]::ToUInt16($b, $pe + 6); $i++) { $end = [Math]::Max($end, [int64][BitConverter]::ToUInt32($b, $at + 40 * $i + 20) + [BitConverter]::ToUInt32($b, $at + 40 * $i + 16)) }
            return ($f.Length -lt $end)
        } finally { $f.Close() }
    } catch { return $false }
}

function Install-Cublas {
    Write-Host ""
    Write-Host "Step 2: NVIDIA cuBLAS libraries" -ForegroundColor Cyan
    $dlls = @($script:CublasDlls.Keys); $wheel = $script:CublasWheel; $pypi = $CublasVersion -eq $wheel.Version
    $missing = @($dlls | Where-Object { $p = Join-Path $bin $_; -not (Test-Path -LiteralPath $p) -or (Get-Item -LiteralPath $p).Length -lt 1MB -or (Test-CutDll $p) })
    if ($missing.Count -eq 0) { Say-Ok "already done: both DLLs are in bin\"; return }
    Say-Do ("missing or cut off: " + ($missing -join ", "))
    if ($DryRun) {
        $from = if ($pypi) { "download NVIDIA's package $(Split-Path -Leaf $wheel.Url) from PyPI ($([Math]::Round($wheel.Size / 1MB)) MB; when that fails, the archive on NVIDIA's own server)" } else { "read $($script:CublasBase)redistrib_$CublasVersion.json, download the libcublas windows-arm64 archive (~150 MB)" }
        Say-Dry "$from, verify SHA-256, copy $($dlls -join ' and ') into bin\"
        return
    }
    try {
        $zip = ""
        if ($pypi) {
            try { $zip = Get-CublasArchive $wheel.Url $wheel.Size $wheel.Sha 3 }
            catch {
                if ($script:ProxyRefused) { throw }      # asking again would sign in again, and too many wrong passwords lock an account
                $why = if ($script:PageAnswered) { "something else answered instead" } else { ($_.Exception.Message -split "`r?`n")[0].TrimEnd('.') }
                $script:CertRefused = $false; $script:PageAnswered = $false      # NVIDIA's server may do, and a later step reads them as its own
                Say-Warn "NVIDIA's package on PyPI did not come: $why. Trying NVIDIA's own server, which can take some minutes."
            }
        }
        if (-not $zip) { $zip = Get-CublasFromNvidia }
        Expand-Cublas $zip $missing
    } catch {
        $why = $_.Exception.Message
        Stop-Install $(if ($why -match "the installer again") { $why } else { "$($why.TrimEnd('.')). Run the installer again." })
    }
    # both archives, whole or begun, from this run or an older one
    Get-ChildItem -LiteralPath $dlDir -Force | Where-Object { $_.Name -match '^(nvidia_cublas-|libcublas|cublas-new$)' } | ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }
}
