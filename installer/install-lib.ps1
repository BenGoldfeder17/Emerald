# install-lib.ps1 - functions of install.ps1 (dot-sourced by it, after common.ps1; ASCII only, Windows PowerShell 5.1).
# They read install.ps1's variables: $root, $modelsDir, $ps, $served (the models of the new config), $generated (the config
# the installer wrote last), $deskDiveItem, $q4 and $q4Path (the standard Qwen4 and its place in models\), $Source.
. (Join-Path $PSScriptRoot "proxy.ps1")      # how the downloads get through a proxy
. (Join-Path $PSScriptRoot "video.ps1")      # FFmpeg's libraries for video input

# -CheckModelOnHub: whether what the installer downloads is still there with the expected size. Returns the exit code.
function Test-Hub {
    $want = @($script:ModelCatalog | Where-Object { $_.Kind -eq "pack" } | ForEach-Object { @{ Name = $_.Key; Url = "https://huggingface.co/$($_.Repo)/resolve/$($_.Revision)/$($_.FileName)"; Size = $_.Size } })
    foreach ($m in $script:ModelCatalog) { if ($m.Helper -ne $null) { foreach ($f in $m.Helper.Files) { $want += @{ Name = "$($m.Key), helper model"; Url = "$($script:HubUrl)/$($m.Helper.Repo)/resolve/$($m.Helper.Revision)/$($f.Name)"; Size = $f.Size } } } }
    $want += @{ Name = "FFmpeg (-WithVideo)"; Url = $script:FFmpeg.Url; Size = $script:FFmpeg.Size }
    $want += @{ Name = "cuBLAS, NVIDIA's package on PyPI"; Url = $script:CublasWheel.Url; Size = $script:CublasWheel.Size }
    $bad = 0
    foreach ($w in $want) {
        Say-Do "checking $($w.Url)"
        try {
            $req = [Net.HttpWebRequest]::Create($w.Url)
            $req.Method = "HEAD"; $req.UserAgent = "emerald-installer"; $req.AllowAutoRedirect = $true; if ((Get-ProxyRoute) -ne $null) { $req.Proxy = $script:ProxyRoute }
            $resp = $req.GetResponse(); $len = $resp.ContentLength; $resp.Close()
        } catch { Say-Fail "$($w.Name): $($_.Exception.Message)"; $bad++; continue }
        if ($len -eq $w.Size) { Say-Ok ("{0}: {1} bytes matches" -f $w.Name, $len) }
        else { Say-Fail ("{0}: expected {1}, the server reported {2}" -f $w.Name, $w.Size, $len); $bad++ }
    }
    return [int]($bad -gt 0)
}

# ---------------------------------------------------------------- models and their entries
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

function Get-Served($Model) { foreach ($s in $served) { if ($s.Model -eq $Model) { return $s } }; return $null }
function Get-ServedName($Item) {     # what clients call it
    if ($Item.Now -ne $null -and $Item.Now["alias"]) { return [string]$Item.Now["alias"] }
    if ($Item.Model -ne $null) { return $Item.Model.Alias }
    return ($Item.Path -split '[\\/]')[-1]
}
# Those of $adapters whose model is served, by the name they give it; the others go with it.
function Select-Adapters {
    foreach ($a in $adapters) {
        if (@($served | Where-Object { (Get-ServedName $_) -ceq [string]$a.Now["base"] }).Count -gt 0) { $a.Now; continue }
        if ($a.Later -or $served.Count -eq 0) { continue }
        Say-Warn "'$($a.Now['alias'])' is an adapter on $($a.Now['base']), which is not served here, so its entry $(if ($tookOld) { "does not come along. It does when you bring that model from $oldFolder" } else { "is taken out" })."
    }
}
# A model named on the command line or typed: catalog key, number, name or file, or the name a config entry has.
function Find-Served([string]$Token) {
    foreach ($s in $served) { if ((Get-ServedName $s) -ieq $Token.Trim()) { return $s } }
    $m = Get-ModelEntry $Token
    if ($m -ne $null) { return (Get-Served $m) }
    return $null
}

# ---------------------------------------------------------------- packs
$script:ownSource = $false      # nobody typed $Source in this run: install-old.ps1 found it, or install-resume.ps1 brought it back
# The file of this model in -Source, or $null. A damaged one is left out, and is then in $sourceBad: in a folder that nobody typed, in
# an old Emerald's, and anywhere once it was refused. Else it would be refused at every run, and the model could not be installed.
function Find-SourcePack($Model) {
    $script:sourceBad = ""; $script:sourceRefused = $false
    if (-not $Source) { return $null }
    if ($script:sourceIndex -eq $null) {
        if (Test-Path -LiteralPath $Source -PathType Leaf) { $script:sourceIndex = @(Get-Item -LiteralPath $Source) }
        else {     # five levels down; the file nearest to the top wins. -Recurse does not enter a link, and models\ of an Emerald can be one.
            $at = @($Source); $inner = Get-Item -LiteralPath (Join-Path $Source "models") -Force -ErrorAction SilentlyContinue
            if ($inner -ne $null -and ($inner.Attributes -band [IO.FileAttributes]::ReparsePoint)) { $at += $inner.FullName }
            $script:sourceIndex = @(Get-ChildItem -LiteralPath $at -Filter "*.basalt" -File -Recurse -Depth 5 -ErrorAction SilentlyContinue |
                Sort-Object { ($_.FullName -split '\\').Count }, FullName)
        }
    }
    $dest = Join-Path $modelsDir $Model.FileName
    foreach ($f in $script:sourceIndex) {
        if ($f.Name -ine $Model.FileName -or $f.FullName -ieq $dest) { continue }
        $refused = Test-RefusedPack $f.FullName
        if (-not $refused -and ((Test-PackSize $f.FullName $Model) -or -not ($script:ownSource -or ($oldFolder -and -not $oldByMenu)))) { return $f.FullName }
        $script:sourceBad = $f.FullName; $script:sourceRefused = $refused
    }
    return $null
}
# Step 1's words for a model that is not taken from -Source.
function Get-NoSourceText($Model) {
    if ($script:sourceBad) {
        $again = if ($script:sourceRefused) { " If you have put a good file in its place since, stop here and have it looked at again: $(Get-InstallCommand "-Verify")" }
        return "$($script:sourceBad) is damaged or another version of this model. It stays as it is, and the model is downloaded.$again"
    }
    return "$($Model.FileName) is not in $(if ($script:ownSource) { $Source } else { "-Source '$Source'" }); it will be downloaded."
}
# A pack whose SHA-256 was wrong is noted under its whole path beside the verified ones. A file that is another one by now is not it;
# a good copy over it can have the same size and time, so -Verify, which hashes the packs again, looks at this one too.
function Test-RefusedPack([string]$File) {
    if ($Verify) { return $false }
    $rec = (Get-VerifiedStore)[$File]
    if ($rec -eq $null -or [string]$rec.check -ne "refused") { return $false }
    $it = Get-Item -LiteralPath $File
    return ([int64]$rec.size -eq [int64]$it.Length -and [string]$rec.mtimeUtc -eq $it.LastWriteTimeUtc.ToString("o"))
}
function Stop-RefusedPack([string]$File) {
    $it = Get-Item -LiteralPath $File; $store = Get-VerifiedStore
    $store[$it.FullName] = [ordered]@{ size = [int64]$it.Length; mtimeUtc = $it.LastWriteTimeUtc.ToString("o"); sha256 = ""; check = "refused" }
    Write-VerifiedStore $store
    Stop-Install "$File cannot be used. Run the installer again: it leaves this file out and downloads the model."
}

# A file that Windows cannot open or read now is not a damaged one: damaged is only what was read and is wrong. It stays as it is,
# nothing is noted about it and nothing else is downloaded for it; the run stops with this sentence. $Model: the catalog entry whose
# pack it is, for the way on when the drive itself cannot read it.
function Get-ReadFault([string]$File, $Model, [Exception]$Thrown) {
    $e = $Thrown.GetBaseException(); $code = if (($e.HResult -band 0x7FFF0000) -eq 0x00070000) { $e.HResult -band 0xFFFF } else { 0 }      # a Win32 error
    if ($code -in 32, 33) { return "$File is in use by another program, so it could not be read. It stays as it is. Close that program and run the installer again." }
    if ($code -eq 5) { return "Windows refuses access to $File, so it could not be read. It stays as it is. Look at its rights (right-click the file, Properties, Security), or close the program that uses it, and run the installer again." }
    $away = "Rename or delete that file and run the installer again: it then downloads $(if ($Model -ne $null) { "the model" } else { "the file" })."
    if ($Model -ne $null -and -not $picks.Contains($Model)) {      # nobody picked it in this run, so the next one would not either
        $away = "Rename or delete that file. This then downloads the model: $(Get-InstallCommand "-Models $((@($picks) + $Model | ForEach-Object { $_.Key }) -join ',')")"
    }
    if ($code -in 23, 27, 30, 483, 1117, 1392, 1393) { return "The drive could not read $File ($($e.Message.Trim().TrimEnd('.'))). $away" }
    return "$File could not be read ($($e.Message.Trim().TrimEnd('.'))). It stays as it is. Run the installer again. If this comes back: $away"
}
function Stop-Unreadable([string]$File, $Model, [Exception]$Thrown) { Stop-Install (Get-ReadFault $File $Model $Thrown) }
function Test-PackHeader([string]$File, $Model) { try { return (Test-BasaltMagic $File) } catch { Stop-Unreadable $File $Model $_.Exception } }
# The .part of a conversion that an earlier run finished.
function Test-Converted([string]$Part, $Model) { return ((Test-PackSize $Part $Model) -and (Test-PackHeader $Part $Model)) }
function Read-PackHash([string]$File, $Model) {
    $gb = (Get-Item -LiteralPath $File).Length / 1GB
    $low = [Math]::Max(1, [Math]::Round($gb / 40))
    Say-Do ("hashing {0} ({1}) to compare it with its pinned SHA-256: once, about {2} to {3} minutes" -f $Model.FileName, (Format-GB ($gb * 1GB)), $low, ($low * 3))
    try { return (Get-LargeFileSha256 $File) } catch { Stop-Unreadable $File $Model $_.Exception }
}
function Copy-Pack([string]$From, [string]$To, $Model) {
    Start-Awake
    try { Copy-Item -LiteralPath $From -Destination $To -Force -ErrorAction Stop }
    catch {
        $why = $_.Exception
        [void](Test-PackHeader $From $Model)      # stops when it is the file the copy is made from
        $base = $why.GetBaseException()
        $said = $base.Message.Trim().TrimEnd('.')
        $code = if (($base.HResult -band 0x7FFF0000) -eq 0x00070000) { $base.HResult -band 0xFFFF } else { 0 }
        if ($code -in 39, 112) {
            Stop-Install "Copying $From to $To did not work: there is no room left on $(Get-DriveName (Get-RealFolder $To)) ($said). Free some space there and run the installer again."
        }
        if ($code -in 23, 1117) {      # either drive can say this, so the source is read once
            Say-Do "copying stopped ($said); looking whether $From can be read, 1 to 3 minutes"
            try { [void](Get-LargeFileSha256 $From) } catch { Stop-Unreadable $From $Model $_.Exception }
            Stop-Install "Writing to $To did not work ($said). $From can be read and stays as it is, so the drive that it was copied to may be going bad. Check that drive, then run the installer again."
        }
        Stop-Install "Copying $From to $To did not work: $said. The file stays as it is. Run the installer again."
    }
}

# A pack counts as installed only after this. $Path is the file to look at, $Dest its place in models\; a file that has
# another name so far gets its own here, after its hash was right. $OnBad says what becomes of a wrong one: "delete" (this
# run fetched it), "unlink" (this run linked it; the source stays) or "aside" (it was there: renamed to .bad-<time>).
# When $VerifiedSha256 is given (computed in flight by Get-Download, cascade3-fetch --sha256, or delta apply), skip the
# redundant full-file re-read while still verifying magic, exact byte size, and catalog hash membership.
function Confirm-Pack([string]$Path, [string]$Dest, $Model, [string]$OnBad, [string]$VerifiedSha256 = "") {
    $why = ""; $h = ""
    if (-not (Test-PackHeader $Path $Model)) { $why = "is not a .basalt pack (wrong header)" }
    elseif (-not (Test-PackSize $Path $Model)) { $why = "has $((Get-Item -LiteralPath $Path).Length) bytes instead of $($Model.Size)$(if ($Model.Helper -ne $null) { " ($($Model.Helper.Packs[0].Size) with its helper model)" })" }
    elseif ($Model.Hashes.Count -gt 0) {
        if ($VerifiedSha256) {
            $h = $VerifiedSha256.ToLowerInvariant()
        } else { $h = Read-PackHash $Path $Model }
        if ((Get-PackHashes $Model) -notcontains $h) { $why = "has SHA-256 $h, which is not the pinned one" }
    }
    if ($why) {
        $bad = (Split-Path -Leaf $Dest) + ".bad-" + (Get-Date -Format "yyyyMMdd-HHmmss")
        try { if ($OnBad -eq "aside") { Rename-Item -LiteralPath $Path -NewName $bad -ErrorAction Stop } else { Remove-Item -LiteralPath $Path -Force -ErrorAction Stop } }
        catch { Stop-Install "$($Model.FileName) $why. $Path could not be $(if ($OnBad -eq "aside") { "moved aside" } else { "deleted" }) ($($_.Exception.GetBaseException().Message.Trim().TrimEnd('.'))). Close the program that uses it and run the installer again." }
        if ($OnBad -eq "aside") {
            Save-AsideNote $Model      # install-resume.ps1: the next run downloads it
            $then = "Moved aside as $bad (delete it when you want); run the installer again to download the right one."
        } else {
            $then = if ($OnBad -eq "unlink") { "The link was removed; the file it came from was not touched." } else { "It was deleted; run the installer again." }
        }
        Say-Fail "$($Model.FileName) $why. $then"
        return $false
    }
    if ($Path -ine $Dest) { try { Move-Item -LiteralPath $Path -Destination $Dest -ErrorAction Stop } catch { Stop-Unreadable $Path $Model $_.Exception } }
    if ($Model.Hashes.Count -gt 0) {
        Save-VerifiedStamp $Dest $h
        Say-Ok "verified: the SHA-256 is the pinned one ($h)"
    } else {
        Save-VerifiedStamp $Dest "" "header"
        Say-Ok "header and size look right; there is no pinned hash for $($Model.FileName) yet, so its content was not checked"
    }
    return $true
}
# A file of a Hugging Face repository through huggingface_hub, the second way in when the plain download brings nothing. $Part is
# where it goes. Returns the exit code of hf-fetch.py.
function Save-FromHub([string]$Repo, [string]$File, [string]$Revision, [string]$Part) {
    $hfDir = Join-Path $modelsDir ".hf-download"
    [void][IO.Directory]::CreateDirectory($hfDir)
    Invoke-ThroughProxy { & $venvPy -I (Join-Path $PSScriptRoot "hf-fetch.py") $Repo $File $Revision $hfDir | Out-Host }
    $rc = $LASTEXITCODE
    if ($rc -eq 0) { Move-Item -LiteralPath (Join-Path $hfDir $File) -Destination $Part -Force }
    Assert-Inside $hfDir $modelsDir
    Remove-Item -LiteralPath $hfDir -Recurse -Force -ErrorAction SilentlyContinue
    return $rc
}
# Runs apply_basalt_delta.py using Python's faster _sha2.sha256 and captures any full-pack output SHA-256 it computes so
# Confirm-Pack does not re-read 34 GB from disk. Returns the script's exit code.
function Invoke-DeltaApply([string]$VenvPy, [string]$DeltaPy, [string]$SrcPath, [string]$PatchPath, [string]$DstPath, [int64]$WantSize, [hashtable]$HashOut) {
    $hf = $DstPath + ".sha256"
    if (Test-Path -LiteralPath $hf) { Remove-Item -LiteralPath $hf -Force }
    $boot = @"
import sys, runpy, hashlib
sys.stdout.reconfigure(errors='backslashreplace')      # it prints the pack's path, whose letters the console's code page may lack
try:
    import _sha2
    _base = _sha2.sha256
except ImportError:
    _base = hashlib.sha256
_want = int(sys.argv[1]); _out = sys.argv[2]
class _Track:
    def __init__(self, data=b''): self._h = _base(data); self._n = len(data)
    def update(self, b): self._n += len(b); self._h.update(b)
    def digest(self): return self._h.digest()
    def hexdigest(self):
        d = self._h.hexdigest()
        if self._n == _want:
            with open(_out, 'w', encoding='ascii') as f: f.write(d)
        return d
    def copy(self):
        c = _Track.__new__(_Track); c._h = self._h.copy(); c._n = self._n; return c
    @property
    def digest_size(self): return self._h.digest_size
    @property
    def block_size(self): return self._h.block_size
    @property
    def name(self): return self._h.name
hashlib.sha256 = _Track
sys.argv = sys.argv[3:]
runpy.run_path(sys.argv[0], run_name='__main__')
"@
    & $VenvPy -I -c $boot ([string]$WantSize) $hf $DeltaPy --src $SrcPath --patch $PatchPath --dst $DstPath --skip-src-hash | Out-Host
    $rc = $LASTEXITCODE
    if (Test-Path -LiteralPath $hf) {
        if ($rc -eq 0 -and $HashOut -ne $null) { $HashOut["sha256"] = ([IO.File]::ReadAllText($hf)).Trim().ToLowerInvariant() }
        Remove-Item -LiteralPath $hf -Force -ErrorAction SilentlyContinue
    }
    return $rc
}
# Runs a native executable directly (no cmd.exe /c, so non-code-page Unicode paths and %VAR% stay intact) and returns its exit
# code; 1 when Windows does not start it.
function Invoke-NativeCheck([string]$ExePath, [string[]]$ArgList, [switch]$ReportEmpty) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $lines = @(); $rc = 1
    try { $lines = @(& $ExePath @ArgList 2>&1 | ForEach-Object { "$_" }); $rc = $LASTEXITCODE }
    catch { $lines = @($_.Exception.Message) }
    finally { $ErrorActionPreference = $old }
    $script:nativeLines = $lines
    foreach ($l in $lines) { Write-Host "  $l" }
    if ($ReportEmpty -and $lines.Count -eq 0) { Write-Host "  (no output: the config has no problems)" }
    return $rc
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
    [void](Test-PackHeader $q4Path $q4)      # in use, for one: it is not a reason to download the whole pack
    if ((Get-PackState $q4Path $q4) -eq "verified") { $h = [string](Get-VerifiedStore)[$q4.FileName].sha256 }
    else {
        Say-Do "hashing $($q4.FileName) (a few minutes) to see whether the 4.2 GB delta applies to it"
        try { $h = Get-LargeFileSha256 $q4Path } catch { Stop-Unreadable $q4Path $q4 $_.Exception }
        if ($q4.Hashes -contains $h) { Save-VerifiedStamp $q4Path $h }
    }
    if ($h -ieq $Model.DeltaBaseHash) { return $true }
    Say-Warn "the installed Qwen4 is not the revision the 4.2 GB delta was made from, so the whole pack is downloaded"
    return $false
}

# The uv on PATH when it serves as well as the pinned one, else $null: the pinned version or a newer one, built for Arm.
# An older uv for Arm (0.8.0) or an x64 one builds an x64 Python environment. Only the version line of `uv --version` is
# asked for, which also works through a shim; uv names the processor it was built for there. A newer one sets $script:UvHint,
# for a failure.
function Find-PathUv([string]$Pinned) {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd -eq $null) { return $null }
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $said = ""
    try { $said = "$(& $cmd.Source --version 2>$null)" } catch { } finally { $ErrorActionPreference = $old }
    if ($said -notmatch '^uv (\d+\.\d+\.\d+)') { Say-Warn "the uv on PATH ($($cmd.Source)) did not say its version; it is not used"; return $null }
    $v = [version]$Matches[1]
    if ($v -lt [version]$Pinned) { Say-Warn "the uv on PATH ($($cmd.Source)) is not used: $v is older than the tested $Pinned"; return $null }
    if ($said -notmatch 'aarch64-pc-windows') { Say-Warn "the uv on PATH ($($cmd.Source)) is not used: $v is not a build for Arm"; return $null }
    Say-Ok "using uv from PATH: $($cmd.Source)"
    if ($v -gt [version]$Pinned) {
        Say "note" "uv $v is newer than the tested $Pinned. If building the Python environment fails, use the installer's own: $(Get-InstallCommand "-ForceDownloadUv")"
        $script:UvHint = " The uv on PATH is newer than the tested one. To use the installer's own: $(Get-InstallCommand "-ForceDownloadUv")"
    }
    return $cmd.Source
}
# The Python that uv is asked for: the version Emerald is tested with, for Arm. Without the request uv takes the first one that fits
# pyproject.toml, on a computer whose only Python is for x64 that one, and it leaves an environment for x64 as it is. uv downloads
# this Python (about 20 MB) when the computer has none.
$script:UvPython = "cpython-3.13-windows-aarch64"
$script:OtherPythons = "cpython-3.14-windows-aarch64", "cpython-3.12-windows-aarch64"
# After a failure: when the computer has no Python 3.13 for Arm and uv could not download it (UV_PYTHON_DOWNLOADS=never, a network
# that blocks it), once more with another one for Arm that is there and fits pyproject.toml. Without one the failure stands.
function Invoke-UvWithOtherPython([string]$Uv, [string[]]$Arguments) {
    $failed = $LASTEXITCODE; $other = $null
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try {
        foreach ($p in @($script:UvPython) + $script:OtherPythons) {
            $at = "$(& $Uv python find --system --no-project --no-python-downloads $p 2>$null)".Trim()
            if ($LASTEXITCODE -eq 0 -and $at) { $other = $p; break }
        }
    } finally { $ErrorActionPreference = $old }
    $global:LASTEXITCODE = $failed
    if ($other -eq $null -or $other -eq $script:UvPython) { return }
    Say "note" "uv could not get Python 3.13 for Arm, the one Emerald is tested with. Going on with the one on this computer: $at"
    Invoke-Uv $Uv @($Arguments | ForEach-Object { if ($_ -eq $script:UvPython) { $other } else { $_ } })
}
# What an environment is: "win-arm64 3.13", "win-amd64 3.13" (x64, emulated); "" when there is none or it does not run.
function Get-VenvKind([string]$Python) {
    if (-not (Test-Path -LiteralPath $Python)) { return "" }
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { return "$(& $Python -I -c 'import sysconfig; print(sysconfig.get_platform(), sysconfig.get_python_version())' 2>$null)".Trim() } catch { return "" } finally { $ErrorActionPreference = $old }
}
# What an environment can do: 0 all of it, 3 all but draw scanned PDF pages (PDFium is not there or does not load), others: not what the
# server and the installer need.
function Test-Venv([string]$Python) {
    $global:LASTEXITCODE = 1      # the global one: from a prompt install.ps1 has a scope of its own, and a local one would hide it
    try { & $Python -I -c "import os, sys, numpy, jinja2, psutil, huggingface_hub; sys.excepthook = lambda *e: os._exit(3); from pypdfium2_raw import FPDF_InitLibrary" 2>$null | Out-Null } catch { }
    return $LASTEXITCODE
}
# Puts PDFium back: $true, or a warning, because Emerald runs without it. uv goes by its record of a package and does not see that a
# file of it is gone. Its cache holds the same file (a hard link), so what took one may have taken both: then the package (4 MB) is
# downloaded once more. --python names the environment's own: with another one that the user has pinned uv would build .venv anew.
function Restore-Pdfium([string]$Uv, [string]$Python, [string]$Root) {
    Say-Do "putting PDFium, which draws scanned PDF pages, back into .venv"
    Push-Location -LiteralPath $Root
    try {
        $again = @("sync", "--python", $Python, "--locked", "--group", "installer", "--reinstall-package", "pypdfium2")
        Invoke-Uv $Uv ($again + "--offline") 6>$null | Out-Null      # without a word: when it fails, the next one says why
        if ((Test-Venv $Python) -eq 0) { return $true }
        Invoke-Uv $Uv ($again + "--no-cache") | Out-Null
        $has = Test-Venv $Python; if ($has -eq 0) { return $true }
    } finally { Pop-Location }
    if ($has -ne 3) { Stop-Install "The Python environment (.venv) does not work any more. Stop Emerald, delete the folder .venv in $Root and run the installer again." }
    $script:ProxyRefused = $false; $script:CertRefused = $false      # the run goes on, and a later step reads them as its own
    Say-Warn "PDFium (pdfium.dll in .venv) is missing or does not load, and it could not be put back. Emerald runs without it, but scanned PDF pages that have to be drawn are only named to the model. Run the installer again with an internet connection. If the file goes again, a virus scanner may be taking it."
    return $false
}
# Creates a hard link directly through kernel32 so [ ] and backticks in either path are never treated as patterns. Throws Windows' own
# sentence when it refuses, without PowerShell's words around it: install.ps1 prints it.
function New-HardLink([string]$Path, [string]$Target) {
    $ok = $false
    try { Initialize-FileCode; $ok = $true } catch { }
    if ($ok) { try { $script:FileClass::HardLink($Path, $Target) } catch { throw $_.Exception.GetBaseException().Message }; return }
    New-Item -ItemType HardLink -Path $Path -Target ([Management.Automation.WildcardPattern]::Escape($Target.Replace('`', '``'))) | Out-Null
}
function Test-Running([string]$Exe) { try { [IO.File]::Open($Exe, "Open", "ReadWrite", "None").Close(); return $false } catch { return $true } }

# ---------------------------------------------------------------- basalt_config.json
# The three-way rule of the header, for one group of settings: $Now is the file's, $Was what the installer generated last
# ($null: no record), $New what it generates now, $Forced the settings this run was told to set, $Held those you have under
# "engine": one in an entry would win over it, so none is added there.
function Merge-Settings($Now, $Was, $New, [string[]]$Forced = @(), [string[]]$Held = @()) {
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
        if (-not ($removed -or $Held -contains $k) -or $Forced -contains $k) { $o[$k] = $New[$k] }
    }
    return $o
}
# The settings that follow when image input is switched on or off: with it Mistral 5 keeps fewer experts in RAM, unless the
# file has a number of your own.
function Get-VisionKeys($Item) {
    $m = $Item.Model; $b = if ($Item.Now -ne $null) { $Item.Now["resident-budget-gib"] } else { $null }
    if ($m.ResidentBudget -ne $m.VisionBudget -and ($b -eq $null -or $b -in (Get-ExpertRamGiB $m $false), (Get-ExpertRamGiB $m $true))) { return @("vision", "resident-budget-gib") }
    return @("vision")
}
function New-Entry($Item, [bool]$IsHome) {
    $m = $Item.Model
    $x = if ($Item.Context -eq "1m") { Get-LongContext $m } else { @{ MaxContext = (Get-Context262 $m); Kv = $m.Kv; Spec = $m.Spec; EmbeddingGpu = $m.EmbeddingGpu; Extra = [ordered]@{} } }
    $sees = $Item.Vision -or $Item -eq $deskDiveItem
    $e = [ordered]@{
        model            = "models/" + $m.FileName
        alias            = $m.Alias
        gpu              = (Get-GpuNumber)
        "max-context"    = $x.MaxContext
        kv               = $x.Kv
        "fit-max-tokens" = $true
        "max-running"    = (Get-MaxRunning $m)
    }
    if ($x.Spec -gt 0) { $e["spec"] = $x.Spec }
    if ($x.EmbeddingGpu) { $e["embedding-gpu"] = $true }
    foreach ($k in $x.Extra.Keys) { $e[$k] = $x.Extra[$k] }
    if ($m.ReasoningEffort) { $e["reasoning-effort"] = $m.ReasoningEffort }
    if ($sees) { $e["vision"] = "dynamic" }
    $budget = Get-ExpertRamGiB $m $sees
    if ($budget -gt 0) { $e["resident-budget-gib"] = $budget }
    if ($served.Count -gt 1 -and -not $IsHome) { $e["idle-unload"] = 60 }
    elseif ($idle.Minutes -gt 0) { $e["idle-unload"] = $idle.Minutes * 60 }
    return $e
}
# The screen stays on for as long as a model is loaded, so an idle home model is unloaded after this many minutes, 0 for never.
# A new config gets -IdleMinutes' 30; an existing one stays without until the switch or a question says so. Saved: what the
# next run finds, "" while nothing was chosen. Given: said in this run, so it wins over what is in the file.
function Get-IdleChoice([bool]$Given) {
    $said = if (-not $Given -and -not $ResetConfig -and $state -ne $null) { [string]$state.idleMinutes } else { "" }
    if ($said -ne "") { return @{ Minutes = [int]$said; Saved = [int]$said; Given = $false } }
    if ($Given -or $ResetConfig -or $current -eq $null -or $firstRun) { return @{ Minutes = $IdleMinutes; Saved = $IdleMinutes; Given = $Given } }
    return @{ Minutes = 0; Saved = ""; Given = $false }
}
# What Enter leaves in a model's entry, by the rules of step 6: the advanced settings name this as their default, also where
# basalt_config.json was changed by hand. A setting that stands under "engine" instead counts too. $null: in neither.
function Get-LeftSetting($Item, [string]$Key) {
    $e = $Item.Now
    if ($Item.Model -ne $null) {
        $isHome = ($Item -eq $homeItem); $e = New-Entry $Item $isHome
        if (-not $ResetConfig -and $Item.Now -ne $null) {
            $forced = @($Item.Forced)
            if ($isHome -and ($idle.Given -or ($homeNow -and (Get-ServedName $Item) -cne $homeNow))) { $forced += "idle-unload" }
            $e = Merge-Settings $Item.Now (Get-GeneratedEntry $Item.Model) $e $forced $held
        }
    }
    if ($e.Contains($Key)) { return $e[$Key] }
    if (-not $ResetConfig -and $current -ne $null -and $current["engine"].Contains($Key)) { return $current["engine"][$Key] }
    return $null
}
function Get-IdleSeconds($Raw) {      # "idle-unload" as a file has it; 0: never
    $s = 0.0
    if ($Raw -ne $null -and $Raw -isnot [bool]) {
        $clean = ([string]$Raw).Trim() -replace '(?<=\d)_(?=\d)', ''
        [void][double]::TryParse($clean, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$s)
    }
    return $s
}
function Get-IdleMinutes($Raw) {      # the same in minutes, to be shown: a few seconds are not 0, which means never
    $s = Get-IdleSeconds $Raw
    if ($s -le 0) { return 0 }
    return [Math]::Max(0.1, [Math]::Round($s / 60, 1))
}
function Read-IdleMinutes($Default) {      # $null: take the default
    return Read-Answer "Minutes without a request before the model is unloaded, 0 for never [default: $Default]" `
        { param($t) if ($t -match '^\d{1,5}$' -and [int]$t -le 10080) { [int]$t } } "Enter a whole number of minutes, 0 to 10080." "$Default" `
        "Unrecognized time '{0}': a whole number of minutes, 0 to 10080. Nothing was changed."
}
function Set-IdleChoice($Idle, [int]$Minutes) { $Idle.Minutes = $Minutes; $Idle.Saved = $Minutes; $Idle.Given = $true }
function Read-IdleChoice($Idle) {
    Write-Host "  The screen stays on while a model is loaded. Unloaded after a pause, it is loaded again by the next request."
    $a = Read-IdleMinutes (Get-IdleMinutes (Get-LeftSetting $homeItem "idle-unload"))
    if ($null -ne $a) { Set-IdleChoice $Idle $a }
}
# An update keeps a configuration without this setting, in which the model never leaves. A run at a keyboard asks about it once
# and records the answer, 0 too: not with -NonInteractive or -SkipModel, and not when the home model's entry or "engine" says it.
function Test-IdleUnasked($Idle, [bool]$SkipGiven) {
    if ($NonInteractive -or $SkipGiven -or "$($Idle.Saved)" -ne "" -or $current -eq $null -or $homeItem -eq $null -or $homeItem.Model -eq $null) { return $false }
    $old = @(@($current["models"] | Where-Object { $_["alias"] -ieq $homeNow }) + @($current["models"]))      # the home model so far
    return -not ($current["engine"].Contains("idle-unload") -or ($old.Count -gt 0 -and $old[0].Contains("idle-unload")))
}
function Read-IdleOnce($Idle) {
    Write-Host ""
    Write-Host "In this configuration $(Get-ServedName $homeItem) stays loaded until you stop Emerald, and the screen stays on as long." -ForegroundColor Cyan
    Write-Host "  Unloaded after a pause, it is loaded again by the next request, which waits for that."
    $a = Read-IdleMinutes $IdleMinutes
    Set-IdleChoice $Idle $(if ($null -eq $a) { $IdleMinutes } else { $a })
}
function Write-IdleNote($Cfg) {     # for the last screen, from what the config says
    $raw = if ($Cfg.models[0].Contains("idle-unload")) { $Cfg.models[0]["idle-unload"] } else { $Cfg.engine["idle-unload"] }
    $s = Get-IdleSeconds $raw
    Write-Host ""
    if ($s -gt 0) {
        Write-Host "After $(Get-IdleMinutes $raw) minutes without a request the model is unloaded, so that the screen can turn off. The next request"
        Write-Host "loads it again and waits for that. To keep it loaded, run this in Terminal, then stop and start Emerald:"
    } else {
        Write-Host "The model stays loaded until you stop Emerald, and the screen stays on as long. To have it unloaded after 30 minutes"
        Write-Host "without a request, run this in Terminal, then stop and start Emerald:"
    }
    Write-Host "  $(Get-InstallCommand "-SkipModel -IdleMinutes $(if ($s -gt 0) { 0 } else { 30 })")"
}

# ---------------------------------------------------------------- DeskDive
function Get-Sighted { foreach ($k in $script:DeskDiveOrder) { foreach ($s in $served) { if ($s.Model -ne $null -and $s.Model.Key -eq $k) { $s } } } }
function Write-DeskDiveModes([string]$Indent) {
    Write-Host "${Indent}Mode step_confirm (set for a new DeskDive): it shows every action and waits for you to confirm it."
    Write-Host "${Indent}Mode standard: it asks only before risky keys (Enter, Delete, Alt+F4), typed shell commands, and buttons it"
    Write-Host "${Indent}finds by a label such as Send or Delete. A click aimed by position on the screen is NOT confirmed."
    Write-Host "${Indent}To change it, set execution_mode in deskdive.toml, or run this in Terminal (standard or step_confirm):"
    Write-Host "${Indent}$(Get-InstallCommand "-SkipModel -DeskDiveMode standard")"
}
# What the question about DeskDive says first.
function Write-DeskDiveOffer {
    Write-Host "Optional: DeskDive v0.4.1, a desktop controller (native Rust; command line, window and MCP server)" -ForegroundColor Cyan
    Write-Host "  The model looks at your screen, moves the mouse and types."
    Write-Host "  Moving the mouse or pressing a key pauses it; Esc twice stops it."
    Write-DeskDiveModes "  "
    Write-Host "  It needs a model that can see: Qwen4-35B-A3B, Qwen4 Abliterated, Muse Glimmer 1.5 or Mistral 5 Nano."
    Write-Host "  Mistral 5 still thinks briefly before every step and needs 3 to 6 s to read each screenshot."
    Write-Host "  Cascade-3 is text-only and does not work."
}
# The text of a new deskdive.toml.
function New-DeskDiveToml([string]$Endpoint, [string]$Model, [string]$Mode, [bool]$Slow) {
    $lines = @(
        "# Written by the Emerald installer for DeskDive v0.4.1. Your changes are kept when it runs again."
        "version = 1"
        ""
        "[providers.emerald]"
        'kind = "openai-compat"'
        "# start-deskdive.ps1 and the installer keep this equal to basalt_config.json's address; one on another computer stays"
        "endpoint = `"$Endpoint`""
        "# a model of basalt_config.json that can see (not Cascade-3)"
        "model = `"$Model`""
        "# Qwen4 and Muse then answer without thinking; Mistral 5 still thinks briefly before every step"
        "thinking = false"
    )
    if ($Slow) { $lines += "timeout_secs = 120" }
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
        "execution_mode = `"$Mode`""
        'pacing = "standard"'
        "action_block_enabled = false"
        ""
        "[ui]"
        'locale = "en"'
        "hud_scale = 1.0"
        ""
    )
    return ($lines -join "`r`n")
}
