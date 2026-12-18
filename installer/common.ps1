# common.ps1 - shared helpers for the Emerald installer scripts (dot-sourced; ASCII only, Windows PowerShell 5.1).

$script:EmeraldRoot = Split-Path -Parent $PSScriptRoot          # the unzipped release folder
$script:StateDir    = Join-Path $script:EmeraldRoot ".emerald"    # uv, downloads, pid file, install.json (all removable)
$script:PidFile     = Join-Path $script:StateDir "server.pid"
$script:StateFile   = Join-Path $script:StateDir "install.json"
$script:ModelName   = "Qwen4-35B-A3B-NVFP4.basalt"
$script:ModelSize   = [int64]34384266513
$script:ModelHashes = @(
    "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0",   # revision e986e975 (README default)
    "82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371"    # revision 8d5b2768 (also accepted)
)
$script:ModelRepo     = "jesdga/Qwen4-35B-A3B-Basalt"
$script:ModelRevision = "e986e975"

try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch { }

function Say([string]$Tag, [string]$Msg) { Write-Host ("[{0}] {1}" -f $Tag, $Msg) }
function Say-Ok([string]$Msg)   { Say "ok  " $Msg }
function Say-Do([string]$Msg)   { Say "do  " $Msg }
function Say-Warn([string]$Msg) { Write-Host ("[WARN] {0}" -f $Msg) -ForegroundColor Yellow }
function Say-Fail([string]$Msg) { Write-Host ("[FAIL] {0}" -f $Msg) -ForegroundColor Red }
function Say-Dry([string]$Msg)  { Say "dry " ("would: " + $Msg) }

# Throws unless $Path is the base folder itself or below it. Every deletion in these scripts goes through this.
function Assert-Inside([string]$Path, [string]$Base) {
    $p = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $b = [IO.Path]::GetFullPath($Base).TrimEnd('\')
    if (-not ($p.Equals($b, [StringComparison]::OrdinalIgnoreCase) -or $p.StartsWith($b + "\", [StringComparison]::OrdinalIgnoreCase))) {
        throw "refusing to touch '$p': it is outside '$b'"
    }
}

function Format-GB([double]$Bytes) { return ("{0:N1} GB" -f ($Bytes / 1GB)) }

# Resumable download: writes <Dest>.part, continues with an HTTP Range request after a cut-off, retries, then renames.
function Get-Download([string]$Url, [string]$Dest, [int64]$ExpectedSize = 0) {
    $part = $Dest + ".part"
    $dir = Split-Path -Parent $Dest
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force $dir | Out-Null }
    $attempt = 0
    while ($true) {
        $have = [int64]0
        if (Test-Path -LiteralPath $part) { $have = (Get-Item -LiteralPath $part).Length }
        if ($ExpectedSize -gt 0 -and $have -eq $ExpectedSize) { break }
        if ($ExpectedSize -gt 0 -and $have -gt $ExpectedSize) { Remove-Item -LiteralPath $part -Force; $have = 0 }
        $attempt++
        $startHave = $have
        if ($attempt -gt 8) { throw "download failed after 8 attempts: $Url" }
        $resp = $null; $fs = $null; $in = $null; $ok = $false
        try {
            $req = [Net.HttpWebRequest]::Create($Url)
            $req.UserAgent = "emerald-installer"
            $req.Timeout = 60000
            $req.ReadWriteTimeout = 60000
            if ($have -gt 0) { $req.AddRange([int64]$have) }
            $resp = $req.GetResponse()
            $mode = [IO.FileMode]::Create
            if ($have -gt 0) {
                if ([int]$resp.StatusCode -eq 206) { $mode = [IO.FileMode]::Append; Say-Do ("resuming at {0:N0} MB" -f ($have / 1MB)) }
                else { $have = 0 }
            }
            $fs = New-Object IO.FileStream($part, $mode, [IO.FileAccess]::Write)
            $in = $resp.GetResponseStream()
            $buf = New-Object byte[] (1MB)
            $total = $have; $last = Get-Date
            while (($n = $in.Read($buf, 0, $buf.Length)) -gt 0) {
                $fs.Write($buf, 0, $n); $total += $n
                if (((Get-Date) - $last).TotalSeconds -ge 5) {
                    $last = Get-Date
                    if ($ExpectedSize -gt 0) { Write-Host ("      {0:N0} / {1:N0} MB" -f ($total / 1MB), ($ExpectedSize / 1MB)) }
                    else { Write-Host ("      {0:N0} MB" -f ($total / 1MB)) }
                }
            }
            $ok = $true
        } catch [Net.WebException] {
            $r = $_.Exception.Response
            if ($r -ne $null -and [int]$r.StatusCode -eq 416) { if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force } }
            else { Say-Warn ("download interrupted ({0}); retrying" -f $_.Exception.Message); Start-Sleep -Seconds 3 }
        } catch [IO.IOException] {
            Say-Warn ("download interrupted ({0}); retrying" -f $_.Exception.Message); Start-Sleep -Seconds 3
        } finally {
            if ($in -ne $null) { $in.Close() }
            if ($fs -ne $null) { $fs.Close() }
            if ($resp -ne $null) { $resp.Close() }
        }
        if ($ok -and $ExpectedSize -le 0) { break }
        $now = [int64]0
        if (Test-Path -LiteralPath $part) { $now = (Get-Item -LiteralPath $part).Length }
        if ($now -gt $startHave) { $attempt = 0 }      # progress was made, so a later cut-off gets a fresh set of retries
    }
    if (Test-Path -LiteralPath $Dest) { Remove-Item -LiteralPath $Dest -Force }
    Move-Item -LiteralPath $part -Destination $Dest
}

function Get-StateInfo {
    if (Test-Path -LiteralPath $script:StateFile) {
        try { return (Get-Content -LiteralPath $script:StateFile -Raw | ConvertFrom-Json) } catch { }
    }
    return $null
}

# Returns the running server's process when the pid file names a live basalt.exe from THIS folder, else $null.
function Get-OurServer {
    if (-not (Test-Path -LiteralPath $script:PidFile)) { return $null }
    $txt = (Get-Content -LiteralPath $script:PidFile -Raw).Trim()
    $bits = $txt -split '\|'
    if ($bits.Count -lt 2) { return $null }
    $p = Get-Process -Id ([int]$bits[0]) -ErrorAction SilentlyContinue
    if ($p -eq $null) { return $null }
    try {
        if ($p.StartTime.ToFileTimeUtc().ToString() -ne $bits[1]) { return $null }
        $exe = Join-Path $script:EmeraldRoot "bin\basalt.exe"
        if (-not $p.Path.Equals($exe, [StringComparison]::OrdinalIgnoreCase)) { return $null }
    } catch { return $null }
    return $p
}
