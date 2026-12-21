# common.ps1 - shared helpers and model catalog for the Emerald installer scripts (dot-sourced; ASCII only, Windows PowerShell 5.1).

$script:EmeraldRoot = Split-Path -Parent $PSScriptRoot          # the unzipped release folder
$script:StateDir    = Join-Path $script:EmeraldRoot ".emerald"  # uv, downloads, pid file, install.json, models.verified.json
$script:PidFile     = Join-Path $script:StateDir "server.pid"
$script:StateFile   = Join-Path $script:StateDir "install.json"
$script:VerifiedFile = Join-Path $script:StateDir "models.verified.json"

# Every model tested on Emerald for RTX Spark N1X (Windows 11 on Arm).
# DeskDive compatibility depends on a native vision encoder (--vision dynamic) so DeskDive can observe screenshots.
$script:ModelCatalog = @(
    [ordered]@{
        Key             = "qwen4"
        Number          = 1
        Label           = "Qwen4-35B-A3B (Standard NVFP4)"
        Alias           = "Qwen4-35B-A3B"
        FileName        = "Qwen4-35B-A3B-NVFP4.basalt"
        Size            = [int64]34384266513
        SizeText        = "34.4 GB"
        Repo            = "jesdga/Qwen4-35B-A3B-Basalt"
        Revision        = "e986e975935d96b01f491dd9f9bf4ca9dce112d5"
        Hashes          = @(
            "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0",
            "82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371"
        )
        Kind            = "pack"
        DeskDive        = $true
        DeskDiveLabel   = "YES (vision + tools)"
        DeskDiveNote    = "Native Qwen4 vision (--vision dynamic) + tool calls"
        Summary         = "35B-A3B MoE - fast default chat & coding, 262K ctx, 64-row rewrites"
        Kv              = "int8"
        MaxContext      = 262144
        Spec            = 64
        ResidentBudget  = 6
        VisionBudget    = 6
        ReasoningEffort = $null
        DefaultSelected = $true
    },
    [ordered]@{
        Key             = "qwen4-abliterated"
        Number          = 2
        Label           = "Qwen4-35B-A3B Abliterated (SC117 NVFP4)"
        Alias           = "Qwen4-35B-A3B-abliterated"
        FileName        = "Qwen4-35B-A3B-abliterated-NVFP4.basalt"
        Size            = [int64]34384266513
        SizeText        = "34.4 GB (or 4.2 GB delta if #1 installed)"
        Repo            = "SC117/Qwen4-35B-A3B-abliterated-Basalt"
        Revision        = "d058455920332244d3c82aafba8640d805dbbeef"
        Hashes          = @(
            "75c5399dafda59944137ffc470882b0e9fb006957697ee32deadefb84ed36edf"
        )
        DeltaFile       = "delta/basalt-p3-delta.bin"
        DeltaSize       = [int64]4171827519
        DeltaHash       = "078a0d4f92a8ce5a27e58619e7cb610040eb81e37497cf293e5c7925c02e6f81"
        DeltaScript     = "delta/apply_basalt_delta.py"
        DeltaBaseHash   = "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"
        Kind            = "pack"
        DeskDive        = $true
        DeskDiveLabel   = "YES (vision + tools)"
        DeskDiveNote    = "Identical Qwen4 vision tower (--vision dynamic) + tool calls"
        Summary         = "35B-A3B MoE abliterated - reduced refusals, same speed & 64-row rewrites"
        Kv              = "int8"
        MaxContext      = 262144
        Spec            = 64
        ResidentBudget  = 6
        VisionBudget    = 6
        ReasoningEffort = $null
        DefaultSelected = $false
    },
    [ordered]@{
        Key             = "muse"
        Number          = 3
        Label           = "Muse Glimmer 1.5 30B (Meta NVFP4)"
        Alias           = "Muse-Glimmer-1.5-30B"
        FileName        = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        Size            = [int64]19307681408
        SizeText        = "19.3 GB"
        Repo            = "jesdga/Muse-Glimmer-1.5-Basalt"
        Revision        = "cc9927ff66a17699b784c3840ca2537e61a841d3"
        Hashes          = @(
            "81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e"
        )
        Kind            = "pack"
        DeskDive        = $true
        DeskDiveLabel   = "YES (vision + video + tools)"
        DeskDiveNote    = "50L ViT vision (--vision dynamic, images & video) + tool calls"
        Summary         = "30B dense - 100% VRAM resident, images/video, up to 1M ctx (nvfp4 KV)"
        Kv              = "int8"
        MaxContext      = 262144
        Spec            = 64
        ResidentBudget  = 0
        VisionBudget    = 0
        ReasoningEffort = "low"
        DefaultSelected = $false
    },
    [ordered]@{
        Key             = "mistral5"
        Number          = 4
        Label           = "Mistral 5 Nano Preview 95B-A7B (MXFP4)"
        Alias           = "Mistral-5-Nano-Preview"
        FileName        = "Mistral-5-Nano-Preview-MXFP4.basalt"
        Size            = [int64]59214119810
        SizeText        = "59.2 GB"
        Repo            = "jesdga/Mistral-5-Nano-Basalt"
        Revision        = "3a5683425369909fd2b9cb48fb8793567c6e156b"
        Hashes          = @(
            "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"
        )
        Kind            = "pack"
        DeskDive        = $true
        DeskDiveLabel   = "YES (Pixtral vision; 4 GiB RAM cap)"
        DeskDiveNote    = "Pixtral 30L vision (--vision dynamic; auto-caps RAM tier to 4 GiB on 64 GB laptops)"
        Summary         = "95B-A7B MoE - highest parameter capacity; spills off-card experts to SSD on 64 GB"
        Kv              = "fp8"
        MaxContext      = 262144
        Spec            = 0
        ResidentBudget  = 6
        VisionBudget    = 4
        ReasoningEffort = $null
        DefaultSelected = $false
    },
    [ordered]@{
        Key             = "cascade3"
        Number          = 5
        Label           = "Nemotron-Labs Cascade-3 30B A3B (NVFP4, local convert)"
        Alias           = "Nemotron-Labs-Cascade-3-30B-A3B"
        FileName        = "Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt"
        Size            = [int64]19706309635
        SizeText        = "19.7 GB pack (fetches 58.8 GB BF16, ~80 GB temp disk, ~8 min)"
        Repo            = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
        Revision        = "69f8b672dd1512d2c3025183798d2276ef400c52"
        SourceBytes     = [int64]63182000000
        Hashes          = @()
        Kind            = "convert"
        DeskDive        = $false
        DeskDiveLabel   = "NO (text-only)"
        DeskDiveNote    = "Text-only model (no vision encoder; cannot observe DeskDive screenshots)"
        Summary         = "30B-A3B Mamba-2 + MoE - 100% VRAM resident, 1M ctx, OpenMDW-1.1"
        Kv              = "fp16"
        MaxContext      = 262144
        Spec            = 0
        ResidentBudget  = 0
        VisionBudget    = 0
        ReasoningEffort = $null
        DefaultSelected = $false
    }
)

# Back-compat default model name for single-model references.
$script:ModelName = $script:ModelCatalog[0].FileName

try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch { }

function Say([string]$Tag, [string]$Msg) { Write-Host ("[{0}] {1}" -f $Tag, $Msg) }
function Say-Ok([string]$Msg)   { Say "ok  " $Msg }
function Say-Do([string]$Msg)   { Say "do  " $Msg }
function Say-Warn([string]$Msg) { Write-Host ("[WARN] {0}" -f $Msg) -ForegroundColor Yellow }
function Say-Fail([string]$Msg) { Write-Host ("[FAIL] {0}" -f $Msg) -ForegroundColor Red }
function Say-Dry([string]$Msg)  { Say "dry " ("would: " + $Msg) }

function Get-ModelEntry([string]$Token) {
    $t = $Token.Trim().ToLowerInvariant()
    foreach ($m in $script:ModelCatalog) {
        if ($t -eq $m.Key -or $t -eq ([string]$m.Number) -or $t -eq $m.Alias.ToLowerInvariant() -or $t -eq $m.FileName.ToLowerInvariant()) {
            return $m
        }
    }
    return $null
}

# Throws unless $Path is the base folder itself or below it. Every deletion in these scripts goes through this.
function Assert-Inside([string]$Path, [string]$Base) {
    $p = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $b = [IO.Path]::GetFullPath($Base).TrimEnd('\')
    if (-not ($p.Equals($b, [StringComparison]::OrdinalIgnoreCase) -or $p.StartsWith($b + "\", [StringComparison]::OrdinalIgnoreCase))) {
        throw "refusing to touch '$p': it is outside '$b'"
    }
}

function Format-GB([double]$Bytes) { return ("{0:N1} GB" -f ($Bytes / 1GB)) }

# Verified-model stamp store (.emerald\models.verified.json) so a corrupt pack left on disk is never trusted on re-run.
function Get-VerifiedStore {
    $map = @{}
    if (Test-Path -LiteralPath $script:VerifiedFile) {
        try {
            $obj = Get-Content -LiteralPath $script:VerifiedFile -Raw | ConvertFrom-Json
            if ($obj -ne $null) {
                foreach ($p in $obj.PSObject.Properties) { $map[$p.Name] = $p.Value }
            }
        } catch { }
    }
    return $map
}

function Save-VerifiedStamp([string]$FilePath, [string]$Sha256) {
    if (-not (Test-Path -LiteralPath $FilePath)) { return }
    $it = Get-Item -LiteralPath $FilePath
    $store = Get-VerifiedStore
    $store[$it.Name] = [ordered]@{
        size     = [int64]$it.Length
        mtimeUtc = $it.LastWriteTimeUtc.ToString("o")
        sha256   = $Sha256.ToLowerInvariant()
    }
    New-Item -ItemType Directory -Force $script:StateDir | Out-Null
    [IO.File]::WriteAllText($script:VerifiedFile, ($store | ConvertTo-Json -Depth 4))
}

function Test-VerifiedStamp([string]$FilePath, $Model) {
    if (-not (Test-Path -LiteralPath $FilePath)) { return $false }
    $it = Get-Item -LiteralPath $FilePath
    if ($Model.Kind -eq "pack" -and $it.Length -ne $Model.Size) { return $false }
    if ($Model.Kind -eq "convert" -and $it.Length -lt 1GB) { return $false }
    $store = Get-VerifiedStore
    if (-not $store.ContainsKey($it.Name)) { return $false }
    $rec = $store[$it.Name]
    if ([int64]$rec.size -ne [int64]$it.Length) { return $false }
    if ([string]$rec.mtimeUtc -ne $it.LastWriteTimeUtc.ToString("o")) { return $false }
    if ($Model.Hashes.Count -gt 0 -and ($Model.Hashes -notcontains ([string]$rec.sha256).ToLowerInvariant())) { return $false }
    return $true
}

# Checks the 8-byte BASALTMF v2 header magic without reading the whole file.
function Test-BasaltMagic([string]$FilePath) {
    if (-not (Test-Path -LiteralPath $FilePath)) { return $false }
    $fs = $null
    try {
        $fs = [IO.File]::OpenRead($FilePath)
        $buf = New-Object byte[] 8
        if ($fs.Read($buf, 0, 8) -lt 8) { return $false }
        return ([Text.Encoding]::ASCII.GetString($buf) -eq "BASALTMF")
    } catch { return $false }
    finally { if ($fs -ne $null) { $fs.Close() } }
}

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
