# common.ps1 - shared helpers and model catalog for the Emerald installer scripts (dot-sourced; ASCII only, Windows PowerShell 5.1).

$script:EmeraldRoot = Split-Path -Parent $PSScriptRoot          # the unzipped release folder
$script:StateDir    = Join-Path $script:EmeraldRoot ".emerald"  # uv, downloads, pid file, install.json, models.verified.json
$script:PidFile     = Join-Path $script:StateDir "server.pid"
$script:DefaultPort = 8080        # of a new basalt_config.json, unless another program has it (install-port.ps1)
$script:StateFile   = Join-Path $script:StateDir "install.json"
$script:VerifiedFile = Join-Path $script:StateDir "models.verified.json"
$script:HubUrl      = "https://huggingface.co"

# Every model tested on Emerald for RTX Spark N1X (Windows 11 on Arm).
#   Hashes         SHA-256 of the pack at the pinned revision (older accepted revisions after it). Empty: no pinned hash
#                  yet, so only the header can be checked. With a hash, Size must match to the byte as well.
#   NgramBytes     what the engine writes beside the pack at the first start (<pack>.ngram)
#   NgramTable     the table in it: the models of one folder that hold the same table share one copy
#   DeskDive       the model can see, so DeskDive can use it; DeskDiveNote is what the menu says about its speed there
#   Commit         what its server charged to Windows' commit (RAM plus page file, the GPU's memory included), in MiB:
#                  measured with 1.2.0 after a start on the 64 GB laptop with a 36.5 GB share, on 23 December 2026.
#                  Not measured for the abliterated Qwen4, which is laid out as Qwen4 (install-memory.ps1)
#   Vision         image input on by default; VisionCost is what it takes
#   VisionBudget   resident-budget-gib with image input on, ResidentBudget without (0: the engine's own choice)
#   Share          the GPU's share of memory in MiB, at 262,144 tokens and four conversations (install-fit.ps1). Least: it
#                  starts from here on. Good: from here on nothing is missing; Tight says what is below it, and SmallContext
#                  is the context it gets there. Whole: everything the engine can keep on the card, its reserve included;
#                  Talk: one full conversation (0: they share one). Measured on the 64 GB laptop with 1.2.0 while a program
#                  held the rest of the GPU's memory, on 23 December 2026; about 1.2 GB were in use by Windows.
#   Helper         a small second model that is written into the pack (install-helper.ps1): whose it is, its files at the pinned
#                  revision, and in Packs size and SHA-256 of the pack with it (Size and Hashes are the pack's without it). All of
#                  them count as good. The converter makes the first of Packs, from the pack of Hashes[0]
$script:ModelCatalog = @(
    [ordered]@{
        Key             = "qwen4"
        Number          = 1
        Label           = "Qwen4-35B-A3B (Standard NVFP4)"
        Alias           = "Qwen4-35B-A3B"
        FileName        = "Qwen4-35B-A3B-NVFP4.basalt"
        Size            = [int64]34384266513
        SizeText        = "34.4 GB, plus 11.5 GB written at the first start"
        Repo            = "jesdga/Qwen4-35B-A3B-Basalt"
        Revision        = "e986e975935d96b01f491dd9f9bf4ca9dce112d5"
        Hashes          = @(
            "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0",
            "82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371"
        )
        Kind            = "pack"
        DeskDive        = $true
        Summary         = "35B-A3B MoE - fast default chat & coding, image input, 262K ctx or 1M"
        NgramBytes      = [int64]11520262144
        NgramTable      = "Qwen4-35B-A3B"
        EmbeddingGpu    = $true
        Vision          = $true
        VisionCost      = "0.9 GB of RAM from the first picture on"
        Kv              = "int8"
        MaxContext      = 262144
        Spec            = 64
        ResidentBudget  = 6
        VisionBudget    = 6
        Share           = @{ Least = 12288; Good = 28672; Whole = 35130; Talk = 3095; Tight = "with less, a part of the model runs from RAM or the SSD, and it answers more slowly, with 16 GB at a little over half the speed" }
        Commit          = 27436
        SavedTalkMiB    = 1051       # RAM or disk a saved conversation of 70,000 tokens takes (engine logs)
        ReasoningEffort = $null
    },
    [ordered]@{
        Key             = "qwen4-abliterated"
        Number          = 2
        Label           = "Qwen4-35B-A3B Abliterated (SC117 NVFP4)"
        Alias           = "Qwen4-35B-A3B-abliterated"
        FileName        = "Qwen4-35B-A3B-abliterated-NVFP4.basalt"
        Size            = [int64]34384266513
        SizeText        = "34.4 GB (a 4.2 GB download when #1 is installed), plus 11.5 GB at the first start (shared with #1)"
        Repo            = "SC117/Qwen4-35B-A3B-abliterated-Basalt"
        Revision        = "d058455920332244d3c82aafba8640d805dbbeef"
        Hashes          = @(
            "75c5399dafda59944137ffc470882b0e9fb006957697ee32deadefb84ed36edf"
        )
        DeltaFile       = "delta/basalt-p3-delta.bin"
        DeltaSize       = [int64]4171827519
        DeltaHash       = "078a0d4f92a8ce5a27e58619e7cb610040eb81e37497cf293e5c7925c02e6f81"
        DeltaScript     = "delta/apply_basalt_delta.py"
        DeltaScriptHash = "2d048401a8de1d7495a04a9b660a1cdf65c0a536b6818af7c360b0a47d80497b"
        DeltaBaseHash   = "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"
        Kind            = "pack"
        DeskDive        = $true
        Summary         = "35B-A3B MoE abliterated - reduced refusals, otherwise as #1"
        NgramBytes      = [int64]11520262144
        NgramTable      = "Qwen4-35B-A3B"
        EmbeddingGpu    = $true
        Vision          = $true
        VisionCost      = "0.9 GB of RAM from the first picture on"
        Kv              = "int8"
        MaxContext      = 262144
        Spec            = 64
        ResidentBudget  = 6
        VisionBudget    = 6
        Share           = @{ Least = 12288; Good = 28672; Whole = 35130; Talk = 3095; Tight = "with less, a part of the model runs from RAM or the SSD, and it answers more slowly, with 16 GB at a little over half the speed" }
        Commit          = 27436
        SavedTalkMiB    = 1051
        ReasoningEffort = $null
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
        Summary         = "30B dense - 100% VRAM resident, image input, 262K ctx or 1M"
        NgramBytes      = [int64]0
        EmbeddingGpu    = $false
        Vision          = $false
        VisionCost      = "1.7 GB of RAM from the first picture on"
        DeskDiveNote    = "slower than Qwen4"
        Kv              = "int8"
        MaxContext      = 262144
        Spec            = 64
        ResidentBudget  = 0
        VisionBudget    = 0
        Share           = @{ Least = 24064; Good = 25088; Whole = 21170; Talk = 1958; SmallContext = 131072; Tight = "with less, its context is set to 131,072 tokens instead of 262,144" }
        Commit          = 22689
        SavedTalkMiB    = 650
        ReasoningEffort = "low"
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
        Summary         = "95B-A7B MoE - highest parameter capacity; spills off-card experts to SSD on 64 GB"
        NgramBytes      = [int64]0
        EmbeddingGpu    = $false
        Vision          = $false
        VisionCost      = "3.3 GB of RAM from the first picture on; its experts in RAM get 2 GiB instead of 6"
        DeskDiveNote    = "slower: 3 to 6 s to read each screenshot, and it still thinks before each step"
        Kv              = "fp8"
        MaxContext      = 262144
        Spec            = 0
        ResidentBudget  = 6
        VisionBudget    = 2
        Share           = @{ Least = 16384; Good = 32768; Whole = 0; Talk = 0; Tight = "with less, more of its experts come from the SSD, and it is slow: 14 tokens a second with 24 GB, 5 with 16 GB" }
        Commit          = 34564
        SavedTalkMiB    = 550
        ReasoningEffort = $null
    },
    [ordered]@{
        Key             = "cascade3"
        Number          = 5
        Label           = "Nemotron-Labs Cascade-3 30B A3B (NVFP4, local convert)"
        Alias           = "Nemotron-Labs-Cascade-3-30B-A3B"
        FileName        = "Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt"
        Size            = [int64]19706309633
        SizeText        = "20.4 GB (downloads 64 GB and converts it here, about 10 min; 85 GB of disk meanwhile)"
        Repo            = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
        Revision        = "69f8b672dd1512d2c3025183798d2276ef400c52"
        SourceBytes     = [int64]63182000000
        Hashes          = @(                       # of the pack tools\convert makes here: the same bytes each time
            "5ff182bbcc49fd82d68d049a9b8dad0d428414900f4dd3e0b4d94da01a34c8d2"
        )
        LicenseLine     = "Cascade-3 is NVIDIA's, under the OpenMDW-1.1 license: https://openmdw.ai/license/1-1/"
        Helper          = [ordered]@{
            Name     = "Nemotron-Labs-Cascade-3-30B-A3B-DFlash2"
            By       = "leventct"
            License  = "OpenMDW-1.1"
            Gain     = "makes new text faster, code and tool calls most (measured: code at 128 instead of 86 tokens a second, a tool call in 0.55 instead of 0.88 s)"
            Repo     = "leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2"
            Revision = "1f5c1ff56801b2048ac8dbaecb8d7981dc857400"
            Files    = @(
                @{ Name = "config.json"; Size = [int64]1850; Hash = "1b4840aef864b63ba848f1c5cbbde44f5b3a12072d1e81b2d24b7b914ed1bafd" },
                @{ Name = "model.safetensors"; Size = [int64]1056256072; Hash = "79bee6fb7c61b70ca9e0ed567c51ff217325c29df36a0f5e80062f97f6c77590" }
            )
            Packs    = @(      # when tools\convert writes other bytes, theirs go first; the ones of an earlier version stay, or its packs would be thrown away
                @{ Size = [int64]20350145971; Hash = "a043183ce6f2a423f00b89229202eaefe43d4fc17fb76b78040b6d501d0aaae4" }      # 1.3.0
            )
        }
        Kind            = "convert"
        DeskDive        = $false
        Summary         = "30B-A3B Mamba-2 + MoE - 100% VRAM resident, 262K ctx (the model card says 1M; untested here)"
        NgramBytes      = [int64]0
        EmbeddingGpu    = $false
        Vision          = $false
        VisionCost      = ""
        Kv              = "fp16"
        MaxContext      = 262144
        Spec            = 0
        ResidentBudget  = 0
        VisionBudget    = 0
        # With the helper model, by the engine's plan of 24 December: 700 MiB more in Whole and Commit, and 23 in a conversation.
        # Where that does not fit the engine leaves the helper out, so Least and Good are the model's own.
        Share           = @{ Least = 12288; Good = 24576; Whole = 20630; Talk = 1770; Tight = "with less, a part of the model runs from RAM, and it answers a little more slowly" }
        Commit          = 22654
        SavedTalkMiB    = 430
        ReasoningEffort = $null
    }
)

# What -Context 1m changes in a model's entry; a model that is not here has no 1M setting. The one place to edit when a
# new measurement at 1M arrives. Spec 0 leaves the key out (the engine's own window), DiskCacheGiB is the least the
# conversation cache on disk gets, and Extra goes into the entry as it is. As basalt_config.long-context.json and
# basalt_config.muse.long-context.json have it. LeastShare is Share.Least at 1M; LargeKv the cache's format where the GPU's
# share holds two whole conversations of 1M beside the model, LargeQueue the disk queue for one of them (Get-LongContext).
# DiskCacheGiB and the queue hold one conversation of 1M: tools\test_saved_chat_room.py. Muse cannot do without the queue.
$script:LongContext = @{
    "qwen4"             = @{ MaxContext = 1048576; Kv = "nvfp4"; Spec = 64; EmbeddingGpu = $true; DiskCacheGiB = 32; LeastShare = 16384; LargeKv = "int8"; LargeQueue = 16384
                             Extra = [ordered]@{ "ple-io" = "direct"; "conversation-cache-disk-queue-mib" = 12288 } }
    "qwen4-abliterated" = @{ MaxContext = 1048576; Kv = "nvfp4"; Spec = 64; EmbeddingGpu = $true; DiskCacheGiB = 32; LeastShare = 16384; LargeKv = "int8"; LargeQueue = 16384
                             Extra = [ordered]@{ "ple-io" = "direct"; "conversation-cache-disk-queue-mib" = 12288 } }
    "muse"              = @{ MaxContext = 1048576; Kv = "int8"; Spec = 64; EmbeddingGpu = $false; DiskCacheGiB = 16; LeastShare = 30720
                             Extra = [ordered]@{ "prompt-a16" = "all"; "conversation-cache-disk-queue-mib" = 8192 } }
}
$script:DefaultDiskGiB = 8                       # the conversation cache on disk, per model, at 262K

# Settings that can stand in a model's entry as well as under "engine", and the models of those that only some take
# (data\flags.toml). A setting its model does not take stops the start when it is in the entry; under "engine" it is left out.
$script:EntryKeys = @("max-context", "max-running", "fit-max-tokens", "kv", "spec", "resident-budget-gib", "vision", "reasoning-effort",
    "drift-guard", "conversation-cache-disk-queue-mib", "embedding-gpu", "ple-io", "ple-file", "route-coprune", "prompt-a16")
$script:OnlyFor = @{ "embedding-gpu" = "qwen4*"; "ple-io" = "qwen4*"; "ple-file" = "qwen4*"; "route-coprune" = "qwen4*"; "prompt-a16" = "muse" }
$script:TableFloorBytes = [int64](4GB)         # the engine writes <pack>.ngram only when this much stays free after it

# The model that is loaded at the start and answers when a request names no model: the first of these that is installed.
$script:HomeOrder = @("qwen4", "qwen4-abliterated", "muse", "cascade3", "mistral5")
# The model DeskDive uses, by how fast and how well it answers a step. The last one thinks briefly before every step.
$script:DeskDiveOrder = @("qwen4", "qwen4-abliterated", "muse", "mistral5")

try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch { }

function Say([string]$Tag, [string]$Msg) { Write-Host ("[{0}] {1}" -f $Tag, $Msg) }
function Say-Ok([string]$Msg)   { Say "ok  " $Msg }
function Say-Do([string]$Msg)   { Say "do  " $Msg }
function Say-Warn([string]$Msg) { Write-Host ("[WARN] {0}" -f $Msg) -ForegroundColor Yellow }
function Say-Fail([string]$Msg) { Write-Host ("[FAIL] {0}" -f $Msg) -ForegroundColor Red }
function Say-Dry([string]$Msg)  { Say "dry " ("would: " + $Msg) }

# Yes and no as typed, in common languages; $null when an answer is not understood. Left out on purpose: "ne" and "nai"
# (no in one language, yes in another, in Latin letters) and single letters that are no initial of yes or no here.
function ConvertTo-YesNo([string]$Answer) {
    $t = $Answer.Trim().ToLowerInvariant() -replace '[.!\u3002\uff01]+$', ''
    if ($t -in "ne", "nai") { return $null }
    if ($t -match '^(y.*|j|ja|oui|si|s\u00ed|s\u00ec|sim|tak|ano|evet|\u0434\u0430|\u03bd\u03b1\u03b9|\u306f\u3044|\u662f|\u662f\u7684|\u597d|\ub124|\uc608)$') { return $true }
    if ($t -match '^(n.*|hayir|hay\u0131r|\u043d\u0435\u0442|\u03cc\u03c7\u03b9|\u03bf\u03c7\u03b9|\u3044\u3044\u3048|\u5426|\u4e0d|\u4e0d\u662f|\uc544\ub2c8\uc624|\uc544\ub2c8\uc694)$') { return $false }
    return $null
}
$script:YesNoHint = "Answer y (yes) or n (no), or press Enter for the default."

# One question, asked again while the answer is not understood, three times at most. $Parse turns an answer into a value,
# $null when it cannot. Returns $null for "take the default": Enter, three wrong answers, or no more input (a script).
# With $Refusal, input that ends after a wrong answer stops the run, so a script's wrong value is not passed over; with
# -Strict too, three wrong answers do (a default that downloads 34 GB is no guess to make). "quit" stops at any question:
# all of them come before the first change.
function Read-Answer([string]$Prompt, [scriptblock]$Parse, [string]$Hint, [string]$Default, [string]$Refusal = "", [switch]$Strict) {
    $wrong = ""
    foreach ($try in 1..3) {
        $a = Read-Host $Prompt
        if ($null -eq $a) {
            if ($wrong -and $Refusal) { Say-Fail ($Refusal -f $wrong); exit 1 }
            return $null
        }
        $a = $a.Trim()
        if (-not $a) { return $null }
        $value = & $Parse $a
        if ($null -ne $value) { return $value }
        if ($a -in "quit", "q", "exit", "cancel") { Write-Host "Stopped. Nothing was changed."; exit 1 }
        $wrong = $a
        Write-Host "  '$a' is not an answer the installer understands. $Hint"
    }
    if ($Strict) { Say-Fail ($Refusal -f $wrong); exit 1 }
    Say-Warn "Taking the default: $Default"
    return $null
}
function Read-YesNo([string]$Prompt, [bool]$Default) {
    $a = Read-Answer $Prompt { param($t) ConvertTo-YesNo $t } $script:YesNoHint $(if ($Default) { "yes" } else { "no" })
    if ($null -eq $a) { return $Default }
    return $a
}

# Quotes a path for a printed command. Double quotes do in PowerShell and in a command prompt. In a path with $, a backtick or a curly
# double quote PowerShell needs single quotes, which a command prompt does not know: that is said once, before the first such command.
function Format-CommandPath([string]$Path) {
    if ($Path -notmatch '[$`"\u201C-\u201E]') { return "`"$Path`"" }
    if (-not $script:saidShell) { $script:saidShell = $true; Say "note" "the commands printed here are for PowerShell, not for a command prompt, because of the characters in the name $Path" }
    return "'" + ($Path -replace "['\u2018-\u201B]", '$0$0') + "'"
}

# The command that runs the installer with these options, for every text that tells the user to. Whole, because Windows' default policy refuses
# a script called by its name, and with the full path, so that it runs from any folder. In which shell: see Format-CommandPath.
function Get-InstallCommand([string]$Options) { return "powershell -ExecutionPolicy Bypass -File $(Format-CommandPath (Join-Path $PSScriptRoot 'install.ps1')) $Options" }

# Strict integer conversion: rejects $null, [bool], empty/whitespace strings and non-integers (returns $null).
function ConvertTo-SafeInt64($Value) {
    if ($Value -eq $null -or $Value -is [bool]) { return $null }
    if ($Value -is [string]) {
        $t = $Value.Trim()
        if ($t -notmatch '^-?\d+$') { return $null }
        $out = [int64]0
        if ([int64]::TryParse($t, [Globalization.NumberStyles]::Integer, [Globalization.CultureInfo]::InvariantCulture, [ref]$out)) { return $out }
        return $null
    }
    if ($Value -is [int] -or $Value -is [int64] -or $Value -is [int16] -or $Value -is [byte] -or $Value -is [uint16] -or $Value -is [uint32]) { return [int64]$Value }
    if ($Value -is [decimal] -or $Value -is [double] -or $Value -is [single]) {
        $d = [double]$Value
        if ([double]::IsNaN($d) -or [double]::IsInfinity($d) -or [Math]::Truncate($d) -ne $d -or $d -lt [double][int64]::MinValue -or $d -gt 9223372036854774784.0) { return $null }
        return [int64]$d
    }
    return $null
}
function Get-PortNumber($Value, [int]$Default) {
    $n = ConvertTo-SafeInt64 $Value
    if ($n -ne $null -and $n -ge 1 -and $n -le 65535) { return [int]$n }
    return $Default
}
# An entry with "base" instead of "model" is an adapter on another entry's model: it has no pack, and is nobody's but the user's.
function Test-AdapterEntry($Entry) { return [bool]($Entry["base"] -and -not $Entry["model"]) }

function Get-ModelEntry([string]$Token) {
    $t = $Token.Trim().ToLowerInvariant()
    foreach ($m in $script:ModelCatalog) {
        if ($t -eq $m.Key -or $t -eq ([string]$m.Number) -or $t -eq $m.Alias.ToLowerInvariant() -or $t -eq $m.FileName.ToLowerInvariant()) {
            return $m
        }
    }
    return $null
}

# Whether a Start Menu folder name is a single plain folder name (no separators, wildcards, quotes, control chars or trailing dots).
function Test-StartMenuName([string]$Name) {
    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }
    if ($Name.Trim() -cne $Name) { return $false }
    if ($Name -match '^\.+$' -or $Name.EndsWith('.')) { return $false }
    if ($Name.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0) { return $false }
    foreach ($c in $Name.ToCharArray()) { if ([char]::IsControl($c)) { return $false } }
    if ($Name -match '^(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|$)') { return $false }
    return $true
}
function Assert-StartMenuName([string]$Name) {
    if (-not (Test-StartMenuName $Name)) {
        throw "bad Start Menu folder name '$Name': use a single folder name without path separators, quotes, wildcards or trailing dots."
    }
}

# Throws unless $Path is the base folder itself or below it. Every deletion in these scripts goes through this.
function Assert-Inside([string]$Path, [string]$Base) {
    $p = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $b = [IO.Path]::GetFullPath($Base).TrimEnd('\')
    if (-not ($p.Equals($b, [StringComparison]::OrdinalIgnoreCase) -or $p.StartsWith($b + "\", [StringComparison]::OrdinalIgnoreCase))) {
        throw "refusing to touch '$p': it is outside '$b'"
    }
}

# Win32 helpers: hard links without wildcard parsing, file identity, link count, atomic replace, volumes. Compiled once on demand.
$script:FileCode = @"
using System; using System.ComponentModel; using System.Runtime.InteropServices; using System.Text; using Microsoft.Win32.SafeHandles;
public static class EmeraldFile {
    [StructLayout(LayoutKind.Sequential)] struct Info { public uint Attributes, C1, C2, A1, A2, W1, W2, Volume, SizeHigh, SizeLow, Links, IdHigh, IdLow; }
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern SafeFileHandle CreateFileW(string name, uint access, uint share, IntPtr sec, uint disp, uint flags, IntPtr tmpl);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetFileInformationByHandle(SafeFileHandle file, out Info info);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern uint GetFinalPathNameByHandleW(SafeFileHandle file, StringBuilder path, uint len, uint flags);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool MoveFileExW(string from, string to, uint flags);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool CreateHardLinkW(string fileName, string existingFileName, IntPtr reserved);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool GetDiskFreeSpaceExW(string dir, out ulong avail, out ulong total, out ulong free);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool GetVolumePathNameW(string fileName, StringBuilder volPath, uint len);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool GetVolumeNameForVolumeMountPointW(string mountPoint, StringBuilder volName, uint len);
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)] static extern bool GetVolumeInformationW(string root, StringBuilder volName, uint volLen, out uint serial, out uint maxComp, out uint flags, StringBuilder fsName, uint fsLen);

    static Info GetInfo(string path) {
        using (var h = CreateFileW(path, 0, 7, IntPtr.Zero, 3, 0x02000000, IntPtr.Zero)) {
            if (h.IsInvalid) throw new Win32Exception(Marshal.GetLastWin32Error());
            Info i; if (!GetFileInformationByHandle(h, out i)) throw new Win32Exception(Marshal.GetLastWin32Error());
            return i;
        }
    }
    public static int Links(string path) { return (int) GetInfo(path).Links; }
    // "" for number 0 and for all bits set: a drive without file numbers says that of every file
    public static string Id(string path) { Info i = GetInfo(path); return (i.IdHigh | i.IdLow) == 0 || (i.IdHigh & i.IdLow) == 0xFFFFFFFF ? "" : i.Volume + ":" + i.IdHigh + ":" + i.IdLow; }
    public static string FinalPath(string path) {      // without links, subst drives and short names; "" when Windows does not say
        var sb = new StringBuilder(32768); using (var h = CreateFileW(path, 0, 7, IntPtr.Zero, 3, 0x02000000, IntPtr.Zero)) return !h.IsInvalid && GetFinalPathNameByHandleW(h, sb, 32768, 0) < 32768 ? sb.ToString() : "";
    }
    public static void Replace(string from, string to) { if (!MoveFileExW(from, to, 1 | 8)) throw new Win32Exception(Marshal.GetLastWin32Error()); }
    public static void HardLink(string path, string target) { if (!CreateHardLinkW(path, target, IntPtr.Zero)) throw new Win32Exception(Marshal.GetLastWin32Error()); }
    public static long FreeBytes(string path) {
        ulong a, t, f;
        if (!GetDiskFreeSpaceExW(path, out a, out t, out f)) throw new Win32Exception(Marshal.GetLastWin32Error());
        return (long) a;
    }
    public static string VolumeRoot(string path) {
        var sb = new StringBuilder(1024);
        if (!GetVolumePathNameW(path, sb, (uint) sb.Capacity)) return "";
        string v = sb.ToString();
        if (v.Length <= 3) return v;
        var guid = new StringBuilder(128); if (GetVolumeNameForVolumeMountPointW(v, guid, (uint) guid.Capacity)) return v;
        return System.IO.Path.GetPathRoot(path) ?? "";
    }
    public static string DriveFormat(string root) {
        uint s, m, fl; var fs = new StringBuilder(64);
        return GetVolumeInformationW(root, null, 0, out s, out m, out fl, fs, (uint) fs.Capacity) ? fs.ToString() : "";
    }
}
"@
# $script:FileClass: the class, under another name when an older installer has left an EmeraldFile without the newest method in this window.
function Initialize-FileCode {
    foreach ($n in "EmeraldFile", "EmeraldFile2", "EmeraldFile3") {
        if (-not ($n -as [type])) { Add-Type -TypeDefinition $script:FileCode.Replace("class EmeraldFile ", "class $n ") }
        $script:FileClass = $n -as [type]; if ($script:FileClass.GetMethod("FinalPath")) { return }
    }
}
# Which file a path names (volume serial + file ID), the same for hard links and behind linked folders; "" when unavailable.
function Get-FileId([string]$Path) { try { Initialize-FileCode; return $script:FileClass::Id($Path) } catch { return "" } }

function Format-GB([double]$Bytes) { return ("{0:N1} GB" -f ($Bytes / 1GB)) }
# Volume mount point root of a path (handles letterless volume mounts as well as drive letters).
function Get-VolumeRoot([string]$Path) {
    try {
        $full = [IO.Path]::GetFullPath($Path)
        try { Initialize-FileCode; $v = $script:FileClass::VolumeRoot($full); if ($v) { return $v } } catch { }
        return [IO.Path]::GetPathRoot($full)
    } catch { return "" }
}
# Free on the volume of a folder (including letterless volume mount points); $null when Windows does not say.
function Get-FreeBytes([string]$Path) {
    try {
        $full = [IO.Path]::GetFullPath($Path)
        $probe = $full
        while ($probe -and -not [IO.Directory]::Exists($probe)) {
            $up = [IO.Path]::GetDirectoryName($probe)
            if (-not $up -or $up -ieq $probe) { $probe = ""; break }
            $probe = $up
        }
        if ($probe) {
            try { Initialize-FileCode; return $script:FileClass::FreeBytes($probe) } catch { }
        }
        return [int64](New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($full))).AvailableFreeSpace
    } catch { return $null }
}

# ---- this computer. Step 1 of install.ps1 judges what Get-ComputerFacts finds (install-checks.ps1); a new check of the
# computer gets its fact here and its verdict there.
$script:MinDriver = "616.41"       # the first NVIDIA driver with CUDA for the RTX Spark laptops (docs\platforms.md)
$script:DriverUrl = "https://www.nvidia.com/drivers"
$script:EngineArch = "12.1"        # the compute capability this build is for: the N1X's own GPU
$script:OwnGpuName = 'N1X|RTX Spark'

# The folders that OneDrive keeps in step with the cloud: what the OneDrive program says in its variables and in the
# registry, with the libraries of a company's SharePoint it synchronizes.
function Get-SyncedFolders {
    $found = @($env:OneDrive, $env:OneDriveConsumer, $env:OneDriveCommercial)
    foreach ($a in @(Get-ChildItem -LiteralPath "HKCU:\Software\Microsoft\OneDrive\Accounts" -ErrorAction SilentlyContinue)) {
        $found += [string]$a.GetValue("UserFolder")
        foreach ($t in @(Get-ChildItem -LiteralPath (Join-Path $a.PSPath "Tenants") -ErrorAction SilentlyContinue)) { $found += @($t.GetValueNames()) }
    }
    return @($found | Where-Object { $_ -match '^[A-Za-z]:\\[^\\]' } | ForEach-Object { $_.TrimEnd('\') } | Sort-Object -Unique)
}

# Smart App Control: 0 off, 1 on, 2 evaluation; $null on a Windows that does not have it.
function Get-SmartAppControl {
    try { return [int](Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy" -ErrorAction Stop).VerifiedAndReputablePolicyState }
    catch { return $null }
}

# Whether Windows refused to run a program because of a rule about what may run: Code is the error of the start (4551 and
# 4556 to 4559: application control, Smart App Control's too; 1260: Group Policy; 577: signature), Exit the exit code of a
# program that was ended for a file it loads (0xC0E90002, 0xC0000428).
function Test-Refused($Code, $Exit) { return ($Code -in 4551, 4556, 4557, 4558, 4559, 1260, 577) -or ($Exit -in -1058471934, -1073740760) }

# Why Windows did not start a program, out of what was thrown: Code and Text ($null and the message when Windows gave no number).
function Get-StartError([Exception]$Thrown) {
    $r = @{ Code = $null; Text = $Thrown.Message }
    for ($x = $Thrown; $x -ne $null; $x = $x.InnerException) { if ($x -is [ComponentModel.Win32Exception]) { $r.Code = $x.NativeErrorCode; $r.Text = $x.Message } }
    return $r
}

# What a refusal means and what can be done. Nothing here goes round a rule.
function Get-RefusalAdvice($SmartAppControl) {
    $who = if ($SmartAppControl -eq 1) { "Smart App Control is on: it" } else { "A policy of this computer (often a company's) or Smart App Control" }
    return "$who does not let it run, and Emerald's programs are not signed. On a computer of your organisation, ask the IT department to allow them. On your own: Windows Security > App & browser control > Smart App Control shows whether that is on; turning it off lets Emerald run and lowers the protection for every program (there is no exception for one program)."
}

# `basalt.exe doctor --json`, which says the same as without --json. Exit is $null when Windows did not start the program,
# and Code is then Windows' error number; Lines is what it printed when that was no report. Report is $null then, else the JSON object; Checks its list of
# {id, status, message}.
function Get-DoctorReport([string[]]$ArgList) {
    $ErrorActionPreference = "Continue"
    $exe = Join-Path $script:EmeraldRoot "bin\basalt.exe"
    $r = @{ Exit = $null; Code = $null; Lines = @(); Report = $null; Checks = @() }
    try { $all = @(& $exe doctor --json @ArgList 2>&1); $r.Exit = $LASTEXITCODE }
    catch {
        $r.Code = (Get-StartError $_.Exception).Code
        $r.Lines = @($_.Exception.Message); return $r
    }
    $text = @($all | Where-Object { $_ -isnot [Management.Automation.ErrorRecord] }) -join "`n"
    try { $j = $text | ConvertFrom-Json; if ($j -ne $null -and $j.checks -ne $null) { $r.Report = $j; $r.Checks = @($j.checks) } } catch { }
    if ($r.Report -eq $null) { $r.Lines = @($all | ForEach-Object { "$_" }) }
    return $r
}

# What this computer is, as far as it can be read; nothing is judged and nothing is changed.
#   Arch      ARM64, AMD64 ...: the machine's own (PROCESSOR_ARCHITECTURE and OSArchitecture say x64 under an x64 terminal)
#   Smi       nvidia-smi was found
#   Driver    the NVIDIA driver's version, "" when nothing names one
#   Gpus      the GPUs with memory of their own or a share: Index (nvidia-smi's number), Name, MemoryMiB, Arch (the compute
#             capability by the engine's word, "" without it)
#   RamBytes  what Windows sees, without the GPU's share
#   PageFile  the page files (Get-PageFileFacts); $null when Windows did not tell
#   Synced    the folders OneDrive synchronizes (Get-SyncedFolders)
#   SmartAppControl  its state (Get-SmartAppControl)
#   CacheFreeBytes  free on the drive of the conversation cache, the user profile's
#   Engine    what bin\basalt.exe says about driver and GPU (Get-DoctorReport); $null when it cannot run on this Windows
function Get-ComputerFacts {
    $ErrorActionPreference = "Continue"
    $f = @{ Arch = ""; Smi = $false; Driver = ""; Gpus = @(); RamBytes = [int64]0; PageFile = $null; Engine = $null; Synced = @(); SmartAppControl = $null; CacheFreeBytes = $null }
    $f.Synced = @(Get-SyncedFolders); $f.SmartAppControl = Get-SmartAppControl
    try { $f.Arch = [string](Get-ItemProperty -LiteralPath "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment" -ErrorAction Stop).PROCESSOR_ARCHITECTURE } catch { }
    if (-not $f.Arch) { $f.Arch = [string]$env:PROCESSOR_ARCHITECTURE }
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi -ne $null) {
        $f.Smi = $true
        foreach ($r in @(& $smi.Source --query-gpu=index,name,driver_version,memory.total --format=csv,noheader,nounits 2>$null)) {
            if ("$r" -notmatch '^\s*(\d+),\s*(.+),\s*([^,]+?),\s*([^,]+?)\s*$') { continue }
            $n = $Matches[1]; $name = $Matches[2]; $version = $Matches[3]; $mem = $Matches[4]
            if (-not $f.Driver -and $version -match '^\d') { $f.Driver = $version }
            if ($mem -match '^\d+$') { $f.Gpus += @{ Index = [int]$n; Name = $name; MemoryMiB = [int64]$mem; Arch = "" } }     # the NPU is listed without
        }
    }
    try { $f.RamBytes = [int64](Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory } catch { }
    $f.PageFile = Get-PageFileFacts
    try { $f.CacheFreeBytes = (New-Object IO.DriveInfo $env:USERPROFILE.Substring(0, 1)).AvailableFreeSpace } catch { }      # where .cache\basalt is
    if ($f.Arch -match "ARM64") {
        # An interpreter that does not exist: Python comes in step 3, and without it the answer is the machine's part alone.
        $f.Engine = Get-DoctorReport @("--python", (Join-Path $script:StateDir "no-python-yet.exe"))
        if ($f.Engine.Report -ne $null) {     # it asks the driver itself, so it can know what nvidia-smi does not
            if (-not $f.Driver -and $f.Engine.Report.driver -ne $null) { $f.Driver = [string]$f.Engine.Report.driver.name }
            $own = @($f.Engine.Report.gpus | Where-Object { $_ -ne $null -and $_.index -ne $null })
            if ($f.Gpus.Count -eq 0) { foreach ($g in $own) { if ($g.vram_mib) { $f.Gpus += @{ Index = [int]$g.index; Name = [string]$g.name; MemoryMiB = [int64]$g.vram_mib; Arch = "" } } } }
            foreach ($g in $f.Gpus) { foreach ($o in $own) { if ([int]$o.index -eq $g.Index) { $g.Arch = [string]$o.arch } } }
        }
    }
    return $f
}

# The page files: Auto, "Windows manages the size for all drives", and one item for each file (none: it is turned off) with
# its Drive ("C:"), MaxMiB (0: Windows chooses), NowMiB (allocated), and the drive's FreeBytes and DriveBytes.
function Get-PageFileFacts {
    try {
        $auto = [bool](Get-CimInstance Win32_ComputerSystem -ErrorAction Stop).AutomaticManagedPagefile
        $now = @{}; foreach ($u in @(Get-CimInstance Win32_PageFileUsage -ErrorAction Stop)) { $now[[string]$u.Name] = [int64]$u.AllocatedBaseSize }
        $set = @{}; if (-not $auto) { foreach ($s in @(Get-CimInstance Win32_PageFileSetting -ErrorAction Stop)) { $set[[string]$s.Name] = [int64]$s.MaximumSize } }
        $files = @(foreach ($n in @($(if ($auto) { $now.Keys } else { $set.Keys }))) {
            $d = New-Object IO.DriveInfo ([string]$n).Substring(0, 1)
            @{ Drive = ([string]$n).Substring(0, 2); MaxMiB = [int64]$set[$n]; NowMiB = [int64]$now[$n]; FreeBytes = $d.AvailableFreeSpace; DriveBytes = $d.TotalSize }
        })
        return @{ Auto = $auto; Files = $files }
    } catch { return $null }
}

# -1, 0 or 1 as driver version $A is older than, equal to or newer than $B; $null when one of them is no version.
function Compare-DriverVersion([string]$A, [string]$B) {
    $x = $null; $y = $null
    if (-not [version]::TryParse($A.Trim(), [ref]$x) -or -not [version]::TryParse($B, [ref]$y)) { return $null }
    return $x.CompareTo($y)
}

# Verified-model stamp store (.emerald\models.verified.json) so a corrupt pack left on disk is never trusted on re-run.
function Get-VerifiedStore([string]$File = $script:VerifiedFile) {
    $map = @{}
    if (Test-Path -LiteralPath $File) {
        try {
            $obj = [IO.File]::ReadAllText($File) | ConvertFrom-Json
            if ($obj -ne $null) {
                foreach ($p in $obj.PSObject.Properties) { $map[$p.Name] = $p.Value }
            }
        } catch { }
    }
    return $map
}

# $Check: "sha256" when the hash was compared with a pinned one, "header" when there was none to compare with.
function Save-VerifiedStamp([string]$FilePath, [string]$Sha256, [string]$Check = "sha256") {
    if (-not (Test-Path -LiteralPath $FilePath)) { return }
    $it = Get-Item -LiteralPath $FilePath
    $store = Get-VerifiedStore
    $store[$it.Name] = [ordered]@{
        size     = [int64]$it.Length
        mtimeUtc = $it.LastWriteTimeUtc.ToString("o")
        sha256   = $Sha256.ToLowerInvariant()
        check    = $Check
    }
    [void][IO.Directory]::CreateDirectory($script:StateDir)
    [IO.File]::WriteAllText($script:VerifiedFile, ($store | ConvertTo-Json -Depth 8))
}

# What a good pack of this model may be: its pinned hashes, and the one with the helper model in it.
function Get-PackHashes($Model) { return @($Model.Hashes) + @(if ($Model.Hashes.Count -gt 0 -and $Model.Helper -ne $null) { $Model.Helper.Packs | ForEach-Object { $_.Hash } }) }
# The file has the size of a pack with the helper model in it.
function Test-HasHelper([string]$FilePath, $Model) { return ($Model.Helper -ne $null -and (Test-Path -LiteralPath $FilePath -PathType Leaf) -and @($Model.Helper.Packs | ForEach-Object { $_.Size }) -contains (Get-Item -LiteralPath $FilePath).Length) }
# The file's size is the pack's (a converted pack without a pinned hash: any size a real one could have).
function Test-PackSize([string]$FilePath, $Model) {
    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) { return $false }
    $len = (Get-Item -LiteralPath $FilePath).Length
    if ($Model.Kind -eq "convert" -and $Model.Hashes.Count -eq 0) { return ($len -ge 1GB) }
    return ($len -eq $Model.Size -or (Test-HasHelper $FilePath $Model))
}

# "verified": this very file's SHA-256 matched a pinned hash; "header": only its header was checked, and the catalog
# still has no hash to compare with; "" when it has to be looked at. $NoteFile: whose notes to go by.
function Get-PackState([string]$FilePath, $Model, [string]$NoteFile = $script:VerifiedFile) {
    if (-not (Test-PackSize $FilePath $Model)) { return "" }
    $it = Get-Item -LiteralPath $FilePath
    $store = Get-VerifiedStore $NoteFile
    if (-not $store.ContainsKey($it.Name)) { return "" }
    $rec = $store[$it.Name]
    if ([int64]$rec.size -ne [int64]$it.Length) { return "" }
    if ([string]$rec.mtimeUtc -ne $it.LastWriteTimeUtc.ToString("o")) { return "" }
    if ($Model.Hashes.Count -eq 0) { return "header" }
    if ((Get-PackHashes $Model) -contains ([string]$rec.sha256).ToLowerInvariant()) { return "verified" }
    return ""
}

# SHA-256 of a large file, with a line every 15 s.
function Get-LargeFileSha256([string]$FilePath) {
    $h = New-Object Security.Cryptography.SHA256CryptoServiceProvider
    $fs = New-Object IO.FileStream($FilePath, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 4096, [IO.FileOptions]::SequentialScan)
    try {
        $buf = New-Object byte[] (8MB); $last = Get-Date; $done = [int64]0
        while (($n = $fs.Read($buf, 0, $buf.Length)) -gt 0) {
            [void]$h.TransformBlock($buf, 0, $n, $null, 0); $done += $n
            if (((Get-Date) - $last).TotalSeconds -ge 15) { $last = Get-Date; Write-Host ("      {0:N0} / {1:N0} MB" -f ($done / 1MB), ($fs.Length / 1MB)) }
        }
        [void]$h.TransformFinalBlock($buf, 0, 0)
        return ([BitConverter]::ToString($h.Hash) -replace '-', '').ToLowerInvariant()
    } finally { $fs.Close(); $h.Dispose() }
}

# Checks the 8-byte BASALTMF v2 header magic without reading the whole file. Throws when the file cannot be opened or read: that says
# nothing about what is in it (Stop-Unreadable in install-lib.ps1).
function Test-BasaltMagic([string]$FilePath) {
    $fs = [IO.File]::OpenRead($FilePath)
    try {
        $buf = New-Object byte[] 8
        return ($fs.Read($buf, 0, 8) -eq 8 -and [Text.Encoding]::ASCII.GetString($buf) -eq "BASALTMF")
    } finally { $fs.Close() }
}

# Resumable download: writes <Dest>.part, continues with an HTTP Range request after a cut-off, retries, then renames.
# -KeepPart leaves the .part name, for a file that only gets its own name once its hash is right.
# A proxy (proxy.ps1) that refuses the sign-in ends it at once: asking again does not help, and may lock the user's account.
# So does a certificate that Windows does not trust. An answer with a status of success that is not the file (Get-WrongAnswer in
# proxy.ps1) is looked at before anything is written: it is asked for once more, like after a 403, and what is here stays.
# After an attempt that brought new bytes the next one follows at once, else after 3 s, 6 s, 12 s, up to 30 s.
# -HashOut (optional hashtable): when starting from byte 0, computes SHA-256 in flight and stores it under "sha256".
# -Tries: how many attempts in a row may bring nothing.
$script:RetrySeconds = 3
function Get-Download([string]$Url, [string]$Dest, [int64]$ExpectedSize = 0, [switch]$KeepPart, [hashtable]$HashOut = $null, [int]$Tries = 8) {
    if ($script:OnFetch) { & $script:OnFetch }      # install.ps1 keeps the computer awake from the first download on
    $part = $Dest + ".part"
    $dir = Split-Path -Parent $Dest
    if ($dir) { [void][IO.Directory]::CreateDirectory($dir) }
    $have0 = [int64]0
    if (Test-Path -LiteralPath $part) {
        $have0 = (Get-Item -LiteralPath $part).Length
        if ($ExpectedSize -gt 0 -and $have0 -gt $ExpectedSize) { Remove-Item -LiteralPath $part -Force; $have0 = 0 }
    }
    $attempt = 0; $refused = 0; $best = $have0; $sha = $null; $hashed = [int64]0; $whole = $false      # $whole: ask from the first byte
    if ($HashOut -ne $null -and $have0 -eq 0) { $sha = New-Object Security.Cryptography.SHA256CryptoServiceProvider }
    $route = Get-ProxyRoute; $by = Get-ProxyName $Url
    if ($by) { Say-Do "through the proxy $by" }
    try {
        while ($true) {
            $have = [int64]0
            if (Test-Path -LiteralPath $part) { $have = (Get-Item -LiteralPath $part).Length }
            if ($ExpectedSize -gt 0 -and $have -eq $ExpectedSize) { break }
            if ($ExpectedSize -gt 0 -and $have -gt $ExpectedSize) {
                Remove-Item -LiteralPath $part -Force; $have = 0
                if ($sha -ne $null) { $sha.Dispose(); $sha = New-Object Security.Cryptography.SHA256CryptoServiceProvider; $hashed = 0 }
            }
            if ($sha -ne $null -and $have -ne $hashed) { $sha.Dispose(); $sha = $null }
            $attempt++; $last = "the connection ended early"
            $resp = $null; $fs = $null; $in = $null; $ok = $false
            try {
                $req = [Net.HttpWebRequest]::Create($Url)
                $req.UserAgent = "emerald-installer"
                $req.Timeout = 60000
                $req.ReadWriteTimeout = 60000
                if ($route -ne $null) { $req.Proxy = $route }
                if ($have -gt 0 -and -not $whole) { $req.AddRange([int64]$have) }
                $resp = $req.GetResponse(); $buf = New-Object byte[] (1MB); $n = 0; $differs = ""
                $wrong = Get-WrongAnswer $resp $have $ExpectedSize
                $blind = -not $wrong -and $ExpectedSize -gt 0 -and $resp.ContentLength -lt 0 -and [int]$resp.StatusCode -ne 206      # the whole file, or a page: its first bytes tell
                if ($blind) {
                    $in = $resp.GetResponseStream(); $start = Read-Start $in $buf $part $have $ExpectedSize; $n = $start.Count
                    if ($start.Wrong) { $wrong = Get-AnswerName $resp; if ($have -gt 0) { $differs = $part } }
                }
                if ($wrong) {
                    $refused++
                    if ($refused -ge 2) { $script:PageAnswered = $true; throw (Get-PageAdvice $wrong $differs) }
                    throw (New-Object Net.WebException "$(if (Test-PageName $wrong) { "a page of the network" } else { "something else" }) answered instead of the file: $wrong")
                }
                $refused = 0; $whole = $false
                $mode = [IO.FileMode]::Create; $skip = [int64]0      # $skip: so many bytes of the answer are here already
                if ($have -gt 0) {
                    if ([int]$resp.StatusCode -eq 206) { $mode = [IO.FileMode]::Append; Say-Do ("resuming at {0:N0} MB" -f ($have / 1MB)) }
                    elseif ($blind) { $mode = [IO.FileMode]::Append; $skip = $have; Say-Do ("the whole file comes again; going on behind the {0:N0} MB that are here" -f ($have / 1MB)) }
                    else {
                        $have = 0
                        if ($HashOut -ne $null) {
                            if ($sha -ne $null) { $sha.Dispose() }
                            $sha = New-Object Security.Cryptography.SHA256CryptoServiceProvider; $hashed = 0
                        }
                    }
                }
                $fs = New-Object IO.FileStream($part, $mode, [IO.FileAccess]::Write)
                if (-not $blind) { $in = $resp.GetResponseStream(); $n = $in.Read($buf, 0, $buf.Length) }
                $total = $have; $clock = [Diagnostics.Stopwatch]::StartNew()      # Get-Date after every 16 KB would cost more than the hash
                while ($n -gt 0) {
                    $here = 0; if ($skip -gt 0) { $here = [int][Math]::Min($skip, $n); $skip -= $here; $n -= $here }
                    $fs.Write($buf, $here, $n); $total += $n
                    if ($sha -ne $null) { [void]$sha.TransformBlock($buf, $here, $n, $null, 0); $hashed += $n }
                    if ($clock.ElapsedMilliseconds -ge 5000) {
                        $clock.Restart()
                        if ($ExpectedSize -gt 0) { Write-Host ("      {0:N0} / {1:N0} MB" -f ($total / 1MB), ($ExpectedSize / 1MB)) }
                        else { Write-Host ("      {0:N0} MB" -f ($total / 1MB)) }
                    }
                    $n = $in.Read($buf, 0, $buf.Length)
                }
                $ok = $true
            } catch [Net.WebException] {
                $r = $_.Exception.Response; $last = $_.Exception.Message
                $code = if ($r -ne $null) { [int]$r.StatusCode } else { 0 }
                if ($code -eq 407) { $script:ProxyRefused = $true; throw (Get-ProxyAdvice $Url) }
                if ($_.Exception.Status -eq [Net.WebExceptionStatus]::TrustFailure) { $script:CertRefused = $true; throw (Get-CertificateAdvice $Url) }
                if ($code -in 403, 511) { $refused++ }      # a proxy or a signed address that ran out may answer one of these: asked once more
                if ($code -eq 511 -and $refused -ge 2) { $script:PageAnswered = $true; throw (Get-PageAdvice "HTTP 511, from $($r.ResponseUri.Host)") }      # the status made for sign-in pages
                if ($code -in 401, 404, 410 -or $refused -ge 2) { throw "download refused (HTTP $code): $Url" }
                if ($code -eq 416) { $whole = $true }      # what is here stays until the whole file really comes
            } catch [IO.IOException] {
                $last = $_.Exception.Message
                if ($_.Exception.HResult -in -2147024784, -2147024857) { throw "there is no room left on $([IO.Path]::GetPathRoot((Get-RealFolder $part))): $last" }      # waiting does not help
            } finally {
                if ($in -ne $null) { $in.Close() }
                if ($fs -ne $null) { $fs.Close() }
                if ($resp -ne $null) { $resp.Close() }
            }
            if ($ok -and $ExpectedSize -le 0) { break }
            $now = [int64]0
            if (Test-Path -LiteralPath $part) { $now = (Get-Item -LiteralPath $part).Length }
            if ($now -gt $best) {      # only past high-water mark counts as progress
                $attempt = 0; $best = $now
                if ($now -ne $ExpectedSize) { Say-Warn "download interrupted ($last); retrying" }
                continue
            }
            if ($attempt -ge $Tries) { throw "download failed after $Tries attempts$(if ($by) { ", through the proxy $by" }): $Url ($last)" }
            $wait = [Math]::Min(30, $script:RetrySeconds * [Math]::Pow(2, $attempt - 1))
            Say-Warn "download interrupted ($last); retrying in $wait s"; Start-Sleep -Milliseconds ($wait * 1000)
        }
        if ($sha -ne $null -and (Test-Path -LiteralPath $part) -and $hashed -eq (Get-Item -LiteralPath $part).Length) {
            [void]$sha.TransformFinalBlock((New-Object byte[] 0), 0, 0)
            $HashOut["sha256"] = ([BitConverter]::ToString($sha.Hash) -replace '-', '').ToLowerInvariant()
        }
    } finally {
        if ($sha -ne $null) { $sha.Dispose() }
    }
    if ($KeepPart) { return }
    if (Test-Path -LiteralPath $Dest) { Remove-Item -LiteralPath $Dest -Force }
    Move-Item -LiteralPath $part -Destination $Dest
}

# ---- basalt_config.json. Read into ordered dictionaries and written by hand: ConvertTo-Json of Windows PowerShell
# turns a list of one into an object and its layout is hard to edit.
function ConvertTo-Ordered($Value) {
    if ($Value -is [Management.Automation.PSCustomObject]) {
        $o = [ordered]@{}
        foreach ($p in $Value.PSObject.Properties) { $o[$p.Name] = ConvertTo-Ordered $p.Value }
        return $o
    }
    if ($Value -is [Array]) {
        $l = New-Object System.Collections.ArrayList
        foreach ($v in $Value) { [void]$l.Add((ConvertTo-Ordered $v)) }
        return ,$l
    }
    return $Value
}
function ConvertTo-JsonString([string]$Text) {
    $b = New-Object Text.StringBuilder
    [void]$b.Append('"')
    foreach ($c in $Text.ToCharArray()) {
        switch ([int]$c) {
            34 { [void]$b.Append('\"') }
            92 { [void]$b.Append('\\') }
            10 { [void]$b.Append('\n') }
            13 { [void]$b.Append('\r') }
            9  { [void]$b.Append('\t') }
            default { if ([int]$c -lt 32) { [void]$b.Append(('\u{0:x4}' -f [int]$c)) } else { [void]$b.Append($c) } }
        }
    }
    return $b.Append('"').ToString()
}
function ConvertTo-PlainJson($Value, [string]$Indent = "") {
    if ($Value -eq $null) { return "null" }
    if ($Value -is [bool]) { if ($Value) { return "true" } else { return "false" } }
    if ($Value -is [string]) { return (ConvertTo-JsonString $Value) }
    if ($Value -is [ValueType]) { return ([IFormattable]$Value).ToString($null, [Globalization.CultureInfo]::InvariantCulture) }
    $in = $Indent + "  "; $rows = @()
    if ($Value -is [Collections.IDictionary]) {
        foreach ($k in $Value.Keys) { $rows += ("{0}{1}: {2}" -f $in, (ConvertTo-JsonString $k), (ConvertTo-PlainJson $Value[$k] $in)) }
        if ($rows.Count -eq 0) { return "{}" }
        return "{`r`n" + ($rows -join ",`r`n") + "`r`n$Indent}"
    }
    $flat = $true
    foreach ($v in $Value) { if ($v -is [Collections.IEnumerable] -and $v -isnot [string]) { $flat = $false } }
    foreach ($v in $Value) { $rows += (ConvertTo-PlainJson $v $in) }
    if ($rows.Count -eq 0) { return "[]" }
    if ($flat) { return "[" + ($rows -join ", ") + "]" }
    return "[`r`n$in" + ($rows -join ",`r`n$in") + "`r`n$Indent]"
}
# The config file as ordered dictionaries, its setting names spelled the one way (max_context and --max-context ->
# max-context, as the server reads them: config_name in serve\config.py). Throws when it is not a config of this format.
function Read-Config([string]$Path) {
    # the server takes // comments (serve\util\config_json.py), ConvertFrom-Json does not
    $c = ConvertTo-Ordered ([regex]::Replace([IO.File]::ReadAllText($Path), '("(?:[^"\\]|\\.)*")|//[^\n]*', '$1') | ConvertFrom-Json)
    if ($c -isnot [Collections.IDictionary] -or -not $c.Contains("models")) { throw 'it has no "models" list' }
    if ($c["models"] -is [Collections.IDictionary]) { throw '"models" is not a list' }
    $fix = { param($d) $o = [ordered]@{}; if ($d -ne $null) { foreach ($k in $d.Keys) { $o[($k.Trim().ToLowerInvariant().Replace("_", "-") -replace "^--", "")] = $d[$k] } }; return $o }
    $list = New-Object System.Collections.ArrayList
    foreach ($e in $c["models"]) {
        if ($e -isnot [Collections.IDictionary] -or -not ($e["model"] -or $e["base"])) { throw 'an entry of "models" names no model file' }      # "base": an adapter (docs/configuration/adapters.md)
        [void]$list.Add((& $fix $e))
    }
    $c["models"] = $list
    foreach ($s in "engine", "server") {
        if ($c.Contains($s) -and $c[$s] -isnot [Collections.IDictionary]) { throw "`"$s`" is not a group of settings" }
        $c[$s] = & $fix $c[$s]
    }
    return $c
}
function Resolve-ModelPath([string]$ModelValue) {
    if ($ModelValue.StartsWith("~")) { $ModelValue = $env:USERPROFILE + $ModelValue.Substring(1) }
    if ([IO.Path]::IsPathRooted($ModelValue)) { return [IO.Path]::GetFullPath($ModelValue) }
    return [IO.Path]::GetFullPath((Join-Path $script:EmeraldRoot $ModelValue))
}
# The address clients on this computer reach the server at, from a server dict or config file (default port 8080). A server on
# "::" answers IPv6 alone on Windows.
function Format-ServerAddress($Srv) {
    $hostName = "127.0.0.1"; $port = $script:DefaultPort
    if ($Srv -ne $null) {
        $port = Get-PortNumber $Srv["port"] $script:DefaultPort
        $h = [string]$Srv["host"]
        if ($h -in "::", "::1") { $hostName = "[::1]" }
        elseif ($h -and $h -notin "0.0.0.0", "localhost") { $hostName = if ($h.Contains(":")) { "[$h]" } else { $h } }
    }
    return "http://${hostName}:$port"
}
function Get-ServerAddress([string]$ConfigPath) {
    try { return (Format-ServerAddress (Read-Config $ConfigPath)["server"]) } catch { return "http://127.0.0.1:$($script:DefaultPort)" }
}

# ---- the port. Whether the server can listen is tried the way it does it (serve/handler.py: its own address, for itself alone).
function Get-ListenAddress([string]$HostName) {
    if (-not $HostName) { $HostName = "127.0.0.1" }
    if ($HostName -eq "0.0.0.0") { return [Net.IPAddress]::Any }
    if ($HostName -eq "::") { return [Net.IPAddress]::IPv6Any }
    $a = $null
    if ([Net.IPAddress]::TryParse($HostName, [ref]$a)) { return $a }
    try { return @([Net.Dns]::GetHostAddresses($HostName) | Sort-Object { $_.AddressFamily -ne "InterNetwork" })[0] } catch { return $null }
}
# $true when something else has the port, or Windows keeps it to itself. A wrong address is not the port's fault: $false.
function Test-PortTaken([string]$HostName, [int]$Number) {
    $a = Get-ListenAddress $HostName
    if ($a -eq $null) { return $false }
    $l = $null
    try {
        $l = New-Object Net.Sockets.TcpListener($a, $Number)
        $l.ExclusiveAddressUse = $true
        $l.Start()
        return $false
    } catch {
        $e = $_.Exception.GetBaseException()
        return ($e -is [Net.Sockets.SocketException] -and [string]$e.SocketErrorCode -in "AddressAlreadyInUse", "AccessDenied")
    } finally { if ($l -ne $null) { $l.Stop() } }
}
# Whether process $Id is this folder's server: the recorded one, or it or a parent of it runs this folder's basalt.exe or
# Python (the port is held by a child of basalt.exe).
function Test-OurProcess([int]$Id) {
    $our = Get-OurServer
    $mine = (Join-Path $script:EmeraldRoot "bin\basalt.exe"), (Join-Path $script:EmeraldRoot ".venv\Scripts\python.exe")
    for ($i = 0; $i -lt 5 -and $Id -gt 0; $i++) {
        if ($our -ne $null -and $Id -eq $our.Id) { return $true }
        $p = $null; try { $p = Get-CimInstance Win32_Process -Filter "ProcessId=$Id" -ErrorAction Stop } catch { }
        if ($p -eq $null) { return $false }
        if ($mine -contains $p.ExecutablePath) { return $true }
        $Id = [int]$p.ParentProcessId
    }
    return $false
}
# Who keeps Emerald from this port, in words; $null when nothing does, or it is this folder's own server. -Any: also a program
# that only shares the port. On Windows one that listens on every address leaves 127.0.0.1 free for Emerald, which then takes
# that program's place there.
function Get-PortUser([string]$HostName, [int]$Number, [switch]$Any) {
    $taken = Test-PortTaken $HostName $Number
    # Somebody may have it for a moment only: another check like this one, or a program that is just ending.
    for ($i = 0; $taken -and $i -lt 3; $i++) { Start-Sleep -Milliseconds 200; $taken = Test-PortTaken $HostName $Number }
    if (-not $taken -and -not $Any) { return $null }
    # A socket with no peer, not one in the state Listen: Windows build 28000 reports a listener's state as one thing or another.
    $ids = @()
    try { $ids = @(Get-NetTCPConnection -LocalPort $Number -ErrorAction Stop | Where-Object { $_.RemotePort -eq 0 -and $_.OwningProcess -gt 0 } | ForEach-Object { [int]$_.OwningProcess } | Select-Object -Unique) } catch { }
    foreach ($id in $ids) { if (Test-OurProcess $id) { return $null } }
    if ($ids.Count -eq 0) {
        if (-not $taken) { return $null }
        return "another program that Windows does not name (or Windows keeps the port to itself)"
    }
    $name = [string](Get-Process -Id $ids[0] -ErrorAction SilentlyContinue).ProcessName
    $who = if ($name) { "$name (pid $($ids[0]))" } else { "the program with pid $($ids[0])" }
    try {
        $at = Format-ServerAddress @{ host = $HostName; port = $Number }
        if ((Invoke-RestMethod -UseBasicParsing -TimeoutSec 2 "$at/health").service -eq "basalt") { return "another Emerald server, $who" }
    } catch { }
    return $who
}
# The first of the twenty ports above $Number that can be listened on, leaving out $Not; 0 when none can.
function Find-FreePort([string]$HostName, [int]$Number, [int]$Not = 0, [switch]$Any) {
    for ($n = $Number + 1; $n -le [Math]::Min($Number + 20, 65535); $n++) {
        if ($n -ne $Not -and -not (Test-PortTaken $HostName $n) -and (Get-PortUser $HostName $n -Any:$Any) -eq $null) { return $n }
    }
    return 0
}
# For start-emerald.ps1 after a start that failed: says so when another program has a port of the configuration, and what to do.
function Show-PortHelp([string]$ConfigPath) {
    $srv = $null; try { $srv = (Read-Config $ConfigPath)["server"] } catch { return }
    $hostName = "127.0.0.1"; $port = $script:DefaultPort
    if ($srv -ne $null -and $srv["host"]) { $hostName = [string]$srv["host"] }
    if ($srv -ne $null) { $port = Get-PortNumber $srv["port"] $script:DefaultPort }
    $web = if ($srv -ne $null) { Get-PortNumber $srv["web-port"] 0 } else { 0 }
    $all = @(@{ Key = "port"; Number = $port; Host = $hostName; Other = $web })
    if ($web) { $all += @{ Key = "web-port"; Number = $web; Host = $(if ($srv["web-host"]) { [string]$srv["web-host"] } else { "127.0.0.1" }); Other = $port } }
    foreach ($c in $all) {
        $user = Get-PortUser $c.Host $c.Number
        if ($user -eq $null) { continue }
        $free = Find-FreePort $c.Host $c.Number $c.Other
        $to = if ($free) { $free } else { "another number" }
        Write-Host ""
        Write-Host "Emerald did not start: port $($c.Number) is used by $user." -ForegroundColor Yellow
        Write-Host "Do one of these, then click 'Start Emerald' again:"
        Write-Host "  - Close that program."
        Write-Host "  - Or open $ConfigPath in Notepad, and under `"server`" set `"$($c.Key)`": $to. Save the file."
        if ($c.Key -eq "port" -and $free -and (Split-Path -Leaf $ConfigPath) -eq "basalt_config.json") {
            Write-Host "  - Or run this in Terminal: $(Get-InstallCommand "-SkipModel -Port $free")"
        }
    }
}

# ---- deskdive.toml: one key of one [section], in place; everything else in the file stays as it is.
function Get-TomlValue([string]$Text, [string]$Section, [string]$Key) {
    $in = $false
    foreach ($l in ($Text -split "`r?`n")) {
        if ($l -match '^\s*\[([^\]]+)\]') { $in = ($Matches[1].Trim() -eq $Section); continue }
        if ($in -and $l -match ('^\s*' + [regex]::Escape($Key) + '\s*=\s*("([^"]*)"|[^#]*?)\s*(#.*)?$')) {
            if ($Matches[2] -ne $null) { return $Matches[2] } else { return $Matches[1] }
        }
    }
    return $null
}
# $Literal is TOML as written ('"text"', '120'); $null removes the key.
function Set-TomlValue([string]$Text, [string]$Section, [string]$Key, $Literal) {
    $lines = New-Object System.Collections.ArrayList
    foreach ($l in ($Text -split "`r?`n")) { [void]$lines.Add($l) }
    $start = -1; $end = $lines.Count; $at = -1
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^\s*\[([^\]]+)\]') {
            if ($start -ge 0) { $end = $i; break }
            if ($Matches[1].Trim() -eq $Section) { $start = $i }
        } elseif ($start -ge 0 -and $at -lt 0 -and $lines[$i] -match ('^\s*' + [regex]::Escape($Key) + '\s*=')) { $at = $i }
    }
    if ($Literal -eq $null) {
        if ($at -ge 0) { $lines.RemoveAt($at) }
    } elseif ($at -ge 0) {
        $note = if ($lines[$at] -match '=\s*(?:"[^"]*"|[^"#]*?)(\s*#.*)$') { $Matches[1] } else { "" }
        $lines[$at] = "$Key = $Literal$note"
    } elseif ($start -ge 0) {
        while ($end -gt $start + 1 -and -not ([string]$lines[$end - 1]).Trim()) { $end-- }
        $lines.Insert($end, "$Key = $Literal")
    } else {
        foreach ($l in "", "[$Section]", "$Key = $Literal") { [void]$lines.Add($l) }
    }
    return ($lines -join "`r`n")
}
# Whether deskdive.toml's address $Now becomes $Want, the one of basalt_config.json: when it is one on this computer or the last
# one these scripts wrote. Any other was written by hand and stays; so does "localhost" where it reaches the same server.
$script:DeskDiveAddressFile = Join-Path $script:StateDir "deskdive-address.txt"
function Test-FollowsConfig([string]$Now, [string]$Want) {
    if ($Now.TrimEnd("/") -ieq $Want) { return $false }
    if ((Test-Path -LiteralPath $script:DeskDiveAddressFile) -and [IO.File]::ReadAllText($script:DeskDiveAddressFile).Trim() -ieq $Now) { return $true }
    if ($Now -notmatch '^http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?/v1/?$') { return $false }
    return -not ($Matches[1] -ieq "localhost" -and $Want -match ('^http://(127\.0\.0\.1|\[::1\])' + $Matches[2] + '/v1$'))
}
function Save-DeskDiveAddress([string]$Address) {
    [void][IO.Directory]::CreateDirectory($script:StateDir)
    [IO.File]::WriteAllText($script:DeskDiveAddressFile, $Address)
}
# Copies a file to <name>.bak-<time> before it is replaced or removed; returns the copy's name.
function Backup-File([string]$Path) {
    $base = $Path + ".bak-" + (Get-Date -Format "yyyyMMdd-HHmmss"); $to = $base; $n = 1
    while (Test-Path -LiteralPath $to) { $n++; $to = "$base-$n" }
    Copy-Item -LiteralPath $Path -Destination $to
    return (Split-Path -Leaf $to)
}

# What Windows starts at sign-in: the shortcuts in this folder. A test has its own.
function Get-StartupFolder { return [Environment]::GetFolderPath("Startup", "DoNotVerify") }
# Whether the user switched one of them off (Settings > Apps > Startup, or the Task Manager): the first byte is then odd.
function Test-StartupOff([string]$Name) {
    $v = (Get-ItemProperty -LiteralPath "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder" -ErrorAction SilentlyContinue).$Name
    return ($v -is [byte[]] -and $v.Length -gt 0 -and [bool]($v[0] -band 1))
}
function Get-StateInfo {
    if (Test-Path -LiteralPath $script:StateFile) {
        try { return ([IO.File]::ReadAllText($script:StateFile) | ConvertFrom-Json) } catch { }      # UTF-8, which Get-Content is not here
    }
    return $null
}

# Deletes a file or an empty folder (-Recurse: with all in it) that somebody else may hold open for a moment, as Windows does
# with a new shortcut, or may delete at the same time, as Emerald's other window does with the pid file. Tries for $Seconds and
# never stops the script: returns "" when it is gone, else why it is not.
function Remove-Held([string]$Path, [switch]$Recurse, [double]$Seconds = 3) {
    $until = [DateTime]::UtcNow.AddSeconds($Seconds); $why = ""
    while (Test-Path -LiteralPath $Path) {
        try {
            if ($Recurse -or -not [IO.Directory]::Exists($Path)) { Remove-Item -LiteralPath $Path -Recurse:$Recurse -Force -ErrorAction Stop } else { [IO.Directory]::Delete($Path) }
        } catch { $why = $_.Exception.Message }
        if (-not (Test-Path -LiteralPath $Path)) { break }
        if ([DateTime]::UtcNow -ge $until) { return $(if ($why) { $why } else { "It is still there." }) }
        Start-Sleep -Milliseconds 200
    }
    return ""
}

# Returns the running server's process when the pid file names a live basalt.exe from THIS folder, else $null.
function Get-OurServer {
    if (-not (Test-Path -LiteralPath $script:PidFile)) { return $null }
    try { $txt = [IO.File]::ReadAllText($script:PidFile).Trim() } catch { return $null }      # deleted meanwhile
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

# The folders with encoded pictures that servers left in the temp folder because they were ended at once, as Stop Emerald and a
# closed window do. The same rule as at the server's start (serve\engine\workdir.py): a server holds server.lock open in its
# folder while it lives, so who gets that file alone knows that the server has ended. A folder without the file is of 1.3.0 or
# older and goes after three days without a write. Never through a link, never another name, never a folder with anything in it
# but the files a server makes (a user may have a folder basalt-vision-pictures). A folder still held is tried again for
# $WaitSeconds, since a server just ended lets go a moment later. Returns the sentence to print, "" when nothing was removed;
# never stops the script.
function Remove-OldPictures([double]$WaitSeconds = 0, [switch]$DryRun) {
    $folders = 0; $bytes = [int64]0
    try {
        # the first of these that is there is the server's (Python's order)
        $temp = @($env:TMPDIR, $env:TEMP, $env:TMP, [IO.Path]::GetTempPath()) | Where-Object { $_ -and [IO.Directory]::Exists($_) } | Select-Object -First 1
        $temp = [IO.Path]::GetFullPath($temp)      # with backslashes, as the names below have them
        $until = [DateTime]::UtcNow.AddSeconds($WaitSeconds)
        foreach ($d in [IO.Directory]::GetDirectories($temp, "basalt-vision-*")) {
            if ([IO.Path]::GetFileName($d) -cnotmatch '\Abasalt-vision-[a-z0-9_]{8}\z') { continue }
            $lock = Join-Path $d "server.lock"; $claim = $null
            try {
                $all = @($d) + @([IO.Directory]::GetFileSystemEntries($d))
                if (@($all | Where-Object { [IO.File]::GetAttributes($_) -band [IO.FileAttributes]::ReparsePoint }).Count -gt 0) { continue }
                $files = @($all | Select-Object -Skip 1)
                if (@($files | Where-Object { [IO.Directory]::Exists($_) -or ($_ -ne $lock -and [IO.Path]::GetExtension($_) -cnotin ".sve", ".img", ".part", ".vid") }).Count -gt 0) { continue }
                if ($files -contains $lock) {
                    while ($claim -eq $null) {
                        try { $claim = New-Object IO.FileStream($lock, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None) }
                        catch { if ([DateTime]::UtcNow -ge $until -or -not [IO.File]::Exists($lock)) { break }; Start-Sleep -Milliseconds 200 }
                    }
                    if ($claim -eq $null) { continue }
                } elseif (@($all | Where-Object { [IO.File]::GetLastWriteTimeUtc($_) -gt [DateTime]::UtcNow.AddDays(-3) }).Count -gt 0) { continue }
                $size = [int64]0; $left = $false
                foreach ($f in $files) {
                    if ($f -eq $lock) { continue }
                    try { $n = (New-Object IO.FileInfo($f)).Length; if (-not $DryRun) { [IO.File]::Delete($f) }; $size += $n } catch { $left = $true }
                }
                if ($claim -ne $null) { $claim.Close(); $claim = $null }
                if ($left) { continue }                       # the lock file stays, so the next start or stop finds the folder again
                if (-not $DryRun) { [IO.File]::Delete($lock); [IO.Directory]::Delete($d) }      # the folder only when it is empty
                $folders++; $bytes += $size
            } catch { } finally { if ($claim -ne $null) { $claim.Close() } }
        }
    } catch { }
    if ($folders -eq 0) { return "" }
    return "{0} folder{1} with encoded pictures in the temp folder, {2:N1} MB" -f $folders, $(if ($folders -gt 1) { "s" } else { "" }), ($bytes / 1MB)
}
