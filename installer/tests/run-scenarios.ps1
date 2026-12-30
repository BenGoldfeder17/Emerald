# run-scenarios.ps1 - runs the installer through scripted scenarios on a scratch copy of a release tree and checks the
# files it writes and the text it prints. Windows PowerShell 5.1. No model is loaded and nothing large is downloaded:
# packs are valid miniatures without weights (make_packs.py) or sparse files of the real size, and a local stub answers
# for Hugging Face.
#
#   run-scenarios.ps1 -Tree <release zip or unzipped folder> -Work <scratch folder>
#
#   -InstallerDir  the installer scripts to test (default: the ones beside this folder); they replace the tree's own
#   -Only          only the scenarios whose name matches one of these patterns
#   -CublasDir     a folder with the two cuBLAS DLLs, when the tree has none (else 2 MB stand-ins are used)
#   -StubEngine    use a stand-in for basalt.exe (fast; `doctor` and `config check` then prove nothing)
#   -KeepWork      leave the scratch folder
#
# The scratch copy is changed in five ways: Windows' Startup folder becomes one in the scratch folder, Hugging Face's
# address becomes the stub's, a download that was cut off waits less before the next try, the model catalog gets the
# placeholders' sizes and hashes unless a scenario asks for the real ones, and a scenario can change what the installer finds out about the computer (Install-On in scenarios-computer.ps1). The installer itself has no test hook.
# Exit code: 0 when every check passed, 1 when one failed, 2 when the test could not run.
param(
    [Parameter(Mandatory = $true)][string]$Tree,
    [Parameter(Mandatory = $true)][string]$Work,
    [string]$InstallerDir = "",
    [string[]]$Only = @(),
    [string]$CublasDir = "",
    [string]$StartMenuName = "Emerald installer lane test",
    [int]$StubPort = 18092,
    [switch]$StubEngine,
    [switch]$KeepWork
)
$ErrorActionPreference = "Stop"
if (-not $InstallerDir) { $InstallerDir = Split-Path -Parent $PSScriptRoot }
$InstallerDir = (Resolve-Path -LiteralPath $InstallerDir).Path
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($StartMenuName -ieq "Emerald") { Write-Host "Refusing to use the real Start Menu folder."; exit 2 }
$psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$programs = [Environment]::GetFolderPath("Programs")
$menuDir = Join-Path $programs $StartMenuName
if (Test-Path -LiteralPath $menuDir) { Write-Host "A Start Menu folder '$StartMenuName' already exists; remove it or pass -StartMenuName."; exit 2 }

# ------------------------------------------------------------------ the scratch folder
$marker = Join-Path $Work ".emerald-scenarios"
if (Test-Path -LiteralPath $Work) {
    if (-not (Test-Path -LiteralPath $marker) -and @(Get-ChildItem -LiteralPath $Work -Force).Count -gt 0) {
        Write-Host "$Work exists and is not a scratch folder of this test."; exit 2
    }
    if (Test-Path -LiteralPath $marker) { Remove-Item -LiteralPath $Work -Recurse -Force }
}
New-Item -ItemType Directory -Force $Work | Out-Null
[IO.File]::WriteAllText($marker, "")
$Work = (Resolve-Path -LiteralPath $Work).Path
$out = Join-Path $Work "out"; $packs = Join-Path $Work "packs"; $serveDir = Join-Path $Work "hub"; $logs = Join-Path $Work "logs"
$startupDir = Join-Path $Work "startup"      # stands in for Windows' Startup folder
foreach ($d in $out, $packs, $serveDir, $logs, $startupDir) { New-Item -ItemType Directory -Force $d | Out-Null }

if ((Test-Path -LiteralPath $Tree -PathType Leaf)) {
    Expand-Archive -LiteralPath $Tree -DestinationPath (Join-Path $Work "zip")
    $src = (Get-ChildItem -LiteralPath (Join-Path $Work "zip") -Directory | Select-Object -First 1).FullName
} else { $src = (Resolve-Path -LiteralPath $Tree).Path }

# the scripts delete what servers left in the temp folder: here in one of the test's own, never in the user's
$env:TMPDIR = ""; $env:TEMP = $env:TMP = Join-Path $Work "temp"; New-Item -ItemType Directory -Force $env:TEMP | Out-Null

function New-HardLinkOrCopy([string]$From, [string]$To) {
    if ([IO.Path]::GetPathRoot($From) -ieq [IO.Path]::GetPathRoot($To)) { New-Item -ItemType HardLink -Path $To -Target $From | Out-Null }
    else { Copy-Item -LiteralPath $From -Destination $To }
}

# ------------------------------------------------------------------ placeholders
$names = [ordered]@{
    "qwen4"             = "Qwen4-35B-A3B-NVFP4.basalt"
    "qwen4-abliterated" = "Qwen4-35B-A3B-abliterated-NVFP4.basalt"
    "muse"              = "Muse-Glimmer-1.5-30B-NVFP4.basalt"
    "mistral5"          = "Mistral-5-Nano-Preview-MXFP4.basalt"
    "cascade3"          = "Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt"
}
$alias = @{
    "qwen4" = "Qwen4-35B-A3B"; "qwen4-abliterated" = "Qwen4-35B-A3B-abliterated"; "muse" = "Muse-Glimmer-1.5-30B"
    "mistral5" = "Mistral-5-Nano-Preview"; "cascade3" = "Nemotron-Labs-Cascade-3-30B-A3B"
}
$realSize = @{ "qwen4" = 34384266513; "qwen4-abliterated" = 34384266513; "muse" = 19307681408; "mistral5" = 59214119810; "cascade3" = 19706309633 }

$packBytes = 6000000
function New-Pack([string]$Path, [string]$Text, [int]$Bytes = $packBytes) {     # the magic and other content: a wrong pack
    $b = New-Object byte[] $Bytes
    $h = [Text.Encoding]::ASCII.GetBytes("BASALTMF" + $Text)
    [Array]::Copy($h, $b, $h.Length)
    [IO.File]::WriteAllBytes($Path, $b)
}
function New-SparsePack([string]$Path, [int64]$Bytes) {
    New-Item -ItemType Directory -Force (Split-Path -Parent $Path) | Out-Null
    [IO.File]::WriteAllText($Path, "")
    & fsutil sparse setflag "$Path" | Out-Null
    $fs = [IO.File]::OpenWrite($Path)
    try { $fs.SetLength($Bytes); $h = [Text.Encoding]::ASCII.GetBytes("BASALTMF"); $fs.Write($h, 0, 8) } finally { $fs.Close() }
}
& uv run --no-project python -I (Join-Path $PSScriptRoot "make_packs.py") $src $packs $packBytes
if ($LASTEXITCODE -ne 0) { Write-Host "the miniature packs could not be made"; exit 2 }
$c3 = Join-Path $packs $names["cascade3"]     # a converted pack without a pinned hash has to be 1 GB or more
& fsutil sparse setflag "$c3" | Out-Null
$fs = [IO.File]::OpenWrite($c3); try { $fs.SetLength(1181116006) } finally { $fs.Close() }
[IO.File]::WriteAllText((Join-Path $packs ($names["qwen4"] + ".ngram")), "table of qwen4")
$sha = @{}; foreach ($k in $names.Keys) { $sha[$k] = (Get-FileHash -LiteralPath (Join-Path $packs $names[$k])).Hash.ToLower() }
# the stub's delta "patch" is the finished pack, and its script copies it; like the real one it hashes the result and prints its path
$deltaBin = Join-Path $Work "basalt-p3-delta.bin"; $deltaPy = Join-Path $Work "apply_basalt_delta.py"
Copy-Item -LiteralPath (Join-Path $packs $names["qwen4-abliterated"]) -Destination $deltaBin
[IO.File]::WriteAllText($deltaPy, "import hashlib, shutil, sys`na = dict(zip(sys.argv[1::2], sys.argv[2::2]))`nshutil.copyfile(a['--patch'], a['--dst'])`nh = hashlib.sha256()`nh.update(open(a['--dst'], 'rb').read())`nprint('reconstructed_sha256=' + h.hexdigest())`nprint('dst_path=' + a['--dst'])`n")
$deltaPySha = (Get-FileHash -LiteralPath $deltaPy).Hash.ToLower()

$catalogPatch = @"

# ---- appended by run-scenarios.ps1 to this scratch copy only
if (`$env:EMERALD_TEST_SIZES -ne "real") {
    foreach (`$m in `$script:ModelCatalog) {
        if (`$m.Key -eq "qwen4")    { `$m.Size = [int64]$packBytes; `$m.Hashes = @("$($sha['qwen4'])") }
        if (`$m.Key -eq "muse")     { `$m.Size = [int64]$packBytes; `$m.Hashes = @("$($sha['muse'])") }
        if (`$m.Key -eq "mistral5") { `$m.Size = [int64]$packBytes; `$m.Hashes = @("$($sha['mistral5'])") }
        if (`$m.Key -eq "cascade3") {
            `$m.Size = [int64]1181116006; `$m.Hashes = @()
            if (`$env:EMERALD_TEST_CASCADE_HASH) { `$m.Hashes = @(`$env:EMERALD_TEST_CASCADE_HASH) }
            `$m.Helper = `$null      # scenarios-helper.ps1 has a small one
        }
        if (`$m.Key -eq "qwen4-abliterated") {
            `$m.Size = [int64]$packBytes; `$m.Hashes = @("$($sha['qwen4-abliterated'])"); `$m.DeltaSize = [int64]$packBytes
            `$m.DeltaHash = "$($sha['qwen4-abliterated'])"; `$m.DeltaBaseHash = "$($sha['qwen4'])"; `$m.DeltaScriptHash = "$deltaPySha"
        }
    }
}
`$script:RetrySeconds = 0.2      # the pauses between two tries of a download; download-waits looks at the real ones
if (`$env:EMERALD_TEST_HELPER) { . ([scriptblock]::Create([IO.File]::ReadAllText(`$env:EMERALD_TEST_HELPER))) }      # scenarios-helper.ps1
if (`$env:EMERALD_TEST_PORT) { `$script:DefaultPort = [int]`$env:EMERALD_TEST_PORT }      # scenarios-port.ps1
if (`$env:EMERALD_TEST_SAC) { function Get-SmartAppControl { return [int]`$env:EMERALD_TEST_SAC } }      # scenarios-signing.ps1
function Get-StartupFolder { return '$($startupDir.Replace("'", "''"))' }      # never this user's own one
function Test-StartupOff { return (Test-Path -LiteralPath '$($startupDir.Replace("'", "''"))\switched-off') }      # scenarios-shortcuts.ps1
`$script:hostFacts = `${function:Get-ComputerFacts}      # whatever this drive has free: a full one, where 8 GiB stay the size
function Get-ComputerFacts { `$f = & `$script:hostFacts; `$f.CacheFreeBytes = [int64](50GB); return `$f }
if (`$env:EMERALD_TEST_FACTS) {     # Install-On (scenarios-computer.ps1): what the installer finds out about this computer, changed
    `$script:realFacts = `${function:Get-ComputerFacts}
    `$script:changeFacts = [scriptblock]::Create([IO.File]::ReadAllText(`$env:EMERALD_TEST_FACTS))
    function Get-ComputerFacts { `$f = & `$script:realFacts; & `$script:changeFacts `$f | Out-Null; return `$f }
}
"@

# ------------------------------------------------------------------ building a tree
function New-Tree([string]$Path) {
    New-Item -ItemType Directory -Force $Path | Out-Null
    foreach ($it in Get-ChildItem -LiteralPath $src -Force) {
        if ($it.Name -in ".venv", "models", ".emerald", "bin", "installer") { continue }
        Copy-Item -LiteralPath $it.FullName -Destination $Path -Recurse -Force
    }
    $b = Join-Path $Path "bin"; New-Item -ItemType Directory -Force $b | Out-Null
    foreach ($f in Get-ChildItem -LiteralPath (Join-Path $src "bin") -File) {
        if ($StubEngine -and $f.Name -ieq "basalt.exe") { Copy-Item -LiteralPath $script:stubExe -Destination (Join-Path $b "basalt.exe"); continue }
        New-HardLinkOrCopy $f.FullName (Join-Path $b $f.Name)
    }
    foreach ($d in "cublas64_13.dll", "cublasLt64_13.dll") {
        $t = Join-Path $b $d
        if (Test-Path -LiteralPath $t) { continue }
        if ($CublasDir) { New-HardLinkOrCopy (Join-Path (Resolve-Path -LiteralPath $CublasDir).Path $d) $t }
        else { [IO.File]::WriteAllBytes($t, (New-Object byte[] 2000000)) }
    }
    $i = Join-Path $Path "installer"; New-Item -ItemType Directory -Force $i | Out-Null
    foreach ($f in Get-ChildItem -LiteralPath $InstallerDir -File) { Copy-Item -LiteralPath $f.FullName -Destination $i }
    foreach ($n in "install.ps1", "common.ps1", "install-awake.ps1") {
        $p = Join-Path $i $n
        if (-not (Test-Path -LiteralPath $p)) { continue }      # scripts from before install-awake.ps1
        $t = [IO.File]::ReadAllText($p).Replace("https://huggingface.co", "http://127.0.0.1:$StubPort")
        if ($n -eq "common.ps1") { $t += $catalogPatch } elseif ($n -eq "install-awake.ps1") { $t += $script:awakeStandIn }
        [IO.File]::WriteAllText($p, $t)
    }
}

# ------------------------------------------------------------------ running things
$script:root = Join-Path $Work "tree"
$script:runNo = 0
function Start-Script([string]$Script, [string[]]$ArgList, [string[]]$Answers, [hashtable]$Env) {
    $script:runNo++
    $base = Join-Path $out ("{0:000}" -f $script:runNo)
    [IO.File]::WriteAllText("$base.in", (($Answers -join "`r`n") + "`r`n"))
    $line = "-NoProfile -ExecutionPolicy Bypass -File `"$Script`""
    foreach ($a in $ArgList) { $line += " " + $(if ($a -match '[\s()]') { "`"$a`"" } else { $a }) }
    [IO.File]::WriteAllText("$base.cmd", $line)
    $old = @{}
    $all = @{ HF_ENDPOINT = "http://127.0.0.1:$StubPort"; EMERALD_TEST_SIZES = ""; EMERALD_TEST_CASCADE_HASH = ""; EMERALD_TEST_FACTS = ""; EMERALD_TEST_ENGINE = ""; EMERALD_TEST_PORT = ""; EMERALD_TEST_SAC = ""; EMERALD_TEST_HELPER = ""; EMERALD_TEST_CONVERT = "" }
    foreach ($k in $Env.Keys) { $all[$k] = $Env[$k] }
    foreach ($k in $all.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $all[$k]) }
    try {
        $p = Start-Process -FilePath $psExe -ArgumentList $line -WindowStyle Hidden -PassThru `
            -RedirectStandardInput "$base.in" -RedirectStandardOutput "$base.txt" -RedirectStandardError "$base.err"
        $null = $p.Handle
    } finally { foreach ($k in $old.Keys) { [Environment]::SetEnvironmentVariable($k, $old[$k]) } }
    return @{ Process = $p; Base = $base }
}
function Read-Shared([string]$Path) {
    $fs = New-Object IO.FileStream($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite)
    try { return (New-Object IO.StreamReader($fs)).ReadToEnd() } finally { $fs.Close() }
}
function Invoke-Script([string]$Script, [string[]]$ArgList = @(), [string[]]$Answers = @(), [hashtable]$Env = @{}, [int]$Seconds = 240) {
    $r = Start-Script $Script $ArgList $Answers $Env
    if (-not $r.Process.WaitForExit($Seconds * 1000)) {
        & taskkill.exe /PID $r.Process.Id /T /F | Out-Null
        throw "timed out after $Seconds s: $Script $($ArgList -join ' ') (see $($r.Base).txt)"
    }
    $r.Process.WaitForExit()
    $script:text = (Read-Shared "$($r.Base).txt") + (Read-Shared "$($r.Base).err")
    $script:code = $r.Process.ExitCode
}
# one run of the installer; -Models etc. go in $ArgList, typed answers in $Answers
function Install([string[]]$ArgList = @(), [string[]]$Answers = @(), [hashtable]$Env = @{}, [int]$Seconds = 240) {
    Invoke-Script (Join-Path $script:root "installer\install.ps1") ($ArgList + @("-StartMenuName", $StartMenuName)) $Answers $Env $Seconds
}
# the same from a PowerShell prompt, where the script has a scope of its own (-File runs it in the global one)
function Install-FromPrompt([string[]]$ArgList) {
    $script:runNo++
    $o = Join-Path $out ("{0:000}.txt" -f $script:runNo)
    $line = "& '$((Join-Path $script:root 'installer\install.ps1').Replace("'", "''"))' $($ArgList -join ' ') -StartMenuName '$StartMenuName'; exit `$LASTEXITCODE"
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($line))
    & cmd.exe /c "`"$psExe`" -NoProfile -ExecutionPolicy Bypass -EncodedCommand $enc > `"$o`" 2>&1 < nul"
    $script:code = $LASTEXITCODE; $script:text = [IO.File]::ReadAllText($o)
}
# puts a config in place as if the installer had never run here
function Set-UnrecordedCfg($Cfg) {
    foreach ($f in "basalt_config.generated.json", "install.json") { $p = Join-Path $script:root ".emerald\$f"; if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
    if ($Cfg -is [string]) { Copy-Item -LiteralPath (Join-Path $src $Cfg) -Destination (& $cfgFile) } else { [IO.File]::WriteAllText((& $cfgFile), ($Cfg | ConvertTo-Json -Depth 8)) }
}
$cfgFile = { Join-Path $script:root "basalt_config.json" }
$shippedFile = Join-Path $InstallerDir "basalt_config.shipped.json"      # the Qwen4 preset, which archives before 1.3.2 held as basalt_config.json
function Copy-Shipped { Copy-Item -LiteralPath $shippedFile -Destination (& $cfgFile) -Force }
$tomlFile = { Join-Path $script:root "deskdive.toml" }
function Get-Cfg { return ([IO.File]::ReadAllText((& $cfgFile)) | ConvertFrom-Json) }
function Get-Entry([string]$Key) { return @((Get-Cfg).models | Where-Object { (Split-Path -Leaf $_.model) -eq $names[$Key] })[0] }
function Get-Aliases { return ((Get-Cfg).models | ForEach-Object { $_.alias }) -join "," }
function Get-Toml { $p = & $tomlFile; if (Test-Path -LiteralPath $p) { return [IO.File]::ReadAllText($p) } else { return "" } }
function Get-Baks([string]$Of = "basalt_config.json") { return @(Get-ChildItem -LiteralPath $script:root -Filter "$Of.bak-*" -File) }
function Test-Pack([string]$Key, [string]$Suffix = "") { return (Test-Path -LiteralPath (Join-Path $script:root ("models\" + $names[$Key] + $Suffix))) }
function Test-Link([string]$Name) { return (Test-Path -LiteralPath (Join-Path $menuDir "$Name.lnk")) }
function Edit-Cfg([scriptblock]$Change) {
    $c = Get-Cfg; & $Change $c
    [IO.File]::WriteAllText((& $cfgFile), ($c | ConvertTo-Json -Depth 8))
}
function Test-ServerReads {   # the server's own reader accepts the file, each entry against its pack's architecture
    Push-Location -LiteralPath $script:root
    try {
        $ErrorActionPreference = "Continue"
        $o = & (Join-Path $script:root ".venv\Scripts\python.exe") -B -m serve.config_check basalt_config.json 2>&1
        $ok = ($LASTEXITCODE -eq 0)
        if (-not $ok) { Write-Host "      serve.config_check: $o" }
        return $ok
    } finally { Pop-Location; $ErrorActionPreference = "Stop" }
}
$script:scripts = [Management.Automation.Language.Parser]::ParseFile((Join-Path (Split-Path -Parent $PSScriptRoot) "common.ps1"), [ref]$null, [ref]$null)
. ([scriptblock]::Create($script:scripts.Find({ param($x) $x -is [Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq "Remove-Held" }, $true).Extent.Text))
function Remove-Menu {
    if (Test-Path -LiteralPath $menuDir) {
        foreach ($n in "Start Emerald", "Stop Emerald", "Start DeskDive", "Uninstall Emerald") {
            if ($why = Remove-Held (Join-Path $menuDir "$n.lnk")) { throw "'$n' in the test's Start Menu cannot be deleted: $why" }
        }
        if (@(Get-ChildItem -LiteralPath $menuDir -Force).Count -eq 0) { $null = Remove-Held $menuDir }
    }
}
function Reset-Tree {   # back to a fresh unzip that already has its Python environment
    $m = Join-Path $script:root "models"; if (Test-Path -LiteralPath $m) { Remove-Item -LiteralPath $m -Recurse -Force }
    $e = Join-Path $script:root ".emerald"
    if (Test-Path -LiteralPath $e) { Get-ChildItem -LiteralPath $e -Force | Where-Object { $_.Name -ne "venv.stamp" } | Remove-Item -Recurse -Force }
    Get-ChildItem -LiteralPath $script:root -File | Where-Object { $_.Name -match '^(deskdive\.toml|basalt_config\.json)' } | Remove-Item -Force
    Get-ChildItem -LiteralPath $serveDir, $startupDir -Force | Remove-Item -Force
    if (Test-Path -LiteralPath $script:reqLog) { Remove-Item -LiteralPath $script:reqLog -Force }
    Remove-Menu
}
function Get-Requests { if (Test-Path -LiteralPath $script:reqLog) { return [IO.File]::ReadAllText($script:reqLog) } else { return "" } }

# ------------------------------------------------------------------ scenarios
$script:scenarios = [ordered]@{}
function Scenario([string]$Name, [scriptblock]$Body) { $script:scenarios[$Name] = $Body }
$script:results = New-Object System.Collections.ArrayList
function Check([string]$What, $Ok) {
    $ok = [bool]$Ok
    [void]$script:results.Add([pscustomobject]@{ Scenario = $script:current; What = $What; Ok = $ok })
    Write-Host ("    [{0}] {1}" -f $(if ($ok) { "pass" } else { "FAIL" }), $What) -ForegroundColor $(if ($ok) { "Gray" } else { "Red" })
}
$link = @("-Source", $packs, "-Link", "-NonInteractive")

# ---- cases that worked before and must keep working
Scenario "basic-one-model" {
    Install (@("-Models", "qwen4") + $link)
    Check "exit 0" ($code -eq 0)
    Check "config lists Qwen4 alone, as a list" ((Get-Aliases) -eq $alias["qwen4"] -and [IO.File]::ReadAllText((& $cfgFile)) -match '"models":\s*\[')
    Check "the pack is in models\" (Test-Pack "qwen4")
    Check "three shortcuts, none for DeskDive" ((Test-Link "Start Emerald") -and (Test-Link "Stop Emerald") -and (Test-Link "Uninstall Emerald") -and -not (Test-Link "Start DeskDive"))
    Check "no home-model with one model" ((Get-Cfg).server.PSObject.Properties.Name -notcontains "home-model")
    Check "the server's reader accepts the config" (Test-ServerReads)
}
Scenario "picker-multi" {
    Install @("-Source", $packs, "-Link") @("1,3", "n", "", "")
    Check "typed '1,3' installs Qwen4 and Muse" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])")
    Check "the guest model unloads when idle" ((Get-Entry "muse").'idle-unload' -eq 60)
    Check "home-model is Qwen4" ((Get-Cfg).server.'home-model' -eq $alias["qwen4"])
}
Scenario "picker-all" {
    Install @("-Source", $packs, "-Link") @("all", "n", "", "")
    Check "typed 'all' installs the five models" ($code -eq 0 -and @((Get-Cfg).models).Count -eq 5)
    Check "the server's reader accepts the config" (Test-ServerReads)
}
Scenario "picker-none" {
    Install @() @("none", "n", "", "")
    Check "typed 'none' sets up the runtime only" ($code -eq 0 -and -not (Test-Path -LiteralPath (Join-Path $root "models")))
    Check "there is no configuration yet, and it says so" (-not (Test-Path -LiteralPath (& $cfgFile)) -and $text -match "no model is installed yet, so there is no basalt_config\.json")
}
Scenario "picker-bad-number" {
    Install @() @("9")
    Check "a bad number stops the run" ($code -eq 1 -and $text -match "Unrecognized choice '9'")
    Check "nothing was written" (-not (Test-Link "Start Emerald") -and (Get-Baks).Count -eq 0)
}
Scenario "models-bad-name" {
    Install @("-Models", "gpt-4o", "-NonInteractive")
    Check "an unknown model name stops the run" ($code -eq 1 -and $text -match "Unknown model 'gpt-4o'")
}
Scenario "dry-run" {
    Install (@("-Models", "qwen4,muse", "-DeskDive", "-DryRun") + $link)
    Check "a dry run changes nothing" ($code -eq 0 -and -not (Test-Path (& $cfgFile)) -and -not (Test-Path (Join-Path $root "models")) -and -not (Test-Path (& $tomlFile)) -and -not (Test-Link "Start Emerald"))
}

# ---- REVIEW 1.1
Scenario "rerun-adds" {
    Install (@("-Models", "qwen4") + $link)
    Install (@("-Models", "muse") + $link)
    Check "adding Muse keeps Qwen4" ((Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])")
    Check "home-model is Qwen4" ((Get-Cfg).server.'home-model' -eq $alias["qwen4"])
    Check "the replaced file is kept as .bak-<time>" ((Get-Baks).Count -ge 1)
    $before = [IO.File]::ReadAllText((& $cfgFile)); $n = (Get-Baks).Count
    Install (@("-Models", "muse") + $link)
    Check "the same run again changes nothing" ([IO.File]::ReadAllText((& $cfgFile)) -eq $before -and (Get-Baks).Count -eq $n)
}
Scenario "skipmodel-repair" {
    Install (@("-Models", "muse") + $link)
    Install @("-SkipModel", "-NonInteractive")
    Check "-SkipModel keeps the installed model" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"])
    Remove-Item -LiteralPath (& $cfgFile) -Force
    Install @("-SkipModel", "-NonInteractive")
    Check "with the config gone it lists the pack that is in models\" ((Get-Aliases) -eq $alias["muse"])
}
Scenario "skipmodel-fresh" {
    Install @("-SkipModel", "-NonInteractive")
    Check "exit 0, and no configuration yet" ($code -eq 0 -and -not (Test-Path -LiteralPath (& $cfgFile)))
    Copy-Shipped      # set up by hand, as the README has it
    Install @("-SkipModel", "-NonInteractive")
    Check "one copied from the preset is left as it was" ($code -eq 0 -and [IO.File]::ReadAllText((& $cfgFile)) -ceq [IO.File]::ReadAllText($shippedFile))
}
Scenario "hand-edits-kept" {
    Install (@("-Models", "qwen4,muse") + $link)
    Edit-Cfg {
        param($c)
        $c.server.port = 8099
        $c.server | Add-Member -NotePropertyName "queue-timeout" -NotePropertyValue 900
        $c.engine.'ram-reserve-mib' = 5120
        $c.engine | Add-Member -NotePropertyName "prompt-cache" -NotePropertyValue 3
        $q = @($c.models | Where-Object { $_.alias -eq "Qwen4-35B-A3B" })[0]
        $q.'max-context' = 131072
        $q | Add-Member -NotePropertyName "mtp-window" -NotePropertyValue 16384
        $q.PSObject.Properties.Remove("spec")
    }
    Install (@("-Models", "cascade3") + $link)
    $c = Get-Cfg; $q = Get-Entry "qwen4"
    Check "three models" (@($c.models).Count -eq 3)
    Check "changed port kept" ($c.server.port -eq 8099)
    Check "added server key kept" ($c.server.'queue-timeout' -eq 900)
    Check "changed and added engine keys kept" ($c.engine.'ram-reserve-mib' -eq 5120 -and $c.engine.'prompt-cache' -eq 3)
    Check "changed entry key kept" ($q.'max-context' -eq 131072)
    Check "added entry key kept" ($q.'mtp-window' -eq 16384)
    Check "a key removed by hand stays removed" ($q.PSObject.Properties.Name -notcontains "spec")
    Check "the last screen names the changed port" ($text -match "http://127\.0\.0\.1:8099/")
    Check "the server's reader accepts the config" (Test-ServerReads)
    Install @("-SkipModel", "-NonInteractive", "-ResetConfig")
    $c = Get-Cfg
    Check "-ResetConfig goes back to the defaults and keeps the models" ($c.server.port -eq 8080 -and @($c.models).Count -eq 3 -and (Get-Entry "qwen4").'max-context' -eq 262144)
}
Scenario "edits-before-first-run" {
    Copy-Shipped
    Edit-Cfg { param($c) $c.server.port = 8123; $c.models[0].'max-running' = 2 }
    Install (@("-Models", "qwen4,mistral5") + $link)
    Check "a port set in the shipped file is kept" ((Get-Cfg).server.port -eq 8123)
    Check "an entry key set in the shipped file is kept" ((Get-Entry "qwen4").'max-running' -eq 2)
    Check "Qwen4's own keys do not spread to Mistral 5" ((Get-Cfg).engine.PSObject.Properties.Name -notcontains "spec" -and (Get-Cfg).engine.PSObject.Properties.Name -notcontains "resident-budget-gib" -and (Get-Entry "mistral5").PSObject.Properties.Name -notcontains "spec")
    Check "Qwen4 still has them" ((Get-Entry "qwen4").spec -eq 64 -and (Get-Entry "qwen4").'resident-budget-gib' -eq 6)
}
Scenario "lost-and-foreign-packs" {
    Install (@("-Models", "qwen4,muse") + $link)
    New-Pack (Join-Path $root "models\My-Own.basalt") "mine"
    Edit-Cfg { param($c) $c.models += [pscustomobject]@{ model = "models/My-Own.basalt"; alias = "mine"; kv = "int8" } }
    Remove-Item -LiteralPath (Join-Path $root ("models\" + $names["muse"])) -Force
    Install @("-SkipModel", "-NonInteractive")
    $a = Get-Aliases
    Check "an entry whose pack is gone is dropped, with a line saying so" ($a -notmatch "Muse" -and $text -match "Muse-Glimmer")
    Check "an entry of a pack the installer does not know is kept" ($a -match "mine" -and (@((Get-Cfg).models | Where-Object { $_.alias -eq "mine" })[0]).kv -eq "int8")
}
Scenario "enter-keeps" {
    Install (@("-Models", "muse") + $link)
    $before = [IO.File]::ReadAllText((& $cfgFile))
    Install @() @("", "", "")
    Check "Enter at every question of a second run keeps the config as it is" ($code -eq 0 -and [IO.File]::ReadAllText((& $cfgFile)) -eq $before)
}
Scenario "after-uninstall" {
    Install (@("-Models", "qwen4,muse", "-Context", "1m") + $link)
    Edit-Cfg { param($c) $c.server.port = 8222; $c.models[0].alias = "my-qwen"; $c.server.'home-model' = "my-qwen" }
    Get-ChildItem -LiteralPath (Join-Path $root ".emerald") | Where-Object { $_.Name -ne "venv.stamp" } | Remove-Item -Force -Recurse     # what uninstall removes, but the environment
    $before = Get-Cfg | ConvertTo-Json -Depth 8
    Install @("-NonInteractive")
    Check "without the installer's record the whole file counts as the user's" ((Get-Cfg | ConvertTo-Json -Depth 8) -eq $before)
    Install (@("-Models", "cascade3") + $link)
    Check "a renamed home model stays, and a model can be added to it" ((Get-Aliases) -eq "my-qwen,$($alias['muse']),$($alias['cascade3'])" -and (Get-Cfg).server.'home-model' -eq "my-qwen" -and (Get-Entry "qwen4").'max-context' -eq 1048576)
}
Scenario "preset-copied-in" {
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null
    foreach ($k in "qwen4", "muse") { Copy-Item -LiteralPath (Join-Path $packs $names[$k]) -Destination (Join-Path $root "models") }
    Copy-Item -LiteralPath (Join-Path $root "basalt_config.qwen4-muse.json") -Destination (& $cfgFile) -Force
    $home0 = (Get-Cfg).server.'home-model'; $a0 = Get-Aliases
    Install @("-NonInteractive", "-DeskDive")
    Check "the names of a preset copied to basalt_config.json stay" ($code -eq 0 -and (Get-Aliases) -eq $a0 -and (Get-Cfg).server.'home-model' -eq $home0)
    Check "deskdive.toml uses the name the config has" ((Get-Toml) -match "(?m)^model = `"$([regex]::Escape($home0))`"")
    Check "the server's reader accepts the config" (Test-ServerReads)
}
Scenario "pack-elsewhere" {
    $p = (Join-Path $packs $names["muse"]).Replace("\", "/")
    [IO.File]::WriteAllText((& $cfgFile), "{`"version`": 2, `"models`": [{`"model`": `"$p`", `"alias`": `"m`", `"gpu`": `"0`", `"max_context`": 65536}], `"server`": {`"port`": 8080}}")
    Install (@("-Models", "qwen4") + $link)
    $m = Get-Entry "muse"
    Check "an entry whose pack is in another folder stays, with its path and settings" ($m.model -eq $p -and $m.alias -eq "m" -and $m.'max-context' -eq 65536 -and $m.kv -eq "int8")
    Check "the server's reader accepts the config" (Test-ServerReads)
}
Scenario "from-a-prompt" {
    Install (@("-Models", "qwen4,muse") + $link)
    Install-FromPrompt @("-SkipModel", "-HomeModel", "muse", "-NonInteractive")
    Check "a second run from a PowerShell prompt works" ($code -eq 0 -and $text -match "already done: \.venv" -and (Get-Cfg).server.'home-model' -eq $alias["muse"])
}
Scenario "engine-settings-are-yours" {
    Install (@("-Models", "qwen4,muse") + $link)
    Set-UnrecordedCfg "basalt_config.qwen4-muse.json"
    Edit-Cfg { param($c) $c.engine.'resident-budget-gib' = 10 }
    Install @("-SkipModel", "-NonInteractive")
    Check "two models: a setting under engine is not overruled by an entry's" ((Get-Entry "qwen4").PSObject.Properties.Name -notcontains "resident-budget-gib" -and (Get-Cfg).engine.'resident-budget-gib' -eq 10)
    Install (@("-Models", "qwen4") + $link)
    Check "nor by a later run" ((Get-Entry "qwen4").PSObject.Properties.Name -notcontains "resident-budget-gib" -and (Get-Cfg).engine.'resident-budget-gib' -eq 10)
    Install @("-SkipModel", "-RemoveModel", "muse", "-NonInteractive")
    Set-UnrecordedCfg ([ordered]@{ version = 2; models = @(@{ model = "models/" + $names["qwen4"] }); engine = @{ "max-context" = 65536; "max-running" = 1; vision = "off"; kv = "nvfp4" }; server = @{ port = 8080 } })
    Install (@("-Models", "muse") + $link)
    $q = Get-Entry "qwen4"; $m = Get-Entry "muse"
    Check "one model: its settings under engine stay its own" ($q.'max-context' -eq 65536 -and $q.'max-running' -eq 1 -and $q.vision -eq "off" -and $q.kv -eq "nvfp4")
    Check "and do not spread to a model added now" ($m.'max-context' -eq 262144 -and $m.'max-running' -eq 4 -and (Get-Cfg).engine.PSObject.Properties.Name -notcontains "kv")
    Set-UnrecordedCfg ([ordered]@{ version = 2; models = @(@{ model = "models/" + $names["muse"] }); engine = @{ "ple-io" = "direct" }; server = @{ port = 8080 } })
    Install @("-SkipModel", "-NonInteractive")
    Check "a setting the model does not take is not moved into its entry" ((Get-Entry "muse").PSObject.Properties.Name -notcontains "ple-io" -and (Test-ServerReads))
}
Scenario "unzipped-over" {
    Install (@("-Models", "qwen4,muse") + $link)
    Copy-Shipped      # an archive before 1.3.2
    Install @("-SkipModel", "-NonInteractive")
    Check "the download's config over an installed folder: the models are back" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])")
    Check "with their settings, and it is said" ((Get-Entry "qwen4").vision -eq "dynamic" -and $text -match "the one of the download again")
}
Scenario "moved-packs" {
    $gone = Join-Path $Work "gone"; $else = Join-Path $Work "else where"; New-Item -ItemType Directory -Force $else | Out-Null
    $there = Join-Path $else $names["muse"]; if (-not (Test-Path -LiteralPath $there)) { Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $there }
    Install (@("-Models", "qwen4,muse") + $link)
    Remove-Item -LiteralPath (Join-Path $root ("models\" + $names["muse"])) -Force
    Edit-Cfg { param($c) ($c.models | Where-Object { $_.alias -eq $alias["muse"] }).model = (Join-Path $gone $names["muse"]) }
    Install (@("-Models", "muse") + $link)
    Check "a model picked again after its folder went is read from models\" ((Get-Entry "muse").model -eq "models/$($names['muse'])" -and (Test-ServerReads))
    Remove-Item -LiteralPath (Join-Path $root ("models\" + $names["muse"])) -Force
    Edit-Cfg { param($c) ($c.models | Where-Object { $_.alias -eq $alias["muse"] }).model = $there }
    Install @("-SkipModel", "-ResetConfig", "-NonInteractive")
    Check "-ResetConfig keeps the path of a pack in another folder" ((Get-Entry "muse").model -eq $there -and (Test-ServerReads))
    Set-UnrecordedCfg (Get-Cfg)
    Edit-Cfg { param($c) ($c.models | Where-Object { $_.alias -eq $alias["muse"] }).model = (Join-Path $gone $names["muse"]) }
    Install @("-SkipModel", "-NonInteractive")
    Check "an entry that is taken out is named, also without a record" ((Get-Aliases) -eq $alias["qwen4"] -and $text -match "not on the disk")
}
Scenario "own-values-kept" {
    Install (@("-Models", "qwen4,muse", "-DeskDive") + $link)
    Edit-Cfg { param($c) $c.engine.'conversation-cache-disk-mib' = 65536; ($c.models | Where-Object { $_.alias -eq $alias["qwen4"] }).vision = "cpu" }
    Install @("-SkipModel", "-Models", "muse", "-Context", "1m", "-NonInteractive")
    Check "a disk cache of your own survives -Context" ((Get-Cfg).engine.'conversation-cache-disk-mib' -eq 65536)
    Check "and image input of your own DeskDive" ((Get-Entry "qwen4").vision -eq "cpu")
    Edit-Cfg { param($c) $c.engine.'conversation-cache-disk-mib' = 16384 }
    Install (@("-Models", "qwen4", "-Context", "1m") + $link)
    Check "a smaller one is raised to what 1M needs" ((Get-Cfg).engine.'conversation-cache-disk-mib' -eq 32768)
}
Scenario "mistral-image-budget" {
    Install (@("-Models", "mistral5") + $link)
    Set-UnrecordedCfg "basalt_config.mistral5.json"
    Install @("-SkipModel", "-DeskDive", "-NonInteractive")
    Check "image input for DeskDive brings the smaller RAM tier, also without a record" ((Get-Entry "mistral5").vision -eq "dynamic" -and (Get-Entry "mistral5").'resident-budget-gib' -eq 2)
    Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
    Install @("-SkipModel", "-NoVision", "-NonInteractive")
    Check "without it the larger one is back" ((Get-Entry "mistral5").'resident-budget-gib' -eq 6)
    Edit-Cfg { param($c) $c.models[0].'resident-budget-gib' = 3 }
    Install @("-SkipModel", "-Vision", "-NonInteractive")
    Check "a tier of your own stays" ((Get-Entry "mistral5").vision -eq "dynamic" -and (Get-Entry "mistral5").'resident-budget-gib' -eq 3)
}
Scenario "accents-and-brackets" {
    $e = [string][char]0xE9
    Install (@("-Models", "qwen4,muse") + $link)
    Edit-Cfg { param($c) $c.server.port = $StubPort + 50; ($c.models | Where-Object { $_.alias -eq $alias["muse"] }).alias = "Muse $e" }
    Install @("-SkipModel", "-HomeModel", "Muse $e", "-NonInteractive")
    Install @("-SkipModel", "-NonInteractive")
    Check "a home model with an accent in its name is remembered" ((Get-Cfg).server.'home-model' -eq "Muse $e")
    $dir = Join-Path $Work "Jos$e"; New-Item -ItemType Directory -Force $dir | Out-Null
    $there = Join-Path $dir $names["muse"]; if (-not (Test-Path -LiteralPath $there)) { Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $there }
    Edit-Cfg { param($c) $c.models = @($c.models | Where-Object { $_.model -match "Muse" }); $c.models[0].model = $there; $c.server.PSObject.Properties.Remove("home-model") }
    Invoke-Script (Join-Path $root "installer\start-emerald.ps1") @() @("", "")
    Check "start-emerald.ps1 finds a pack in a folder with an accent, and says the exit code" ($text -notmatch "missing model pack" -and $text -match "exit code \d")
    $keep = $script:root; $odd = Join-Path $Work "My [test] folder"
    if (Test-Path -LiteralPath $odd) { Remove-Item -LiteralPath $odd -Recurse -Force }
    [IO.Directory]::Move($keep, $odd)
    try {
        $script:root = $odd
        Invoke-Script (Join-Path $odd "installer\start-emerald.ps1") @() @("", "")
        Check "and starts from a folder with brackets" ($text -match "exit code \d")
    } finally { [IO.Directory]::Move($odd, $keep); $script:root = $keep }
}
Scenario "models-is-a-link" {
    $store = Join-Path $Work "my packs"; New-Item -ItemType Directory -Force $store | Out-Null
    $pack = Join-Path $store $names["muse"]; if (-not (Test-Path -LiteralPath $pack)) { Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $pack }
    $keep = $script:root; $script:root = Join-Path $Work "linked tree"; $link2 = Join-Path $script:root "models"
    try {
        New-Tree $script:root
        & cmd.exe /c "mklink /J `"$link2`" `"$store`"" | Out-Null
        Install @("-Models", "muse", "-NonInteractive") @() @{} 600
        Check "a models\ folder that is a link works" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"])
        Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-RemoveModel", "-StartMenuName", $StartMenuName)
        Check "uninstall -RemoveModel leaves the packs behind it" ($code -eq 0 -and (Test-Path -LiteralPath $pack) -and (Test-Path -LiteralPath $link2) -and $text -match "a link to another folder" -and -not (Test-Path (Join-Path $script:root ".venv")))
    } finally { if (Test-Path -LiteralPath $link2) { [IO.Directory]::Delete($link2) }; $script:root = $keep }      # the junction alone
}
Scenario "letters-outside-the-code-page" {
    Install (@("-Models", "qwen4") + $link)
    $keep = $script:root; $odd = Join-Path $Work ("folder " + [char]0x0416 + [char]0x4E2D)      # a Cyrillic and a Chinese letter: no code page has both
    if (Test-Path -LiteralPath $odd) { Remove-Item -LiteralPath $odd -Recurse -Force }
    [IO.Directory]::Move($keep, $odd)
    try {
        $script:root = $odd
        Install @("-SkipModel", "-NonInteractive")
        Check "the installer finishes and its shortcuts are made" ($code -eq 0 -and $text -match "created 'Start Emerald'" -and $text -notmatch "could not be made")
        $bytes = [IO.File]::ReadAllBytes((Join-Path $menuDir "Start Emerald.lnk"))
        Check "they hold the folder's letters" ([Text.Encoding]::Unicode.GetString($bytes).Contains([string][char]0x4E2D) -or [Text.Encoding]::Unicode.GetString($bytes, 1, $bytes.Length - 1).Contains([string][char]0x4E2D))
        foreach ($f in $deltaBin, $deltaPy) { Copy-Item -LiteralPath $f -Destination $serveDir }
        Install @("-Models", "qwen4-abliterated", "-NonInteractive")
        Check "the 4.2 GB delta is applied there" ($code -eq 0 -and (Test-Pack "qwen4-abliterated"))
    } finally { [IO.Directory]::Move($odd, $keep); $script:root = $keep }
}
Scenario "shortcut-arguments" {
    Install (@("-Models", "qwen4") + $link)
    $l = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $menuDir "Uninstall Emerald.lnk"))
    Check "the uninstaller's window waits to be read" ($l.Arguments -match "-Pause$")
    Install @("-SkipModel", "-NonInteractive")
    Check "shortcuts that are right are left" (([regex]::Matches($text, "already done: (Start|Stop|Uninstall) Emerald")).Count -eq 3)
}
Scenario "remove-model" {
    Install (@("-Models", "qwen4,muse") + $link)
    Install @("-RemoveModel", "qwen4", "-SkipModel", "-NonInteractive")
    Check "-RemoveModel takes Qwen4 out of the config" ($code -eq 0 -and (Get-Aliases) -eq $alias["muse"])
    Check "its pack stays on the disk" (Test-Pack "qwen4")
    Check "one model left: no home-model, and the idle time of a home model" ((Get-Cfg).server.PSObject.Properties.Name -notcontains "home-model" -and (Get-Entry "muse").'idle-unload' -eq 1800)
    Install @("-SkipModel", "-NonInteractive")
    Check "it does not come back by itself" ((Get-Aliases) -eq $alias["muse"])
    Install @("-RemoveModel", "muse", "-NonInteractive")
    Check "the last model is not taken out" ($code -eq 1 -and (Get-Aliases) -eq $alias["muse"])
    Install (@("-Models", "qwen4") + $link)
    Remove-Item -LiteralPath (Join-Path $root ("models\" + $names["muse"])) -Force
    Install @("-RemoveModel", "muse", "-NonInteractive")
    Check "a model whose pack was deleted can be taken out" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"])
}
Scenario "broken-config" {
    [IO.File]::WriteAllText((& $cfgFile), "{ `"version`": 2, `"models`": [ ")
    Install (@("-Models", "qwen4") + $link)
    Check "a config that is not JSON stops the run before any change" ($code -eq 1 -and -not (Test-Pack "qwen4") -and [IO.File]::ReadAllText((& $cfgFile)) -match '^\{ "version": 2, "models": \[ $')
    Install (@("-Models", "qwen4", "-ResetConfig") + $link)
    Check "-ResetConfig writes a new one and keeps it" ($code -eq 0 -and (Get-Aliases) -eq $alias["qwen4"] -and [IO.File]::ReadAllText((Get-Baks)[0].FullName) -match '^\{ "version": 2, "models": \[ $')
}

# ---- REVIEW 1.2, 1.3, 1.4, 4.4; DeskDive D5, D8
Scenario "deskdive-default-mode" {
    Install (@("-Models", "qwen4", "-DeskDive") + $link)
    $t = Get-Toml
    Check "every action is confirmed by default" ($t -match '(?m)^execution_mode = "step_confirm"')
    Check "the text says what standard mode does not confirm" ($text -match "position" -and $text -match "standard")
    Check "Qwen4 can see, the shortcut is there" ((Get-Entry "qwen4").vision -eq "dynamic" -and (Test-Link "Start DeskDive"))
    Install @("-SkipModel", "-DeskDive", "-DeskDiveMode", "standard", "-NonInteractive")
    Check "-DeskDiveMode standard changes it" ((Get-Toml) -match '(?m)^execution_mode = "standard"')
    Install @("-SkipModel", "-DeskDive", "-DeskDiveMode", "confirm_all", "-NonInteractive")
    Check "a mode 0.4.1 does not know is refused" ($code -ne 0 -and (Get-Toml) -match '(?m)^execution_mode = "standard"')
}
Scenario "deskdive-flag-without-models" {
    Install @("-DeskDive", "-Source", $packs, "-Link") @("1", "", "", "", "")
    Check "-DeskDive alone turns it on" ($code -eq 0 -and (Get-Toml) -ne "" -and (Test-Link "Start DeskDive"))
    Check "and does not ask" ($text -notmatch "Optional: DeskDive")
    Reset-Tree
    Install @("-NoDeskDive", "-Source", $packs, "-Link") @("1", "y", "y", "y", "y", "y", "y")
    Check "-NoDeskDive keeps it off whatever is typed" ((Get-Toml) -eq "" -and -not (Test-Link "Start DeskDive"))
}
Scenario "deskdive-text-only" {
    Install (@("-Models", "cascade3", "-DeskDive") + $link)
    Check "no DeskDive without a model that can see" ($code -eq 0 -and (Get-Toml) -eq "" -and -not (Test-Link "Start DeskDive"))
    Install (@("-Models", "cascade3") + @("-Source", $packs, "-Link")) @("y", "n", "", "", "")
    Check "answering y, then n to adding Qwen4, leaves it off" ((Get-Toml) -eq "" -and -not (Test-Link "Start DeskDive"))
}
Scenario "deskdive-off-again" {
    Install (@("-Models", "muse", "-DeskDive") + $link)
    Check "on: Muse has image input" ((Get-Entry "muse").vision -eq "dynamic")
    Install (@("-Models", "qwen4") + $link)
    Check "a run that does not mention DeskDive leaves it on" ((Get-Toml) -ne "" -and (Test-Link "Start DeskDive"))
    Install @("-SkipModel", "-NoDeskDive", "-NonInteractive")
    Check "-NoDeskDive removes the toml (kept as .bak) and the shortcut" ((Get-Toml) -eq "" -and (Get-Baks "deskdive.toml").Count -ge 1 -and -not (Test-Link "Start DeskDive"))
    Check "Muse's image input goes with it" ((Get-Entry "muse").PSObject.Properties.Name -notcontains "vision")
}
Scenario "deskdive-model-choice" {
    Install (@("-Models", "mistral5,qwen4", "-DeskDive") + $link)
    Check "Qwen4 is preferred to Mistral 5 whatever the order" ((Get-Toml) -match "(?m)^model = `"$([regex]::Escape($alias['qwen4']))`"" -and (Get-Toml) -notmatch "timeout_secs")
    Check "and is the home model, first in the list" ((Get-Cfg).server.'home-model' -eq $alias["qwen4"] -and (Get-Cfg).models[0].alias -eq $alias["qwen4"])
    Check "Mistral 5 keeps image input off" ((Get-Entry "mistral5").PSObject.Properties.Name -notcontains "vision" -and (Get-Entry "mistral5").'resident-budget-gib' -eq 6)
    Install @("-SkipModel", "-DeskDiveModel", "mistral5", "-NonInteractive")
    $t = Get-Toml
    Check "-DeskDiveModel mistral5 is followed, with a longer timeout" ($t -match "(?m)^model = `"Mistral-5-Nano-Preview`"" -and $t -match "(?ms)^\[providers\.emerald\][^\[]*^timeout_secs = 120")
    Check "it sees, with the smaller RAM tier, and is the home model" ((Get-Entry "mistral5").vision -eq "dynamic" -and (Get-Entry "mistral5").'resident-budget-gib' -eq 2 -and (Get-Cfg).server.'home-model' -eq "Mistral-5-Nano-Preview")
    Check "the text says that Mistral 5 is slow here" ($text -match "still think" -and $text -match "3 to 6 s")
    Install @("-SkipModel", "-DeskDiveModel", "cascade3", "-NonInteractive")
    Check "a model that cannot see is refused" ($code -ne 0)
}
Scenario "deskdive-hand-edits" {
    Install (@("-Models", "qwen4,muse", "-DeskDive") + $link)
    $p = & $tomlFile
    [IO.File]::WriteAllText($p, (Get-Toml).Replace('pacing = "standard"', 'pacing = "calm"').Replace("hud_scale = 1.0", "hud_scale = 1.5") + "`r`n# my own note`r`n")
    Edit-Cfg { param($c) $c.server.port = 8101 }
    Install @("-SkipModel", "-NonInteractive")
    $t = Get-Toml
    Check "hand edits in deskdive.toml are kept" ($t -match 'pacing = "calm"' -and $t -match "hud_scale = 1\.5" -and $t -match "# my own note")
    Check "its port follows basalt_config.json" ($t -match 'endpoint = "http://127\.0\.0\.1:8101/v1"')
    Check "the replaced file is kept" ((Get-Baks "deskdive.toml").Count -ge 1)
}
Scenario "deskdive-start-check" {
    $s = Join-Path $root "installer\start-deskdive.ps1"
    if ([IO.File]::ReadAllText($s) -notmatch '\$CheckOnly') { Check "start-deskdive.ps1 can check without starting (-CheckOnly)" $false; return }   # never start DeskDive itself
    Install (@("-Models", "qwen4,muse", "-DeskDive") + $link)
    Edit-Cfg { param($c) $c.server.port = $StubPort }
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "nothing answers as Emerald: not started" ($code -eq 1 -and $text -match ":$StubPort")
    [IO.File]::WriteAllText((Join-Path $serveDir "models.json"), '["Muse-Glimmer-1.5-30B"]')
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "the server does not list the toml's model: not started" ($code -eq 1 -and $text -match "Qwen4-35B-A3B")
    [IO.File]::WriteAllText((Join-Path $serveDir "models.json"), '["Qwen4-35B-A3B", "Muse-Glimmer-1.5-30B"]')
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "the model is listed at the port of basalt_config.json: ready" ($code -eq 0)
    Check "the toml's endpoint follows the port" ((Get-Toml) -match "127\.0\.0\.1:$StubPort/v1")
    [IO.File]::WriteAllText((& $tomlFile), ((Get-Toml) -replace "127\.0\.0\.1:$StubPort", "localhost:$StubPort"))
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "an address written by hand that reaches the same server stays when DeskDive starts" ($code -eq 0 -and (Get-Toml) -match "http://localhost:$StubPort/v1")
    Install @("-SkipModel", "-NonInteractive")
    # the test's own server has the port meanwhile, and it is not this folder's: the real engine's doctor says so
    $portOnly = -not $StubEngine -and $code -eq 2 -and $text -match "port $StubPort on 127\.0\.0\.1 is in use" -and $text -match "found 1 problem"
    Check "and when the installer runs again" (($code -eq 0 -or $portOnly) -and (Get-Toml) -match "http://localhost:$StubPort/v1")
    [IO.File]::WriteAllText((Join-Path $serveDir "models.json"), '["qwen4-35b-a3b", "Muse-Glimmer-1.5-30B"]')
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "start-deskdive matches model aliases case-insensitively" ($code -eq 0)
    Edit-Cfg { param($c) $c.server.host = "127.0.0.2" }
    Install @("-SkipModel", "-NonInteractive")
    Check "deskdive.toml follows a non-default server.host" ((Get-Toml) -match "http://127\.0\.0\.2:$StubPort/v1")
    Edit-Cfg { param($c) $c.server.port = $StubPort + 1 }
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "and the port with it" ((Get-Toml) -match "http://127\.0\.0\.2:$($StubPort + 1)/v1")
    Edit-Cfg { param($c) $c.server.host = "127.0.0.1"; $c.server.port = $StubPort }
    Invoke-Script $s @("-CheckOnly", "-WaitSeconds", "1") @("", "")
    Check "and back to this computer's own address" ($code -eq 0 -and (Get-Toml) -match "http://127\.0\.0\.1:$StubPort/v1")
    [IO.File]::WriteAllText((& $tomlFile), ((Get-Toml) -replace "127\.0\.0\.1:$StubPort", "192.0.2.7:8080"))
    Install @("-SkipModel", "-NonInteractive")
    Check "another computer's address, written by hand, stays" ((Get-Toml) -match "http://192\.0\.2\.7:8080/v1")
}
Scenario "deskdive-does-not-start" {
    $dd = Join-Path $root "bin\deskdive.exe"
    Move-Item -LiteralPath $dd -Destination "$dd.real"
    try {
        [IO.File]::WriteAllText($dd, "not a program")
        Install (@("-Models", "qwen4", "-DeskDive") + $link)
        Check "a deskdive.exe that Windows will not start: said, exit code 2, and the installer finishes" ($code -eq 2 -and $text -match "self-check failed" -and (Test-Link "Start Emerald") -and $text -match "Emerald is installed, but")
    } finally { Remove-Item -LiteralPath $dd -Force; Move-Item -LiteralPath "$dd.real" -Destination $dd }
}
Scenario "server-addresses" {
    $p = Join-Path $out "addresses.ps1"
    [IO.File]::WriteAllText($p, ". '$((Join-Path $root 'installer\common.ps1').Replace("'", "''"))'`r`nforeach (`$h in '', '0.0.0.0', 'localhost', '192.168.1.20', 'my-pc', '::', '::1', '2001:db8::5') { `"`$h=`" + (Format-ServerAddress @{ host = `$h; port = 8081 }) }`r`n")
    Invoke-Script $p
    $want = "=http://127.0.0.1:8081", "0.0.0.0=http://127.0.0.1:8081", "localhost=http://127.0.0.1:8081", "192.168.1.20=http://192.168.1.20:8081", "my-pc=http://my-pc:8081", "::=http://[::1]:8081", "::1=http://[::1]:8081", "2001:db8::5=http://[2001:db8::5]:8081"
    Check "every kind of server.host gives an address a client can open" (($text.Trim() -split "\s*`r?`n") -join "|" -ceq ($want -join "|"))
}

# ---- home model (4.4, muse-router 3)
Scenario "home-order" {
    Install (@("-Models", "mistral5,cascade3,muse") + $link)
    Check "Muse before Cascade-3 before Mistral 5" ((Get-Aliases) -eq "$($alias['muse']),$($alias['cascade3']),$($alias['mistral5'])" -and (Get-Cfg).server.'home-model' -eq $alias["muse"])
    Install @("-SkipModel", "-HomeModel", "cascade3", "-NonInteractive")
    Check "-HomeModel is followed" ((Get-Cfg).server.'home-model' -eq $alias["cascade3"] -and (Get-Cfg).models[0].alias -eq $alias["cascade3"])
    Check "the home model leaves after 30 minutes, the others after one" ((Get-Entry "cascade3").'idle-unload' -eq 1800 -and (Get-Entry "muse").'idle-unload' -eq 60 -and (Get-Entry "mistral5").'idle-unload' -eq 60)
    Install (@("-Models", "qwen4") + $link)
    Check "the choice holds when a model is added" ((Get-Cfg).server.'home-model' -eq $alias["cascade3"])
    Install @("-SkipModel", "-HomeModel", "qwen4-abliterated", "-NonInteractive")
    Check "a home model that is not installed is refused" ($code -ne 0 -and (Get-Cfg).server.'home-model' -eq $alias["cascade3"])
}
Scenario "home-question" {
    Install @("-Source", $packs, "-Link") @("1,3", "n", "muse", "n")
    Check "with two models it asks, and takes the answer" ((Get-Cfg).server.'home-model' -eq $alias["muse"])
}

# ---- REVIEW 1.5, 4.6
Scenario "source-is-hashed" {
    Install (@("-Models", "qwen4,cascade3") + $link)
    $st = [IO.File]::ReadAllText((Join-Path $root ".emerald\models.verified.json"))
    Check "a linked pack's hash is recorded" ($st -match $sha["qwen4"])
    Install (@("-Models", "cascade3") + $link)
    Check "a pack checked by its header only is not called verified" ((($text -split "  -> ") | Where-Object { $_ -match "^Nemotron" }) -match "only its header" -and (($text -split "  -> ") | Where-Object { $_ -match "^Nemotron" }) -notmatch "verified")
    Install (@("-Models", "cascade3") + $link) @() @{ EMERALD_TEST_CASCADE_HASH = $sha["cascade3"] }
    Check "once the catalog pins a hash for it, it is hashed" ([IO.File]::ReadAllText((Join-Path $root ".emerald\models.verified.json")) -match $sha["cascade3"] -and $text -match "SHA-256")
}
Scenario "source-wrong-content" {
    $bad = Join-Path $Work "badpacks"; New-Item -ItemType Directory -Force $bad | Out-Null
    New-Pack (Join-Path $bad $names["muse"]) "not the real muse"
    Install @("-Models", "muse", "-Source", $bad, "-Link", "-NonInteractive")
    Check "a wrong pack from -Source is refused" ($code -eq 1 -and -not (Test-Pack "muse"))
    Check "the source file is still there" (Test-Path -LiteralPath (Join-Path $bad $names["muse"]))
}
Scenario "present-wrong-content" {
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null
    New-Pack (Join-Path $root ("models\" + $names["muse"])) "zeros with the right header"
    Install @("-Models", "muse", "-NonInteractive")
    Check "a file with the right size and header but other content is refused" ($code -eq 1 -and -not (Test-Pack "muse"))
}
Scenario "zeros-of-the-real-size" {
    New-SparsePack (Join-Path $root ("models\" + $names["muse"])) $realSize["muse"]
    Install @("-Models", "muse", "-NonInteractive") @() @{ EMERALD_TEST_SIZES = "real" } 600
    Check "19.3 GB of zeros behind the header is refused" ($code -eq 1 -and -not (Test-Pack "muse"))
    Check "the wait is announced" ($text -match "minute")
}
Scenario "hash-interrupted" {
    New-SparsePack (Join-Path $root ("models\" + $names["muse"] + ".part")) $realSize["muse"]   # a finished download, not hashed yet
    $r = Start-Script (Join-Path $root "installer\install.ps1") @("-Models", "muse", "-NonInteractive", "-StartMenuName", $StartMenuName) @() @{ EMERALD_TEST_SIZES = "real" }
    $end = (Get-Date).AddSeconds(90); $seen = $false
    while ((Get-Date) -lt $end -and -not $r.Process.HasExited) { if ((Read-Shared "$($r.Base).txt") -match "hashing") { $seen = $true; break }; Start-Sleep -Milliseconds 200 }
    if (-not $r.Process.HasExited) { & taskkill.exe /PID $r.Process.Id /T /F | Out-Null }
    Check "the run was cut off while hashing" $seen
    Check "the download still has its .part name" ((Test-Pack "muse" ".part") -and -not (Test-Pack "muse"))
}
Scenario "download" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install @("-Models", "muse", "-NonInteractive")
    Check "a download is hashed in flight and installed without re-reading" ($code -eq 0 -and (Test-Pack "muse") -and -not (Test-Pack "muse" ".part") -and (Get-Aliases) -eq $alias["muse"] -and $text -match "verified: the SHA-256 is the pinned one" -and $text -notmatch "hashing .* to compare it with its pinned SHA-256")
    Reset-Tree
    New-Pack (Join-Path $serveDir $names["muse"]) "damaged"
    Install @("-Models", "muse", "-NonInteractive")
    Check "a damaged download never gets the pack's name" ($code -eq 1 -and -not (Test-Pack "muse"))
    Check "and is not continued next time" (-not (Test-Pack "muse" ".part"))
}
Scenario "download-cut" {
    $f = Join-Path $serveDir $names["muse"]; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $f
    [IO.File]::WriteAllText("$f.faults", "cut:2500000`n403`ncut:1000000`nwhole`n")
    Install @("-Models", "muse", "-NonInteractive")
    Check "cut twice, refused once, given whole for a part: the download ends right and its hash comes with it" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "resuming at" -and $text -notmatch "hashing .* to compare it")
    Reset-Tree
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $f; [IO.File]::WriteAllText("$f.faults", "cut:2500000`n403`n403`n")
    Install @("-Models", "muse", "-NonInteractive")
    Check "refused twice in a row: it stops and keeps what arrived" ($code -eq 1 -and $text -match "HTTP 403" -and (Get-Item -LiteralPath (Join-Path $root ("models\" + $names["muse"] + ".part"))).Length -eq 2500000)
    Install @("-Models", "muse", "-NonInteractive")
    Check "the next run goes on from there and reads the whole file to check it" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "resuming at" -and $text -match "hashing .* to compare it")
}
Scenario "download-fallback" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    [IO.File]::WriteAllText((Join-Path $serveDir ($names["muse"] + ".refuse")), "emerald-installer")
    Install @("-Models", "muse", "-NonInteractive")
    Check "huggingface_hub takes over when the plain download fails" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "huggingface_hub")
    Check "and leaves no download folder behind" (@(Get-ChildItem -LiteralPath (Join-Path $root "models") -Force).Count -eq 1)
}
Scenario "conversion-finished-earlier" {
    New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null       # a pack with a real header: the engine refuses one of zeros
    New-Item -ItemType HardLink -Path (Join-Path $root ("models\" + $names["cascade3"] + ".part")) -Target $c3 | Out-Null
    Install @("-Models", "cascade3", "-NonInteractive")
    Check "a converted pack left as .part is used, not converted again" ($code -eq 0 -and (Test-Pack "cascade3") -and (Get-Requests) -eq "")
}
Scenario "conversion-disk-space" {
    $real = @{ EMERALD_TEST_SIZES = "real" }
    function Get-Need { Install @("-Models", "cascade3", "-DryRun", "-NonInteractive") @() $real; if ($text -match "need about (\d+) GB") { return [int]$Matches[1] } else { return -1 } }
    $all = Get-Need
    Check "a fresh Cascade-3 needs the download and the pack ($all GB)" ($all -ge 78 -and $all -le 84)
    $cut = Join-Path $root ("models\." + $names["cascade3"] + ".part.converting.1a2b.partial"); New-SparsePack $cut 15000000000
    $need = Get-Need
    Check "what a cut-off conversion left is not asked for twice ($need GB)" ($need -ge $all - 15 -and $need -le $all - 13)
    Remove-Item -LiteralPath $cut -Force
    New-SparsePack (Join-Path $root ("models\" + $names["cascade3"] + ".part")) $realSize["cascade3"]
    $need = Get-Need
    Check "a finished conversion needs only the room for its helper model ($need GB), and is not downloaded again" ($need -ge 3 -and $need -le 4 -and $text -match "an earlier run left" -and $text -notmatch "63 GB BF16")
}
Scenario "conversion-fails" {
    Install @("-Models", "cascade3", "-NonInteractive")
    Check "no checkpoint to be had: the run stops, says so and leaves no pack" ($code -eq 1 -and -not (Test-Pack "cascade3") -and $text -match "did not finish")
    New-SparsePack (Join-Path $root ("models\" + $names["cascade3"] + ".part")) 1181116006
    Install @("-Models", "cascade3", "-NonInteractive") @() @{ EMERALD_TEST_CASCADE_HASH = ("0" * 64) }
    Check "a converted pack that is not the pinned one is put aside, not installed" ($code -eq 1 -and -not (Test-Pack "cascade3") -and @(Get-ChildItem -LiteralPath (Join-Path $root "models") -Filter "*.bad-*").Count -eq 1)
}
Scenario "delta" {
    foreach ($f in $deltaBin, $deltaPy, (Join-Path $packs $names["qwen4-abliterated"])) { Copy-Item -LiteralPath $f -Destination $serveDir }
    Install (@("-Models", "qwen4") + $link)
    Install @("-Models", "qwen4-abliterated", "-NonInteractive")
    Check "the 4.2 GB delta is used on a Qwen4 that came by -Source" ($code -eq 0 -and (Test-Pack "qwen4-abliterated") -and (Get-Requests) -match "basalt-p3-delta\.bin" -and (Get-Requests) -notmatch "abliterated-NVFP4")
    Check "the pack it makes is not read again to be hashed" ($text -match "reconstructed_sha256=" -and $text -notmatch "hashing \S*abliterated")
    Reset-Tree
    Copy-Item -LiteralPath $deltaBin -Destination $serveDir
    [IO.File]::WriteAllText((Join-Path $serveDir "apply_basalt_delta.py"), "open('models/ran-the-wrong-script', 'w').close()`n")
    Install (@("-Models", "qwen4") + $link)
    Install @("-Models", "qwen4-abliterated", "-NonInteractive")
    Check "another delta script than the pinned one is refused and not run" ($code -eq 1 -and -not (Test-Path (Join-Path $root "models\ran-the-wrong-script")) -and $text -match "apply_basalt_delta")
}

# ---- REVIEW 1.6, 4.5
Scenario "disk-space" {
    $big = Join-Path $Work "bigpacks"
    if (-not (Test-Path -LiteralPath $big)) { New-SparsePack (Join-Path $big $names["qwen4"]) $realSize["qwen4"] }
    $real = @{ EMERALD_TEST_SIZES = "real" }
    Install @("-Models", "qwen4", "-Source", $big, "-Link", "-DryRun", "-NonInteractive") @() $real
    $need = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 0 }
    Check "the 11.5 GB table copy and the 4 GiB floor are counted ($need GB)" ($need -ge 15 -and $need -le 17)
    if (-not (Test-Path -LiteralPath (Join-Path $big $names["qwen4-abliterated"]))) { New-SparsePack (Join-Path $big $names["qwen4-abliterated"]) $realSize["qwen4-abliterated"] }
    Install @("-Models", "qwen4,qwen4-abliterated", "-Source", $big, "-Link", "-DryRun", "-NonInteractive") @() $real
    $need = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 0 }
    Check "both Qwen4 share one table copy, so it is counted once ($need GB)" ($need -ge 15 -and $need -le 17 -and $text -match "11\.5 GB is written[^\n]*Qwen4-35B-A3B and Qwen4-35B-A3B-abliterated")
    [IO.File]::WriteAllText((Join-Path $big ($names["qwen4"] + ".ngram")), "table")
    Install @("-Models", "qwen4", "-Source", $big, "-Link", "-DryRun", "-NonInteractive") @() $real
    $need = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 0 }
    Check "not when the source's copy is linked too ($need GB)" ($need -ge 1 -and $need -le 2)
    Install (@("-Models", "qwen4") + $link)
    Check "-Link links <pack>.ngram as well" (Test-Pack "qwen4" ".ngram")
    Install @("-Models", "qwen4-abliterated", "-Source", $big, "-Link", "-DryRun", "-NonInteractive") @() $real
    $need = if ($text -match "need about (\d+) GB") { [int]$Matches[1] } else { 0 }
    Check "no table for the second Qwen4 when the first one's copy is there ($need GB)" ($need -ge 1 -and $need -le 2)
    Check "INSTALL.txt says the real footprint" ([IO.File]::ReadAllText((Join-Path $root "installer\INSTALL.txt")) -match "11\.5 GB")
}

# ---- REVIEW 1.7
Scenario "names-on-last-screen" {
    Install (@("-Models", "qwen4,muse") + $link)
    $tail = $text.Substring([Math]::Max(0, $text.IndexOf("Emerald is installed.")))
    Check "the last screen lists the exact names" ($tail -match "(?m)^\s*Qwen4-35B-A3B\b" -and $tail -match "(?m)^\s*Muse-Glimmer-1\.5-30B\b")
}

# ---- REVIEW 4.7, 4.14, 4.15, 4.16
Scenario "choices" {
    Install (@("-Models", "qwen4,qwen4-abliterated,muse,mistral5") + $link)
    $q = Get-Entry "qwen4"; $a = Get-Entry "qwen4-abliterated"; $m = Get-Entry "muse"; $n = Get-Entry "mistral5"
    Check "embedding-gpu in both Qwen4 entries and no other" ($q.'embedding-gpu' -eq $true -and $a.'embedding-gpu' -eq $true -and $m.PSObject.Properties.Name -notcontains "embedding-gpu")
    Check "image input on for the two Qwen4, off for the others" ($q.vision -eq "dynamic" -and $a.vision -eq "dynamic" -and $m.PSObject.Properties.Name -notcontains "vision" -and $n.PSObject.Properties.Name -notcontains "vision")
    Check "disk cache 8 GiB" ((Get-Cfg).engine.'conversation-cache-disk-mib' -eq 8192)
    Install @("-SkipModel", "-NoVision", "-NonInteractive")
    Check "-NoVision turns it off" ((Get-Entry "qwen4").PSObject.Properties.Name -notcontains "vision")
    Install @("-SkipModel", "-NonInteractive")
    Check "and it stays off" ((Get-Entry "qwen4").PSObject.Properties.Name -notcontains "vision")
    Install (@("-Models", "muse", "-Vision") + $link)
    Check "-Vision with -Models muse is for Muse" ((Get-Entry "muse").vision -eq "dynamic" -and (Get-Entry "qwen4").PSObject.Properties.Name -notcontains "vision")
    Install @("-SkipModel", "-DiskCacheGiB", "20", "-NonInteractive")
    Check "-DiskCacheGiB is followed" ((Get-Cfg).engine.'conversation-cache-disk-mib' -eq 20480)
    Check "the server's reader accepts the config" (Test-ServerReads)
}
Scenario "one-million" {
    Install (@("-Models", "qwen4,muse,mistral5", "-Context", "1m") + $link)
    $q = Get-Entry "qwen4"; $m = Get-Entry "muse"; $e = (Get-Cfg).engine
    Check "Qwen4 at 1M" ($q.'max-context' -eq 1048576 -and $q.kv -eq "nvfp4" -and $q.'ple-io' -eq "direct" -and $q.spec -eq 64 -and $q.'embedding-gpu' -eq $true)
    Check "disk cache 32 GiB with its queue" ($e.'conversation-cache-disk-mib' -eq 32768 -and $q.'conversation-cache-disk-queue-mib' -eq 12288)
    Check "Muse at 1M" ($m.'max-context' -eq 1048576 -and $m.kv -eq "int8" -and $m.'prompt-a16' -eq "all" -and $m.'conversation-cache-disk-queue-mib' -eq 8192)
    Check "Mistral 5 stays at 262K" ((Get-Entry "mistral5").'max-context' -eq 262144)
    Install @("-SkipModel", "-NonInteractive")
    Check "a later run keeps 1M" ((Get-Entry "qwen4").'max-context' -eq 1048576 -and (Get-Entry "qwen4").kv -eq "nvfp4")
    Check "the server's reader accepts the config" (Test-ServerReads)
    Install @("-SkipModel", "-Context", "262k", "-NonInteractive")
    $q = Get-Entry "qwen4"
    Check "-Context 262k goes back" ($q.'max-context' -eq 262144 -and $q.kv -eq "int8" -and $q.PSObject.Properties.Name -notcontains "ple-io" -and (Get-Cfg).engine.'conversation-cache-disk-mib' -eq 8192 -and (Get-Entry "muse").PSObject.Properties.Name -notcontains "prompt-a16" -and (Get-Entry "muse").PSObject.Properties.Name -notcontains "conversation-cache-disk-queue-mib")
    Install @("-SkipModel", "-Context", "2m", "-NonInteractive")
    Check "another size is refused" ($code -ne 0)
}
# ---- what the installer writes for one model is what that model's shipped preset sets
Scenario "presets-agree" {
    # what a model ends up with: its entry over the engine settings. Image input is the installer's own default.
    function Get-Effective($Cfg) {
        $o = @{}
        foreach ($g in $Cfg.engine, $Cfg.models[0]) { foreach ($p in $g.PSObject.Properties) { $o[$p.Name] = $p.Value } }
        $o.Remove("vision")
        return (($o.Keys | Sort-Object | ForEach-Object { "$_=$($o[$_])" }) -join "; ")
    }
    foreach ($c in @("qwen4 262k basalt_config.qwen4.json", "qwen4-abliterated 262k basalt_config.abliterated.json", "muse 262k basalt_config.muse.json",
                     "mistral5 262k basalt_config.mistral5.json", "cascade3 262k basalt_config.cascade3.json",
                     "qwen4 1m basalt_config.long-context.json", "muse 1m basalt_config.muse.long-context.json")) {
        $key, $size, $file = $c -split " "
        Reset-Tree
        Install (@("-Models", $key, "-Context", $size) + $link)
        $mine = Get-Effective (Get-Cfg)
        $preset = Get-Effective ([IO.File]::ReadAllText((Join-Path $src $file)) | ConvertFrom-Json)
        if ($mine -cne $preset) { Write-Host "      installer: $mine`n      preset:    $preset" }
        Check "$key at $size as in $file" ($code -eq 0 -and $mine -ceq $preset)
    }
    Check "doctor is given the config, for its port and packs" ($text -match "doctor --config basalt_config\.json")
    Check "the installer knows the download's own config" ([IO.File]::ReadAllText((Join-Path $root "installer\basalt_config.shipped.json")).Replace("`r`n", "`n") -ceq [IO.File]::ReadAllText((Join-Path $src "basalt_config.qwen4.json")).Replace("`r`n", "`n"))
}
Scenario "advanced-questions" {
    Install @("-Source", $packs, "-Link") @("1", "n", "n")
    Check "answering n leaves the defaults" ($code -eq 0 -and $text -match "Advanced settings: .*idle" -and (Get-Entry "qwen4").'max-context' -eq 262144)
    Reset-Tree
    Install @("-Source", $packs, "-Link") @("1", "n", "y", "1m", "n", "16", "45")
    Check "context, image input, disk cache and the idle time are asked" ((Get-Idle "qwen4") -eq 2700 -and (Get-Entry "qwen4").'max-context' -eq 1048576 -and (Get-Entry "qwen4").PSObject.Properties.Name -notcontains "vision" -and (Get-Cfg).engine.'conversation-cache-disk-mib' -eq 16384)
}

# ---- REVIEW 1.8, 1.11
Scenario "small-ones" {
    Install (@("-Models", "cascade3") + $link)
    Check "Cascade-3's licence is shown" ($text -match "OpenMDW-1\.1" -and $text -match "openmdw\.ai/license/1-1")
    Reset-Tree
    Install @("-Source", $packs, "-Link") @("none", "n", "n")
    Check "the menu does not promise 1M for Cascade-3" ($text -match "model card says 1M" -and $text -notmatch "auto-caps")
    Install @("-Models", "qwen4", "-Source", (Join-Path $Work "no-such-folder"), "-NonInteractive")
    Check "a -Source that does not exist stops the run" ($code -eq 1 -and (Get-Requests) -eq "")
    $deep = Join-Path $Work "deep\a\b"; New-Item -ItemType Directory -Force $deep | Out-Null
    if (-not (Test-Path -LiteralPath (Join-Path $deep $names["muse"]))) { Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $deep }
    Install @("-Models", "muse", "-Source", (Join-Path $Work "deep"), "-Link", "-NonInteractive")
    Check "-Source is searched below its first level" ($code -eq 0 -and (Test-Pack "muse"))
    Install @("-Models", "muse", "-Contxt", "1m", "-NonInteractive")
    Check "a misspelt switch is refused" ($code -ne 0)
}
. (Join-Path $PSScriptRoot "scenarios-paths.ps1")
. (Join-Path $PSScriptRoot "scenarios-download.ps1")
. (Join-Path $PSScriptRoot "scenarios-shortcuts.ps1")
. (Join-Path $PSScriptRoot "scenarios-idle.ps1")
. (Join-Path $PSScriptRoot "proxy-scenarios.ps1")
. (Join-Path $PSScriptRoot "tls-scenarios.ps1")
. (Join-Path $PSScriptRoot "uv-scenarios.ps1")
. (Join-Path $PSScriptRoot "video-scenarios.ps1")
. (Join-Path $PSScriptRoot "scenarios-computer.ps1")
. (Join-Path $PSScriptRoot "scenarios-fit.ps1")
. (Join-Path $PSScriptRoot "scenarios-memory.ps1")
. (Join-Path $PSScriptRoot "scenarios-space.ps1")
. (Join-Path $PSScriptRoot "scenarios-awake.ps1")
. (Join-Path $PSScriptRoot "scenarios-port.ps1")
. (Join-Path $PSScriptRoot "scenarios-onedrive.ps1")
. (Join-Path $PSScriptRoot "scenarios-signing.ps1")
. (Join-Path $PSScriptRoot "scenarios-answers.ps1")
. (Join-Path $PSScriptRoot "scenarios-resume.ps1")
. (Join-Path $PSScriptRoot "scenarios-helper.ps1")
. (Join-Path $PSScriptRoot "scenarios-pictures.ps1")
. (Join-Path $PSScriptRoot "scenarios-held.ps1")
. (Join-Path $PSScriptRoot "scenarios-control.ps1")
. (Join-Path $PSScriptRoot "scenarios-old.ps1")
. (Join-Path $PSScriptRoot "scenarios-refused.ps1")
. (Join-Path $PSScriptRoot "scenarios-fixes.ps1")
. (Join-Path $PSScriptRoot "scenarios-files.ps1")
. (Join-Path $PSScriptRoot "scenarios-w140.ps1")

# ------------------------------------------------------------------ run
$script:reqLog = Join-Path $logs "requests.log"
$script:stub = $null
$script:stubExe = Join-Path $Work "stub-basalt.exe"
$t0 = Get-Date
try {
    Add-Type -OutputType ConsoleApplication -OutputAssembly $script:stubExe -TypeDefinition $script:stubEngineCode
    Write-Host "scratch: $Work"
    Write-Host "installer under test: $InstallerDir"
    New-Tree $script:root
    Write-Host "building the Python environment once"
    Push-Location -LiteralPath $script:root
    try {
        $ErrorActionPreference = "Continue"
        & uv sync --python cpython-3.13-windows-aarch64 --locked --group installer 2>&1 | ForEach-Object { "$_" } | Out-File (Join-Path $logs "uv.log")
        if ($LASTEXITCODE -ne 0) { Write-Host "uv sync failed; see $logs\uv.log"; exit 2 }
    } finally { Pop-Location; $ErrorActionPreference = "Stop" }
    $stamp = ((Get-FileHash -LiteralPath (Join-Path $root "pyproject.toml")).Hash + (Get-FileHash -LiteralPath (Join-Path $root "uv.lock")).Hash)
    New-Item -ItemType Directory -Force (Join-Path $root ".emerald") | Out-Null
    [IO.File]::WriteAllText((Join-Path $root ".emerald\venv.stamp"), $stamp)
    $script:stub = Start-Process -FilePath (Join-Path $root ".venv\Scripts\python.exe") -WindowStyle Hidden -PassThru `
        -ArgumentList "-I `"$(Join-Path $PSScriptRoot 'stub_server.py')`" $StubPort `"$serveDir`" `"$($script:reqLog)`"" -RedirectStandardError (Join-Path $logs "stub.err")
    Start-Sleep -Seconds 1
    if ($script:stub.HasExited) { Write-Host "the stub server did not start; see $logs\stub.err"; exit 2 }

    foreach ($name in $script:scenarios.Keys) {
        if ($Only.Count -gt 0 -and -not ($Only | Where-Object { $name -like $_ })) { continue }
        $script:current = $name; $first = "{0:000}" -f ($script:runNo + 1)
        Write-Host ("  {0} (runs from {1:000})" -f $name, ($script:runNo + 1)) -ForegroundColor Cyan
        try { Reset-Tree; & $script:scenarios[$name] }
        catch { Check "no error: $($_.Exception.Message) (line $($_.InvocationInfo.ScriptLineNumber))" $false }
        # what a function returns and nobody takes is printed: a line that is only True or False, in any run of any scenario
        $stray = @(Get-ChildItem -LiteralPath $out -Filter "*.txt" | Where-Object { $_.BaseName -match '^\d{3,}$' -and $_.BaseName -ge $first -and (Read-Shared $_.FullName) -match '(?m)^[ \t]*(True|False)[ \t]*\r?$' })
        if ($stray.Count) { Check "no line of the output is only True or False (transcript $($stray.BaseName -join ', '))" $false }
    }
} finally {
    # the venv's python.exe is a launcher: end its child as well
    if ($script:stub -ne $null -and -not $script:stub.HasExited) { & taskkill.exe /PID $script:stub.Id /T /F | Out-Null }
    Remove-Menu
}
$bad = @($script:results | Where-Object { -not $_.Ok })
Write-Host ""
Write-Host ("{0} checks in {1} scenarios, {2} failed, {3:N0} s, {4} installer runs" -f $script:results.Count,
    @($script:results | Select-Object -ExpandProperty Scenario -Unique).Count, $bad.Count, ((Get-Date) - $t0).TotalSeconds, $script:runNo)
foreach ($b in $bad) { Write-Host ("  FAILED {0}: {1}" -f $b.Scenario, $b.What) -ForegroundColor Red }
if ($bad.Count -gt 0) { Write-Host "The transcripts are in $out"; exit 1 }
if (-not $KeepWork) { Remove-Item -LiteralPath $Work -Recurse -Force }
exit 0
