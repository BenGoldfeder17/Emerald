# scenarios-download.ps1 - scenarios about wrong answers from the network, the pauses between tries, and NVIDIA's cuBLAS.
# Dot-sourced by run-scenarios.ps1, whose functions they use. ASCII only.
# A hotel's or company's network may answer a request with a web page of its own and a status of success.

# Muse is on the stub, whose next answers are $Faults; its first $Have bytes are here already.
function Set-MuseHub([string]$Faults = "", [int]$Have = 0) {
    Reset-Tree
    $f = Join-Path $serveDir $names["muse"]; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $f
    if ($Faults) { [IO.File]::WriteAllText("$f.faults", ($Faults -replace ' ', "`n")) }
    if ($Have) {
        New-Item -ItemType Directory -Force (Join-Path $root "models") | Out-Null
        [IO.File]::WriteAllBytes((Get-MusePart), [byte[]]([IO.File]::ReadAllBytes($f)[0..($Have - 1)]))
    }
}
function Get-MusePart { return (Join-Path $root ("models\" + $names["muse"] + ".part")) }
function Get-Arrived {      # how many bytes are here when they are the pack's own, -1 without any, -2 when others are among them
    if (-not (Test-Path -LiteralPath (Get-MusePart))) { return -1 }
    $h = [BitConverter]::ToString([IO.File]::ReadAllBytes((Get-MusePart))); $w = [BitConverter]::ToString([IO.File]::ReadAllBytes((Join-Path $packs $names["muse"])))
    if ($h -and -not $w.StartsWith($h, [StringComparison]::Ordinal)) { return -2 }
    return (Get-Item -LiteralPath (Get-MusePart)).Length
}
function Get-Asked([string]$Name) { return ([regex]::Matches((Get-Requests), "GET \S*" + [regex]::Escape($Name))).Count }
$script:otherAdvice = { $text -match "\[FAIL\][^\n]*The server sent something else than the expected file[^\n]*newer Emerald[^\n]*What arrived is kept" -and $text -notmatch "A page of the network" -and (Test-Plain) }
$script:pageAdvice = { $text -match "\[FAIL\][^\n]*A page of the network answered instead of the file[^\n]*sign in[^\n]*again" -and $text -match "What arrived is kept" -and (Test-Plain) }

Scenario "download-page" {
    foreach ($c in @(@("page", "a page of the network"), @("page-open", "one that does not say its length"), @("other", "a part of another file"),
            @("start", "a part of the right length from another place"), @("total", "one of a file of another size"),
            @("bare", "one without any header"), @("plain", "one that is named plain text"), @("binary", "another file without its length"),
            @("511", "the status for sign-in pages (HTTP 511)"))) {
        Set-MuseHub "$($c[0]) $($c[0])" 3000000
        Install @("-Models", "muse", "-NonInteractive")
        Check "$($c[1]), twice: what arrived stays as it is" ((Get-Arrived) -eq 3000000)
        $advice = if ($c[0] -in "other", "start", "total", "bare", "binary") { $script:otherAdvice } else { $script:pageAdvice }      # not named as text: perhaps another file
        Check "  it asks twice and stops with what to do" ($code -eq 1 -and (Get-Asked $names["muse"]) -eq 2 -and (& $advice) -and $text -notmatch "trying huggingface_hub")
        Install @("-Models", "muse", "-NonInteractive")
        Check "  the next run goes on from there and ends right" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "resuming at 3 MB")
    }
    Set-MuseHub "page" 3000000
    Install @("-Models", "muse", "-NonInteractive")
    Check "once: the same run goes on" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "resuming at 3 MB" -and $text -match "WARN\][^\n]*page")
}
Scenario "download-page-first" {
    foreach ($fault in "page", "page-open", "other", "bare", "plain") {
        Set-MuseHub "$fault cut:2500000 $fault"
        Install @("-Models", "muse", "-NonInteractive")
        Check "'$fault' before the first byte and after a cut: the file ends right, and its hash comes with it" ($code -eq 0 -and (Test-Pack "muse") -and $text -notmatch "hashing .* to compare it")
    }
    Set-MuseHub "page page"
    Install @("-Models", "muse", "-NonInteractive")
    Check "twice with nothing here yet: huggingface_hub is not started, and nothing is left behind" ($code -eq 1 -and (& $script:pageAdvice) -and $text -notmatch "trying huggingface_hub" -and (Get-Arrived) -eq -1 -and (Get-Asked $names["muse"]) -eq 2)
}
Scenario "download-right-answers" {      # which must not be taken for a page
    Set-MuseHub "open"
    Install @("-Models", "muse", "-NonInteractive")
    Check "a file whose length the server does not say" ($code -eq 0 -and (Test-Pack "muse"))
    Set-MuseHub "open:2500000"
    Install @("-Models", "muse", "-NonInteractive")
    Check "the same, ending early: it goes on, and says why" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "WARN\][^\n]*interrupted \([^)]+\)" -and $text -match "resuming at")
    Set-MuseHub "open" 3000000
    Install @("-Models", "muse", "-NonInteractive")
    Check "the same from its first byte, although only the rest was asked for" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "going on behind the 3 MB that are here")
    Set-MuseHub "open:2000000 open:4000000 bare" 3000000
    Install @("-Models", "muse", "-NonInteractive")
    Check "ending early, before and behind what is here, with a page after it: nothing is lost" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "resuming at 4 MB")
    Set-MuseHub "416 page page" 3000000
    Install @("-Models", "muse", "-NonInteractive")
    Check "a refusal of the place to go on at (HTTP 416) deletes nothing by itself" ($code -eq 1 -and (Get-Arrived) -eq 3000000)
    Set-MuseHub "416" 3000000
    Install @("-Models", "muse", "-NonInteractive")
    Check "after it the file is fetched from its first byte" ($code -eq 0 -and (Test-Pack "muse") -and (Get-Requests) -match "NVFP4\.basalt 200 emerald")
}
# The pauses, written down instead of waited for.
Scenario "download-waits" {
    $t = Join-Path $Work "download-waits.ps1"
    [IO.File]::WriteAllText($t, @'
param([string]$Installer, [string]$Url, [string]$File, [int64]$Size, [switch]$Full)
. (Join-Path $Installer "common.ps1"); . (Join-Path $Installer "proxy.ps1"); . (Join-Path $Installer "install-onedrive.ps1")      # as install.ps1 loads them
$script:RetrySeconds = 3; $slept = New-Object Collections.ArrayList
function Start-Sleep([double]$Seconds, [double]$Milliseconds) { [void]$slept.Add($Seconds + $Milliseconds / 1000) }
if ($Full) {
    Add-Type -TypeDefinition 'public class FullDisk : System.IO.FileStream { public FullDisk(string p) : base(p, System.IO.FileMode.Append) {} public override void Write(byte[] b, int o, int n) { base.Write(b, o, 1000); throw new System.IO.IOException("no room", unchecked((int)0x80070070)); } }'
    function New-Object { if ($args[0] -eq "IO.FileStream") { return [FullDisk]::new($args[1][0]) } else { Microsoft.PowerShell.Utility\New-Object @args } }
}
try { Get-Download $Url $File $Size; Write-Output "arrived" } catch { Write-Output "failed: $($_.Exception.Message)" }
Write-Output "slept = $($slept -join ' ')."
'@)
    $f = Join-Path $serveDir "waits.bin"; $got = Join-Path $Work "waits.bin"
    [IO.File]::WriteAllBytes($f, (New-Object byte[] 3000000))
    function Get-Waits([string]$Faults, [string[]]$More = @()) {
        foreach ($o in $got, "$got.part", $script:reqLog) { if (Test-Path -LiteralPath $o) { Remove-Item -LiteralPath $o -Force } }
        [IO.File]::WriteAllText("$f.faults", ($Faults -replace ' ', "`n"))
        Invoke-Script $t (@("-Installer", (Join-Path $script:root "installer"), "-Url", "http://127.0.0.1:$StubPort/waits.bin", "-File", $got, "-Size", "3000000") + $More) @() @{ HTTPS_PROXY = ""; HTTP_PROXY = ""; ALL_PROXY = "" }
    }
    Get-Waits "cut:500000 cut:500000 cut:500000 cut:500000"
    Check "a server that cuts the connection again and again: no pause after one that brought something" ($text -match "(?m)^arrived" -and $text -match "slept = \.")
    Get-Waits "503 503 503 503 503 503 503 503"
    Check "nothing comes: the pauses grow to 30 s, and it ends after eight tries, without one after the last" ($text -match "failed: [^\n]*8 attempts[^\n]*503" -and $text -match "slept = 3 6 12 24 30 30 30\." -and (Get-Asked "waits.bin") -eq 8)
    Get-Waits "cut:500000 503 503 cut:500000 503"
    Check "after new bytes they begin again" ($text -match "(?m)^arrived" -and $text -match "slept = 3 6 3\.")
    Get-Waits "page"
    Check "a page: 3 s" ($text -match "(?m)^arrived" -and $text -match "slept = 3\.")
    Get-Waits "" @("-Full")
    Check "a disk without room: it stops at once and says so" ($text -match "failed: [^\n]*no room" -and $text -match "slept = \." -and (Get-Asked "waits.bin") -eq 1)
}

# ---- NVIDIA's cuBLAS, from two places
# A miniature of the package on PyPI, one of the archive on NVIDIA's server with its list ($Other: with other DLLs in it), their
# addresses and hashes in the scratch copy, and no DLL in bin\. The next answers for the package are $Faults.
$script:blas = "cublas64_13.dll", "cublasLt64_13.dll"; $script:wheel = "nvidia_cublas-13.8.0.4-py3-none-win_arm64.whl"
function Set-DllHead([byte[]]$Bytes) {      # the head of a program file with one section, which reaches to the last byte
    [Array]::Clear($Bytes, 0, 1024); $Bytes[0] = 0x4D; $Bytes[1] = 0x5A; $Bytes[60] = 128; $Bytes[128] = 0x50; $Bytes[129] = 0x45
    $Bytes[134] = 1; $Bytes[148] = 240; $Bytes[152] = 0x0B; $Bytes[153] = 0x02
    [BitConverter]::GetBytes([int]($Bytes.Length - 1024)).CopyTo($Bytes, 392 + 16); [BitConverter]::GetBytes([int]1024).CopyTo($Bytes, 392 + 20)
}
function New-BlasZip([string]$Path, [string]$Folder, [string]$Kind) {
    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Force }
    $za = [IO.Compression.ZipFile]::Open($Path, "Create")
    try {
        foreach ($d in $script:blas) {
            $b = New-Object byte[] 1500000; (New-Object Random ($Kind.Length * 100 + $d.Length)).NextBytes($b); Set-DllHead $b
            $s = $za.CreateEntry("$Folder/$d").Open(); try { $s.Write($b, 0, $b.Length) } finally { $s.Close() }
            $h = [Security.Cryptography.SHA256]::Create().ComputeHash($b)
            $script:blasSha["$Kind $d"] = ([BitConverter]::ToString($h) -replace '-', '').ToLower()
        }
    } finally { $za.Dispose() }
}
function Set-Blas([string]$Faults = "", [switch]$Other) {
    Reset-Tree; $script:blasSha = @{}
    foreach ($d in $script:blas) { $p = Join-Path $script:root "bin\$d"; if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
    $whl = Join-Path $serveDir $script:wheel; $zip = Join-Path $serveDir "libcublas-windows-arm64-13.8.0.4-archive.zip"
    New-BlasZip $whl "nvidia/cu13/bin/arm64" "good"
    New-BlasZip $zip "libcublas-windows-arm64-13.8.0.4-archive/bin/arm64" $(if ($Other) { "another" } else { "good" })
    $zipSha = (Get-FileHash -LiteralPath $zip).Hash.ToLower()
    [IO.File]::WriteAllText((Join-Path $serveDir "redistrib_13.4.2.json"), "{`"libcublas`": {`"version`": `"13.8.0.4`", `"windows-arm64`": {`"relative_path`": `"$(Split-Path -Leaf $zip)`", `"sha256`": `"$zipSha`", `"size`": `"$((Get-Item -LiteralPath $zip).Length)`"}}}")
    if ($Faults) { [IO.File]::WriteAllText("$whl.faults", ($Faults -replace ' ', "`n")) }
    $t = [IO.File]::ReadAllText((Join-Path $InstallerDir "install-cublas.ps1")) -replace 'https://files\.pythonhosted\.org/[^"]*/', "http://127.0.0.1:$StubPort/"
    $t = $t.Replace("https://developer.download.nvidia.com/compute/cuda/redist/", "http://127.0.0.1:$StubPort/")
    $t += "`r`n`$script:CublasWheel.Size = [int64]$((Get-Item -LiteralPath $whl).Length); `$script:CublasWheel.Sha = `"$((Get-FileHash -LiteralPath $whl).Hash.ToLower())`"; `$script:CublasZipSha = @{ `"13.4.2`" = `"$zipSha`" }"
    foreach ($d in $script:blas) { $t += "; `$script:CublasDlls[`"$d`"] = `"$($script:blasSha["good $d"])`"" }
    [IO.File]::WriteAllText((Join-Path $script:root "installer\install-cublas.ps1"), $t + "`r`n")
}
function Test-Blas([string]$Kind = "good") {      # both DLLs are there and right, and nothing else is left of them
    foreach ($d in $script:blas) { $p = Join-Path $script:root "bin\$d"; if (-not (Test-Path -LiteralPath $p) -or (Get-FileHash -LiteralPath $p).Hash -ine $script:blasSha["$Kind $d"]) { return $false } }
    return @(Get-ChildItem -LiteralPath (Join-Path $script:root ".emerald\downloads"), (Join-Path $script:root "bin") -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "cublas" }).Count -eq 2
}
function Test-NoBlas { return @(Get-ChildItem -LiteralPath (Join-Path $script:root "bin") -Force | Where-Object { $_.Name -match "cublas" }).Count -eq 0 }
function With-BlasBack([scriptblock]$Body) {      # the other scenarios need the scratch tree's own ones
    $aside = Join-Path $Work "blas-aside"; New-Item -ItemType Directory -Force $aside | Out-Null
    foreach ($d in $script:blas) { Move-Item -LiteralPath (Join-Path $script:root "bin\$d") -Destination $aside -Force }
    try { & $Body } finally {
        foreach ($d in $script:blas) { Move-Item -LiteralPath (Join-Path $aside $d) -Destination (Join-Path $script:root "bin\$d") -Force }
        Copy-Item -LiteralPath (Join-Path $InstallerDir "install-cublas.ps1") -Destination (Join-Path $script:root "installer") -Force -ErrorAction SilentlyContinue
    }
}
Scenario "cublas-from-pypi" {
    With-BlasBack {
        Set-Blas
        Install (@("-Models", "qwen4", "-DryRun") + $link)
        Check "a dry run names the package and changes nothing" ($code -eq 0 -and $text -match "would: download [^\n]*$([regex]::Escape($script:wheel))" -and (Test-NoBlas) -and (Get-Requests) -eq "")
        Install (@("-Models", "qwen4") + $link)
        Check "both DLLs come from NVIDIA's package on PyPI, and NVIDIA's server is not asked" ($code -eq 0 -and (Test-Blas) -and (Get-Asked $script:wheel) -eq 1 -and (Get-Asked "redistrib") -eq 0)
        Install (@("-Models", "qwen4") + $link)
        Check "the next run finds them" ($code -eq 0 -and $text -match "already done: both DLLs" -and (Get-Asked $script:wheel) -eq 1)
        $p = Join-Path $script:root "bin\$($script:blas[1])"; $b = [IO.File]::ReadAllBytes($p); [IO.File]::WriteAllBytes($p, [byte[]]($b[0..1199999]))
        Install (@("-Models", "qwen4") + $link)
        Check "a DLL that an older version left cut off is fetched again" ($code -eq 0 -and (Test-Blas) -and $text -match "missing or cut off: $($script:blas[1])")
        $b = New-Object byte[] 1100000; Set-DllHead $b; $b[5000] = 7; [IO.File]::WriteAllBytes($p, $b); $n = Get-Asked $script:wheel
        Install (@("-Models", "qwen4") + $link)
        Check "a whole one of another version stays" ($code -eq 0 -and $text -match "already done: both DLLs" -and (Get-Asked $script:wheel) -eq $n -and (Get-Item -LiteralPath $p).Length -eq 1100000)
        Set-Blas "cut:900000 cut:900000"
        Install (@("-Models", "qwen4") + $link)
        Check "cut off twice, it goes on" ($code -eq 0 -and (Test-Blas) -and $text -match "resuming at" -and (Get-Asked "redistrib") -eq 0)
        Install @("-CheckModelOnHub")
        Check "-CheckModelOnHub looks for it as well" ($text -match "cuBLAS[^\n]*: \d+ bytes matches")
    }
}
Scenario "cublas-second-way" {
    With-BlasBack {
        foreach ($c in @(@("404", "PyPI does not have it any more"), @("page page", "a page of the network answers for PyPI"), @("cut:900000 503 503 503", "PyPI goes silent half way"))) {
            Set-Blas $c[0]
            Install (@("-Models", "qwen4") + $link)
            Check "$($c[1]): NVIDIA's own server, and nothing is left behind" ($code -eq 0 -and (Test-Blas) -and (Get-Asked "libcublas-windows-arm64") -eq 1 -and $text -match "WARN\][^\n]*PyPI" -and (Test-Plain))
        }
        Set-Blas; $whl = Join-Path $serveDir $script:wheel; $b = [IO.File]::ReadAllBytes($whl); $b[4000] = $b[4000] -bxor 1; [IO.File]::WriteAllBytes($whl, $b)
        Install (@("-Models", "qwen4") + $link)
        Check "a package with another SHA-256 is not unpacked, and NVIDIA's server is asked" ($code -eq 0 -and (Test-Blas) -and $text -match "WARN\][^\n]*SHA-256")
        Set-Blas "404" -Other
        Install (@("-Models", "qwen4") + $link)
        Check "an archive with other DLLs than the pinned ones: none of them gets into bin\" ($code -eq 1 -and (Test-NoBlas) -and $text -match "\[FAIL\][^\n]*SHA-256" -and (Test-Plain))
        Set-Blas "407"
        Install (@("-Models", "qwen4") + $link)
        Check "a proxy that refuses the sign-in is asked once, not again for the second way" ($code -eq 1 -and (Get-Asked "redistrib") -eq 0 -and $text -match "refused the sign-in \(HTTP 407\)" -and (Test-NoBlas))
        Set-Blas "page page"; [IO.File]::WriteAllText((Join-Path $serveDir "redistrib_13.4.2.json.faults"), "page`npage")
        Install (@("-Models", "qwen4") + $link)
        Check "a page for both: it stops and says what to do" ($code -eq 1 -and (& $script:pageAdvice) -and (Test-NoBlas))
        # what refused PyPI is not what goes wrong with a pack later: huggingface_hub still gets its chance
        Set-Blas "page page"; Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
        [IO.File]::WriteAllText((Join-Path $serveDir ($names["muse"] + ".refuse")), "emerald-installer")
        Install @("-Models", "muse", "-NonInteractive")
        Check "and it is forgotten in the later steps" ($code -eq 0 -and (Test-Blas) -and (Test-Pack "muse") -and $text -match "trying huggingface_hub")
    }
}
