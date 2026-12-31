# tls-scenarios.ps1 - the scenarios of run-scenarios.ps1 (dot-sourced by it) on a network that opens HTTPS and signs it again:
# proxy_server.py --inspect with the certificates of make_certs.ps1. They are never put into Windows. So where a scenario
# needs a Windows that knows the network's root certificate, a uv.cmd in front of the real uv plays that part: when uv is asked for the
# certificates of Windows it hands uv the root certificate in uv's own way (SSL_CERT_FILE). That uv really reads Windows'
# list is checked by tls-uv-windows-list, with a site whose root certificate is in Windows and not in uv's list.

$script:certs = Join-Path $Work "certs"
$script:uvLog = Join-Path $Work "logs\uv-asked.log"
function New-Certs {
    if (Test-Path -LiteralPath "$($script:certs)\site.pem") { return }
    & (Join-Path $PSScriptRoot "make_certs.ps1") -Dir $script:certs
}
# A uv.cmd that notes which certificates it is asked for. $Trusts: the setting (UV_SYSTEM_CERTS, then SSL_CERT_FILE) under
# which the network's root certificate is known. $Says: it does not run uv but prints this and fails.
function New-UvStandIn([string]$Trusts = "", [string]$Says = "") {
    $d = Join-Path $Work "uv-stand-in"; New-Item -ItemType Directory -Force $d | Out-Null
    if (Test-Path -LiteralPath $script:uvLog) { Remove-Item -LiteralPath $script:uvLog -Force }
    # --version: the installer asks before it runs uv; answered here, so that the stand-in is taken and the log has only the runs.
    # python find: which Pythons there are, asked after a failure; answered by the real uv for the same reason.
    $l = @("@echo off", "if `"%~1`"==`"--version`" (`"$((Get-Command uv).Source)`" --version & exit /b 0)", "if not `"%~1`"==`"python`" goto run", "`"$((Get-Command uv).Source)`" %*", "exit /b %errorlevel%", ":run", ">>`"$($script:uvLog)`" echo system=%UV_SYSTEM_CERTS% older=%UV_NATIVE_TLS% file=%SSL_CERT_FILE%")
    if ($Trusts) { $l += "if `"%UV_SYSTEM_CERTS%%SSL_CERT_FILE%`"==`"$Trusts`" set `"SSL_CERT_FILE=$($script:certs)\root.pem`"" }
    if ($Says) { $l += "echo $Says 1>&2", "exit /b 2" } else { $l += "`"$((Get-Command uv).Source)`" %*" }
    [IO.File]::WriteAllText("$d\uv.cmd", ($l -join "`r`n") + "`r`n")
    return $d
}
function Get-UvAsked { if (Test-Path -LiteralPath $script:uvLog) { return @([IO.File]::ReadAllLines($script:uvLog)) } else { return @() } }
# Builds the Python environment anew, with nothing in uv's cache.
function Install-Python([string]$Name, [string]$StandIn, [hashtable]$Env = @{}) {
    $e = New-ProxyEnv; $e.UV_CACHE_DIR = Join-Path $Work "uv-empty-$Name"; $e.UV_PROJECT_ENVIRONMENT = Join-Path $Work "uv-venv-$Name"
    $e.UV_SYSTEM_CERTS = ""; $e.UV_NATIVE_TLS = ""; $e.SSL_CERT_FILE = ""; $e.SSL_CERT_DIR = ""
    if ($StandIn) { $e.PATH = "$StandIn;$env:PATH" }
    foreach ($k in $Env.Keys) { $e[$k] = $Env[$k] }
    $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile); Remove-Item -LiteralPath $stampFile
    try { Install @("-SkipModel", "-NonInteractive") @() $e } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
    $script:built = Test-Path -LiteralPath (Join-Path $e.UV_PROJECT_ENVIRONMENT "Lib\site-packages\huggingface_hub")
}
$script:certAdvice = { $text -match "does not trust the certificate" -and $text -match "has to be installed in Windows" -and $text -notmatch "Check your internet connection" }

# From the internet, about 20 MB each time: the Python packages, through the proxy that opens HTTPS.
Scenario "tls-uv" {
    New-Certs
    With-Proxy "none" -Inspect "$($script:certs)\site.pem" {
        Install-Python "windows" (New-UvStandIn "true")
        $asked = @(Get-UvAsked)
        Check "the Python packages arrive when Windows knows the network's certificate" ($code -eq 0 -and $script:built -and (Get-Proxied) -match "GET https://files\.pythonhosted\.org/\S+ 200")
        Check "uv is asked for the certificates of Windows at once, under its old name for them as well" ($asked.Count -eq 1 -and $asked[0] -match "^system=true older=true ")
        Check "nothing about certificates on the screen" ($text -notmatch "certificate")

        Install-Python "own-list" (New-UvStandIn "false")
        $asked = @(Get-UvAsked)
        Check "when only uv's own list knows the certificate, that one is tried next" ($code -eq 0 -and $script:built -and $asked.Count -eq 2 -and $asked[1] -match "^system=false older=false " -and $text -match "uv's own list")

        Install-Python "ssl-cert-file" (New-UvStandIn "true") @{ SSL_CERT_FILE = "$($script:certs)\other.pem" }
        $asked = @(Get-UvAsked)
        Check "an SSL_CERT_FILE is used first, and left out when it does not know the certificate" ($code -eq 0 -and $script:built -and $asked.Count -eq 2 -and $asked[0] -match "other\.pem$" -and $asked[1] -match "^system=true older=true file=$" -and $text -match "SSL_CERT_FILE")

        Install-Python "company-file" "" @{ SSL_CERT_FILE = "$($script:certs)\root.pem" }
        Check "an SSL_CERT_FILE with the network's certificate is enough" ($code -eq 0 -and $script:built -and $text -notmatch "WARN\].*certificate")

        Install-Python "nobody" ""
        Check "when nobody knows it, the installer names the certificate and what to do" ($code -eq 1 -and -not $script:built -and (& $script:certAdvice) -and (Test-Plain))
        $asked = [regex]::Match($text, "certificate that (\S+) answered with").Groups[1].Value
        Check "and the site that answered with it" ($asked -and (Get-Proxied) -match "TLS $([regex]::Escape($asked)) refused")
    }
    Install-Python "other-failure" (New-UvStandIn "" "error: no route to host") @{ HTTPS_PROXY = ""; HTTP_PROXY = "" }
    Check "another failure is tried once more, without a network, and does not speak of certificates" ($code -eq 1 -and (Get-UvAsked).Count -eq 2 -and $text -match "no route to host" -and $text -match "Check your internet connection" -and $text -notmatch "certificate" -and (Test-Plain))
}

# uv fetches from more than one site: the advice names the one that uv named, not always the package server.
Scenario "tls-names-the-site" {
    foreach ($c in @(@("Python itself", "error: Failed to download https://github.com/astral-sh/python.tar.gz: invalid peer certificate: UnknownIssuer", "github\.com"),
            @("an index with a password", "error: Failed to fetch https://me:s3cret@packages.example:8443/simple/: invalid peer certificate: UnknownIssuer", "packages\.example"),
            @("no address", "error: invalid peer certificate: UnknownIssuer", "the package server"))) {
        Install-Python "names" (New-UvStandIn "" $c[1]) @{ HTTPS_PROXY = ""; HTTP_PROXY = "" }
        Check "$($c[0]): the advice names the site" ($code -eq 1 -and (& $script:certAdvice) -and $text -match "certificate that $($c[2]) answered with" -and (Test-Plain))
    }
}

# One request to a site of Windows Update, whose root certificate is in Windows and in no other list.
Scenario "tls-uv-windows-list" {
    $t = Join-Path $Work "uv-windows-list.ps1"
    [IO.File]::WriteAllText($t, @'
param([string]$Installer, [string]$Folder)
. (Join-Path $Installer "common.ps1"); . (Join-Path $Installer "proxy.ps1")
[IO.File]::WriteAllText("$Folder\one.in", "emerald-no-such-package`n")
$a = @("pip", "compile", "--no-cache", "--default-index", "https://settings-win.data.microsoft.com/simple/", "$Folder\one.in")
$env:UV_SYSTEM_CERTS = "false"; & uv @a; Write-Output "== with the installer"
Invoke-Uv "uv" $a
Write-Output "exit $LASTEXITCODE, certificate refused: $script:CertRefused, setting after it: $env:UV_SYSTEM_CERTS"
'@)
    Invoke-Script $t @("-Installer", (Join-Path $script:root "installer"), "-Folder", $Work) @() @{ SSL_CERT_FILE = ""; SSL_CERT_DIR = "" }
    $part = $text -split "== with the installer"
    Check "uv's own list does not know the site" ($part[0] -notmatch "not found in the package registry")
    Check "as the installer runs uv, Windows' list lets it in" ($part[1] -match "not found in the package registry" -and $text -match "certificate refused: False")
    Check "the user's setting is back afterwards" ($text -match "setting after it: false")
}

Scenario "tls-untrusted" {
    New-Certs
    With-Proxy "none" -Inspect "$($script:certs)\site.pem" -NoCublas {
        $e = New-ProxyEnv; $e.SSL_CERT_FILE = ""
        Install @("-Models", "muse", "-NonInteractive", "-CublasVersion", "test") @() $e
        Check "the first download stops at once and names the certificate" ($code -eq 1 -and (& $script:certAdvice) -and $text -match "nvidia\.test" -and $text -notmatch "retrying" -and (Test-Plain))
    }
    With-Proxy "none" -Inspect "$($script:certs)\site.pem" {
        $e = New-ProxyEnv; $e.SSL_CERT_FILE = ""; $e.HF_ENDPOINT = "https://hub.test:$StubPort"
        Install @("-Models", "muse", "-NonInteractive") @() $e
        Check "a pack: at once as well, without huggingface_hub" ($code -eq 1 -and (& $script:certAdvice) -and $text -notmatch "retrying|trying huggingface_hub" -and (Test-Plain))
        Install @("-Models", "cascade3", "-NonInteractive") @() $e
        Check "Cascade-3's file list" ($code -eq 1 -and $text -match "does not trust the certificate" -and $text -notmatch "Check the connection" -and (Test-Plain))

        # Python takes the root certificate from SSL_CERT_FILE, also one without the extensions its own check wants; curl knows only Windows' list
        $bf16 = Join-Path $script:root "models\.cascade3-bf16"; New-Item -ItemType Directory -Force $bf16 | Out-Null
        $rev = [regex]::Match([IO.File]::ReadAllText((Join-Path $script:root "installer\common.ps1")), '"([0-9a-f]{40})"\s+SourceBytes').Groups[1].Value
        [IO.File]::WriteAllText((Join-Path $bf16 "revision-files.txt"), "{`"key`": `"nvidia/Nemotron-Labs-Cascade-3-30B-A3B@$rev`", `"files`": [{`"path`": `"README.md`", `"size`": 9, `"git`": `"0`"}]}")
        Remove-Item -LiteralPath $script:proxyLog -Force
        $e.SSL_CERT_FILE = "$($script:certs)\root.pem"
        Install @("-Models", "cascade3", "-NonInteractive") @() $e
        $log = Get-Proxied
        Check "Python accepts a root certificate as plain as some networks have it" ($log -match "GET https://hub\.test/api/models/\S+ 404")
        Check "curl stops at the first refusal and names the certificate" ($code -eq 1 -and @([regex]::Matches($log, "TLS hub\.test refused")).Count -eq 1 -and $text -match "README\.md: .*does not trust the certificate" -and (Test-Plain))

        $e.SSL_CERT_FILE = ""
        $t = Join-Path $Work "hf-fetch.ps1"
        [IO.File]::WriteAllText($t, "& '$($script:root)\.venv\Scripts\python.exe' -I '$($script:root)\installer\hf-fetch.py' some/repo a.bin main '$Work\hf'; exit `$LASTEXITCODE")
        Invoke-Script $t @() @() $e
        Check "huggingface_hub's failure names it too" ($code -eq 3 -and $text -match "does not trust the certificate")
    }
}
