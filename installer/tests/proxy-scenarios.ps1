# proxy-scenarios.ps1 - the scenarios of run-scenarios.ps1 (dot-sourced by it) that install through a proxy: proxy_server.py,
# with a name and password, with the Windows sign-in, or refusing everybody. The addresses of Hugging Face and NVIDIA in the
# scratch copy become names that only the proxy knows, so that what arrives came through it.

$script:proxyPort = $StubPort + 1000
$script:proxyLog = Join-Path $Work "logs\proxy.log"
$script:proxyBat = Join-Path $Work "through-proxy.ps1"

# Runs $Body with the proxy up, the renamed addresses in the installer and the cuBLAS stand-ins in the stub.
# -Inspect <file.pem>: the proxy opens HTTPS with this certificate, and the renamed addresses are https.
# -Closes 1.0|1.1: it speaks that HTTP and closes the connection after a 407 without saying so.
function With-Proxy([string]$SignIn, [scriptblock]$Body, [string]$Name = "", [string]$Password = "", [switch]$NoCublas, [string]$Inspect = "", [string]$Closes = "") {
    if (Test-Path -LiteralPath $script:proxyLog) { Remove-Item -LiteralPath $script:proxyLog -Force }
    $a = "-I `"$(Join-Path $PSScriptRoot 'proxy_server.py')`" $($script:proxyPort) `"$($script:proxyLog)`" $SignIn"
    if ($Name) { $a += " `"$Name`" `"$Password`"" }
    if ($Inspect) { $a += " --inspect `"$Inspect`"" }
    if ($Closes) { $a += " --closes $Closes" }
    $http = $(if ($Inspect) { "https" } else { "http" })
    $p = Start-Process -FilePath (Join-Path $script:root ".venv\Scripts\python.exe") -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $logs "proxy.err")
    $file = Join-Path $script:root "installer\install.ps1"; $was = [IO.File]::ReadAllText($file)
    $cublas = Join-Path $script:root "installer\install-cublas.ps1"; $cublasWas = [IO.File]::ReadAllText($cublas)
    $aside = Join-Path $Work "cublas-aside"
    try {
        [IO.File]::WriteAllText($file, $was.Replace("http://127.0.0.1:$StubPort", "${http}://hub.test:$StubPort"))
        [IO.File]::WriteAllText($cublas, $cublasWas.Replace("https://developer.download.nvidia.com/compute/cuda/redist/", "${http}://nvidia.test:$StubPort/"))
        if ($NoCublas) {
            New-Item -ItemType Directory -Force $aside | Out-Null
            Get-ChildItem -LiteralPath (Join-Path $script:root "bin") -Filter "cublas*.dll" | Move-Item -Destination $aside -Force
            $z = Join-Path $Work "cublas-zip"; New-Item -ItemType Directory -Force (Join-Path $z "bin\arm64") | Out-Null
            foreach ($d in "cublas64_13.dll", "cublasLt64_13.dll") { [IO.File]::WriteAllBytes((Join-Path $z "bin\arm64\$d"), (New-Object byte[] 1500000)) }
            $zip = Join-Path $serveDir "libcublas.zip"
            Compress-Archive -Path (Join-Path $z "bin") -DestinationPath $zip -Force
            [IO.File]::WriteAllText((Join-Path $serveDir "redistrib_test.json"), "{`"libcublas`": {`"version`": `"1`", `"windows-arm64`": {`"relative_path`": `"libcublas.zip`", `"sha256`": `"$((Get-FileHash -LiteralPath $zip).Hash)`", `"size`": `"$((Get-Item -LiteralPath $zip).Length)`"}}}")
        }
        Start-Sleep -Milliseconds 700
        & $Body
    } finally {
        & taskkill.exe /PID $p.Id /T /F | Out-Null
        [IO.File]::WriteAllText($file, $was); [IO.File]::WriteAllText($cublas, $cublasWas)
        if (Test-Path -LiteralPath $aside) { Get-ChildItem -LiteralPath $aside | Move-Item -Destination (Join-Path $script:root "bin") -Force }
    }
}
function Get-Proxied { if (Test-Path -LiteralPath $script:proxyLog) { return [IO.File]::ReadAllText($script:proxyLog) } else { return "" } }
function New-ProxyEnv([string]$Who = "") {      # what a user sets; both, since the stub has no https
    $a = "http://$(if ($Who) { "$Who@" })127.0.0.1:$($script:proxyPort)"
    return @{ HTTPS_PROXY = $a; HTTP_PROXY = $a; ALL_PROXY = ""; NO_PROXY = ""; HF_ENDPOINT = "http://hub.test:$StubPort" }
}
# As a user whose proxy is the one set in Windows: the same object .NET has it in, without a change to this computer.
function Install-WindowsProxy([string[]]$ArgList) {
    [IO.File]::WriteAllText($script:proxyBat, "[Net.WebRequest]::DefaultWebProxy = New-Object Net.WebProxy('http://127.0.0.1:$($script:proxyPort)')`r`n& '$((Join-Path $script:root 'installer\install.ps1').Replace("'", "''"))' $($ArgList -join ' ') -StartMenuName '$StartMenuName'`r`nexit `$LASTEXITCODE`r`n")
    Invoke-Script $script:proxyBat @() @() @{ HTTPS_PROXY = ""; HTTP_PROXY = ""; ALL_PROXY = ""; NO_PROXY = ""; HF_ENDPOINT = "http://hub.test:$StubPort" }
}
function Test-Plain { return ($text -notmatch "CategoryInfo|FullyQualifiedErrorId|At line:|\.ps1:\d+") }      # no raw PowerShell error
function Test-Secret([string]$Secret) {         # true when it is nowhere: not on the screen, not in a file of the installation
    $left = @(Get-ChildItem -LiteralPath $script:root -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -lt 5MB -and $_.FullName -notmatch '\\(\.venv|bin|src|tests|third_party)\\' } | Select-String -SimpleMatch $Secret -List)
    return ($text -notlike "*$Secret*" -and $left.Count -eq 0)
}
$script:adviceShown = { $text -match "refused the sign-in \(HTTP 407\)" -and $text -match "HTTPS_PROXY = 'http://NAME:PASSWORD@127\.0\.0\.1:$($script:proxyPort)'" }

Scenario "proxy-name-and-password" {
    With-Proxy "basic" -Name "CORP\user" -Password "p@ss:w/rd%" -NoCublas {
        Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
        [IO.File]::WriteAllText((Join-Path $serveDir ($names["muse"] + ".faults")), "cut:2000000")
        Install @("-Models", "muse", "-NonInteractive", "-CublasVersion", "test") @() (New-ProxyEnv "CORP%5Cuser:p%40ss%3Aw%2Frd%25")
        $log = Get-Proxied
        Check "installs through a proxy of HTTPS_PROXY that asks for a name and password" ($code -eq 0 -and (Test-Pack "muse") -and $text -match "extracted cublas64_13\.dll")
        Check "the list, cuBLAS and the pack came through it, signed in" ($log -match "redistrib_test\.json 200 basic" -and $log -match "libcublas\.zip 200 basic" -and $log -match "NVFP4\.basalt 200 basic")
        Check "a download that is cut off goes on through it" ($log -match "NVFP4\.basalt 206 basic" -and $text -match "resuming at")
        Check "it says which proxy, and the password is nowhere" ($text -match "through the proxy 127\.0\.0\.1:$($script:proxyPort) \(from HTTPS?_PROXY\)" -and (Test-Secret "p@ss") -and (Test-Secret "p%40ss"))
    }
}
foreach ($kind in "ntlm", "negotiate") {
    Scenario "proxy-windows-$kind" ([scriptblock]::Create(@"
    With-Proxy "$kind" -NoCublas {
        Copy-Item -LiteralPath (Join-Path `$packs `$names["muse"]) -Destination `$serveDir
        Install-WindowsProxy @("-Models", "muse", "-NonInteractive", "-CublasVersion", "test")
        `$log = Get-Proxied
        Check "installs through the proxy set in Windows with the Windows sign-in" (`$code -eq 0 -and (Test-Pack "muse") -and `$log -match "libcublas\.zip 200 $kind" -and `$log -match "NVFP4\.basalt 200 $kind")
        Check "and says so" (`$text -match "through the proxy 127\.0\.0\.1:`$(`$script:proxyPort) \(from Windows' settings\)")
        Remove-Item -LiteralPath (Join-Path `$script:root "models\`$(`$names['muse'])") -Force
        Remove-Item -LiteralPath `$script:proxyLog -Force
        [IO.File]::WriteAllText((Join-Path `$serveDir (`$names["muse"] + ".refuse")), "emerald-installer")
        Install-WindowsProxy @("-Models", "muse", "-NonInteractive")
        Check "huggingface_hub, which knows no Windows sign-in, gets through as well" (`$code -eq 0 -and (Test-Pack "muse") -and `$text -match "trying huggingface_hub" -and (Get-Requests) -match "GET \S+NVFP4\.basalt 200 (?!emerald)")
        `$bf16 = Join-Path `$script:root "models\.cascade3-bf16"; New-Item -ItemType Directory -Force `$bf16 | Out-Null
        [IO.File]::WriteAllText((Join-Path `$serveDir "README.md"), "a licence")
        `$rev = [regex]::Match([IO.File]::ReadAllText((Join-Path `$script:root "installer\common.ps1")), '"([0-9a-f]{40})"\s+SourceBytes').Groups[1].Value
        [IO.File]::WriteAllText((Join-Path `$bf16 "revision-files.txt"), "{```"key```": ```"nvidia/Nemotron-Labs-Cascade-3-30B-A3B@`$rev```", ```"files```": [{```"path```": ```"README.md```", ```"size```": 9, ```"git```": ```"c9703d4e181dc44d14bfeea8ea1ee3b97bbd570f```"}]}")
        Install-WindowsProxy @("-Models", "cascade3", "-NonInteractive")
        Check "and so do Python and curl for Cascade-3" ((Get-Proxied) -match "/tree/\S+ 404 $kind" -and (Get-Requests) -match "GET \S+README\.md 200 curl/" -and `$text -match "checked: 1 files")
    }
"@))
}
Scenario "proxy-refused" {
    With-Proxy "deny" -NoCublas {
        Install @("-Models", "muse", "-NonInteractive", "-CublasVersion", "test") @() (New-ProxyEnv)
        Check "the first download stops at once and says what to do" ($code -eq 1 -and (& $script:adviceShown) -and $text -match "did not accept your Windows sign-in" -and $text -notmatch "retrying")
        Check "no raw error" (Test-Plain)
        Check "it was asked for once" ((Get-Requests) -eq "" -and @((Get-Proxied) -split "`n" | Where-Object { $_ -match "redistrib" }).Count -le 3)
        Install-WindowsProxy @("-Models", "muse", "-NonInteractive", "-CublasVersion", "test")
        Check "the same with the proxy set in Windows" ($code -eq 1 -and (& $script:adviceShown) -and (Test-Plain))
        Remove-Item -LiteralPath $script:proxyLog -Force
        Install @("-Models", "muse", "-NonInteractive", "-CublasVersion", "test") @() (New-ProxyEnv "someone:s3cretword")
        Check "a wrong password is named as one, and not printed" ($code -eq 1 -and (& $script:adviceShown) -and $text -match "did not accept the name and password" -and (Test-Secret "s3cretword"))
    }
    With-Proxy "deny" {
        Install @("-Models", "muse", "-NonInteractive") @() (New-ProxyEnv)
        Check "a pack: at once as well, without huggingface_hub" ($code -eq 1 -and (& $script:adviceShown) -and $text -notmatch "retrying|trying huggingface_hub" -and (Test-Plain))
        Install @("-Models", "cascade3", "-NonInteractive") @() (New-ProxyEnv)
        Check "Cascade-3" ($code -eq 1 -and (& $script:adviceShown) -and (Test-Plain))
        $e = New-ProxyEnv; $e.UV_CACHE_DIR = Join-Path $Work "uv-empty"; $e.UV_PROJECT_ENVIRONMENT = Join-Path $Work "uv-venv"
        $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile); Remove-Item -LiteralPath $stampFile
        try { Install @("-SkipModel", "-NonInteractive") @() $e } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
        Check "the Python packages" ($code -eq 1 -and (& $script:adviceShown) -and (Test-Plain))
        Check "for which uv opens many connections: only the first one tries to sign in" (@((Get-Proxied) -split "`n" | Where-Object { $_ -match "files\.pythonhosted\.org" }).Count -in 1, 2, 3)
    }
}
# Proxies that end the connection with the 407: HTTP/1.0 does it by default, and some do it without a "Connection: close".
Scenario "proxy-closes-after-407" {
    $t = Join-Path $Work "proxy-closes.ps1"
    [IO.File]::WriteAllText($t, @'
param([string]$Installer, [string]$Url, [string]$File)
. (Join-Path $Installer "common.ps1"); . (Join-Path $Installer "proxy.ps1")
$ErrorActionPreference = "Continue"
if (-not $env:HTTP_PROXY) { [Net.WebRequest]::DefaultWebProxy = New-Object Net.WebProxy($env:TEST_WINDOWS_PROXY) }
try { Get-Download $Url $File 5; Write-Output "net = $([IO.File]::ReadAllText($File))" } catch { Write-Output "net failed: $($_.Exception.Message)" }
Invoke-ThroughProxy {
    Write-Output "plain = $(& curl.exe -q -sS --max-time 20 -x $env:HTTP_PROXY $Url 2>&1) ($LASTEXITCODE)"
    Write-Output "tunnel = $(& curl.exe -q -sS --max-time 20 -p -x $env:HTTP_PROXY $Url 2>&1) ($LASTEXITCODE)"
}
Write-Output "refused = $script:ProxyRefused"
'@)
    $asked = @("-Installer", (Join-Path $script:root "installer"), "-Url", "http://hub.test:$StubPort/hello.txt", "-File", (Join-Path $Work "hello.txt"))
    [IO.File]::WriteAllText((Join-Path $serveDir "hello.txt"), "hello")
    foreach ($version in "1.0", "1.1") {
        foreach ($kind in "basic", "ntlm", "negotiate") {
            With-Proxy $kind -Name "user" -Password "pass" -Closes $version {
                $e = New-ProxyEnv $(if ($kind -eq "basic") { "user:pass" })
                if ($kind -ne "basic") { $e.TEST_WINDOWS_PROXY = $e.HTTP_PROXY; $e.HTTP_PROXY = ""; $e.HTTPS_PROXY = "" }
                Invoke-Script $t $asked @() $e
                Check "HTTP/$version, ${kind}: .NET, a plain request and a tunnel get through" ($text -match "net = hello" -and $text -match "plain = hello \(0\)" -and $text -match "tunnel = hello \(0\)" -and $text -match "refused = False")
            }
        }
        With-Proxy "deny-basic" -Closes $version {
            Invoke-Script $t $asked @() (New-ProxyEnv "user:pass")
            Check "HTTP/${version}: a wrong password ends in a refusal, and the relay sends it once" ($text -match "net failed: The proxy" -and $text -match "refused = True" -and $text -notmatch "= hello" -and [regex]::Matches((Get-Proxied), " 407 ").Count -eq 4)      # .NET and the relay: once without it, once with it
        }
    }
}
# From the internet, about 40 MB: uv itself and the Python packages, both by https, so through CONNECT.
Scenario "proxy-uv" {
    foreach ($kind in "negotiate", "basic") {
        With-Proxy $kind -Name "user" -Password "a b&c" {
            $e = New-ProxyEnv $(if ($kind -eq "basic") { "user:a%20b%26c" }); $e.UV_CACHE_DIR = Join-Path $Work "uv-empty-$kind"; $e.UV_PROJECT_ENVIRONMENT = Join-Path $Work "uv-venv-$kind"
            $stampFile = Join-Path $script:root ".emerald\venv.stamp"; Remove-Item -LiteralPath $stampFile
            Install @("-SkipModel", "-NonInteractive", "-ForceDownloadUv") @() $e
            $log = Get-Proxied
            Check "uv and the Python packages arrive through a proxy that asks for a sign-in ($kind)" ($code -eq 0 -and $log -match "CONNECT github\.com:443 200 $kind" -and $log -match "CONNECT files\.pythonhosted\.org:443 200 $kind" -and (Test-Path -LiteralPath (Join-Path $Work "uv-venv-$kind\Lib\site-packages\numpy")))
            Remove-Item -LiteralPath (Join-Path $script:root ".emerald\uv") -Recurse -Force
        }
    }
}
# An ALL_PROXY that nothing here can use, beside a proxy that wants the Windows sign-in. From the internet, a few KB: the page of one
# package on PyPI, asked for by uv and by curl, which know that sign-in only through the relay.
Scenario "proxy-useless-all-proxy" {
    $t = Join-Path $Work "proxy-useless.ps1"
    [IO.File]::WriteAllText($t, @'
param([string]$Installer, [string]$Folder)
. (Join-Path $Installer "common.ps1"); . (Join-Path $Installer "proxy.ps1")
$ErrorActionPreference = "Continue"
[IO.File]::WriteAllText("$Folder\one.in", "iniconfig`n")
Invoke-Uv "uv" @("pip", "compile", "--no-cache", "--no-deps", "$Folder\one.in")
Write-Output "uv = $LASTEXITCODE"
Invoke-ThroughProxy { & curl.exe -q -sS --max-time 60 -o NUL https://pypi.org/simple/iniconfig/ 2>&1; Write-Output "curl = $LASTEXITCODE" }
Write-Output "afterwards = $env:ALL_PROXY"
'@)
    foreach ($kind in "ntlm", "negotiate") {
        With-Proxy $kind {
            $e = New-ProxyEnv; $e.ALL_PROXY = "socks5://127.0.0.1:1"
            Invoke-Script $t @("-Installer", (Join-Path $script:root "installer"), "-Folder", $Work) @() $e
            Check "${kind}: uv and curl are signed in by the relay" ($text -match "uv = 0" -and $text -match "curl = 0" -and [regex]::Matches((Get-Proxied), "CONNECT pypi\.org:443 200 $kind").Count -ge 2)
            Check "${kind}: no word about a setting that plays no part, and it is back afterwards" ($text -notmatch "WARN|is not used" -and $text -match "afterwards = socks5://127\.0\.0\.1:1")
        }
    }
}
Scenario "proxy-rules" {
    $t = Join-Path $Work "proxy-rules.ps1"
    [IO.File]::WriteAllText($t, @'
param([string]$Installer)
. (Join-Path $Installer "common.ps1"); . (Join-Path $Installer "proxy.ps1")
Add-Type -TypeDefinition $script:ProxyCode -ReferencedAssemblies "System"
$windows = New-Object Net.WebProxy("http://winproxy:3128")
function Way($Route, [string]$Url) { $p = $Route.GetProxy([Uri]$Url); if ($p -eq [Uri]$Url) { "direct" } else { $p.Authority } }
function Show([string]$What, $Got) { Write-Output "$What = $Got" }
$r = New-Object Emerald.ProxyRoute "corp:8080", "", "", "", $windows
Show "without a scheme" (Way $r "https://a.example/"); Show "http has its own" (Way $r "http://a.example/")
Show "this computer" (Way $r "http://127.0.0.1:8080/health")
$r = New-Object Emerald.ProxyRoute "", "", "http://all:1", "", $windows
Show "all" "$(Way $r 'https://a.example/') $(Way $r 'http://a.example/')"
$r = New-Object Emerald.ProxyRoute "", "", "", "", $windows
Show "windows" (Way $r "https://a.example/"); Show "windows signs in" ($r.GetCredential([Uri]"http://winproxy:3128/", "NTLM") -eq [Net.CredentialCache]::DefaultNetworkCredentials)
$r = New-Object Emerald.ProxyRoute "", "", "", "", $null
Show "none" (Way $r "https://a.example/")
$r = New-Object Emerald.ProxyRoute "http://DOM%5Cme:a@b:c%2F@corp:8080/", "", "", "one.example, .two.example,*.three.example,four.example:8443", $windows
$c = $r.GetCredential([Uri]"http://corp:8080/", "Basic"); Show "name" "$($c.Domain)|$($c.UserName)|$($c.Password)"
Show "message" $r.Name([Uri]"https://a.example/")
Show "other proxy" ($r.GetCredential([Uri]"http://winproxy:3128/", "NTLM").UserName -eq "me")
foreach ($h in "one.example", "x.one.example", "notone.example", "x.two.example", "two.example", "y.three.example", "four.example", "four.example:8443", "ONE.example:99") { Show "no $h" (Way $r "https://$h/") }
$r = New-Object Emerald.ProxyRoute "http://corp:8080", "", "", "*", $windows
Show "no all" (Way $r "https://a.example/")
# a variable that plays no part for https is passed over: Problem would keep the relay, and with it the Windows sign-in, away from uv
$socks = "socks5://x:1"
foreach ($c in @(@("all beside https", "corp:8080", "", $socks), @("http beside https", "corp:8080", $socks, ""), @("http alone", "", $socks, ""), @("http, all good", "", $socks, "all:1"), @("all alone", "", "", $socks), @("https, all good", $socks, "", "all:1"))) {
    $r = New-Object Emerald.ProxyRoute $c[1], $c[2], $c[3], "", $windows
    Show $c[0] "$(Way $r 'https://a.example/') $(Way $r 'http://a.example/') [$(($r.Problem -split ' ')[0])]"
}
foreach ($bad in "socks5://me:s3cret@corp:1080", "https://corp:443", "http://me:s3cret@") { $r = New-Object Emerald.ProxyRoute $bad, "", "", "", $windows; Show "bad" "$(Way $r 'https://a.example/') $($r.Problem)" }
'@)
    Invoke-Script $t @("-Installer", (Join-Path $script:root "installer")) @() @{ HTTPS_PROXY = ""; HTTP_PROXY = ""; NO_PROXY = "" }
    foreach ($want in "without a scheme = corp:8080", "http has its own = winproxy:3128", "this computer = direct", "all = all:1 all:1", "windows = winproxy:3128", "windows signs in = True",
        "none = direct", "name = DOM|me|a@b:c/", "message = corp:8080 (from HTTPS_PROXY)", "other proxy = False", "no one.example = direct", "no x.one.example = direct", "no notone.example = corp:8080",
        "no x.two.example = direct", "no two.example = direct", "no y.three.example = direct", "no four.example = corp:8080", "no four.example:8443 = direct", "no ONE.example:99 = direct", "no all = direct",
        "all beside https = corp:8080 winproxy:3128 []", "http beside https = corp:8080 winproxy:3128 []", "http alone = winproxy:3128 winproxy:3128 []", "http, all good = all:1 all:1 []",
        "all alone = winproxy:3128 winproxy:3128 [ALL_PROXY]", "https, all good = all:1 all:1 [HTTPS_PROXY]",
        "bad = winproxy:3128 HTTPS_PROXY names a proxy that is reached by socks5://", "bad = winproxy:3128 HTTPS_PROXY names a proxy that is reached by https://", "bad = winproxy:3128 HTTPS_PROXY is not an address") {
        Check $want ($text.Contains($want))
    }
    Check "no password in a message" ($text -notmatch "s3cret")
}
