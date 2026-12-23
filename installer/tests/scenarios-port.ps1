# scenarios-port.ps1 - scenarios about a port that another program uses. Dot-sourced by run-scenarios.ps1, whose functions they
# use. EMERALD_TEST_PORT stands for the default 8080, so that these scenarios do not disturb the others and are not disturbed.
$script:busyPort = 20000 + ($StubPort % 100) * 10      # ten ports of this part's own

# Another program listens on $Port while $Body runs: this PowerShell itself.
function Use-BusyPort([int]$Port, [scriptblock]$Body, [string]$Address = "127.0.0.1") {
    $l = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Parse($Address), $Port); $l.Start()
    try { & $Body } finally { $l.Stop() }
}
function Install-AtPort([string[]]$ArgList, [string[]]$Answers = @(), [hashtable]$Env = @{}) {
    $e = @{ EMERALD_TEST_PORT = "$($script:busyPort)" }; foreach ($k in $Env.Keys) { $e[$k] = $Env[$k] }
    Install $ArgList $Answers $e
}
$who = "powershell\S* \(pid $PID\)"

Scenario "port-taken-new-config" {
    $p = $script:busyPort; $next = $p + 1
    Use-BusyPort $p {
        Install-AtPort (@("-Models", "qwen4", "-DeskDive") + $link)
        Check "step 1 names the port and the program that uses it" ((Get-Step 1) -match "port $p[^\n]*$who")
        Check "without questions it takes the next free port and says so" ($code -eq 0 -and (Get-Cfg).server.port -eq $next -and (Get-Step 1) -match "port $next instead")
        Check "DeskDive's address follows" ((Get-Toml) -match "127\.0\.0\.1:$next/v1")
        Check "and so does the last screen" ((Get-LastScreen) -match "http://127\.0\.0\.1:$next/")
        Install-AtPort @("-SkipModel", "-NonInteractive")
        Check "the next run keeps it" ($code -eq 0 -and (Get-Cfg).server.port -eq $next)
    }
    Install-AtPort @("-SkipModel", "-NonInteractive")
    Check "also when the first port is free again" ($code -eq 0 -and (Get-Cfg).server.port -eq $next)
}
Scenario "port-shared" {
    # a program on every address leaves 127.0.0.1 free: a new configuration moves away all the same, an existing one stays
    $p = $script:busyPort
    Use-BusyPort $p {
        Install-AtPort (@("-Models", "qwen4") + $link)
        Check "a program on every address is seen too" ((Get-Cfg).server.port -eq ($p + 1) -and (Get-Step 1) -match "port $p[^\n]*$who")
    } "0.0.0.0"
    Edit-Cfg { param($c) $c.server.port = $script:busyPort }
    Use-BusyPort $p {
        Install-AtPort @("-SkipModel", "-NonInteractive")
        Check "an existing configuration that can start is left in peace" ($code -eq 0 -and (Get-Cfg).server.port -eq $p -and (Get-Step 1) -notmatch "\[WARN\]")
    } "0.0.0.0"
}
Scenario "port-taken-two" {
    $p = $script:busyPort
    Use-BusyPort $p { Use-BusyPort ($p + 1) {
        Install-AtPort (@("-Models", "qwen4") + $link)
        Check "the next free one is offered, not the next one" ((Get-Cfg).server.port -eq ($p + 2))
    } }
}
Scenario "port-taken-asked" {
    $p = $script:busyPort
    Use-BusyPort $p {
        Install-AtPort @("-Source", $packs, "-Link") @("1", "n", "n", "")
        Check "it asks, and Enter takes the free port" ($code -eq 0 -and $text -match "Emerald gets port $($p + 1)" -and (Get-Cfg).server.port -eq ($p + 1))
        Reset-Tree
        Install-AtPort @("-Source", $packs, "-Link") @("1", "n", "n", "n")
        Check "n keeps the port, with a warning, and the last screen is not green" ((Get-Cfg).server.port -eq $p -and (Get-Step 1) -match "\[WARN\][^\n]*port $p")
    }
}
Scenario "port-taken-own-port" {
    $p = $script:busyPort
    Install-AtPort (@("-Models", "qwen4") + $link)
    Check "the default when it is free" ($code -eq 0 -and (Get-Cfg).server.port -eq $p -and (Get-Step 1) -notmatch "\[WARN\]")
    Use-BusyPort $p {
        Install-AtPort @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "port" }
        Check "a configuration that has its port keeps it" ((Get-Cfg).server.port -eq $p)
        Check "and is warned about, with the way out" ((Get-Step 1) -match "\[WARN\][^\n]*port $p[^\n]*$who" -and (Get-Step 1) -match "-Port $($p + 1)")
        Check "the last screen names the program and the way out" ($code -eq 2 -and (Get-LastScreen) -match $who -and (Get-LastScreen) -match "What to do:[^\n]*-Port $($p + 1)")
    }
    Edit-Cfg { param($c) $c.server.port = $script:busyPort + 5 }
    Use-BusyPort ($p + 5) {
        Install-AtPort @("-SkipModel", "-NonInteractive")
        Check "so is a port written by hand" ((Get-Cfg).server.port -eq ($p + 5) -and (Get-Step 1) -match "\[WARN\][^\n]*port $($p + 5)")
    }
}
Scenario "port-option" {
    $p = $script:busyPort
    Install-AtPort (@("-Models", "qwen4,muse", "-DeskDive", "-Port", "$($p + 3)") + $link)
    Check "-Port sets the port of a new configuration" ($code -eq 0 -and (Get-Cfg).server.port -eq ($p + 3) -and (Get-Toml) -match "127\.0\.0\.1:$($p + 3)/v1")
    Install-AtPort @("-SkipModel", "-NonInteractive")
    Check "the next run without it keeps the port" ((Get-Cfg).server.port -eq ($p + 3))
    Install-AtPort @("-SkipModel", "-NonInteractive", "-Port", "$($p + 4)", "-DryRun")
    Check "-DryRun changes nothing" ((Get-Cfg).server.port -eq ($p + 3))
    Install-AtPort @("-SkipModel", "-NonInteractive", "-Port", "$($p + 4)")
    Check "-Port changes an existing one, and DeskDive with it" ((Get-Cfg).server.port -eq ($p + 4) -and (Get-Toml) -match "127\.0\.0\.1:$($p + 4)/v1")
    Use-BusyPort ($p + 6) {
        Install-AtPort @("-SkipModel", "-NonInteractive", "-Port", "$($p + 6)")
        Check "a taken -Port is kept as asked, with a warning" ((Get-Cfg).server.port -eq ($p + 6) -and (Get-Step 1) -match "\[WARN\][^\n]*port $($p + 6)[^\n]*$who")
    }
    Install-AtPort @("-SkipModel", "-NonInteractive", "-Port", "70000")
    Check "a port that is none is refused" ($code -ne 0 -and (Get-Cfg).server.port -eq ($p + 6))
}
Scenario "port-own-server" {
    $p = $script:busyPort
    Install-AtPort (@("-Models", "qwen4") + $link)
    # a server started from this folder: the .venv's python holds the port, as basalt serve's child does
    $py = Join-Path $root ".venv\Scripts\python.exe"
    $srv = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -ArgumentList "-I -c `"import socket,time; s=socket.socket(); s.bind(('127.0.0.1',$p)); s.listen(); time.sleep(300)`""
    try {
        for ($i = 0; $i -lt 40; $i++) { try { (New-Object Net.Sockets.TcpClient("127.0.0.1", $p)).Close(); break } catch { Start-Sleep -Milliseconds 250 } }
        Install-AtPort @("-SkipModel", "-NonInteractive")
        # the stand-in server speaks no HTTP, so only step 1 is looked at: a real doctor would refuse it in step 6
        Check "Emerald's own server is not another program" ((Get-Cfg).server.port -eq $p -and (Get-Step 1) -match "port $p" -and (Get-Step 1) -notmatch "\[WARN\]")
    } finally { & taskkill.exe /PID $srv.Id /T /F | Out-Null }
}
Scenario "port-taken-at-start" {
    $bp = $script:busyPort; $s = Join-Path $root "installer\start-emerald.ps1"
    Install-AtPort (@("-Models", "qwen4") + $link)
    # with the real engine the first start is the real `basalt serve`, which ends before it loads anything
    $taken = {
        Use-BusyPort $bp {
            Invoke-Script $s @() @("") @{ EMERALD_TEST_ENGINE = "serve-fails" }
            Check "a start that fails on a taken port says which program uses it" ($text -match "port $bp is used by $who")
            Check "and what to do: the file, the line and the installer's option" ($text -match "basalt_config\.json" -and $text -match "`"port`": $($bp + 1)" -and $text -match "-SkipModel -Port $($bp + 1)")
        }
    }
    $stub = { param($f) Copy-Item -LiteralPath $script:stubExe -Destination $f }
    if ($StubEngine) { Use-Program "basalt.exe" $stub $taken } else { & $taken }
    Use-Program "basalt.exe" $stub {
        Invoke-Script $s @() @("") @{ EMERALD_TEST_ENGINE = "serve-fails" }
        Check "a start that fails for another reason says nothing about the port" ($text -match "Emerald stopped \(exit code 1\)" -and $text -notmatch "is used by")
    }
}
