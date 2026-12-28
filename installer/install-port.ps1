# install-port.ps1 - step 1 of install.ps1: which port the server gets. Dot-sourced after install-lib.ps1; ASCII only, Windows
# PowerShell 5.1. It reads install.ps1's variables: $current, $firstRun, $ResetConfig, $Port, $NonInteractive; and sets
# $script:serverPort, and $script:forcePort when that port is to replace the one basalt_config.json has. How a port is probed
# is in common.ps1.
$script:serverPort = $script:DefaultPort; $script:forcePort = $false

# A new configuration gets a free port. A configuration with a port of its own keeps it, unless -Port names another.
function Select-Port {
    $new = $current -eq $null -or $firstRun -or $ResetConfig
    $srv = $null; if (-not $new) { $srv = $current["server"] }
    $own = $srv -ne $null -and (Get-PortNumber $srv["port"] 0) -gt 0
    $hostName = "127.0.0.1"; if ($srv -ne $null -and $srv["host"]) { $hostName = [string]$srv["host"] }
    $web = if ($srv -ne $null) { Get-PortNumber $srv["web-port"] 0 } else { 0 }
    $now = if ($own) { Get-PortNumber $srv["port"] $script:DefaultPort } else { $script:DefaultPort }
    $want = $now; if ($Port) { $want = $Port }
    if ($Port -and $Port -eq $web) { Stop-Install "-Port $Port is the `"web-port`" of your basalt_config.json; the two must differ. Nothing was changed." }
    # a new configuration also stays away from a port that another program merely shares
    $any = -not $own -and -not $Port
    $user = Get-PortUser $hostName $want -Any:$any
    if ($user -eq $null) { Say-Ok "port ${want}: no other program uses it" }
    else {
        $free = Find-FreePort $hostName $want $web -Any:$any
        $so = if (Test-PortTaken $hostName $want) { "Emerald does not start while that program runs" } else { "Emerald would take that program's place at this computer's address" }
        $older = if ($user -like "another Emerald*") { " (If it is an older Emerald that you are replacing, stop it and keep this port.)" } else { "" }
        if ($Port) { Say-Warn "port $want is used by $user. It is kept, as -Port asked; $so." }
        elseif ($own) {
            $way = if ($free) { ", or give Emerald another port: $(Get-InstallCommand "-SkipModel -Port $free")" } else { "" }
            Say-Warn "port $want is used by $user. Your basalt_config.json keeps this port, and Emerald does not start while that program runs. Stop it$way"
        } elseif (-not $free) { Say-Warn "port $want is used by $user, and no port just above it is free. Choose one; with 8090, for example: $(Get-InstallCommand "-SkipModel -Port 8090")" }
        elseif ($NonInteractive) { Say-Warn "port $want is used by $user. Emerald gets port $free instead.$older"; $want = $free }
        else {
            Say-Warn "port $want is used by $user.$older"
            if (Read-YesNo "Use port $free for Emerald? [Y/n]" $true) { $want = $free; Say-Ok "Emerald gets port $want" }
            else { Say-Warn "port $want is kept; $so." }
        }
    }
    $script:serverPort = $want
    $script:forcePort = [bool]$Port -or $want -ne $now
}
