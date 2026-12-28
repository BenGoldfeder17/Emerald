# install-checks.ps1 - what install.ps1 checks: this computer before anything is downloaded (step 1), and the finished
# installation (step 6), with the last screen that follows from it. Dot-sourced after install-lib.ps1; ASCII only, Windows
# PowerShell 5.1. It reads install.ps1's variables: $root, $exe, $served, $enableDeskDive, $deskdiveExe, $deskdiveToml,
# $modelPlan, $IgnoreChecks, $gpu; and sets $script:fatal. What the GPU's share of memory means is in install-fit.ps1.

# ---------------------------------------------------------------- step 1: the computer
# A finding that stops the installation, unless -IgnoreChecks was given: for what may turn out to work, or can be put right after
# the download. Not for a driver or a GPU that basalt.exe refuses: it does not start with them, whatever the installer does.
$script:ignorable = $false      # one of them stopped this run, so that the end can name -IgnoreChecks
function Stop-OrWarn([string]$Msg) {
    if ($IgnoreChecks) { Say-Warn "$Msg (-IgnoreChecks: going on)" }
    else { Say-Fail $Msg; $script:fatal = $true; $script:ignorable = $true }
}

# What helps when a program ends with 0xC0000135, or "" for another exit code. deskdive.exe needs VCRUNTIME140.dll, which Windows does not bring.
function Get-DllAdvice($Exit) {
    if ($Exit -ne -1073741515) { return "" }
    return "A Windows DLL it needs is missing: install Microsoft's Visual C++ Redistributable for ARM64 (https://aka.ms/vc14/vc_redist.arm64.exe) and run this installer again."
}
function Stop-ForGood([string]$Msg) { Say-Fail "$Msg$(if ($IgnoreChecks) { " -IgnoreChecks does not help here." })"; $script:fatal = $true }

# Judges what Get-ComputerFacts found (common.ps1), one line for each finding.
function Test-Computer($Facts) {
    if ($Facts.Arch -match "ARM64") { Say-Ok "Windows on ARM64" }
    else { Say-Fail "This is Windows for $($Facts.Arch). Emerald needs Windows 11 on Arm (the RTX Spark N1X laptops). It will not run here."; $script:fatal = $true }
    Test-SmartAppControl $Facts      # install-signing.ps1
    Test-DriverAndGpu $Facts
    $ram = $Facts.RamBytes / 1GB
    if ($ram -le 0) { Say-Warn "The amount of RAM could not be read." }
    elseif ($ram -lt 20) { Say-Warn ("Windows sees only {0:N0} GB of RAM (the GPU's share is not counted). Emerald needs roughly 20 GB or more for itself." -f $ram); Show-RamAdvice }
    else { Say-Ok ("RAM: {0:N0} GB" -f $ram) }
}

function Test-DriverAndGpu($Facts) {
    $fix = "Install the current NVIDIA driver for your laptop ($($script:MinDriver) or newer, from $($script:DriverUrl)), restart Windows and run this installer again."
    if (-not $Facts.Driver -and $Facts.Gpus.Count -eq 0) {
        if ($Facts.Smi) { Say-Fail "nvidia-smi ran but named no driver and no GPU, so no NVIDIA driver is working. $fix" }
        else { Say-Fail "nvidia-smi was not found, so no NVIDIA driver is installed. $fix" }
        $script:fatal = $true
        return
    }
    $age = Compare-DriverVersion $Facts.Driver $script:MinDriver
    if ($age -ne $null -and $age -lt 0) {     # what else fails then has this one cause
        Stop-ForGood "The NVIDIA driver $($Facts.Driver) is too old for Emerald on an RTX Spark laptop: it does not start with one older than $($script:MinDriver). $fix"
        return
    }
    if ($Facts.Gpus.Count -eq 0) {
        Say-Fail "The NVIDIA driver $($Facts.Driver) is there, but nvidia-smi listed no GPU with memory. $fix"
        $script:fatal = $true
        return
    }
    $g = $script:gpu
    Say-Ok ("GPU: {0}, driver {1}" -f $g.Name, $Facts.Driver)
    if ($age -eq $null) { Say-Warn "The driver's version '$($Facts.Driver)' could not be compared. Emerald needs $($script:MinDriver) or newer." }
    Show-GpuChoice $Facts
    Say-Ok "GPU memory share: $(Format-Share (Get-ShareMiB))"
    Test-EngineOnComputer $Facts $fix
}

# What bin\basalt.exe itself says about driver and GPU. cuBLAS and Python come in steps 2 and 3, so its lines about them are
# not looked at here; step 6 asks again for everything.
function Test-EngineOnComputer($Facts, [string]$Fix) {
    $e = $Facts.Engine
    if ($e -eq $null) { return }
    if ($e.Report -eq $null) {
        if (Test-Refused $e.Code $e.Exit) {
            $why = if ($e.Exit -eq $null) { $e.Lines -join " " } else { "exit code " + (Format-ExitCode $e.Exit) }
            Stop-OrWarn "Windows refuses bin\basalt.exe ($why). $(Get-RefusalAdvice $Facts.SmartAppControl)"
            return
        }
        if ($e.Exit -eq 0) { Say-Warn "bin\basalt.exe gave no report about driver and GPU; step 6 asks it again."; return }
        $why = if ($e.Exit -eq $null) { $e.Lines -join " " } else { "exit code " + (Format-ExitCode $e.Exit) }
        $do = if (Get-DllAdvice $e.Exit) { Get-DllAdvice $e.Exit }
              else { "If a security program or a company policy blocks it, allow it; otherwise unzip the download again. Then run this installer again." }
        Stop-OrWarn "bin\basalt.exe does not start on this computer ($why). $do"
        return
    }
    $driver = Get-FailedCheck $e.Checks "driver"; $gpu = Get-FailedCheck $e.Checks "gpu"
    if ($driver -ne $null) { Stop-ForGood "bin\basalt.exe does not start here: $(Get-DriverFault $driver). $Fix" }
    elseif ($gpu -ne $null) { Stop-ForGood "bin\basalt.exe cannot use the GPU of this computer: $gpu." }
    else { Say-Ok "bin\basalt.exe can use this driver and GPU" }
}
function Get-FailedCheck($Checks, [string]$Id) {
    foreach ($c in $Checks) { if ($c.id -eq $Id -and $c.status -eq "fail") { return [string]$c.message } }
    return $null
}
# What the engine says about the driver, without its own advice: the installer's names the same release and where to get it.
function Get-DriverFault([string]$Message) { return ($Message -replace ': (install|restart|reinstall)\b.*$', '') }
function Format-ExitCode([int]$Code) { if ($Code -lt 0) { return ("0x{0:X8}" -f $Code) } else { return "$Code" } }

# ---------------------------------------------------------------- step 6: the installation
# What a check found, for the last screen. -Blocks: Emerald does not start, or cannot answer, until it is put right.
$script:problems = New-Object System.Collections.ArrayList
function Add-Problem([string]$What, [string]$Means, [string]$Do, [switch]$Blocks) {
    [void]$script:problems.Add(@{ What = $What; Means = $Means; Do = $Do; Blocks = [bool]$Blocks })
}

# What the doctor's checks mean for somebody who has just run the installer. Its own messages name the fix for a server
# started by hand (--port, uv sync).
function Add-DoctorProblem([string]$Id, [string]$Message) {
    $again = "then run the installer again."
    $means = "Emerald does not start until this is put right."
    $do = "Put right what the line above names, $again"
    $Message = $Message -replace '(: (run `uv sync|download a CUDA|stop what holds it|set "port" under|give another with)|, or name an interpreter).*$', ''      # advice for somebody else
    switch ($Id) {
        "driver" { $means = "Emerald cannot use the GPU."; $Message = Get-DriverFault $Message; $do = "Install the current NVIDIA driver ($($script:MinDriver) or newer, from $($script:DriverUrl)), restart Windows, $again" }
        "gpu"    { $means = "Emerald runs only on the GPU of an RTX Spark (N1X) laptop, and it did not find that one." ; $do = "Install the current NVIDIA driver ($($script:MinDriver) or newer, from $($script:DriverUrl)), restart Windows, $again" }
        "cublas" { $means = "NVIDIA's cuBLAS library is missing or damaged. Emerald cannot compute without it."; $do = "Delete cublas64_13.dll and cublasLt64_13.dll in the bin folder, if they are there, and run the installer again; it downloads them anew." }
        "python" {
            $means = "Emerald's Python environment is missing or incomplete. The server cannot start without it."; $do = "Delete the folder .venv in the Emerald folder and run the installer again; it builds it anew."
            if ($facts.SmartAppControl -eq 1) { $means += " Smart App Control is on, and Python and its libraries are not signed, so it may be what stops them."; $do += " If it fails again, see Smart App Control in step 1." }
        }
        "port"   {
            $srv = $null; try { $srv = (Read-Config (Join-Path $root "basalt_config.json"))["server"] } catch { }
            $at = if ($srv -ne $null) { Get-PortNumber $srv["port"] $script:DefaultPort } else { $script:DefaultPort }
            $hostName = "127.0.0.1"
            if ($srv -ne $null -and $srv["host"]) { $hostName = [string]$srv["host"] }
            $user = Get-PortUser $hostName $at
            if ($user -ne $null -and $Message -notmatch "in use by") { $Message += ": it is used by $user" }
            $free = Find-FreePort $hostName $at
            if (-not $free) { $free = $at + 1 }
            $means = "Another program on this computer uses the address Emerald is set to. Emerald cannot start while it does."
            $do = "Close that program, or give Emerald another port: $(Get-InstallCommand "-SkipModel -Port $free") (or change `"port`" under `"server`" in basalt_config.json; the installer keeps the change)."
        }
    }
    Add-Problem $Message $means $do -Blocks
}

# Runs the checks, prints what they say, and leaves what failed in $script:problems.
function Test-Installation {
    Push-Location -LiteralPath $root
    try {
        $docArgs = if ($served.Count -gt 0) { @("--config", "basalt_config.json") } else { @() }
        Write-Host ("> bin\basalt.exe " + ((@("doctor") + $docArgs) -join " "))
        $doc = Get-DoctorReport $docArgs
        foreach ($l in $doc.Lines) { Write-Host "  $l" }
        # without FFmpeg the doctor says how to add it: only for somebody who asked for video, step 2 has told the others
        $video = $WithVideo -or (Get-OwnFFmpeg).Files.Count -gt 0
        foreach ($c in $doc.Checks) {
            if ($c.id -eq "video" -and $c.message -match "^video input is off") { if (-not $video) { continue }; $c.status = "warn" }
            Write-Host ("  {0}{1}" -f $(switch ($c.status) { "fail" { "error: " } "warn" { "warning: " } default { "" } }), $c.message)
        }
        $failed = @($doc.Checks | Where-Object { $_.status -eq "fail" })
        $noPython = (Get-FailedCheck $failed "python") -ne $null
        $cfgExit = 0; $cfgLines = @()
        if ($served.Count -gt 0 -and -not $noPython) {
            Write-Host "> bin\basalt.exe config check basalt_config.json"
            $cfgExit = Invoke-NativeCheck $exe @("config", "check", "basalt_config.json") -ReportEmpty
            $cfgLines = @($script:nativeLines | Where-Object { $_ -notmatch ': note: ' })
        }
    } finally { Pop-Location }
    if ($cfgExit -eq 0 -and $doc.Report -ne $null) { Test-MemoryPlans }

    if ($doc.Report -eq $null) {
        Say-Warn "doctor did not finish; read its output above"
        $why = if ($doc.Exit -eq $null) { $doc.Lines -join " " } else { "exit code " + (Format-ExitCode $doc.Exit) }
        Add-Problem "bin\basalt.exe doctor did not finish ($why)" "Emerald's own program breaks off on this computer, so it may not start." "Unzip the download again over this folder and run the installer again. Your models stay." -Blocks
    } elseif ($failed.Count -eq 0) { Say-Ok "doctor passed" }
    else {
        Say-Warn "doctor found $($failed.Count) problem(s); the end of this run says what to do"
        foreach ($c in $failed) {
            if ($cfgExit -eq 1 -and $c.id -in "config", "model", "arguments") { continue }      # the config check names the same, setting by setting
            Add-DoctorProblem $c.id $c.message
        }
    }
    if ($served.Count -eq 0) { Say-Ok "config check skipped: no model is installed yet" }
    elseif ($noPython) { Say-Warn "config check skipped: it needs Python" }
    elseif ($cfgExit -eq 0) { Say-Ok "config check passed (it reads the settings and the packs' headers; it does not load a model)" }
    else {
        Say-Warn "config check failed (exit $(Format-ExitCode $cfgExit)); the end of this run says what to do"
        $what = "basalt_config.json did not pass the check"
        if ($cfgLines.Count -gt 0) { $what += ":`n    " + (@($cfgLines | Select-Object -First 5) -join "`n    ") }
        # another exit code than 1 with no report of the doctor: the program breaks off here as well, and that is said above
        if ($doc.Report -ne $null -or $cfgExit -eq 1) { Add-Problem $what "Emerald does not start with this configuration." "Correct what is named above in basalt_config.json, or have it written anew (yours is kept as a .bak file): $(Get-InstallCommand "-SkipModel -ResetConfig")" -Blocks }
    }

    foreach ($item in $modelPlan) {     # step 4 has said it already
        if ($item.Action -ne "wrong-size") { continue }
        Add-Problem "$($item.Model.FileName) in models\ does not have the size of the pack" "The file is damaged or another version. $($item.Model.Alias) may not load." "Download it again: $(Get-InstallCommand "-Models $($item.Model.Key)")"
    }

    if ($enableDeskDive) {
        Write-Host "> bin\deskdive.exe --config deskdive.toml self-check"
        $ddExit = Invoke-NativeCheck $deskdiveExe @("--config", $deskdiveToml, "self-check")
        if ($ddExit -eq 0) { Say-Ok "DeskDive self-check passed (it looks at this computer only, not at the model)" }
        else {
            Say-Warn "DeskDive self-check failed (exit $(Format-ExitCode $ddExit)); the end of this run says what to do"
            Add-Problem "DeskDive's self-check failed (exit code $(Format-ExitCode $ddExit)); step 6 shows its lines" "DeskDive may not work on this computer. Emerald itself does not need it." "$(if (Get-DllAdvice $ddExit) { Get-DllAdvice $ddExit } else { "Run the installer again." }) If it stays, leave DeskDive out: $(Get-InstallCommand "-SkipModel -NoDeskDive")"
        }
    }
}

# The last lines of a run whose checks found something.
function Show-Problems {
    Write-Host ""
    foreach ($p in $script:problems) {
        Write-Host "  $($p.What)" -ForegroundColor Yellow
        Write-Host "    What it means: $($p.Means)"
        Write-Host "    What to do: $($p.Do)"
    }
}
