# scenarios-computer.ps1 - scenarios about the computer the installer finds and about what its own checks say at the end.
# Dot-sourced by run-scenarios.ps1, whose functions they use.

# Runs the installer with other facts than this computer's: $Change gets what Get-ComputerFacts found (common.ps1) and
# changes it. The appended patch of run-scenarios.ps1 puts it between that function and the installer.
function Install-On([scriptblock]$Change, [string[]]$ArgList = @(), [string[]]$Answers = @(), [hashtable]$Env = @{}) {
    $p = Join-Path $out ("facts-{0:000}.ps1" -f ($script:runNo + 1))
    [IO.File]::WriteAllText($p, $Change.ToString())
    $e = @{ EMERALD_TEST_FACTS = $p }; foreach ($k in $Env.Keys) { $e[$k] = $Env[$k] }
    Install $ArgList $Answers $e
}
function Get-Step([int]$Number) {     # what one step printed
    $m = [regex]::Match($text, "(?ms)^Step ${Number}:.*?(?=^Step $($Number + 1):|\z)")
    return $m.Value
}
function Get-LastScreen { $m = [regex]::Match($text, "(?ms)^Step 7:.*\z"); return $m.Value }
function Test-NothingDone { return ((Get-Requests) -eq "" -and -not (Test-Path -LiteralPath (Join-Path $root "models")) -and -not (Test-Link "Start Emerald") -and -not (Test-Path -LiteralPath (Join-Path $root ".emerald\install.json"))) }
# bin\basalt.exe or bin\deskdive.exe is another file while $Body runs
function Use-Program([string]$Name, [scriptblock]$Put, [scriptblock]$Body) {
    $p = Join-Path $root "bin\$Name"; $aside = "$p.aside"
    Move-Item -LiteralPath $p -Destination $aside
    try { & $Put $p; & $Body } finally { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force }; Move-Item -LiteralPath $aside -Destination $p }
}
$fetchMuse = @("-Models", "muse", "-NonInteractive")      # the pack would come from the stub

# ---- step 1: what is known about the computer is judged before anything is downloaded
Scenario "driver-too-old" {
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    Install-On { param($f) $f.Driver = "610.12" } $fetchMuse
    Check "a driver below 616.41 stops the run" ($code -eq 1 -and $text -match "\[FAIL\][^\n]*610\.12")
    Check "it says what to install and where from" ($text -match "616\.41 or newer" -and $text -match "nvidia\.com/drivers")
    Check "before anything was downloaded or written" (Test-NothingDone)
    Install-On { param($f) $f.Driver = "616.5" } $fetchMuse
    Check "616.5 is older than 616.41" ($code -eq 1 -and (Test-NothingDone))
    Check "-IgnoreChecks is not offered: basalt.exe refuses such a driver at every start" ($text -notmatch "To install all the same")
    Install-On { param($f) $f.Driver = "610.12" } ($fetchMuse + "-IgnoreChecks")
    Check "and does not get past it" ($code -eq 1 -and $text -match "-IgnoreChecks does not help here" -and (Test-NothingDone))
}
Scenario "driver-new-enough" {
    foreach ($v in "616.41", "617.02", "621.24") {
        Install-On ([scriptblock]::Create("param(`$f) `$f.Driver = '$v'")) @("-SkipModel", "-NonInteractive", "-DryRun")
        Check "driver $v passes" ($code -eq 0 -and (Get-Step 1) -match "driver $([regex]::Escape($v))" -and (Get-Step 1) -notmatch "\[FAIL\]|616\.41 or newer")
    }
    Install-On { param($f) $f.Driver = "r-next" } @("-SkipModel", "-NonInteractive", "-DryRun")
    Check "a version that is no number does not stop the run, and is said" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\][^\n]*r-next")
}
Scenario "no-driver" {
    Install-On { param($f) $f.Smi = $false; $f.Driver = ""; $f.Gpus = @() } $fetchMuse
    Check "no driver: it stops and says what to install" ($code -eq 1 -and $text -match "\[FAIL\][^\n]*no NVIDIA driver" -and $text -match "616\.41 or newer" -and (Test-NothingDone))
    Install-On { param($f) $f.Gpus = @() } $fetchMuse
    Check "a driver without a GPU: it stops" ($code -eq 1 -and $text -match "\[FAIL\][^\n]*no GPU" -and (Test-NothingDone))
}
Scenario "engine-refuses-gpu" {
    # what `basalt.exe doctor` answers when nvidia-smi shows a GPU, but not one Emerald is built for
    Install-On { param($f) $f.Engine.Checks = @($f.Engine.Checks | ForEach-Object { if ($_.id -eq "gpu") { [pscustomobject]@{ id = "gpu"; status = "fail"; message = "no Blackwell GPU of compute capability 12.1 is visible (found GPU 0 RTX 4090 (8.9))" } } else { $_ } }) } $fetchMuse
    Check "a GPU the engine cannot use stops the run before the download" ($code -eq 1 -and $text -match "\[FAIL\][^\n]*RTX 4090" -and (Test-NothingDone))
    Install-On { param($f) $f.Engine.Checks = @($f.Engine.Checks | ForEach-Object { if ($_.id -eq "driver") { [pscustomobject]@{ id = "driver"; status = "fail"; message = "the NVIDIA driver 616.41 gives this program no CUDA: restart the computer, or reinstall the driver, release 616.41 or newer from https://www.nvidia.com/drivers" } } else { $_ } }) } $fetchMuse
    Check "a driver that gives no CUDA stops the run with the engine's own finding and one advice" ($code -eq 1 -and $text -match "\[FAIL\][^\n]*gives this program no CUDA\. Install the current" -and $text -notmatch "To install all the same" -and (Test-NothingDone))
}
Scenario "engine-does-not-start" {
    Use-Program "basalt.exe" { param($p) [IO.File]::WriteAllText($p, "not a program") } {
        Install $fetchMuse
        Check "a basalt.exe that Windows does not start stops the run before the download" ($code -eq 1 -and $text -match "\[FAIL\][^\n]*basalt\.exe does not start" -and (Test-NothingDone))
    }
    Use-Program "basalt.exe" { param($p) Copy-Item -LiteralPath $script:stubExe -Destination $p } {
        Install $fetchMuse @() @{ EMERALD_TEST_ENGINE = "dll-missing" }
        Check "one that lacks a DLL too, and it names the package to install" ($code -eq 1 -and $text -match "0xC0000135" -and $text -match "vc_redist\.arm64\.exe" -and (Test-NothingDone))
        Install @("-SkipModel", "-NonInteractive", "-DryRun") @() @{ EMERALD_TEST_ENGINE = "no-report" }
        Check "one that starts but gives no report does not stop the run" ($code -eq 0 -and (Get-Step 1) -match "\[WARN\]")
    }
}
Scenario "not-yet-installed-is-no-problem" {
    # before the first run there is no cuBLAS and no Python environment: the installer brings both
    $b = Join-Path $root "bin"; $v = Join-Path $root ".venv\Scripts\python.exe"     # the stub server runs from .venv: only its name can change
    foreach ($d in "cublas64_13.dll", "cublasLt64_13.dll") { Move-Item -LiteralPath (Join-Path $b $d) -Destination (Join-Path $b "$d.aside") }
    Rename-Item -LiteralPath $v -NewName "python.exe.aside"
    try {
        Install @("-SkipModel", "-NonInteractive", "-DryRun")
        Check "step 1 is clean without cuBLAS and Python" ($code -eq 0 -and (Get-Step 1) -match "GPU" -and (Get-Step 1) -notmatch "\[FAIL\]|\[WARN\]|cublas|python")
        Check "the engine was asked about driver and GPU" ((Get-Step 1) -match "\[ok  \][^\n]*basalt\.exe")
    } finally {
        Rename-Item -LiteralPath "$v.aside" -NewName "python.exe"
        foreach ($d in "cublas64_13.dll", "cublasLt64_13.dll") { Move-Item -LiteralPath (Join-Path $b "$d.aside") -Destination (Join-Path $b $d) }
    }
}

# ---- the end of a run says what its checks said
Scenario "last-screen-port-taken" {
    Install (@("-Models", "qwen4") + $link)
    Check "all checks passed: installed, exit 0" ($code -eq 0 -and (Get-LastScreen) -match "(?m)^Emerald is installed\.")
    Check "and a normal installation ends without a warning, also about video, which nobody asked for" ((Get-Step 6) -notmatch "warning:|WARN|video")
    $port = $StubPort + 60
    Edit-Cfg { param($c) $c.server.port = $port }
    $l = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, $port); $l.Start()
    try { Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "port" } } finally { $l.Stop() }
    $last = Get-LastScreen
    Check "a failed check: exit code 2, and no 'Emerald is installed.'" ($code -eq 2 -and $text -notmatch "(?m)^Emerald is installed\.")
    Check "the last screen names what failed, what it means and what to do" ($last -match "port $port[^\n]*not free" -and $last -match "What it means:" -and $last -match "What to do:[^\n]*basalt_config\.json")
    Check "and does not send anybody to Start Emerald" ($last -notmatch "click 'Start Emerald'")
    Check "shortcuts, state and config are there all the same" ((Test-Link "Uninstall Emerald") -and (Test-Path -LiteralPath (Join-Path $root ".emerald\install.json")) -and (Get-Cfg).server.port -eq $port)
    Install @("-SkipModel", "-NonInteractive")
    Check "the next run, with the cause gone, ends well" ($code -eq 0 -and $text -match "(?m)^Emerald is installed\.")
}
Scenario "last-screen-config" {
    Install (@("-Models", "qwen4") + $link)
    Edit-Cfg { param($c) $c.engine | Add-Member -NotePropertyName "not-a-setting" -NotePropertyValue 1 }
    Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "config-check" }
    $last = Get-LastScreen
    Check "a config the engine refuses: exit code 2 and the setting on the last screen" ($code -eq 2 -and $last -match "not-a-setting" -and $last -match "-ResetConfig" -and $text -notmatch "(?m)^Emerald is installed\.")
}
Scenario "last-screen-doctor-problems" {
    if (-not $StubEngine) { Write-Host "    (only with -StubEngine)"; return }
    Install (@("-Models", "qwen4") + $link) @() @{ EMERALD_TEST_ENGINE = "cublas" }
    Check "cuBLAS does not load: what it means and what to do" ($code -eq 2 -and (Get-LastScreen) -match "cuBLAS" -and (Get-LastScreen) -match "What to do:[^\n]*installer again")
    Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "python;config-check" }
    Check "Python is broken: one problem, not two for one cause" ($code -eq 2 -and (Get-LastScreen) -match "\.venv" -and [regex]::Matches((Get-LastScreen), "What it means:").Count -eq 1)
    Install @("-SkipModel", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "crash-with-config" }
    Check "a doctor that breaks off is a failed check" ($code -eq 2 -and (Get-LastScreen) -match "did not finish")
}
Scenario "last-screen-deskdive" {
    Use-Program "deskdive.exe" { param($p) Copy-Item -LiteralPath $script:stubExe -Destination $p } {
        Install (@("-Models", "qwen4", "-DeskDive") + $link) @() @{ EMERALD_TEST_ENGINE = "deskdive" }
        $last = Get-LastScreen
        Check "DeskDive's self-check fails: exit code 2, Emerald can be started, DeskDive is not called ready" ($code -eq 2 -and $last -match "Emerald is installed, but" -and $last -match "click 'Start Emerald'" -and $last -notmatch "controller is ready" -and $last -match "DeskDive")
    }
}
Scenario "last-screen-damaged-pack" {
    Install (@("-Models", "qwen4,muse") + $link)
    $p = Join-Path $root ("models\" + $names["muse"]); Remove-Item -LiteralPath $p -Force; New-Pack $p "cut off" 3000000
    Install @("-Models", "qwen4", "-NonInteractive") @() @{ EMERALD_TEST_ENGINE = "" }
    Check "an installed pack of the wrong size is on the last screen" ($code -eq 2 -and (Get-LastScreen) -match "Muse" -and (Get-LastScreen) -match "-Models muse" -and $text -notmatch "(?m)^Emerald is installed\.")
}
Scenario "double-click-exit-code" {
    $o = Join-Path $out ("{0:000}.txt" -f (++$script:runNo))
    [IO.File]::WriteAllText((Join-Path $out "none.in"), "`r`n")
    & cmd.exe /c "`"$(Join-Path $root 'installer\Install Emerald.cmd')`" -Models gpt-4o -NonInteractive > `"$o`" 2>&1 < `"$(Join-Path $out 'none.in')`""
    Check "Install Emerald.cmd hands on the installer's exit code" ($LASTEXITCODE -eq 1)
}

# ---- the stand-in program
$script:stubEngineCode = @'
// a stand-in for basalt.exe and deskdive.exe in run-scenarios.ps1. It answers `doctor` in both forms (lines
// and --json) and `config check`. EMERALD_TEST_ENGINE names what is wrong, separated by ";": the id of a doctor check
// (driver, gpu, cublas, python, port), config-check, deskdive, deskdive-dll, dll-missing, no-report or crash-with-config; plan-no,
// plan-busy (other programs hold the GPU's memory), serve-fails (`serve` ends with 1), serve-stays (it runs for two minutes), serve-pictures
// (it waits for the Python program that EMERALD_TEST_SERVER names, as basalt.exe waits for its server) and plan-none for what --gpu-plan answers.
using System;
using System.Collections.Generic;

public static class P {
    static string Quote(string s) { return "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\""; }
    static readonly Dictionary<string, string> Bad = new Dictionary<string, string> {
        { "driver", "the NVIDIA driver 616.41 gives this program no CUDA: restart the computer, or reinstall the driver, release 616.41 or newer from https://www.nvidia.com/drivers" },
        { "gpu", "no Blackwell GPU of compute capability 12.1 is visible" },
        { "cublas", "cuBLAS 13 did not load (cublasLt64_13.dll is not beside the executable)" },
        { "python", "Python (.venv\\Scripts\\python.exe) was not found: run `uv sync`" },
        { "port", "port {PORT} on 127.0.0.1 is not free (in use): stop what holds it, or give another with --port N" } };

    public static int Main(string[] a) {
        var wrong = new List<string>((Environment.GetEnvironmentVariable("EMERALD_TEST_ENGINE") ?? "").Split(';'));
        string all = string.Join(" ", a);
        if (wrong.Contains("dll-missing")) return unchecked((int) 0xC0000135);
        if (wrong.Contains("dll-refused")) return unchecked((int) 0xC0E90002);      // a rule of Windows ended it
        if (all.Contains("self-check")) { Console.WriteLine("stub deskdive: " + all); return wrong.Contains("deskdive-dll") ? unchecked((int) 0xC0000135) : wrong.Contains("deskdive") ? 1 : 0; }
        if (a.Length > 1 && a[0] == "config") {
            if (!wrong.Contains("config-check")) return 0;
            Console.Error.WriteLine("basalt_config.json: engine: --not-a-setting is not an engine flag");
            return 1;
        }
        if (all.Contains("--gpu-plan")) {
            if (wrong.Contains("plan-none")) { Console.WriteLine("{\"memory\":null,\"memory_reason\":\"no dry run\"}"); return 0; }
            bool busy = wrong.Contains("plan-busy"), no = busy || wrong.Contains("plan-no");
            Console.WriteLine("{\"error\":\"\",\"memory\":{\"verdict\":\"" + (no ? "no" : "fits") + "\",\"why\":\"" +
                (no ? "museglimmer: out of device memory for 18985 MiB of weights, " + (busy ? "3634" : "35000") + " MiB are free" : "") +
                "\",\"cards\":[{\"free\":" + (busy ? "3810525184" : "36700160000") + ",\"total\":39191576576}]}}");
            return 0;
        }
        if (a.Length > 0 && a[0] == "serve" && wrong.Contains("serve-fails")) { Console.Error.WriteLine("stub serve: failed"); return 1; }
        if (a.Length > 0 && a[0] == "serve" && wrong.Contains("serve-stays")) { System.Threading.Thread.Sleep(120000); return 0; }
        if (a.Length > 0 && a[0] == "serve" && wrong.Contains("serve-pictures")) {
            var s = new System.Diagnostics.ProcessStartInfo(".venv\\Scripts\\python.exe", "\"" + Environment.GetEnvironmentVariable("EMERALD_TEST_SERVER") + "\"");
            s.UseShellExecute = false;
            using (var p = System.Diagnostics.Process.Start(s)) { p.WaitForExit(); return p.ExitCode; }
        }
        if (a.Length == 0 || a[0] != "doctor") { Console.WriteLine("stub engine: " + all); return 0; }
        if (wrong.Contains("no-report")) { Console.WriteLine("stub engine: " + all); return 0; }
        if (wrong.Contains("crash-with-config") && all.Contains("--config")) { Console.Error.WriteLine("stub engine: crash"); return 1; }

        int at = Array.IndexOf(a, "--python");
        if (at >= 0 && !System.IO.File.Exists(a[at + 1])) wrong.Add("python");     // as basalt.exe: only Python is missing then
        string port = "8080";
        if (System.IO.File.Exists("basalt_config.json")) {
            var m = System.Text.RegularExpressions.Regex.Match(System.IO.File.ReadAllText("basalt_config.json"), "\"port\":\\s*(\\d+)");
            if (m.Success) port = m.Groups[1].Value;
        }
        var rows = new List<string>(); bool ok = true;
        foreach (string id in new[] { "driver", "gpu", "cublas", "video", "ram", "python", "port" }) {
            bool bad = wrong.Contains(id); ok = ok && !bad;
            string text = bad ? Bad[id].Replace("{PORT}", port) : id == "video" ? "video input is off (no FFmpeg libraries found): to add FFmpeg, run install.ps1 -WithVideo" : "stub: " + id;
            if (!all.Contains("--json")) Console.Error.WriteLine("basalt doctor: " + (bad ? "error: " : "") + text);
            rows.Add("{\"id\":" + Quote(id) + ",\"status\":" + (bad ? "\"fail\"" : "\"ok\"") + ",\"message\":" + Quote(text) + "}");
        }
        if (all.Contains("--json"))
            Console.WriteLine("{\"schema\":1,\"ok\":" + (ok ? "true" : "false") + ",\"driver\":{\"name\":\"621.24\",\"cuda\":\"13.5\"}," +
                "\"gpus\":[{\"index\":0,\"name\":\"stub GPU\",\"arch\":\"12.1\",\"vram_mib\":37376}],\"checks\":[" + string.Join(",", rows) + "]}");
        return ok ? 0 : 1;
    }
}
'@
