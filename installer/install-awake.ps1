# install-awake.ps1 - keeps the computer awake while the installer downloads or converts, and says so when it runs on
# battery. Dot-sourced by install.ps1; ASCII only, Windows PowerShell 5.1.
#
# The request is for the computer alone, never for the screen. It is made before the first download (common.ps1's
# Get-Download, uv's sync, Cascade-3's fetch) and taken back by install.ps1 when the steps are over, however they end; a
# closed window ends it with the process. Windows ends it about 5 minutes after the sleep time on battery, and closing
# the lid still puts the computer to sleep.

$script:awake = $false           # held by Windows
$script:awakeFailed = $false     # Windows refused it; do not retry or warn again

$script:AwakeCode = @'
public static class EmeraldAwake {
    [System.Runtime.InteropServices.DllImport("kernel32.dll")] static extern uint SetThreadExecutionState(uint flags);
    // ES_CONTINUOUS | ES_SYSTEM_REQUIRED, or ES_CONTINUOUS alone, which takes it back. For the thread that calls.
    public static bool Hold(bool on) { return SetThreadExecutionState(on ? 0x80000001u : 0x80000000u) != 0; }
}
'@
# The one call to Windows.
function Set-Awake([bool]$On) {
    if (-not ("EmeraldAwake" -as [type])) { Add-Type -TypeDefinition $script:AwakeCode }
    if (-not [EmeraldAwake]::Hold($On)) { throw "SetThreadExecutionState failed" }
}

function Start-Awake {
    if ($script:awake -or $script:awakeFailed) { return }
    $script:awake = $true      # before the call: a run that is stopped right after it still takes it back
    try { Set-Awake $true }
    catch {      # application control can refuse what Add-Type builds
        $script:awake = $false
        $script:awakeFailed = $true
        Say-Warn "Windows did not let the installer keep this computer awake, and a download stops while it sleeps: until the installer is done, keep the charger connected and the lid open, and do not let it go to sleep."
    }
}
function Stop-Awake {
    if (-not $script:awake) { return }
    $script:awake = $false
    try { Set-Awake $false } catch { }      # it ends with the process at the latest
}

function Test-OnBattery {
    try { Add-Type -AssemblyName System.Windows.Forms; return [string][System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq "Offline" }
    catch { return $false }
}
# Step 1: on battery the request does not hold for long. Said when a model has yet to be downloaded or converted.
function Show-BatteryHint($Plan) {
    $large = @($Plan | Where-Object {
        ($_.Action -in "download", "convert" -and -not (Test-PackSize ($_.Dest + ".part") $_.Model)) -or ($_.Helper -in "add", "copy" -and $_.HelperBytes -gt 0) })
    if ($large.Count -gt 0 -and (Test-OnBattery)) {
        Say-Warn "This computer runs on battery, and Windows puts a laptop on battery to sleep even during a download: connect the charger and leave the lid open until the installer is done."
    }
}
