# install-signing.ps1 - step 1 of install.ps1: what this computer does with programs that are not signed, as Emerald's are
# not. Dot-sourced after install-lib.ps1; ASCII only, Windows PowerShell 5.1. The state is a fact of common.ps1
# (Get-SmartAppControl), which also says what a refused program means (Test-Refused, Get-RefusalAdvice).

function Test-SmartAppControl($Facts) {
    if ($Facts.SmartAppControl -eq 1) {
        Say-Warn "Smart App Control is on. It lets a program run when it is signed or Microsoft's service knows it as safe; Emerald's are not signed, so Windows can block them, now or after an update."
        Write-Host "       There is no exception for one program. It is under Windows Security > App & browser control; off, Emerald runs,"
        Write-Host "       and every program on this computer is protected less. If you want it on, close this window."
    } elseif ($Facts.SmartAppControl -eq 2) {
        Say-Ok "Smart App Control is in its evaluation mode and blocks nothing now. If Windows turns it on, it can stop Emerald, whose programs are not signed."
    }
}
