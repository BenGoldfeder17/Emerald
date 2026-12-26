# scenarios-pictures.ps1 - scenarios about the encoded pictures that a server leaves in the temp folder when it is ended at
# once. Dot-sourced by run-scenarios.ps1, which gives every script a temp folder of the test's own.

$script:picTemp = $env:TEMP
$script:picServer = Join-Path $Work "picture-server.py"      # as far as pictures go, a server: its own code makes and holds the folder
[IO.File]::WriteAllText($script:picServer, (@(
    "import os, sys, time"
    "sys.path.insert(0, os.getcwd())"
    "from serve.engine.vision import EngineVision"
    "v = EngineVision({})"
    "(v.dir / 'picture.sve').write_bytes(b'e' * 3145728)"
    "time.sleep(300)") -join "`n"))
function Get-PictureFolders { return @(Get-ChildItem -LiteralPath $script:picTemp -Directory -Filter "basalt-vision-*" | ForEach-Object { $_.Name }) }
function Clear-Pictures { foreach ($n in Get-PictureFolders) { [IO.Directory]::Delete((Join-Path $script:picTemp $n), $true) } }
# waits until a picture lies in a folder that was not there before, and names that folder
function Wait-Picture([string[]]$Before) {
    for ($i = 0; $i -lt 120; $i++) {
        $new = @(Get-PictureFolders | Where-Object { $Before -notcontains $_ -and (Test-Path -LiteralPath (Join-Path $script:picTemp "$_\picture.sve")) })
        if ($new.Count -gt 0) { Start-Sleep -Milliseconds 300; return $new[0] }
        Start-Sleep -Milliseconds 250
    }
    throw "the stand-in server made no folder"
}
function New-Pictures([string]$Name, [double]$DaysOld = 0, [switch]$Lock) {
    $d = Join-Path $script:picTemp $Name; New-Item -ItemType Directory $d | Out-Null
    [IO.File]::WriteAllBytes((Join-Path $d "a.sve"), (New-Object byte[] 1048576))
    if ($Lock) { [IO.File]::WriteAllText((Join-Path $d "server.lock"), "") }
    $when = [DateTime]::UtcNow.AddDays(-$DaysOld)
    foreach ($f in [IO.Directory]::GetFiles($d)) { [IO.File]::SetLastWriteTimeUtc($f, $when) }
    [IO.Directory]::SetLastWriteTimeUtc($d, $when)
}
function Test-Picture([string]$Name, [string]$File = "a.sve") { return (Test-Path -LiteralPath (Join-Path $script:picTemp "$Name\$File")) }
# another server that lives through $Body: its folder is $other
function Use-OtherServer([scriptblock]$Body) {
    $before = Get-PictureFolders
    $py = Join-Path $script:root ".venv\Scripts\python.exe"
    $srv = Start-Process -FilePath $py -WindowStyle Hidden -PassThru -WorkingDirectory $script:root -ArgumentList "`"$($script:picServer)`""
    try { $other = Wait-Picture $before; & $Body } finally { & taskkill.exe /PID $srv.Id /T /F | Out-Null; $srv.WaitForExit() }
}

Scenario "pictures-after-stop" {
    Clear-Pictures
    Install (@("-Models", "qwen4") + $link)
    $e = @{ EMERALD_TEST_ENGINE = "serve-pictures"; EMERALD_TEST_SERVER = $script:picServer }
    $start = Join-Path $root "installer\start-emerald.ps1"
    Use-Program "basalt.exe" { param($f) Copy-Item -LiteralPath $script:stubExe -Destination $f } {
        Use-OtherServer {
            $r = Start-Script $start @() @("", "") $e
            $mine = Wait-Picture @($other)
            Invoke-Script (Join-Path $root "installer\stop-emerald.ps1")
            Check "Stop Emerald ends the server" ($code -eq 0 -and $text -match "Emerald stopped\.")
            [void]$r.Process.WaitForExit(20000)
            Check "and the server's window closes" $r.Process.HasExited
            $said = $text + (Read-Shared "$($r.Base).txt")
            Check "its pictures are gone from the temp folder" (-not (Test-Path -LiteralPath (Join-Path $script:picTemp $mine)))
            Check "which is said once, with the size" ([regex]::Matches($said, "Removed 1 folder with encoded pictures in the temp folder, 3\.0 MB").Count -eq 1)
            Check "the pictures of another server that runs stay" (Test-Picture $other "picture.sve")

            $r = Start-Script $start @() @("", "") $e
            $mine = Wait-Picture @($other)
            & taskkill.exe /PID ([IO.File]::ReadAllText((Join-Path $root ".emerald\server.pid")).Split("|")[0]) /T /F | Out-Null
            [void]$r.Process.WaitForExit(20000)
            Check "a server that ends in another way is cleaned up by its window" ($r.Process.HasExited -and -not (Test-Path -LiteralPath (Join-Path $script:picTemp $mine)) -and (Test-Picture $other "picture.sve"))
        }
    }
    Clear-Pictures
}
Scenario "pictures-at-uninstall" {
    Clear-Pictures
    New-Pictures "basalt-vision-dead_000" -Lock                     # its server has ended
    New-Pictures "basalt-vision-old00000" -DaysOld 3.1              # 1.3.0 and older made no lock file
    New-Pictures "basalt-vision-young000" -DaysOld 2.9
    New-Pictures "basalt-vision-test-abcd1234" -DaysOld 30 -Lock    # no name that a server gives
    New-Pictures "basalt-vision-deep0000" -DaysOld 30 -Lock         # a server makes no folder in its folder
    New-Item -ItemType Directory (Join-Path $script:picTemp "basalt-vision-deep0000\sub") | Out-Null
    New-Pictures "beside" -DaysOld 30 -Lock
    New-Pictures "basalt-vision-pictures" -DaysOld 30               # a user's own folder: a server writes no family.jpg
    $own = Join-Path $script:picTemp "basalt-vision-pictures\family.jpg"; [IO.File]::WriteAllText($own, "mine")
    foreach ($p in $own, [IO.Path]::GetDirectoryName($own)) { (Get-Item -LiteralPath $p).LastWriteTimeUtc = [DateTime]::UtcNow.AddDays(-30) }
    & cmd.exe /d /c "mklink /J `"$script:picTemp\basalt-vision-junction`" `"$script:picTemp\beside`"" | Out-Null
    $keep = $script:root
    Use-OtherServer {
        try {
            $script:root = Join-Path $Work "pictures tree"; New-Tree $script:root
            $un = Join-Path $script:root "installer\uninstall.ps1"
            Invoke-Script $un @("-Yes", "-DryRun", "-StartMenuName", $StartMenuName)
            Check "a dry run names them and deletes none" ($code -eq 0 -and $text -match "would: delete 2 folders with encoded pictures in the temp folder, 2\.0 MB" -and (Test-Picture "basalt-vision-dead_000") -and (Test-Picture "basalt-vision-dead_000" "server.lock") -and (Test-Picture "basalt-vision-old00000"))
            Invoke-Script $un @("-Yes", "-StartMenuName", $StartMenuName)
            Check "the uninstaller says at its start that it deletes them" ($code -eq 0 -and $text -match "the encoded pictures its servers left in the temp folder")
            Check "and does" ($text -match "removed 2 folders with encoded pictures" -and (Get-PictureFolders) -notcontains "basalt-vision-dead_000" -and (Get-PictureFolders) -notcontains "basalt-vision-old00000")
            Check "those of a server that runs stay" (Test-Picture $other "picture.sve")
            Check "a folder without a lock file stays for three days" (Test-Picture "basalt-vision-young000")
            Check "a folder with a file that no server makes stays, with all that is in it" ((Test-Picture "basalt-vision-pictures" "family.jpg") -and (Test-Picture "basalt-vision-pictures"))
            Check "other names, links and folders with folders in them stay" ((Test-Picture "basalt-vision-test-abcd1234") -and (Test-Picture "basalt-vision-deep0000") -and (Test-Picture "basalt-vision-junction") -and (Test-Picture "beside") -and (Test-Picture "beside" "server.lock"))
        } finally { $script:root = $keep }
    }
    [IO.Directory]::Delete((Join-Path $script:picTemp "basalt-vision-junction"))      # the junction alone
    Clear-Pictures
}
