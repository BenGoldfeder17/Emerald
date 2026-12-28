# video.ps1 - FFmpeg's libraries, with which the engine reads video (dot-sourced by install-lib.ps1 and uninstall.ps1;
# ASCII only, Windows PowerShell 5.1). Emerald does not ship them. -WithVideo, or a "y" in the advanced questions, fetches
# them from their publisher into bin\, where the engine looks first.
#
# The build is BtbN's (ffmpeg.org links to it): shared libraries for Windows on Arm without the parts that are under the GPL.
# BtbN keeps the last build of each month for two years, the others for two weeks, so only a month's last one is pinned here.
# install.ps1 -CheckModelOnHub says whether the address still answers.
$script:FFmpeg = @{
    Version = "9.1"                                       # n9.1-7-gb19b76de55, the last build of November 2026
    Url     = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-winarm64-lgpl-shared-9.1.zip"
    Size    = [int64]59335387
    Sha     = "91171f33f07b04caa67289f8b84f95f67f33ced6a508def30188d635eb081a8e"      # checksums.sha256 of that release says the same
    Files   = @("avutil-61.dll", "swresample-7.dll", "swscale-10.dll", "avcodec-63.dll", "avformat-63.dll")
}
$script:VideoModels = @("qwen4", "qwen4-abliterated", "muse")
$script:VideoRecord = Join-Path $script:StateDir "ffmpeg.json"      # what the installer put into bin\, with its SHA-256
$script:VideoProblem = ""

# What the installer put into bin\ and is still there unchanged. Whole: nothing of it is missing.
function Get-OwnFFmpeg {
    $o = @{ Archive = ""; Files = @(); Whole = $false }
    if (-not (Test-Path -LiteralPath $script:VideoRecord)) { return $o }
    try { $r = [IO.File]::ReadAllText($script:VideoRecord) | ConvertFrom-Json; $all = @($r.files.PSObject.Properties) } catch { return $o }
    $o.Archive = [string]$r.archive
    foreach ($p in $all) {
        $f = Join-Path (Join-Path $script:EmeraldRoot "bin") (Split-Path -Leaf $p.Name)
        if ((Test-Path -LiteralPath $f -PathType Leaf) -and (Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash -ieq [string]$p.Value) { $o.Files += $f }
    }
    $o.Whole = $all.Count -gt 0 -and $o.Files.Count -eq $all.Count
    return $o
}
# Another FFmpeg for Arm the engine would find: beside basalt.exe or in a folder of PATH. One for x64 does not load.
function Find-OtherFFmpeg {
    $own = (Get-OwnFFmpeg).Files
    foreach ($v in 63, 62, 61, 60) {
        foreach ($d in @($bin) + @($env:PATH -split ';' | ForEach-Object { $_.Trim().Trim('"') } | Where-Object { $_ -match '^([A-Za-z]:[\\/]|\\\\)' })) {
            try {
                $f = [IO.Path]::Combine($d, "avformat-$v.dll")
                if (-not [IO.File]::Exists($f) -or $own -contains $f) { continue }
                $s = [IO.File]::OpenRead($f)
                try {      # the PE header names the processor
                    $r = New-Object IO.BinaryReader $s
                    [void]$s.Seek(0x3c, "Begin"); $at = $r.ReadInt32(); [void]$s.Seek($at + 4, "Begin")
                    if ($r.ReadUInt16() -eq 0xAA64) { return $f }
                } finally { $s.Close() }
            } catch { }
        }
    }
    return ""
}

# Whether a model takes images after this run: as basalt_config.json will have it, not the record of an earlier choice.
function Test-Sees($Item) { return ((Test-LeftSees $Item) -or $Item -eq $deskDiveItem) }
function Get-VideoItems($Items) { foreach ($s in $Items) { if ($s.Model -ne $null -and $script:VideoModels -contains $s.Model.Key) { $s } } }

# The question beside the one about image input: for the models that read video and will take images.
function Read-VideoAnswer {
    if ($WithVideo -or (Get-OwnFFmpeg).Files.Count -gt 0 -or (Find-OtherFFmpeg)) { return }
    $names = @(Get-VideoItems $targets | Where-Object { if ($askedVision.ContainsKey($_.Model.Key)) { $askedVision[$_.Model.Key] } else { Test-Sees $_ } } | ForEach-Object { Get-ServedName $_ })
    if ($names.Count -eq 0) { return }
    Write-Host ("  Video input needs FFmpeg's libraries, which the installer downloads ({0:N0} MB, licence LGPL 3)." -f ($script:FFmpeg.Size / 1MB))
    $script:videoAsked = $true
    if (Read-YesNo "Video input for $($names -join ', ')? [y/N]" $false) { $script:WithVideo = $true }
}
# -WithVideo needs a model that takes images. When none of those that read video does, this run's get image input.
function Set-VideoTargets {
    if (-not $WithVideo -or $served.Count -eq 0) { return }
    if (@(Get-VideoItems $served | Where-Object { Test-Sees $_ }).Count -gt 0) { return }
    $can = @(Get-VideoItems $targets)
    if ($can.Count -eq 0) {
        Say-Warn "-WithVideo: no model here reads video (Qwen4-35B-A3B, Qwen4 Abliterated and Muse Glimmer 1.5 do), so FFmpeg is not downloaded."
        $script:WithVideo = $false
        return
    }
    foreach ($s in $can) {
        $s.Vision = $true; $s.Forced += Get-VisionKeys $s
        Say-Ok "video needs image input, so it is on now for $(Get-ServedName $s) (takes $($s.Model.VisionCost))"
    }
}

# Puts the libraries into bin\. Whatever goes wrong here is a warning: everything else works without them.
function Install-Video {
    $ff = $script:FFmpeg; $own = Get-OwnFFmpeg; $says = "FFmpeg $($ff.Version)"
    if (-not $WithVideo -and $own.Files.Count -eq 0) {
        if (@(Get-VideoItems $served | Where-Object { Test-Sees $_ }).Count -gt 0) {
            $other = Find-OtherFFmpeg
            if ($other) { Say-Ok "video input: with the FFmpeg you have ($other)" }
            else { Say-Ok ("video input: off. To add FFmpeg's libraries ({0:N0} MB): {1}" -f ($ff.Size / 1MB), (Get-InstallCommand "-SkipModel -WithVideo")) }
        }
        return
    }
    Write-Host ""
    Write-Host "Video input: FFmpeg's libraries" -ForegroundColor Cyan
    if ($own.Whole -and $own.Archive -ieq $ff.Sha) { Say-Ok "already done: $says is in bin\"; return }
    $names = @($own.Files | ForEach-Object { Split-Path -Leaf $_ })
    $foreign = @($ff.Files | Where-Object { $names -notcontains $_ -and (Test-Path -LiteralPath (Join-Path $bin $_)) })
    if ($foreign.Count -gt 0) {
        Say-Warn "bin\ holds $($foreign -join ', '), which the installer did not put there like this. They stay, and nothing is downloaded. For the tested $says delete them and run: $(Get-InstallCommand "-SkipModel -WithVideo")"
        return
    }
    if ($DryRun) { Say-Dry ("download {0} ({1:N0} MB, licence LGPL 3), check its SHA-256, copy {2} into bin\" -f $ff.Url, ($ff.Size / 1MB), ($ff.Files -join ", ")); return }
    $zip = Join-Path $dlDir (Split-Path -Leaf $ff.Url); $new = Join-Path $dlDir "ffmpeg"
    try {
        $h = if (Test-Path -LiteralPath $zip) { (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash } else { "" }
        if ($h -ine $ff.Sha) {
            Say-Do ("downloading $says for Windows on Arm ({0:N0} MB) from github.com/BtbN/FFmpeg-Builds" -f ($ff.Size / 1MB))
            Get-Download $ff.Url $zip $ff.Size
            $h = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
            if ($h -ine $ff.Sha) { Remove-Item -LiteralPath $zip -Force; throw "the download has SHA-256 $h, not the pinned one. It was deleted and not unpacked." }
        }
        Say-Ok "SHA-256 matches the pinned value"
        if (Test-Path -LiteralPath $new) { Remove-Item -LiteralPath $new -Recurse -Force }
        [void][IO.Directory]::CreateDirectory($new)
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $files = [ordered]@{}; $za = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            foreach ($n in $ff.Files + "LICENSE.txt") {
                $ent = $za.Entries | Where-Object { $_.Name -ieq $n } | Select-Object -First 1
                if ($ent -eq $null) { throw "$n is not in the archive" }
                $to = if ($n -eq "LICENSE.txt") { "ffmpeg-LICENSE.txt" } else { $n }
                [IO.Compression.ZipFileExtensions]::ExtractToFile($ent, (Join-Path $new $to), $true)
                $files[$to] = (Get-FileHash -LiteralPath (Join-Path $new $to) -Algorithm SHA256).Hash.ToLowerInvariant()
            }
        } finally { $za.Dispose() }
        # The old ones go first (Windows refuses while Emerald runs with them), and the record is written before the new ones
        # move in, so that a run that is cut off here leaves nothing in bin\ the next one does not know.
        foreach ($f in $own.Files) { Assert-Inside $f $bin; Remove-Item -LiteralPath $f -Force }
        [IO.File]::WriteAllText($script:VideoRecord, (ConvertTo-PlainJson ([ordered]@{ version = $ff.Version; archive = $ff.Sha; url = $ff.Url; files = $files })) + "`r`n")
        foreach ($n in $files.Keys) { Move-Item -LiteralPath (Join-Path $new $n) -Destination (Join-Path $bin $n) -Force }
        Remove-Item -LiteralPath $new -Recurse -Force; Remove-Item -LiteralPath $zip -Force
        Say-Ok "$says is in bin\, five libraries. Licence: LGPL 3, bin\ffmpeg-LICENSE.txt. Source: ffmpeg.org, github.com/BtbN/FFmpeg-Builds"
    } catch {
        $script:VideoProblem = $_.Exception.Message.TrimEnd(".")
        $script:ProxyRefused = $false; $script:CertRefused = $false; $script:PageAnswered = $false      # the run goes on, and a later step reads them as its own
        Say-Warn "video input is not set up: $($script:VideoProblem). Everything else works without it. To try again: $(Get-InstallCommand "-SkipModel -WithVideo"). Or put any shared FFmpeg 6 to 9 for Windows on Arm into bin\ (docs\platforms.md, FFmpeg for video)."
    }
}
# For the last screen.
function Show-VideoResult {
    if ($script:VideoProblem) { Say-Warn "Video input is not set up (the reason is above). To try again: $(Get-InstallCommand "-SkipModel -WithVideo")" }
    elseif ($WithVideo) { Write-Host "Video input: send a clip as a `"video_url`" part in a request (docs\running.md, Video). Restart Emerald if it is running." }
}
