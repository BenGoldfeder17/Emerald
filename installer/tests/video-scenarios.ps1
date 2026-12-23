# video-scenarios.ps1 - the scenarios of run-scenarios.ps1 (dot-sourced by it) about FFmpeg's libraries for video input.
# The stub answers for the publisher with a miniature archive; video-download fetches the real one.

$script:five = "avcodec-63.dll", "avformat-63.dll", "avutil-61.dll", "swresample-7.dll", "swscale-10.dll"
$script:ffZip = "ffmpeg-n9.1-7-gb19b76de55-winarm64-lgpl-shared-9.1.zip"
# Points the scratch copy at a miniature of the archive ($Text makes its content differ, as a later version's would).
function Use-MiniFFmpeg([string]$Text = "one") {
    $d = Join-Path $Work "ffmpeg-$Text"; $in = Join-Path $d "ffmpeg-mini\bin"; $zip = Join-Path $serveDir $script:ffZip
    if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force }
    New-Item -ItemType Directory -Force $in | Out-Null
    foreach ($n in $script:five + @("avfilter-12.dll", "ffmpeg.exe")) { [IO.File]::WriteAllText((Join-Path $in $n), "$n $Text") }
    [IO.File]::WriteAllText((Join-Path $d "ffmpeg-mini\LICENSE.txt"), "GNU LESSER GENERAL PUBLIC LICENSE")
    foreach ($f in $zip, "$zip.faults") { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f -Force } }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory($d, $zip)
    $p = Join-Path $script:root "installer\video.ps1"
    $t = [IO.File]::ReadAllText((Join-Path $InstallerDir "video.ps1")).Replace("https://github.com/BtbN", "http://127.0.0.1:$StubPort")
    [IO.File]::WriteAllText($p, $t + "`r`n`$script:FFmpeg.Size = [int64]$((Get-Item -LiteralPath $zip).Length); `$script:FFmpeg.Sha = `"$((Get-FileHash -LiteralPath $zip).Hash.ToLower())`"`r`n")
}
function Get-FFmpegFiles { return @(Get-ChildItem -LiteralPath (Join-Path $script:root "bin") -File | Where-Object { $_.Name -match '^(av|sw)|ffmpeg' } | ForEach-Object { $_.Name } | Sort-Object) }
function Get-VideoRequests { return ([regex]::Matches((Get-Requests), "GET [^\n]*winarm64-lgpl-shared")).Count }
function Remove-FFmpegFiles { foreach ($n in Get-FFmpegFiles) { Remove-Item -LiteralPath (Join-Path $script:root "bin\$n") -Force } }
function Reset-Video { Reset-Tree; Remove-FFmpegFiles; Use-MiniFFmpeg }
$script:allSix = (@($script:five) + "ffmpeg-LICENSE.txt" | Sort-Object) -join ","

Scenario "video-asked-for" {
    Reset-Video
    Install (@("-Models", "qwen4", "-DryRun", "-WithVideo") + $link)
    Check "a dry run names the download, its size and its licence, and changes nothing" ($code -eq 0 -and $text -match "would: download [^\n]*winarm64-lgpl-shared" -and $text -match "\d MB, licence LGPL" -and (Get-FFmpegFiles).Count -eq 0)
    Install (@("-Models", "qwen4") + $link)
    Check "without -WithVideo nothing is fetched, and the run says how to get it" ($code -eq 0 -and (Get-VideoRequests) -eq 0 -and (Get-FFmpegFiles).Count -eq 0 -and $text -match "ideo input: off[^\n]*-WithVideo")
    Install (@("-Models", "qwen4", "-WithVideo") + $link)
    Check "-WithVideo puts the five libraries and the licence into bin\, and no more" ($code -eq 0 -and ((Get-FFmpegFiles) -join ",") -eq $script:allSix)
    Check "the archive does not stay" (@(Get-ChildItem -LiteralPath (Join-Path $script:root ".emerald\downloads") -Recurse -File -ErrorAction SilentlyContinue).Count -eq 0)
    $n = Get-VideoRequests
    Install @("-SkipModel", "-NonInteractive")
    Check "the next run finds them without asking for anything" ($code -eq 0 -and (Get-VideoRequests) -eq $n -and $text -match "already done: FFmpeg")
    Remove-Item -LiteralPath (Join-Path $script:root "bin\swscale-10.dll") -Force
    Install @("-SkipModel", "-NonInteractive")
    Check "a library that is gone comes back" ($code -eq 0 -and ((Get-FFmpegFiles) -join ",") -eq $script:allSix)
    if ($StubEngine) { Check "an engine that does not load them is a warning for somebody who asked for video" ((Get-Step 6) -match "warning: video input is off") }
    Use-MiniFFmpeg "two"
    Install @("-SkipModel", "-NonInteractive")
    Check "a newer pinned version replaces them" ($code -eq 0 -and [IO.File]::ReadAllText((Join-Path $script:root "bin\avcodec-63.dll")) -eq "avcodec-63.dll two")
    [IO.File]::WriteAllText((Join-Path $script:root "bin\avutil-61.dll"), "somebody else's")
    Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-Yes", "-DryRun")
    Check "a dry run of the uninstaller names them" ($code -eq 0 -and $text -match "would: delete [^\n]*avcodec-63\.dll")
    $keep = $script:root; $script:root = Join-Path $Work "video-uninstall"      # the environment of the other tree stays
    try {
        New-Tree $script:root; Use-MiniFFmpeg; New-Item -ItemType Directory -Force (Join-Path $script:root ".emerald") | Out-Null
        foreach ($n in $script:five + "ffmpeg-LICENSE.txt") { Copy-Item -LiteralPath (Join-Path $keep "bin\$n") -Destination (Join-Path $script:root "bin") }
        Copy-Item -LiteralPath (Join-Path $keep ".emerald\ffmpeg.json") -Destination (Join-Path $script:root ".emerald")
        Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-Yes")
        Check "the uninstaller removes what the installer put there and leaves a library that is another's" ($code -eq 0 -and ((Get-FFmpegFiles) -join ",") -eq "avutil-61.dll")
    } finally { $script:root = $keep; Remove-FFmpegFiles }
}
Scenario "video-does-not-stop-an-install" {
    Reset-Video
    $zip = Join-Path $serveDir $script:ffZip
    [IO.File]::WriteAllText("$zip.faults", "404")
    Install (@("-Models", "qwen4", "-WithVideo") + $link)
    Check "a build the publisher no longer has: a warning that names the way by hand, and Emerald is installed" ($code -eq 0 -and $text -match "WARN\][^\n]*HTTP 404" -and $text -match "platforms\.md" -and (Test-Link "Start Emerald") -and (Get-FFmpegFiles).Count -eq 0)
    Check "the last screen says that video does not work" ($text.Substring($text.IndexOf("Emerald is installed")) -match "ideo input is not set up")
    $b = [IO.File]::ReadAllBytes($zip); $b[40] = $b[40] -bxor 1; [IO.File]::WriteAllBytes($zip, $b)
    Install @("-SkipModel", "-WithVideo", "-NonInteractive")
    Check "an archive with another SHA-256 is deleted and not unpacked" ($code -eq 0 -and $text -match "WARN\][^\n]*SHA-256" -and (Get-FFmpegFiles).Count -eq 0 -and -not (Test-Path -LiteralPath (Join-Path $script:root ".emerald\downloads\$($script:ffZip)")))
    Use-MiniFFmpeg
    [IO.File]::WriteAllText((Join-Path $script:root "bin\avformat-63.dll"), "the user's own")
    $n = Get-VideoRequests
    Install @("-SkipModel", "-WithVideo", "-NonInteractive")
    Check "FFmpeg libraries somebody else put into bin\ stay as they are" ($code -eq 0 -and (Get-VideoRequests) -eq $n -and $text -match "WARN\][^\n]*avformat-63\.dll" -and [IO.File]::ReadAllText((Join-Path $script:root "bin\avformat-63.dll")) -eq "the user's own")
    Remove-FFmpegFiles
}
# What refused the FFmpeg download is not what goes wrong in a later step.
Scenario "video-refusal-ends-there" {
    $stampFile = Join-Path $script:root ".emerald\venv.stamp"; $stamp = [IO.File]::ReadAllText($stampFile)
    $fails = @{ PATH = "$(New-FakeUv 'after-video' "0.13.8 $($script:arm)");$env:PATH" }
    try {
        Reset-Video; Remove-Item -LiteralPath $stampFile
        [IO.File]::WriteAllText((Join-Path $serveDir "$($script:ffZip).faults"), "407")
        Install (@("-Models", "qwen4", "-WithVideo") + $link) @() $fails
        Check "a proxy refuses it, then uv fails: the message is uv's" ($code -eq 1 -and $text -match "WARN\][^\n]*refused the sign-in" -and $text -match "FAIL\][^\n]*uv sync")
        New-Certs
        With-Proxy "none" -Inspect "$($script:certs)\site.pem" {
            Reset-Video
            $f = Join-Path $script:root "installer\video.ps1"
            [IO.File]::WriteAllText($f, [IO.File]::ReadAllText($f).Replace("http://127.0.0.1:$StubPort", "https://hub.test:$StubPort"))
            $e = New-ProxyEnv; $e.PATH = $fails.PATH; $e.SSL_CERT_FILE = ""
            Install (@("-Models", "qwen4", "-WithVideo") + $link) @() $e
            Check "its certificate is not trusted, then uv fails: the same" ($code -eq 1 -and $text -match "WARN\][^\n]*does not trust the certificate" -and $text -match "FAIL\][^\n]*uv sync")
        }
    } finally { [IO.File]::WriteAllText($stampFile, $stamp) }
    Reset-Video
    Copy-Item -LiteralPath (Join-Path $packs $names["muse"]) -Destination $serveDir
    [IO.File]::WriteAllText((Join-Path $serveDir "$($script:ffZip).faults"), "407")
    [IO.File]::WriteAllText((Join-Path $serveDir ($names["muse"] + ".refuse")), "emerald-installer")
    Install @("-Models", "muse", "-WithVideo", "-NonInteractive") -Seconds 300
    Check "a pack that does not come the plain way is still tried with huggingface_hub" ($code -eq 0 -and $text -match "refused the sign-in" -and $text -match "trying huggingface_hub" -and (Test-Pack "muse"))
}
Scenario "video-question" {
    Reset-Video
    Install @("-Source", $packs, "-Link") @("1", "n", "y", "", "y", "y", "", "")
    Check "asked after image input; y fetches the libraries" ($code -eq 0 -and $text -match "Video input needs FFmpeg[^\n]*\d MB, licence LGPL" -and ((Get-FFmpegFiles) -join ",") -eq $script:allSix)
    Reset-Video
    Install @("-Source", $packs, "-Link") @("1", "n", "y", "", "n", "16", "")
    Check "not asked when image input is off" ($code -eq 0 -and $text -notmatch "Video input needs FFmpeg" -and (Get-Cfg).engine.'conversation-cache-disk-mib' -eq 16384 -and (Get-FFmpegFiles).Count -eq 0)
}
Scenario "video-and-the-models" {
    Reset-Video
    Install (@("-Models", "muse", "-WithVideo") + $link)
    Check "with Muse alone -WithVideo switches its image input on, and says what that takes" ($code -eq 0 -and (Get-Entry "muse").vision -eq "dynamic" -and $text -match "image input[^\n]*Muse-Glimmer[^\n]*1\.7 GB")
    Install (@("-Models", "qwen4,muse", "-WithVideo", "-NoVision") + $link)
    Check "-WithVideo and -NoVision do not go together" ($code -eq 1 -and $text -match "-NoVision")
    Reset-Video
    Install (@("-Models", "qwen4,muse", "-WithVideo") + $link)
    Check "beside Qwen4, which sees already, Muse stays as it is" ($code -eq 0 -and (Get-Entry "qwen4").vision -eq "dynamic" -and (Get-Entry "muse").PSObject.Properties.Name -notcontains "vision" -and (Get-FFmpegFiles).Count -eq 6)
    Reset-Video
    Install (@("-Models", "qwen38-27b", "-WithVideo") + $link)
    Check "Qwen3.8-27B reads video too" ($code -eq 0 -and (Get-Entry "qwen38-27b").vision -eq "dynamic" -and (Get-FFmpegFiles).Count -eq 6 -and $text -notmatch "reads video \(")
    Reset-Video; $n = Get-VideoRequests
    Install (@("-Models", "cascade3", "-WithVideo") + $link)
    Check "with a model that reads no video nothing is fetched" ($code -eq 0 -and (Get-VideoRequests) -eq $n -and (Get-FFmpegFiles).Count -eq 0 -and $text -match "WARN\][^\n]*reads video")
}
Scenario "video-listed" {
    Check "INSTALL.txt lists -WithVideo" ([IO.File]::ReadAllText((Join-Path $script:root "installer\INSTALL.txt")) -match "(?m)^\s+-WithVideo\s")
}
# From the internet, 57 MB: the pinned build, in the folder of the engine, and the engine's own word for it.
Scenario "video-download" {
    Remove-FFmpegFiles; Copy-Item -LiteralPath (Join-Path $InstallerDir "video.ps1") -Destination (Join-Path $script:root "installer") -Force
    Install @("-SkipModel", "-WithVideo", "-NonInteractive")
    Check "the pinned build comes from its publisher and has the pinned SHA-256" ($code -eq 0 -and $text -match "SHA-256 matches" -and ((Get-FFmpegFiles) -join ",") -eq $script:allSix)
    $py = "import ctypes, sys; [ctypes.WinDLL(sys.argv[1] + '\\' + n, winmode=0x1100) for n in sys.argv[2:]]; print('loaded')"
    Check "the five load with nothing else beside them" ((& (Join-Path $script:root ".venv\Scripts\python.exe") -I -c $py (Join-Path $script:root "bin") @($script:five)) -eq "loaded")
    Remove-FFmpegFiles
}
