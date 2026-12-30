# scenarios-paths.ps1 - scenarios about terminals, drives and folders. Dot-sourced by run-scenarios.ps1.

Scenario "x64-terminal" {
    $o = Join-Path $out ("{0:000}.txt" -f (++$script:runNo))
    # a terminal that runs as x64 under Prism (Git Bash, some editors) hands that on to its children
    & cmd.exe /c "start `"`" /b /wait /machine amd64 `"$psExe`" -NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $root 'installer\install.ps1')`" -SkipModel -NonInteractive -DryRun -StartMenuName `"$StartMenuName`" > `"$o`" 2>&1"
    $t = [IO.File]::ReadAllText($o)
    Check "an x64 terminal on this ARM64 machine is not taken for an x64 Windows" ($t -match "Windows on ARM64" -and $t -match "Dry run finished")
}
Scenario "link-other-drive" {
    $own = Get-OwnLetter @("Y", "X", "W", "V", "U", "T"); $letter = $own.Letter      # scenarios-space.ps1
    & subst.exe "${letter}:" $packs
    try {
        Install @("-Models", "muse", "-Source", "${letter}:\", "-Link", "-NonInteractive")
        Check "-Link from another drive says it copies" ($code -eq 0 -and $text -match "\[WARN\][^\n]*-Link" -and (Test-Pack "muse"))
    } finally { & subst.exe "${letter}:" /D; $own.Hold.ReleaseMutex(); $own.Hold.Dispose() }
}

# Windows PowerShell 5.1 reads [ ] in the file a hard link is made from as a pattern
Scenario "link-odd-folder" {
    foreach ($name in "packs [old]", "packs ``[a-z]`` x") {
        Reset-Tree
        $d = Join-Path $Work $name; New-Item -ItemType Directory -Force $d | Out-Null
        foreach ($f in $names["qwen4"], ($names["qwen4"] + ".ngram")) { Copy-Item -LiteralPath (Join-Path $packs $f) -Destination $d }
        Install @("-Models", "qwen4", "-Source", $d, "-Link", "-NonInteractive")
        $links = @(foreach ($f in $names["qwen4"], ($names["qwen4"] + ".ngram")) { @(& fsutil.exe hardlink list (Join-Path $root "models\$f")).Count })
        Check "-Link from '$name': the pack and its table are links, not copies" ($code -eq 0 -and "$links" -eq "2 2" -and $text -match "hard-linked[^\n]*NVFP4\.basalt" -and $text -notmatch "copying|could not be linked")
    }
}

# ---- everything once in a folder with spaces, parentheses, and non-code-page Unicode, then uninstall
Scenario "odd-path-and-uninstall" {
    $keep = $script:root
    $lodz = ([string][char]0x0141) + ([string][char]0x00F3) + "d" + ([string][char]0x017A)
    $script:root = Join-Path $Work "My Emerald ($lodz) folder"
    try {
        New-Tree $script:root
        Install (@("-Models", "qwen4,muse", "-DeskDive") + $link) @() @{} 600
        Check "installs in a folder with spaces, parentheses and non-ASCII Unicode (incl. Step 6 checks)" ($code -eq 0 -and (Get-Aliases) -eq "$($alias['qwen4']),$($alias['muse'])" -and (Test-Link "Start DeskDive") -and $text -match "doctor passed" -and $text -match "config check passed")
        Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-Yes")
        Check "uninstall removes shortcuts, environment, DLLs and the toml" ($code -eq 0 -and -not (Test-Path -LiteralPath $menuDir) -and -not (Test-Path (Join-Path $script:root ".venv")) -and -not (Test-Path (Join-Path $script:root ".emerald")) -and -not (Test-Path (Join-Path $script:root "bin\cublas64_13.dll")) -and (Get-Toml) -eq "")
        Check "and keeps the packs" ((Test-Pack "qwen4") -and (Test-Pack "muse"))
        Check "it says what stays outside the folder" ($text -match "\.cache\\basalt" -and $text -match "\.config\\deskdive" -and ($env:UV_CACHE_DIR -or $text -match "uv\\cache \([\d.,]+ [GM]B now\)"))
        $same = Join-Path $script:root ("models\" + $names["qwen4"] + ".ngram.same")      # what the engine notes beside a shared table copy
        [IO.File]::WriteAllText($same, "same")
        Invoke-Script (Join-Path $script:root "installer\uninstall.ps1") @("-RemoveModel")
        Check "-RemoveModel deletes the links, not the source packs" (-not (Test-Pack "qwen4") -and -not (Test-Pack "qwen4" ".ngram") -and -not (Test-Path -LiteralPath $same) -and (Test-Path (Join-Path $packs $names["qwen4"])))
    } finally { $script:root = $keep }
}

# ---- a command that a text tells the user to run is whole: Windows' default policy refuses a script called by its name
Scenario "commands-as-typed" {
    $short = @(foreach ($f in Get-ChildItem -LiteralPath $InstallerDir -Filter *.ps1 -File) {
        foreach ($l in [IO.File]::ReadAllLines($f.FullName)) { if ($l -match '^[^#]*["(\s\\]install\.ps1 -[A-Z]' -or $l -match 'run the installer( again)? with -[A-Z]') { "$($f.Name): $($l.Trim())" } }
    })
    if ($short.Count -gt 0) { Write-Host "      $($short -join "`n      ")" }
    Check "no text names the installer with an option alone" ($short.Count -eq 0)
    Install (@("-Models", "qwen4", "-NoDeskDive") + $link)
    $typed = [regex]::Match($text, '(?m)DeskDive desktop controller: off[^\n]*?(powershell .*-DeskDive)\s*$').Groups[1].Value
    Invoke-Typed "$typed -NonInteractive" $env:SystemRoot
    Check "the one for DeskDive runs as printed, from another folder" ($code -eq 0 -and (Get-Toml) -match "providers\.emerald")
}
