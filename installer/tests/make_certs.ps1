# make_certs.ps1 -Dir <folder> [-Names a,b]: the certificates of a network that opens HTTPS, for the tests. Windows PowerShell 5.1.
#
#   root.pem   the network's own root certificate. Like some real ones it lacks two extensions (key usage, key identifiers),
#              which Python's own check asks for since 3.13 and Windows does not.
#   site.pem   a certificate for the given names signed by it, and its key
#   other.pem  a root certificate that signed neither
#
# Everything is made in memory and written to these files. No certificate store of the computer or the user is touched.
param([Parameter(Mandatory = $true)][string]$Dir,
      [string[]]$Names = @("pypi.org", "files.pythonhosted.org", "github.com", "release-assets.githubusercontent.com", "hub.test", "localhost"))
$ErrorActionPreference = "Stop"
$x = "Security.Cryptography.X509Certificates"
$sha256 = [Security.Cryptography.HashAlgorithmName]::SHA256; $padding = [Security.Cryptography.RSASignaturePadding]::Pkcs1
$from = [DateTimeOffset]::UtcNow.AddDays(-1); $until = $from.AddDays(30)

function ConvertTo-Der([byte]$Tag, [byte[]]$Content) {
    $n = $Content.Length
    if ($n -lt 128) { $head = [byte[]]@($Tag, $n) } elseif ($n -lt 256) { $head = [byte[]]@($Tag, 0x81, $n) } else { $head = [byte[]]@($Tag, 0x82, ($n -shr 8), ($n -band 255)) }
    return ,([byte[]]($head + $Content))
}
function ConvertTo-Pem([string]$Kind, [byte[]]$Der) {
    return "-----BEGIN $Kind-----`n" + [Convert]::ToBase64String($Der, "InsertLineBreaks").Replace("`r", "") + "`n-----END $Kind-----`n"
}
function New-Request([string]$Name, $Key) { return New-Object "$x.CertificateRequest" "CN=$Name", $Key, $sha256, $padding }
function New-Root([string]$Name) {
    $r = New-Request $Name (New-Object Security.Cryptography.RSACng 2048)      # a key without a name: Windows does not keep it
    $r.CertificateExtensions.Add((New-Object "$x.X509BasicConstraintsExtension" $true, $false, 0, $true))
    return $r.CreateSelfSigned($from, $until)
}
New-Item -ItemType Directory -Force $Dir | Out-Null
$Dir = (Resolve-Path -LiteralPath $Dir).ProviderPath
$root = New-Root "Emerald test network"
[IO.File]::WriteAllText("$Dir\root.pem", (ConvertTo-Pem "CERTIFICATE" $root.RawData))
[IO.File]::WriteAllText("$Dir\other.pem", (ConvertTo-Pem "CERTIFICATE" (New-Root "Emerald test other network").RawData))

$key = New-Object Security.Cryptography.RSACng 2048
$r = New-Request $Names[0] $key
$san = New-Object "$x.SubjectAlternativeNameBuilder"; foreach ($n in $Names) { $san.AddDnsName($n) }
$r.CertificateExtensions.Add($san.Build())
$use = New-Object Security.Cryptography.OidCollection; [void]$use.Add((New-Object Security.Cryptography.Oid "1.3.6.1.5.5.7.3.1"))
$r.CertificateExtensions.Add((New-Object "$x.X509EnhancedKeyUsageExtension" $use, $false))
$site = $r.Create($root, $from, $until.AddDays(-1), [byte[]](1..8))
$p = $key.ExportParameters($true)
[byte[]]$numbers = ConvertTo-Der 2 ([byte[]]@(0))
foreach ($n in $p.Modulus, $p.Exponent, $p.D, $p.P, $p.Q, $p.DP, $p.DQ, $p.InverseQ) { $numbers += ConvertTo-Der 2 ([byte[]](@([byte]0) + $n)) }
[IO.File]::WriteAllText("$Dir\site.pem", (ConvertTo-Pem "RSA PRIVATE KEY" (ConvertTo-Der 0x30 $numbers)) + (ConvertTo-Pem "CERTIFICATE" $site.RawData))
