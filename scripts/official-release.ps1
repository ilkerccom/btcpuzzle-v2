<#
.SYNOPSIS
  Builds, signs and checks the official release packages.

.DESCRIPTION
  Reads the build hash and the minisign key pair from the maintainer's offline key folder
  (build-hash.txt, minisign.key, minisign.pub), runs scripts/release.ps1 (both packages,
  SHA256SUMS.txt and its minisign signature; minisign asks for the key password), then checks
  that the Windows package reports itself as an official build. Stops on any missing file,
  an empty build hash, or an unofficial result. The build hash is never printed.

.EXAMPLE
  ./scripts/official-release.ps1
  ./scripts/official-release.ps1 -KeyFolder D:\keys\btcpuzzle-release
#>
param(
    [string]$KeyFolder = (Join-Path $HOME "btcpuzzle-release"),
    [string]$Minisign = "minisign"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

foreach ($name in "build-hash.txt", "minisign.key", "minisign.pub") {
    if (-not (Test-Path (Join-Path $KeyFolder $name))) { throw "Missing $name in $KeyFolder." }
}
$hash = (Get-Content (Join-Path $KeyFolder "build-hash.txt") -Raw).Trim()
if (-not $hash) { throw "build-hash.txt is empty." }
$publicKey = (Get-Content (Join-Path $KeyFolder "minisign.pub"))[1].Trim()
# -cnotmatch: a case-insensitive match folds 'I' to a dotless 'ı' under a Turkish culture.
if ($publicKey -cnotmatch '^RW[A-Za-z0-9+/=]+$') { throw "minisign.pub does not hold a minisign public key on its second line." }

Remove-Item Env:BTCPUZZLE_OPERATOR_KEY -ErrorAction SilentlyContinue
$env:BTCPUZZLE_BUILD_HASH = $hash
try {
    & "$PSScriptRoot/release.ps1" -Target all -MinisignSecretKey (Join-Path $KeyFolder "minisign.key") -MinisignPublicKey $publicKey -Minisign $Minisign
    if (-not $?) { throw "release.ps1 failed." }
} finally {
    Remove-Item Env:BTCPUZZLE_BUILD_HASH -ErrorAction SilentlyContinue
}

$version = (Select-String -Path Cargo.toml -Pattern '^version\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
$exe = Join-Path $root "dist/btcpuzzle-$version-windows-x64/btcpuzzle.exe"
if (-not (Test-Path $exe)) { throw "The Windows package was not found at $exe." }
$banner = (& $exe devices 2>&1 | Out-String)
if ($banner -match 'Unofficial build') { throw "The Windows package says 'Unofficial build': the build hash did not reach the build." }
if ($banner -notmatch [regex]::Escape("v$version")) { throw "The Windows package does not report version $version." }
if ($banner -notmatch '5B53-0434-B750-28C7-ABC4') { throw "The Windows package does not show the official operator fingerprint." }
Write-Host "Official release $version is ready in dist/ (signed, official build, fingerprint 5B53-0434-B750-28C7-ABC4)."
