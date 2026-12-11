param(
    [ValidateSet("windows", "linux", "macos", "all")][string]$Target = "all",
    [Parameter(Mandatory=$true)][string]$MinisignSecretKey,
    [Parameter(Mandatory=$true)][string]$MinisignPublicKey,
    [string]$Minisign = "minisign"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if ($env:BTCPUZZLE_OPERATOR_KEY) { throw "Release builds refuse BTCPUZZLE_OPERATOR_KEY." }
if (-not $env:BTCPUZZLE_BUILD_HASH) { throw "BTCPUZZLE_BUILD_HASH must be supplied by the release CI secret." }

& "$PSScriptRoot/package.ps1" -Target $Target -Official
if ($LASTEXITCODE -ne 0) { throw "Package build failed." }

& "$PSScriptRoot/sign-release.ps1" -Dist "$root/dist" -MinisignSecretKey $MinisignSecretKey -MinisignPublicKey $MinisignPublicKey -Minisign $Minisign
