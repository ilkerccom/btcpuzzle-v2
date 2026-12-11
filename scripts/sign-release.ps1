param(
    [string]$Dist = "dist",
    [Parameter(Mandatory=$true)][string]$MinisignSecretKey,
    [Parameter(Mandatory=$true)][string]$MinisignPublicKey,
    [string]$Minisign = "minisign"
)
$ErrorActionPreference = "Stop"
$distPath = (Resolve-Path $Dist).Path
$archives = Get-ChildItem $distPath -File | Where-Object Name -Match '^btcpuzzle-.+-((windows|linux)-x64|macos-arm64)\.(zip|tar\.gz)$' | Sort-Object Name
if (-not $archives) { throw "No release archives were found in $distPath." }
$sums = Join-Path $distPath "SHA256SUMS.txt"
$archives | ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant(), $_.Name } | Set-Content -Encoding ascii $sums
& $Minisign -S -s $MinisignSecretKey -m $sums -x "$sums.minisig" -t "btcpuzzle client release checksums"
if ($LASTEXITCODE -ne 0) { throw "minisign signing failed." }
& $Minisign -V -P $MinisignPublicKey -m $sums -x "$sums.minisig"
if ($LASTEXITCODE -ne 0) { throw "minisign verification failed." }
Write-Host "Signed release files are ready in $distPath."
