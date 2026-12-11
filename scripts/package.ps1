<#
.SYNOPSIS
  Builds release packages of the btcpuzzle client.

.DESCRIPTION
  windows: builds on this machine (needs Rust; nvcc optional for CUDA).
  linux:   builds inside Docker (build/linux.Dockerfile, CUDA 12.8).
  macos:   builds on this machine, which must be a Mac with Apple silicon
           (M1/M2/M3/M4); GPUs run through Apple's OpenCL, no CUDA.
           Not part of "all", which runs on Windows.
  Output:  dist/btcpuzzle-<version>-windows-x64.zip
           dist/btcpuzzle-<version>-linux-x64.tar.gz
           dist/btcpuzzle-<version>-macos-arm64.tar.gz
  Each package holds btcpuzzle, README.md, LICENSE and pool.conf.example,
  plus SHA256SUMS.txt.

  Official builds pass the build hash through BTCPUZZLE_BUILD_HASH. The
  operator public key comes from crates/client/operator.pub;
  BTCPUZZLE_OPERATOR_KEY overrides it (only for tests against a mock pool).

.EXAMPLE
  ./scripts/package.ps1 -Target windows
  ./scripts/package.ps1 -Target linux
  ./scripts/package.ps1 -Target all
  ./scripts/package.ps1 -Target macos
#>
param(
    [ValidateSet("windows", "linux", "macos", "all")]
    [string]$Target = "all",
    [switch]$Official
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:Path += ";$env:USERPROFILE\.cargo\bin"

# An empty value (e.g. a skipped prompt in VS Code) means "not set".
foreach ($v in "BTCPUZZLE_BUILD_HASH", "BTCPUZZLE_OPERATOR_KEY") {
    if ([Environment]::GetEnvironmentVariable($v) -match '^\s*$') {
        Remove-Item "Env:$v" -ErrorAction SilentlyContinue
    }
}
if ($Official -and $env:BTCPUZZLE_OPERATOR_KEY) {
    throw "Official packages refuse BTCPUZZLE_OPERATOR_KEY. The checked-in operator.pub is mandatory."
}
if ($Official -and -not $env:BTCPUZZLE_BUILD_HASH) {
    throw "Official packages require BTCPUZZLE_BUILD_HASH from the protected CI secret."
}
if ($env:BTCPUZZLE_OPERATOR_KEY) {
    $env:BTCPUZZLE_OPERATOR_KEY = $env:BTCPUZZLE_OPERATOR_KEY.Trim().ToLower()
    if ($env:BTCPUZZLE_OPERATOR_KEY -notmatch '^[0-9a-f]{64}$') {
        throw "BTCPUZZLE_OPERATOR_KEY must be a 64-hex Ed25519 public key (a test key)."
    }
    Write-Warning "BTCPUZZLE_OPERATOR_KEY overrides operator.pub: these are NOT official packages."
} else {
    $operatorKey = (Get-Content crates/client/operator.pub -Raw).Trim().ToLowerInvariant()
    if ($operatorKey -notmatch '^[0-9a-f]{64}$') { throw "crates/client/operator.pub is not a 64-hex Ed25519 public key." }
    $keyBytes = [byte[]]::new(32)
    for ($i = 0; $i -lt 32; $i++) { $keyBytes[$i] = [Convert]::ToByte($operatorKey.Substring($i * 2, 2), 16) }
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try { $fingerprintHex = ([BitConverter]::ToString($sha256.ComputeHash($keyBytes)) -replace '-', '').Substring(0, 20) } finally { $sha256.Dispose() }
    $operatorFingerprint = (($fingerprintHex -split '(.{4})' | Where-Object Length) -join '-')
    if ($operatorFingerprint -ne '5B53-0434-B750-28C7-ABC4') { throw "operator.pub does not match the published fingerprint." }
    Write-Host "Operator key fingerprint: $operatorFingerprint (operator.pub)"
}

if (-not $env:BTCPUZZLE_BUILD_HASH) {
    Write-Warning "No BTCPUZZLE_BUILD_HASH: these packages say 'Unofficial build'. Official releases: scripts/official-release.ps1."
}

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
$dist = Join-Path $root "dist"
New-Item -ItemType Directory -Force $dist | Out-Null
if ($operatorFingerprint) { "Operator key fingerprint: $operatorFingerprint" | Set-Content -Encoding ascii (Join-Path $dist "BUILD-INFO.txt") }
$docs = @("README.md", "LICENSE", "pool.conf.example")

function Write-Sums([string]$dir) {
    Get-ChildItem $dir -File | Where-Object Name -ne "SHA256SUMS.txt" | ForEach-Object {
        "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name
    } | Set-Content -Encoding ascii (Join-Path $dir "SHA256SUMS.txt")
}

function Build-Windows {
    Write-Host "== Windows x64 release build"
    cargo build --release -p btcpuzzle
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    $name = "btcpuzzle-$version-windows-x64"
    $stage = Join-Path $dist $name
    Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $stage | Out-Null
    Copy-Item target/release/btcpuzzle.exe $stage
    Copy-Item $docs $stage
    Write-Sums $stage
    $zip = Join-Path $dist "$name.zip"
    Remove-Item -Force $zip -ErrorAction SilentlyContinue
    Compress-Archive -Path "$stage/*" -DestinationPath $zip
    Write-Host "-> $zip"
}

function Build-Linux {
    Write-Host "== Linux x64 release build (Docker)"
    docker build -t btcpuzzle-build-linux -f build/linux.Dockerfile build
    if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
    $envArgs = @()
    foreach ($v in "BTCPUZZLE_BUILD_HASH", "BTCPUZZLE_OPERATOR_KEY") {
        if ([Environment]::GetEnvironmentVariable($v)) { $envArgs += @("-e", $v) }
    }
    $name = "btcpuzzle-$version-linux-x64"
    # Build and package inside the container, so the archive keeps the
    # executable permissions. A separate target directory keeps Linux and
    # Windows artifacts apart; the named volume caches downloaded crates.
    $sourceDateEpoch = if ($env:SOURCE_DATE_EPOCH) { $env:SOURCE_DATE_EPOCH } else { git log -1 --format=%ct }
    if ($LASTEXITCODE -ne 0 -or $sourceDateEpoch -notmatch '^\d+$') { throw "Cannot determine SOURCE_DATE_EPOCH." }
    $script = @"
set -e
cargo build --release -p btcpuzzle
rm -rf /tmp/$name && mkdir -p /tmp/$name
cp target/linux/release/btcpuzzle $($docs -join ' ') /tmp/$name/
cd /tmp/$name && LC_ALL=C sha256sum LICENSE README.md btcpuzzle pool.conf.example > SHA256SUMS.txt && cd /tmp
tar --sort=name --mtime="@$sourceDateEpoch" --owner=0 --group=0 --numeric-owner -cf - $name | gzip -n > /src/dist/$name.tar.gz
"@
    docker run --rm @envArgs `
        -v "${root}:/src" -v btcpuzzle-cargo-registry:/root/.cargo/registry `
        -e CARGO_TARGET_DIR=/src/target/linux `
        -e SOURCE_DATE_EPOCH=$sourceDateEpoch `
        -e CARGO_INCREMENTAL=0 `
        -e "RUSTFLAGS=--remap-path-prefix=/src=." `
        btcpuzzle-build-linux sh -c ($script -replace "`r", "")
    if ($LASTEXITCODE -ne 0) { throw "linux build failed" }
    Write-Host "-> $(Join-Path $dist "$name.tar.gz")"
}

function Build-MacOS {
    Write-Host "== macOS arm64 release build"
    if (-not $IsMacOS) { throw "The macOS package must be built on a Mac." }
    $triple = "aarch64-apple-darwin"
    $arch = (uname -m).Trim()
    if ($arch -ne "arm64") { rustup target add $triple; if ($LASTEXITCODE -ne 0) { throw "rustup target add failed" } }
    $sourceDateEpoch = if ($env:SOURCE_DATE_EPOCH) { $env:SOURCE_DATE_EPOCH } else { git log -1 --format=%ct }
    if ($LASTEXITCODE -ne 0 -or $sourceDateEpoch -notmatch '^\d+$') { throw "Cannot determine SOURCE_DATE_EPOCH." }
    # No CUDA on macOS; the target is set explicitly so an Intel Mac builds for Apple silicon too.
    $env:BTCPUZZLE_NO_CUDA = "1"
    $env:MACOSX_DEPLOYMENT_TARGET = "11.0"
    $env:RUSTFLAGS = "--remap-path-prefix=$root=."
    try {
        cargo build --release -p btcpuzzle --target $triple
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    } finally {
        Remove-Item Env:BTCPUZZLE_NO_CUDA, Env:MACOSX_DEPLOYMENT_TARGET, Env:RUSTFLAGS -ErrorAction SilentlyContinue
    }
    $name = "btcpuzzle-$version-macos-arm64"
    $stage = Join-Path $dist $name
    Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force $stage | Out-Null
    Copy-Item "target/$triple/release/btcpuzzle" $stage
    Copy-Item $docs $stage
    chmod 755 (Join-Path $stage "btcpuzzle")
    Write-Sums $stage
    $tgz = Join-Path $dist "$name.tar.gz"
    Remove-Item -Force $tgz -ErrorAction SilentlyContinue
    # bsdtar: no extended attributes or AppleDouble files, fixed owner.
    $env:COPYFILE_DISABLE = "1"
    try {
        tar --no-xattrs --uid 0 --gid 0 --numeric-owner -czf $tgz -C $dist $name
        if ($LASTEXITCODE -ne 0) { throw "tar failed" }
    } finally {
        Remove-Item Env:COPYFILE_DISABLE -ErrorAction SilentlyContinue
    }
    Write-Host "-> $tgz"
}

if ($Target -in "windows", "all") { Build-Windows }
if ($Target -in "linux", "all") { Build-Linux }
if ($Target -eq "macos") { Build-MacOS }
