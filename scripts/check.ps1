param(
    [switch]$BuildLinux,
    [switch]$CheckFatbin
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Checked([string]$Name, [scriptblock]$Command) {
    Write-Host "== $Name"
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE." }
}

Invoke-Checked "cargo fmt" { cargo fmt --all -- --check }
Invoke-Checked "cargo clippy" { cargo clippy --workspace --all-targets }
Invoke-Checked "cargo test" { cargo test --workspace }

if ($BuildLinux) {
    & "$PSScriptRoot/package.ps1" -Target linux
    if ($LASTEXITCODE -ne 0) { throw "Linux package build failed." }
}

if ($CheckFatbin) {
    $binary = Get-ChildItem "$root/dist/btcpuzzle-*-linux-x64.tar.gz" | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if (-not $binary) { throw "No Linux package exists; use -BuildLinux with -CheckFatbin." }
    & "$PSScriptRoot/verify-fatbin.ps1" -Archive $binary.FullName
}
