param(
    [Parameter(Mandatory=$true)][string]$Archive,
    [string]$Cuobjdump = "cuobjdump"
)

$ErrorActionPreference = "Stop"
$archivePath = (Resolve-Path $Archive).Path
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("btcpuzzle-fatbin-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory $work | Out-Null
try {
    tar -xzf $archivePath -C $work
    if ($LASTEXITCODE -ne 0) { throw "Cannot extract $archivePath." }
    $binary = Get-ChildItem $work -Recurse -File -Filter btcpuzzle | Select-Object -First 1
    if (-not $binary) { throw "The archive does not contain btcpuzzle." }

    $bytes = [IO.File]::ReadAllBytes($binary.FullName)
    $magic = [byte[]](0x50, 0xED, 0x55, 0xBA)
    $offset = -1
    for ($i = 0; $i -le $bytes.Length - $magic.Length; $i++) {
        if ($bytes[$i] -eq $magic[0] -and $bytes[$i+1] -eq $magic[1] -and $bytes[$i+2] -eq $magic[2] -and $bytes[$i+3] -eq $magic[3]) { $offset = $i; break }
    }
    if ($offset -lt 0) { throw "CUDA fatbin magic 50 ED 55 BA was not found." }
    $headerSize = [BitConverter]::ToUInt16($bytes, $offset + 6)
    $payloadSize = [BitConverter]::ToUInt64($bytes, $offset + 8)
    $fatbinSize = [uint64]$headerSize + $payloadSize
    if ($fatbinSize -lt 16 -or $offset + $fatbinSize -gt $bytes.LongLength) { throw "The CUDA fatbin header has an invalid length." }
    $fatbin = Join-Path $work "kernels.fatbin"
    $fatbinBytes = New-Object byte[] $fatbinSize
    [Array]::Copy($bytes, [long]$offset, $fatbinBytes, 0, [long]$fatbinSize)
    [IO.File]::WriteAllBytes($fatbin, $fatbinBytes)
    $elfListing = & $Cuobjdump --list-elf $fatbin 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { throw "cuobjdump could not inspect cubins: $elfListing" }
    $ptxListing = & $Cuobjdump --list-ptx $fatbin 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) { throw "cuobjdump could not inspect PTX: $ptxListing" }
    $listing = $elfListing + $ptxListing

    $required = @("sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120")
    $missing = @($required | Where-Object { $listing -notmatch [regex]::Escape($_) })
    if ($missing.Count) { throw "CUDA fatbin is missing: $($missing -join ', ').`n$listing" }
    if ($ptxListing -notmatch 'sm_120\.ptx') { throw "CUDA fatbin is missing compute_120 PTX.`n$ptxListing" }
    Write-Host "CUDA fatbin contains $($required -join ', ') cubins and compute_120 PTX."
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
