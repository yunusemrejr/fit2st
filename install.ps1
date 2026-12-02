# Installs fit2st for the current user. Windows.
#   irm https://raw.githubusercontent.com/yunusemrejr/fit2st/main/install.ps1 | iex
$ErrorActionPreference = 'Stop'

$tool = 'fit2st'
$base = "https://github.com/yunusemrejr/$tool/releases/latest/download"
$arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'x64' }
$asset = "$tool-windows-$arch.exe"
$dir = Join-Path $env:LOCALAPPDATA "Programs\$tool"
$exe = Join-Path $dir "$tool.exe"
$tmp = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())

New-Item -ItemType Directory -Force -Path $dir, $tmp | Out-Null
try {
    Write-Host "Downloading $asset"
    Invoke-WebRequest -UseBasicParsing "$base/$asset" -OutFile (Join-Path $tmp $asset)
    Invoke-WebRequest -UseBasicParsing "$base/SHA256SUMS" -OutFile (Join-Path $tmp 'SHA256SUMS')

    $line = Get-Content (Join-Path $tmp 'SHA256SUMS') | Where-Object { ($_ -split '\s+')[1] -in @($asset, "*$asset") }
    if (-not $line) { throw "no checksum listed for $asset" }
    $want = ($line -split '\s+')[0].ToLower()
    $got = (Get-FileHash -Algorithm SHA256 (Join-Path $tmp $asset)).Hash.ToLower()
    if ($want -ne $got) { throw "checksum mismatch for $asset (expected $want, got $got)" }

    Copy-Item (Join-Path $tmp $asset) $exe -Force
} finally {
    Remove-Item -Recurse -Force $tmp
}

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($userPath -split ';') -notcontains $dir) {
    [Environment]::SetEnvironmentVariable('Path', (@($userPath, $dir) -ne '' -join ';'), 'User')
    Write-Host "Added $dir to your PATH (open a new terminal to use it)."
}
Write-Host "Installed $exe"
Write-Host "Try it: $tool demo"
