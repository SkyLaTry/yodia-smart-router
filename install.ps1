#Requires -Version 5.1
<#
.SYNOPSIS
  Install Yodia Smart Router for Windows (standalone CMD — no Yodia desktop).

.DESCRIPTION
  Layout:
    %LOCALAPPDATA%\yodia-smart-router\app   source + dist
    %LOCALAPPDATA%\yodia-smart-router\bin   ysr.cmd + yodia-smart-router.cmd on PATH

  Router data home stays %USERPROFILE%\.yodia-smart-router (models, router.env).

.PARAMETER SourcePath
  Checkout to stage (default: this script's directory).

.PARAMETER SkipClone
  Use SourcePath in place; only write PATH shims + optional build.

.PARAMETER Harness
  Optional harness sync after build (evo|pi|prime|hermes|openclaw|opencode|claude).
#>
param(
  [string]$SourcePath = "",
  [string]$Repo = "SkyLaTry/yodia-smart-router",
  [string]$InstallRoot = "",
  [switch]$SkipClone,
  [switch]$SkipBuild,
  [string]$Harness = ""
)

$ErrorActionPreference = "Stop"

function Add-UserPathEntry([string]$Dir) {
  if (-not (Test-Path -LiteralPath $Dir)) {
    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
  }
  $resolved = (Resolve-Path -LiteralPath $Dir).Path
  $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if (-not $userPath) { $userPath = "" }
  $parts = @($userPath -split ";" | Where-Object { $_ -and $_.Trim() })
  $hit = $parts | Where-Object { $_.TrimEnd("\") -ieq $resolved.TrimEnd("\") }
  if (-not $hit) {
    $newPath = if ($userPath.Trim()) { "$userPath;$resolved" } else { $resolved }
    [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
    Write-Host "Added to User PATH: $resolved"
  }
  if (-not (($env:Path -split ";") | Where-Object { $_.TrimEnd("\") -ieq $resolved.TrimEnd("\") })) {
    $env:Path = "$resolved;$env:Path"
  }
}

function Write-CmdShim([string]$ShimPath, [string]$CliJs) {
  $cli = $CliJs -replace "/", "\"
  $body = @"
@echo off
node "$cli" %*
"@
  Set-Content -LiteralPath $ShimPath -Value $body -Encoding ASCII
}

$localApp = $env:LOCALAPPDATA
if (-not $localApp) {
  $localApp = Join-Path $env:USERPROFILE "AppData\Local"
}
if (-not $InstallRoot) {
  $InstallRoot = Join-Path $localApp "yodia-smart-router\app"
}
$BinDir = Join-Path $localApp "yodia-smart-router\bin"

if (-not $SourcePath) {
  $SourcePath = $PSScriptRoot
}

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
  throw "Node.js >= 20 required on PATH."
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
  throw "npm not found on PATH."
}

$dest = $InstallRoot
if ($SkipClone) {
  $dest = (Resolve-Path -LiteralPath $SourcePath).Path
  Write-Host "Using in-place checkout: $dest"
} else {
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  $srcPkg = Join-Path $SourcePath "package.json"
  if ((Test-Path $srcPkg) -and ((Resolve-Path $SourcePath).Path -ine (Resolve-Path $dest -ErrorAction SilentlyContinue).Path)) {
    Write-Host "Staging $SourcePath -> $dest"
    robocopy $SourcePath $dest /MIR /XD node_modules .git engine\build /NFL /NDL /NJH /NJS /nc /ns /np | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit $LASTEXITCODE" }
  } elseif (-not (Test-Path (Join-Path $dest "package.json"))) {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
      throw "git required to clone $Repo (or pass -SourcePath)."
    }
    Write-Host "Cloning https://github.com/$Repo.git -> $dest"
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    git clone --depth 1 "https://github.com/$Repo.git" $dest
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
  }
}

Push-Location $dest
try {
  if (-not $SkipBuild) {
    Write-Host "npm ci / npm install + build ..."
    if (Test-Path "package-lock.json") {
      npm ci
    } else {
      npm install
    }
    if ($LASTEXITCODE -ne 0) { throw "npm install failed" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed" }
  }
  $cli = Join-Path $dest "dist\router\src\cli.js"
  if (-not (Test-Path $cli)) {
    throw "Missing $cli — build the router first."
  }
  if ($Harness) {
    Write-Host "Harness sync: $Harness"
    node $cli harness sync $Harness
  }
} finally {
  Pop-Location
}

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$cliJs = Join-Path $dest "dist\router\src\cli.js"
Write-CmdShim (Join-Path $BinDir "yodia-smart-router.cmd") $cliJs
Write-CmdShim (Join-Path $BinDir "ysr.cmd") $cliJs
Add-UserPathEntry $BinDir

Write-Host ""
Write-Host "Yodia Smart Router installed."
Write-Host "  Tree:  $dest"
Write-Host "  Shims: $BinDir\ysr.cmd (+ yodia-smart-router.cmd)"
Write-Host "  Home:  $env:USERPROFILE\.yodia-smart-router"
Write-Host ""
Write-Host "Open a new terminal, then:"
Write-Host "  ysr engine update      # engine binary from the release CDN (CUDA > Vulkan > CPU, by GPU)"
Write-Host "  ysr serve              # http://127.0.0.1:18765/v1"
Write-Host "  ysr models pull-smoke  # optional smoke model"
Write-Host ""
Write-Host "EVO detects a running router automatically — no EVO-side setup needed."
Write-Host "Advanced: YSR_LLAMA_SERVER points at your own llama-server binary."
