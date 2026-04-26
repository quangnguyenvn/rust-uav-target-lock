param(
    [string]$Video,
    [int]$Webcam = -1,
    [switch]$MockDetector,
    [switch]$AutoSelect,
    [switch]$Release
)

$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$WorkspaceRoot = Split-Path -Parent $ProjectRoot

if (-not $env:VCPKG_ROOT) {
    $env:VCPKG_ROOT = "D:\Drogon\vcpkg"
}
$env:VCPKGRS_DYNAMIC = "1"
$env:VCPKGRS_TRIPLET = "x64-windows"

$OpenCvDir = Join-Path $ProjectRoot "vcpkg_installed\x64-windows\share\opencv4"
if (Test-Path $OpenCvDir) {
    $env:OpenCV_DIR = $OpenCvDir
}

$LlvmRoot = if ($env:LLVM_ROOT) {
    $env:LLVM_ROOT
} else {
    Join-Path $WorkspaceRoot "tools\LLVM-22.1.3"
}
$LlvmBin = Join-Path $LlvmRoot "bin"
$ClangExe = Join-Path $LlvmBin "clang.exe"
if (Test-Path $ClangExe) {
    $env:CLANG_PATH = $ClangExe
    $env:LIBCLANG_PATH = $LlvmBin
    $env:PATH = "$LlvmBin;$env:PATH"
}

$OpenCvBin = Join-Path $ProjectRoot "vcpkg_installed\x64-windows\bin"
if (Test-Path $OpenCvBin) {
    $env:PATH = "$OpenCvBin;$env:PATH"
}

$CargoArgs = @("run", "--bin", "rust-uav-target-lock")
if ($Release) {
    $CargoArgs += "--release"
}

$AppArgs = @("--config", "configs/config.toml")
if ($Video) {
    $AppArgs += @("--video", $Video)
} elseif ($Webcam -ge 0) {
    $AppArgs += @("--webcam", "$Webcam")
}
if ($MockDetector) {
    $AppArgs += "--mock-detector"
}
if ($AutoSelect) {
    $AppArgs += "--auto-select"
}

Push-Location $ProjectRoot
try {
    cargo @CargoArgs -- @AppArgs
} finally {
    Pop-Location
}
