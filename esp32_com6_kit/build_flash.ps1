# Build + flash ESP32-S3 firmware to COM6 via PlatformIO.
# Prerequisites (install once, with user approval):
#   pip install platformio pyserial
#   pio pkg install --global --platform espressif32 --framework arduino
#
# Usage:
#   .\build_flash.ps1 -Model cnn2d   # best model first (2D-CNN STFT)
#   .\build_flash.ps1 -Model mlp
param(
    [ValidateSet("cnn2d", "mlp")][string]$Model = "cnn2d",
    [string]$Port = "COM6"
)

$ErrorActionPreference = "Stop"
$kit = Split-Path -Parent $MyInvocation.MyCommand.Path
if ($Model -eq "cnn2d") { $proj = Join-Path $kit "firmware\cnn2d_esp32s3" }
else { $proj = Join-Path $kit "firmware\mlp_esp32s3" }

Write-Host "Project: $proj"
Write-Host "Port:    $Port (must match platformio.ini upload_port/monitor_port)"
Push-Location $proj
try {
    pio run -t upload --upload-port $Port
    Write-Host "Flash OK. Now capture:"
    Write-Host "  python ..\..\capture_com6.py --port $Port --out ..\..\logs\${Model}_run1.csv"
    Write-Host "or: .\..\..\capture_com6.ps1 -Port $Port -Out ..\..\logs\${Model}_run1.csv"
} finally {
    Pop-Location
}
