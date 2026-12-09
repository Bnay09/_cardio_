# Capture raw ESP32-S3 serial output from COM6 to a log file (PowerShell).
# Usage:
#   .\capture_com6.ps1 -Port COM6 -Out logs\cnn2d_run1.csv
#   .\capture_com6.ps1 -Port COM6 -Out logs\mlp_run1.csv -TimeoutSec 600
param(
    [string]$Port = "COM6",
    [int]$Baud = 115200,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$TimeoutSec = 600
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Ports

$dir = Split-Path -Parent $Out
if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }

$serial = New-Object System.IO.Ports.SerialPort($Port, $Baud, [System.IO.Ports.Parity]::None, 8, [System.IO.Ports.StopBits]::One)
$serial.ReadTimeout = 1000
$serial.DtrEnable = $true
$serial.Open()
Write-Host "Opened $Port @ $Baud baud -> $Out"
Write-Host "Reset the ESP32-S3 (EN button) if BENCHMARK_START does not appear."

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$sb = New-Object System.Text.StringBuilder
$done = $false
try {
    while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
        try {
            $line = $serial.ReadLine()
            Write-Host $line
            [void]$sb.AppendLine($line)
            if ($line -match "BENCHMARK_DONE") { $done = $true; break }
        } catch [System.TimeoutException] {
            continue
        }
    }
} finally {
    $serial.Close()
}

$sb.ToString() | Out-File -FilePath $Out -Encoding utf8
Write-Host "Saved to $Out (done=$done)"
if (-not $done) { Write-Warning "BENCHMARK_DONE not seen before timeout. Check baud/port and re-run."; exit 1 }
