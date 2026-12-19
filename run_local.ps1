# run_local.ps1 - start the chat server (with the model) and the monitor dashboard.
#
#   powershell -ExecutionPolicy Bypass -File run_local.ps1
#
# The chat needs PyTorch, so it prefers the Python 3.11 install that has it;
# the monitor needs only psutil/pynvml and runs on the default Python.
# Ctrl+C stops both.

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$chatPython = "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
if (-not (Test-Path $chatPython)) { $chatPython = "python" }
$monitorPython = "python"

$chatPort = 8766
$monitorPort = 8765

$chat = Start-Process -FilePath $chatPython -ArgumentList @("webchat.py", "--port", "$chatPort") -PassThru -NoNewWindow
$monitor = Start-Process -FilePath $monitorPython -ArgumentList @("monitor_web.py", "--port", "$monitorPort") -PassThru -NoNewWindow

Write-Host ""
Write-Host "chat:    http://localhost:$chatPort" -ForegroundColor Cyan
Write-Host "monitor: http://localhost:$monitorPort" -ForegroundColor Cyan
Write-Host "Ctrl+C stops both."

try {
    Wait-Process -Id $chat.Id, $monitor.Id
} finally {
    Stop-Process -Id $chat.Id, $monitor.Id -Force -ErrorAction SilentlyContinue
}
