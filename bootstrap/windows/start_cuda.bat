@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_windows.ps1" -Variant cuda
if errorlevel 1 pause
