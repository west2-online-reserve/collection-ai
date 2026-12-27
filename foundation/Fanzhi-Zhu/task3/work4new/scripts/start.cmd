@echo off
REM Double-click this file on Windows to start Vibe Todo 2.0.
REM Everything stays inside this project folder.
cd /d "%~dp0.."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
if errorlevel 1 pause
