@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" smoke_test.py
if errorlevel 1 (
  echo Verification failed.
  pause
  exit /b 1
)
echo Backend verification passed.
pause
