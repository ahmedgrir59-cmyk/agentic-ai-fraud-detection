@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run dashboard/streamlit_app.py --server.address 127.0.0.1
if errorlevel 1 pause
