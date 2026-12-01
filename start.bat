@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [Yui] Creating venv...
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo [Yui] Starting Yui Core WebUI at http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m uvicorn brain.main:app --host 127.0.0.1 --port 8000
pause
