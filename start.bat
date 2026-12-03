@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [Yui] Creating venv...
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
)
set "YUI_BIND_HOST="
set "YUI_BIND_PORT="
for /f "tokens=1,2" %%A in ('.\.venv\Scripts\python.exe -c "from brain.webui_store import get_sync_config; sync = get_sync_config(); sync['host'] = '0.0.0.0' if sync['enabled'] else '127.0.0.1'; print(sync['host'], sync['port'])"') do (
    set "YUI_BIND_HOST=%%A"
    set "YUI_BIND_PORT=%%B"
)
if not defined YUI_BIND_PORT (
    echo [Yui] Could not read the sync settings.
    pause
    exit /b 1
)
echo [Yui] Cleaning up stale background processes...
.\.venv\Scripts\python.exe -m brain.process_manager --cleanup-all
timeout /t 1 /nobreak >nul
echo [Yui] Starting Yui Core WebUI at http://127.0.0.1:%YUI_BIND_PORT% ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:%YUI_BIND_PORT%"
.\.venv\Scripts\python.exe -m uvicorn brain.main:app --host %YUI_BIND_HOST% --port %YUI_BIND_PORT% --timeout-graceful-shutdown 3
pause
