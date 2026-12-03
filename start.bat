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
powershell -NoProfile -Command "$root = '%~dp0'.TrimEnd('\').ToLowerInvariant(); Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { $c = [string]$_.CommandLine; $cl = $c.ToLowerInvariant(); ($cl.Contains($root) -or $cl.Contains('brain.main:app')) -and ($cl -match 'brain\.main:app|windows_probe\.py|voice_ptt\.py|dsh_pet_bridge\.py|voice_discord[/\\]bot\.py') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
timeout /t 1 /nobreak >nul
echo [Yui] Starting Yui Core WebUI at http://127.0.0.1:%YUI_BIND_PORT% ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:%YUI_BIND_PORT%"
.\.venv\Scripts\python.exe -m uvicorn brain.main:app --host %YUI_BIND_HOST% --port %YUI_BIND_PORT%
pause
