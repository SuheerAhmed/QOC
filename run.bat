@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo Python was not found. Install Python or create the project's .venv first.
        pause
        exit /b 1
    )
    set "PYTHON=python"
)

if not exist "frontend\dist\index.html" (
    echo The frontend build is missing.
    echo Build it first with: cd frontend ^&^& npm.cmd run build
    pause
    exit /b 1
)

if not exist "logs" mkdir "logs"

REM Date for log name without PowerShell/Python helpers
set "LOGDATE="
for /f "tokens=2 delims==" %%I in ('wmic os get localdatetime /value 2^>nul') do set "DT=%%I"
if defined DT set "LOGDATE=%DT:~0,4%-%DT:~4,2%-%DT:~6,2%"
if not defined LOGDATE set "LOGDATE=session"
set "LOGFILE=%~dp0logs\qoc-%LOGDATE%.txt"

echo Starting QOC. Open http://127.0.0.1:8000 in your browser.
echo Press Ctrl+C to stop the server.
echo Logging to: %LOGFILE%
echo.
echo Note: server output goes to the log file (open it in Notepad to watch live).
echo.

>>"%LOGFILE%" echo.
>>"%LOGFILE%" echo ========== QOC start %DATE% %TIME% ==========
>>"%LOGFILE%" echo Host http://127.0.0.1:8000
>>"%LOGFILE%" echo Python %PYTHON%
>>"%LOGFILE%" echo =====================================

"%PYTHON%" -u -m uvicorn api.main:app --host 127.0.0.1 --port 8000 >>"%LOGFILE%" 2>&1
set "ERR=%ERRORLEVEL%"

>>"%LOGFILE%" echo ========== QOC stop  %DATE% %TIME% exit %ERR% ==========

if not "%ERR%"=="0" if not "%ERR%"=="1" (
    echo QOC stopped with an error. See the log file.
)
pause
exit /b %ERR%
