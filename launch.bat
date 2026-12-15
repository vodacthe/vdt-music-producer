@echo off
setlocal
cd /d "%~dp0"

set "NO_PAUSE=0"
echo %* | findstr /i /r "\-\-headless \-\-no-browser \-\-mcp \-\-cli \-\-check" >nul 2>nul
if %errorlevel%==0 set "NO_PAUSE=1"

set "SIBLING_PY=%~dp0..\music-studio-mcp\.python\cpython-3.12-windows-x86_64-none\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0launcher.py" %*
    goto :done
)
if exist "%SIBLING_PY%" (
    "%SIBLING_PY%" "%~dp0launcher.py" %*
    goto :done
)
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 "%~dp0launcher.py" %*
    goto :done
)
where python >nul 2>nul
if %errorlevel%==0 (
    python "%~dp0launcher.py" %*
    goto :done
)
echo [ERROR] Python 3.12+ not found. Please install Python 3.12 first.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:done
set "RC=%errorlevel%"
if %RC% neq 0 (
    echo [ERROR] Launcher exited with code %RC%.
    if "%NO_PAUSE%"=="0" pause
)
exit /b %RC%
