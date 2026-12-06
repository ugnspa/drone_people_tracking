@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Klaida. Nerastas .venv\Scripts\python.exe.
    echo Projektui reikia Python virtualios aplinkos .venv.
    popd
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -X utf8 "web_app.py" %*
set "server_exit=%errorlevel%"
popd
if not "%server_exit%"=="0" pause
exit /b %server_exit%
