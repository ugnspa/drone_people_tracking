@echo off
setlocal
pushd "%~dp0" || exit /b 1

rem Use the project's virtual environment if it exists, otherwise the Python on PATH.
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Klaida. Nerastas nei .venv\Scripts\python.exe, nei Python PATH kintamajame.
        echo Sukurkite .venv arba idiekite Python.
        popd
        pause
        exit /b 1
    )
    set "PY=python"
    echo .venv nerasta - naudojamas sistemos Python.
)

"%PY%" -X utf8 "web_app.py" %*
set "server_exit=%errorlevel%"
popd
if not "%server_exit%"=="0" pause
exit /b %server_exit%