@echo off
rem Starts the EdgeDoc Review desktop application without a console window.
rem The virtual environment lives in the data folder (EDGEDOC_HOME, or %USERPROFILE%\EdgeDocReview).
setlocal
set "HOME_DIR=%USERPROFILE%\EdgeDocReview"
if defined EDGEDOC_HOME set "HOME_DIR=%EDGEDOC_HOME%"
if not exist "%HOME_DIR%\venv\Scripts\pythonw.exe" (
    echo No se encontro el entorno virtual en "%HOME_DIR%\venv". Siga los pasos de instalacion del README.
    pause
    exit /b 1
)
start "" /D "%~dp0" "%HOME_DIR%\venv\Scripts\pythonw.exe" "%~dp0run_app.py"
