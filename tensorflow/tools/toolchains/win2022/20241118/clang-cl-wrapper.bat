@echo off
set "PYTHON_EXE="

for /d %%i in (C:\Python*) do (
    if exist "%%~i\python.exe" (
        set "PYTHON_EXE=%%~i\python.exe"
    )
)

if "%PYTHON_EXE%"=="" (
    for /d %%i in ("C:\Program Files\Python*") do (
        if exist "%%~i\python.exe" (
            set "PYTHON_EXE=%%~i\python.exe"
        )
    )
)

if "%PYTHON_EXE%"=="" set "PYTHON_EXE=python.exe"

"%PYTHON_EXE%" %~dp0clang-cl-wrapper.py %*
