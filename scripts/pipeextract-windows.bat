@echo off
cd /d "%~dp0\.."
if not exist .venv\Scripts\python.exe (
  py -3.11 -m venv .venv
  if errorlevel 1 (
    echo 需要已安装的 Python 3.11。不要用系统 Python 3.9，也不要为此新装运行时。
    exit /b 1
  )
  .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python -m pipeextract
