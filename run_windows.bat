@echo off
chcp 65001 >nul
cd /d %~dp0
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo [ERROR] Dependency installation failed. Please check Python/pip and retry.
  pause
  exit /b 1
)
python scripts\generate_demo_data.py
if errorlevel 1 exit /b 1
python scripts\train_phm2010.py
if errorlevel 1 (
  echo.
  echo [ERROR] Training failed. If the traceback mentions NumPy ABI or _ARRAY_API,
  echo         rerun this script after allowing pip to install requirements.txt.
  pause
  exit /b 1
)
python app.py
pause
