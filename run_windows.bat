@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "CONDA_ENV=tool_wear_monitor"
if not defined TOOL_WEAR_PORT set "TOOL_WEAR_PORT=7860"
if not defined TOOL_WEAR_OPEN_BROWSER set "TOOL_WEAR_OPEN_BROWSER=1"
set "APP_URL=http://127.0.0.1:%TOOL_WEAR_PORT%"

set "PYTHON_EXE="
if exist "D:\Anaconda3\envs\%CONDA_ENV%\python.exe" set "PYTHON_EXE=D:\Anaconda3\envs\%CONDA_ENV%\python.exe"
if not defined PYTHON_EXE if exist "%USERPROFILE%\anaconda3\envs\%CONDA_ENV%\python.exe" set "PYTHON_EXE=%USERPROFILE%\anaconda3\envs\%CONDA_ENV%\python.exe"
if not defined PYTHON_EXE if exist "%USERPROFILE%\miniconda3\envs\%CONDA_ENV%\python.exe" set "PYTHON_EXE=%USERPROFILE%\miniconda3\envs\%CONDA_ENV%\python.exe"

echo ============================================================
echo   Tool Wear AI Monitor - Windows Launcher
echo ============================================================

if not defined PYTHON_EXE (
  echo [ERROR] Python was not found in Conda environment "%CONDA_ENV%".
  echo Expected: D:\Anaconda3\envs\%CONDA_ENV%\python.exe
  goto :failed
)

echo Python: %PYTHON_EXE%
"%PYTHON_EXE%" --version
if errorlevel 1 goto :failed

echo [1/3] Checking project dependencies...
"%PYTHON_EXE%" -c "import gradio, numpy, pandas, scipy, sklearn, plotly" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Missing dependencies. Installing requirements.txt...
  "%PYTHON_EXE%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Check the network and requirements.txt.
    goto :failed
  )
)

echo [2/3] Checking data and model artifacts...
if not exist "data\demo_multisensor.csv" (
  "%PYTHON_EXE%" scripts\generate_demo_data.py
  if errorlevel 1 goto :pipeline_failed
)

if not exist "models\phm2010_wear_regressor.joblib" (
  echo [INFO] Model not found. Running first-time training...
  "%PYTHON_EXE%" scripts\train_phm2010.py
  if errorlevel 1 goto :pipeline_failed
)

if /i "%~1"=="--check" (
  echo [3/3] Preflight passed: environment, dependencies, data, and model are ready.
  exit /b 0
)

"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "$client = New-Object Net.Sockets.TcpClient; try { $client.Connect('127.0.0.1', %TOOL_WEAR_PORT%); exit 0 } catch { exit 1 } finally { $client.Dispose() }"
if not errorlevel 1 (
  echo [INFO] The system is already running. Opening the browser...
  if "%TOOL_WEAR_OPEN_BROWSER%"=="1" start "" "%APP_URL%"
  exit /b 0
)

echo [3/3] Starting the system...
echo Browser URL: %APP_URL%
echo Keep this window open. Press Ctrl+C to stop the service.
"%PYTHON_EXE%" -u app.py
if errorlevel 1 goto :pipeline_failed
exit /b 0

:pipeline_failed
echo.
echo [ERROR] The project failed to run. Keep the error output above for diagnosis.
goto :failed

:failed
echo.
pause
exit /b 1
