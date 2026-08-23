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

echo [1/4] Checking project dependencies...
"%PYTHON_EXE%" -c "import gradio, numpy, pandas, scipy, sklearn, plotly, joblib" >nul 2>nul
if errorlevel 1 (
  echo [INFO] Missing dependencies. Installing requirements.txt...
  "%PYTHON_EXE%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Check the network and requirements.txt.
    goto :failed
  )
)

echo [2/4] Checking data and model artifacts...
if not exist "data\demo_multisensor.csv" (
  echo [INFO] Demo data not found. Regenerating...
  "%PYTHON_EXE%" scripts\generate_demo_data.py
  if errorlevel 1 goto :pipeline_failed
)

if not exist "models\phm2010_wear_regressor.joblib" (
  echo [INFO] Model not found. Running first-time training...
  "%PYTHON_EXE%" scripts\train_phm2010.py
  if errorlevel 1 goto :pipeline_failed
)

if /i "%~1"=="--test" (
  echo [3/4] Running the full test suite...
  "%PYTHON_EXE%" -m unittest discover -s tests -v
  if errorlevel 1 (
    echo [ERROR] Some tests failed. Fix them before starting the system.
    goto :failed
  )
  echo [4/4] All tests passed.
  exit /b 0
)

if /i "%~1"=="--check" (
  echo [3/4] Preflight passed: environment, dependencies, data, and model are ready.
  exit /b 0
)

"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -Command "$client = New-Object Net.Sockets.TcpClient; try { $client.Connect('127.0.0.1', %TOOL_WEAR_PORT%); exit 0 } catch { exit 1 } finally { $client.Dispose() }"
if not errorlevel 1 (
  echo [INFO] The system is already running. Opening the browser...
  if "%TOOL_WEAR_OPEN_BROWSER%"=="1" start "" "%APP_URL%"
  exit /b 0
)

echo [3/4] Starting the system...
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
