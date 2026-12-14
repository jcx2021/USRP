@echo off
setlocal
cd /d "%~dp0" || goto :failed
if /i "%CONDA_DEFAULT_ENV%"=="n310-uhd315" goto :run
if defined N310_ACTIVATE (
    call "%N310_ACTIVATE%" n310-uhd315
) else (
    call conda activate n310-uhd315
)
if errorlevel 1 goto :failed

:run
python "usrp_detector\drone_rf_station_app.py"
if errorlevel 1 goto :failed
exit /b 0

:failed
echo Check the n310-uhd315 environment and N310_ACTIVATE. See docs\windows.md.
pause
exit /b 1
