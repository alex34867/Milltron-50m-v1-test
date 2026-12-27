@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_OFFLINE=1"
title Milltron 50M
echo.
echo Milltron-50M-1.1-test - Windows portable
echo Starting the chatbot...
echo.
"%~dp0python\python.exe" -m chatlm.chat --checkpoint "%~dp0checkpoints\milltron-50m-v1-test.best.pt"
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if not "%MILLTRON_NO_PAUSE%"=="1" pause
exit /b %RC%
