@echo off
setlocal
title AiTawan Trainer - Doctor
call "%~dp0_aitawan-vars.cmd" || (pause & exit /b 1)
"%AITAWAN_PY%" -X pycache_prefix="%AITAWAN_PYCACHE%" -m aitawan_setup doctor %*
set "RC=%errorlevel%"
echo.
pause
exit /b %RC%
