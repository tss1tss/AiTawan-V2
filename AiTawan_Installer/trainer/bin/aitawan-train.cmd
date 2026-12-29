@echo off
setlocal
call "%~dp0_aitawan-vars.cmd" || exit /b %errorlevel%
rem -m aitawan_trainer: its __main__ guard is required by DataLoader worker processes (spawn)
"%AITAWAN_PY%" -X pycache_prefix="%AITAWAN_PYCACHE%" -m aitawan_trainer %*
exit /b %errorlevel%
