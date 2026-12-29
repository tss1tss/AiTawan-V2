@echo off
setlocal
call "%~dp0_aitawan-vars.cmd" || exit /b %errorlevel%
"%AITAWAN_PY%" -X pycache_prefix="%AITAWAN_PYCACHE%" -m aitawan_dataset %*
exit /b %errorlevel%
