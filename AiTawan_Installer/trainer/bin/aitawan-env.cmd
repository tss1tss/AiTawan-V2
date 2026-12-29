@echo off
rem Opened by the "AiTawan Trainer Command Prompt" shortcut: puts the AiTawan commands on PATH.
call "%~dp0_aitawan-vars.cmd" || exit /b %errorlevel%
set "PATH=%~dp0;%PATH%"
chcp 65001 >nul
echo AiTawan Trainer command prompt
echo   aitawan-dataset --help      dataset tools (import, validate, split, export)
echo   aitawan-train selftest      check training / checkpoint / resume on this GPU
echo   aitawan-doctor              check GPU, driver, runtime and model packs
echo   aitawan-setup models list   installed offline models
echo.
