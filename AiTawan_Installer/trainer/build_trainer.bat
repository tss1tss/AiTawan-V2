@echo off
rem ===========================================================================
rem  AiTawan Trainer - build the installation media (see docs\distribution.md)
rem
rem  This folder holds only the build / installer files. The source code is read from
rem  ..\..\AiTawan_Trainer (set AITAWAN_TRAINER_SRC=<folder with pyproject.toml> to change it).
rem
rem    build_trainer.bat                      internal test media (NOT for customers)
rem    build_trainer.bat release <REF>        customer media; REF = reference of the legal approval
rem                                           for redistributing the NVIDIA CUDA/cuDNN files
rem  Extra options are passed through, e.g. --rebuild-runtime --fetch-vcredist --7z "C:\...\7z.exe"
rem ===========================================================================
setlocal
cd /d "%~dp0"
where python >nul 2>nul || (echo [ERROR] python not found in PATH & exit /b 1)
if /i "%~1"=="release" (
    if "%~2"=="" (echo [ERROR] usage: build_trainer.bat release ^<approval-reference^> & exit /b 1)
    python build_trainer.py --release --nvidia-approval "%~2" %3 %4 %5 %6 %7 %8
) else (
    python build_trainer.py %*
)
exit /b %errorlevel%
