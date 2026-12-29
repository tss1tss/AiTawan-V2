@echo off
rem ===========================================================================
rem  AiTawan Platform - build pipeline (run from a Developer PowerShell / cmd)
rem
rem  This folder holds only the build / installer files. The source code is read from
rem  ..\..\AiTawan_Platform, else ..\..\platform (archive) or ..\..\AiTawan\V1.0.0.1 (old dev layout);
rem  set AITAWAN_PLATFORM_SRC=<folder with run_app.py> to use another folder.
rem  Inno Setup 6 (release): found automatically, or set ISCC=<full path of ISCC.exe>
rem
rem    build.bat            dev build   : PyInstaller + smoke test
rem    build.bat release    release     : Nuitka + smoke test + sign + installer + SHA256
rem
rem  Requirements on the build PC: see docs\RELEASE.md (in this folder)
rem  Optional code signing (release): set these environment variables first
rem    AITAWAN_SIGN_CERT      path to .pfx certificate
rem    AITAWAN_SIGN_PASSWORD  its password
rem    AITAWAN_TIMESTAMP_URL  (default http://timestamp.digicert.com)
rem ===========================================================================
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=dev"
if /i "%MODE%"=="release" (set "TOOL=nuitka") else (set "TOOL=pyinstaller")

where python >nul 2>nul || (echo [ERROR] python not found in PATH & exit /b 1)
if not defined AITAWAN_PLATFORM_SRC if exist "%~dp0..\..\AiTawan_Platform\run_app.py" set "AITAWAN_PLATFORM_SRC=%~dp0..\..\AiTawan_Platform"
if not defined AITAWAN_PLATFORM_SRC if exist "%~dp0..\..\platform\run_app.py" set "AITAWAN_PLATFORM_SRC=%~dp0..\..\platform"
if not defined AITAWAN_PLATFORM_SRC set "AITAWAN_PLATFORM_SRC=%~dp0..\..\AiTawan\V1.0.0.1"
for %%i in ("%AITAWAN_PLATFORM_SRC%") do set "SRC=%%~fi"
if not exist "%SRC%\run_app.py" (echo [ERROR] Source code not found: "%SRC%" - set AITAWAN_PLATFORM_SRC & exit /b 1)
for /f "delims=" %%v in ('python build_exe.py --print-version') do set "VERSION=%%v"
for /f "delims=" %%v in ('python build_exe.py --print-file-version') do set "FILEVERSION=%%v"
echo.
echo ===== AiTawan Platform %VERSION%  (%MODE% build, %TOOL%) =====
echo Source: %SRC%

rem ---- 0. Release prerequisites (checked before the long build) ---------------
rem  ProgramFiles(x86) is read here, outside the block: inside a ( ) block its closing parenthesis
rem  would end the block.
set "PF86=%ProgramFiles(x86)%"
if /i "%MODE%"=="release" (
    rem  ISCC = full path of ISCC.exe if Inno Setup 6 is installed somewhere else
    if defined ISCC if not exist "!ISCC!" (echo [ERROR] ISCC is set but the file does not exist: "!ISCC!" & exit /b 1)
    if not defined ISCC if exist "!PF86!\Inno Setup 6\ISCC.exe" set "ISCC=!PF86!\Inno Setup 6\ISCC.exe"
    if not defined ISCC if exist "!ProgramFiles!\Inno Setup 6\ISCC.exe" set "ISCC=!ProgramFiles!\Inno Setup 6\ISCC.exe"
    if not defined ISCC if exist "!LOCALAPPDATA!\Programs\Inno Setup 6\ISCC.exe" set "ISCC=!LOCALAPPDATA!\Programs\Inno Setup 6\ISCC.exe"
    if not defined ISCC for /f "delims=" %%i in ('where iscc 2^>nul') do set "ISCC=%%i"
    if not defined ISCC (
        echo [ERROR] Inno Setup 6 ISCC.exe not found. Looked in:
        echo           !PF86!\Inno Setup 6
        echo           !ProgramFiles!\Inno Setup 6
        echo           !LOCALAPPDATA!\Programs\Inno Setup 6
        echo           PATH
        echo         Install Inno Setup 6 from jrsoftware.org, or first run: set ISCC=C:\path\to\ISCC.exe
        exit /b 1
    )
    echo Inno Setup: !ISCC!
    if not defined AITAWAN_TEST_AIMODEL echo [WARN] AITAWAN_TEST_AIMODEL not set - the built exe will not be tested with a real .aimodel
)

rem ---- 1. Unit tests (source) ----------------------------------------------
echo.
echo [1/6] Running test suites (source + build scripts)...
pushd "%SRC%"
python -m pytest -q
set "RC=%errorlevel%"
popd
if not "%RC%"=="0" (echo [ERROR] Source tests failed - fix before building. & exit /b 1)
python -m pytest -q tests
if errorlevel 1 (echo [ERROR] Build-script tests failed. & exit /b 1)

rem ---- 2. Build ----------------------------------------------------------
echo.
echo [2/6] Building application folder...
python build_exe.py --tool %TOOL%
if errorlevel 1 (echo [ERROR] Build failed. & exit /b 1)

rem ---- 3. Smoke test the built exe -------------------------------------------
echo.
echo [3/6] Smoke testing dist\AiTawan-Platform\AiTawan-Platform.exe ...
python smoke_test.py
if errorlevel 1 (echo [ERROR] Smoke test failed - do NOT ship this build. & exit /b 1)

if /i not "%MODE%"=="release" (
    echo.
    echo Dev build OK: %~dp0dist\AiTawan-Platform\AiTawan-Platform.exe
    exit /b 0
)

rem ---- 4. Sign the program (optional) -----------------------------------------
echo.
echo [4/6] Code signing...
call :sign "dist\AiTawan-Platform\AiTawan-Platform.exe" || exit /b 1

rem ---- 5. Installer ------------------------------------------------------
echo.
echo [5/6] Building installer...
"%ISCC%" /Q /DMyAppVersion=%VERSION% /DMyAppFileVersion=%FILEVERSION% "/DSrcRoot=%SRC%" AiTawan-Platform.iss
if errorlevel 1 (echo [ERROR] Installer build failed. & exit /b 1)
set "SETUP=Output\AiTawan-Platform-Setup-%VERSION%.exe"
call :sign "%SETUP%" || exit /b 1

rem ---- 6. Checksum -------------------------------------------------------
echo.
echo [6/6] SHA256 checksum + user guide PDF...
python build_exe.py --sha256 "%SETUP%"
if errorlevel 1 exit /b 1
python make_docs_pdf.py docs\INSTALL_TH.md --out Output
if errorlevel 1 echo   [WARN] Could not create INSTALL_TH.pdf ^(needs Edge/Chrome + "pip install markdown"^)

echo.
echo ======================================================================
echo  RELEASE READY  (send these files to users - see docs\RELEASE.md section 5)
echo    %SETUP%
echo    %SETUP%.sha256
echo    Output\INSTALL_TH.pdf
echo  Next: test on a clean Windows VM (docs\RELEASE.md, section 4), then publish.
echo ======================================================================
exit /b 0

rem ---------------------------------------------------------------------------
:sign
if not defined AITAWAN_SIGN_CERT (
    echo   [WARN] AITAWAN_SIGN_CERT not set - "%~1" is NOT signed ^(SmartScreen will warn users^).
    exit /b 0
)
if not defined AITAWAN_TIMESTAMP_URL set "AITAWAN_TIMESTAMP_URL=http://timestamp.digicert.com"
signtool sign /f "%AITAWAN_SIGN_CERT%" /p "%AITAWAN_SIGN_PASSWORD%" /fd sha256 /tr "%AITAWAN_TIMESTAMP_URL%" /td sha256 /d "AiTawan Platform" "%~1"
if errorlevel 1 (echo [ERROR] Signing failed for %~1 & exit /b 1)
signtool verify /pa "%~1" >nul || (echo [ERROR] Signature verification failed for %~1 & exit /b 1)
echo   signed %~1
exit /b 0
