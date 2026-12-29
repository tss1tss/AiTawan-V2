@echo off
rem ===========================================================================
rem  AiTawan Trainer - create the development environment (.venv) in THIS folder
rem
rem  torch 2.14.0 + torchvision 0.29.0, CUDA 12.6 build = the versions tested on the dev PC
rem  (same as AiTawan_Installer\trainer\runtime\runtime.json). Download about 3 GB.
rem  Uses "py -3.12" when the Python launcher has 3.12, otherwise "python" from PATH.
rem ===========================================================================
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv already exists here. Delete the .venv folder first to create it again.
    exit /b 1
)
set "PY=python"
py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12"
echo Using: %PY%
%PY% -c "import sys; print('Python', sys.version)" || (echo [ERROR] Python not found & exit /b 1)

%PY% -m venv .venv || (echo [ERROR] could not create .venv & exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".venv\Scripts\python.exe" -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126 || (echo [ERROR] torch install failed & exit /b 1)
".venv\Scripts\python.exe" -m pip install -e ".[dev,gui,onnx]" || (echo [ERROR] trainer install failed & exit /b 1)
".venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
echo.
echo Done. Use it with:  .venv\Scripts\activate
echo Check it with:      pytest -q   and   aitawan-train selftest --task detect
exit /b 0
