@rem Shared environment for AiTawan Trainer command wrappers (called by the other .cmd files)
set "AITAWAN_HOME=%~dp0.."
set "AITAWAN_PY=%AITAWAN_HOME%\runtime\python.exe"
set "AITAWAN_PYW=%AITAWAN_HOME%\runtime\pythonw.exe"
set "AITAWAN_PYCACHE=%LOCALAPPDATA%\AiTawan\trainer\pycache"
if not defined AITAWAN_MODELS_DIR set "AITAWAN_MODELS_DIR=%ProgramData%\AiTawan\models"
rem offline guard (trainer-design 5.2): libraries must never try to download
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TORCH_HOME=%AITAWAN_MODELS_DIR%\torch-home"
if not exist "%AITAWAN_PY%" (
    echo [ERROR] AiTawan Trainer runtime not found: "%AITAWAN_PY%"
    echo         Run the AiTawan Trainer setup again ^(Repair^).
    exit /b 9009
)
