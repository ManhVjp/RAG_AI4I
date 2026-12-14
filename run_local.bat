@echo off
chcp 65001 >nul
setlocal EnableExtensions

cd /d "%~dp0"

set "ENV_MODE=local"
set "DEV_LLM_BACKEND=transformers"
set "LOCAL_OCR_LAZY=0"
set "LOCAL_OCR_OFFLOAD=1"
set "LOCAL_OCR_USE_4BIT=0"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%CD%"

set "PY_EXE=%CD%\.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

set "HOST=127.0.0.1"
set "PORT=8000"
set "URL=http://%HOST%:%PORT%"

echo ====================================================================
echo   AI4INDUSTRY 2026 - LOCAL OFFLINE COCKPIT (FAST OCR + RAG)
echo   URL: %URL%   (Bam Ctrl+C de dung server)
echo ====================================================================

start "" /min cmd /c "timeout /t 2 /nobreak >nul & for /l %%i in (1,1,90) do (powershell -NoProfile -Command \"try { \$r = Invoke-WebRequest -Uri '%URL%/health' -TimeoutSec 1 -UseBasicParsing; if (\$r.StatusCode -eq 200) { Start-Process '%URL%'; exit 0 } } catch { Start-Sleep -Milliseconds 700 }\")"

"%PY_EXE%" -X utf8 -m uvicorn src.app:app --host %HOST% --port %PORT% --workers 1 --log-level info

endlocal