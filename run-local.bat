@echo off
setlocal
cd /d "%~dp0"

if not exist "frontend\dist\index.html" (
  pushd frontend
  call npm install
  call npm run build
  popd
)

cd backend
if exist ".venv\Scripts\python.exe" (
  set "PYTHON=.venv\Scripts\python.exe"
) else (
  set "PYTHON=python"
)
"%PYTHON%" -c "import fastapi, uvicorn, akshare, pandas" >nul 2>nul || "%PYTHON%" -m pip install -r requirements.txt
"%PYTHON%" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
pause
