@echo off
setlocal

REM ====== Project Paths ======
set BACKEND_DIR=D:\GP\backend
set FRONTEND_DIR=D:\GP\frontend
set PY_EXE=D:\anaconda\envs\GP\python.exe

REM ====== Open backend in new window ======
start "Backend-Django" cmd /k "cd /d %BACKEND_DIR% && %PY_EXE% manage.py runserver 127.0.0.1:8000 --noreload"

REM ====== Open frontend in new window ======
start "Frontend-Vite" cmd /k "cd /d %FRONTEND_DIR% && npm run dev"

echo.
echo Backend and Frontend are starting...
echo Backend:  http://127.0.0.1:8000
echo Frontend: http://localhost:5173
echo.
pause