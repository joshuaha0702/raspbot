@echo off
cd /d "%~dp0"
set PY=
if exist "%USERPROFILE%\anaconda3\python.exe" set PY="%USERPROFILE%\anaconda3\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\python.exe" set PY="%USERPROFILE%\miniconda3\python.exe"
if not defined PY if exist "C:\ProgramData\anaconda3\python.exe" set PY="C:\ProgramData\anaconda3\python.exe"
if not defined PY set PY=python
echo Using %PY%
%PY% -c "import numpy, torch, onnx" 2>nul
if errorlevel 1 (
  echo Installing missing packages ^(numpy, torch, onnx^) - this needs internet once...
  %PY% -m pip install numpy torch onnx
)
%PY% raspbot_studio.py
pause
