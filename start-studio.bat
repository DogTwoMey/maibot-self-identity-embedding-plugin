@echo off
setlocal
if not exist "%~dp0core\start-studio.bat" (
  echo Initialize the pinned core submodule with: git submodule update --init core
  pause
  exit /b 1
)
call "%~dp0core\start-studio.bat" %*
exit /b %ERRORLEVEL%
