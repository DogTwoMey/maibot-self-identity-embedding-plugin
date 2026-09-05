@echo off
call "%~dp0core\submit-materials.bat" %*
exit /b %ERRORLEVEL%
