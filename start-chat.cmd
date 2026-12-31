@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%~dp0artifacts\uv-cache"
echo Starting the Qwen3 chat lab...
set "UV=uv"
uv --version 2>nul | findstr /b /l /c:"uv 0.11.32 " >nul
if not errorlevel 1 goto start
set "UV=artifacts\chat\uv-0.11.32\uv.exe"
if exist "%UV%" goto start
echo Downloading uv 0.11.32 for Windows x64...
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; $dir='artifacts\chat\uv-0.11.32'; New-Item -ItemType Directory -Force -Path $dir | Out-Null; $zip=Join-Path $dir 'uv.zip'; Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip; if ((Get-FileHash -LiteralPath $zip).Hash -ne 'acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984') {throw 'uv checksum mismatch'}; Expand-Archive -LiteralPath $zip -DestinationPath $dir -Force"
if errorlevel 1 goto failed
:start
"%UV%" run --frozen --inexact python scripts/local_chat.py %*
if not errorlevel 1 exit /b 0
:failed
echo Startup failed. Check the error above and docs\qwen3-chat.md.
pause
exit /b 1
