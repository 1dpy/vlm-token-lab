@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "LABPY=%CD%\.venv\Scripts\python.exe"
if not exist "%LABPY%" set "LABPY=%CD%\..\..\work\venv\Scripts\python.exe"
if not exist "%LABPY%" (
  echo Python environment missing. See docs\09-studio.md
  popd
  pause
  exit /b 1
)
if /i "%~1"=="--check" (
  "%LABPY%" -m vlm_lab.studio --check
) else (
  if /i "%~1"=="--library" (
    "%LABPY%" -m vlm_lab.studio --open --library
  ) else (
    "%LABPY%" -m vlm_lab.studio --open
  )
)
set "LABSTATUS=%ERRORLEVEL%"
popd
if not "%LABSTATUS%"=="0" if /i not "%~1"=="--check" pause
exit /b %LABSTATUS%
