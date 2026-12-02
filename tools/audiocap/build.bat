@echo off
rem Build the x64 Win11 Per-PID Process Loopback audio recorder into <repo>\runtime\audiocap (static CRT).
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio C++ tools not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || exit /b 1
set "OUT=%~1"
if not defined OUT set "OUT=%~dp0..\..\runtime\audiocap"
if not exist "%OUT%" mkdir "%OUT%" || exit /b 1
cd /d "%OUT%" || exit /b 1
cl /nologo /O2 /W3 /EHsc /MT /std:c++17 "%~dp0proc_audio_cap.cpp" /link mmdevapi.lib ole32.lib runtimeobject.lib /OUT:proc_audio_cap.exe || exit /b 1
del /q proc_audio_cap.obj 2>nul
echo AUDIOCAP-BUILD-OK
