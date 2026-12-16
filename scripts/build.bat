@echo off
title DupeClean - Build Standalone Portable Release
cd /d "%~dp0.."
if "%1"=="--nopause" set "NO_PAUSE=1"

echo =========================================================
echo       DupeClean - Standalone Portable Release Builder
echo =========================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv not found.
    echo Please set up your environment before building.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: 1. Check or install PyInstaller
echo [1/3] Checking PyInstaller...
".venv\Scripts\python.exe" -m pip show pyinstaller >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Installing PyInstaller in .venv...
    ".venv\Scripts\python.exe" -m pip install pyinstaller
)

:: 2. Clean previous build artifacts
echo [2/3] Cleaning previous build artifacts...
if exist "build" rd /s /q "build"
if exist "dist\DupeClean" rd /s /q "dist\DupeClean"

:: Splash images shown by Windows before Qt loads (dupeclean\ui\native_splash_data.py)
echo Rendering native splash images...
".venv\Scripts\python.exe" scripts\make_native_splash.py
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Could not render the native splash images.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: 3. Freeze Python runtime into dist\DupeClean via PyInstaller
echo.
echo [3/3] Freezing standalone distribution with PyInstaller...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm dupeclean.spec
if %ERRORLEVEL% neq 0 (
    echo [ERROR] PyInstaller compilation failed!
    if not defined NO_PAUSE pause
    exit /b 1
)

if not exist "dist\DupeClean\DupeClean.exe" (
    echo [ERROR] DupeClean.exe was not found in dist\DupeClean.
    if not defined NO_PAUSE pause
    exit /b 1
)

if not exist "dist\DupeClean\logs" mkdir "dist\DupeClean\logs"
if not exist "dist\DupeClean\data" mkdir "dist\DupeClean\data"

:: Fingerprint lib\ so the in-app updater knows when an exe-only update is enough
".venv\Scripts\python.exe" scripts\make_update_assets.py runtime-id
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Could not write lib\runtime_id.txt.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: Components packs (PyTorch CUDA + CPU) for the lite package, and lib\components.json listing them
echo.
echo Preparing components packs (only rebuilt when PyTorch changes)...
".venv\Scripts\python.exe" scripts\make_update_assets.py packs
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Could not create the components packs.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: 4. Compress portable archive using 7-Zip LZMA2
echo.
echo Compressing portable archive using 7-Zip LZMA2 solid mode...

".venv\Scripts\python.exe" -c "import dupeclean; open('__version__.tmp','w').write(dupeclean.__version__)"
set /p APP_VERSION=<__version__.tmp
if exist "__version__.tmp" del /f /q "__version__.tmp"
if not defined APP_VERSION set "APP_VERSION=1.1.2"

set "OUTPUT_7Z=dist\DupeClean-v%APP_VERSION%-windows-full.7z"
if exist "%OUTPUT_7Z%" del /f /q "%OUTPUT_7Z%"

set "SEVEN_ZIP="
if exist "%ProgramFiles%\7-Zip\7z.exe" set "SEVEN_ZIP=%ProgramFiles%\7-Zip\7z.exe"
if not defined SEVEN_ZIP if exist "C:\Program Files\7-Zip\7z.exe" set "SEVEN_ZIP=C:\Program Files\7-Zip\7z.exe"
if not defined SEVEN_ZIP (
    where 7z.exe >nul 2>&1
    if %ERRORLEVEL% equ 0 set "SEVEN_ZIP=7z.exe"
)

if defined SEVEN_ZIP (
    cd dist
    "%SEVEN_ZIP%" a -t7z -m0=lzma2 -mx=9 -ms=on "DupeClean-v%APP_VERSION%-windows-full.7z" "DupeClean"
    cd ..
) else (
    echo [WARNING] 7-Zip not found in Program Files.
    echo Standalone folder created at: dist\DupeClean
    echo Install 7-Zip from https://www.7-zip.org/ to generate compressed release archives.
    if not defined NO_PAUSE pause
    exit /b 0
)

if not exist "%OUTPUT_7Z%" (
    echo [ERROR] Failed to create portable .7z archive.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: Lite package: everything but lib\torch, downloaded on first start
".venv\Scripts\python.exe" scripts\make_update_assets.py lite
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Could not create the lite package.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: In-app update assets: exe-only zip + update.json manifest
".venv\Scripts\python.exe" scripts\make_update_assets.py manifest
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Could not create the update assets.
    if not defined NO_PAUSE pause
    exit /b 1
)

:: Packages of older versions in dist\ (already on GitHub): only the current version's are kept
".venv\Scripts\python.exe" scripts\make_update_assets.py prune

echo.
echo =========================================================
echo [SUCCESS] Portable package created successfully!
echo Archive: %CD%\%OUTPUT_7Z%
echo =========================================================
echo.
if not defined NO_PAUSE pause
