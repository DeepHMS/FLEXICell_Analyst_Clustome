@echo off

:: Check if Python exists
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo Python not found. Exiting uninstallation.
    exit /b
)

:: Uninstall Python 3.8
echo Uninstalling Python 3.8...
"%ProgramFiles%\Python 3.8\uninstall.exe" /quiet

:: Uninstall Python packages (via pip)
echo Uninstalling Python packages...
pip uninstall -y PyQt5 plotly pandas numpy umap-learn scipy matplotlib scikit-learn anndata numba PyQtWebEngine

:: Remove Python directories
echo Removing Python directories...
rmdir /s /q "%ProgramFiles%\Python 3.8"
rmdir /s /q "%LocalAppData%\Programs\Python"
rmdir /s /q "%APPDATA%\Python"

:: Cleanup build files from cx_Freeze
echo Cleaning up build files...
rmdir /s /q build
rmdir /s /q dist
rmdir /s /q cx_Freeze

echo Uninstallation complete!
pause
