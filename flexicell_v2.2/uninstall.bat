@echo off
:: Removes only the ClustOme build files created in this folder by "python setup.py build".
:: Python and its packages are left untouched. If you installed ClustOme in its own
:: conda environment, remove that with:  conda env remove -n clustome_env
cd /d "%~dp0"
if not exist "Clustering_GUI.py" (
    echo This script must stay in the ClustOme folder. Nothing was removed.
    pause
    exit /b 1
)
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
echo ClustOme build files removed.
pause
