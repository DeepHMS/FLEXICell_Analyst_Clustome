@echo off

:: Install Python 3.8
echo Installing Python 3.8...
wget https://www.python.org/ftp/python/3.8.10/python-3.8.10-amd64.exe -P %TEMP%
%TEMP%\python-3.8.10-amd64.exe /quiet InstallAllUsers=1 Include_test=0 Include_doc=0 Include_launcher=1 AddToPath=1

:: Check if Python 3.8 is installed
echo Checking Python version...
python --version

:: Install required Python packages
echo Installing Python packages...
python -m pip install --upgrade pip
pip install PyQt5 plotly pandas numpy umap-learn scipy matplotlib scikit-learn anndata numba PyQtWebEngine

:: Create executable using cx_Freeze
echo Building executable with cx_Freeze...
python setup.py build

:: Clean up installer file
del %TEMP%\python-3.8.10-amd64.exe

echo Installation complete!
pause
