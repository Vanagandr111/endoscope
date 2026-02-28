@echo off
setlocal
cd /d %~dp0

echo 1. Cleaning old environment...
if exist venv rd /s /q venv

echo 2. Creating virtual environment...
python -m venv venv

echo 3. Upgrading pip and build tools...
venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

echo 4. Installing dependencies from requirements.txt...
:: Установка из файла с приоритетом на готовые сборки (wheels)
venv\Scripts\pip.exe install --only-binary=:all: -r requirements.txt

echo.
echo Check if pygrabber is installed:
venv\Scripts\pip show pygrabber

echo.
echo Setup finished! Run start.bat now.
pause