@echo off
setlocal
cd /d "%~dp0\..\.."

echo ==========================================
echo DAY 15 - E-COMMERCE PRICE REGRESSION
echo ==========================================

python -m src.ecommerce.regression
if errorlevel 1 exit /b 1

echo Running regression tests...
python -m pytest tests/ecommerce/test_regression.py -v
if errorlevel 1 exit /b 1

echo DAY 15 TASK COMPLETED SUCCESSFULLY
exit /b 0