
@echo off
setlocal

echo ==========================================
echo E-COMMERCE PRODUCT CATALOGUE
echo ==========================================

cd /d "%~dp0..\.."
if errorlevel 1 (
    echo ERROR: Could not open project directory.
    exit /b 1
)

echo.
echo [1/3] Generating 5000 product records...
python -m src.ecommerce.generate_data
if errorlevel 1 goto failed

echo.
echo [2/3] Running data cleaning pipeline...
python -m src.ecommerce.pipeline
if errorlevel 1 goto failed

echo.
echo [3/3] Running automated tests...
python -m pytest tests\ecommerce -v
if errorlevel 1 goto failed

echo.
echo ==========================================
echo ALL TASKS COMPLETED SUCCESSFULLY!
echo ==========================================
exit /b 0

:failed
echo.
echo ERROR: A project step failed.
exit /b 1
