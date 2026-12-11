
@echo off
setlocal

cd /d "%~dp0"

echo ==========================================
echo DAY 15 TASK 2 - SENTIMENT CLASSIFICATION
echo ==========================================

echo.
echo [1/3] Generating 15,000 product reviews...
python -m src.ecommerce.generate_reviews
if errorlevel 1 goto error

echo.
echo [2/3] Training Linear SVM model...
python -m src.ecommerce.sentiment
if errorlevel 1 goto error

echo.
echo [3/3] Running sentiment tests...
python -m pytest tests/ecommerce/test_sentiment.py -v
if errorlevel 1 goto error

echo.
echo ==========================================
echo DAY 15 TASK 2 COMPLETED SUCCESSFULLY
echo ==========================================
pause
exit /b 0

:error
echo.
echo ERROR: Day 15 Task 2 execution failed.
pause
exit /b 1
