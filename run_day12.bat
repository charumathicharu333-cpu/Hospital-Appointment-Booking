
@echo off
setlocal

echo ==========================================
echo DAY 12 - PYTORCH MNIST MLP PIPELINE
echo ==========================================

echo.
echo [1/4] Training the MLP model...
python -m src.mlp.train
if errorlevel 1 goto error

echo.
echo [2/4] Evaluating the trained model...
python -m src.mlp.evaluate
if errorlevel 1 goto error

echo.
echo [3/4] Testing digit prediction...
python -m src.mlp.predict --index 0
if errorlevel 1 goto error

echo.
echo [4/4] Running automated tests...
python -m pytest tests\mlp -v
if errorlevel 1 goto error

echo.
echo ==========================================
echo DAY 12 PIPELINE COMPLETED SUCCESSFULLY
echo ==========================================
exit /b 0

:error
echo.
echo ERROR: Pipeline stopped. Check the output above.
exit /b 1
