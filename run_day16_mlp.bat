
@echo off
setlocal

cd /d "%~dp0"

echo ==========================================
echo DAY 16 - E-COMMERCE MNIST MLP
echo ==========================================

call conda activate E:\conda-envs\hospital-day9

if errorlevel 1 (
    echo ERROR: Could not activate the project environment.
    exit /b 1
)

python -m src.ecommerce.train_mlp --config config/ecommerce/mlp_settings.json

if errorlevel 1 (
    echo ERROR: MLP training failed.
    exit /b 1
)

echo.
echo Day 16 MLP training completed successfully.
exit /b 0
