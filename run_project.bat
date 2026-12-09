@echo off
echo HOSPITAL APPOINTMENT ANALYSIS
python -m src.visualizations.exploratory_analysis
if errorlevel 1 exit /b 1
echo PROJECT COMPLETED SUCCESSFULLY!
pause
