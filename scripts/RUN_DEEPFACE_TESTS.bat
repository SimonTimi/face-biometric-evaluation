@echo off
setlocal
REM ============================================================
REM  CA1 Face Biometrics - FEI tests with DeepFace (open source)
REM  and fill the results workbook. Double-click to run.
REM  Lives in:  CA 1\scripts\
REM ============================================================
cd /d "%~dp0"
set "CA1=%~dp0.."
set "FEI=%CA1%\FEI Brazil faces"
REM Python environment outside OneDrive / AppData (Store Python redirects AppData)
set "VENV=D:\CA1_deepface_venv"

echo.
echo === Step 0: checks ===
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
  echo Python 3 was not found. Install it from https://www.python.org/downloads/ ^(tick "Add to PATH"^) and run this again.
  pause & exit /b 1
)
if not exist "%FEI%\1-11.jpg" ( echo Cannot find FEI images in "%FEI%" & pause & exit /b 1 )

echo.
echo === Step 1: Python environment (first run downloads DeepFace + TensorFlow) ===
if not exist "%VENV%\Scripts\python.exe" %PY% -m venv "%VENV%"
if not exist "%VENV%\Scripts\python.exe" ( echo Could not create the Python environment in "%VENV%". & pause & exit /b 1 )
"%VENV%\Scripts\python.exe" -c "import deepface, openpyxl" 2>nul || "%VENV%\Scripts\python.exe" -m pip install deepface tf-keras openpyxl

echo.
echo === Step 2: DeepFace tests on the FEI database (models download on first use) ===
"%VENV%\Scripts\python.exe" run_fei_deepface.py --fei "%FEI%" --out "%~dp0results_deepface" --configs ArcFace:yunet ArcFace:opencv Facenet512:yunet --gender %*
if errorlevel 1 ( echo The test run stopped - see the messages above. & pause & exit /b 1 )

echo.
echo === Step 3: fill the results workbook ===
"%VENV%\Scripts\python.exe" fill_workbook.py --results "%~dp0results_deepface" --template "%CA1%\CA1_Face_Biometric_Test.xlsx" --out "%CA1%\CA1_Face_Biometric_Test_DeepFace_results.xlsx"

echo.
echo Done. Open "CA1_Face_Biometric_Test_DeepFace_results.xlsx" in the CA 1 folder.
pause
