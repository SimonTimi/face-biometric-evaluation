@echo off
setlocal
REM ============================================================
REM  CA1 Face Biometrics - live webcam tests with DeepFace.
REM  Double-click to run. Lives in:  CA 1\scripts\
REM  Face templates + attempt log are kept OUTSIDE OneDrive in
REM  %USERPROFILE%\CA1_live_data  (GDPR - delete when finished)
REM ============================================================
cd /d "%~dp0"
set "CA1=%~dp0.."
set "VENV=D:\CA1_deepface_venv"
set "DATA=%USERPROFILE%\CA1_live_data"
set "FEIBOOK=%CA1%\CA1_Face_Biometric_Test_DeepFace_results.xlsx"
set "FINAL=%CA1%\CA1_Face_Biometric_Test_FINAL.xlsx"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY ( echo Python 3 was not found. & pause & exit /b 1 )

if not exist "%VENV%\Scripts\python.exe" %PY% -m venv "%VENV%"
if not exist "%VENV%\Scripts\python.exe" ( echo Could not create "%VENV%". & pause & exit /b 1 )
"%VENV%\Scripts\python.exe" -c "import deepface, openpyxl" 2>nul || "%VENV%\Scripts\python.exe" -m pip install deepface tf-keras openpyxl

REM DeepFace installs the "headless" OpenCV build, which cannot open a camera window.
REM Swap it for the normal build (same library, with window support) if needed.
"%VENV%\Scripts\python.exe" -c "import cv2; cv2.namedWindow('t'); cv2.destroyAllWindows()" 2>nul
if errorlevel 1 (
  echo Installing OpenCV with window support ...
  "%VENV%\Scripts\python.exe" -m pip uninstall -y opencv-contrib-python-headless opencv-python-headless opencv-python
  "%VENV%\Scripts\python.exe" -m pip install opencv-contrib-python
)

echo.
echo Starting the live test. Keep this window and the camera window side by side.
echo In the camera window: SPACE = capture, S = screenshot for the report, ESC = cancel.
echo.
"%VENV%\Scripts\python.exe" live_test.py --data "%DATA%" %*

echo.
set /p "ADD=Add the live results to the workbook now? (y/n): "
if /i "%ADD%"=="y" (
  "%VENV%\Scripts\python.exe" add_live_to_workbook.py --data "%DATA%" --workbook "%FEIBOOK%" --out "%FINAL%"
  echo Open "CA1_Face_Biometric_Test_FINAL.xlsx" in the CA 1 folder - Excel recalculates on opening.
)
pause
