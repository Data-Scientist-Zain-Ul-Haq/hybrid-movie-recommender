@echo off
REM Creates a virtual environment (.venv) inside this folder and installs every library.
cd /d "%~dp0"
echo ==== Hybrid Movie Recommender: environment setup ====
where py >nul 2>nul
if %errorlevel%==0 (set PYCMD=py -3) else (set PYCMD=python)
echo Using: %PYCMD%
%PYCMD% --version
if errorlevel 1 goto :fail

if not exist .venv (
  echo Creating virtual environment .venv ...
  %PYCMD% -m venv .venv
  if errorlevel 1 goto :fail
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-notebooks.txt
if errorlevel 1 goto :fail
python -m ipykernel install --user --name hybrid-recsys --display-name "Python (hybrid-recsys)"

echo.
echo ==== Checking the installation ====
python -c "import streamlit, pandas, numpy, scipy, sklearn, matplotlib, seaborn, jupyterlab; print('streamlit', streamlit.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__)"
if errorlevel 1 goto :fail
python -m pytest -q tests
echo.
echo SETUP FINISHED OK. Start the app with run_app.bat
goto :end

:fail
echo.
echo SETUP FAILED - read the messages above.
:end
pause
