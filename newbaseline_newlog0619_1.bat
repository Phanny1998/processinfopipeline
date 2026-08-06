@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0" 
set "PYTHONPATH=%cd%"

REM ===== CONFIG =====
set MIN_CASES=30
set CLS=xgb
set BUCKET=zero
set ENCODING=combined
set OPTIM_NITER=20

REM What to run (1 = Yes, 0 = No)
set RUN_DIRECT=0
set RUN_FA2=0
set RUN_SES=1
set RUN_QT=1

REM Set to 1 only if tuning hyperparameters (keep 0 for baselines)
set DO_OPTIMIZE=0

echo Running: %~f0
echo DO_OPTIMIZE ^(before loop^)=%DO_OPTIMIZE%

for /f "usebackq delims=" %%D in ("dataset_uniform.txt") do (
  echo DO_OPTIMIZE ^(in loop^)=!DO_OPTIMIZE!  
  echo ==================================================
  echo DATASET: %%D
  echo ==================================================

  REM Optimization Block (Direct/FA2 only)
  if "!DO_OPTIMIZE!"=="1" (
    if "!RUN_DIRECT!"=="1" (
      echo [DIRECT] optimize...
      python core\optimize_hyperparameters_direct.py %%D %BUCKET% %ENCODING% %CLS% %MIN_CASES% %OPTIM_NITER% || goto :error
    )
    if "!RUN_FA2!"=="1" (
      echo [FA2] optimize...
      python core\optimize_hyperparameters_FA2.py %%D %BUCKET% %ENCODING% %CLS% %MIN_CASES% %OPTIM_NITER% || goto :error
    )
    echo [EXTRACT] best params...
    python core\extract_best_params.py %%D || goto :error
  )

  REM Training Block - Direct
  if "!RUN_DIRECT!"=="1" (
    echo [DIRECT] train...
    python core\train_direct.py %%D %BUCKET% %ENCODING% %CLS% %MIN_CASES% || goto :error
  )

  REM Training Block - FA2
  if "!RUN_FA2!"=="1" (
    echo [FA2] train...
    python core\train_FA.py %%D %BUCKET% %ENCODING% %CLS% %MIN_CASES% FA2 || goto :error
  )

  REM Training Block - SES (Time Series)
  if "!RUN_SES!"=="1" (
    echo [SES] train...
    python core\train_SES.py %%D %BUCKET% %ENCODING% %CLS% %MIN_CASES% || goto :error
  )
  
  REM Training Block - QT (Queueing Theory)
  if "!RUN_QT!"=="1" (
    echo [QT] train...
    python core\train_QT.py %%D %BUCKET% %ENCODING% %CLS% %MIN_CASES% || goto :error
  )
)

echo.
echo ==================================================
echo DONE. ALL METHODS PROCESSED.
echo ==================================================
exit /b 0

:error
echo.
echo ERROR encountered. Stopping.
exit /b 1