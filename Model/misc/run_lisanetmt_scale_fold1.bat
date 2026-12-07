@echo off
setlocal
cd /d "%~dp0.."

if /I "%~1"=="LIGHT" set "SCALE=BASIC_LIGHT"
if /I "%~1"=="HEAVY" set "SCALE=BASIC_HEAVY"
if not defined SCALE (
    echo Usage: run_lisanetmt_scale_fold1.bat LIGHT ^| HEAVY
    echo Run one scale at a time. This trains development fold 1 of 5 only.
    exit /b 2
)

echo Training LiSA-Net-MT %SCALE% on development fold 1 of 5.
echo A new timestamped run will be created; BASIC checkpoints are not overwritten.
python .\train.py --dataset ISIC-2018 --model LiSANetMT --dimension 2d --scaling_version %SCALE% --epoch 150 --task multitask --cv_folds 5 --cv_fold 1
if errorlevel 1 (
    echo [ERROR] LiSA-Net-MT %SCALE% fold 1 failed.
    exit /b 1
)
echo [DONE] %SCALE% fold 1 trained. Evaluate its best checkpoint with test.py using the same scale and fold.
endlocal
