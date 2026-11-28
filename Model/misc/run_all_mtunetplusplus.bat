@echo off
setlocal
cd /d "%~dp0.."

echo Training Aumente-Maestro MTUNetPlusPlus on five ISIC development folds.
echo Existing BreastCancerMT checkpoints are not used or modified.

for /L %%F in (1,1,5) do (
    echo.
    echo [MTUNetPlusPlus] Fold %%F of 5
    python .\train.py --dataset ISIC-2018 --model MTUNetPlusPlus --dimension 2d --scaling_version BASIC --epoch 150 --task multitask --cv_folds 5 --cv_fold %%F
    if errorlevel 1 (
        echo [ERROR] MTUNetPlusPlus fold %%F failed. Stopping.
        exit /b 1
    )
)

echo [DONE] All MTUNetPlusPlus folds trained.
endlocal
