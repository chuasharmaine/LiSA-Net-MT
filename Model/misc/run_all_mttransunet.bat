@echo off
setlocal
cd /d "%~dp0.."

echo Training author-code-based MTTransUNet adaptation on five ISIC development folds.
echo Uses random initialization; no author pretrained weights are loaded.

for /L %%F in (1,1,5) do (
    echo.
    echo [MTTransUNet] Fold %%F of 5
    python .\train.py --dataset ISIC-2018 --model MTTransUNet --dimension 2d --scaling_version BASIC --epoch 150 --task multitask --cv_folds 5 --cv_fold %%F
    if errorlevel 1 (
        echo [ERROR] MTTransUNet fold %%F failed. Stopping.
        exit /b 1
    )
)

echo [DONE] All MTTransUNet folds trained.
endlocal
