@echo off
setlocal
cd /d "%~dp0.."

echo Training Rhanoui-inspired MobileNetV2MTUNet on five ISIC development folds.
echo Existing LiSANetMT, MTUNetPlusPlus, and MBDCNN runs are not modified.

for /L %%F in (1,1,5) do (
    echo.
    echo [MobileNetV2MTUNet] Fold %%F of 5
    python .\train.py --dataset ISIC-2018 --model MobileNetV2MTUNet --dimension 2d --scaling_version BASIC --epoch 150 --task multitask --cv_folds 5 --cv_fold %%F
    if errorlevel 1 (
        echo [ERROR] MobileNetV2MTUNet fold %%F failed. Stopping.
        exit /b 1
    )
)

echo [DONE] All MobileNetV2MTUNet folds trained.
endlocal
