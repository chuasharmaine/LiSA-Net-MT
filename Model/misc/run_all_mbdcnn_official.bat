@echo off
setlocal
cd /d "%~dp0.."

echo Training the three-stage MB-DCNN architecture adapted to ISIC-2018.
echo Outputs are kept in runs\MB-DCNN-official-adapted; existing checkpoints are not overwritten.
set "MB_PRETRAIN_ARGS="
if exist ".\models\deeplabv3plus_xception_VOC2012_epoch46_all.pth" set "MB_PRETRAIN_ARGS=%MB_PRETRAIN_ARGS% --deeplab_pretrain .\models\deeplabv3plus_xception_VOC2012_epoch46_all.pth"
if exist ".\models\xception-43020ad28.pth" set "MB_PRETRAIN_ARGS=%MB_PRETRAIN_ARGS% --xception_pretrain .\models\xception-43020ad28.pth"
if not defined MB_PRETRAIN_ARGS echo [NOTE] Authors-linked pretrained weights not found in models; starting from random weights.

for /L %%F in (1,1,5) do (
    echo.
    echo [MB-DCNN] Training fold %%F of 5
    python -m lib.models.mbdcnn.run --mode train --cv_fold %%F %MB_PRETRAIN_ARGS%
    if errorlevel 1 (
        echo [ERROR] Fold %%F training failed. Stopping.
        exit /b 1
    )
    echo [MB-DCNN] Evaluating fold %%F of 5
    python -m lib.models.mbdcnn.run --mode test --cv_fold %%F
    if errorlevel 1 (
        echo [ERROR] Fold %%F evaluation failed. Stopping.
        exit /b 1
    )
)

echo [DONE] All five adapted MB-DCNN folds completed.
endlocal
