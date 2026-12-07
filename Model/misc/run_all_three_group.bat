@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0.."

rem Evaluate existing single-checkpoint models only. Adapted MB-DCNN uses
rem three checkpoints and must be evaluated with lib.models.mbdcnn.run instead.
rem Edit these roots if the checkpoints are elsewhere on this PC.
set "LISANET_ROOT=.\pretrain\phase_4_kfolds\a_mt_models\lisanetmt-base-kfolds"
set "MTUNET_ROOT=.\runs"

for /L %%F in (1,1,5) do (
    call :test_fold LiSANetMT %%F "%LISANET_ROOT%" || exit /b 1
    call :test_fold MTUNetPlusPlus %%F "%MTUNET_ROOT%" || exit /b 1
)
echo.
echo [DONE] Three-group reports for LiSA-Net-MT and MTUNet++ across five folds.
exit /b 0

:test_fold
set "MODEL=%~1"
set "FOLD=%~2"
set "ROOT=%~3"
set "CHECKPOINT_MODEL=%~4"
if not defined CHECKPOINT_MODEL set "CHECKPOINT_MODEL=%MODEL%"
set "CHECKPOINT="
set /a MATCHES=0
for /d %%D in ("%ROOT%\*_%CHECKPOINT_MODEL%*cv5_fold%FOLD%_ISIC-2018") do (
    if exist "%%~fD\best_%CHECKPOINT_MODEL%.pth" (
        set /a MATCHES+=1
        set "CHECKPOINT=%%~fD\best_%CHECKPOINT_MODEL%.pth"
    )
    if exist "%%~fD\checkpoints\best_%CHECKPOINT_MODEL%.pth" (
        set /a MATCHES+=1
        set "CHECKPOINT=%%~fD\checkpoints\best_%CHECKPOINT_MODEL%.pth"
    )
)
if not "!MATCHES!"=="1" (
    echo [ERROR] Expected one %MODEL% fold %FOLD% checkpoint under %ROOT%; found !MATCHES!.
    echo Set the root above to a folder containing only the intended fold runs.
    exit /b 1
)
echo.
echo [THREE GROUPS] %MODEL% fold %FOLD% of 5
python .\test.py --dataset ISIC-2018 --model %MODEL% --pretrain_weight "!CHECKPOINT!" --dimension 2d --scaling_version BASIC --task multitask --cv_folds 5 --cv_fold %FOLD% --three_group_report
if errorlevel 1 (
    echo [ERROR] %MODEL% fold %FOLD% failed. Stopping.
    exit /b 1
)
exit /b 0
