# Adapted MB-DCNN for ISIC-2018

`net/models.py`, `net/xception.py`, and `net/loss.py` come from the authors'
[MB-DCNN repository](https://github.com/YtongXie/MB-DCNN) (MIT license in
`LICENSE`). The original architecture has three separately trained networks:
coarse-SN, mask-CN, and enhanced-SN. Run them with
`python -m lib.models.mbdcnn.run` from the project's `Model` directory.

The runner follows the authors' three-stage order, Dice-plus-rank segmentation
loss (`Dice + 0.05 × rank`), cross-entropy classification loss, polynomial
learning-rate decay, hard coarse mask generation using six image views,
class-activation-map guidance, and initialization of enhanced-SN from coarse-SN.
Optional `--deeplab_pretrain` and `--xception_pretrain` arguments accept the
pretrained weights linked in the authors' README. Without those files, the
networks start from random weights, which is **not** the authors' full setup.

Necessary differences: RGB ISIC-2018 skin images, seven lesion classes, this
project's 224×224 loader and stratified five-fold development split, and
150 epochs per stage by default rather than the authors' ISIC-2017 data,
three classes, patch preprocessing, and 500-epoch segmentation stages.
Classification uses the best validation macro-F1 checkpoint. This is an
**adaptation**, not an exact reproduction of the authors' published scores.

Example fold-1 smoke check:

`python -m lib.models.mbdcnn.run --cv_fold 1 --smoke --batch_size 1`

Five-fold Windows training and evaluation:

`misc\run_all_mbdcnn_official.bat`
