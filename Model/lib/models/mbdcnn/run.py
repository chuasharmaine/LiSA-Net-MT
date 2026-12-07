"""Three-stage, ISIC-2018 adaptation of Xie et al.'s MB-DCNN networks.

The official network definitions are kept in ``lib.models.mbdcnn.net``. This
runner uses this project's 7-class development folds and 224-pixel loader.
It does not claim to reproduce the authors' ISIC-2017 preprocessing or weights.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

from train import params_ISIC_2018
from lib.dataloaders import get_dataloader, get_test_dataloader
from lib.utils import reproducibility
from .net.models import deeplabv3plus, deeplabv3plus_en, Xception_dilation
from .net.loss import Fusin_Dice_rank


SEGMENTATION_LOSS = Fusin_Dice_rank()


def segmentation_loss(logits, mask):
    dice, rank = SEGMENTATION_LOSS(logits, mask.float())
    return dice + 0.05 * rank


def six_view_logits(model, image):
    """Original coarse-mask generation uses 4 rotations and 2 flips."""
    views = (image, torch.rot90(image, 1, (-2, -1)),
             torch.rot90(image, 2, (-2, -1)), torch.rot90(image, 3, (-2, -1)),
             image.flip(-1), image.flip(-2))
    outputs = [model(view) for view in views]
    return (outputs[0] + torch.rot90(outputs[1], 3, (-2, -1))
            + torch.rot90(outputs[2], 2, (-2, -1))
            + torch.rot90(outputs[3], 1, (-2, -1))
            + outputs[4].flip(-1) + outputs[5].flip(-2))


def coarse_mask(coarse, image):
    with torch.no_grad():
        return six_view_logits(coarse, image).argmax(1, keepdim=True).float()


def class_cam(classifier, image_with_mask):
    """Official MaskCN class-activation-map path, vectorized and stabilized."""
    with torch.no_grad():
        logits = classifier(image_with_mask)
        feature = classifier.get_layers()[0]
        weights = classifier.cls.weight[logits.argmax(1)]
        cam = torch.einsum("bc,bchw->bhw", weights, feature)
        cam = cam / cam.relu().flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
        return cam[:, None]


def batch_to_device(batch, device):
    image, mask, label = batch
    return image.to(device), mask.to(device).long().squeeze(1), label.to(device)


def load_official_pretrain(model, path, device, expand_fourth_channel=False):
    """Load compatible entries from the weights linked by the authors."""
    state = torch.load(path, map_location=device, weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    state = {name.removeprefix("module."): value for name, value in state.items()}
    if expand_fourth_channel and "conv1.weight" in state:
        weight = state["conv1.weight"]
        if weight.shape[1] == 3:
            state["conv1.weight"] = torch.cat((weight, weight.mean(1, keepdim=True)), 1)
    target = model.state_dict()
    compatible = {name: value for name, value in state.items()
                  if name in target and value.shape == target[name].shape}
    if not compatible:
        raise ValueError(f"No compatible weights found in {path}")
    target.update(compatible)
    model.load_state_dict(target)
    print(f"Loaded {len(compatible)}/{len(target)} compatible pretrained tensors from {path}", flush=True)


@torch.no_grad()
def evaluate(coarse, classifier, enhanced, loader, device):
    for model in (coarse, classifier, enhanced):
        model.eval()
    dice_sum = 0.0
    count = 0
    intersection = 0.0
    union = 0.0
    targets, predictions, probabilities = [], [], []
    for batch in loader:
        image, mask, label = batch_to_device(batch, device)
        cmask = coarse_mask(coarse, image)
        logits = classifier(torch.cat([image, cmask], 1))
        cam = class_cam(classifier, torch.cat([image, cmask], 1))
        seg = enhanced(image, cam).argmax(1)
        target = mask.bool()
        pred = seg.bool()
        inter_per_image = (pred & target).flatten(1).sum(1).float()
        pred_area = pred.flatten(1).sum(1).float()
        target_area = target.flatten(1).sum(1).float()
        # Match the project's tester: binary Dice per batch, weighted by batch size.
        batch_dice = (2 * inter_per_image.sum() + 1e-6) / (
            pred_area.sum() + target_area.sum() + 1e-6)
        dice_sum += batch_dice.item() * image.size(0)
        count += image.size(0)
        intersection += inter_per_image.sum().item()
        union += (pred_area + target_area - inter_per_image).sum().item()
        targets.extend(label.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
        probabilities.extend(logits.softmax(1).cpu().tolist())
    target_array = np.asarray(targets)
    prob_array = np.asarray(probabilities)
    auc = roc_auc_score(target_array, prob_array, multi_class="ovr")
    return {
        "DSC": dice_sum / count,
        "IoU": intersection / union,
        "ACC_CLS": accuracy_score(targets, predictions),
        "AUC_ROC": auc,
        "F1_MACRO": f1_score(targets, predictions, labels=list(range(7)), average="macro", zero_division=0),
        "targets": targets,
        "predictions": predictions,
    }


def train_stage(stage, model, coarse, classifier, train_loader, valid_loader,
                device, epochs, learning_rate, output):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best = -1.0
    total_steps = epochs * len(train_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        if stage != "coarse":
            coarse.eval()
        if stage == "enhanced":
            classifier.eval()
        total_loss = 0.0
        for batch_index, batch in enumerate(train_loader):
            step = (epoch - 1) * len(train_loader) + batch_index
            current_lr = learning_rate * (1 - step / total_steps) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            image, mask, label = batch_to_device(batch, device)
            if stage == "coarse":
                output_logits = model(image)
                loss = segmentation_loss(output_logits, mask)
            else:
                cmask = coarse_mask(coarse, image)
                image_with_mask = torch.cat([image, cmask], 1)
                if stage == "maskcn":
                    output_logits = model(image_with_mask)
                    loss = F.cross_entropy(output_logits, label)
                else:
                    cam = class_cam(classifier, image_with_mask)
                    output_logits = model(image, cam)
                    loss = segmentation_loss(output_logits, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        score = validate_stage(stage, model, coarse, classifier, valid_loader, device)
        print(f"[{stage}] epoch {epoch}/{epochs} loss={total_loss/len(train_loader):.5f} valid={score:.6f}", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), output)
    model.load_state_dict(torch.load(output, map_location=device, weights_only=True))
    return best


@torch.no_grad()
def validate_stage(stage, model, coarse, classifier, loader, device):
    model.eval()
    coarse.eval()
    classifier.eval()
    total = 0.0
    count = 0
    targets, predictions = [], []
    for batch in loader:
        image, mask, label = batch_to_device(batch, device)
        if stage in ("coarse", "enhanced"):
            if stage == "coarse":
                seg = model(image).argmax(1).bool()
            else:
                cmask = coarse_mask(coarse, image)
                cam = class_cam(classifier, torch.cat([image, cmask], 1))
                seg = model(image, cam).argmax(1).bool()
            target = mask.bool()
            overlap = (seg & target).flatten(1).sum(1).float()
            area = seg.flatten(1).sum(1) + target.flatten(1).sum(1)
            total += ((2 * overlap.sum() + 1e-6) / (area.sum() + 1e-6)).item() * image.size(0)
        elif stage == "maskcn":
            cmask = coarse_mask(coarse, image)
            logits = model(torch.cat([image, cmask], 1))
            targets.extend(label.cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
        count += image.size(0)
    if stage == "maskcn":
        return f1_score(targets, predictions, labels=list(range(7)), average="macro", zero_division=0)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("train", "test"), default="train")
    parser.add_argument("--cv_fold", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--epochs_coarse", type=int, default=150)
    parser.add_argument("--epochs_maskcn", type=int, default=150)
    parser.add_argument("--epochs_enhanced", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output_root", type=Path, default=Path("runs/MB-DCNN-official-adapted"))
    parser.add_argument("--deeplab_pretrain", type=Path,
                        help="optional authors-linked DeepLabv3+ pretrained weights for coarse-SN")
    parser.add_argument("--xception_pretrain", type=Path,
                        help="optional authors-linked Xception pretrained weights for mask-CN")
    parser.add_argument("--smoke", action="store_true", help="one batch per stage, without writing checkpoints")
    args = parser.parse_args()
    if min(args.epochs_coarse, args.epochs_maskcn, args.epochs_enhanced, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opt = params_ISIC_2018.copy()
    opt.update(dataset_name="ISIC-2018", dataset_path="./datasets/ISIC-2018",
               segmentation=True, classification=True, cv_folds=5, cv_fold=args.cv_fold-1,
               batch_size=args.batch_size, num_workers=0 if args.smoke else 2,
               minority_augmentation=False, oversample=False, class_weighting="none")
    reproducibility(opt["seed"], opt["deterministic"], opt["benchmark"])
    coarse = deeplabv3plus(num_classes=2).to(device)
    classifier = Xception_dilation(input_channel=4, num_classes=7).to(device)
    enhanced = deeplabv3plus_en(num_classes=2).to(device)
    if args.mode == "train" and not args.smoke:
        if args.deeplab_pretrain:
            load_official_pretrain(coarse, args.deeplab_pretrain, device)
        if args.xception_pretrain:
            load_official_pretrain(classifier, args.xception_pretrain, device,
                                   expand_fourth_channel=True)
        if not args.deeplab_pretrain or not args.xception_pretrain:
            print("NOTE: Original authors' pretrained weights were not fully supplied; "
                  "this adaptation trains missing weights from scratch.", flush=True)
    run_dir = args.output_root / f"fold{args.cv_fold}"
    if args.smoke:
        train_loader, _ = get_dataloader(opt)
        image, mask, label = batch_to_device(next(iter(train_loader)), device)
        image = image[:1]; mask = mask[:1]; label = label[:1]
        for stage, model in (("coarse", coarse), ("maskcn", classifier), ("enhanced", enhanced)):
            model.eval()
            if stage == "coarse":
                loss = segmentation_loss(model(image), mask)
            else:
                cmask = coarse_mask(coarse, image)
                x = torch.cat([image, cmask], 1)
                loss = F.cross_entropy(model(x), label) if stage == "maskcn" else segmentation_loss(model(image, class_cam(classifier, x)), mask)
            loss.backward()
            model.zero_grad(set_to_none=True)
            print(f"{stage}: forward/backward passed, loss={loss.item():.5f}")
        sample = [(image, mask[:, None], label)]
        for stage, model in (("coarse", coarse), ("maskcn", classifier), ("enhanced", enhanced)):
            score = validate_stage(stage, model, coarse, classifier, sample, device)
            print(f"{stage}: validation passed, score={score:.5f}")
        return
    if args.mode == "train":
        if run_dir.exists():
            parser.error(f"{run_dir} already exists; choose a new --output_root to protect checkpoints")
        run_dir.mkdir(parents=True)
        train_loader, valid_loader = get_dataloader(opt)
        train_stage("coarse", coarse, coarse, classifier, train_loader, valid_loader,
                    device, args.epochs_coarse, 1e-4, run_dir / "coarse.pth")
        train_stage("maskcn", classifier, coarse, classifier, train_loader, valid_loader,
                    device, args.epochs_maskcn, 1e-4, run_dir / "maskcn.pth")
        # As in the authors' training script, initialize the enhanced segmenter
        # from the trained coarse segmenter wherever parameter shapes match.
        enhanced_state = enhanced.state_dict()
        coarse_state = coarse.state_dict()
        enhanced_state.update({name: value for name, value in coarse_state.items()
                               if name in enhanced_state and value.shape == enhanced_state[name].shape})
        enhanced.load_state_dict(enhanced_state)
        train_stage("enhanced", enhanced, coarse, classifier, train_loader, valid_loader,
                    device, args.epochs_enhanced, 5e-5, run_dir / "enhanced.pth")
    else:
        for model, name in ((coarse, "coarse"), (classifier, "maskcn"), (enhanced, "enhanced")):
            path = run_dir / f"{name}.pth"
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        valid_loader = get_test_dataloader(opt)
        result = evaluate(coarse, classifier, enhanced, valid_loader, device)
        print(" ".join(f"{k}={v:.6f}" for k, v in result.items() if isinstance(v, float)))
        matrix = confusion_matrix(result["targets"], result["predictions"], labels=list(range(7)))
        with (run_dir / "confusion_matrix.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            names = [opt["index_to_class_dict"][i] for i in range(7)]
            writer.writerow(["actual / predicted", *names])
            for name, values in zip(names, matrix):
                writer.writerow([name, *values])


if __name__ == "__main__":
    main()
