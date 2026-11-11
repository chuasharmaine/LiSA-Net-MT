"""Batch evaluation of LIME lesion-localization metrics.

LIME's positive superpixel coefficients are evaluated against available lesion
masks using localization DSC and Pointing Game accuracy. This script does not
rerun Grad-CAM or Opti-CAM.
"""

import argparse
import os
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from inference import (
    explanation_localization_metrics,
    extract_model_state,
    load_image,
    load_mask,
    params_ISIC_2018,
)
from lib import models, utils
from lib.explainability.lime import LIME


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate LIME alignment with available lesion masks."
    )
    parser.add_argument("--dataset", default="ISIC-2018")
    parser.add_argument("--model", default="LiSANetMT")
    parser.add_argument("--pretrain_weight", required=True)
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--output_tag", default=None)
    parser.add_argument("--dimension", default="2d")
    parser.add_argument("--scaling_version", default="BASIC")
    parser.add_argument(
        "--cls_head_variant",
        default="baseline",
        choices=[
            "baseline", "larger_mlp", "avgmax", "multiscale",
            "multiscale_larger", "projected_fusion",
            "projected_fusion_se", "lesion_fusion",
        ],
    )
    parser.add_argument("--seg_guided_cls", action="store_true")
    parser.add_argument(
        "--top_percent", type=float, default=20.0,
        help="top positive LIME percentage used for localization DSC (default: 20)",
    )
    parser.add_argument(
        "--lime_samples", type=int, default=1000,
        help="number of perturbed samples used by LIME (default: 1000)",
    )
    parser.add_argument(
        "--max_images", type=int, default=0,
        help="number of randomly selected masked images to evaluate; 0 evaluates every available image",
    )
    parser.add_argument(
        "--save_every", type=int, default=10,
        help="save partial CSV results after this many evaluated images (default: 10)",
    )
    return parser.parse_args()


def classification_logits(output):
    if isinstance(output, dict):
        return output["classification"]
    if isinstance(output, tuple):
        return output[1]
    raise RuntimeError("Multitask model must return classification logits.")


def image_files(images_dir):
    allowed = {".jpg", ".jpeg", ".png"}
    return sorted(
        path for path in glob(os.path.join(images_dir, "*"))
        if os.path.isfile(path) and os.path.splitext(path)[1].lower() in allowed
    )


def find_ground_truth_mask(image_path, params):
    image_stem = os.path.splitext(os.path.basename(image_path))[0]
    mask_name = f"{image_stem}_segmentation.png"
    candidates = [
        os.path.join(params["dataset_path"], "multitask", "test", "masks", mask_name),
        os.path.join(params["dataset_path"], "segmentation", "test", "masks", mask_name),
    ]
    mask_path = next((path for path in candidates if os.path.exists(path)), None)
    return load_mask(mask_path, params["resize_shape"]) if mask_path else None


def main():
    args = parse_args()
    if args.dataset != "ISIC-2018":
        raise RuntimeError("Only ISIC-2018 is configured for this evaluator.")
    if not 0 < args.top_percent <= 100:
        raise ValueError("--top_percent must be greater than 0 and at most 100")
    if args.max_images < 0 or args.save_every < 1:
        raise ValueError("--max_images must be non-negative and --save_every must be at least 1")

    params = params_ISIC_2018.copy()
    params.update({
        "dataset_name": args.dataset,
        "dataset_path": os.path.join("./datasets", args.dataset),
        "model_name": args.model,
        "pretrain": args.pretrain_weight,
        "dimension": args.dimension,
        "scaling_version": args.scaling_version,
        "cls_head_variant": args.cls_head_variant,
        "seg_guided_cls": args.seg_guided_cls,
        "segmentation": True,
        "classification": True,
        "seg_classes": 2,
        "cls_classes": 7,
    })
    utils.reproducibility(params["seed"], params["deterministic"], params["benchmark"])
    device = torch.device("cuda:0" if params["cuda"] and torch.cuda.is_available() else "cpu")
    params["device"] = device

    model = models.get_model(params)
    checkpoint = torch.load(args.pretrain_weight, map_location=device, weights_only=False)
    model.load_state_dict(extract_model_state(checkpoint), strict=True)
    model.to(device).eval()

    paths = image_files(args.images_dir)
    if not paths:
        raise RuntimeError(f"No image files found in: {args.images_dir}")
    if args.max_images and args.max_images < len(paths):
        generator = np.random.default_rng(params["seed"])
        selected_indices = generator.choice(len(paths), size=args.max_images, replace=False)
        paths = [paths[index] for index in sorted(selected_indices)]

    lime = LIME(
        model,
        normalize_means=params["normalize_means"],
        normalize_stds=params["normalize_stds"],
        style="original",
        num_samples=args.lime_samples,
    )
    rows = []
    skipped = 0
    tag = args.output_tag or args.model
    output_dir = os.path.join("inference_outputs", "explainability_evaluation", tag)
    os.makedirs(output_dir, exist_ok=True)
    per_image_path = os.path.join(output_dir, "lime_per_image_metrics.csv")
    summary_path = os.path.join(output_dir, "lime_summary_metrics.csv")

    def save_results():
        """Persist completed rows so an interrupted overnight run keeps its progress."""
        if not rows:
            return
        results = pd.DataFrame(rows)
        results.to_csv(per_image_path, index=False)
        results[["localization_dsc", "pointing_game", "local_surrogate_r2"]].agg(
            ["mean", "std", "count"]
        ).round(4).to_csv(summary_path)

    for number, image_path in enumerate(paths, start=1):
        gt_mask = find_ground_truth_mask(image_path, params)
        if gt_mask is None:
            skipped += 1
            continue

        image = load_image(image_path, params).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities = F.softmax(classification_logits(model(image)), dim=1)[0]
        predicted_class = int(probabilities.argmax())
        lime_map = lime(image, target_class=predicted_class)
        metrics = explanation_localization_metrics(
            lime_map, gt_mask.squeeze().numpy(), args.top_percent
        )
        image_stem = os.path.splitext(os.path.basename(image_path))[0]
        rows.append({
            "image": image_stem,
            "method": "LIME",
            "top_percent": args.top_percent,
            "predicted_class": predicted_class,
            "localization_dsc": metrics["localization_dsc"],
            "pointing_game": metrics["pointing_game"],
            "local_surrogate_r2": lime.local_score,
            "lime_samples": args.lime_samples,
            "reference": "ground_truth_mask",
        })
        print(f"[{number}/{len(paths)}] {image_stem}")
        if len(rows) % args.save_every == 0:
            save_results()

    if not rows:
        raise RuntimeError("No matching ground-truth masks were found. Localization metrics require masks.")

    save_results()
    results = pd.DataFrame(rows)
    summary = results[["localization_dsc", "pointing_game", "local_surrogate_r2"]].agg(
        ["mean", "std", "count"]
    ).round(4)

    print(f"\nImages evaluated: {len(results)} | skipped without masks: {skipped}")
    print("\nLIME localization summary")
    print(summary.to_string())
    print(f"\nSaved per-image metrics: {per_image_path}")
    print(f"Saved averaged metrics: {summary_path}")


if __name__ == "__main__":
    main()