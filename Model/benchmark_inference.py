"""Benchmark forward-pass inference speed on one consistent device.

This script measures model computation only: it uses a fixed 224 x 224 tensor
and excludes image loading, report generation, and explainability methods.
Run every model with the same device, batch size, warm-up count, and repeats.
"""

import argparse
import csv
import os
import statistics
import time

import torch

from inference import extract_model_state, params_ISIC_2018
from lib import models, utils


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark multitask-model forward-pass speed.")
    parser.add_argument("--model", required=True, choices=["LiSANetMT", "BreastCancerMT"],
                        help="Single-checkpoint models only; adapted MB-DCNN uses its separate three-stage runner.")
    parser.add_argument("--pretrain_weight", required=True, help="Path to the selected model checkpoint.")
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--dimension", default="2d")
    parser.add_argument("--scaling_version", default="BASIC")
    parser.add_argument(
        "--cls_head_variant",
        default="baseline",
        choices=[
            "baseline", "larger_mlp", "avgmax", "multiscale",
            "multiscale_larger", "projected_fusion", "projected_fusion_se",
            "lesion_fusion",
        ],
    )
    parser.add_argument("--seg_guided_cls", action="store_true")
    parser.add_argument(
        "--output_csv",
        default="inference_outputs/inference_speed_benchmark.csv",
        help="CSV to create or append.",
    )
    return parser.parse_args()


def choose_device(requested):
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        for name in ("mps", "cuda", "cpu"):
            if available[name]:
                return torch.device(name)
    if not available[requested]:
        raise RuntimeError(f"Requested device '{requested}' is not available.")
    return torch.device(requested)


def synchronize(device):
    """Ensure asynchronous MPS/CUDA work has finished before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main():
    args = parse_args()
    if args.batch_size < 1 or args.warmup < 0 or args.repeats < 1:
        raise ValueError("--batch_size must be at least 1, --warmup at least 0, and --repeats at least 1.")

    device = choose_device(args.device)
    params = params_ISIC_2018.copy()
    params.update({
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
        "device": device,
    })
    utils.reproducibility(params["seed"], params["deterministic"], params["benchmark"])

    model = models.get_model(params)
    checkpoint = torch.load(args.pretrain_weight, map_location=device, weights_only=False)
    model.load_state_dict(extract_model_state(checkpoint), strict=True)
    model.to(device).eval()

    image = torch.randn(args.batch_size, 3, args.input_size, args.input_size, device=device)
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(image)
        synchronize(device)

        batch_times = []
        for run_index in range(1, args.repeats + 1):
            synchronize(device)
            start = time.perf_counter()
            model(image)
            synchronize(device)
            batch_times.append(time.perf_counter() - start)
            print(f"Timed run [{run_index}/{args.repeats}]", flush=True)

    mean_batch_seconds = statistics.mean(batch_times)
    median_batch_seconds = statistics.median(batch_times)
    mean_latency_ms = 1000 * mean_batch_seconds / args.batch_size
    median_latency_ms = 1000 * median_batch_seconds / args.batch_size
    images_per_second = args.batch_size / mean_batch_seconds

    row = {
        "model": args.model,
        "checkpoint": os.path.normpath(args.pretrain_weight),
        "device": str(device),
        "input_size": f"{args.input_size}x{args.input_size}",
        "batch_size": args.batch_size,
        "warmup_runs": args.warmup,
        "timed_runs": args.repeats,
        "mean_latency_ms_per_image": round(mean_latency_ms, 3),
        "median_latency_ms_per_image": round(median_latency_ms, 3),
        "images_per_second": round(images_per_second, 3),
    }

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    exists = os.path.exists(args.output_csv)
    with open(args.output_csv, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)

    print("\nInference-speed benchmark")
    for label, value in row.items():
        print(f"{label}: {value}")
    print(f"\nSaved: {args.output_csv}")


if __name__ == "__main__":
    main()