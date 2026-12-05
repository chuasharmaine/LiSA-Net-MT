"""Measure LiSA-Net-MT size before starting a scaling experiment.

Run from the Model directory: python misc/check_lisanetmt_scales.py
Uses the same 224x224 RGB input and THOP FLOP convention as the thesis tables.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from thop import profile

from lib.models.LiSANetMT import LiSANetMT


def main():
    x = torch.zeros(1, 3, 224, 224)
    for scale in ("BASIC_LIGHT", "BASIC", "BASIC_HEAVY"):
        model = LiSANetMT(
            in_channels=3,
            seg_out_channels=2,
            cls_out_channels=7,
            dim="2d",
            scaling_version=scale,
            segmentation=True,
            classification=True,
            cls_head_variant="baseline",
        ).eval()
        with torch.no_grad():
            outputs = model(x)
        assert outputs["segmentation"].shape == (1, 2, 224, 224), scale
        assert outputs["classification"].shape == (1, 7), scale
        flops, _ = profile(model, inputs=(x,), verbose=False)
        params = sum(p.numel() for p in model.parameters())
        print(f"{scale}: {params / 1e6:.4f}M params, {flops / 1e9:.4f} GFLOPs")


if __name__ == "__main__":
    main()
