"""Measure LiSA-Net-MT and MTUNet++ complexity before a scaling experiment.

Run from the Model directory: python misc/check_lisanetmt_scales.py
Optional backward check: python misc/check_lisanetmt_scales.py --smoke_backward
Uses the same 224x224 RGB input and THOP FLOP convention as the thesis tables.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from thop import profile

from lib.models.LiSANetMT import LiSANetMT
from lib.models.MTUNetPlusPlus import MTUNetPlusPlus


def check_backward(model, scale):
    """One synthetic multi-task step; no dataset or checkpoint is changed."""
    model.train()
    model.zero_grad(set_to_none=True)
    outputs = model(torch.randn(1, 3, 224, 224))
    seg_target = torch.zeros(1, 224, 224, dtype=torch.long)
    cls_target = torch.tensor([0], dtype=torch.long)
    loss = 0.5 * torch.nn.functional.cross_entropy(outputs["segmentation"], seg_target)
    loss += 0.5 * torch.nn.functional.cross_entropy(outputs["classification"], cls_target)
    loss.backward()
    if not torch.isfinite(loss):
        raise RuntimeError(f"{scale}: non-finite loss")
    for head_name, head in (("segmentation", model.out_conv),
                            ("classification", model.classifier_fc)):
        grads = [p.grad for p in head.parameters()]
        if not grads or any(grad is None or not torch.isfinite(grad).all() for grad in grads):
            raise RuntimeError(f"{scale}: missing or non-finite {head_name} gradients")
    print(f"{scale}: backward check passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke_backward", action="store_true",
                        help="run one synthetic forward/backward step for light and heavy LiSA-Net-MT")
    args = parser.parse_args()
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
        if args.smoke_backward and scale != "BASIC":
            check_backward(model, scale)

    mtunet = MTUNetPlusPlus(spatial_dims=2, in_channels=3, out_channels=1, n_classes=7).eval()
    with torch.no_grad():
        outputs = mtunet(x)
    assert outputs["segmentation"].shape == (1, 2, 224, 224)
    assert outputs["classification"].shape == (1, 7)
    flops, _ = profile(mtunet, inputs=(x,), verbose=False)
    params = sum(p.numel() for p in mtunet.parameters())
    print(f"MTUNetPlusPlus: {params / 1e6:.4f}M params, {flops / 1e9:.4f} GFLOPs")


if __name__ == "__main__":
    main()
