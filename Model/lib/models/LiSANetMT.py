# -*- encoding: utf-8 -*-
"""
@author   :   andredalwin (LiSA-Net) + chuasharmaine (LiSA-Net-MT)
@Contact  :   sharmainechua134@gmail.com
@DateTime :   2026/02/25
@Version  :   2.0
"""
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../"))

import torch
import torch.nn as nn

from lib.models.modules.LiSAConvBlock import ConvBlock
from lib.models.modules.LiSALocalPMFSBlock import DownSampleWithLocalPMFSBlock
from lib.models.modules.LiSAGlobalPMFSBlock import GlobalPMFSBlock_AP_Separate
from lib.models.modules.LiSASEBlock import SEBlock


class LightweightFeatureProjection(nn.Module):
    """Align one encoder scale before spatial multiscale fusion."""

    def __init__(self, in_channels, out_channels, dim):
        super().__init__()
        conv = nn.Conv3d if dim == "3d" else nn.Conv2d
        norm = nn.BatchNorm3d if dim == "3d" else nn.BatchNorm2d
        self.block = nn.Sequential(
            conv(in_channels, out_channels, kernel_size=1, bias=False),
            norm(out_channels),
            nn.SiLU(inplace=True),
            conv(out_channels, out_channels, kernel_size=3, padding=1,
                 groups=out_channels, bias=False),
            norm(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LiSANetMT(nn.Module):
    def __init__(self, in_channels=1, seg_out_channels=2, cls_out_channels=7, dim="3d", scaling_version="TINY",
                 basic_module=DownSampleWithLocalPMFSBlock, global_module=GlobalPMFSBlock_AP_Separate,
                 segmentation=True, classification=True, seg_guided_cls=False, cls_head_variant="baseline"):
        super(LiSANetMT, self).__init__()
        
        self.segmentation = segmentation
        self.classification = classification
        self.scaling_version = scaling_version
        self.dim = dim
        # toggle:
        #  - False for normal multitask (default)
        #  - True for segmentation-guided classification
        self.seg_guided_cls = seg_guided_cls 
        self.cls_head_variant = cls_head_variant

        basic_family = {
            # Same BASIC encoder/decoder topology; only capacity changes.
            "BASIC_LIGHT": ([16, 32, 48], [16, 32, 48], [3, 6, 6], 48),
            "BASIC": ([24, 48, 64], [24, 48, 64], [5, 10, 10], 64),
            "BASIC_HEAVY": ([32, 64, 96], [32, 64, 96], [7, 14, 14], 96),
        }
        self.basic_family = scaling_version in basic_family
        if self.basic_family:
            base_channels, skip_channels, units, pmfs_ch = basic_family[scaling_version]
        elif scaling_version == "SMALL":
            base_channels = [24, 24, 24]
            skip_channels = [12, 24, 24]
            units = [5, 10, 10]
            pmfs_ch = 48
        elif scaling_version == "TINY":
            base_channels = [24, 24, 24]
            skip_channels = [12, 24, 24]
            units = [3, 5, 5]
            pmfs_ch = 48
        else:
            raise RuntimeError(f"{scaling_version} scaling version is not available")

        if dim == "3d":
            upsample_mode = 'trilinear'
            self.classifier_pool = nn.AdaptiveAvgPool3d(1)
        elif dim == "2d":
            upsample_mode = 'bilinear'
            self.classifier_pool = nn.AdaptiveAvgPool2d(1)
        else:
            raise RuntimeError(f"{dim} dimension is error")
        
        kernel_sizes = [5, 3, 3]
        growth_rates = [4, 8, 16]
        downsample_channels = [base_channels[i] + units[i] * growth_rates[i] for i in range(len(base_channels))]

        cls_head_variants = {
            "baseline", "larger_mlp", "avgmax", "multiscale", "multiscale_larger",
            "projected_fusion", "projected_fusion_se", "lesion_fusion"
        }
        if cls_head_variant not in cls_head_variants:
            raise ValueError(f"Unknown classification head '{cls_head_variant}'. ")

        self.down_convs = nn.ModuleList()
        for i in range(3):
            self.down_convs.append(
                basic_module(
                    in_channel=(in_channels if i == 0 else downsample_channels[i - 1]),
                    base_channel=base_channels[i],
                    kernel_size=kernel_sizes[i],
                    skip_channel=skip_channels[i],
                    unit=units[i],
                    growth_rate=growth_rates[i],
                    downsample=True,
                    skip=((i < 2) if self.basic_family else True),
                    dim=dim
                )
            )

        self.Global = global_module(
            in_channels=downsample_channels,
            max_pool_kernels=[4, 2, 1],
            ch=pmfs_ch,
            ch_k=pmfs_ch,
            ch_v=pmfs_ch,
            br=3,
            dim=dim
        )

        if self.basic_family:
            self.up2 = torch.nn.Upsample(scale_factor=2, mode=upsample_mode)
            self.up_conv2 = basic_module(in_channel=downsample_channels[2] + skip_channels[1],
                                         base_channel=base_channels[1],
                                         kernel_size=3,
                                         unit=units[1],
                                         growth_rate=growth_rates[1],
                                         downsample=False,
                                         skip=False,
                                         dim=dim)

            self.up1 = torch.nn.Upsample(scale_factor=2, mode=upsample_mode)
            self.up_conv1 = basic_module(in_channel=downsample_channels[1] + skip_channels[0],
                                         base_channel=base_channels[0],
                                         kernel_size=3,
                                         unit=units[0],
                                         growth_rate=growth_rates[0],
                                         downsample=False,
                                         skip=False,
                                         dim=dim)
        else:
            self.bottle_conv = ConvBlock(
                in_channel=downsample_channels[2] + skip_channels[2],
                out_channel=skip_channels[2],
                kernel_size=3,
                stride=1,
                batch_norm=True,
                preactivation=True,
                dim=dim,
                use_se=True
            )

            self.upsample_1 = torch.nn.Upsample(scale_factor=2, mode=upsample_mode)
            self.upsample_2 = torch.nn.Upsample(scale_factor=4, mode=upsample_mode)

        if self.segmentation and seg_out_channels is not None:
            self.out_conv = ConvBlock(
                in_channel=(downsample_channels[0] if self.basic_family else sum(skip_channels)),
                out_channel=seg_out_channels,
                kernel_size=3,
                stride=1,
                batch_norm=True,
                preactivation=True,
                dim=dim
            )
            self.upsample_out = torch.nn.Upsample(scale_factor=2, mode=upsample_mode)
        else:
            self.out_conv = None
            self.upsample_out = None

        if self.classification:
            projected_variants = {"projected_fusion", "projected_fusion_se", "lesion_fusion"}
            self.projected_cls_head = cls_head_variant in projected_variants
            final_channels = downsample_channels[-1]
            if self.seg_guided_cls and not self.projected_cls_head:
                if not self.segmentation or seg_out_channels is None:
                    raise ValueError("seg_guided_cls requires segmentation=True and seg_out_channels.")
                final_channels += seg_out_channels

            if self.projected_cls_head:
                fusion_channels = 64
                fused_channels = 96
                self.cls_projections = nn.ModuleList([
                    LightweightFeatureProjection(channels, fusion_channels, dim)
                    for channels in downsample_channels
                ])
                conv = nn.Conv3d if dim == "3d" else nn.Conv2d
                norm = nn.BatchNorm3d if dim == "3d" else nn.BatchNorm2d
                self.cls_fusion = nn.Sequential(
                    conv(fusion_channels * 3, fused_channels, kernel_size=1, bias=False),
                    norm(fused_channels),
                    nn.SiLU(inplace=True),
                    conv(fused_channels, fused_channels, kernel_size=3, padding=1,
                         groups=fused_channels, bias=False),
                    norm(fused_channels),
                    nn.SiLU(inplace=True),
                )
                self.cls_se = (
                    SEBlock(fused_channels, reduction=8, dim=dim)
                    if cls_head_variant in {"projected_fusion_se", "lesion_fusion"}
                    else nn.Identity()
                )
                cls_in_channels = fused_channels * (2 if cls_head_variant == "lesion_fusion" else 1)
            else:
                self.cls_projections = None
                self.cls_fusion = None
                self.cls_se = SEBlock(final_channels, reduction=8, dim=dim)

            if cls_head_variant == "avgmax":
                cls_in_channels = final_channels * 2
            elif cls_head_variant in {"multiscale", "multiscale_larger"}:
                cls_in_channels = downsample_channels[0] + downsample_channels[1] + final_channels
            elif not self.projected_cls_head:
                cls_in_channels = final_channels

            # classification-head variant: capacity and feature pooling
            #  - baseline uses final-feature GAP and the original one-hidden-layer MLP
            #  - larger_mlp adds capacity without changing the pooled features
            #  - avgmax combines final-feature global average and maximum pooling
            #  - multiscale pools early, middle, and attended final features
            #  - multiscale_larger combines multiscale pooling with the larger MLP
            if cls_head_variant in {"larger_mlp", "multiscale_larger"}:
                self.classifier_fc = nn.Sequential(
                    nn.Linear(cls_in_channels, 512),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),
                    nn.Linear(512, 256),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),
                    nn.Linear(256, cls_out_channels)
                )
            else:
                self.classifier_fc = nn.Sequential(
                    nn.Linear(cls_in_channels, cls_in_channels // 2),
                    nn.ReLU(inplace=True),
                    nn.Dropout(0.3),
                    nn.Linear(cls_in_channels // 2, cls_out_channels)
                )
        else:
            self.projected_cls_head = False
            self.cls_projections = None
            self.cls_fusion = None
            self.cls_se = None
            self.classifier_fc = None

    def forward(self, x):
        outputs = {}
        
        if self.basic_family:
            x1, x1_skip = self.down_convs[0](x)
            x2, x2_skip = self.down_convs[1](x1)
            x3 = self.down_convs[2](x2)

            features = self.Global([x1, x2, x3])

            if self.segmentation:
                d2 = self.up2(features)
                d2 = torch.cat((x2_skip, d2), dim=1)
                d2 = self.up_conv2(d2)

                d1 = self.up1(d2)
                d1 = torch.cat((x1_skip, d1), dim=1)
                d1 = self.up_conv1(d1)

                if self.segmentation and self.out_conv is not None:
                    seg_out = self.out_conv(d1)
                    seg_out = self.upsample_out(seg_out)

                    outputs["segmentation"] = seg_out

        else:
            x1, x1_skip = self.down_convs[0](x)
            x2, x2_skip = self.down_convs[1](x1)
            x3, x3_skip = self.down_convs[2](x2)

            features = self.Global([x1, x2, x3])

            if self.segmentation:            
                x3_skip = self.bottle_conv(torch.cat([features, x3_skip], dim=1))
                x2_skip = self.upsample_1(x2_skip)
                x3_skip = self.upsample_2(x3_skip)

                seg_out = self.out_conv(torch.cat([x1_skip, x2_skip, x3_skip], dim=1))
                seg_out = self.upsample_out(seg_out)

                outputs["segmentation"] = seg_out

        if self.classification and self.classifier_fc is not None:
            cls_features = features

            if self.projected_cls_head:
                # align the encoder scales at the smallest spatial size and then fuse them before discarding spatial information
                #  - more efficient alternative than original multiscale fusion (upsampled all features to the largest spatial size)
                target_size = x3.shape[2:]
                projected = []
                for projection, feature in zip(self.cls_projections, (x1, x2, x3)):
                    feature = projection(feature)
                    if feature.shape[2:] != target_size:
                        feature = nn.functional.interpolate(
                            feature,
                            size=target_size,
                            mode='trilinear' if self.dim == '3d' else 'bilinear',
                            align_corners=False,
                        )
                    projected.append(feature)
                cls_features = self.cls_fusion(torch.cat(projected, dim=1))

                # the lesion foreground is added to the fused features to softly emphasize the lesion region for classification
                # - more efficient alternative than original segmentation-guided classification (upsampled segmentation output concatenated with the fused features)
                if self.seg_guided_cls and "segmentation" in outputs:
                    lesion_probability = torch.softmax(outputs["segmentation"], dim=1)[:, 1:2]
                    lesion_probability = nn.functional.interpolate(
                        lesion_probability,
                        size=target_size,
                        mode='trilinear' if self.dim == '3d' else 'bilinear',
                        align_corners=False,
                    )
                    cls_features = cls_features * (1.0 + lesion_probability)

            # segmentation-guided classification
            #  - with the shared features, segmentation output is provided as additional information to the classifier
            #  - this works by resizing the predicted logits and concatenating them with the shared features
            #  - afterwards, the combined features are passed through SE, GAP, and the classification MLP
            if self.seg_guided_cls and not self.projected_cls_head and "segmentation" in outputs:
                # resize the segmentation output to match the feature map
                seg_out = outputs["segmentation"]
                seg_resized = nn.functional.interpolate(
                    seg_out, 
                    size=features.shape[2:], 
                    mode='trilinear' if self.dim=='3d' else 'bilinear',
                    align_corners=False
                )
                cls_features = torch.cat([features, seg_resized], dim=1)

            cls_features = self.cls_se(cls_features)
            #  avgmax pools the final features using both global average and maximum pooling then concatenates them
            if self.cls_head_variant in {"avgmax", "lesion_fusion"}:
                cls_avg = torch.flatten(self.classifier_pool(cls_features), 1)
                spatial_dims = tuple(range(2, cls_features.ndim))
                cls_max = torch.amax(cls_features, dim=spatial_dims)
                cls_features = torch.cat([cls_avg, cls_max], dim=1)
            # multiscale and multiscale_larger pool early, middle, and attended final features
            elif self.cls_head_variant in {"multiscale", "multiscale_larger"}:
                cls_features = torch.cat([
                    torch.flatten(self.classifier_pool(x1), 1),
                    torch.flatten(self.classifier_pool(x2), 1),
                    torch.flatten(self.classifier_pool(cls_features), 1)
                ], dim=1)
            #  baseline and larger_mlp use only the final features with global average pooling
            else:
                cls_features = self.classifier_pool(cls_features)
                cls_features = torch.flatten(cls_features, 1)
            cls_out = self.classifier_fc(cls_features)
            outputs["classification"] = cls_out

        if len(outputs) == 1:
            return list(outputs.values())[0]
        return outputs

if __name__ == '__main__':
    from thop import profile

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    dummy_inputs = {
        "2d": torch.randn((1, 3, 224, 224)).to(device),
        "3d": torch.randn((1, 1, 160, 160, 96)).to(device)
    }

    dims = ["3d", "2d"]
    in_channels = {"2d": 3, "3d": 1}

    for dim in dims:
        x = dummy_inputs[dim]

        # Multitask model
        model_mt = LiSANetMT(
            in_channels=in_channels[dim],
            seg_out_channels=2,
            cls_out_channels=7,
            dim=dim,
            scaling_version="BASIC",
            segmentation=True,
            classification=True
        ).to(device)
        flops_mt, params_mt = profile(model_mt, inputs=(x,), verbose=False)
        print(f"\n{dim.upper()} - MULTITASK (seg + cls)")
        print(f"Params: {count_parameters(model_mt):.4f} M | FLOPs: {flops_mt/1e9:.4f} G")

        # Segmentation only
        model_seg = LiSANetMT(
            in_channels=in_channels[dim],
            seg_out_channels=2,
            cls_out_channels=7,
            dim=dim,
            scaling_version="BASIC",
            segmentation=True,
            classification=False
        ).to(device)
        flops_seg, params_seg = profile(model_seg, inputs=(x,), verbose=False)
        print(f"\n{dim.upper()} - SEGMENTATION ONLY")
        print(f"Params: {count_parameters(model_seg):.4f} M | FLOPs: {flops_seg/1e9:.4f} G")

        # Classification only
        model_cls = LiSANetMT(
            in_channels=in_channels[dim],
            seg_out_channels=2,
            cls_out_channels=7,
            dim=dim,
            scaling_version="BASIC",
            segmentation=False,
            classification=True
        ).to(device)
        flops_cls, params_cls = profile(model_cls, inputs=(x,), verbose=False)
        print(f"\n{dim.upper()} - CLASSIFICATION ONLY")
        print(f"Params: {count_parameters(model_cls):.4f} M | FLOPs: {flops_cls/1e9:.4f} G")
