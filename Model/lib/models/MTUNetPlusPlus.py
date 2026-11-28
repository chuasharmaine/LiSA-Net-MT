"""Aumente-Maestro et al. MTUNetPlusPlus architecture (Apache-2.0).

Source: https://github.com/caumente/multi_task_breast_cancer/blob/main/src/models/multitask/MTUNetPlusPlus.py
The network layers and forward path follow the authors' implementation. The final
output adapter only converts its one-logit binary mask and tuple output to the
two-logit/dictionary interface required by this project's ISIC trainer.
"""

import torch
from torch import nn
from monai.networks.layers.factories import Conv
from monai.networks.nets.basic_unet import Down, TwoConv, UpCat
from monai.utils import ensure_tuple_rep


class MTUNetPlusPlus(nn.Module):
    def __init__(self, spatial_dims=2, in_channels=3, out_channels=1,
                 n_classes=7, features=(24, 48, 96, 192, 384, 24),
                 deep_supervision=False,
                 act=("LeakyReLU", {"negative_slope": 0.1, "inplace": True}),
                 norm=("instance", {"affine": True}), bias=True,
                 dropout=0.0, upsample="deconv"):
        super().__init__()
        if spatial_dims != 2 or deep_supervision:
            raise ValueError("The ISIC adapter supports 2D without deep supervision")
        fea = ensure_tuple_rep(features, 6)
        self.conv_0_0 = TwoConv(spatial_dims, in_channels, fea[0], act, norm, bias, dropout)
        self.conv_1_0 = Down(spatial_dims, fea[0], fea[1], act, norm, bias, dropout)
        self.conv_2_0 = Down(spatial_dims, fea[1], fea[2], act, norm, bias, dropout)
        self.conv_3_0 = Down(spatial_dims, fea[2], fea[3], act, norm, bias, dropout)
        self.conv_4_0 = Down(spatial_dims, fea[3], fea[4], act, norm, bias, dropout)
        self.upcat_0_1 = UpCat(spatial_dims, fea[1], fea[0], fea[0], act, norm, bias, dropout, upsample, halves=False)
        self.upcat_1_1 = UpCat(spatial_dims, fea[2], fea[1], fea[1], act, norm, bias, dropout, upsample)
        self.upcat_2_1 = UpCat(spatial_dims, fea[3], fea[2], fea[2], act, norm, bias, dropout, upsample)
        self.upcat_3_1 = UpCat(spatial_dims, fea[4], fea[3], fea[3], act, norm, bias, dropout, upsample)
        self.upcat_0_2 = UpCat(spatial_dims, fea[1], fea[0]*2, fea[0], act, norm, bias, dropout, upsample, halves=False)
        self.upcat_1_2 = UpCat(spatial_dims, fea[2], fea[1]*2, fea[1], act, norm, bias, dropout, upsample)
        self.upcat_2_2 = UpCat(spatial_dims, fea[3], fea[2]*2, fea[2], act, norm, bias, dropout, upsample)
        self.upcat_0_3 = UpCat(spatial_dims, fea[1], fea[0]*3, fea[0], act, norm, bias, dropout, upsample, halves=False)
        self.upcat_1_3 = UpCat(spatial_dims, fea[2], fea[1]*3, fea[1], act, norm, bias, dropout, upsample)
        self.upcat_0_4 = UpCat(spatial_dims, fea[1], fea[0]*4, fea[5], act, norm, bias, dropout, upsample, halves=False)
        self.final_conv_0_1 = Conv["conv", spatial_dims](fea[0], out_channels, kernel_size=1)
        self.final_conv_0_2 = Conv["conv", spatial_dims](fea[0], out_channels, kernel_size=1)
        self.final_conv_0_3 = Conv["conv", spatial_dims](fea[0], out_channels, kernel_size=1)
        self.final_conv_0_4 = Conv["conv", spatial_dims](fea[5], out_channels, kernel_size=1)
        self.process_level_3 = Down(spatial_dims, fea[3], fea[4], act, norm, bias, dropout)
        self.classifier = nn.Sequential(
            TwoConv(spatial_dims, fea[4]*3, 512, act, norm, bias, dropout),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 256),
            nn.ReLU(), nn.Linear(256, n_classes))

    def forward(self, x):
        x_0_0 = self.conv_0_0(x)
        x_1_0 = self.conv_1_0(x_0_0)
        x_0_1 = self.upcat_0_1(x_1_0, x_0_0)
        x_2_0 = self.conv_2_0(x_1_0)
        x_1_1 = self.upcat_1_1(x_2_0, x_1_0)
        x_0_2 = self.upcat_0_2(x_1_1, torch.cat([x_0_0, x_0_1], dim=1))
        x_3_0 = self.conv_3_0(x_2_0)
        x_2_1 = self.upcat_2_1(x_3_0, x_2_0)
        x_1_2 = self.upcat_1_2(x_2_1, torch.cat([x_1_0, x_1_1], dim=1))
        x_0_3 = self.upcat_0_3(x_1_2, torch.cat([x_0_0, x_0_1, x_0_2], dim=1))
        x_4_0 = self.conv_4_0(x_3_0)
        x_3_1 = self.upcat_3_1(x_4_0, x_3_0)
        x_2_2 = self.upcat_2_2(x_3_1, torch.cat([x_2_0, x_2_1], dim=1))
        x_1_3 = self.upcat_1_3(x_2_2, torch.cat([x_1_0, x_1_1, x_1_2], dim=1))
        x_0_4 = self.upcat_0_4(x_1_3, torch.cat([x_0_0, x_0_1, x_0_2, x_0_3], dim=1))
        # The original forward computes all four segmentation heads, even when
        # only the final head is returned; keep that computation here.
        _ = self.final_conv_0_1(x_0_1)
        _ = self.final_conv_0_2(x_0_2)
        _ = self.final_conv_0_3(x_0_3)
        mask_logit = self.final_conv_0_4(x_0_4)
        fused = torch.cat([self.process_level_3(x_3_0), x_4_0,
                           self.process_level_3(x_3_1)], dim=1)
        predicted_class = self.classifier(fused)
        # CE over [0, lesion_logit] is equivalent to BCEWithLogits on lesion_logit.
        seg_logits = torch.cat([torch.zeros_like(mask_logit), mask_logit], dim=1)
        return {"segmentation": seg_logits, "classification": predicted_class}
