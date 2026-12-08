"""ISIC adapter for the MT-TransUNet authors' model code.

Source: https://github.com/JingyeChen/MT-TransUNet, commit
a42e4d61a9f39fd2496e11eb1ddcd4af15ab0a31 (Apache-2.0).
The vendored network files in mt_transunet_author are unmodified. This adapter
changes only the diagnosis head from three to seven classes and converts the
authors' five-output forward result to the local trainer's two-output format.
It does not load the authors' ImageNet-21k ViT initialization: the local
comparison trains all models from scratch. This differs from their protocol.
"""

import copy

from torch import nn

from .mt_transunet_author.vit_seg_modeling_combine import VisionTransformer
from .mt_transunet_author.vit_seg_configs import get_r50_b16_config


class MTTransUNet(nn.Module):
    def __init__(self, in_channels=3, seg_out_channels=2, cls_out_channels=7, img_size=224):
        super().__init__()
        if in_channels != 3 or seg_out_channels != 2 or img_size % 16:
            raise ValueError("MTTransUNet requires RGB input, two mask logits, and image size divisible by 16")
        config = copy.deepcopy(get_r50_b16_config())
        config.patches.grid = (img_size // 16, img_size // 16)
        config.n_classes = seg_out_channels
        self.author_model = VisionTransformer(config, img_size=img_size, num_classes=seg_out_channels)
        self.author_model.head = nn.Linear(config.hidden_size, cls_out_channels)

    def forward(self, images):
        mask_logits, _, class_logits, _, _ = self.author_model(images)
        return {"segmentation": mask_logits, "classification": class_logits}