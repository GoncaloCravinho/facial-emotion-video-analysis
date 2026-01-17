import torch
import torch.nn as nn
from torchvision import models

from src.utils.device import get_device


class EfficientNetEmotion(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        self.backbone = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )

        if freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False

        in_features = self.backbone.classifier[1].in_features

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def create_model(
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    unfreeze_last_n_blocks: int = 2,
):
    device = get_device()

    model = EfficientNetEmotion(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )


    if not freeze_backbone:
        blocks = model.backbone.features
        for block in blocks[-unfreeze_last_n_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    model.to(device)
    return model, device

