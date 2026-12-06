"""Optional ImageNet-initialized teaching model for expression experiments."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ExpressionResNet18(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.network = resnet18(weights=weights)
        self.network.fc = nn.Linear(self.network.fc.in_features, 7)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, gray):
        image = F.interpolate(gray, size=(96, 96), mode="bilinear", align_corners=False)
        image = image.expand(-1, 3, -1, -1)
        return self.network((image - self.mean) / self.std)
