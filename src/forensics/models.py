"""Model definitions: small CNN, ImageNet backbones and the CLIP feature extractor."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm


def conv_block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SimpleCNN(nn.Module):
    """Four VGG-style blocks (32-64-128-256 channels), global average pooling,
    dropout and a linear head. ~1.2M parameters.

    stem_stride=2 is used for 224 px inputs so the cost stays small.
    """

    def __init__(self, num_outputs: int = 1, stem_stride: int = 1, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, stem_stride), conv_block(32, 32), nn.MaxPool2d(2),
            conv_block(32, 64), conv_block(64, 64), nn.MaxPool2d(2),
            conv_block(64, 128), conv_block(128, 128), nn.MaxPool2d(2),
            conv_block(128, 256), conv_block(256, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_outputs))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


class Resize(nn.Module):
    """Bilinear upsampling in front of a backbone (used for 32 px CIFAKE)."""

    def __init__(self, model: nn.Module, size: int):
        super().__init__()
        self.model, self.size = model, size

    def forward(self, x):
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.model(x)


def resnet18(num_outputs: int = 1, pretrained: bool = True, dropout: float = 0.0):
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_outputs))
    return m


def efficientnet_b0(num_outputs: int = 1, pretrained: bool = True, dropout: float = 0.2):
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(1280, num_outputs))
    return m


def build_model(name: str, num_outputs: int = 1, pretrained: bool = True, input_size: int | None = None):
    if name == "cnn":
        model = SimpleCNN(num_outputs, stem_stride=2 if (input_size or 32) >= 128 else 1)
    elif name == "resnet18":
        model = resnet18(num_outputs, pretrained)
    elif name == "effnet_b0":
        model = efficientnet_b0(num_outputs, pretrained)
    else:
        raise ValueError(name)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- CLIP
class CLIPEncoder(nn.Module):
    """Frozen CLIP image encoder (open_clip). Returns L2-normalised embeddings."""

    def __init__(self, arch: str = "ViT-B-32", pretrained: str = "openai"):
        super().__init__()
        import open_clip

        # OpenAI CLIP weights were trained with QuickGELU; build the matching activation
        model, _, preprocess = open_clip.create_model_and_transforms(
            arch, pretrained=pretrained, force_quick_gelu=(pretrained == "openai"))
        self.visual = model.visual.eval()
        self.preprocess = preprocess
        for p in self.visual.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        f = self.visual(x)
        return f / f.norm(dim=-1, keepdim=True)
