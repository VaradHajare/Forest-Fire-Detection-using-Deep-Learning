"""
Model definitions: from-scratch BaselineCNN and ImprovedCNN (residual blocks,
channel/spatial attention, multi-scale stem, and dual pooling), plus ResNet18 /
MobileNetV2 transfer-learning setups.
"""

import torch
import torch.nn as nn
from torchvision import models


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial attention)."""

    def __init__(self, channels, reduction=8, spatial_kernel=7):
        super().__init__()
        mid = max(8, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()
        pad = spatial_kernel // 2
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=pad, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        ca = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        x = x * ca
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.spatial(torch.cat([avg_out, max_out], dim=1))
        return x * sa


class ResidualBlock(nn.Module):
    """Residual 3x3 conv block with optional attention (SE or CBAM) and Dropout2d."""

    def __init__(self, in_channels, out_channels, attention=None, dropout2d=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
        self.drop2d = nn.Dropout2d(dropout2d) if dropout2d > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if attention == "se":
            self.attn = SEBlock(out_channels)
        elif attention == "cbam":
            self.attn = CBAMBlock(out_channels)
        else:
            self.attn = nn.Identity()

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop2d(out)
        out = self.bn2(self.conv2(out))
        out = self.attn(out)
        out = self.act(out + self.shortcut(x))
        return out


class MultiScaleStem(nn.Module):
    """
    Parallel local (3x3) and wider-context (dilated 3x3) stem to capture both
    sharp flame-edge flicker and broader smoke/illumination gradients.
    """

    def __init__(self, in_channels=3, out_channels=48):
        super().__init__()
        half = out_channels // 2
        self.branch_local = nn.Sequential(
            nn.Conv2d(in_channels, half, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(half),
            nn.SiLU(inplace=True),
        )
        self.branch_context = nn.Sequential(
            nn.Conv2d(in_channels, half, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(half),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        x = torch.cat([self.branch_local(x), self.branch_context(x)], dim=1)
        return self.fuse(x)


class BaselineCNN(nn.Module):
    """
    Compact 4-stage Residual CNN with Squeeze-and-Excitation (SE) channel attention
    and dual global pooling (Avg + Max) trained from scratch.
    """

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            # Stem: 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Stage 1: 112 -> 56
            ResidualBlock(32, 64, attention="se"),
            nn.MaxPool2d(2, 2),

            # Stage 2: 56 -> 28
            ResidualBlock(64, 128, attention="se"),
            nn.MaxPool2d(2, 2),

            # Stage 3: 28 -> 14
            ResidualBlock(128, 192, attention="se", dropout2d=0.05),
            nn.MaxPool2d(2, 2),

            # Stage 4: 14 -> 14 (high-res final feature map for Grad-CAM)
            ResidualBlock(192, 256, attention="se", dropout2d=0.10),
        )

        # Dual pooling contrasts global scene lighting (Avg) with peak flame signals (Max).
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(0.35),
            nn.Linear(512, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        avg_feat = self.avgpool(x).flatten(1)
        max_feat = self.maxpool(x).flatten(1)
        return self.classifier(torch.cat([avg_feat, max_feat], dim=1))


class ImprovedCNN(nn.Module):
    """
    Multi-scale Residual + CBAM attention CNN with spatial dropout and dual pooling,
    designed from scratch to separate flame/smoke texture from sunlight glare.
    """

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            # Stem: 224 -> 112 (multi-scale 3x3 + dilated 3x3)
            MultiScaleStem(3, 48),

            # Stage 1: 112 -> 56
            ResidualBlock(48, 64, attention="cbam"),
            nn.MaxPool2d(2, 2),

            # Stage 2: 56 -> 28
            ResidualBlock(64, 128, attention="cbam"),
            ResidualBlock(128, 128, attention="cbam"),
            nn.MaxPool2d(2, 2),

            # Stage 3: 28 -> 14
            ResidualBlock(128, 256, attention="cbam", dropout2d=0.10),
            ResidualBlock(256, 256, attention="cbam"),
            nn.MaxPool2d(2, 2),

            # Stage 4: 14 -> 14 (kept at 14x14 for sharp Grad-CAM localization)
            ResidualBlock(256, 384, attention="cbam", dropout2d=0.15),
            ResidualBlock(384, 384, attention="cbam"),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(0.45),
            nn.Linear(768, 192),
            nn.SiLU(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(192, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        avg_feat = self.avgpool(x).flatten(1)
        max_feat = self.maxpool(x).flatten(1)
        return self.classifier(torch.cat([avg_feat, max_feat], dim=1))


def get_transfer_model(name="resnet18", num_classes=2, freeze_backbone=True):
    """
    Loads an ImageNet-pretrained backbone, optionally freezes it, and swaps in a
    fresh 2-class head. With ~1900 images, freezing avoids overfitting the 11M+
    backbone params and trains only the new head.

    Args:
        name: "resnet18" or "mobilenetv2"
        num_classes: Number of output classes (2 for fire/nofire)
        freeze_backbone: If True, freeze all pretrained layers

    Returns:
        Modified model ready for training
    """
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        num_features = model.fc.in_features  # 512 for ResNet18
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes),
        )

    elif name == "mobilenetv2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False

        # MobileNetV2's classifier is Sequential(Dropout, Linear); index [1] is the Linear.
        num_features = model.classifier[1].in_features  # 1280 for MobileNetV2
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes),
        )
    else:
        raise ValueError(f"Unknown model: {name}. Choose 'resnet18' or 'mobilenetv2'.")

    return model


def unfreeze_layers(model, name="resnet18", num_blocks=2):
    """
    Unfreezes the last `num_blocks` backbone stages for fine-tuning. For ResNet18
    a stage is a residual layer (1 -> layer4, 2 -> layer3 + layer4); for
    MobileNetV2 it is a resolution stage (1 -> features[14:], 2 -> features[7:]).
    Early stages hold generic edge/color detectors worth keeping frozen; later
    stages hold the object-level features that benefit from adapting to fire.
    Pair this with a lower LR on the backbone than the head (see train.py).

    Args:
        model: The model to partially unfreeze
        name: Model architecture name
        num_blocks: How many stages to unfreeze, counted from the top
    """
    if name == "resnet18":
        stages = [model.layer1, model.layer2, model.layer3, model.layer4]
    elif name == "mobilenetv2":
        # Stage boundaries where the spatial resolution halves.
        bounds = [0, 2, 4, 7, 14, len(model.features)]
        stages = [model.features[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    else:
        raise ValueError(f"Unknown model: {name}")

    if not 1 <= num_blocks <= len(stages):
        raise ValueError(f"num_blocks must be between 1 and {len(stages)}")

    for stage in stages[-num_blocks:]:
        for param in stage.parameters():
            param.requires_grad = True

    print(f"Unfroze the last {num_blocks} backbone stage(s) for fine-tuning")
    trainable, total = count_parameters(model)
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


def get_head(model, name="resnet18"):
    """Returns the classification head module of a transfer model."""
    return model.fc if name == "resnet18" else model.classifier


def predict_proba(model, images, tta=True):
    """
    Class probabilities for a batch, optionally with test-time augmentation.

    TTA averages the prediction on the image and its horizontal mirror. Fire can
    appear on either side of a frame, so both views are equally valid and
    averaging them smooths out decisions that hinge on one exact pixel layout.

    Args:
        model: Model in eval mode
        images: Normalized batch [N, 3, H, W]
        tta: Average over the horizontally flipped batch as well

    Returns:
        Tensor [N, num_classes] of probabilities
    """
    temp = float(getattr(model, "temperature", 1.0))
    probs = torch.softmax(model(images) / temp, dim=1)
    if tta:
        flipped = torch.softmax(model(torch.flip(images, dims=[3])) / temp, dim=1)
        probs = (probs + flipped) / 2
    return probs


def count_parameters(model):
    """
    Counts trainable and total parameters in a model.

    Returns:
        tuple of (trainable_params, total_params)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
