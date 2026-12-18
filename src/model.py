"""
Model definitions: a from-scratch BaselineCNN and ImprovedCNN, plus ResNet18/
MobileNetV2 transfer-learning setups (frozen ImageNet backbone + new binary head,
with an optional fine-tuning path that unfreezes the last block).
"""

import torch
import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """3-block CNN trained from scratch. The from-scratch lower bound (~94.8%)."""

    def __init__(self, num_classes=2):
        super(BaselineCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1: 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # AdaptiveAvgPool -> 1x1 keeps the head input-size agnostic.
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


class ImprovedCNN(nn.Module):
    """
    5-block CNN with VGG-style double convolutions in the deeper blocks and
    stronger regularization. Pushes from-scratch performance to ~95.8%.
    """
    def __init__(self, num_classes=2):
        super(ImprovedCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1: 32 filters
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 64 filters
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 128 filters
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: 256 filters
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 5: 512 filters
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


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
    probs = torch.softmax(model(images), dim=1)
    if tta:
        flipped = torch.softmax(model(torch.flip(images, dims=[3])), dim=1)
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
