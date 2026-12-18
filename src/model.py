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


def unfreeze_layers(model, name="resnet18", layer_name="layer4"):
    """
    Unfreezes the last backbone block for fine-tuning (layer4 for ResNet18,
    features[14:] for MobileNetV2). Only the last block is unfrozen so its
    task-specific features can adapt without overfitting the small dataset.
    Pair this with a lower LR on the backbone than the head (see train.py).

    Args:
        model: The model to partially unfreeze
        name: Model architecture name
        layer_name: Which layer to unfreeze (default "layer4" for ResNet18)
    """
    if name == "resnet18":
        target_layer = getattr(model, layer_name, None)
        if target_layer is None:
            raise ValueError(f"Layer '{layer_name}' not found in model")

        for param in target_layer.parameters():
            param.requires_grad = True

    elif name == "mobilenetv2":
        for param in model.features[14:].parameters():
            param.requires_grad = True

    print(f"Unfroze {layer_name} for fine-tuning")
    trainable, total = count_parameters(model)
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")


def count_parameters(model):
    """
    Counts trainable and total parameters in a model.

    Returns:
        tuple of (trainable_params, total_params)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
