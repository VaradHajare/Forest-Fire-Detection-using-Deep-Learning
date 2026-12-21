"""
Training loop: per-epoch train/validate, warmup + cosine LR scheduling, early
stopping, best-checkpoint saving, and JSON history logging.

Recipe details that matter on a ~1900-image dataset:
- Label smoothing on the training loss stops the model from driving logits to
  extremes on the easy majority of images, which generalizes better and gives
  less overconfident probabilities. Validation uses plain cross-entropy so the
  checkpoint is selected on true (unsmoothed) loss.
- Frozen backbone layers keep their BatchNorm layers in eval mode. Otherwise
  model.train() silently overwrites the ImageNet running statistics with
  augmented-batch statistics, so the "frozen" backbone is not actually frozen.
- Mixed precision (AMP) on CUDA roughly halves memory and speeds up training.

Transfer learning runs in two stages: (1) freeze the backbone and train only the
new head at lr=1e-3; (2) optionally unfreeze the last block and continue at a
lower backbone lr (1e-4) than the head (1e-3) so pretrained features survive.
"""

import os
import sys
import json
import math
import random
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add src/ to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dataset import get_dataloaders
from model import get_transfer_model, BaselineCNN, ImprovedCNN, unfreeze_layers, get_head, count_parameters


def set_seed(seed):
    """Seeds python, numpy and torch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_train_mode(model):
    """
    model.train(), except BatchNorm layers whose parameters are all frozen stay in
    eval mode so their pretrained running statistics are left untouched.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters())
            if params and not any(p.requires_grad for p in params):
                module.eval()


def apply_mixup_or_cutmix(images, labels, mixup_alpha=0.3, cutmix_alpha=1.0):
    """
    Randomly blends two training samples via MixUp or CutMix to prevent small-dataset
    overfitting and suppress overconfident false positives on warm-lit backgrounds.
    """
    batch_size = images.size(0)
    perm = torch.randperm(batch_size, device=images.device)
    targets_a, targets_b = labels, labels[perm]

    if random.random() < 0.5:
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        mixed = lam * images + (1.0 - lam) * images[perm]
    else:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        _, _, h, w = images.shape
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_ratio)
        cut_h = int(h * cut_ratio)
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        x1, x2 = np.clip(cx - cut_w // 2, 0, w), np.clip(cx + cut_w // 2, 0, w)
        y1, y2 = np.clip(cy - cut_h // 2, 0, h), np.clip(cy + cut_h // 2, 0, h)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))

    return mixed, targets_a, targets_b, float(lam)


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, mix_prob=0.0):
    """
    Trains the model for one epoch.

    Args:
        model: The neural network
        loader: Training DataLoader
        criterion: Loss function
        optimizer: Optimizer (e.g., AdamW)
        device: torch.device (cuda or cpu)
        scaler: Optional torch.amp.GradScaler; enables mixed precision when given
        mix_prob: Probability of applying MixUp/CutMix to a batch

    Returns:
        tuple of (average_loss, accuracy) for this epoch
    """
    set_train_mode(model)

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        use_mix = mix_prob > 0.0 and random.random() < mix_prob

        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            if use_mix:
                mixed_imgs, y_a, y_b, lam = apply_mixup_or_cutmix(images, labels)
                outputs = model(mixed_imgs)
                loss = lam * criterion(outputs, y_a) + (1.0 - lam) * criterion(outputs, y_b)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        if use_mix:
            primary = y_a if lam >= 0.5 else y_b
            correct += (predicted == primary).sum().item()
        else:
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    """
    Evaluates the model on validation/test data.

    Args:
        model: The neural network
        loader: Validation/test DataLoader
        criterion: Loss function
        device: torch.device

    Returns:
        tuple of (average_loss, accuracy)
    """
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Validating", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


class EarlyStopping:
    """Stops training when validation loss hasn't improved for `patience` epochs."""

    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"\nEarly stopping triggered after {self.counter} epochs without improvement")


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=25,
    learning_rate=1e-3,
    weight_decay=1e-4,
    patience=10,
    save_dir="models",
    model_name="model",
    device=None,
    param_groups=None,
    image_size=224,
    label_smoothing=0.1,
    warmup_epochs=2,
    mix_prob=0.0,
):
    """
    Full training loop with validation, scheduling, early stopping, and checkpointing.

    Args:
        model: The neural network to train
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        num_epochs: Maximum number of training epochs
        learning_rate: Initial learning rate
        weight_decay: L2 regularization strength (penalizes large weights)
        patience: Early stopping patience
        save_dir: Directory to save model checkpoints
        model_name: Name prefix for saved files
        device: torch.device (auto-detected if None)
        param_groups: Optional list of parameter groups with different learning rates
                     for differential fine-tuning.
        image_size: Input resolution; stored in the checkpoint so inference matches.
        label_smoothing: Label smoothing for the training loss (0 disables it).
        warmup_epochs: Epochs of linear LR warmup before the cosine decay.

    Returns:
        dict containing training history (losses, accuracies per epoch)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # param_groups is set for stage-2 fine-tuning (differential LRs); otherwise
    # train only the parameters left unfrozen by get_transfer_model.
    if param_groups:
        optimizer = optim.AdamW(param_groups, weight_decay=weight_decay)
    else:
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=learning_rate,
            weight_decay=weight_decay
        )

    # Linear warmup (a fresh head's large early gradients would otherwise disturb
    # pretrained weights), then cosine decay to ~0 by the final epoch.
    def lr_factor(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / max(1, num_epochs - warmup_epochs)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    early_stopping = EarlyStopping(patience=patience)

    # Training history for plotting
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch + 1}/{num_epochs} (lr: {current_lr:.2e})")
        print("-" * 50)

        # Training phase
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, mix_prob=mix_prob
        )

        # Validation phase
        val_loss, val_acc = validate(model, val_loader, val_criterion, device)

        scheduler.step()

        # Log metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "model_name": model_name,
                "image_size": image_size,
            }
            torch.save(checkpoint, save_path / f"{model_name}_best.pth")
            print(f"  ** Saved best model (val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f})")

        # Check early stopping
        early_stopping(val_loss)
        if early_stopping.should_stop:
            break

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed / 60:.1f} minutes")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    # Save training history
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    history_file = results_dir / f"{model_name}_history.json"
    with open(history_file, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_file}")

    return history


def plot_training_curves(history, save_path="results/training_curves.png", title="Training Curves"):
    """Plots train/val loss and accuracy curves side by side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=3)
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{title} - Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy curves
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc", markersize=3)
    ax2.plot(epochs, history["val_acc"], "r-o", label="Val Acc", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{title} - Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


def main():
    """Main entry point for training from command line."""
    import argparse

    parser = argparse.ArgumentParser(description="Train fire detection model")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["baseline", "improved", "resnet18", "mobilenetv2"],
                        help="Model architecture to train")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Root data directory with train/val/test splits")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=25,
                        help="Maximum number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience")
    parser.add_argument("--fine-tune", action="store_true",
                        help="Fine-tune backbone (unfreeze the last --unfreeze-blocks stages)")
    parser.add_argument("--unfreeze-blocks", type=int, default=2,
                        help="Number of backbone stages to unfreeze when fine-tuning")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume from (for fine-tuning)")
    parser.add_argument("--image-size", type=int, default=224,
                        help="Input resolution (higher keeps small/distant fires visible)")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="Label smoothing for the training loss (0 disables)")
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="AdamW weight decay (defaults to 1e-2 for custom CNNs, 1e-4 for transfer)")
    parser.add_argument("--mix-prob", type=float, default=None,
                        help="MixUp/CutMix probability per batch (defaults to 0.5 for custom CNNs, 0 for transfer)")
    parser.add_argument("--num-workers", type=int, default=2,
                        help="DataLoader worker processes per split (lower uses less RAM)")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Override the checkpoint/results name (e.g. for experiments)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    args = parser.parse_args()
    set_seed(args.seed)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    print("\nLoading data...")
    (train_loader, val_loader, test_loader), class_names = get_dataloaders(
        args.data_dir, batch_size=args.batch_size, image_size=args.image_size,
        num_workers=args.num_workers,
    )

    # Create model
    param_groups = None

    print(f"\nCreating model: {args.model}")
    if args.model == "baseline":
        model = BaselineCNN(num_classes=2)
        model_name = "baseline_cnn"
    elif args.model == "improved":
        model = ImprovedCNN(num_classes=2)
        model_name = "improved_cnn"
    else:
        if args.fine_tune and args.checkpoint:
            # Load the head-trained model and unfreeze backbone layers
            model = get_transfer_model(args.model, num_classes=2, freeze_backbone=True)
            checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            unfreeze_layers(model, name=args.model, num_blocks=args.unfreeze_blocks)
            model_name = f"{args.model}_finetuned"

            # Differential learning rates: the pretrained backbone moves 10x
            # slower than the head so its ImageNet features are adapted, not erased.
            head_params = list(get_head(model, args.model).parameters())
            head_ids = {id(p) for p in head_params}
            backbone_params = [p for p in model.parameters()
                               if p.requires_grad and id(p) not in head_ids]
            param_groups = [
                {"params": backbone_params, "lr": args.lr * 0.1},
                {"params": head_params, "lr": args.lr},
            ]
        else:
            model = get_transfer_model(args.model, num_classes=2, freeze_backbone=True)
            model_name = f"{args.model}_frozen"

    if args.run_name:
        model_name = args.run_name

    trainable, total = count_parameters(model)
    print(f"Parameters: {trainable:,} trainable / {total:,} total")

    weight_decay = args.weight_decay
    if weight_decay is None:
        weight_decay = 1e-2 if args.model in ("baseline", "improved") else 1e-4

    mix_prob = args.mix_prob
    if mix_prob is None:
        mix_prob = 0.5 if args.model in ("baseline", "improved") else 0.0

    # Train
    print(f"\nStarting training: {model_name} (weight_decay={weight_decay}, mix_prob={mix_prob})")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=weight_decay,
        patience=args.patience,
        model_name=model_name,
        device=device,
        param_groups=param_groups,
        image_size=args.image_size,
        label_smoothing=args.label_smoothing,
        mix_prob=mix_prob,
    )

    # Plot curves
    plot_training_curves(history, save_path=f"results/{model_name}_curves.png", title=model_name)

    print(f"\nTraining complete! Model saved to models/{model_name}_best.pth")
    print(f"Training curves saved to results/{model_name}_curves.png")


if __name__ == "__main__":
    main()
