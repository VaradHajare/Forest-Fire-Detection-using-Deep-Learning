"""
Post-hoc Temperature Scaling calibration fitted strictly on the validation set.

Dividing logits by a learned scalar temperature T > 0 preserves accuracy and
ROC-AUC while aligning predicted probabilities with true empirical frequencies
(reducing Expected Calibration Error and Brier score).

Usage:
    python src/calibrate.py
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parent))

from dataset import get_dataloaders
from predict import load_model


CALIBRATE_MODELS = [
    ("baseline_cnn", "baseline", "models/baseline_cnn_best.pth"),
    ("improved_cnn", "improved", "models/improved_cnn_best.pth"),
    ("resnet18_finetuned", "resnet18", "models/resnet18_finetuned_best.pth"),
    ("mobilenetv2_frozen", "mobilenetv2", "models/mobilenetv2_frozen_best.pth"),
    ("resnet18_frozen", "resnet18", "models/resnet18_frozen_best.pth"),
]


def fit_temperature(model, val_loader, device):
    """Finds optimal scalar temperature T > 0 minimizing validation NLL (with TTA logits)."""
    model.eval()
    logits_list = []
    labels_list = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            # Average logits across original and horizontally flipped image to match TTA
            logits = 0.5 * (model(images) + model(torch.flip(images, dims=[3])))
            logits_list.append(logits.cpu())
            labels_list.append(labels.cpu())

    all_logits = torch.cat(logits_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)

    nll = nn.CrossEntropyLoss()
    before_nll = float(nll(all_logits, all_labels).item())

    # Optimize log_temperature so T = exp(log_T) stays strictly positive
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 4.0)
        loss = nll(all_logits / temp, all_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    best_temp = float(torch.exp(log_temp).clamp(0.25, 4.0).item())
    after_nll = float(nll(all_logits / best_temp, all_labels).item())
    return best_temp, before_nll, after_nll


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (_, val_loader, _), _ = get_dataloaders("data", batch_size=32, num_workers=0, image_size=224)

    print(f"\nFitting validation temperature scaling on {device}...")
    print(f"{'Model':<22} {'T':<8} {'Val NLL before':<16} {'Val NLL after':<16}")
    print("-" * 64)

    for name, arch, ckpt_rel in CALIBRATE_MODELS:
        ckpt_path = Path(ckpt_rel)
        if not ckpt_path.exists():
            print(f"Skipping {name}: {ckpt_path} not found")
            continue

        model = load_model(str(ckpt_path), arch, device=device)
        best_temp, before_nll, after_nll = fit_temperature(model, val_loader, device)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt["temperature"] = round(best_temp, 4)
        torch.save(ckpt, ckpt_path)

        print(f"{name:<22} {best_temp:<8.4f} {before_nll:<16.4f} {after_nll:<16.4f}")


if __name__ == "__main__":
    main()
