"""
Zero-shot out-of-distribution (OOD) evaluation on an external wildfire dataset
never seen during DeepFire training, validation, or testing.

Expected folder layout (auto-detected recursively):
    data/ood_external/.../fire/*     (or wildfire / forest_fire)
    data/ood_external/.../nofire/*   (or no_fire / non_fire)

Usage:
    python src/ood_eval.py --dir data/ood_external --dataset-name "Wildfire Detection Image Data (Kaggle)"
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))

from dataset import get_transforms
from evaluate import wilson_interval
from model import predict_proba
from predict import load_model


EVAL_MODELS = [
    ("improved_cnn", "improved", "models/improved_cnn_best.pth"),
    ("baseline_cnn", "baseline", "models/baseline_cnn_best.pth"),
    ("resnet18_finetuned", "resnet18", "models/resnet18_finetuned_best.pth"),
    ("mobilenetv2_frozen", "mobilenetv2", "models/mobilenetv2_frozen_best.pth"),
    ("resnet18_frozen", "resnet18", "models/resnet18_frozen_best.pth"),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _dhash(img: Image.Image) -> tuple:
    arr = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    return tuple((arr[:, 1:] > arr[:, :-1]).flatten().tolist())


def collect_deepfire_hashes(deepfire_root=Path("data")):
    """Collects perceptual hashes of DeepFire train/val/test to prevent OOD leakage."""
    hashes = set()
    for split in ("train", "val", "test"):
        split_dir = deepfire_root / split
        if not split_dir.exists():
            continue
        for p in split_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                try:
                    with Image.open(p) as im:
                        hashes.add(_dhash(im))
                except Exception:
                    continue
    return hashes


def collect_external_images(root: Path, exclude_hashes=None):
    """Finds fire (label 1) and nofire (label 0) images across common folder naming schemes."""
    exclude_hashes = exclude_hashes or set()
    images = []
    labels = []
    skipped_dups = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        parent = p.parent.name.lower().replace("-", "_").replace(" ", "_")
        if parent in {"nofire", "no_fire", "non_fire", "non_fire_images", "normal", "safe"}:
            lbl = 0
        elif parent in {"fire", "fire_images", "wildfire", "forest_fire", "smoke_fire"}:
            lbl = 1
        else:
            continue
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if exclude_hashes and _dhash(rgb) in exclude_hashes:
                    skipped_dups += 1
                    continue
            images.append(p)
            labels.append(lbl)
        except Exception:
            continue
    return images, np.array(labels, dtype=np.int32), skipped_dups


def score_model(model, paths, device, batch_size=32):
    transform = get_transforms("test", getattr(model, "image_size", 224))
    probs_fire = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            batch = torch.stack([transform(im) for im in imgs]).to(device)
            probs = predict_proba(model, batch, tta=True)
            probs_fire.append(probs[:, 0].cpu().numpy())  # index 0 = fire
    return np.concatenate(probs_fire, axis=0)


def summarize_probs(y_true_fire, p_fire):
    pred_fire = (p_fire >= 0.5).astype(np.int32)
    correct = int(np.sum(pred_fire == y_true_fire))
    n = int(len(y_true_fire))
    acc = correct / n
    lo, hi = wilson_interval(correct, n)
    tp = int(np.sum((pred_fire == 1) & (y_true_fire == 1)))
    fp = int(np.sum((pred_fire == 1) & (y_true_fire == 0)))
    fn = int(np.sum((pred_fire == 0) & (y_true_fire == 1)))
    tn = int(np.sum((pred_fire == 0) & (y_true_fire == 0)))
    fire_recall = tp / (tp + fn) if (tp + fn) else 0.0
    nofire_spec = tn / (tn + fp) if (tn + fp) else 0.0
    auc = float(roc_auc_score(y_true_fire, p_fire)) if len(np.unique(y_true_fire)) == 2 else None
    return {
        "accuracy": round(acc, 4),
        "accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "roc_auc": round(auc, 4) if auc is not None else None,
        "fire_recall": round(fire_recall, 4),
        "nofire_specificity": round(nofire_spec, 4),
        "false_positives": fp,
        "false_negatives": fn,
    }


def main():
    parser = argparse.ArgumentParser(description="Zero-shot OOD evaluation on external fire dataset")
    parser.add_argument("--dir", type=str, default="data/ood_external")
    parser.add_argument("--dataset-name", type=str, default="External Wildfire Dataset")
    parser.add_argument("--out", type=str, default="results/ood_external_metrics.json")
    args = parser.parse_args()

    root = Path(args.dir)
    deepfire_hashes = collect_deepfire_hashes(Path("data"))
    paths, y_true_fire, skipped_dups = collect_external_images(root, exclude_hashes=deepfire_hashes)
    if len(paths) == 0:
        print(f"No labeled fire/nofire images found under {root}")
        return
    if skipped_dups:
        print(f"Filtered out {skipped_dups} perceptual duplicate(s) overlapping DeepFire.")

    n_fire = int(np.sum(y_true_fire == 1))
    n_nofire = int(np.sum(y_true_fire == 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Zero-shot OOD evaluation on {args.dataset_name}: n={len(paths)} (fire={n_fire}, nofire={n_nofire}) on {device}\n")

    out = {
        "dataset_name": args.dataset_name,
        "n_total": int(len(paths)),
        "n_fire": n_fire,
        "n_nofire": n_nofire,
        "models": {},
    }

    per_model_probs = {}
    print(f"{'Model':<28} {'Acc':<8} {'95% CI':<17} {'AUC':<8} {'Fire Rec':<10} {'NoFire Spec':<12}")
    print("-" * 86)

    for key, arch, ckpt_rel in EVAL_MODELS:
        ckpt_path = Path(ckpt_rel)
        if not ckpt_path.exists():
            continue
        model = load_model(str(ckpt_path), arch, device=device)
        p_fire = score_model(model, paths, device)
        per_model_probs[key] = p_fire
        stats = summarize_probs(y_true_fire, p_fire)
        out["models"][key] = stats
        lo, hi = stats["accuracy_ci95"]
        print(
            f"{key:<28} {stats['accuracy']:<8.4f} [{lo:.3f}, {hi:.3f}]   "
            f"{stats['roc_auc']:<8.4f} {stats['fire_recall']:<10.4f} {stats['nofire_specificity']:<12.4f}"
        )

    if "improved_cnn" in per_model_probs and "resnet18_finetuned" in per_model_probs:
        ens_p = 0.5 * (per_model_probs["improved_cnn"] + per_model_probs["resnet18_finetuned"])
        stats = summarize_probs(y_true_fire, ens_p)
        out["models"]["ensemble_custom_pretrained"] = stats
        lo, hi = stats["accuracy_ci95"]
        print(
            f"{'ensemble_custom_pretrained':<28} {stats['accuracy']:<8.4f} [{lo:.3f}, {hi:.3f}]   "
            f"{stats['roc_auc']:<8.4f} {stats['fire_recall']:<10.4f} {stats['nofire_specificity']:<12.4f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved zero-shot OOD metrics to {out_path}")


if __name__ == "__main__":
    main()
