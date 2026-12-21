"""
Mine hard cases out of the existing splits.

When you can't source new adversarial images, the honest alternative is to find
the ones the models already struggle with. This runs every available checkpoint
over the chosen split(s) and selects the images that are genuinely hard:

    misclassified      - the model ensemble predicts the wrong class
    model_disagreement - the models don't agree with each other
    low_margin         - all agree and correct, but ensemble P(fire) sits near 0.5

Selected images are copied into data/hard_cases/<true_label>/<category>/ so
src/hard_eval.py can score and visualize them.

Note: this mines from the same splits used to report accuracy, so the resulting
numbers are a qualitative failure gallery, not an independent benchmark. It
answers "where does the model wobble on the data we have", not "how does it
generalize to new data".

Usage:
    python src/mine_hard_cases.py --splits test
    python src/mine_hard_cases.py --splits test val train --per-class 25
"""

import sys
import shutil
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from predict import load_model, predict_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MINED_CATEGORIES = ("misclassified", "model_disagreement", "low_margin")

# filename substring -> architecture name expected by load_model
CHECKPOINT_MODELS = {
    "baseline": "baseline",
    "improved": "improved",
    "resnet18": "resnet18",
    "mobilenetv2": "mobilenetv2",
}


def discover_models(models_dir, device):
    """Loads every checkpoint in models_dir whose name maps to a known architecture."""
    loaded = []
    for ckpt in sorted(Path(models_dir).glob("*.pth")):
        name = next((arch for key, arch in CHECKPOINT_MODELS.items() if key in ckpt.name.lower()), None)
        if name is None:
            continue
        loaded.append((name, load_model(str(ckpt), name, device=device)))
        print(f"  loaded {name} <- {ckpt.name}")
    return loaded


def score_image(models, path, device):
    """Returns (ensemble_prob_fire, disagreement) across all loaded models."""
    fire_probs, preds = [], []
    for _, model in models:
        pred, _, probs = predict_image(model, path, device)
        fire_probs.append(probs["fire"])
        preds.append(pred)
    disagreement = len(set(preds)) > 1
    return float(np.mean(fire_probs)), disagreement


def categorize(correct, disagreement):
    if not correct:
        return "misclassified"
    if disagreement:
        return "model_disagreement"
    return "low_margin"


def clear_mined(root):
    """Removes previously mined categories, leaving any hand-added folders intact."""
    for label in ("fire", "nofire"):
        for cat in MINED_CATEGORIES:
            d = Path(root) / label / cat
            if d.exists():
                shutil.rmtree(d)


def main():
    import argparse
    import torch

    parser = argparse.ArgumentParser(description="Mine hard cases from existing splits")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--splits", nargs="+", default=["test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--out", type=str, default="data/hard_cases")
    parser.add_argument("--per-class", type=int, default=20,
                        help="Max images to keep per true class")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading models on {device}...")
    models = discover_models(args.models_dir, device)
    if not models:
        print("No usable checkpoints found. Train a model first.")
        return

    # Collect candidates with a hardness score.
    candidates = []
    for split in args.splits:
        for true_label in ("fire", "nofire"):
            class_dir = Path(args.data_dir) / split / true_label
            if not class_dir.exists():
                continue
            for img in sorted(class_dir.iterdir()):
                if img.suffix.lower() not in IMAGE_EXTS:
                    continue
                prob_fire, disagreement = score_image(models, str(img), device)
                ens_pred = "fire" if prob_fire >= 0.5 else "nofire"
                correct = ens_pred == true_label
                margin = abs(prob_fire - 0.5)  # 0 = maximally uncertain
                # Errors dominate, then disagreement, then low margin.
                hardness = (0 if correct else 10) + (1 - 2 * margin) + (0.5 if disagreement else 0)
                candidates.append({
                    "path": str(img), "true_label": true_label, "split": split,
                    "correct": correct, "disagreement": disagreement,
                    "category": categorize(correct, disagreement), "hardness": hardness,
                })

    clear_mined(args.out)

    # Keep the hardest per class, and skip trivially-easy images (nothing notable).
    counts = {}
    for true_label in ("fire", "nofire"):
        pool = [c for c in candidates if c["true_label"] == true_label]
        pool = [c for c in pool if not c["correct"] or c["disagreement"] or abs(c["hardness"]) > 0.7]
        pool.sort(key=lambda c: c["hardness"], reverse=True)
        for c in pool[:args.per_class]:
            dest = Path(args.out) / true_label / c["category"]
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(c["path"], dest / f"{c['split']}_{Path(c['path']).name}")
            counts[(true_label, c["category"])] = counts.get((true_label, c["category"]), 0) + 1

    print(f"\nMined from splits: {', '.join(args.splits)}  (models: {len(models)})")
    total = 0
    for (label, cat), n in sorted(counts.items()):
        print(f"  {label:<7} {cat:<20} {n}")
        total += n
    print(f"  total: {total}")
    if total == 0:
        print("  (the models agree and are confident on every image in these splits)")
    print(f"\nNow run: python src/hard_eval.py --model mobilenetv2 "
          f"--checkpoint models/mobilenetv2_frozen_best.pth --gradcam")


if __name__ == "__main__":
    main()
