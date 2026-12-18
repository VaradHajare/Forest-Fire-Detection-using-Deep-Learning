"""
Robustness evaluation on curated hard cases.

High accuracy on the random test split says little about the failure modes that
actually matter for fire detection: sunsets read as fire, smoke without visible
flame missed, red foliage or brake lights triggering false alarms. This script
scores a hand-picked folder of such images and reports per-category failure
rates, so "99% on an easy split" can be backed by "and here is where it breaks".

Expected layout (images are gitignored — populate locally):
    data/hard_cases/fire/<category>/*.jpg      # truly fire   (e.g. smoke_only/)
    data/hard_cases/nofire/<category>/*.jpg    # truly no-fire (e.g. sunset/)

Images placed directly under fire/ or nofire/ are grouped as "uncategorized".

Usage:
    python src/hard_eval.py --model mobilenetv2 --checkpoint models/mobilenetv2_frozen_best.pth
    python src/hard_eval.py --model resnet18 --checkpoint models/resnet18_frozen_best.pth --gradcam
"""

import sys
import json
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))

from predict import load_model, predict_image
from evaluate import wilson_interval

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_cases(root):
    """
    Walks the hard-case folder and returns [{path, true_label, category}].

    true_label is the top-level folder (fire/nofire); category is the next
    subfolder, or "uncategorized" for images placed directly under the label.
    """
    root = Path(root)
    cases = []
    for true_label in ("fire", "nofire"):
        label_dir = root / true_label
        if not label_dir.exists():
            continue
        for img in sorted(label_dir.rglob("*")):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = img.relative_to(label_dir)
            category = rel.parts[0] if len(rel.parts) > 1 else "uncategorized"
            cases.append({"path": str(img), "true_label": true_label, "category": category})
    return cases


def evaluate_hard_cases(model, cases, device):
    """Runs inference on each case and annotates it with the prediction in place."""
    for c in cases:
        pred, conf, probs = predict_image(model, c["path"], device)
        c["pred_label"] = pred
        c["confidence"] = conf
        c["prob_fire"] = probs["fire"]
        c["correct"] = pred == c["true_label"]
    return cases


def summarize(cases, save_path="results/hard_cases_metrics.json"):
    """Prints an overall + per-category breakdown and saves it to JSON."""
    n = len(cases)
    correct = sum(c["correct"] for c in cases)
    acc = correct / n
    lo, hi = wilson_interval(correct, n)

    # Fire recall (missed fires are the costly failures) and no-fire specificity.
    fire = [c for c in cases if c["true_label"] == "fire"]
    nofire = [c for c in cases if c["true_label"] == "nofire"]
    fire_recall = (sum(c["correct"] for c in fire) / len(fire)) if fire else None
    nofire_spec = (sum(c["correct"] for c in nofire) / len(nofire)) if nofire else None

    by_cat = defaultdict(list)
    for c in cases:
        by_cat[(c["true_label"], c["category"])].append(c)

    print("\n" + "=" * 72)
    print("HARD-CASE ROBUSTNESS")
    print("=" * 72)
    print(f"Overall accuracy: {acc:.3f}  (95% CI {lo:.3f}-{hi:.3f}, n={n})")
    if fire_recall is not None:
        print(f"Fire recall (missed fires): {fire_recall:.3f}  over {len(fire)} images")
    if nofire_spec is not None:
        print(f"No-fire specificity (false alarms): {nofire_spec:.3f}  over {len(nofire)} images")

    print("\n" + f"{'True':<8} {'Category':<18} {'N':<5} {'Wrong':<7} {'Acc':<7} {'MeanConf(wrong)':<16}")
    print("-" * 72)
    cat_rows = []
    for (label, cat), items in sorted(by_cat.items()):
        wrong = [c for c in items if not c["correct"]]
        cat_acc = 1 - len(wrong) / len(items)
        mean_conf_wrong = float(np.mean([c["confidence"] for c in wrong])) if wrong else 0.0
        print(f"{label:<8} {cat:<18} {len(items):<5} {len(wrong):<7} {cat_acc:<7.3f} "
              f"{(f'{mean_conf_wrong:.3f}' if wrong else '-'):<16}")
        cat_rows.append({
            "true_label": label, "category": cat, "n": len(items),
            "wrong": len(wrong), "accuracy": cat_acc,
            "mean_confidence_when_wrong": mean_conf_wrong,
        })

    metrics = {
        "n": n,
        "accuracy": acc,
        "accuracy_ci95": [lo, hi],
        "fire_recall": fire_recall,
        "nofire_specificity": nofire_spec,
        "by_category": cat_rows,
        "failures": [
            {k: c[k] for k in ("path", "true_label", "category", "pred_label", "confidence")}
            for c in cases if not c["correct"]
        ],
    }

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {save_path}")
    return metrics


def plot_failures(cases, model, model_name, device, save_path="results/hard_cases_failures.png",
                  use_gradcam=False):
    """Montages the misclassified cases (most confident mistakes first)."""
    from PIL import Image

    failures = sorted(
        [c for c in cases if not c["correct"]],
        key=lambda c: c["confidence"], reverse=True,
    )
    if not failures:
        print("No failures on the hard-case set - nothing to plot.")
        return

    if use_gradcam:
        from gradcam import generate_gradcam

    n = len(failures)
    cols = 2 if use_gradcam else 4
    per_item = 2 if use_gradcam else 1
    grid_cols = cols
    grid_rows = (n * per_item + grid_cols - 1) // grid_cols
    fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(4 * grid_cols, 4 * grid_rows))
    axes = np.array(axes).reshape(-1)

    slot = 0
    for c in failures:
        img = Image.open(c["path"]).convert("RGB").resize((224, 224))
        title = (f"true: {c['true_label']} ({c['category']})\n"
                 f"pred: {c['pred_label']} ({c['confidence']:.2f})")
        axes[slot].imshow(img)
        axes[slot].set_title(title, fontsize=9, color="red")
        axes[slot].axis("off")
        slot += 1
        if use_gradcam:
            _, _, overlay, _ = generate_gradcam(model, c["path"], model_name, device)
            axes[slot].imshow(overlay)
            axes[slot].set_title("Grad-CAM", fontsize=9)
            axes[slot].axis("off")
            slot += 1

    for i in range(slot, len(axes)):
        axes[i].axis("off")

    plt.suptitle(f"Hard-case failures ({n}), most confident first", fontsize=14)
    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Failure montage saved to {save_path}")


EMPTY_GUIDE = """\
No hard-case images found under {root}.

Populate it locally (images stay gitignored), then re-run:
    {root}/fire/smoke_only/*.jpg       # fire with smoke but little visible flame
    {root}/fire/distant/*.jpg          # small/distant fires
    {root}/nofire/sunset/*.jpg         # orange/red skies that look like fire
    {root}/nofire/red_foliage/*.jpg    # autumn leaves, red rock
    {root}/nofire/artificial/*.jpg     # brake lights, red signage, lava-like textures

Aim for ~10-15 per category. Even 50 total gives a far more honest picture than
the random test split. See data/hard_cases/README.md for details.
"""


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a model on curated hard cases")
    parser.add_argument("--model", type=str, default="mobilenetv2",
                        choices=["baseline", "improved", "resnet18", "mobilenetv2"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--dir", type=str, default="data/hard_cases")
    parser.add_argument("--gradcam", action="store_true",
                        help="Overlay Grad-CAM on the failure montage")
    args = parser.parse_args()

    root = Path(args.dir)
    (root / "fire").mkdir(parents=True, exist_ok=True)
    (root / "nofire").mkdir(parents=True, exist_ok=True)

    cases = collect_cases(root)
    if not cases:
        print(EMPTY_GUIDE.format(root=root.as_posix()))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} from {args.checkpoint} on {device}...")
    model = load_model(args.checkpoint, args.model, device=device)

    print(f"Scoring {len(cases)} hard-case images...")
    cases = evaluate_hard_cases(model, cases, device)
    summarize(cases)
    plot_failures(cases, model, args.model, device, use_gradcam=args.gradcam)


if __name__ == "__main__":
    main()
