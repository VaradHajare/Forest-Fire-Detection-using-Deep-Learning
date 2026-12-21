"""
Calibration, threshold sweep, and OOD lighting stress test across all 5 models
plus the Custom + Pretrained ensemble (Improved CNN + ResNet18 fine-tuned).

Outputs:
    results/calibration_metrics.json  (ECE, Brier score, threshold sweep per model)
    results/stress_test.json          (False alarm rates under sunlight glare, warm
                                       sunset tint, and fog/haze on unseen nofire images)

Usage:
    python src/stress_test.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from dataset import get_transforms
from model import predict_proba
from predict import load_model


EVAL_MODELS = [
    ("improved_cnn", "improved", "models/improved_cnn_best.pth"),
    ("baseline_cnn", "baseline", "models/baseline_cnn_best.pth"),
    ("resnet18_finetuned", "resnet18", "models/resnet18_finetuned_best.pth"),
    ("mobilenetv2_frozen", "mobilenetv2", "models/mobilenetv2_frozen_best.pth"),
    ("resnet18_frozen", "resnet18", "models/resnet18_frozen_best.pth"),
]


def add_sunlight_glare(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Applies a strong radial golden-white sun glare in the upper half of the frame."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    cx = rng.uniform(0.20, 0.80) * w
    cy = rng.uniform(0.10, 0.45) * h
    sigma = rng.uniform(0.18, 0.34) * min(h, w)
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    glow = (np.exp(-((y - cy) ** 2) * inv_2s2)[:, None] *
            np.exp(-((x - cx) ** 2) * inv_2s2)[None, :])[..., None]
    sun_rgb = np.array([1.0, 0.86, 0.52], dtype=np.float32)
    glare = np.clip(glow * 0.65 * sun_rgb, 0.0, 0.95)
    blended = 1.0 - (1.0 - arr) * (1.0 - glare)
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8))


def add_sunset_warm_cast(img: Image.Image) -> Image.Image:
    """Shifts white balance strongly toward golden-hour / sunset orange."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    gains = np.array([1.30, 1.05, 0.62], dtype=np.float32)
    warm = np.clip(arr * gains, 0.0, 1.0)
    return Image.fromarray((warm * 255.0).astype(np.uint8))


def add_fog_haze(img: Image.Image) -> Image.Image:
    """Blends a light gray-white atmospheric haze veil over the landscape."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    haze = np.array([0.85, 0.86, 0.88], dtype=np.float32)
    blended = arr * 0.65 + haze * 0.35
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8))


def expected_calibration_error(y_true_fire, prob_fire, n_bins=10):
    """Computes Expected Calibration Error (ECE) for binary fire probability."""
    y_true = np.asarray(y_true_fire, dtype=np.float32)
    probs = np.asarray(prob_fire, dtype=np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def threshold_sweep(y_true_fire, prob_fire):
    """Evaluates precision, recall, F1, and false alarms across alert thresholds."""
    y_true = np.asarray(y_true_fire, dtype=np.int32)
    probs = np.asarray(prob_fire, dtype=np.float32)
    rows = []
    for thr in np.round(np.arange(0.10, 0.91, 0.05), 2):
        pred_fire = (probs >= thr).astype(np.int32)
        tp = int(np.sum((pred_fire == 1) & (y_true == 1)))
        fp = int(np.sum((pred_fire == 1) & (y_true == 0)))
        fn = int(np.sum((pred_fire == 0) & (y_true == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "threshold": float(thr),
            "fire_recall": round(rec, 4),
            "fire_precision": round(prec, 4),
            "fire_f1": round(f1, 4),
            "false_positives": fp,
            "false_negatives": fn,
        })
    return rows


def predict_fire_probs(model, pil_images, device, batch_size=32):
    """Returns numpy array of fire probabilities (class 0) for a list of PIL images."""
    transform = get_transforms("test", getattr(model, "image_size", 224))
    probs_out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(pil_images), batch_size):
            batch = torch.stack([transform(im) for im in pil_images[i:i + batch_size]]).to(device)
            probs = predict_proba(model, batch, tta=True)
            probs_out.append(probs[:, 0].cpu().numpy())  # index 0 = fire
    return np.concatenate(probs_out, axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = Path("data/test")
    fire_paths = sorted((test_dir / "fire").glob("*"))
    nofire_paths = sorted((test_dir / "nofire").glob("*"))

    fire_imgs = [Image.open(p).convert("RGB") for p in fire_paths]
    nofire_imgs = [Image.open(p).convert("RGB") for p in nofire_paths]
    all_imgs = fire_imgs + nofire_imgs
    y_true_fire = np.array([1] * len(fire_imgs) + [0] * len(nofire_imgs), dtype=np.int32)

    # Pre-generate deterministic OOD lighting stress sets from unseen nofire images
    rng = np.random.default_rng(42)
    stress_sets = {
        "clean_nofire": nofire_imgs,
        "intense_sunlight_glare": [add_sunlight_glare(im, rng) for im in nofire_imgs],
        "golden_sunset_cast": [add_sunset_warm_cast(im) for im in nofire_imgs],
        "fog_haze": [add_fog_haze(im) for im in nofire_imgs],
    }

    calib_out = {"n_test": len(all_imgs), "models": {}}
    stress_out = {"n_nofire": len(nofire_imgs), "models": {}}

    per_model_clean_probs = {}
    per_model_stress_probs = {cond: {} for cond in stress_sets}

    print(f"Evaluating calibration & OOD stress tests on {device} (n_test={len(all_imgs)}, n_nofire={len(nofire_imgs)})...")
    for key, arch, ckpt_rel in EVAL_MODELS:
        ckpt_path = Path(ckpt_rel)
        if not ckpt_path.exists():
            continue
        model = load_model(str(ckpt_path), arch, device=device)

        clean_probs = predict_fire_probs(model, all_imgs, device)
        per_model_clean_probs[key] = clean_probs

        ece = expected_calibration_error(y_true_fire, clean_probs)
        brier = float(np.mean((clean_probs - y_true_fire) ** 2))
        calib_out["models"][key] = {
            "ece": round(ece, 4),
            "brier_score": round(brier, 4),
            "thresholds": threshold_sweep(y_true_fire, clean_probs),
        }

        stress_scores = {}
        for cond, imgs in stress_sets.items():
            p_fire = predict_fire_probs(model, imgs, device)
            per_model_stress_probs[cond][key] = p_fire
            far = float(np.mean(p_fire >= 0.5))
            stress_scores[cond] = {
                "false_alarm_rate": round(far, 4),
                "false_alarms": int(np.sum(p_fire >= 0.5)),
            }
        stress_out["models"][key] = stress_scores
        print(
            f"  {key:<20} ECE={ece:.4f} Brier={brier:.4f} | "
            f"FAR clean={stress_scores['clean_nofire']['false_alarm_rate']:.1%} "
            f"glare={stress_scores['intense_sunlight_glare']['false_alarm_rate']:.1%} "
            f"sunset={stress_scores['golden_sunset_cast']['false_alarm_rate']:.1%} "
            f"fog={stress_scores['fog_haze']['false_alarm_rate']:.1%}"
        )

    # Add Custom + Pretrained Ensemble (Improved CNN + ResNet18 fine-tuned)
    if "improved_cnn" in per_model_clean_probs and "resnet18_finetuned" in per_model_clean_probs:
        ens_clean = 0.5 * (per_model_clean_probs["improved_cnn"] + per_model_clean_probs["resnet18_finetuned"])
        ens_ece = expected_calibration_error(y_true_fire, ens_clean)
        ens_brier = float(np.mean((ens_clean - y_true_fire) ** 2))
        calib_out["models"]["ensemble_custom_pretrained"] = {
            "ece": round(ens_ece, 4),
            "brier_score": round(ens_brier, 4),
            "thresholds": threshold_sweep(y_true_fire, ens_clean),
        }
        ens_stress = {}
        for cond in stress_sets:
            ens_p = 0.5 * (
                per_model_stress_probs[cond]["improved_cnn"] +
                per_model_stress_probs[cond]["resnet18_finetuned"]
            )
            ens_stress[cond] = {
                "false_alarm_rate": round(float(np.mean(ens_p >= 0.5)), 4),
                "false_alarms": int(np.sum(ens_p >= 0.5)),
            }
        stress_out["models"]["ensemble_custom_pretrained"] = ens_stress
        print(
            f"  {'ensemble (imp+r18)':<20} ECE={ens_ece:.4f} Brier={ens_brier:.4f} | "
            f"FAR clean={ens_stress['clean_nofire']['false_alarm_rate']:.1%} "
            f"glare={ens_stress['intense_sunlight_glare']['false_alarm_rate']:.1%} "
            f"sunset={ens_stress['golden_sunset_cast']['false_alarm_rate']:.1%} "
            f"fog={ens_stress['fog_haze']['false_alarm_rate']:.1%}"
        )

    Path("results/calibration_metrics.json").write_text(json.dumps(calib_out, indent=2))
    Path("results/stress_test.json").write_text(json.dumps(stress_out, indent=2))
    print("\nSaved results/calibration_metrics.json and results/stress_test.json")


if __name__ == "__main__":
    main()
