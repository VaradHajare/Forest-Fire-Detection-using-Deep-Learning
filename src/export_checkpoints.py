"""
Exports inference-only model checkpoints (optimizer state stripped) to
models/release/ and optionally uploads them to the Hugging Face Hub repo used
by Streamlit Community Cloud.

Usage:
    python src/export_checkpoints.py
    python src/export_checkpoints.py --upload
"""

import argparse
from pathlib import Path
import torch

HF_MODEL_REPO = "VaradHajare/forest-fire-detection-models"

CHECKPOINT_FILES = [
    "baseline_cnn_best.pth",
    "improved_cnn_best.pth",
    "mobilenetv2_frozen_best.pth",
    "resnet18_frozen_best.pth",
    "resnet18_finetuned_best.pth",
]


def strip_checkpoint(src_path: Path, dst_path: Path):
    """Copies only weights and inference metadata, dropping optimizer state."""
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
    slim = {
        "model_state_dict": ckpt["model_state_dict"],
        "model_name": ckpt.get("model_name"),
        "epoch": ckpt.get("epoch"),
        "val_loss": ckpt.get("val_loss"),
        "val_acc": ckpt.get("val_acc"),
        "image_size": ckpt.get("image_size", 224),
        "temperature": float(ckpt.get("temperature", 1.0)),
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, dst_path)
    src_mb = src_path.stat().st_size / (1024 * 1024)
    dst_mb = dst_path.stat().st_size / (1024 * 1024)
    return src_mb, dst_mb


def main():
    parser = argparse.ArgumentParser(description="Strip optimizer state and optionally upload checkpoints")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--out-dir", type=str, default="models/release")
    parser.add_argument("--upload", action="store_true", help="Upload stripped checkpoints to Hugging Face Hub")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of checkpoint filenames")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    targets = args.only if args.only else CHECKPOINT_FILES

    exported = []
    print(f"{'Checkpoint':<32} {'Original MB':<13} {'Stripped MB':<13}")
    print("-" * 60)
    for fname in targets:
        src = models_dir / fname
        if not src.exists():
            print(f"Skipping {fname}: not found")
            continue
        dst = out_dir / fname
        src_mb, dst_mb = strip_checkpoint(src, dst)
        exported.append((fname, dst))
        print(f"{fname:<32} {src_mb:<13.2f} {dst_mb:<13.2f}")

    if args.upload and exported:
        from huggingface_hub import HfApi
        api = HfApi()
        print(f"\nUploading {len(exported)} checkpoint(s) to {HF_MODEL_REPO}...")
        for fname, dst in exported:
            api.upload_file(
                path_or_fileobj=str(dst),
                path_in_repo=fname,
                repo_id=HF_MODEL_REPO,
                repo_type="model",
                commit_message=f"Update {fname} (inference-only, calibrated)",
            )
            print(f"  Uploaded {fname}")


if __name__ == "__main__":
    main()
