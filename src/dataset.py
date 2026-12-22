"""
Dataset utilities for the Forest Fire Detection project.

Handles data splitting, transforms/augmentation, and DataLoader creation.
Uses torchvision.datasets.ImageFolder for directory-based image loading.
"""

import os
import shutil
import random
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ImageNet channel stats. Pretrained backbones expect inputs normalized this way,
# so we apply the same normalization to the from-scratch models for consistency.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomWhiteBalance:
    """
    Applies a symmetric warm (golden-hour / sunset) or cool (dusk / overcast)
    white-balance gain shift. Forces the model to ignore global orange/amber
    lighting casts and focus on flame edges and smoke texture.
    """

    def __init__(self, p=0.40):
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img

        arr = np.asarray(img, dtype=np.float32) / 255.0
        shift = random.uniform(-0.8, 1.0)
        if shift >= 0:
            # Golden-hour / sunset warm shift
            gains = np.array([
                1.0 + 0.34 * shift,
                1.0 + 0.05 * shift,
                1.0 - 0.38 * shift,
            ], dtype=np.float32)
        else:
            # Cool overcast / twilight blue shift
            s = -shift
            gains = np.array([
                1.0 - 0.22 * s,
                1.0 - 0.04 * s,
                1.0 + 0.24 * s,
            ], dtype=np.float32)

        shifted = np.clip(arr * gains, 0.0, 1.0)
        return Image.fromarray((shifted * 255.0).astype(np.uint8))


class RandomSunGlare:
    """
    Overlays a smooth radial warm golden/white sun-glare gradient onto a training
    image. Applied symmetrically to both classes so the model learns that smooth
    warm sunlight / lens flare is not fire and must rely on flame/smoke texture.
    """

    def __init__(self, p=0.30, intensity_range=(0.20, 0.48)):
        self.p = p
        self.intensity_range = intensity_range

    def __call__(self, img):
        if random.random() >= self.p:
            return img

        arr = np.asarray(img, dtype=np.float32) / 255.0
        h, w = arr.shape[:2]

        cx = random.uniform(0.10, 0.90) * w
        cy = random.uniform(0.05, 0.55) * h
        sigma = random.uniform(0.14, 0.38) * min(h, w)
        strength = random.uniform(*self.intensity_range)

        x = np.arange(w, dtype=np.float32)
        y = np.arange(h, dtype=np.float32)
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        gx = np.exp(-((x - cx) ** 2) * inv_2s2)
        gy = np.exp(-((y - cy) ** 2) * inv_2s2)
        glow = (gy[:, None] * gx[None, :])[..., None]

        # Warm golden-sunlight tint (bright R/G, softer B)
        sun_rgb = np.array([1.0, random.uniform(0.78, 0.94), random.uniform(0.45, 0.75)],
                           dtype=np.float32)
        glare = glow * strength * sun_rgb
        # Screen-style blend keeps details visible while creating realistic glare
        blended = 1.0 - (1.0 - arr) * (1.0 - np.clip(glare, 0.0, 0.95))
        return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8))


def get_transforms(mode="train", image_size=224):
    """
    Transform pipeline for the given mode. Training gets random augmentation to
    fight overfitting; val/test are deterministic for reproducible evaluation.

    Both modes keep (almost) the full frame. A small or distant fire is often a
    few pixels near the edge, and a center crop or aggressive random crop can cut
    it out entirely - which at train time also teaches the model a wrong label.

    Args:
        mode: One of "train", "val", or "test"
        image_size: Target image size (224 for ImageNet-pretrained backbones)

    Returns:
        torchvision.transforms.Compose pipeline
    """
    if mode == "train":
        # Resize slightly larger, then crop: at most ~5% trimmed off each edge.
        pad = image_size // 10
        return transforms.Compose([
            transforms.Resize((image_size + pad, image_size + pad)),
            transforms.RandomCrop(image_size),

            # Horizontal flip only: fire can appear on either side, but never upside down.
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),

            # Symmetric sun-glare, white-balance, and lighting shifts reduce sunlight/sunset false positives.
            RandomSunGlare(p=0.30),
            RandomWhiteBalance(p=0.40),
            transforms.RandomAutocontrast(p=0.20),
            transforms.ColorJitter(
                brightness=0.35,
                contrast=0.35,
                saturation=0.35,
                hue=0.08
            ),

            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.14), value="random"),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def create_data_splits(raw_dir, output_dir, train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Re-splits the DeepFire dataset into stratified 70/15/15 train/val/test sets.

    DeepFire ships an 80/20 Training/Testing split with no validation set, so we
    pool all images and re-split — we need a held-out val set for early stopping
    and to keep the test set clean. Stratification preserves the class balance.

    Args:
        raw_dir: Path to the raw DeepFire dataset (contains Training/ and Testing/ dirs)
        output_dir: Path to write the split data (will create train/, val/, test/ subdirs)
        train_ratio: Fraction of data for training (default 0.70)
        val_ratio: Fraction of data for validation (default 0.15)
        seed: Random seed for reproducibility

    Returns:
        dict with split counts: {"train": N, "val": N, "test": N}
    """
    random.seed(seed)
    np.random.seed(seed)

    test_ratio = 1.0 - train_ratio - val_ratio
    assert test_ratio > 0, "train_ratio + val_ratio must be less than 1.0"

    # Collect all image paths and labels from both Training/ and Testing/ folders
    all_images = []
    all_labels = []

    for split_folder in ["Training", "Testing"]:
        split_path = Path(raw_dir) / split_folder
        if not split_path.exists():
            raise FileNotFoundError(f"Expected folder not found: {split_path}")

        if split_folder == "Training":
            for class_name in ["fire", "nofire"]:
                class_path = split_path / class_name
                if not class_path.exists():
                    raise FileNotFoundError(f"Expected class folder not found: {class_path}")

                for img_file in class_path.iterdir():
                    if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                        all_images.append(str(img_file))
                        all_labels.append(class_name)
        else:
            # Testing folder has images directly, prefixed with 'fire' or 'nofire'
            for img_file in split_path.iterdir():
                if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                    name = img_file.name.lower()
                    if name.startswith("nofire"):
                        all_images.append(str(img_file))
                        all_labels.append("nofire")
                    elif name.startswith("fire"):
                        all_images.append(str(img_file))
                        all_labels.append("fire")

    print(f"Found {len(all_images)} total images")
    print(f"  fire: {all_labels.count('fire')}, nofire: {all_labels.count('nofire')}")

    # Stratified split: first split off test, then split remaining into train/val.
    # Stratification ensures each split has the same fire/nofire ratio as the full dataset.
    train_imgs, temp_imgs, train_lbls, temp_lbls = train_test_split(
        all_images, all_labels,
        test_size=(val_ratio + test_ratio),
        stratify=all_labels,
        random_state=seed
    )

    relative_val = val_ratio / (val_ratio + test_ratio)
    val_imgs, test_imgs, val_lbls, test_lbls = train_test_split(
        temp_imgs, temp_lbls,
        test_size=(1 - relative_val),
        stratify=temp_lbls,
        random_state=seed
    )

    # Copy files into the new directory structure
    splits = {
        "train": (train_imgs, train_lbls),
        "val": (val_imgs, val_lbls),
        "test": (test_imgs, test_lbls),
    }

    counts = {}
    for split_name, (images, labels) in splits.items():
        for img_path, label in zip(images, labels):
            dest_dir = Path(output_dir) / split_name / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / Path(img_path).name

            # Avoid copying if file already exists (idempotent)
            if not dest_file.exists():
                shutil.copy2(img_path, dest_file)

        counts[split_name] = len(images)
        fire_count = labels.count("fire")
        nofire_count = labels.count("nofire")
        print(f"  {split_name}: {len(images)} images (fire: {fire_count}, nofire: {nofire_count})")

    return counts


def get_dataloaders(data_dir, batch_size=32, num_workers=2, image_size=224):
    """
    Creates DataLoaders for train, val, and test splits.

    ImageFolder assigns integer labels by alphabetical folder order, so
    fire=0, nofire=1. Keep this in mind anywhere the positive class matters
    (e.g. ROC-AUC in evaluate.py).

    Args:
        data_dir: Root directory containing train/, val/, test/ subdirectories
        batch_size: Number of images per batch (32 is a good default for ~1900 images)
        num_workers: Number of parallel data loading workers
        image_size: Target image size

    Returns:
        tuple of (train_loader, val_loader, test_loader), class_names list
    """
    data_dir = Path(data_dir)

    # Create datasets with appropriate transforms
    train_dataset = datasets.ImageFolder(
        root=data_dir / "train",
        transform=get_transforms("train", image_size)
    )

    val_dataset = datasets.ImageFolder(
        root=data_dir / "val",
        transform=get_transforms("val", image_size)
    )

    test_dataset = datasets.ImageFolder(
        root=data_dir / "test",
        transform=get_transforms("test", image_size)
    )

    class_names = train_dataset.classes
    print(f"Classes: {class_names}")
    print(f"Class to index mapping: {train_dataset.class_to_idx}")
    print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # shuffle train only; keep val/test order fixed for reproducible evaluation.
    # persistent_workers avoids re-spawning worker processes every epoch, which is
    # slow on Windows (each worker re-imports torch).
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    return (train_loader, val_loader, test_loader), class_names


def verify_images(data_dir):
    """
    Checks for corrupt images that cannot be opened by PIL.

    Args:
        data_dir: Directory to scan recursively for images

    Returns:
        list of paths to corrupt images
    """
    corrupt = []
    data_path = Path(data_dir)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

    for img_path in data_path.rglob("*"):
        if img_path.suffix.lower() in image_extensions:
            try:
                img = Image.open(img_path)
                img.verify()  # Verify the image can be decoded
            except Exception as e:
                print(f"Corrupt image: {img_path} - {e}")
                corrupt.append(str(img_path))

    if corrupt:
        print(f"\nFound {len(corrupt)} corrupt images!")
    else:
        print("All images verified successfully.")

    return corrupt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the forest fire dataset")
    parser.add_argument("--raw-dir", type=str, default="data/raw/forest-fire-dataset",
                        help="Path to the raw DeepFire dataset")
    parser.add_argument("--output-dir", type=str, default="data",
                        help="Output directory for train/val/test splits")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--verify", action="store_true",
                        help="Verify images for corruption before splitting")

    args = parser.parse_args()

    if args.verify:
        print("Verifying images...")
        corrupt = verify_images(args.raw_dir)
        if corrupt:
            print("Remove corrupt images before proceeding.")
            exit(1)

    print("\nCreating data splits...")
    counts = create_data_splits(args.raw_dir, args.output_dir, seed=args.seed)
    print(f"\nDone! Split counts: {counts}")
