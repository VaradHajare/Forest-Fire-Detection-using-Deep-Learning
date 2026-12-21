"""
Automated smoke and contract tests for the Forest Fire Detection pipeline.

Run with:
    pytest -q
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import RandomSunGlare, get_transforms
from gradcam import generate_gradcam, get_target_layer
from model import BaselineCNN, ImprovedCNN, count_parameters, predict_proba
from train import apply_mixup_or_cutmix


@pytest.mark.parametrize("cls,name", [(BaselineCNN, "baseline"), (ImprovedCNN, "improved")])
def test_custom_cnn_forward_and_tta(cls, name):
    model = cls(num_classes=2).eval()
    trainable, total = count_parameters(model)
    assert trainable == total and total > 100_000

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 2)

    probs_tta = predict_proba(model, x, tta=True)
    probs_no_tta = predict_proba(model, x, tta=False)
    assert probs_tta.shape == (2, 2)
    assert probs_no_tta.shape == (2, 2)
    assert torch.allclose(probs_tta.sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(probs_no_tta.sum(dim=1), torch.ones(2), atol=1e-5)

    target_layers = get_target_layer(model, name)
    assert len(target_layers) == 1


@pytest.mark.parametrize("cls,name", [(BaselineCNN, "baseline"), (ImprovedCNN, "improved")])
@pytest.mark.parametrize("method", ["gradcam", "eigencam"])
def test_gradcam_and_eigencam_custom_models(tmp_path, cls, name, method):
    img_path = tmp_path / "sample.jpg"
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    model = cls(num_classes=2).eval()
    rgb, heatmap, overlay, (pred_cls, conf) = generate_gradcam(
        model, str(img_path), model_name=name, device=torch.device("cpu"), method=method
    )
    assert rgb.shape == (224, 224, 3)
    assert heatmap.shape == (224, 224)
    assert overlay.shape == (224, 224, 3)
    assert pred_cls in {"fire", "nofire"}
    assert 0.0 <= conf <= 1.0


def test_random_sun_glare_and_transforms():
    img = Image.fromarray(np.full((224, 224, 3), 80, dtype=np.uint8))
    glare = RandomSunGlare(p=1.0)
    out = glare(img)
    assert isinstance(out, Image.Image)
    assert out.size == (224, 224)
    # Sun glare should brighten the image on average
    assert np.asarray(out).mean() > np.asarray(img).mean()

    for mode in ("train", "val", "test"):
        t = get_transforms(mode, image_size=224)(img)
        assert t.shape == (3, 224, 224)
        assert torch.isfinite(t).all()


def test_mixup_or_cutmix():
    imgs = torch.randn(4, 3, 64, 64)
    labels = torch.tensor([0, 1, 0, 1])
    mixed, y_a, y_b, lam = apply_mixup_or_cutmix(imgs, labels)
    assert mixed.shape == imgs.shape
    assert y_a.shape == labels.shape
    assert y_b.shape == labels.shape
    assert 0.0 <= lam <= 1.0


def test_streamlit_app_parses_cleanly():
    app_path = ROOT / "app" / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert tree is not None
