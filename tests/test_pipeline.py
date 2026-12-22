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

from dataset import RandomSunGlare, RandomWhiteBalance, get_transforms
from export_checkpoints import strip_checkpoint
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

    wb = RandomWhiteBalance(p=1.0)
    out_wb = wb(img)
    assert isinstance(out_wb, Image.Image)
    assert out_wb.size == (224, 224)

    for mode in ("train", "val", "test"):
        t = get_transforms(mode, image_size=224)(img)
        assert t.shape == (3, 224, 224)
        assert torch.isfinite(t).all()


def test_temperature_scaling_and_checkpoint_stripping(tmp_path):
    model = BaselineCNN(num_classes=2).eval()
    x = torch.randn(2, 3, 224, 224)
    model.temperature = 1.0
    p1 = predict_proba(model, x, tta=False)
    model.temperature = 2.0
    p2 = predict_proba(model, x, tta=False)
    # Higher temperature softens probabilities toward uniform 0.5
    assert torch.allclose(p2.sum(dim=1), torch.ones(2), atol=1e-5)
    assert (p2.max(dim=1).values <= p1.max(dim=1).values + 1e-5).all()

    src = tmp_path / "full.pth"
    dst = tmp_path / "slim.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": {"dummy": torch.zeros(10000)},
        "model_name": "baseline_cnn",
        "temperature": 1.25,
    }, src)
    src_mb, dst_mb = strip_checkpoint(src, dst)
    assert dst_mb < src_mb
    loaded = torch.load(dst, map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" not in loaded
    assert loaded["temperature"] == 1.25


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
