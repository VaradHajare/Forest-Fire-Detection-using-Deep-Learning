# Deep Learning & Computer Vision Concepts

Technical notes covering the core computer-vision and deep-learning design decisions used in this Forest Fire Detection system.

## 1. Convolutional Neural Networks (CNNs)

In tabular ML, a model reads a flat vector of features. Images are 3D grids of pixels (Width x Height x 3 color channels: Red, Green, Blue), where spatial neighborhoods carry the signal.

CNNs slide small convolutional kernels (3x3 filters) across the image to learn hierarchical features: early layers detect edges and color transitions, while deeper layers combine them into flame structures and turbulent smoke plumes.

## 2. Custom Architectures vs. Transfer Learning

Training a deep CNN from scratch on a small dataset (1,900 images total; 1,329 training images) risks overfitting or latching onto color shortcuts (such as flagging bright sunlight or sunsets as fire).

- **Custom from-scratch CNNs (`src/model.py`)**:
  - **`BaselineCNN`** (2.03M params): 4-stage Residual CNN with Squeeze-and-Excitation (SE) channel attention, spatial `Dropout2d`, and dual global pooling (`AdaptiveAvgPool` + `AdaptiveMaxPool`).
  - **`ImprovedCNN`** (7.93M params): Multi-scale stem (parallel `3x3` + dilated `3x3` convolutions), 4 deep Residual stages with CBAM (channel + spatial attention), spatial `Dropout2d`, and dual pooling at `14x14` final feature resolution.
- **Transfer Learning (`torchvision`)**:
  - **`ResNet18`** and **`MobileNetV2`** start from weights pretrained on 1.2M ImageNet images. Freezing the backbone trains only the 2-class head; stage-2 fine-tuning unfreezes the last two stages of `ResNet18` (`layer3` + `layer4`) at 0.1x the head's learning rate.

## 3. Freezing, Fine-Tuning, and BatchNorm Statistics

Setting `requires_grad = False` stops weights from updating, but BatchNorm layers also track running mean/variance statistics that update whenever `model.train()` is active. `set_train_mode()` in `src/train.py` keeps fully-frozen BatchNorm layers in `eval()` mode so pretrained ImageNet statistics stay intact.

## 4. Data Augmentation & Sunlight / Sunset Robustness

Training uses full-frame preserving augmentations (at most ~5% trimmed per edge so small fires near frame edges are never cropped out):
- Random horizontal flips and +/-15° rotations
- **Symmetric `RandomSunGlare`**: overlays a smooth radial golden-white glow across both classes so the model learns that smooth sun glare is not fire
- **Symmetric `RandomWhiteBalance`**: shifts global color temperature toward golden-hour orange or cool twilight blue across both classes to suppress sunset false positives
- `RandomAutocontrast`, `ColorJitter`, `RandomErasing`, and batch-level **`MixUp` / `CutMix`** (`mix_prob=0.5`)

## 5. Interpretability (Grad-CAM & EigenCAM)

**Grad-CAM** weights the final convolutional feature map (`14x14` for the custom CNNs) by class-score gradients to highlight which pixels drove the prediction. **EigenCAM** uses the first principal component of the activations for sharper, class-agnostic localization maps.

## 6. Calibration, Benchmarking, and Edge Export

- **Label Smoothing (0.1)** + **Post-Hoc Temperature Scaling** (`src/calibrate.py`): Fits a scalar temperature `T` strictly on the held-out validation set (`data/val`) to minimize validation NLL, improving Expected Calibration Error (ECE) without changing test-set accuracy or ROC-AUC.
- **Test-Time Augmentation (TTA)**: Averages predictions across each image and its horizontal mirror (`predict_proba` in `src/model.py`).
- **ONNX & INT8 Quantization (`src/export_onnx.py`)**: Exports models with baked-in temperature scaling to ONNX FP32 and dynamically quantized INT8 for fast CPU/edge inference.
- **Out-of-Distribution (OOD) Evaluation**: Evaluates models both on synthetic lighting stress tests (`src/stress_test.py`) and zero-shot on an external wildfire dataset (`src/ood_eval.py`).
