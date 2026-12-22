# Forest Fire Detection using Deep Learning

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

![Streamlit UI Screenshot](results/app_screenshot.png?v=2)

This project is a binary image classification system that detects whether a forest or landscape image contains fire.

The goal of this repository is to demonstrate an end-to-end computer vision workflow: data preparation, baseline modeling, transfer learning, comprehensive evaluation, model interpretability, and deployment.

## Key Features & Skills Demonstrated
*   **Custom CNN Architecture Design**: Built models entirely from scratch to establish baselines.
*   **Transfer Learning**: Used ImageNet-pretrained ResNet18 and MobileNetV2 as frozen feature extractors, plus two-stage fine-tuning, for near-perfect accuracy on a small dataset.
*   **Training Recipe**: Label smoothing, linear warmup + cosine LR decay, mixed precision, frozen-BatchNorm handling, and horizontal-flip test-time augmentation.
*   **Data Augmentation**: Used random rotations, light full-frame cropping, and color jittering to prevent overfitting.
*   **Model Interpretability**: Implemented Grad-CAM and EigenCAM to visually explain model predictions.
*   **Interactive UI**: Deployed the model into a real-time Streamlit web application.

## Project Structure

*   `src/`: Core Python modules.
    *   `dataset.py`: Stratified 70/15/15 splits, ImageNet normalization, `RandomSunGlare`, and `RandomWhiteBalance` augmentations.
    *   `model.py`: Custom `BaselineCNN` (Residual + SE) and `ImprovedCNN` (Multi-Scale Residual + CBAM) architectures, transfer learning setups, and temperature-scaled TTA inference.
    *   `train.py`: Training loop with warmup + cosine LR decay, label smoothing, `MixUp`/`CutMix`, mixed precision, and frozen-BatchNorm handling.
    *   `calibrate.py`: Post-hoc temperature scaling fitted strictly on the validation set.
    *   `evaluate.py`: Classification reports, 95% Wilson CIs, confusion matrices, ROC curves, and model comparison charts.
    *   `stress_test.py`: Calibration (ECE / Brier), threshold sweeps, and OOD sunlight/sunset/fog false-alarm stress tests.
    *   `ood_eval.py`: Zero-shot out-of-distribution evaluation on external wildfire datasets with perceptual-hash deduplication.
    *   `benchmark.py` & `export_onnx.py`: CPU/GPU latency benchmarking plus ONNX FP32 and INT8 dynamic quantization.
    *   `export_checkpoints.py`: Strips optimizer state for lightweight inference checkpoints and syncs to Hugging Face Hub.
    *   `predict.py` & `gradcam.py`: Single-image inference and Grad-CAM / EigenCAM visual explanations.
*   `app/`: Streamlit web app supporting single-image, batch CSV, and video-clip detection, alert threshold control, and ensemble mode.
*   `docs/CONCEPTS.md`: Deep-learning architecture and training-recipe notes.
*   `tests/` & `.github/workflows/ci.yml`: Automated `pytest` smoke tests and GitHub Actions CI.
*   `notebooks/`: Contains `eda.py` for dataset analysis.
*   `results/`: Evaluation charts, JSON metrics, benchmarks, and Grad-CAM visualizations.

## Dataset

The model is trained on the [DeepFire Forest Fire Dataset](https://www.kaggle.com/datasets/alik05/forest-fire-dataset). 
The dataset contains 1,900 images perfectly balanced between two classes: `fire` (950) and `nofire` (950).

![Sample Images](results/sample_images.png)

## Results

Models were trained and evaluated on the test set:

1.  **Baseline CNN (custom)**: 4-stage Residual CNN with Squeeze-and-Excitation (SE) channel attention and dual pooling (2.03M params), trained from scratch. (**98.25% accuracy**, 0.9963 AUC, **0.0171 ECE**)
2.  **Improved CNN (custom)**: Multi-scale stem + 4-stage Residual CNN with CBAM channel and spatial attention and dual pooling (7.93M params), trained from scratch. (**98.60% accuracy**, 0.9965 AUC, **0.0160 ECE**)
3.  **ResNet18 (frozen)**: ImageNet-pretrained backbone used as a frozen feature extractor (only the classification head trained). (**98.60% accuracy**, 0.9992 AUC, **0.0167 ECE**)
4.  **ResNet18 (fine-tuned)**: Stage-2 pass unfreezing the last two residual stages (`layer3` + `layer4`) at 0.1x the head's learning rate. (**98.95% accuracy**, 100% fire recall, 0.9999 AUC, **0.0125 ECE**)
5.  **MobileNetV2 (frozen)**: Lightweight ImageNet-pretrained backbone used as a frozen feature extractor. (**98.60% accuracy**, 0.9993 AUC, **0.0096 ECE**)

See [docs/CONCEPTS.md](docs/CONCEPTS.md) for architecture and training-recipe details.

### Lighting & False-Alarm Stress Test (n = 143 unseen no-fire images)

Training the custom CNNs with symmetric `RandomSunGlare` and `RandomWhiteBalance` shifts drastically reduced false alarms under intense sunlight glare and golden sunset color casts (false alarm rate at 0.50 threshold; lower is better):

| Model | Clean no-fire | Intense sunlight glare | Golden sunset cast | Fog / haze |
|---|---|---|---|---|
| **Baseline CNN (custom)** | 1.4% | **1.4%** | **2.1%** | **1.4%** |
| **Improved CNN (custom)** | 1.4% | **1.4%** | 3.5% | 2.1% |
| **Ensemble (Improved CNN + ResNet18)** | 1.4% | **1.4%** | 2.8% | **1.4%** |
| ResNet18 (fine-tuned) | 2.1% | 2.1% | 6.3% | 2.1% |
| ResNet18 (frozen) | 1.4% | 3.5% | 8.4% | 2.8% |
| MobileNetV2 (frozen) | 1.4% | 3.5% | 11.2% | 1.4% |

### Zero-Shot External OOD Generalization (Kaggle FIRE Dataset, n = 990)

Evaluated zero-shot (no fine-tuning) on the independent CC0-licensed [FIRE Dataset](https://www.kaggle.com/datasets/phylake1337/fire-dataset) after perceptual-hash deduplication removed 9 images overlapping DeepFire (`747` fire, `243` no-fire):

| Model | OOD Accuracy | 95% CI | ROC-AUC | Fire Recall | No-Fire Specificity |
|---|---|---|---|---|---|
| **Ensemble (Improved CNN + ResNet18)** | **97.58%** | [96.4%, 98.4%] | **0.9927** | 98.7% | 94.2% |
| **Baseline CNN (custom)** | 96.87% | [95.6%, 97.8%] | 0.9883 | 96.9% | **96.7%** |
| ResNet18 (fine-tuned) | 96.87% | [95.6%, 97.8%] | 0.9903 | **98.8%** | 91.0% |
| **Improved CNN (custom)** | 96.46% | [95.1%, 97.5%] | 0.9889 | 97.6% | 93.0% |
| ResNet18 (frozen) | 95.56% | [94.1%, 96.7%] | 0.9817 | 96.7% | 92.2% |
| MobileNetV2 (frozen) | 94.95% | [93.4%, 96.2%] | 0.9872 | 95.5% | 93.4% |

### Edge Deployment: ONNX FP32 & INT8 Quantization

Single-pass CPU latency and disk size exported via `src/export_onnx.py` (with validation-fitted temperature scaling baked into the ONNX graph):

| Model | PyTorch CPU | ONNX FP32 CPU | FP32 Size → INT8 Size | FP32 Acc → INT8 Acc |
|---|---|---|---|---|
| **MobileNetV2 (frozen)** | 15.6 ms | **3.0 ms** (5.2x faster) | 8.47 MB → **2.31 MB** | 98.95% → 99.30% |
| **ResNet18 (fine-tuned)** | 23.6 ms | **10.6 ms** (2.2x faster) | 42.63 MB → **10.71 MB** | 98.95% → 98.95% |
| **Baseline CNN (custom)** | 37.0 ms | **17.9 ms** (2.1x faster) | 7.76 MB → **2.01 MB** | 97.90% → 97.90% |
| **Improved CNN (custom)** | 78.9 ms | **44.3 ms** (1.8x faster) | 30.29 MB → **7.73 MB** | 98.95% → 98.95% |

### Training, Calibration & Export

```bash
python src/train.py --model baseline --epochs 80 --patience 80 --lr 1.5e-3
python src/train.py --model improved --epochs 80 --patience 80 --lr 1.5e-3
python src/train.py --model mobilenetv2 --epochs 25
python src/train.py --model resnet18 --epochs 25
python src/train.py --model resnet18 --fine-tune --checkpoint models/resnet18_frozen_best.pth --epochs 20
python src/calibrate.py
python src/export_onnx.py
python src/export_checkpoints.py --upload
```

### Performance Comparison
![Model Comparison](results/model_comparison.png?v=6)

### Confusion Matrix: Improved CNN (custom)
![Improved CNN Confusion Matrix](results/improved_cnn_confusion_matrix.png?v=3)

### Robustness on hard cases

Accuracy on the random test split is easy to inflate. The real question is how the
model handles the cases that actually fool fire detectors: red foliage and twilight
skies read as fire, or flames the model looks straight past. Rather than source new
images, `src/mine_hard_cases.py` runs every saved checkpoint over the splits and
extracts the images they genuinely struggle with (errors, model disagreement,
low-margin calls); `src/hard_eval.py` then scores and visualizes them:

```bash
python src/mine_hard_cases.py --splits test
python src/hard_eval.py --model improved --checkpoint models/improved_cnn_best.pth --gradcam
```

After upgrading the custom CNNs, the number of mined hard cases across all 5 checkpoints on the test split dropped from 22 to **10**. On those 10 hardest images, **Improved CNN** catches **100% of hard fire cases** (5/5) while its remaining 3 false alarms are extreme red foliage and twilight/sunset scenes:

![Hard-case failures](results/hard_cases_failures.png?v=2)

`hard_eval.py` writes `results/hard_cases_metrics.json` (accuracy with 95% CI, fire
recall, no-fire specificity, per-category table) alongside the montage above. See
[data/hard_cases/README.md](data/hard_cases/README.md) for both the mining path and
hand-curation.

## Interpretability

To ensure the models are learning the correct visual features, we implemented **Grad-CAM** and **EigenCAM**. These techniques visualize where the model is "looking" when making a decision. The generated heatmaps confirm that the models focus accurately on the flames and smoke plumes rather than background artifacts. EigenCAM, in particular, produces very sharp, class-agnostic structural bounding maps.

![Grad-CAM True Positives](results/gradcam_true_positives.png?v=2)

## How to Run

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Streamlit App:**
    ```bash
    streamlit run app/streamlit_app.py
    ```
    Checkpoints are not stored in git. The app uses local files in `models/` if present, and otherwise downloads the trained checkpoints from the Hugging Face Hub ([VaradHajare/forest-fire-detection-models](https://huggingface.co/VaradHajare/forest-fire-detection-models)), which is how the Streamlit Community Cloud deployment gets them. The hosted copies are inference-only (optimizer state stripped).
