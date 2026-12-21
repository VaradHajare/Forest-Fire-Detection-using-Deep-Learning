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
    *   `dataset.py`: Handles data splitting (70/15/15), ImageNet normalization, and augmentations.
    *   `model.py`: Defines the BaselineCNN and transfer learning setups for ResNet18 and MobileNetV2.
    *   `train.py`: Contains the training loop, warmup + cosine learning rate scheduling, label smoothing, mixed precision, and early stopping.
    *   `evaluate.py`: Generates classification reports, confusion matrices, ROC curves, and model comparison charts.
    *   `predict.py`: Single-image inference script.
    *   `gradcam.py`: Generates visual heatmaps to explain model predictions.
*   `app/`: Contains the Streamlit web application for real-time inference.
*   `notebooks/`: Contains `eda.py` for dataset analysis.
*   `data/`: Raw and processed dataset (downloaded via Kaggle API).
*   `models/`: Saved `.pth` checkpoint files for trained models.
*   `results/`: Evaluation charts, metrics, and Grad-CAM visualizations.

## Dataset

The model is trained on the [DeepFire Forest Fire Dataset](https://www.kaggle.com/datasets/alik05/forest-fire-dataset). 
The dataset contains 1,900 images perfectly balanced between two classes: `fire` (950) and `nofire` (950).

![Sample Images](results/sample_images.png)

## Results

Models were trained and evaluated on the test set:

1.  **Baseline CNN (custom)**: A 4-stage Residual CNN with Squeeze-and-Excitation (SE) channel attention and dual pooling (2.03M params), trained from scratch. (Accuracy: 98.60%, ROC-AUC: 0.9993)
2.  **Improved CNN (custom)**: A multi-scale stem + 4-stage Residual CNN with CBAM channel and spatial attention and dual pooling (7.93M params), trained from scratch. (Accuracy: 98.95%, fire recall 100%)
3.  **ResNet18 (frozen)**: ImageNet-pretrained backbone used as a frozen feature extractor (only the classification head was trained). (Accuracy: 98.60%)
4.  **ResNet18 (fine-tuned)**: The frozen model above, then a stage-2 pass that unfreezes the last two residual stages (`layer3` + `layer4`) and trains them at a 10x lower learning rate than the head. (Accuracy: 98.95%, fire recall 100%)
5.  **MobileNetV2 (frozen)**: A lightweight ImageNet-pretrained backbone used as a frozen feature extractor. (Accuracy: 98.60%)

Upgrading the custom CNNs with residual skip connections, SE/CBAM attention, dual Avg+Max pooling, symmetric sun-glare augmentation, RandomErasing, and MixUp/CutMix closed the gap with transfer learning: **Improved CNN** now matches **ResNet18 (fine-tuned)** at **98.95% accuracy** and **100% fire recall** (0 missed fires out of 143), while **Baseline CNN** matches the frozen ImageNet backbones at **98.60% accuracy** and **0.9993 ROC-AUC** while eliminating bright sunlight false positives.

**What changed in the training recipe** (every choice was validated on the validation set, never the test set):
*   **Full-frame transforms**: a center crop or aggressive random crop can cut a small fire near the edge out of the image, which at training time also teaches a wrong label. Images are resized whole, with at most ~5% trimmed per edge during training.
*   **Sun-glare & regularization for custom CNNs**: symmetric `RandomSunGlare` radial glow overlay, `RandomAutocontrast`, `RandomErasing`, and `MixUp`/`CutMix` (`--mix-prob 0.5`, `weight_decay=1e-2`) prevent the from-scratch CNNs from relying on warm/orange color shortcuts.
*   **Label smoothing (0.1)**: stops the model from pushing logits to extremes on the easy majority of images; checkpoints are still selected on plain cross-entropy.
*   **Warmup + cosine LR decay**, replacing ReduceLROnPlateau. The from-scratch CNNs run an 80-epoch cosine schedule (`--epochs 80 --patience 80`).
*   **Frozen BatchNorm fix**: `model.train()` was silently overwriting the ImageNet BatchNorm statistics of the "frozen" backbone with augmented-batch statistics. Frozen layers now stay in eval mode.
*   **Deeper fine-tuning**: unfreezing two stages instead of one lowered ResNet18's validation loss from 0.068 to 0.058.
*   **Test-time augmentation**: every prediction averages the image and its horizontal mirror (`model.predict_proba`).

A side effect of label smoothing: the models report confidences around 0.93 to 0.98 on clear images instead of ~0.99+. That is intended. The models are better calibrated while accuracy and ranking quality (ROC-AUC) improved.

**A note on comparing these numbers:** the test set has 286 images, so a 1 to 2 point accuracy gap is roughly 3 to 5 images, which is within sampling noise. All five models now sit within overlapping 95% confidence intervals (`Improved CNN` and `ResNet18 fine-tuned` at `[0.970, 0.996]`; `Baseline CNN`, `MobileNetV2 frozen`, and `ResNet18 frozen` at `[0.965, 0.995]`).

### Training

```bash
python src/train.py --model baseline --epochs 80 --patience 80 --lr 1.5e-3
python src/train.py --model improved --epochs 80 --patience 80 --lr 1.5e-3
python src/train.py --model mobilenetv2 --epochs 25
python src/train.py --model resnet18 --epochs 25
python src/train.py --model resnet18 --fine-tune --checkpoint models/resnet18_frozen_best.pth --epochs 20
```

Add `--num-workers 1` if the machine runs short of RAM during training.

### Performance Comparison
![Model Comparison](results/model_comparison.png?v=5)

### Best Models: Improved CNN (custom) & ResNet18 (fine-tuned)
![Improved CNN Confusion Matrix](results/improved_cnn_confusion_matrix.png?v=2)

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
