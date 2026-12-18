# Forest Fire Detection using Deep Learning

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

![Streamlit UI Screenshot](results/app_screenshot.png)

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

1.  **Baseline CNN**: A simple 3-block convolutional network trained from scratch. (Accuracy: 96.85%)
2.  **Improved CNN**: A deeper 5-block convolutional network with Batch Normalization, trained from scratch. (Accuracy: 97.90%)
3.  **ResNet18 (frozen)**: ImageNet-pretrained backbone used as a frozen feature extractor (only the classification head was trained). (Accuracy: 98.60%)
4.  **ResNet18 (fine-tuned)**: The frozen model above, then a stage-2 pass that unfreezes the last two residual stages (`layer3` + `layer4`) and trains them at a 10x lower learning rate than the head. (Accuracy: 98.95%, fire recall 100%)
5.  **MobileNetV2 (frozen)**: A lightweight ImageNet-pretrained backbone used as a frozen feature extractor. (Accuracy: 98.60%)

Transfer learning reduced both false negatives and false positives. Stage-2 fine-tuning was worthwhile: the fine-tuned ResNet18 missed **none** of the 143 test fires and has the best ROC-AUC of any model (0.9999). The Improved CNN also showed that architectural depth and regularization can substantially boost from-scratch performance on a small dataset.

**What changed in the training recipe** (all models retrained with it; every choice was made on the validation set, never the test set):
*   **Full-frame transforms**: a center crop or aggressive random crop can cut a small fire near the edge out of the image, which at training time also teaches a wrong label. Images are now resized whole, with at most ~5% trimmed per edge during training.
*   **Label smoothing (0.1)**: stops the model from pushing logits to extremes on the easy majority of images; checkpoints are still selected on plain cross-entropy.
*   **Warmup + cosine LR decay**, replacing ReduceLROnPlateau. The from-scratch CNNs run the full 60-epoch schedule (`--patience 60`), since most of their gain comes in the low-learning-rate tail that early stopping was cutting off.
*   **Frozen BatchNorm fix**: `model.train()` was silently overwriting the ImageNet BatchNorm statistics of the "frozen" backbone with augmented-batch statistics. Frozen layers now stay in eval mode.
*   **Deeper fine-tuning**: unfreezing two stages instead of one lowered ResNet18's validation loss from 0.068 to 0.058.
*   **Test-time augmentation**: every prediction averages the image and its horizontal mirror (`model.predict_proba`).

A side effect of label smoothing: the models now report confidences around 0.93 to 0.98 on clear images instead of ~0.99+. That is intended. The model is less overconfident, and the accuracy and ranking quality (ROC-AUC) went up, not down.

The clearest gain is for the from-scratch models: the Baseline CNN went from 95.45% to 96.85% test accuracy, and validation errors dropped for every model (Baseline 14 to 11, Improved 10 to 7, MobileNetV2 9 to 4, fine-tuned ResNet18 3 to 2, frozen ResNet18 5 to 3, out of 285). ROC-AUC rose for all five models.

**A note on comparing these numbers:** the test set has only 286 images, so a 1 to 2 point accuracy gap is roughly 3 to 5 images, which is within sampling noise. The 95% confidence intervals of the three transfer-learning models (fine-tuned ResNet18 `[0.970, 0.996]`, MobileNetV2 `[0.965, 0.995]`, frozen ResNet18 `[0.965, 0.995]`) overlap almost completely, so they are **not** statistically distinguishable on this test set. The robust conclusions are that transfer learning clearly beats the from-scratch CNNs, and that fine-tuning measurably improves fire recall, not that any one backbone is definitively best.

### Training

```bash
python src/train.py --model baseline --epochs 60 --patience 60
python src/train.py --model improved --epochs 60 --patience 60
python src/train.py --model mobilenetv2 --epochs 25
python src/train.py --model resnet18 --epochs 25
python src/train.py --model resnet18 --fine-tune --checkpoint models/resnet18_frozen_best.pth --epochs 20
```

Add `--num-workers 1` if the machine runs short of RAM during training.

### Performance Comparison
![Model Comparison](results/model_comparison.png?v=4)

### Best Model: ResNet18 (fine-tuned)
![ResNet18 Fine-tuned Confusion Matrix](results/resnet18_finetuned_confusion_matrix.png)

### Robustness on hard cases

Accuracy on the random test split is easy to inflate. The real question is how the
model handles the cases that actually fool fire detectors: red foliage and twilight
skies read as fire, or flames the model looks straight past. Rather than source new
images, `src/mine_hard_cases.py` runs every saved checkpoint over the splits and
extracts the images they genuinely struggle with (errors, model disagreement,
low-margin calls); `src/hard_eval.py` then scores and visualizes them:

```bash
python src/mine_hard_cases.py --splits test
python src/hard_eval.py --model mobilenetv2 --checkpoint models/mobilenetv2_frozen_best.pth --gradcam
```

On the mined hard cases (measured with the checkpoints from before the training-recipe
upgrade; not yet re-run), **MobileNetV2 drops from ~99% to 86%**, and its most
confident mistakes are exactly the predicted failure modes: red autumn foliage
called fire at 0.96, and a real fire missed because its attention landed on the tree
trunks instead of the flames:

![Hard-case failures](results/hard_cases_failures.png)

`hard_eval.py` writes `results/hard_cases_metrics.json` (accuracy with 95% CI, fire
recall, no-fire specificity, per-category table) alongside the montage above. See
[data/hard_cases/README.md](data/hard_cases/README.md) for both the mining path and
hand-curation.

## Interpretability

To ensure the models are learning the correct visual features, we implemented **Grad-CAM** and **EigenCAM**. These techniques visualize where the model is "looking" when making a decision. The generated heatmaps confirm that the models focus accurately on the flames and smoke plumes rather than background artifacts. EigenCAM, in particular, produces very sharp, class-agnostic structural bounding maps.

![Grad-CAM True Positives](results/gradcam_true_positives.png)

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
