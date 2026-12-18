# Forest Fire Detection using Deep Learning

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

<img width="1910" height="2355" alt="forest fire" src="https://github.com/user-attachments/assets/3e15c836-f14f-428c-b426-f603bcc597d1" />

This project is a binary image classification system that detects whether a forest or landscape image contains fire.

The goal of this repository is to demonstrate an end-to-end computer vision workflow: data preparation, baseline modeling, transfer learning, comprehensive evaluation, model interpretability, and deployment.

## Key Features & Skills Demonstrated
*   **Custom CNN Architecture Design**: Built models entirely from scratch to establish baselines.
*   **Transfer Learning**: Used ImageNet-pretrained ResNet18 and MobileNetV2 as frozen feature extractors for near-perfect accuracy on a small dataset.
*   **Data Augmentation**: Used random rotations, cropping, and color jittering to prevent overfitting.
*   **Model Interpretability**: Implemented Grad-CAM and EigenCAM to visually explain model predictions.
*   **Interactive UI**: Deployed the model into a real-time Streamlit web application.

## Project Structure

*   `src/`: Core Python modules.
    *   `dataset.py`: Handles data splitting (70/15/15), ImageNet normalization, and augmentations.
    *   `model.py`: Defines the BaselineCNN and transfer learning setups for ResNet18 and MobileNetV2.
    *   `train.py`: Contains the training loop, learning rate scheduling (ReduceLROnPlateau), and early stopping.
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

1.  **Baseline CNN**: A simple 3-block convolutional network trained from scratch. (Accuracy: 94.76%)
2.  **Improved CNN**: A deeper 5-block convolutional network with Batch Normalization, trained from scratch. (Accuracy: 95.80%)
3.  **ResNet18 (frozen)**: ImageNet-pretrained backbone used as a frozen feature extractor (only the classification head was trained). (Accuracy: 97.20%)
4.  **ResNet18 (fine-tuned)**: The frozen model above, then a stage-2 pass that unfreezes the last residual block and trains it at a low learning rate. (Accuracy: 98.60%)
5.  **MobileNetV2 (frozen)**: A lightweight ImageNet-pretrained backbone used as a frozen feature extractor. (Accuracy: 98.95%)

Transfer learning reduced both false negatives and false positives. Stage-2 fine-tuning was worthwhile: it lifted ResNet18 from 97.2% to 98.6% and, more importantly for this task, raised its fire recall from 95.8% to 98.6% (fewer missed fires), giving it the best ROC-AUC of any model (0.9997). The Improved CNN also showed that architectural depth and regularization can substantially boost from-scratch performance on a small dataset.

**A note on comparing these numbers:** the test set has only 286 images, so a 1 to 2 point accuracy gap is roughly 3 to 5 images, which is within sampling noise. The 95% confidence intervals of the three transfer-learning models (MobileNetV2 `[0.970, 0.996]`, fine-tuned ResNet18 `[0.965, 0.995]`, frozen ResNet18 `[0.946, 0.986]`) overlap substantially, so they are **not** statistically distinguishable on this test set. The robust conclusions are that transfer learning clearly beats the from-scratch CNNs, and that fine-tuning measurably improves fire recall, not that any one backbone is definitively best.

### Performance Comparison
![Model Comparison](results/model_comparison.png?v=3)

### Best Model: MobileNetV2
![MobileNetV2 Confusion Matrix](results/mobilenetv2_frozen_confusion_matrix.png)

### Robustness on hard cases

Accuracy on the random test split is easy to inflate. The real question is how the
model handles the cases that actually fool fire detectors: red foliage and twilight
skies read as fire, or flames the model looks straight past. Rather than source new
images, `src/mine_hard_cases.py` runs all four checkpoints over the splits and
extracts the images they genuinely struggle with (errors, model disagreement,
low-margin calls); `src/hard_eval.py` then scores and visualizes them:

```bash
python src/mine_hard_cases.py --splits test
python src/hard_eval.py --model mobilenetv2 --checkpoint models/mobilenetv2_frozen_best.pth --gradcam
```

On the mined hard cases, **MobileNetV2 drops from ~99% to 86%**, and its most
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
