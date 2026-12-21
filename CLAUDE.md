# Deep Learning & Computer Vision Concepts

This document is designed for Varad Vijay Hajare as a bridge from classical Machine Learning (XGBoost, SHAP, etc.) into Computer Vision and Deep Learning. Since this is your first major CV project, here is a breakdown of the core concepts used in this Forest Fire Detection system.

## 1. Convolutional Neural Networks (CNNs)

In tabular ML, you feed a flat row of features (like age, income) into a model. Images, however, are 3D grids of pixels (Width x Height x 3 color channels: Red, Green, Blue). If you flattened an image, you would lose the spatial relationship between pixels.

A CNN solves this using **Convolutional Layers**. These layers slide small filters (often 3x3 pixel grids) across the image to detect patterns. Early layers learn simple features like edges and colors. Deeper layers combine these to recognize complex shapes like smoke plumes or fire patterns.

## 2. Transfer Learning vs Architectural Depth

Training a deep CNN from scratch requires millions of images. Our dataset only has 1,900 images. Plain sequential CNNs overfit or rely on raw color shortcuts (such as flagging bright sunlight as fire). Upgrading `BaselineCNN` to a 4-stage Residual + SE network (2.03M params) and `ImprovedCNN` to a multi-scale Residual + CBAM network (7.93M params) with dual pooling, symmetric sun-glare augmentation, and MixUp/CutMix lifted `BaselineCNN` to **98.60%** and `ImprovedCNN` to **98.95%** (100% fire recall)—matching the transfer-learning models on this test split.

**Transfer Learning** is the ultimate solution for small datasets. We take a model (like ResNet18 or MobileNetV2) that has already been trained on the ImageNet dataset (1.2 million images). This model already knows how to "see" textures, edges, and shapes.

We adapt this pre-trained model to our specific task. This is much faster, requires significantly less data, and pushes accuracy near 99% (fine-tuned ResNet18: 98.95% test accuracy, and it missed none of the 143 test fires).

## 3. Freezing and Fine-Tuning

When applying Transfer Learning, we use a two-stage process:

1.  **Feature Extraction (Frozen Backbone):** We "freeze" the core layers of the pre-trained model so their weights cannot change. We replace the final classification layer (the "head") with a new one that predicts 2 classes (fire vs no-fire). We only train this new head.
2.  **Fine-Tuning:** Once the head is stable, we "unfreeze" the last two stages of the original model (`layer3` + `layer4` for ResNet18, set by `--unfreeze-blocks`). These train at a learning rate 10x smaller than the head's, so the pretrained features are gently adapted to forest fire textures rather than overwritten. The early stages stay frozen because they detect generic edges and colors that transfer as-is. Unfreezing two stages instead of one lowered the validation loss from 0.068 to 0.058.

**A subtle trap with freezing:** setting `requires_grad = False` stops the *weights* from changing, but BatchNorm layers also keep *running statistics* (a mean and variance of their inputs) that update whenever the model is in `train()` mode, gradients or not. So a "frozen" backbone was quietly being re-tuned to our augmented images. `set_train_mode()` in `train.py` now keeps fully-frozen BatchNorm layers in eval mode.

## 4. Image Augmentation

To artificially increase our dataset size and prevent overfitting, we apply random transformations during training:
*   Light Random Cropping (at most ~5% trimmed off each edge)
*   Random Horizontal Flips and small Rotations
*   Color Jitter (slight changes to brightness, contrast, and hue)

This forces the model to learn what fire looks like under different conditions, angles, and lighting, making it more robust in the real world.

Augmentation must never change the correct answer. A small or distant fire is often a few pixels near the edge of the frame, so an aggressive crop (or a center crop at test time) can remove it entirely while the label still says "fire", which teaches the model the wrong thing. That is why both training and evaluation now keep (almost) the full frame.

## 5. Grad-CAM (Interpretability)

In classical ML, you might use SHAP to understand which features drove a prediction. In computer vision, we use **Grad-CAM** (Gradient-weighted Class Activation Mapping).

Grad-CAM looks at the gradients flowing into the final convolutional layer to determine which parts of the image were most important for the model's decision. It generates a heatmap that we overlay onto the original image. This proves that our model is actually looking at the fire, rather than cheating by looking at the sky or watermarks.

## 6. The Training Recipe (how the models were improved)

All five models were retrained with the same upgraded recipe. None of it changes the architectures; it changes *how* they are trained and used.

*   **Label Smoothing (0.1):** Instead of telling the model the answer is 100% "fire", the training target becomes 95% "fire" / 5% "nofire". This is a regularizer, much like shrinkage in classical ML: it stops the model pushing its outputs to extremes on the easy images, which generalizes better. Side effect: confidences on clear images are now ~0.93-0.98 rather than ~0.99+. That is intended; the model is better calibrated, not less accurate.
*   **Warmup + Cosine Learning-Rate Schedule:** The learning rate ramps up for 2 epochs (so a fresh, random head does not jolt the pretrained weights), then decays smoothly along a cosine curve toward zero. It plays the same role as a decaying `eta` in XGBoost: big steps early, fine adjustments late.
*   **Early Stopping vs. the Schedule:** Early stopping originally cut the from-scratch CNNs off around epoch 33, while the learning rate was still at half its peak, so they never reached the low-learning-rate phase where much of the gain happens. They now run the full 60 epochs (`--patience 60`), and the checkpoint with the best validation loss is still the one kept. This alone moved the Improved CNN's validation loss from 0.114 to 0.100.
*   **Mixed Precision (AMP):** Most GPU math runs in 16-bit floats instead of 32-bit, which roughly halves memory use and speeds up training on the 4 GB RTX 3050 without hurting accuracy.
*   **Test-Time Augmentation (TTA):** At prediction time, the model sees the image *and* its mirror image and averages the two probabilities (`predict_proba` in `model.py`). It is a tiny ensemble, the same idea as bagging: averaging over valid views smooths out decisions that hinge on one exact pixel layout. All inference paths (evaluation, `predict.py`, Grad-CAM, the Streamlit app) use it.

### Validation vs. Test discipline

Every choice above (how many stages to unfreeze, whether to use TTA, how long to train) was made by looking at the **validation** set, never the test set. In one experiment the test set actually favored the other option. Picking by test score would have leaked test information into the model design and made the reported accuracy optimistic, which is the deep-learning version of tuning hyperparameters on your hold-out fold.

Also keep the test-set size in mind: with 286 test images, one image is ~0.35 percentage points. Differences of 1-2 points between the pretrained models are within noise (their 95% confidence intervals overlap), so the solid conclusions are "pretrained beats from-scratch" and "fine-tuning improves fire recall", not "backbone X is the best".

### Results after the upgrade

| Model | Origin | Params (Trainable / Total) | Test accuracy | ROC-AUC | Fire recall |
|---|---|---|---|---|---|
| Baseline CNN | Custom (from scratch) | 2.03M / 2.03M (100%) | 98.60% | 0.9993 | 98.6% |
| Improved CNN | Custom (from scratch) | 7.93M / 7.93M (100%) | 98.95% | 0.9979 | 100.0% |
| ResNet18 (frozen) | Pretrained (ImageNet) | 1.03K / 11.18M (0.01%) | 98.60% | 0.9992 | 98.6% |
| ResNet18 (fine-tuned) | Pretrained (ImageNet) | 10.49M / 11.18M (93.9%) | 98.95% | 0.9999 | 100.0% |
| MobileNetV2 (frozen) | Pretrained (ImageNet) | 2.56K / 2.23M (0.12%) | 98.60% | 0.9993 | 98.6% |

The trained checkpoints are hosted on the Hugging Face Hub (`VaradHajare/forest-fire-detection-models`), which is where the deployed Streamlit app downloads them from. The checkpoints from before the upgrade are kept locally in `models/pre_improvement/`.
