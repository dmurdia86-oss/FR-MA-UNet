# FR-MA-UNet: Fuzzy–Rough Multichannel Augmented U-Net for Breast Cancer Histopathology Segmentation

## Overview

This project explores breast cancer histopathology image segmentation using U-Net combined with fuzzy–rough set-based feature selection.

The approach uses additional fuzzy features to represent image characteristics such as entropy, edge-based membership, and uncertainty. These features are combined with the original RGB image to create a 9-channel input for the U-Net model.

The aim is to provide the network with additional information about image texture, boundaries, and uncertain regions during segmentation.

## Methodology

The project consists of the following steps:

1. **Dataset Preparation:** Used the Breast Cancer Semantic Segmentation (BCSS) dataset, containing histopathology image patches and their corresponding segmentation masks.
2. **Preprocessing:** Normalized images, aligned segmentation masks, and applied data augmentation.
3. **Fuzzy–Rough Feature Selection:** Used fuzzy–rough set theory to evaluate feature relevance and retain useful features.
4. **Feature Augmentation:** Combined RGB images with six additional fuzzy feature channels to form a 9-channel input.
5. **Segmentation:** Used a U-Net architecture to generate pixel-level segmentation masks.
6. **Evaluation:** Evaluated the model using Dice Coefficient, Intersection over Union (IoU), Precision, Recall, and Pixel Accuracy.

## Model Architecture

The model takes a 9-channel input consisting of:

- **3 RGB channels:** Original histopathology image.
- **6 fuzzy feature channels:** Additional features representing image entropy, edge-based membership, and uncertainty.

These features are passed to a U-Net encoder–decoder architecture to produce segmentation predictions.

## Dataset

**Breast Cancer Semantic Segmentation (BCSS)**

The dataset contains H&E-stained breast histopathology image patches with corresponding tissue segmentation annotations.

Dataset source: [BCSS Dataset](https://github.com/PathologyDataScience/BCSS)

## Technologies Used

- Python
- PyTorch
- U-Net
- Fuzzy–Rough Set Theory
- NumPy
- OpenCV
- Albumentations
- Matplotlib

## Results

The model achieved the following results:

| Metric | Score |
|---|---:|
| Pixel Accuracy | 0.749 |
| Dice Coefficient | 0.695 |
| IoU (Jaccard Index) | 0.545 |
| Precision | 0.769 |
| Recall | 0.758 |
| Loss | 1.0823 |

## Limitations

- The model was trained on a relatively small dataset.
- Segmentation was less accurate around unclear or low-contrast tumor boundaries.
- Small and irregular tumor regions were more difficult to segment.
- Further experiments with larger datasets and alternative loss functions could improve performance.

## Future Work

- Experiment with larger datasets.
- Explore attention-based U-Net architectures.
- Investigate hybrid Dice and Binary Cross-Entropy loss functions.
- Improve segmentation of small and irregular tumor regions.
