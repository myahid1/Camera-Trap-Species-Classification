# Camera Trap Species Classification

This project builds a deep learning pipeline to classify wildlife species from camera-trap images. It extends my previous wildlife detection project by moving from broad animal detection to species-level classification.

The main objective was to compare different computer vision approaches and evaluate whether cropping detected animals improves classification performance.

## Project Overview

Camera-trap images are challenging because animals are often small, blurry, partially hidden, or captured at night. Full images also contain a lot of irrelevant background such as trees, grass, shadows, and camera-specific scenery.

To address this, I tested two approaches:

1. **Full-image classification** —> predicting the species using the entire camera-trap image.
2. **Cropped animal classification** —> using bounding-box annotations to crop the animal region before classification.

This allowed me to test whether reducing background noise helps the model learn more meaningful species-specific visual features.

## Classes

The model classifies images into 8 wildlife species:

* bird
* cat
* coyote
* deer
* rabbit
* raccoon
* rodent
* skunk

## Dataset

The project uses a subset of the Caltech Camera Traps dataset.

Two datasets were prepared:

| Dataset Version       | Description                                           |
| --------------------- | ----------------------------------------------------- |
| Full images           | Original camera-trap images with background           |
| Cropped animal images | Animal regions cropped using bounding-box annotations |

The cropped dataset contained **1,343 animal crops**.

## Deep Learning Approach

This project uses a staged modelling approach:

### 1. Baseline CNN from Scratch

I first trained a custom convolutional neural network from scratch. This acted as a baseline to evaluate how well a simple CNN could learn visual features directly from the dataset without pretrained weights.

The CNN used:

* convolutional layers for feature extraction
* max pooling for spatial downsampling
* dropout for regularisation
* softmax output for multi-class classification

### 2. Data Augmentation

I tested light data augmentation to improve generalisation. Augmentations included small changes such as horizontal flips, zoom, and contrast adjustment.

### 3. Transfer Learning with MobileNetV2

I then used MobileNetV2 pretrained on ImageNet. The model was first trained with the base layers frozen, then fine-tuned by unfreezing later layers with a smaller learning rate.

This helped test whether pretrained visual features could improve performance on camera-trap images.

### 4. Cropped Animal Classification

Finally, I trained the fine-tuned MobileNetV2 model on cropped animal images. This reduced background noise and helped the model focus more directly on the animal.

## Results

| Model                          | Input Type     | Test Accuracy |
| ------------------------------ | -------------- | ------------: |
| Baseline CNN v1                | Full image     |        55.00% |
| Baseline CNN v2 + Augmentation | Full image     |        52.00% |
| MobileNetV2 Frozen             | Full image     |        52.00% |
| MobileNetV2 Fine-tuned         | Full image     |        60.00% |
| MobileNetV2 Fine-tuned         | Cropped animal |        74.17% |

## Key Finding

The best model was the **fine-tuned MobileNetV2 trained on cropped animal images**, achieving **74.17% test accuracy**.

This was a clear improvement over the best full-image model, which achieved **60.00% accuracy**.

The result suggests that improving the input representation was more important than simply changing the model architecture. Cropping helped remove irrelevant background information and allowed the model to focus on species-specific features such as body shape, colour, and texture.

## Evaluation

The models were evaluated using:

* test accuracy
* classification report
* precision, recall, and F1-score
* confusion matrix
* error analysis on misclassified images

Error analysis showed that mistakes often occurred when animals were blurry, partially hidden, very small, or visually similar to another species.

## Project Structure

```text
Camera-Trap-Species-Classification/
│
├── data/                  # Dataset files, ignored by Git
├── notebooks/             # EDA, training, evaluation, and error analysis
├── src/                   # Data download, cropping, and split scripts
├── outputs/               # Charts, predictions, and saved models
├── report/                # Final project report
├── requirements.txt
├── .gitignore
└── README.md
```

## Workflow

1. Download selected camera-trap images by species.
2. Perform exploratory data analysis and class distribution checks.
3. Split the dataset into train, validation, and test sets.
4. Train a baseline CNN from scratch.
5. Train and fine-tune MobileNetV2 using transfer learning.
6. Use bounding-box annotations to crop animal regions.
7. Train the best model on cropped animal images.
8. Evaluate performance using metrics, confusion matrices, and error analysis.

## Skills Demonstrated

* Deep learning for computer vision
* CNN model building with TensorFlow/Keras
* Transfer learning and fine-tuning
* Image preprocessing and dataset organisation
* Data augmentation
* Model evaluation using precision, recall, F1-score, and confusion matrices
* Error analysis for model interpretation
* Building a multi-stage machine learning pipeline

## Future Improvements

* Increase the number of training images per species.
* Test EfficientNet, ResNet, or ConvNeXt models.
* Use MegaDetector-generated crops instead of annotation-based crops.
* Add Grad-CAM visualisations to interpret model attention.
* Train on more wildlife species.
* Deploy the model as an end-to-end inference pipeline.

