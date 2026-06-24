# Camera Trap Species Classification

## 1. Project Overview

This project builds a wildlife species classification system using camera-trap images. It extends a previous wildlife detection project by moving beyond detecting whether an image contains an animal, and instead classifying the detected animal into a specific species.

The goal of this project is to compare different deep learning approaches for wildlife species classification and evaluate whether cropping detected animals improves model performance.

The species included in this project are:

* bird
* cat
* coyote
* deer
* rabbit
* raccoon
* rodent
* skunk

## 2. Project Motivation

Camera-trap images are challenging for deep learning models because they are captured in uncontrolled outdoor environments. Unlike clean image classification datasets, camera-trap images often contain animals that are small, blurry, partially hidden, far away, or captured in low-light conditions. Full images also contain a large amount of background such as trees, grass, shadows, rocks, and camera-specific scenery.

Because of this, the project compares two approaches:

1. Classifying species using the full camera-trap image.
2. Cropping the detected animal first, then classifying the species.

This comparison is important because it tests whether model performance improves when irrelevant background information is removed. In other words, the project is not only testing model architecture, but also testing whether better input representation improves deep learning performance.

## 3. Dataset

The project uses a subset of the Caltech Camera Traps dataset. The full Caltech Camera Traps dataset contains over 243,000 images from 140 camera locations, with labels for 21 animal categories plus empty images, as well as bounding-box annotations for a subset of the dataset [1].

For this project, images were downloaded for eight selected species and organised into class folders.

Two versions of the dataset were prepared:

### 3.1 Full Image Dataset

The first dataset used the original full camera-trap images. These images include both the animal and the surrounding background.

This version was useful as a baseline because it represents the raw input format that a model would receive without additional localisation or cropping.

### 3.2 Cropped Animal Dataset

The second dataset used bounding-box annotations to crop the animal region from each image. This created a more focused dataset where the model sees mainly the animal instead of the entire camera-trap scene.

The cropped dataset contained 1,343 animal crops.

| Species | Number of Crops |
| ------- | --------------: |
| deer    |             154 |
| coyote  |             127 |
| raccoon |             211 |
| rabbit  |             154 |
| bird    |             133 |
| skunk   |             186 |
| cat     |             249 |
| rodent  |             129 |

![Cropped Dataset Distribution](../outputs/charts/cropped_dataset_distribution.png)

## 4. Methodology

The project was carried out in five main stages:

1. Data preparation
2. Baseline CNN training
3. Data augmentation experiment
4. Transfer learning with MobileNetV2
5. Cropped animal classification

This staged approach was chosen so that each modelling decision could be compared against earlier baselines instead of only reporting one final model.

## 4.1 Data Preparation

Images were downloaded and organised into folders by species. This folder structure allowed TensorFlow/Keras to automatically infer class labels from directory names.

The dataset was split into:

* training set
* validation set
* test set

The training set was used to update model weights. The validation set was used during training to monitor generalisation and detect overfitting. The test set was kept separate and used only for final evaluation.

For the cropped dataset, bounding-box annotations were used to crop the animal region from each original image. A small amount of padding was added around the bounding box so that the crop would still include the animal’s body shape and surrounding visual context.

This preprocessing step was important because the full image may contain far more background pixels than animal pixels. If the model trains on the full image, it may learn background shortcuts such as camera angle, vegetation, lighting, or location-specific scenery instead of learning the animal’s actual visual features.

## 4.2 Baseline CNN from Scratch

The first model was a custom convolutional neural network trained from scratch.

A CNN was chosen because convolutional layers are designed for image data. Instead of treating every pixel independently, convolutional filters scan across the image and learn local visual patterns such as edges, textures, shapes, and object parts. Earlier convolutional layers usually learn simple features, while deeper layers learn more abstract combinations of those features.

The baseline CNN used:

* image rescaling
* convolutional layers
* max-pooling layers
* a dense classification layer
* dropout
* softmax output

The purpose of this model was not necessarily to achieve the highest accuracy. Instead, it provided a baseline for understanding how well a relatively simple CNN could learn species-level features without pretrained weights.

This was important because transfer learning results are only meaningful if they are compared against a reasonable from-scratch baseline.

### CNN Design Reasoning

The model used multiple convolutional blocks because species classification depends on visual patterns such as body shape, fur texture, colour, size, and posture. Max-pooling was used after convolutional layers to reduce spatial dimensions and make the model more computationally efficient.

Dropout was added before the final output layer to reduce overfitting. This was important because the dataset was relatively small compared to large-scale image datasets. Without regularisation, the model could memorise training images instead of learning generalisable features.

The output layer used softmax activation because this is a multi-class classification problem where each image belongs to one of eight possible species. Sparse categorical cross-entropy was used as the loss function because the labels were stored as integer class IDs rather than one-hot encoded vectors.

## 4.3 Data Augmentation Experiment

A second CNN baseline was trained with light data augmentation. The augmentation included small transformations such as horizontal flips, slight zoom, and contrast adjustment.

The reasoning behind data augmentation is that it artificially increases the variety of training examples. For image classification, this can help the model become less sensitive to small changes in viewpoint, lighting, and positioning.

However, augmentation must be used carefully for camera-trap images. If transformations are too aggressive, they may distort important visual features or create unrealistic examples. For this reason, only light augmentation was used.

The augmented CNN did not outperform the original CNN overall, but it improved performance for some weaker classes such as coyote and rabbit. This suggests that augmentation helped some classes generalise better, but also introduced variation that made other classes harder to learn.

## 4.4 Transfer Learning with MobileNetV2

After training CNN models from scratch, the next experiment used transfer learning with MobileNetV2.

MobileNetV2 is a lightweight convolutional neural network architecture designed for efficient image recognition. It uses inverted residual blocks and depthwise separable convolutions, which reduce the number of parameters and computations compared to larger CNN architectures [2].

Transfer learning was used because the dataset in this project is relatively small. Training a deep CNN from scratch usually requires a large amount of labelled image data. Instead, transfer learning starts from a model pretrained on a large dataset and adapts it to a new task.

The transfer learning workflow followed two stages:

1. Frozen feature extraction
2. Fine-tuning

This follows the common Keras transfer learning workflow, where a pretrained base model is first frozen and only the newly added classification head is trained. After that, some of the later layers can be unfrozen and fine-tuned with a small learning rate [3].

### Frozen MobileNetV2

In the first MobileNetV2 experiment, the pretrained convolutional base was frozen. This means the original MobileNetV2 weights were not updated during training. Only the final classification head was trained for the eight wildlife species.

This approach tests whether the pretrained ImageNet features are directly useful for camera-trap species classification.

However, the frozen MobileNetV2 model achieved only 52.00% test accuracy. It did not outperform the baseline CNN. This suggests that the pretrained features were not immediately sufficient for this domain.

One likely reason is domain difference. ImageNet images are usually cleaner and more object-centred, while camera-trap images are noisy, low-light, background-heavy, and captured from fixed outdoor cameras. Therefore, the frozen pretrained features may not have matched the camera-trap image distribution well.

### Fine-tuned MobileNetV2

In the next experiment, the later layers of MobileNetV2 were unfrozen and fine-tuned with a very small learning rate.

Fine-tuning allows the model to slightly adjust higher-level visual features to the new dataset. A small learning rate was used to avoid destroying the useful pretrained features while still allowing adaptation to camera-trap images.

This improved the full-image MobileNetV2 test accuracy from 52.00% to 60.00%.

This result suggests that pretrained features were useful, but they needed to be adapted to the camera-trap domain.

## 4.5 Cropped Animal Classification

The final experiment trained a fine-tuned MobileNetV2 model on cropped animal images instead of full images.

This was the most important experiment in the project because it tested whether changing the input representation could improve classification performance more than changing the model alone.

In the full-image models, the animal may occupy only a small part of the image. This means the model has to learn species-specific features while also ignoring large amounts of irrelevant background. In the cropped-image model, the animal occupies a larger portion of the input image, making the classification problem more focused.

The cropped fine-tuned MobileNetV2 model achieved 74.17% test accuracy, which was the best result in the project.

This shows that the biggest improvement came from combining transfer learning with better preprocessing. The result supports the idea that data preparation and input quality are just as important as model architecture in deep learning projects.

## 5. Results

| Model                                | Input Type     | Test Accuracy | Macro F1 |
| ------------------------------------ | -------------- | ------------: | -------: |
| Baseline CNN v1                      | Full image     |        55.00% |     0.54 |
| Baseline CNN v2 + Light Augmentation | Full image     |        52.00% |     0.51 |
| MobileNetV2 Frozen                   | Full image     |        52.00% |     0.51 |
| MobileNetV2 Fine-tuned               | Full image     |        60.00% |      TBD |
| MobileNetV2 Fine-tuned               | Cropped animal |        74.17% |      TBD |

![Model Accuracy Comparison](../outputs/charts/model_accuracy_comparison.png)

The best-performing model was the fine-tuned MobileNetV2 model trained on cropped animal images. It achieved a test accuracy of 74.17%, which was a clear improvement over the best full-image model.

## 6. Training Curves

Training curves were used to compare model learning behaviour over time.

For the scratch CNN baseline, training accuracy increased while validation accuracy improved more slowly. This suggests that the model was learning useful patterns, but also showed signs of overfitting because training performance was higher than validation performance.

![Baseline CNN Accuracy](../outputs/charts/baseline_cnn_accuracy.png)

![Baseline CNN Loss](../outputs/charts/baseline_cnn_loss.png)

The loss curves provide further evidence of overfitting. Training loss continued to decrease, while validation loss became less stable. This means the model was improving on the training set but not improving at the same rate on unseen validation images.

For the MobileNetV2 models, transfer learning allowed the model to start from pretrained visual features instead of learning all features from scratch. However, the frozen MobileNetV2 model did not outperform the baseline CNN. Fine-tuning the later layers improved performance, suggesting that the pretrained features needed to be adapted to camera-trap images.

![MobileNetV2 Accuracy](../outputs/charts/mobilenetv2_accuracy.png)

![MobileNetV2 Loss](../outputs/charts/mobilenetv2_loss.png)

## 7. Confusion Matrix

The confusion matrix was used to inspect which species were classified correctly and which species were commonly confused.

![Cropped MobileNetV2 Confusion Matrix](../outputs/charts/cropped_mobilenetv2_finetuned_confusion_matrix.png)

The confusion matrix is useful because accuracy alone does not show where the model is making mistakes. For example, two models may have similar accuracy but different class-level behaviour. One model may perform well on common or visually distinctive species while struggling on smaller or more visually similar animals.

In this project, class-level analysis was especially important because the dataset was not perfectly balanced. Some species, such as cat and raccoon, had more cropped images than others, such as coyote, bird, and rodent. Precision, recall, F1-score, and the confusion matrix therefore provide a more complete view of model performance than accuracy alone.

## 8. Error Analysis

An error analysis was conducted by inspecting misclassified cropped images. The goal was to understand which species were most commonly confused and why the model made mistakes.

![Misclassified Examples](../outputs/charts/cropped_mobilenetv2_misclassified_examples.png)

Common causes of misclassification included:

* animals appearing very small in the crop
* motion blur
* poor lighting or night-time images
* animals being partially hidden
* visual similarity between species
* low-quality or unclear bounding-box crops

Some errors are understandable because camera-trap images are often captured in difficult real-world conditions. Even after cropping, the animal may still be blurry, partially out of frame, or too small for the model to identify clearly.

This error analysis also shows why the task is harder than standard image classification. The model is not simply classifying clean, centred animal photos. It is dealing with imperfect real-world visual data, where the quality of the input image strongly affects prediction reliability.

## 9. Discussion

The results show that cropping the animal before classification significantly improved model performance. The best full-image model achieved 60.00% test accuracy, while the cropped animal model achieved 74.17% test accuracy.

This suggests that full camera-trap images contain a lot of background noise that may distract the model. When the model is given cropped animal images, it can focus more directly on the animal’s shape, colour, texture, and other species-specific features.

The frozen MobileNetV2 model did not outperform the baseline CNN, achieving only 52.00% accuracy. However, after fine-tuning the later layers, performance improved to 60.00%. This suggests that pretrained ImageNet features were useful, but needed adaptation to the camera-trap domain.

The strongest improvement came from changing the input representation rather than only changing the model architecture. This is an important finding because it shows that preprocessing and data preparation can have a major impact on deep learning performance.

In many machine learning projects, it is tempting to focus only on trying larger or more complex models. However, this project shows that improving the data pipeline can produce a larger gain than model changes alone. The jump from full-image fine-tuned MobileNetV2 to cropped-image fine-tuned MobileNetV2 was larger than the jump from baseline CNN to full-image MobileNetV2.

This suggests that the main bottleneck was not only model capacity, but also the amount of irrelevant information in the input image.

## 10. Conclusion

This project built a two-stage wildlife species classification pipeline using camera-trap images. A baseline CNN was first trained from scratch, followed by transfer learning using MobileNetV2.

The main finding is that cropped animal classification performed much better than full-image classification. The best model, a fine-tuned MobileNetV2 trained on cropped animal images, achieved 74.17% test accuracy.

This shows that preprocessing steps such as animal cropping can significantly improve species classification performance in camera-trap image tasks.

The project also demonstrates several important deep learning concepts:

* CNNs can learn useful visual features from image data.
* Transfer learning is useful when the dataset is small.
* Frozen pretrained features may not transfer perfectly to a new domain.
* Fine-tuning can help adapt pretrained models to domain-specific data.
* Input representation can have a major impact on final model performance.
* Error analysis is necessary to understand model weaknesses beyond accuracy.

## 11. Future Work

Future improvements could include:

* increasing the number of training images per species
* using MegaDetector-generated crops instead of annotation-based crops
* testing other pretrained models such as EfficientNet, ResNet, or ConvNeXt
* applying Grad-CAM to visualise which parts of the animal the model focuses on
* improving class balance across species
* training on a larger number of wildlife species
* deploying the model as a simple inference pipeline

Grad-CAM would be a useful next step because it can highlight which regions of an image contribute most to a CNN prediction [4]. This would help verify whether the cropped model is focusing on the animal itself or still relying on background cues.

## References

[1] LILA BC. Caltech Camera Traps dataset.

[2] Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. MobileNetV2: Inverted Residuals and Linear Bottlenecks.

[3] TensorFlow. Transfer learning and fine-tuning guide.

[4] Selvaraju, R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
