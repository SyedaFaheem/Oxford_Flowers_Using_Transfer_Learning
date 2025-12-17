# 🌸 Transfer Learning on Oxford Flowers 102

ResNet50 · VGG16 · MobileNetV2

## 📌 Project Overview

This project explores transfer learning for fine-grained flower image classification using the Oxford Flowers 102 dataset. Three popular pre-trained convolutional neural networks—ResNet50, VGG16, and MobileNetV2—are adapted and evaluated under two scenarios:

 - Case 1: Feature Extraction (Without Fine-Tuning)

 - Case 2: Fine-Tuning Pretrained Models

The goal is to compare performance, efficiency, and generalization across models and training strategies.

## 🎯 Objectives

- Apply transfer learning using ImageNet-pretrained CNNs

- Compare feature extraction vs fine-tuning strategies

- Evaluate model performance on a fine-grained, high-resolution dataset

- Analyze differences between Oxford Flowers 102 and CIFAR-100

- Visualize predictions and identify misclassifications

## 📂 Dataset

Oxford Flowers 102

- 102 flower categories

- High-resolution real-world images

- Predefined train / validation / test splits

- Loaded using TensorFlow Datasets (TFDS)

## 🧠 Models Used

| Model       | Base Network    | Custom Classification Head       |
| ----------- | --------------- | -------------------------------- |
| ResNet50    | Residual CNN    | GAP → Dense(1024) → Softmax(102) |
| VGG16       | Deep CNN        | GAP → Dense(512) → Softmax(102)  |
| MobileNetV2 | Lightweight CNN | GAP → Dense(256) → Softmax(102)  |


## ⚙️ Data Pipeline

Images resized to 224 × 224

Model-specific preprocessing applied

Labels one-hot encoded (102 classes)

Efficient streaming with tf.data, batching, and prefetching

Avoided NumPy loading to prevent RAM crashes

## 🧪 Case 1: Without Fine-Tuning (Feature Extraction)
🔹 Method

- Pretrained base models frozen

- Only custom classification head trained

- Optimizer: Adam (lr = 1e-3)

- Loss: Categorical Crossentropy
  
## 📊 Results
| Model        | Test Accuracy |
| ------------ | ------------- |
| **ResNet50** | **0.75**      |
| MobileNetV2  | 0.65          |
| VGG16        | 0.63          |


## 🔍 Observations

- ResNet50 performed best due to deeper architecture and residual connections

- MobileNetV2 offered a good balance between speed and accuracy

- VGG16 underperformed, likely due to lack of residual connections and higher parameter count

- Transfer learning significantly outperformed training from scratch

## 🔬 Case 2: With Fine-Tuning
🔹 Method

- Initial training with frozen base models

- Fine-tuning by unfreezing top layers:

- ResNet50: last 30 layers

- VGG16: last 5 layers

- MobileNetV2: last 40 layers

- Lower learning rate (Adam, lr = 1e-4)

## 📊 Results

| Model        | Test Accuracy |
| ------------ | ------------- |
| **ResNet50** | **0.7886**    |
| MobileNetV2  | 0.1930        |
| VGG16        | 0.0707        |

## 🔍 Observations

- ResNet50 improved further, benefiting most from fine-tuning

- VGG16 and MobileNetV2 suffered from overfitting, likely due to limited data and aggressive unfreezing

- Fine-tuning requires careful layer selection and regularization

## 🆚 CIFAR-100 vs Oxford Flowers 102
| Aspect                   | CIFAR-100             | Oxford Flowers 102          |
| ------------------------ | --------------------- | --------------------------- |
| Image Size               | 32×32                 | High resolution             |
| Task                     | Coarse classification | Fine-grained classification |
| Transfer Learning Impact | Moderate              | Very high                   |
| Performance Gap          | Smaller               | Larger                      |


## 📌 Why Transfer Learning Works Better Here

- Oxford Flowers images are closer to ImageNet domain

- Fine-grained details require rich pretrained features

- High-resolution textures benefit from deep CNNs

## 📈 Evaluation & Visualization

Accuracy and loss evaluation on test set

Sample prediction visualization

Prediction verification (true vs predicted labels)

Misclassification analysis using confusion matrix

## ⚠️ Challenges & Solutions
| Challenge          | Solution                                   |
| ------------------ | ------------------------------------------ |
| RAM crashes        | Switched from NumPy to `tf.data` streaming |
| Overfitting        | Freezing layers + controlled fine-tuning   |
| Long training time | Used ImageNet pretrained weights           |
| Class confusion    | Fine-tuned deeper layers selectively       |


## 🔧 Optional Improvements

Experiment with batch size, learning rate, and epochs

Add data augmentation (flip, rotation, zoom)

Apply regularization (Dropout, L2)

Try different fine-tuning depths

Deploy MobileNetV2 for edge inference

## ✅ Conclusion

Transfer learning proved highly effective for the Oxford Flowers 102 dataset.
Among all models and strategies:

- ResNet50 with fine-tuning achieved the best overall performance

- MobileNetV2 provided strong efficiency but required careful tuning

- VGG16 was more prone to overfitting on this dataset

This project demonstrates how pretrained CNNs can be successfully adapted to fine-grained image classification, achieving strong performance while significantly reducing training cost and computational requirements.

## 🛠 Tools & Technologies
- Technologies: TensorFlow · Keras · TFDS · Transfer Learning
-  Domain: Computer Vision · Image Classification · Deep Learning
