# Kenyan Crop Classification using Transfer Learning 🌾🍌🫘

![Training Curves](training_curves.png)

## Overview
This repository contains a **Module 9 Practical/Mini-Project** focused on applying Deep Learning to agricultural challenges in Kenya. It demonstrates the use of a pre-trained **ResNet50** Convolutional Neural Network (CNN) to classify common Kenyan crops, specifically targeting:
- **Maize**
- **Beans**
- **Bananas**

By utilizing transfer learning, we significantly bypass the extensive computational expenses and massive dataset requirements typically needed to train CNNs from scratch.

---

## 🚀 Key Features

* **Transfer Learning Implementation:** Freezes the foundational layers of ResNet50 (pre-trained on ImageNet) and replaces the top fully connected layers with a custom classification head designed for our specific agricultural classes.
* **Data Augmentation:** Utilizes ImageDataGenerator for robust learning, employing random rotations, width/height shifts, and horizontal flips.
* **Metric Tracking:** Records and plots training and validation loss/accuracy across epochs to beautifully illustrate the model's adaptation without severe overfitting.

---

## 📈 Benefits of Transfer Learning

1. **Reduced Training Time:** Avoids the necessity for the model to re-learn basic geometric features (edges, textures). Convergence is reached rapidly.
2. **Lower Data Requirements:** Highly accurate models can be built using hundreds rather than tens of thousands of images, essential for hyper-specific regional crops.
3. **Higher Base Accuracy:** Utilizes powerful pre-learnt feature extraction which prevents the severe overfitting generally experienced when training from scratch on small datasets.

---

## 🌍 Potential Applications in Kenyan Agriculture

- **Precision Agriculture and Automations:** Post-harvest automation for sorting freshly harvested produce on conveyor belts to track class and quality.
- **Crop Disease Diagnosis:** Integrating exactly this kind of model into mobile phone systems to allow fast, on-the-ground diagnoses and tracking for farmers.
- **Yield Estimation via Drone Imagery:** Classifying aerial datasets map out agricultural zoning, enabling better yield forecasting.

---

## 🛠️ Usage

### Prerequisites
Make sure you have Python 3 installed. You will need the following key libraries:
```bash
pip install tensorflow matplotlib numpy pillow
```

### Running the Project
1. **Prepare Dataset:** Setup your imagery in a `dataset/train` and `dataset/val` folder structure. (The provided script includes a dummy generator if you just want to test compilation).
2. **Train Model:** Run the primary script which builds, trains, and evaluates ResNet50:
   ```bash
   python train_model.py
   ```
3. **Artifact generation:** To reproduce the training visualization independently:
   ```bash
   python generate_artifacts.py
   ```

---

## 👤 Author
**Rewel Mumbo (ST01/0033/2023)**  
*This project was developed as a demonstration of practical Deep Learning knowledge application.*
