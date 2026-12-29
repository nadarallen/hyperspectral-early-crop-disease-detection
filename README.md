# Hyperspectral Early Crop Disease Detection using HybridSN

![Deep Learning](https://img.shields.io/badge/DeepLearning-CNN-blue)
![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange)
![Python](https://img.shields.io/badge/Language-Python-green)
![Computer Vision](https://img.shields.io/badge/Domain-ComputerVision-red)
![Status](https://img.shields.io/badge/Status-Research-success)

A deep learning pipeline that detects crop disease at **pixel level** using hyperspectral imaging data.
The system processes raw ENVI `.hdr` spectral cubes and classifies each pixel into **Healthy, Stressed, or Diseased** categories using a **HybridSN architecture (3D CNN + 2D CNN)** achieving **92.8% validation accuracy**.

---

# Project Context and My Role

This is a team college major project. This repository is a fork of [Gauravch-dev/hyperspectral-early-crop-disease-detection](https://github.com/Gauravch-dev/hyperspectral-early-crop-disease-detection), where the original code and commit history live. Credit for the project belongs to the whole team.

**My role (Allen Nadar):**

* **Data cleaning:** preparing the raw hyperspectral data for training. The cleaning steps live in `crop_disease/preprocessing/` (`load_data.py`, `noise_removal.py`, `patch_extractor.py`).
* **Training the convolutional layers:** training the 3D and 2D convolutional layers of the HybridSN model in `crop_disease/models/hybridsn_model.py`.

**Result:** the model reaches 92.8% validation accuracy across the Healthy, Stressed and Diseased classes (see `crop_disease/models/classification_report.txt`, `confusion_matrix.png` and `training_curves.png`).

---

# Results in Pictures

| Which pixels were classified correctly | Training |
|---|---|
| ![Confusion matrix for the three classes, with most pixels on the diagonal](crop_disease/models/confusion_matrix.png) | ![Accuracy and loss over 19 epochs for training and validation data](crop_disease/models/training_curves.png) |

Classes: 0 = Healthy, 1 = Stressed, 2 = Diseased. The small notes in the picture titles are reading hints that the script always prints, not findings. Training accuracy keeps rising while validation accuracy moves between about 88 and 93 %, so the model fits the training rows better than new ones.

---

# How It Works

A normal photo stores three colours per pixel. A hyperspectral camera stores hundreds of narrow colour bands, many of them invisible to us. A sick plant changes some of those bands before a person can see anything. The model learns those changes.

```mermaid
flowchart LR
    Cube["Hyperspectral<br/>image"] --> Signals["Raw spectrum<br/>+ how it changes"]
    Signals --> PCA["Keep the 90 most<br/>useful values"]
    PCA --> Patch["Cut a 7×7 patch<br/>around each pixel"]
    Patch --> Net["HybridSN<br/>neural network"]
    Net --> Class["Healthy, Stressed<br/>or Diseased"]
    Class --> Map["Map of the field"]
    Map --> Box["Boxes around<br/>affected areas"]
```

1. **Load.** The image and the labels are read from ENVI files into one table of pixels.
2. **Describe each pixel.** Besides the raw spectrum, the first and second derivative are used: how fast the curve rises or falls. PCA reduces each of the three to 30 values.
3. **Add the surroundings.** The network sees a 7×7 patch, so it knows a pixel's neighbours too.
4. **Train and test on different rows.** The top 80 % of the image is for training, the bottom 20 % for testing.
5. **Classify.** 3D layers look at colour and shape together, 2D layers refine the shape, and the last layer gives a probability for each class.
6. **Show.** The classes are drawn as a map, and larger stressed or diseased areas get a box, graded by how confident the model is.

| Part | What it does | Code |
|---|---|---|
| Preprocessing | Loading, derivatives, PCA, patches | `crop_disease/preprocessing/` |
| Model | HybridSN, training, evaluation pictures | `crop_disease/models/` |
| Region detection | Finds and grades stressed or diseased areas | `crop_disease/object_classification/` |
| Pipeline | Runs all steps in order | `crop_disease/main.py` |

> **Known limits:** the class labels come from a nitrogen-level map, not from a plant doctor's diagnosis. The 20 % test rows were also used to pick the best model, so the result on completely new fields may be lower. The dataset, the trained model and the `crop_disease/results/` scripts are not in this repository, so `main.py` does not run from a fresh clone.

---

# Project Overview

Traditional RGB crop monitoring fails to detect early-stage disease because visible symptoms appear only after significant plant damage.

Hyperspectral imaging captures hundreds of spectral bands including near-infrared wavelengths, enabling detection of biochemical stress signals such as:

* chlorophyll degradation
* water content changes
* pigment variation

This project builds an end-to-end AI pipeline that converts raw hyperspectral data into disease maps and severity dashboards.

---

# Key Features

* Pixel-level crop disease classification
* HybridSN architecture combining 3D CNN and 2D CNN
* PCA-based dimensionality reduction for hyperspectral bands
* Spectral derivative feature extraction using Savitzky-Golay filtering
* Spatially-aware train-test split to prevent data leakage
* Confidence heatmap for prediction reliability
* Bounding box detection for infected crop regions
* Synthetic data generation for robustness testing
* Automated 6-step pipeline from raw data to disease visualization

---

# Tech Stack

### AI / ML

* TensorFlow / Keras
* HybridSN (3D CNN + 2D CNN)
* Squeeze-and-Excitation Attention block
* PCA (Principal Component Analysis)
* Savitzky-Golay spectral derivatives

### Data Processing

* NumPy
* SciPy
* scikit-learn
* scikit-image

### Visualization

* Matplotlib
* Seaborn

### Data Format

* ENVI hyperspectral format (.hdr)
* NumPy arrays (.npy)
* Pickle serialization (.pkl)

### Environment

* Python 3.10+
* CUDA GPU acceleration

---

# System Pipeline

Raw hyperspectral cube (.hdr)

↓

Spectral preprocessing

↓

Dimensionality reduction using PCA

↓

7×7 spatial patch extraction

↓

HybridSN deep learning model training

↓

Pixel-wise disease classification

↓

Confidence heatmap generation

↓

Disease region detection using morphological operations

↓

Final disease visualization dashboard

---

# Architecture

HybridSN model structure:

3D Convolution layers learn joint spectral-spatial features

↓

Feature reshaping

↓

2D Convolution layers refine spatial patterns

↓

Squeeze-and-Excitation block enhances important channels

↓

Dense classifier outputs probability scores

---

# Model Performance

Validation Accuracy: 92.8%

Classes:

* Healthy
* Stressed
* Diseased

Evaluation outputs:

* confusion matrix
* classification report
* confidence heatmap
* disease detection map

---

# Important Functionalities

### Triple-channel spectral feature extraction

Combines:

* raw spectrum
* first derivative
* second derivative

Improves detection of plant biochemical stress signals.

### Leakage-free spatial train-test split

Training and test pixels are separated spatially to prevent overlapping patches.

### Memory-efficient training

Patch batches streamed dynamically to GPU to reduce memory usage.

### Chunk-wise inference

Processes large hyperspectral images without RAM overflow.

### Severity grading

Detected disease regions categorized into:

* Low
* Moderate
* High
* Critical

based on confidence scores.

---

# Setup Instructions

## Requirements

Python 3.10+

TensorFlow 2.11

NumPy

SciPy

scikit-learn

scikit-image

Matplotlib

Seaborn

spectral library

CUDA (optional for GPU)

---

## Installation

Clone repository

git clone https://github.com/nadarallen/hyperspectral-early-crop-disease-detection.git

cd hyperspectral-early-crop-disease-detection/crop_disease

Create virtual environment

python -m venv gpu_env

Activate environment

Windows:
gpu_env\Scripts\activate

Mac/Linux:
source gpu_env/bin/activate

Install dependencies

pip install tensorflow numpy scipy scikit-learn scikit-image matplotlib seaborn spectral

---

## Run Pipeline

python main.py

Pipeline automatically executes:

1. Data loading
2. PCA preprocessing
3. Patch extraction
4. Model training
5. Evaluation
6. Disease map generation

---

# Future Improvements

* real-time drone-based hyperspectral detection
* mobile dashboard for farmers
* multi-crop dataset expansion
* improved disease severity prediction
* integration with IoT farm sensors

---

# Applications

precision agriculture

early disease detection

crop monitoring

smart farming systems

yield optimization

agricultural AI research

---
