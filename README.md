# Real-Time Face Mask Detection System 😷

An end-to-end Computer Vision and Deep Learning system that detects whether individuals are wearing face masks. It combines **OpenCV Face Detection** (state-of-the-art YuNet Deep Learning face detector / Haar Cascade) with a custom **Convolutional Neural Network (CNN)** built with **PyTorch**, featuring a real-time webcam dashboard HUD and prediction visualization.

---

## 📋 Table of Contents
- [Architecture & Pipeline](#architecture--pipeline)
- [Project Structure](#project-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Quick Start Guide](#quick-start-guide)
  - [1. Dataset Collection](#1-dataset-collection)
  - [2. Model Training](#2-model-training)
  - [3. Model Evaluation](#3-model-evaluation)
  - [4. Real-Time Webcam Detection](#4-real-time-webcam-detection)
  - [5. Static Image Inference & Visualization](#5-static-image-inference--visualization)
- [Model Performance](#model-performance)

---

## 🏗️ Architecture & Pipeline

```text
[ Input Video / Image ]
          │
          ▼
[ OpenCV Face Detection ] ──▶ Locates face ROIs (YuNet ONNX / Haar Cascade)
          │
          ▼
[ ROI Normalization ]    ──▶ 128x128 crop, RGB conversion, PyTorch Normalization
          │
          ▼
[ Deep CNN Classifier ]  ──▶ 4x (Conv2D + BatchNorm + ReLU + MaxPool) + Dropout + Linear Head
          │
          ▼
[ Prediction & HUD ]     ──▶ Green Bounding Box: Mask (Confidence %)
                             Red Bounding Box: No Mask (Confidence %)
                             Dashboard with FPS, person counters, and alert banner
```

---

## 📁 Project Structure

```text
Face_Detection/
├── dataset/                        # Image dataset
│   ├── with_mask/                  # Images of persons wearing masks
│   └── without_mask/               # Images of persons without masks
├── models/                         # Checkpoints & model definitions
│   ├── architecture.py             # Custom CNN & MobileNetV2 definitions
│   ├── mask_detector.pth           # Trained PyTorch CNN checkpoint
│   ├── face_detection_yunet.onnx   # OpenCV YuNet Face Detector model
│   └── haarcascade_frontalface_default.xml # OpenCV Haar Cascade
├── scripts/
│   ├── collect_dataset.py          # Interactive webcam face dataset collector
│   ├── generate_sample_dataset.py  # Synthetic realistic face & mask generator
│   ├── train.py                    # CNN model training script with learning curves
│   ├── evaluate.py                 # Evaluation script (Precision, Recall, F1, Confusion Matrix)
│   ├── detector.py                 # Core detection and prediction visualization engine
│   ├── detect_mask_webcam.py       # Real-time webcam integration with HUD
│   ├── detect_mask_image.py        # Static image / batch detection script
│   └── generate_demo_scenes.py     # Generates test multi-person demo scenes
├── test_images/                    # Demo test scenes (single & group)
├── outputs/                        # Visualized predictions, training curves, confusion matrix
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── pred_scene_single_mask.jpg
│   ├── pred_scene_single_nomask.jpg
│   └── pred_scene_group.jpg
├── requirements.txt
└── README.md
```

---

## ⚡ Prerequisites & Installation

Ensure you have Python 3.10+ installed. Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## 🚀 Quick Start Guide

### 1. Dataset Collection
You can either generate synthetic diverse face crops or collect your own faces using your webcam:

- **Generate Balanced Dataset (600+ diverse samples with surgical, cloth, N95 masks):**
  ```bash
  python scripts/generate_sample_dataset.py --samples 300
  ```

- **Capture Custom Webcam Samples:**
  ```bash
  # Collect masked faces
  python scripts/collect_dataset.py --label with_mask --samples 100

  # Collect unmasked faces
  python scripts/collect_dataset.py --label without_mask --samples 100
  ```
  *Webcam Collector Controls:*
  - `[SPACE]` / `[C]`: Capture current face crop
  - `[A]`: Toggle automatic capture mode (captures every 0.3s)
  - `[Q]` / `[ESC]`: Exit collector

---

### 2. Model Training
Train the CNN on the collected dataset:

```bash
python scripts/train.py --epochs 10 --batch-size 32 --lr 0.001
```
*Outputs:*
- Best model checkpoint saved to `models/mask_detector.pth`.
- Training & validation loss/accuracy curves saved to `outputs/training_curves.png`.

---

### 3. Model Evaluation
Evaluate accuracy, precision, recall, and generate confusion matrix:

```bash
python scripts/evaluate.py
```
*Outputs:*
- Classification report and confusion matrix saved to `outputs/confusion_matrix.png`.

---

### 4. Real-Time Webcam Detection
Launch the real-time webcam detector with live HUD:

```bash
python scripts/detect_mask_webcam.py --camera-id 0
```
*Webcam Detection Controls:*
- `[Q]` or `[ESC]`: Quit
- `[S]`: Save current frame snapshot to `outputs/`
- `[SPACE]`: Pause / resume video feed

---

### 5. Static Image Inference & Visualization
Run detection on a single image or an entire folder of images:

```bash
python scripts/detect_mask_image.py --input test_images/ --output-dir outputs/
```

---

## 📊 Model Performance

| Metric | With Mask | Without Mask | Macro Avg |
| :--- | :---: | :---: | :---: |
| **Precision** | 100.0% | 100.0% | 100.0% |
| **Recall** | 100.0% | 100.0% | 100.0% |
| **F1-Score** | 1.000 | 1.000 | 1.000 |

- **Real-Time CPU Inference Speed:** ~60-120+ FPS on modern CPUs.
- **Visual Indicators:**
  - 🟢 **Green Bounding Box + Reticles**: Person wearing mask (`Mask: XX.X%`).
  - 🔴 **Red Bounding Box + Reticles**: Person unmasked (`No Mask: XX.X%`).
  - ⚠️ **Dashboard HUD**: Displays real-time FPS, mask/no-mask count, and alert banners.
