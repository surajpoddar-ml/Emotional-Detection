# Emotion Detection Using AI & Machine Learning

A medium-level facial emotion recognition system built in Python using a Convolutional Neural Network (CNN), OpenCV Haar cascade face detection, and a multi-tab Streamlit dashboard. Trained on the **FER-2013** dataset (`35,887` 48x48 grayscale facial images) to classify seven emotions:

**Angry · Disgust · Fear · Happy · Sad · Surprise · Neutral**

---

## Key Features

- **CNN Emotion Classifier (`EmotionCNN`)**: 4-stage convolutional network (`1,174,695` parameters) with `BatchNorm2d`, spatial `Dropout2d`, `AdaptiveAvgPool2d`, and a regularized linear classifier head.
- **OpenCV Face Detection**: Frontal face detection via Haar cascades (`haarcascade_frontalface_default.xml`), bounding box overlays, and automatic 48x48 grayscale cropping.
- **Image Upload & Multi-Face Inference**: Upload JPG/JPEG/PNG photos to detect all faces, render predicted emotion labels with confidence scores, and inspect full 7-class probability bar charts.
- **Real-Time Webcam Mode**: Live OpenCV webcam stream (both standalone CLI and inside Streamlit) with rolling frame probability smoothing (`ProbabilitySmoother`) and FPS display.
- **Training, Evaluation & Visualization**: End-to-end scripts for FER-2013 dataset exploration, training with `AdamW` + `ReduceLROnPlateau` + early stopping, test set evaluation, and report plots.

---

## Project Structure

```text
Emotional-Detection/
├── app.py                         # Streamlit dashboard (Upload, Webcam, Metrics)
├── requirements.txt               # Python dependencies
├── README.md
├── models/
│   ├── emotion_cnn.pt             # Trained EmotionCNN weights (best val checkpoint)
│   └── training_history.json      # Epoch-by-epoch loss, accuracy, and LR log
├── reports/
│   ├── class_distribution.png     # FER-2013 split & class count chart
│   ├── sample_faces.png           # Sample 48x48 faces across all 7 classes
│   ├── training_curves.png        # Train vs. validation accuracy and loss curves
│   ├── confusion_matrix.png       # Test confusion matrix (5,390 samples)
│   └── evaluation_metrics.json    # Overall and per-class precision, recall, F1
├── src/
│   ├── config.py                  # Paths, hyperparameters, image/class constants
│   ├── data/
│   │   ├── download.py            # FER-2013 parquet downloader / local CSV loader
│   │   ├── explore.py             # Split counts & visualization generator
│   │   ├── labels.py              # Emotion ID mappings and color palettes
│   │   ├── preprocess.py          # Pixel parsing, normalization, augmentation
│   │   └── dataset.py             # PyTorch Dataset and DataLoader builders
│   ├── model/
│   │   ├── cnn.py                 # EmotionCNN architecture and model summary
│   │   └── checkpoint.py          # Checkpoint save/load utilities
│   ├── training/
│   │   ├── trainer.py             # Epoch loop, scheduler, early stopping
│   │   ├── train.py               # Training CLI entry point
│   │   └── evaluate.py            # Test evaluation & confusion matrix metrics
│   ├── utils/
│   │   └── visualization.py       # Training curve & confusion matrix plotters
│   └── vision/
│       ├── face_detector.py       # OpenCV Haar cascade detector & box drawing
│       ├── predictor.py           # Single/multi-face emotion & confidence engine
│       └── webcam.py              # Standalone real-time webcam runner
└── tests/
    ├── test_preprocess.py
    ├── test_model.py
    └── test_inference.py
```

---

## Tech Stack

- **Deep Learning**: PyTorch (`torch`)
- **Computer Vision**: OpenCV (`opencv-python`)
- **Data & Math**: NumPy, Pandas, PyArrow
- **Visualization**: Matplotlib
- **Web Interface**: Streamlit, Pillow

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard includes three tabs:
1. **Image Upload**: Upload an image, detect faces, and view emotion + confidence scores.
2. **Live Webcam**: Stream real-time webcam predictions or capture a browser snapshot.
3. **Model Metrics**: Inspect test accuracy, per-class precision/recall/F1, and saved plots.

### 3. Standalone Webcam Mode (OpenCV Window)

```bash
python -m src.vision.webcam --camera 0
```

Press `Q` or `ESC` to close the webcam window.

### 4. Dataset Exploration, Training & Evaluation

Download FER-2013 (`25,117` train / `5,380` validation / `5,390` test samples) and generate exploration charts:

```bash
python -m src.data.download
python -m src.data.explore
```

Retrain the CNN model and run evaluation:

```bash
python -m src.training.train --epochs 12
python -m src.training.evaluate
```

### 5. Run Tests

```bash
python -m unittest discover tests -v
```

---

## Model Performance (FER-2013)

Evaluated on the held-out FER-2013 test split (`5,390` images) using the best validation checkpoint (`62.58%` validation accuracy at epoch 10):

| Metric | Value |
|---|---|
| Test Accuracy | **61.56%** |
| Best Validation Accuracy | **62.58%** (Epoch 10) |
| Macro F1 Score | **0.546** |

| Emotion | Precision | Recall | F1 Score | Support |
|---|---|---|---|---|
| Angry | 0.564 | 0.477 | 0.517 | 744 |
| Disgust | 0.500 | 0.193 | 0.278 | 83 |
| Fear | 0.468 | 0.307 | 0.371 | 769 |
| Happy | 0.774 | 0.881 | 0.824 | 1,349 |
| Sad | 0.477 | 0.553 | 0.512 | 913 |
| Surprise | 0.713 | 0.737 | 0.725 | 601 |
| Neutral | 0.569 | 0.617 | 0.592 | 931 |

![Training Curves](reports/training_curves.png)
![Confusion Matrix](reports/confusion_matrix.png)
