# Yet The Faces

A research tool for exploring and comparing face detection and recognition models. Built with Gradio for an interactive web interface.

Compare **7 detection models** and **4 recognition models** side by side, run live webcam detection, anonymize faces, and explore model architectures -- all from your browser.

## Features

- **Detect** -- Choose from 7 face detection models, upload an image or capture from webcam
- **Compare** -- Run 6 models on the same image side by side (see which finds more faces, which is faster)
- **Recognize** -- Register faces and test recognition with 4 different models
- **Anonymize** -- Blur, pixelate, black-out, or replace faces with emoji
- **Live** -- Real-time webcam face detection and anonymization
- **Models** -- Detailed information about each model's architecture, training data, and paper

## Detection Models

| Model | Year | Speed | Notes |
|-------|------|-------|-------|
| **YuNet** | 2023 | Very fast | OpenCV DNN, lightweight (75KB) |
| **Haar Cascade** | 2001 | Fast | Classic OpenCV, frontal faces only |
| **MTCNN** | 2016 | Medium | Multi-task cascaded CNN, good landmarks |
| **MediaPipe** | 2019 | Fast | Google, optimized for mobile/real-time |
| **InsightFace** (SCRFD) | 2021 | Medium | Best accuracy, includes age/gender |
| **YOLOv10-Face** | 2024 | Fast | YOLO architecture adapted for faces |
| **RetinaFace** | 2019 | Slow | Dense face detector, requires TensorFlow |

## Recognition Models

| Model | Year | Embedding | Notes |
|-------|------|-----------|-------|
| **ArcFace** | 2018 | 512D | State-of-the-art, via InsightFace |
| **FaceNet** | 2015 | 512D | Google, triplet loss training |
| **SFace** | 2021 | 128D | OpenCV DNN, lightweight |
| **DeepFace** | 2024 | 512D | Meta wrapper, Facenet512 backend |

## Requirements

- **Python 3.10 - 3.12** (3.13+ is NOT compatible with TensorFlow/MediaPipe)
- ~4GB RAM recommended
- Webcam (optional, for live detection)

## Installation

### Using Conda (Recommended)

```bash
# Create environment
conda create -n facetools python=3.12 -y
conda activate facetools

# Install dependencies
pip install -r requirements.txt
```

### Using pip/venv

```bash
python3.12 -m venv venv
source venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

### Optional: RetinaFace (slow, TensorFlow-based)

```bash
pip install retina-face tensorflow>=2.13.0
```

## Model Downloads

Most models are **automatically downloaded** on first use. Two models need manual setup:

| Model | Auto-download? | Notes |
|-------|---------------|-------|
| YuNet | Yes | Downloaded from OpenCV Zoo on first run |
| Haar | Yes | Built into OpenCV |
| MTCNN | Yes | Downloaded by facenet-pytorch |
| MediaPipe | Yes | Downloaded on first use |
| InsightFace | Yes | buffalo_l model (~300MB, to `~/.insightface/`) |
| RetinaFace | Yes | Downloaded on first use (needs tensorflow) |
| **YOLOv10-Face** | **No** | Download `yolov10n-face.pt` and place in project root |
| **SFace** | **No** | Download `face_recognition_sface_2021dec.onnx` and place in project root |

### YOLOv10-Face

Download from [GitHub](https://github.com/akanametov/yolov10-face) or use:
```bash
# Check the releases page for the latest yolov10n-face.pt
```

### SFace

Download from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface):
```bash
wget https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

## Usage

```bash
conda activate facetools
python faceanalysistool.py
```

Open http://localhost:7860 in your browser.

### Options

```bash
# Different port
python faceanalysistool.py --port 7861

# Share publicly (generates a Gradio link)
python faceanalysistool.py --share
```

### Tabs Overview

1. **Live** -- Select a model and start real-time webcam detection
2. **Detect** -- Upload an image, pick a model, click "Detect Faces"
3. **Recognize** -- Load a recognition model, register faces by name, then test recognition on new images
4. **Anonymize** -- Upload an image, choose a method (blur, pixelate, black, white, emoji), click "Anonymize"
5. **Compare** -- Upload an image, click "Compare All Models" to see 6 detectors side by side
6. **Models** -- Read about each model's architecture, paper, and training data

## Troubleshooting

### Port already in use

```bash
lsof -ti:7860 | xargs kill -9
python faceanalysistool.py
```

### Segmentation fault

Usually caused by conflicting TensorFlow/MediaPipe versions. Make sure:
- You are using Python 3.12 (not 3.13+)
- mediapipe is exactly version 0.10.14
- No other conda/venv environments are accidentally active

```bash
conda deactivate  # deactivate any existing env
conda activate facetools
python faceanalysistool.py
```

### "No module named X"

You are using the wrong Python. Verify:
```bash
which python
# Should show: .../envs/facetools/bin/python
```

### RetinaFace is very slow

This is expected. RetinaFace uses TensorFlow on CPU and takes ~10 seconds per image. It is excluded from the Compare tab for this reason. Use InsightFace or YuNet for fast detection.

## Architecture

The entire application is a single Python file (`faceanalysistool.py`) with:
- `DetectorManager` -- Loads and runs face detection models
- `RecognizerManager` -- Loads and runs face recognition models
- `WebcamManager` -- Handles webcam capture
- Gradio UI with 6 tabs

## License

MIT
