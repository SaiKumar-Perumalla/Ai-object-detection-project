# AI Object Detection with YOLOv8

Real-time object detection on webcam video or a single image using Python, YOLOv8 (Ultralytics), OpenCV and Matplotlib.

## Overview

This project uses the pretrained YOLOv8n model to detect objects and draw bounding boxes with class labels and confidence scores. It supports two modes:

- **Webcam mode:** detects objects frame by frame from a live camera feed.
- **Image mode:** detects objects in one image file and displays the annotated result, with an option to save it.

## Features

- Real-time detection from a webcam using OpenCV
- Single-image detection from a file path
- Annotated output using YOLOv8's built-in plotting
- Optional saving of the annotated image
- Simple command-line usage

## Tech stack

- Python 3.8+
- Ultralytics YOLOv8 (`yolov8n.pt`)
- OpenCV
- Matplotlib

## Project structure

```text
Ai-object-detection-project/
├── realtime_detection.py   # Webcam detection
├── image_detection.py      # Single-image detection
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

The first run downloads the `yolov8n.pt` model weights automatically through Ultralytics if they are not already present.

## Usage

### Webcam (real-time)

```bash
python realtime_detection.py
```

A window opens showing the annotated camera feed. Press `q` to quit.

### Single image

```bash
python image_detection.py dog.jpg
```

Replace `dog.jpg` with the path to your own image. To also save the annotated result:

## Web demo (Streamlit)

`app.py` is a Streamlit web demo: upload a JPG or PNG image and YOLOv8 detects objects, showing the original and annotated images side by side with labels and confidence scores. Run it locally with:

## Live demo

Try the hosted Streamlit demo (image upload): https://sai-ai-object-detection.streamlit.app/


```bash
streamlit run app.py
```

The hosted demo is upload-based. Real-time webcam detection (`realtime_detection.py`) runs locally only. Note: `requirements.txt` uses `opencv-python-headless` for cloud hosting; for the local webcam window, install `opencv-python` instead.

```bash
python image_detection.py path/to/image.jpg --output output.jpg
```

## How it works

1. The script loads the pretrained `yolov8n.pt` model with Ultralytics.
2. In webcam mode, OpenCV captures frames one at a time; in image mode, the image file is passed directly to the model.
3. YOLOv8 returns detections for each frame/image.
4. The annotated result, with bounding boxes and labels, is displayed with OpenCV (webcam) or Matplotlib (image).

## Limitations

- Uses the small pretrained YOLOv8n model, so accuracy is limited compared with larger models or custom training.
- Webcam mode needs a connected camera that is not already in use by another application.
- No sample input/output images are included in the repository yet.

## Future improvements

- Add sample input and output images
- Support video files as input
- Add confidence-threshold and model-size options
- Log detected classes and counts to a file
