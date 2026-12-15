"""Streamlit web demo for YOLOv8 object detection.

Upload an image and the app runs the same YOLOv8n model used by
image_detection.py, then shows the annotated result and the detected
objects with confidence scores.

Note: this hosted demo is image-upload based. Real-time webcam detection
(realtime_detection.py) runs locally on your own machine.
"""

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


@st.cache_resource
def load_model():
    """Load YOLOv8n once; weights download automatically on first run."""
    return YOLO("yolov8n.pt")


st.set_page_config(page_title="AI Object Detection", page_icon="🔍")
st.title("AI Object Detection")
st.write(
    "Upload an image and YOLOv8 will detect and label the objects in it. "
    "This web demo works on uploaded images; the real-time webcam mode "
    "(`realtime_detection.py`) runs locally."
)

uploaded_file = st.file_uploader(
    "Choose an image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Could not read that file. Please upload a valid JPG or PNG image.")
        st.stop()

    with st.spinner("Loading model and running detection..."):
        try:
            model = load_model()
            results = model.predict(np.array(image), verbose=False)
        except Exception as exc:
            st.error(f"Detection failed: {exc}")
            st.stop()

    result = results[0]
    # result.plot() returns an annotated BGR image; convert to RGB for display.
    annotated = result.plot()[:, :, ::-1]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("Detected objects")
        st.image(annotated, use_container_width=True)

    detections = []
    for box in result.boxes:
        label = result.names[int(box.cls[0])]
        confidence = float(box.conf[0])
        detections.append((label, confidence))

    if detections:
        st.subheader(f"Found {len(detections)} object(s)")
        for label, confidence in sorted(detections, key=lambda d: -d[1]):
            st.write(f"- **{label}** — {confidence:.1%} confidence")
    else:
        st.info("No objects were detected in this image. Try a clearer photo.")
else:
    st.info("Upload a JPG or PNG image to run detection.")
