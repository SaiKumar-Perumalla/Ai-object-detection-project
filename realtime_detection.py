"""Real-time object detection from a webcam using YOLOv8 and OpenCV.

Run:
    python realtime_detection.py

Press 'q' in the video window to quit.
"""

import cv2
from ultralytics import YOLO


def main() -> None:
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam. Check that a camera is connected and not in use.")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            results = model(frame)
            annotated_frame = results[0].plot()

            cv2.imshow("YOLOv8 Real-Time Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
