"""Object detection on a single image using YOLOv8.

Examples:
    python image_detection.py dog.jpg
    python image_detection.py path/to/image.jpg --output output.jpg
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection on an image.")
    parser.add_argument("image", nargs="?", default="dog.jpg", help="Path to the input image (default: dog.jpg)")
    parser.add_argument("--output", help="Optional path to save the annotated image")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = YOLO("yolov8n.pt")
    results = model(str(image_path))
    annotated_image = results[0].plot()

    if args.output:
        plt.imsave(args.output, annotated_image)
        print(f"Annotated image saved to {args.output}")

    plt.imshow(annotated_image)
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
