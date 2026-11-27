"""
Face Mask Detection on Static Images.
Runs face detection and CNN classification on an image or directory of images,
renders visualizations with bounding boxes and confidence scores, and saves results.
"""

import os
import sys
import argparse
import glob
import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.detector import FaceMaskDetector


def process_image(detector, image_path, output_path):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[!] Warning: Unable to read image at {image_path}")
        return None

    detections = detector.detect_and_predict(frame)
    annotated = detector.draw_hud(frame, detections, fps=0.0)

    cv2.imwrite(output_path, annotated)

    mask_count = sum(1 for d in detections if d["label"] == "Mask")
    nomask_count = sum(1 for d in detections if d["label"] == "No Mask")
    print(f"[✓] Processed: {os.path.basename(image_path)} -> Found {len(detections)} faces (Mask: {mask_count}, No Mask: {nomask_count})")
    print(f"    Saved to: {os.path.abspath(output_path)}")
    return detections


def run_image_detection(input_path,
                        output_dir="outputs",
                        model_path="models/mask_detector.pth",
                        conf_thresh=0.5,
                        face_thresh=0.25):

    os.makedirs(output_dir, exist_ok=True)
    detector = FaceMaskDetector(
        model_path=model_path,
        confidence_threshold=conf_thresh,
        face_score_thresh=face_thresh
    )

    if os.path.isfile(input_path):
        out_name = f"pred_{os.path.basename(input_path)}"
        out_path = os.path.join(output_dir, out_name)
        process_image(detector, input_path, out_path)
    elif os.path.isdir(input_path):
        valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        images = []
        for ext in valid_exts:
            images.extend(glob.glob(os.path.join(input_path, ext)))

        if not images:
            print(f"[!] No images found in {input_path}")
            return

        print(f"[*] Processing {len(images)} images from {input_path}...")
        for img_path in images:
            out_name = f"pred_{os.path.basename(img_path)}"
            out_path = os.path.join(output_dir, out_name)
            process_image(detector, img_path, out_path)
    else:
        print(f"[!] Error: {input_path} is neither a valid file nor directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run mask detection on static images.")
    parser.add_argument("--input", type=str, required=True, help="Path to input image or folder of images")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save visualized outputs")
    parser.add_argument("--model-path", type=str, default="models/mask_detector.pth", help="Trained model path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask classification confidence threshold")
    parser.add_argument("--face-threshold", type=float, default=0.1, help="Face detection score threshold")
    args = parser.parse_args()

    run_image_detection(
        input_path=args.input,
        output_dir=args.output_dir,
        model_path=args.model_path,
        conf_thresh=args.threshold,
        face_thresh=args.face_threshold
    )
