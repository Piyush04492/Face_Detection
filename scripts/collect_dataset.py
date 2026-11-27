"""
Interactive Face Dataset Collector via Webcam.
Allows user to capture custom face samples for both classes:
  - 'with_mask'
  - 'without_mask'
using OpenCV face detection to automatically crop and store normalized face samples.
"""

import os
import sys
import argparse
import time
import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def collect_samples(label, num_samples=100, output_dir="dataset", camera_id=0):
    target_dir = os.path.join(output_dir, label)
    os.makedirs(target_dir, exist_ok=True)

    yunet_model = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet.onnx"))
    detector = None
    if hasattr(cv2, "FaceDetectorYN") and os.path.exists(yunet_model):
        detector = cv2.FaceDetectorYN.create(yunet_model, "", (640, 480), score_threshold=0.4)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[!] Error: Cannot open webcam device index {camera_id}.")
        print("    If using an external webcam, pass --camera-id <index>.")
        return

    print("=" * 60)
    print(f"Face Dataset Collector - Target Class: [{label.upper()}]")
    print(f"Saving to: {os.path.abspath(target_dir)}")
    print("Controls:")
    print("  [SPACE] / [C] : Capture current face crop")
    print("  [A]           : Toggle Auto-capture mode (captures every 0.3s)")
    print("  [Q] / [ESC]   : Quit collector")
    print("=" * 60)

    count = 0
    auto_mode = False
    last_auto_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        h_orig, w_orig = frame.shape[:2]

        display_frame = frame.copy()
        current_face_crop = None

        if detector:
            detector.setInputSize((w_orig, h_orig))
            _, faces = detector.detect(frame)
            if faces is not None:
                for face in faces:
                    x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    margin_x = int(0.12 * w)
                    margin_y = int(0.12 * h)
                    x1 = max(0, x - margin_x)
                    y1 = max(0, y - margin_y)
                    x2 = min(w_orig, x + w + margin_x)
                    y2 = min(h_orig, y + h + margin_y)
                    current_face_crop = frame[y1:y2, x1:x2]

                    color = (0, 255, 0) if label == "with_mask" else (0, 165, 255)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(display_frame, f"Face ({w}x{h})", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    break

        # Status Overlay HUD
        cv2.putText(display_frame, f"Class: {label}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Captured: {count}/{num_samples}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        mode_str = "AUTO (ON)" if auto_mode else "MANUAL (Press SPACE/C)"
        cv2.putText(display_frame, f"Mode: {mode_str}", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 255, 100) if auto_mode else (200, 200, 200), 2)

        cv2.imshow("Dataset Collection", display_frame)
        key = cv2.waitKey(1) & 0xFF

        now = time.time()
        should_save = False
        if auto_mode and (now - last_auto_time >= 0.3) and (current_face_crop is not None):
            should_save = True
            last_auto_time = now

        if key in (ord('c'), ord(' ')):
            should_save = True

        if should_save and current_face_crop is not None and current_face_crop.size > 0:
            resized_face = cv2.resize(current_face_crop, (128, 128), interpolation=cv2.INTER_AREA)
            filename = f"{label}_{int(time.time() * 1000)}_{count:04d}.jpg"
            filepath = os.path.join(target_dir, filename)
            cv2.imwrite(filepath, resized_face)
            count += 1
            print(f"[+] Saved {count}/{num_samples}: {filename}")
            if count >= num_samples:
                print(f"[✓] Completed collecting {num_samples} samples for {label}!")
                break

        elif key in (ord('a'), ord('A')):
            auto_mode = not auto_mode
            print(f"[*] Auto-capture toggled: {'ENABLED' if auto_mode else 'DISABLED'}")

        elif key in (ord('q'), 27):
            print("[*] Collector exited by user.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect face mask dataset via webcam.")
    parser.add_argument("--label", type=str, required=True, choices=["with_mask", "without_mask"],
                        help="Class label to collect ('with_mask' or 'without_mask')")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to capture")
    parser.add_argument("--output-dir", type=str, default="dataset", help="Base dataset directory")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam device ID (default 0)")
    args = parser.parse_args()

    collect_samples(args.label, args.samples, args.output_dir, args.camera_id)
