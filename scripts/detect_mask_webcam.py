"""
Real-Time Face Mask Detection via Webcam.
Streams video from connected webcam, detects faces using OpenCV,
classifies with the trained CNN, and displays prediction HUD.
"""

import os
import sys
import argparse
import time
import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.detector import FaceMaskDetector


def run_webcam(camera_id=0,
               model_path="models/mask_detector.pth",
               conf_thresh=0.5,
               output_dir="outputs"):

    os.makedirs(output_dir, exist_ok=True)
    print("=" * 65)
    print("      REAL-TIME FACE MASK DETECTION SYSTEM")
    print("=" * 65)
    print(f"[*] Initializing detector with model: {model_path}")

    detector = FaceMaskDetector(model_path=model_path, confidence_threshold=conf_thresh)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[!] Error: Could not open camera {camera_id}.")
        print("    Please check device connection or try --camera-id 1")
        return

    # Set camera resolution (720p or 480p default)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("[*] Camera stream connected successfully!")
    print("\nKeyboard Controls:")
    print("  [Q] or [ESC] : Quit application")
    print("  [S]         : Save annotated snapshot to outputs/")
    print("  [SPACE]     : Pause / Resume live feed")
    print("=" * 65 + "\n")

    fps = 0.0
    frame_count = 0
    start_time = time.time()
    paused = False
    last_frame = None

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[!] End of video stream or failed to grab frame.")
                break

            # Mirror horizontal flip for natural webcam view
            frame = cv2.flip(frame, 1)

            # Perform detection & prediction
            detections = detector.detect_and_predict(frame)

            # Calculate FPS
            frame_count += 1
            elapsed = time.time() - start_time
            if elapsed >= 0.5:
                fps = frame_count / elapsed
                frame_count = 0
                start_time = time.time()

            # Render visualization HUD
            display_frame = detector.draw_hud(frame, detections, fps=fps)
            last_frame = display_frame.copy()
        else:
            display_frame = last_frame.copy()
            # Draw paused badge
            cv2.putText(display_frame, "[PAUSED]", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow("Face Mask Detection - Real-Time", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):  # 'q' or ESC
            print("[*] Exiting application.")
            break
        elif key in (ord('s'), ord('S')):
            timestamp = int(time.time())
            save_path = os.path.join(output_dir, f"snapshot_{timestamp}.jpg")
            cv2.imwrite(save_path, display_frame)
            print(f"[✓] Saved snapshot: {save_path}")
        elif key == 32:  # SPACE
            paused = not paused
            print(f"[*] Stream {'PAUSED' if paused else 'RESUMED'}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Face Mask Detector.")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam device ID (default: 0)")
    parser.add_argument("--model-path", type=str, default="models/mask_detector.pth", help="Trained model path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for saved frames")
    args = parser.parse_args()

    run_webcam(camera_id=args.camera_id,
               model_path=args.model_path,
               conf_thresh=args.threshold,
               output_dir=args.output_dir)
