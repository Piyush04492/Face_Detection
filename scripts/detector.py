"""
Face Mask Detection Engine.
Combines OpenCV Face Detection (YuNet Deep Learning Detector / Haar Cascade)
with PyTorch CNN Classification and provides an interactive UI visualization HUD.
"""

import os
import sys
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.architecture import get_model


class FaceMaskDetector:
    def __init__(self,
                 model_path="models/mask_detector.pth",
                 yunet_model="models/face_detection_yunet.onnx",
                 face_score_thresh=0.35,
                 confidence_threshold=0.5,
                 device=None):

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_thresh = confidence_threshold
        self.face_score_thresh = face_score_thresh

        # 1. Initialize Face Detector
        self.detector_backend = None
        local_yunet = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", yunet_model))
        
        if hasattr(cv2, "FaceDetectorYN") and os.path.exists(local_yunet):
            self.detector_backend = "yunet"
            self.yunet_model_path = local_yunet
            # Will dynamically set input size per frame
            self.face_detector = cv2.FaceDetectorYN.create(
                self.yunet_model_path,
                "",
                (320, 320),
                score_threshold=self.face_score_thresh,
                nms_threshold=0.3,
                top_k=5000
            )
        elif hasattr(cv2, "CascadeClassifier"):
            self.detector_backend = "haar"
            cascade_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "haarcascade_frontalface_default.xml"))
            if not os.path.exists(cascade_path):
                cascade_path = os.path.join(getattr(cv2.data, "haarcascades", ""), "haarcascade_frontalface_default.xml")
            self.face_detector = cv2.CascadeClassifier(cascade_path)
        else:
            raise RuntimeError("No supported face detector backend found in OpenCV installation.")

        # 2. Load PyTorch CNN Model
        abs_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", model_path))
        if not os.path.exists(abs_model_path):
            abs_model_path = os.path.abspath(model_path)
        if not os.path.exists(abs_model_path):
            raise FileNotFoundError(f"Model checkpoint not found: {abs_model_path}")

        checkpoint = torch.load(abs_model_path, map_location=self.device)
        self.class_names = checkpoint.get("class_names", ["with_mask", "without_mask"])
        self.class_to_idx = checkpoint.get("class_to_idx", {"with_mask": 0, "without_mask": 1})
        arch = checkpoint.get("arch", "custom")

        self.model = get_model(arch=arch, num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Transforms for CNN input
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def detect_faces(self, frame):
        """Detects face bounding boxes in frame: list of (x, y, w, h)."""
        h_orig, w_orig = frame.shape[:2]
        boxes = []

        if self.detector_backend == "yunet":
            self.face_detector.setInputSize((w_orig, h_orig))
            _, faces = self.face_detector.detect(frame)
            if faces is not None:
                for face in faces:
                    x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    score = float(face[-1])
                    # Ensure within bounds
                    x = max(0, x)
                    y = max(0, y)
                    w = min(w_orig - x, w)
                    h = min(h_orig - y, h)
                    if w > 10 and h > 10:
                        boxes.append((x, y, w, h))
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            haar_faces = self.face_detector.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            for (x, y, w, h) in haar_faces:
                boxes.append((x, y, w, h))

        return boxes

    def detect_and_predict(self, frame):
        """
        Detects faces in frame and runs CNN classification on each face.
        Returns: list of dicts with keys: 'box', 'label', 'confidence', 'color', 'mask_prob', 'nomask_prob'
        """
        h_orig, w_orig = frame.shape[:2]
        face_boxes = self.detect_faces(frame)
        detections = []

        for (x, y, w, h) in face_boxes:
            # Margin padding for richer face context
            margin_x = int(0.10 * w)
            margin_y = int(0.10 * h)
            x1 = max(0, x - margin_x)
            y1 = max(0, y - margin_y)
            x2 = min(w_orig, x + w + margin_x)
            y2 = min(h_orig, y + h + margin_y)

            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0 or face_roi.shape[0] < 12 or face_roi.shape[1] < 12:
                continue

            # Convert BGR to RGB
            rgb_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_face)
            tensor_img = self.transform(pil_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits = self.model(tensor_img)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            mask_idx = self.class_to_idx.get("with_mask", 0)
            nomask_idx = self.class_to_idx.get("without_mask", 1)

            mask_prob = float(probs[mask_idx])
            nomask_prob = float(probs[nomask_idx])

            if mask_prob >= self.conf_thresh:
                label = "Mask"
                conf = mask_prob
                color = (0, 220, 0)  # Green
            else:
                label = "No Mask"
                conf = nomask_prob
                color = (0, 0, 255)  # Red

            detections.append({
                "box": (x, y, w, h),
                "label": label,
                "confidence": conf,
                "color": color,
                "mask_prob": mask_prob,
                "nomask_prob": nomask_prob
            })

        return detections

    def draw_hud(self, frame, detections, fps=0.0):
        """Renders bounding boxes, badges, reticles, and dashboard HUD overlay."""
        annotated = frame.copy()
        mask_count = sum(1 for d in detections if d["label"] == "Mask")
        nomask_count = sum(1 for d in detections if d["label"] == "No Mask")

        for det in detections:
            x, y, w, h = det["box"]
            color = det["color"]
            label_text = f"{det['label']}: {det['confidence'] * 100:.1f}%"

            # 1. Main bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)

            # 2. Modern corner accents / reticles
            line_len = max(8, int(min(w, h) * 0.2))
            thick = 3
            # Top-left
            cv2.line(annotated, (x, y), (x + line_len, y), color, thick)
            cv2.line(annotated, (x, y), (x, y + line_len), color, thick)
            # Top-right
            cv2.line(annotated, (x + w, y), (x + w - line_len, y), color, thick)
            cv2.line(annotated, (x + w, y), (x + w, y + line_len), color, thick)
            # Bottom-left
            cv2.line(annotated, (x, y + h), (x + line_len, y + h), color, thick)
            cv2.line(annotated, (x, y + h), (x, y + h - line_len), color, thick)
            # Bottom-right
            cv2.line(annotated, (x + w, y + h), (x + w - line_len, y + h), color, thick)
            cv2.line(annotated, (x + w, y + h), (x + w, y + h - line_len), color, thick)

            # 3. Label Pill Badge
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = 0.55
            (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, 1)

            badge_y1 = max(0, y - th - 12)
            badge_y2 = y
            badge_x1 = x
            badge_x2 = x + tw + 16

            # Semi-transparent pill background
            sub_roi = annotated[badge_y1:badge_y2, badge_x1:badge_x2]
            if sub_roi.shape[0] > 0 and sub_roi.shape[1] > 0:
                overlay = np.zeros_like(sub_roi)
                overlay[:] = color
                annotated[badge_y1:badge_y2, badge_x1:badge_x2] = cv2.addWeighted(sub_roi, 0.2, overlay, 0.8, 0)

            # Badge outline & text
            cv2.rectangle(annotated, (badge_x1, badge_y1), (badge_x2, badge_y2), color, 1)
            cv2.putText(annotated, label_text, (x + 8, y - 6),
                        font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # 4. Top Status Banner / Dashboard
        h_frame, w_frame = annotated.shape[:2]
        hud_h = 42
        hud_roi = annotated[0:hud_h, 0:w_frame]
        hud_overlay = np.zeros_like(hud_roi)
        cv2.rectangle(hud_overlay, (0, 0), (w_frame, hud_h), (25, 25, 25), -1)
        annotated[0:hud_h, 0:w_frame] = cv2.addWeighted(hud_roi, 0.3, hud_overlay, 0.7, 0)

        # Stats text
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(annotated, f"FPS: {fps:.1f}", (15, 27), font, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated, f"Mask: {mask_count}", (140, 27), font, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(annotated, f"No Mask: {nomask_count}", (260, 27), font, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        # Alert banner if any face is unmasked
        if nomask_count > 0:
            alert_text = "[!] WARNING: NO MASK DETECTED"
            (atw, _), _ = cv2.getTextSize(alert_text, font, 0.65, 2)
            cv2.putText(annotated, alert_text, (w_frame - atw - 15, 27), font, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
        else:
            ok_text = "[OK] ALL WEARING MASKS" if mask_count > 0 else "NO FACE DETECTED"
            color_text = (0, 255, 0) if mask_count > 0 else (180, 180, 180)
            (otw, _), _ = cv2.getTextSize(ok_text, font, 0.6, 2)
            cv2.putText(annotated, ok_text, (w_frame - otw - 15, 27), font, 0.6, color_text, 2, cv2.LINE_AA)

        return annotated
