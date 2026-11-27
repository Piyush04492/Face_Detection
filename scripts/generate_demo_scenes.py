"""
Generates multi-person and single-person demo test scenes
to test OpenCV face detection and CNN mask classification end-to-end.
"""

import os
import sys
import random
import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.generate_sample_dataset import (
    draw_face_base, draw_mask_features, draw_unmasked_features,
    SKIN_TONES, HAIR_COLORS
)


def create_scene(persons, canvas_size=(640, 480), bg_color=(235, 230, 225)):
    """
    persons is a list of tuples: (center_x, center_y, scale, has_mask, skin_idx, hair_idx)
    """
    canvas = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)
    canvas[:] = bg_color

    # Add ambient background room details (e.g. wall gradient, floor)
    cv2.rectangle(canvas, (0, int(canvas_size[1] * 0.75)), (canvas_size[0], canvas_size[1]), (200, 195, 190), -1)
    cv2.line(canvas, (0, int(canvas_size[1] * 0.75)), (canvas_size[0], int(canvas_size[1] * 0.75)), (170, 165, 160), 2)

    for (px, py, scale, has_mask, s_idx, h_idx) in persons:
        # Create face patch
        base_size = int(180 * scale)
        patch = np.zeros((base_size, base_size, 3), dtype=np.uint8)
        skin = SKIN_TONES[s_idx % len(SKIN_TONES)]
        hair = HAIR_COLORS[h_idx % len(HAIR_COLORS)]

        cx, cy, rx, ry = draw_face_base(patch, skin, hair)
        if has_mask:
            draw_mask_features(patch, cx, cy, rx, ry)
        else:
            draw_unmasked_features(patch, cx, cy, rx, ry, skin)

        # Place patch into canvas
        x1 = max(0, px - base_size // 2)
        y1 = max(0, py - base_size // 2)
        x2 = min(canvas_size[0], x1 + base_size)
        y2 = min(canvas_size[1], y1 + base_size)

        patch_w = x2 - x1
        patch_h = y2 - y1
        if patch_w > 0 and patch_h > 0:
            canvas[y1:y2, x1:x2] = patch[:patch_h, :patch_w]

    return canvas


def generate_all_demo_scenes(output_dir="test_images"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Single person with mask
    scene1 = create_scene([
        (320, 240, 1.2, True, 1, 0)
    ], canvas_size=(640, 480))
    cv2.imwrite(os.path.join(output_dir, "scene_single_mask.jpg"), scene1)

    # 2. Single person without mask
    scene2 = create_scene([
        (320, 240, 1.2, False, 3, 2)
    ], canvas_size=(640, 480))
    cv2.imwrite(os.path.join(output_dir, "scene_single_nomask.jpg"), scene2)

    # 3. Group scene (3 people: 2 with mask, 1 without mask)
    scene3 = create_scene([
        (150, 240, 0.95, True, 0, 1),
        (320, 230, 1.05, False, 4, 3),
        (490, 245, 0.95, True, 2, 4)
    ], canvas_size=(640, 480))
    cv2.imwrite(os.path.join(output_dir, "scene_group.jpg"), scene3)

    print(f"[✓] Generated 3 demo test scenes in: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    generate_all_demo_scenes()
