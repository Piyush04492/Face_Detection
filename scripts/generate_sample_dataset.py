"""
Synthetic Face & Mask Dataset Generator.
Generates realistic face samples (both with and without masks) covering varied
skin tones, lighting, facial features, and mask styles (surgical, N95, cloth).
Enables immediate training, evaluation, and end-to-end testing without requiring a webcam.
"""

import os
import argparse
import random
import numpy as np
import cv2


# Realistic skin tone palettes (BGR)
SKIN_TONES = [
    (178, 206, 255),  # Fair / porcelain
    (156, 188, 240),  # Light beige
    (135, 175, 230),  # Warm peach
    (110, 155, 215),  # Medium olive
    (85, 130, 195),   # Tan / bronze
    (60, 95, 155),    # Rich brown
    (45, 65, 110),    # Deep espresso
    (140, 160, 210)   # Golden tan
]

# Hair color palettes (BGR)
HAIR_COLORS = [
    (20, 20, 25),     # Jet black
    (30, 40, 60),     # Dark brown
    (45, 75, 120),    # Chestnut brown
    (80, 140, 180),   # Dirty blonde
    (60, 100, 175),   # Golden blonde
    (35, 55, 140),    # Auburn / red
    (160, 160, 165),  # Silver / gray
]

# Mask color palettes (BGR)
MASK_COLORS = [
    (220, 180, 70),   # Surgical blue / cyan
    (210, 160, 50),   # Deep cyan
    (235, 235, 240),  # Surgical white / N95
    (40, 40, 40),     # Formal black cloth
    (90, 80, 80),     # Charcoal gray cloth
    (180, 190, 120),  # Mint medical green
    (140, 90, 160),   # Navy cloth
    (110, 70, 70),    # Burgundy cloth
]


def draw_face_base(img, skin_color, hair_color):
    h, w = img.shape[:2]
    cx, cy = w // 2, int(h * 0.52)

    # 1. Background gradient / ambient backdrop
    bg_color = random.choice([
        (220, 220, 225), (200, 210, 215), (70, 70, 75),
        (230, 225, 220), (180, 190, 200), (45, 50, 55)
    ])
    img[:] = bg_color
    noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
    img[:] = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 2. Neck
    neck_w = int(w * 0.32)
    neck_color = tuple(max(0, int(c * 0.88)) for c in skin_color)
    cv2.rectangle(img, (cx - neck_w // 2, cy + 20), (cx + neck_w // 2, h), neck_color, -1)

    # 3. Head / Face Oval
    face_rx = int(w * 0.34)
    face_ry = int(h * 0.42)
    cv2.ellipse(img, (cx, cy), (face_rx, face_ry), 0, 0, 360, skin_color, -1)

    # 4. Hair (Behind & Top)
    hair_style = random.choice(["short", "medium", "curly", "buzz"])
    if hair_style == "short":
        cv2.ellipse(img, (cx, int(cy - face_ry * 0.45)), (face_rx + 8, int(face_ry * 0.65)),
                    0, 180, 360, hair_color, -1)
    elif hair_style == "medium":
        cv2.ellipse(img, (cx, int(cy - face_ry * 0.3)), (face_rx + 14, int(face_ry * 0.9)),
                    0, 170, 370, hair_color, -1)
        # Side bangs
        cv2.ellipse(img, (cx - face_rx, cy), (12, int(face_ry * 0.6)), 0, 0, 360, hair_color, -1)
        cv2.ellipse(img, (cx + face_rx, cy), (12, int(face_ry * 0.6)), 0, 0, 360, hair_color, -1)
    elif hair_style == "curly":
        for angle in range(160, 380, 25):
            rad = np.radians(angle)
            hx = int(cx + (face_rx + 5) * np.cos(rad))
            hy = int(cy + (face_ry * 0.7) * np.sin(rad))
            cv2.circle(img, (hx, hy), random.randint(14, 22), hair_color, -1)
    else:  # buzz
        cv2.ellipse(img, (cx, int(cy - face_ry * 0.5)), (face_rx + 2, int(face_ry * 0.55)),
                    0, 180, 360, hair_color, -1)

    # 5. Ears
    ear_ry = int(face_ry * 0.22)
    ear_rx = 8
    cv2.ellipse(img, (cx - face_rx + 2, cy), (ear_rx, ear_ry), 0, 0, 360, skin_color, -1)
    cv2.ellipse(img, (cx + face_rx - 2, cy), (ear_rx, ear_ry), 0, 0, 360, skin_color, -1)

    # 6. Eyebrows
    brow_y = int(cy - face_ry * 0.32)
    brow_w = int(face_rx * 0.35)
    brow_c = tuple(max(0, int(c * 0.7)) for c in hair_color)
    cv2.ellipse(img, (cx - int(face_rx * 0.45), brow_y), (brow_w, 4), -5, 0, 360, brow_c, -1)
    cv2.ellipse(img, (cx + int(face_rx * 0.45), brow_y), (brow_w, 4), 5, 0, 360, brow_c, -1)

    # 7. Eyes
    eye_y = int(cy - face_ry * 0.18)
    eye_dx = int(face_rx * 0.45)
    eye_rx, eye_ry = 12, 7

    for ex in [cx - eye_dx, cx + eye_dx]:
        # Sclera (eye white)
        cv2.ellipse(img, (ex, eye_y), (eye_rx, eye_ry), 0, 0, 360, (245, 248, 250), -1)
        # Iris
        iris_c = random.choice([(40, 60, 80), (35, 75, 50), (25, 30, 40), (80, 50, 40)])
        cv2.circle(img, (ex, eye_y), 5, iris_c, -1)
        # Pupil
        cv2.circle(img, (ex, eye_y), 2, (10, 10, 10), -1)
        # Upper eyelid line
        cv2.ellipse(img, (ex, eye_y), (eye_rx + 1, eye_ry), 0, 180, 360, (50, 50, 50), 1)

    # 8. Glasses (30% probability)
    if random.random() < 0.30:
        glass_c = random.choice([(30, 30, 30), (70, 70, 80), (140, 120, 50)])
        cv2.ellipse(img, (cx - eye_dx, eye_y), (eye_rx + 6, eye_ry + 6), 0, 0, 360, glass_c, 2)
        cv2.ellipse(img, (cx + eye_dx, eye_y), (eye_rx + 6, eye_ry + 6), 0, 0, 360, glass_c, 2)
        cv2.line(img, (cx - eye_dx + eye_rx + 6, eye_y), (cx + eye_dx - eye_rx - 6, eye_y), glass_c, 2)

    return cx, cy, face_rx, face_ry


def draw_unmasked_features(img, cx, cy, face_rx, face_ry, skin_color):
    # Nose
    nose_y = int(cy + face_ry * 0.08)
    nose_color = tuple(max(0, int(c * 0.82)) for c in skin_color)
    pts = np.array([
        [cx, int(cy - face_ry * 0.08)],
        [cx - 8, nose_y],
        [cx + 8, nose_y]
    ], np.int32)
    cv2.polylines(img, [pts], isClosed=False, color=nose_color, thickness=2)
    # Nostrils
    cv2.circle(img, (cx - 5, nose_y + 1), 2, nose_color, -1)
    cv2.circle(img, (cx + 5, nose_y + 1), 2, nose_color, -1)

    # Mouth & Lips
    mouth_y = int(cy + face_ry * 0.42)
    lip_w = int(face_rx * 0.38)
    lip_color = tuple(min(255, int(c * 1.05 + 15)) for c in (skin_color[0] + 15, skin_color[1] - 10, skin_color[2] + 25))
    # Upper lip
    cv2.ellipse(img, (cx, mouth_y - 2), (lip_w, 4), 0, 0, 360, lip_color, -1)
    # Lower lip
    cv2.ellipse(img, (cx, mouth_y + 3), (lip_w - 4, 5), 0, 0, 360, lip_color, -1)
    # Smile line
    cv2.line(img, (cx - lip_w, mouth_y), (cx + lip_w, mouth_y), tuple(max(0, int(c * 0.75)) for c in lip_color), 1)

    # Optional Beard / Mustache (25% probability)
    if random.random() < 0.25:
        stubble_c = tuple(max(0, int(c * 0.65)) for c in skin_color)
        cv2.ellipse(img, (cx, int(cy + face_ry * 0.65)), (int(face_rx * 0.45), int(face_ry * 0.3)),
                    0, 0, 180, stubble_c, -1)


def draw_mask_features(img, cx, cy, face_rx, face_ry):
    mask_c = random.choice(MASK_COLORS)
    border_c = tuple(max(0, int(c * 0.8)) for c in mask_c)

    # Mask coordinates (covering nose bridge down to chin)
    top_y = int(cy - face_ry * 0.03 + random.randint(-4, 4))
    bot_y = int(cy + face_ry * 0.88 + random.randint(-2, 3))
    left_x = int(cx - face_rx * 0.92)
    right_x = int(cx + face_rx * 0.92)

    # Mask style: Surgical pleated or N95 cup or Cloth
    mask_type = random.choice(["surgical", "n95", "cloth"])

    # 1. Ear straps
    strap_c = tuple(min(255, int(c * 1.1 + 10)) for c in mask_c)
    cv2.line(img, (left_x + 5, int((top_y + bot_y) * 0.5)), (cx - face_rx - 2, cy), strap_c, 2)
    cv2.line(img, (right_x - 5, int((top_y + bot_y) * 0.5)), (cx + face_rx + 2, cy), strap_c, 2)

    if mask_type == "surgical":
        # Trapezoid / rounded polygon
        pts = np.array([
            [cx - int(face_rx * 0.7), top_y],
            [cx + int(face_rx * 0.7), top_y],
            [right_x, int(top_y + (bot_y - top_y) * 0.45)],
            [cx + int(face_rx * 0.65), bot_y],
            [cx - int(face_rx * 0.65), bot_y],
            [left_x, int(top_y + (bot_y - top_y) * 0.45)]
        ], np.int32)
        cv2.fillPoly(img, [pts], mask_c)
        cv2.polylines(img, [pts], True, border_c, 2)

        # Pleats (horizontal fold creases)
        pleat_c = tuple(max(0, int(c * 0.85)) for c in mask_c)
        for py_ratio in [0.35, 0.55, 0.75]:
            py = int(top_y + (bot_y - top_y) * py_ratio)
            cv2.line(img, (left_x + 12, py), (right_x - 12, py), pleat_c, 2)

        # Stiff nose wire line
        cv2.line(img, (cx - int(face_rx * 0.55), top_y + 3), (cx + int(face_rx * 0.55), top_y + 3), border_c, 2)

    elif mask_type == "n95":
        # Conical N95 shape with center vertical seam
        pts = np.array([
            [cx - int(face_rx * 0.6), top_y],
            [cx, top_y - 6],
            [cx + int(face_rx * 0.6), top_y],
            [right_x - 4, int(top_y + (bot_y - top_y) * 0.5)],
            [cx + int(face_rx * 0.55), bot_y],
            [cx, bot_y + 4],
            [cx - int(face_rx * 0.55), bot_y],
            [left_x + 4, int(top_y + (bot_y - top_y) * 0.5)]
        ], np.int32)
        cv2.fillPoly(img, [pts], mask_c)
        cv2.polylines(img, [pts], True, border_c, 2)
        # Center vertical ridge
        cv2.line(img, (cx, top_y - 6), (cx, bot_y + 4), border_c, 2)

    else:  # cloth
        pts = np.array([
            [cx - int(face_rx * 0.65), top_y],
            [cx, top_y - 4],
            [cx + int(face_rx * 0.65), top_y],
            [right_x, int(top_y + (bot_y - top_y) * 0.5)],
            [cx + int(face_rx * 0.6), bot_y],
            [cx, bot_y + 2],
            [cx - int(face_rx * 0.6), bot_y],
            [left_x, int(top_y + (bot_y - top_y) * 0.5)]
        ], np.int32)
        cv2.fillPoly(img, [pts], mask_c)
        cv2.polylines(img, [pts], True, border_c, 2)


def apply_augmentations(img):
    # 1. Lighting gradient / shading
    h, w = img.shape[:2]
    if random.random() < 0.6:
        gradient = np.linspace(random.uniform(0.7, 1.0), random.uniform(1.0, 1.3), w)
        img = np.clip(img * gradient[np.newaxis, :, np.newaxis], 0, 255).astype(np.uint8)

    # 2. Gaussian blur / sharpness variation
    if random.random() < 0.35:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 3. Additive Gaussian noise
    if random.random() < 0.4:
        noise = np.random.normal(0, random.uniform(2, 6), img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 4. Small rotation / tilt
    if random.random() < 0.5:
        angle = random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    return img


def generate_dataset(output_dir="dataset", samples_per_class=250, img_size=(128, 128)):
    mask_dir = os.path.join(output_dir, "with_mask")
    nomask_dir = os.path.join(output_dir, "without_mask")
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(nomask_dir, exist_ok=True)

    print(f"[*] Generating {samples_per_class} samples for 'with_mask'...")
    for i in range(samples_per_class):
        img = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
        skin = random.choice(SKIN_TONES)
        hair = random.choice(HAIR_COLORS)
        cx, cy, rx, ry = draw_face_base(img, skin, hair)
        draw_mask_features(img, cx, cy, rx, ry)
        img = apply_augmentations(img)
        filename = f"mask_{i:04d}.jpg"
        cv2.imwrite(os.path.join(mask_dir, filename), img)

    print(f"[*] Generating {samples_per_class} samples for 'without_mask'...")
    for i in range(samples_per_class):
        img = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
        skin = random.choice(SKIN_TONES)
        hair = random.choice(HAIR_COLORS)
        cx, cy, rx, ry = draw_face_base(img, skin, hair)
        draw_unmasked_features(img, cx, cy, rx, ry, skin)
        img = apply_augmentations(img)
        filename = f"nomask_{i:04d}.jpg"
        cv2.imwrite(os.path.join(nomask_dir, filename), img)

    print(f"[✓] Dataset generation complete! Total: {samples_per_class * 2} images in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic face mask dataset.")
    parser.add_argument("--samples", type=int, default=300, help="Number of samples per class (default: 300)")
    parser.add_argument("--output-dir", type=str, default="dataset", help="Output directory (default: dataset)")
    args = parser.parse_args()

    generate_dataset(args.output_dir, args.samples)
