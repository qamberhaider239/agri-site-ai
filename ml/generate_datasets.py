"""
Generate labeled agricultural site sensor & crop-image datasets for the
Introduction to AI project.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from image_features import IMAGE_SIZE

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
IMAGE_DATA_DIR = DATA_DIR / "images"
SAMPLES_DIR = ROOT_DIR / "public" / "samples"

SENSOR_CLASSES = [
    "Healthy",
    "Drought Stress",
    "Waterlogging Risk",
    "Nutrient Deficiency",
    "Fungal Blight Risk",
    "Pest Infestation Risk",
]

IMAGE_CLASSES = [
    "healthy_crop",
    "leaf_blight_fungal",
    "nutrient_deficiency_chlorosis",
    "pest_damage",
    "drought_wilting",
]


def generate_sensor_dataset(n_per_class: int = 400, seed: int = 42) -> pd.DataFrame:
    """Create a realistic 2,400-row agricultural site telemetry dataset with natural overlap."""
    rng = np.random.default_rng(seed)
    rows = []

    specs = {
        "Healthy": dict(
            soil_moisture=(52, 9),
            soil_ph=(6.5, 0.35),
            nitrogen_ppm=(68, 12),
            phosphorus_ppm=(48, 9),
            potassium_ppm=(165, 25),
            temperature_c=(23, 3.2),
            humidity_pct=(58, 9),
            rainfall_mm=(42, 15),
        ),
        "Drought Stress": dict(
            soil_moisture=(17, 6),
            soil_ph=(6.9, 0.5),
            nitrogen_ppm=(48, 14),
            phosphorus_ppm=(36, 10),
            potassium_ppm=(135, 30),
            temperature_c=(35, 3.8),
            humidity_pct=(26, 7),
            rainfall_mm=(5, 4),
        ),
        "Waterlogging Risk": dict(
            soil_moisture=(84, 7),
            soil_ph=(5.8, 0.45),
            nitrogen_ppm=(42, 13),
            phosphorus_ppm=(38, 10),
            potassium_ppm=(120, 28),
            temperature_c=(21, 3.5),
            humidity_pct=(85, 7),
            rainfall_mm=(132, 24),
        ),
        "Nutrient Deficiency": dict(
            soil_moisture=(48, 10),
            soil_ph=(5.1, 0.65),
            nitrogen_ppm=(18, 7),
            phosphorus_ppm=(14, 5),
            potassium_ppm=(58, 18),
            temperature_c=(24, 3.8),
            humidity_pct=(55, 10),
            rainfall_mm=(36, 14),
        ),
        "Fungal Blight Risk": dict(
            soil_moisture=(68, 8),
            soil_ph=(6.2, 0.4),
            nitrogen_ppm=(62, 12),
            phosphorus_ppm=(42, 9),
            potassium_ppm=(140, 25),
            temperature_c=(25, 2.8),
            humidity_pct=(88, 6),
            rainfall_mm=(82, 20),
        ),
        "Pest Infestation Risk": dict(
            soil_moisture=(38, 10),
            soil_ph=(6.6, 0.45),
            nitrogen_ppm=(82, 15),
            phosphorus_ppm=(40, 10),
            potassium_ppm=(115, 24),
            temperature_c=(31, 3.0),
            humidity_pct=(48, 11),
            rainfall_mm=(18, 10),
        ),
    }

    bounds = {
        "soil_moisture": (5.0, 96.0),
        "soil_ph": (4.0, 8.8),
        "nitrogen_ppm": (4.0, 130.0),
        "phosphorus_ppm": (4.0, 90.0),
        "potassium_ppm": (15.0, 290.0),
        "temperature_c": (6.0, 46.0),
        "humidity_pct": (12.0, 99.0),
        "rainfall_mm": (0.0, 200.0),
    }

    for label in SENSOR_CLASSES:
        cfg = specs[label]
        for _ in range(n_per_class):
            record = {}
            for feat, (mu, sigma) in cfg.items():
                val = rng.normal(mu, sigma)
                # Occasional alkaline pH variant for Nutrient Deficiency
                if label == "Nutrient Deficiency" and feat == "soil_ph" and rng.random() < 0.35:
                    val = rng.normal(8.0, 0.35)
                lo, hi = bounds[feat]
                record[feat] = round(float(np.clip(val, lo, hi)), 2)
            record["label"] = label
            rows.append(record)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_DIR / "agri_site_sensors.csv"
    df.to_csv(out_csv, index=False)
    return df


def _make_base_leaf_scene(rng: np.random.Generator, leaf_rgb: tuple[int, int, int]) -> Image.Image:
    """Render a natural soil/field backdrop with an organic leaf silhouette and veins."""
    soil_tones = [
        (78, 62, 48),
        (95, 78, 60),
        (60, 52, 42),
        (110, 95, 76),
    ]
    bg_base = soil_tones[int(rng.integers(0, len(soil_tones)))]
    arr = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.int16)
    for c in range(3):
        arr[:, :, c] = bg_base[c] + rng.integers(-14, 15, size=(IMAGE_SIZE, IMAGE_SIZE))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Draw main leaf polygon / ellipse rotated slightly via jittered vertices
    cx, cy = IMAGE_SIZE // 2 + int(rng.integers(-10, 11)), IMAGE_SIZE // 2 + int(rng.integers(-10, 11))
    rx = int(rng.integers(34, 48))
    ry = int(rng.integers(24, 38))
    angle = rng.uniform(-0.7, 0.7)
    pts = []
    for i in range(28):
        t = (2.0 * np.pi * i) / 28.0
        lx = rx * np.cos(t) * (1.0 + 0.08 * np.cos(2 * t))
        ly = ry * np.sin(t) * (1.0 - 0.15 * np.cos(t))
        px = cx + lx * np.cos(angle) - ly * np.sin(angle)
        py = cy + lx * np.sin(angle) + ly * np.cos(angle)
        pts.append((px, py))

    jittered_leaf = tuple(int(np.clip(c + rng.integers(-12, 13), 0, 255)) for c in leaf_rgb)
    draw.polygon(pts, fill=jittered_leaf)

    # Draw central midrib + lateral veins
    vein_color = tuple(int(np.clip(c + 22, 0, 255)) for c in jittered_leaf)
    x0 = cx - rx * 0.85 * np.cos(angle)
    y0 = cy - rx * 0.85 * np.sin(angle)
    x1 = cx + rx * 0.85 * np.cos(angle)
    y1 = cy + rx * 0.85 * np.sin(angle)
    draw.line([(x0, y0), (x1, y1)], fill=vein_color, width=2)

    for frac in (-0.45, -0.15, 0.15, 0.45):
        vx = cx + rx * frac * np.cos(angle)
        vy = cy + rx * frac * np.sin(angle)
        for side in (-1, 1):
            ex = vx + side * (-ry * 0.65 * np.sin(angle)) + rx * 0.2 * np.cos(angle)
            ey = vy + side * (ry * 0.65 * np.cos(angle)) + rx * 0.2 * np.sin(angle)
            draw.line([(vx, vy), (ex, ey)], fill=vein_color, width=1)

    return img


def _render_class_image(cls: str, rng: np.random.Generator) -> Image.Image:
    if cls == "healthy_crop":
        leaf_rgb = (int(rng.integers(45, 78)), int(rng.integers(125, 178)), int(rng.integers(40, 72)))
        img = _make_base_leaf_scene(rng, leaf_rgb)
    elif cls == "leaf_blight_fungal":
        leaf_rgb = (int(rng.integers(58, 92)), int(rng.integers(112, 148)), int(rng.integers(38, 65)))
        img = _make_base_leaf_scene(rng, leaf_rgb)
        draw = ImageDraw.Draw(img)
        n_spots = int(rng.integers(10, 24))
        for _ in range(n_spots):
            sx = int(rng.integers(28, IMAGE_SIZE - 28))
            sy = int(rng.integers(28, IMAGE_SIZE - 28))
            sr = int(rng.integers(3, 9))
            # Yellow halo + necrotic brown-black center
            draw.ellipse([sx - sr - 2, sy - sr - 2, sx + sr + 2, sy + sr + 2], fill=(168, 146, 52))
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(58, 36, 24))
    elif cls == "nutrient_deficiency_chlorosis":
        leaf_rgb = (int(rng.integers(155, 198)), int(rng.integers(152, 192)), int(rng.integers(44, 78)))
        img = _make_base_leaf_scene(rng, leaf_rgb)
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(8, 16))):
            sx = int(rng.integers(30, IMAGE_SIZE - 30))
            sy = int(rng.integers(30, IMAGE_SIZE - 30))
            sr = int(rng.integers(4, 11))
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(195, 180, 62))
    elif cls == "pest_damage":
        leaf_rgb = (int(rng.integers(48, 82)), int(rng.integers(122, 165)), int(rng.integers(42, 70)))
        img = _make_base_leaf_scene(rng, leaf_rgb)
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(8, 18))):
            hx = int(rng.integers(28, IMAGE_SIZE - 28))
            hy = int(rng.integers(28, IMAGE_SIZE - 28))
            hr = int(rng.integers(3, 8))
            # Chewed hole exposing dark soil & ragged pale rim
            draw.ellipse([hx - hr - 1, hy - hr - 1, hx + hr + 1, hy + hr + 1], fill=(155, 138, 82))
            draw.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=(38, 30, 24))
    elif cls == "drought_wilting":
        leaf_rgb = (int(rng.integers(138, 175)), int(rng.integers(112, 144)), int(rng.integers(68, 96)))
        img = _make_base_leaf_scene(rng, leaf_rgb)
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(10, 20))):
            dx = int(rng.integers(24, IMAGE_SIZE - 24))
            dy = int(rng.integers(24, IMAGE_SIZE - 24))
            dr = int(rng.integers(4, 12))
            draw.ellipse([dx - dr, dy - dr, dx + dr, dy + dr], fill=(162, 134, 92))
    else:
        raise ValueError(f"Unknown class: {cls}")

    # Add mild sensor/lighting noise
    arr = np.asarray(img, dtype=np.int16)
    brightness_shift = int(rng.integers(-14, 15))
    noise = rng.integers(-8, 9, size=arr.shape)
    arr = np.clip(arr + brightness_shift + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def generate_image_dataset(n_per_class: int = 180, seed: int = 42) -> int:
    """Create 900 labeled crop/site images plus 5 test sample images for the web UI."""
    rng = np.random.default_rng(seed)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    total = 0

    for cls in IMAGE_CLASSES:
        cls_dir = IMAGE_DATA_DIR / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(n_per_class):
            img = _render_class_image(cls, rng)
            out_path = cls_dir / f"{cls}_{idx:03d}.png"
            img.save(out_path)
            if idx == 0:
                img.save(SAMPLES_DIR / f"{cls}.png")
            total += 1

    return total


def main() -> None:
    df = generate_sensor_dataset()
    n_imgs = generate_image_dataset()
    print(f"Generated sensor dataset: {len(df)} rows -> {DATA_DIR / 'agri_site_sensors.csv'}")
    print(f"Generated image dataset:  {n_imgs} images -> {IMAGE_DATA_DIR}")


if __name__ == "__main__":
    main()
