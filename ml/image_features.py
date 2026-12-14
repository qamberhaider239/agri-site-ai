"""
Shared computer-vision feature extraction for agricultural site & crop images.
Designed to match the TypeScript browser Canvas feature extractor 1-to-1 so
trained Python models run identically in the Next.js / Vercel web application.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

IMAGE_SIZE = 128

IMAGE_FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "exg_mean",
    "exg_std",
    "green_ratio",
    "yellow_ratio",
    "brown_dark_ratio",
    "pale_dry_ratio",
    "edge_density",
    "spot_contrast",
    "grvi",
    "vari",
]


def extract_image_features_from_array(rgb_uint8: np.ndarray) -> np.ndarray:
    """Extract 16 agronomic visual features from an RGB uint8 array (H, W, 3)."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    mean_r = float(np.mean(r))
    mean_g = float(np.mean(g))
    mean_b = float(np.mean(b))
    std_r = float(np.std(r))
    std_g = float(np.std(g))
    std_b = float(np.std(b))

    # Excess Green Index (standard agronomy vegetation index)
    exg = 2.0 * g - r - b
    exg_mean = float(np.mean(exg))
    exg_std = float(np.std(exg))

    # Domain color region ratios
    green_mask = (g > r + 0.04) & (g > b + 0.04) & (g > 0.22)
    yellow_mask = (r > 0.44) & (g > 0.38) & (b < 0.36) & (np.abs(r - g) < 0.18) & (g >= b + 0.08)
    brown_dark_mask = (
        (r < 0.40)
        & (g < 0.32)
        & (b < 0.26)
        & (((r + g + b) / 3.0) > 0.03)
        & (r >= g * 0.88)
    )
    max_rgb = np.maximum(np.maximum(r, g), b)
    min_rgb = np.minimum(np.minimum(r, g), b)
    pale_dry_mask = (r > 0.56) & (g > 0.52) & (b > 0.44) & ((max_rgb - min_rgb) < 0.18)

    green_ratio = float(np.mean(green_mask))
    yellow_ratio = float(np.mean(yellow_mask))
    brown_dark_ratio = float(np.mean(brown_dark_mask))
    pale_dry_ratio = float(np.mean(pale_dry_mask))

    # Luminance & texture features (chewed edges, spots, leaf roughness)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dx = np.abs(lum[:, 1:] - lum[:, :-1])
    dy = np.abs(lum[1:, :] - lum[:-1, :])
    edge_density = float((np.mean(dx) + np.mean(dy)) * 0.5)

    mean_lum = float(np.mean(lum))
    spot_contrast = float(np.mean(np.abs(lum - mean_lum) > 0.16))

    grvi = float((mean_g - mean_r) / (mean_g + mean_r + 1e-6))
    vari_raw = (mean_g - mean_r) / (mean_g + mean_r - mean_b + 1e-6)
    vari = float(np.clip(vari_raw, -2.0, 2.0))

    return np.array(
        [
            mean_r,
            mean_g,
            mean_b,
            std_r,
            std_g,
            std_b,
            exg_mean,
            exg_std,
            green_ratio,
            yellow_ratio,
            brown_dark_ratio,
            pale_dry_ratio,
            edge_density,
            spot_contrast,
            grvi,
            vari,
        ],
        dtype=np.float32,
    )


def extract_image_features(image_path: str) -> np.ndarray:
    """Load an image file, resize to 128x128 RGB, and extract the 16 features."""
    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return extract_image_features_from_array(np.asarray(resized))
