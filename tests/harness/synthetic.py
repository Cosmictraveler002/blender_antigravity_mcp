"""
Synthetic fixtures with known ground truth.

Shapes are drawn with numpy only, so later stages (segmentation, profiles,
colour) can be tested against exact expected values.
"""

from typing import Tuple

import numpy as np
from PIL import Image


def radial_profile_silhouette(
    width: int = 400,
    height: int = 600,
    radii_px=None,
    top: int = 60,
    bottom: int = 540,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Binary silhouette of a rotational object centred horizontally.

    radii_px: function rel_z (0 = bottom, 1 = top) -> radius in pixels.
    Returns (mask[H, W] bool, radius_per_row[bottom-top+1]).
    """
    if radii_px is None:
        def radii_px(z):  # bottle-like: body, shoulder, neck
            if z < 0.6:
                return 100.0
            if z < 0.8:
                return 100.0 - (z - 0.6) / 0.2 * 60.0
            return 40.0

    mask = np.zeros((height, width), dtype=bool)
    cx = width / 2.0
    rows = np.arange(top, bottom + 1)
    radii = np.zeros(len(rows))
    xs = np.arange(width) + 0.5
    for i, y in enumerate(rows):
        z = (bottom - y) / float(bottom - top)
        r = radii_px(z)
        radii[i] = r
        mask[y] = np.abs(xs - cx) <= r
    return mask, radii


def compose_rgba(mask: np.ndarray, fg_rgb=(40, 90, 160), bg_rgb=(235, 235, 235), with_alpha=False) -> np.ndarray:
    h, w = mask.shape
    img = np.empty((h, w, 4 if with_alpha else 3), dtype=np.uint8)
    img[..., :3] = bg_rgb
    img[mask, :3] = fg_rgb
    if with_alpha:
        img[..., 3] = np.where(mask, 255, 0)
    return img


def save_silhouette_png(path: str, with_alpha: bool = False, **kwargs) -> np.ndarray:
    mask, _ = radial_profile_silhouette(**kwargs)
    Image.fromarray(compose_rgba(mask, with_alpha=with_alpha)).save(path)
    return mask
