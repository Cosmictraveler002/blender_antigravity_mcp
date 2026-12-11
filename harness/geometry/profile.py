"""
Silhouette profile: the one definition shared by the reference analysis and
the render comparison.

Conventions
-----------
- Input is an alpha mask (float 0..1 or uint8 0..255). Edges are where alpha
  crosses 0.5, interpolated linearly between pixel centres, so a soft matte
  gives sub-pixel edges and a binary mask gives edges on pixel boundaries
  (object pixels l..r -> edges at l-0.5 and r+0.5, width r-l+1).
- Level i of N has rel_z = i/(N-1): 0.0 is the lowest object row, 1.0 the
  highest. Each level samples one row (nearest) between those two rows.
- ``radius_ratio`` is the row width divided by the widest row of the mask
  (not the bounding box), so it is 1.0 at the widest level.
- A level whose row has no foreground gets width 0 and ``empty: true``.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

DEFAULT_LEVELS = 100


def to_alpha(mask: np.ndarray) -> np.ndarray:
    """Return a float32 alpha in 0..1 from a uint8/bool/float mask."""
    a = np.asarray(mask)
    if a.ndim == 3:
        a = a[:, :, -1]
    if a.dtype == bool:
        return a.astype(np.float32)
    a = a.astype(np.float32)
    if a.max(initial=0.0) > 1.0:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def row_edges(alpha_row: np.ndarray) -> Optional[Tuple[float, float]]:
    """Sub-pixel (left, right) silhouette edges of one row, or None if empty."""
    inside = np.flatnonzero(alpha_row >= 0.5)
    if inside.size == 0:
        return None
    l, r = int(inside[0]), int(inside[-1])
    if l > 0:
        a0, a1 = float(alpha_row[l - 1]), float(alpha_row[l])
        left = (l - 1) + (0.5 - a0) / max(a1 - a0, 1e-6)
    else:
        left = -0.5
    if r < alpha_row.size - 1:
        a0, a1 = float(alpha_row[r]), float(alpha_row[r + 1])
        right = r + (a0 - 0.5) / max(a0 - a1, 1e-6)
    else:
        right = alpha_row.size - 0.5
    return left, right


def vertical_extent(alpha: np.ndarray) -> Optional[Tuple[int, int]]:
    rows = np.flatnonzero((alpha >= 0.5).any(axis=1))
    if rows.size == 0:
        return None
    return int(rows[0]), int(rows[-1])


def silhouette_rows(alpha: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-row edges between the top and bottom object rows (NaN where empty)."""
    alpha = to_alpha(alpha)
    ext = vertical_extent(alpha)
    if ext is None:
        empty = np.zeros(0, dtype=np.float32)
        return {"y": empty.astype(int), "left": empty, "right": empty}
    y0, y1 = ext
    ys = np.arange(y0, y1 + 1)
    left = np.full(ys.size, np.nan, dtype=np.float64)
    right = np.full(ys.size, np.nan, dtype=np.float64)
    for i, y in enumerate(ys):
        e = row_edges(alpha[y])
        if e is not None:
            left[i], right[i] = e
    return {"y": ys, "left": left, "right": right}


def radial_profile(mask: np.ndarray, num_levels: int = DEFAULT_LEVELS) -> List[Dict[str, Any]]:
    """
    Sample the silhouette at ``num_levels`` heights (see module docstring).

    Returns a list of dicts with the keys the geometry design doc has always
    used (level_index, rel_z, pixel_y, left_x, right_x, center_x, width_px,
    radius_px, radius_ratio, radius_ratio_to_max) plus ``empty``.
    """
    if num_levels < 2:
        raise ValueError("num_levels must be >= 2")
    rows = silhouette_rows(mask)
    ys = rows["y"]
    if ys.size == 0:
        return []
    widths = np.nan_to_num(rows["right"] - rows["left"], nan=0.0)
    max_w = float(widths.max()) if widths.size else 0.0
    max_w = max(max_w, 1e-6)
    y_top, y_bot = int(ys[0]), int(ys[-1])

    levels = []
    for i in range(num_levels):
        rel_z = i / float(num_levels - 1)
        y = int(round(y_bot - rel_z * (y_bot - y_top)))
        k = y - y_top
        l, r = rows["left"][k], rows["right"][k]
        empty = bool(np.isnan(l))
        width = 0.0 if empty else float(r - l)
        lx = float("nan") if empty else float(l)
        rx = float("nan") if empty else float(r)
        cx = float("nan") if empty else (lx + rx) / 2.0
        ratio = round(width / max_w, 4)
        levels.append({
            "level_index": i,
            "rel_z": round(rel_z, 4),
            "pixel_y": y,
            "left_x": None if empty else round(lx, 2),
            "right_x": None if empty else round(rx, 2),
            "center_x": None if empty else round(cx, 2),
            "width_px": round(width, 2),
            "radius_px": round(width / 2.0, 2),
            "radius_ratio": ratio,
            "radius_ratio_to_max": ratio,
            "empty": empty,
        })
    return levels


def profile_ratios(levels: List[Dict[str, Any]]) -> List[float]:
    return [float(l.get("radius_ratio", l.get("radius_ratio_to_max", 0.0))) for l in levels]


def compare_profiles(target: List[float], rendered: List[float]) -> Dict[str, Any]:
    """
    Mean absolute error between two ratio profiles. They must have the same
    number of levels; if not, both are resampled onto the shorter grid and
    ``resampled`` is reported, so a mismatch is visible rather than silent.
    """
    t = np.asarray(target, dtype=np.float64)
    r = np.asarray(rendered, dtype=np.float64)
    if t.size == 0 or r.size == 0:
        return {"mae": None, "worst_rel_z": None, "levels": 0, "resampled": False}
    resampled = t.size != r.size
    if resampled:
        n = min(t.size, r.size)
        grid = np.linspace(0.0, 1.0, n)
        t = np.interp(grid, np.linspace(0.0, 1.0, t.size), t)
        r = np.interp(grid, np.linspace(0.0, 1.0, r.size), r)
    diffs = np.abs(t - r)
    worst = int(np.argmax(diffs))
    return {
        "mae": float(diffs.mean()),
        "worst_rel_z": round(worst / max(1, diffs.size - 1), 4),
        "worst_abs_diff": float(diffs[worst]),
        "levels": int(diffs.size),
        "resampled": resampled,
    }
