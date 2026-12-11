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


# ---------------------------------------------------------------------------
# Product-shot scenes for Stage 1 segmentation tests
# ---------------------------------------------------------------------------

SS = 4  # supersampling factor for anti-aliased edges


def _disc(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r


def _rect(h, w, x0, y0, x1, y1):
    m = np.zeros((h, w), dtype=bool)
    m[int(y0):int(y1), int(x0):int(x1)] = True
    return m


def _ring(h, w, cx, cy, r, thickness):
    return _disc(h, w, cx, cy, r) & ~_disc(h, w, cx, cy, r - thickness)


def _downsample(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    return a.reshape(h // SS, SS, w // SS, SS, *a.shape[2:]).mean(axis=(1, 3))


def product_scene(width=480, height=300, background="plain", shadow=True, label=True, seed=0,
                  logo=False, grip_texture=False, highlight=False, cast=None):
    """
    A camera-like product on a studio backdrop, with exact ground truth.

    Parts: dark body, neutral light-grey prism on top (same colour signature
    as a shadow), lens disc in front, a dark grip, and 1-2 px strap-lug loops
    at the sides. Optional soft neutral contact shadow below and a "GRID 01"
    style label in the top-left corner.

    background: "plain" | "gradient" (vertical gradient + vignette) |
                "textured" (gradient plus fine noise)
    Stage 2 extras (all off by default):
      logo: white blocky letters printed on the body right of the lens
      grip_texture: pebbled grain on the grip
      highlight: a soft highlight on the body below the logo (True, or a
                 number scaling its width: 0.3 sharp ... 2 broad)
      cast: (r, g, b) multipliers in linear light applied to the whole image
            (a colour cast for white-balance tests)

    Returns (bgr uint8 image, ground-truth alpha float, parts dict of bool
    masks at output resolution, boxes dict of box_2d per part).
    """
    H, W = height * SS, width * SS
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Backdrop
    if background == "plain":
        bg = np.full((H, W), 172.0, dtype=np.float32)
    else:
        bg = 190.0 - 40.0 * (yy / H)
        r2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        bg = bg - 18.0 * np.clip(r2 - 0.3, 0, None)
    img = np.stack([bg, bg + 1.5, bg + 4.0], axis=-1)  # slightly cool grey, BGR

    s = SS
    body = _rect(H, W, 140 * s, 110 * s, 340 * s, 240 * s)
    prism = _rect(H, W, 205 * s, 70 * s, 275 * s, 111 * s)
    grip = _rect(H, W, 140 * s, 105 * s, 185 * s, 240 * s)
    lens = _disc(H, W, 240 * s, 175 * s, 55 * s)
    lugs = _ring(H, W, 138 * s, 125 * s, 7 * s, 1.5 * s) | _ring(H, W, 342 * s, 125 * s, 7 * s, 1.5 * s)
    lugs &= ~(body | grip)
    obj = body | prism | grip | lens | lugs

    if shadow:
        d = (((xx - 240 * s) / (130 * s)) ** 2 + ((yy - 244 * s) / (10 * s)) ** 2)
        strength = np.clip(1.0 - d, 0, 1) ** 1.5 * 0.35
        img *= (1.0 - strength)[..., None]

    def paint(mask, bgr):
        img[mask] = bgr

    paint(body, (46, 44, 48))
    paint(grip, (30, 30, 32))
    paint(prism, (128, 128, 131))   # neutral, ~75% of backdrop lightness
    paint(lugs, (90, 90, 95))
    paint(lens, (22, 22, 24))
    paint(_disc(H, W, 240 * s, 175 * s, 30 * s), (40, 55, 45))  # glass

    if grip_texture:
        g_rng = np.random.default_rng(seed + 1000)
        grain = g_rng.normal(0.0, 1.0, (H // s, W // s)).astype(np.float32)
        grain = np.kron(grain, np.ones((s, s), np.float32))[:H, :W]
        img[grip] = img[grip] * (1.0 + 0.35 * grain[grip])[:, None]

    if highlight:
        hw = float(highlight) if not isinstance(highlight, bool) else 1.0   # width scale
        d = ((xx - 318 * s) / (6 * hw * s)) ** 2 + ((yy - 200 * s) / (10 * hw * s)) ** 2
        lift = np.exp(-d) * 70.0
        img[body] = img[body] + lift[body][:, None]

    logo_mask = np.zeros((H, W), dtype=bool)
    if logo:
        for k in range(4):   # four 2-px strokes "letters" with a bar each
            x0 = (302 + k * 9) * s
            logo_mask |= _rect(H, W, x0, 116 * s, x0 + 2 * s, 128 * s)
            logo_mask |= _rect(H, W, x0, 116 * s, x0 + 6 * s, 118 * s)
        paint(logo_mask, (235, 235, 232))

    if label:
        # Small blocky "text" strokes in the top-left corner
        for k in range(6):
            x0 = (8 + k * 9) * s
            paint(_rect(H, W, x0, 8 * s, x0 + 6 * s, 17 * s) & ~_rect(H, W, x0 + 2 * s, 10 * s, x0 + 4 * s, 15 * s), (20, 20, 20))

    if cast is not None:
        lin = (img / 255.0) ** 2.2
        lin = lin * np.array(cast[::-1], dtype=np.float32)   # given as RGB, image is BGR
        img = np.clip(lin, 0, 1) ** (1 / 2.2) * 255.0

    out = _downsample(img)
    if background == "textured":
        out = out + rng.normal(0, 2.0, out.shape)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    alpha = _downsample(obj.astype(np.float32))

    parts = {k: _downsample(v.astype(np.float32)) >= 0.5 for k, v in
             {"body": body, "prism": prism, "grip": grip, "lens": lens, "lugs": lugs}.items()}

    def box2d(x0, y0, x1, y1):
        return [round(y0 / height * 1000), round(x0 / width * 1000), round(y1 / height * 1000), round(x1 / width * 1000)]

    boxes = {
        "body": box2d(140, 110, 340, 240),
        "prism": box2d(205, 70, 275, 111),
        "grip": box2d(140, 105, 185, 240),
        "lens": box2d(185, 120, 295, 230),
    }
    regions = {
        "label": (0, 0, 70, 25),                   # x0, y0, x1, y1
        "shadow_only": (150, 242, 330, 254),
        "logo": _downsample(logo_mask.astype(np.float32)) >= 0.5,
        "highlight_centre": (318, 200),
    }
    return out, alpha, parts, boxes, regions


def grid_sheet(cells=(3, 2), cell_size=(240, 150), line=3, seed=0):
    """A sheet of product scenes separated by dark lines; returns (bgr, cell boxes xyxy)."""
    rows, cols = cells
    cw, ch = cell_size
    H = rows * ch + (rows - 1) * line
    W = cols * cw + (cols - 1) * line
    sheet = np.zeros((H, W, 3), dtype=np.uint8)
    boxes = []
    for r in range(rows):
        for c in range(cols):
            img, *_ = product_scene(width=cw * 2, height=ch * 2, seed=seed + r * cols + c)
            img = img[::2, ::2]
            x0, y0 = c * (cw + line), r * (ch + line)
            sheet[y0:y0 + ch, x0:x0 + cw] = img
            boxes.append((x0, y0, x0 + cw, y0 + ch))
    return sheet, boxes


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0
