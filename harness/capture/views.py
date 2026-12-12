"""
Capture views (Stage 4.9) and reference cameras (Stage 4.4)
===========================================================
The one list of orbit views used by the renderer, the analyzer and the
contact sheet, plus the cameras that reproduce the reference images.

Reference cameras
-----------------
Every reference image (the primary ``reference_image`` and each grid-sheet
view) gets a camera that places the model where the subject is in that image,
so Generate and Compare can lay the render's alpha over the reference mask.
Its direction comes from, in order:

1. ``project.yaml``::

       reference_cameras:
         primary: {azimuth: 0, elevation: 0, ortho: true}   # reference_image
         hero:    {azimuth: 322, elevation: 16.5, lens: 52}  # perspective
         # azimuth: 0 front (-Y), 90 the +X side, 180 back; elevation 90 = from above

2. for rotational objects (bottle, can, jar, ...): the elevation estimated from
   the rim ellipses in the Stage 1 mask (``estimate_rim_elevation``), and the
   focal length from the difference between the top and bottom ellipses when
   it is measurable;
3. a front orthographic default (reported as ``source: default``).

The target box is the Stage 1 mask's bounding box (``segmentation.json``),
normalised to the image size. Renders use the reference image's aspect.
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

VIEWS: List[Dict[str, Any]] = [
    {"name": "front",          "azimuth": 0,   "elevation": 0,   "ortho": True,  "title": "FRONT (0°, 0°, ortho)"},
    {"name": "back",           "azimuth": 180, "elevation": 0,   "ortho": True,  "title": "BACK (180°, 0°, ortho)"},
    {"name": "left",           "azimuth": 270, "elevation": 0,   "ortho": True,  "title": "LEFT (270°, 0°, ortho)"},
    {"name": "right",          "azimuth": 90,  "elevation": 0,   "ortho": True,  "title": "RIGHT (90°, 0°, ortho)"},
    {"name": "top",            "azimuth": 0,   "elevation": 90,  "ortho": True,  "title": "TOP (+90°, ortho)"},
    {"name": "bottom",         "azimuth": 0,   "elevation": -90, "ortho": True,  "title": "BOTTOM (-90°, ortho)"},
    {"name": "front_left_45",  "azimuth": 315, "elevation": 30,  "ortho": False, "title": "FRONT-LEFT (315°, +30°)"},
    {"name": "front_right_45", "azimuth": 45,  "elevation": 30,  "ortho": False, "title": "FRONT-RIGHT (45°, +30°)"},
    {"name": "back_left_45",   "azimuth": 225, "elevation": 30,  "ortho": False, "title": "BACK-LEFT (225°, +30°)"},
    {"name": "back_right_45",  "azimuth": 135, "elevation": 30,  "ortho": False, "title": "BACK-RIGHT (135°, +30°)"},
    {"name": "high_front",     "azimuth": 0,   "elevation": 60,  "ortho": False, "title": "HIGH FRONT (0°, +60°)"},
    {"name": "high_back",      "azimuth": 180, "elevation": 60,  "ortho": False, "title": "HIGH BACK (180°, +60°)"},
    {"name": "low_front",      "azimuth": 0,   "elevation": -15, "ortho": False, "title": "LOW FRONT (0°, -15°)"},
    {"name": "low_back",       "azimuth": 180, "elevation": -15, "ortho": False, "title": "LOW BACK (180°, -15°)"},
]

# Ortho views whose silhouettes are mirror images of each other (left-right
# flip). They must agree for any object; disagreement means a camera bug.
OPPOSITE_PAIRS: List[Tuple[str, str]] = [("front", "back"), ("left", "right")]

ROTATIONAL_TYPES = {"bottle", "can", "jar", "tube", "cylinder", "vessel", "cup", "mug", "tin", "vase", "glass"}
REFERENCE_MIN_LONG_SIDE = 768
DEFAULT_LENS_MM = 50.0


def view_names() -> List[str]:
    return [v["name"] for v in VIEWS]


def get_view(name: str) -> Dict[str, Any]:
    for v in VIEWS:
        if v["name"] == name:
            return dict(v)
    raise KeyError(name)


# ─────────────────────────────────────────────────────────── 4.4 estimation

def estimate_rim_elevation(mask: np.ndarray) -> Dict[str, Any]:
    """
    Camera elevation (and focal length when measurable) from a rotational
    object's silhouette: the top rim projects to an ellipse whose half-height
    over half-width is ``sin(elevation)`` (the visible arc bulges upwards) and
    the bottom rim likewise (the arc bulges downwards). With perspective the
    bottom rim is seen from higher above, so its ellipse is rounder; the
    difference in angle between the two rims and the object's height in pixels
    gives the focal length in pixels: ``f = H / (tan(e_bottom) - tan(e_top))``
    approximately (small-angle, camera roughly level with the middle).

    Both rims curve outwards whether the camera is above or below, so the
    sign can't be read from the silhouette; the camera is assumed to be above
    (positive elevation), as in most product photos.

    Uses the central 80% of the top and bottom silhouette edges (the side
    walls are ignored). Returns elevation in degrees (0 when the arcs are
    flat within a pixel), ``focal_px`` or None, and the fit residuals.
    """
    m = np.asarray(mask) > 0.5 if mask.dtype != bool else mask
    cols = np.where(m.any(axis=0))[0]
    if len(cols) < 16:
        return {"ok": False, "reason": "silhouette too small"}
    x0, x1 = cols.min(), cols.max()
    width = x1 - x0 + 1
    inner = np.arange(int(x0 + 0.1 * width), int(x1 - 0.1 * width) + 1)
    top = np.array([np.argmax(m[:, x]) for x in inner], dtype=np.float64)
    bot = np.array([m.shape[0] - 1 - np.argmax(m[::-1, x]) for x in inner], dtype=np.float64)
    xs = inner.astype(np.float64)
    # Widen the fitting interval back to the full width: the arc's half-width is the object's.
    full_a = width / 2.0
    xc = (x0 + x1) / 2.0

    def fit(ys, sign):
        t = np.sqrt(np.clip(1.0 - ((xs - xc) / full_a) ** 2, 0.0, 1.0))
        A = np.stack([np.ones_like(t), sign * t], axis=1)
        sol, *_ = np.linalg.lstsq(A, ys, rcond=None)
        rms = float(np.sqrt(np.mean((A @ sol - ys) ** 2)))
        return float(sol[0]), float(sol[1]), rms

    # Image y grows downwards: the top arc is highest (smallest y) in the middle.
    yc_top, b_top, rms_top = fit(top, -1.0)
    yc_bot, b_bot, rms_bot = fit(bot, +1.0)
    b_top, b_bot = max(b_top, 0.0), max(b_bot, 0.0)
    if max(rms_top, rms_bot) > max(2.0, 0.1 * max(b_top, b_bot, 1.0) + 1.5):
        return {"ok": False, "reason": "rim edges are not elliptical arcs", "rms": [rms_top, rms_bot]}
    e_top = math.degrees(math.asin(min(1.0, b_top / full_a))) if b_top >= 1.0 else 0.0
    e_bot = math.degrees(math.asin(min(1.0, b_bot / full_a))) if b_bot >= 1.0 else 0.0
    height = yc_bot - yc_top          # between the rim centres, arcs excluded
    focal_px = None
    dt = math.tan(math.radians(e_bot)) - math.tan(math.radians(e_top))
    if e_top > 0 and dt > 0.02:
        focal_px = height / dt
    return {
        "ok": True,
        "elevation": round((e_top + e_bot) / 2.0, 2),
        "elevation_top": round(e_top, 2),
        "elevation_bottom": round(e_bot, 2),
        "focal_px": round(focal_px, 1) if focal_px else None,
        "rms": [round(rms_top, 3), round(rms_bot, 3)],
    }


# ──────────────────────────────────────────────────────── reference cameras

def _load_json(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _image_size(path: str) -> Optional[Tuple[int, int]]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def _render_size(w: int, h: int) -> Tuple[int, int]:
    k = max(1.0, REFERENCE_MIN_LONG_SIDE / float(max(w, h)))
    return int(round(w * k)), int(round(h * k))


def _sources(project, seg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Reference images with their mask info, keyed by view name ('primary' for reference_image)."""
    specs = project.specs_dir
    out: Dict[str, Dict[str, Any]] = {}
    if seg.get("primary"):
        out["primary"] = {"image": project.reference_image, "mask": os.path.join(specs, seg["primary"]["mask"]),
                          "bbox_xywh": seg["primary"].get("bbox_xywh")}
    for name, v in (seg.get("views") or {}).items():
        out[name] = {"image": os.path.join(specs, v["image"]), "mask": os.path.join(specs, v["mask"]),
                     "bbox_xywh": v.get("bbox_xywh")}
    return out


def resolve_reference_cameras(project) -> Dict[str, Any]:
    """
    Reference camera specs for every reference image with a Stage 1 mask.
    Returns ``{"cameras": {view: spec}, "warnings": [...]}``; each spec has
    azimuth, elevation, ortho, lens, source, image_size, render_size,
    target_box (normalised x0, y0, x1, y1, y down) and, when estimated, the
    estimate.
    """
    seg = _load_json(os.path.join(project.specs_dir, "segmentation.json"))
    configured = dict((getattr(project, "raw_config", {}) or {}).get("reference_cameras") or {})
    rotational = bool(set(str(project.object_type).lower().replace("-", "_").split("_")) & ROTATIONAL_TYPES)
    cameras: Dict[str, Any] = {}
    warnings: List[str] = []
    unknown = set(configured) - set(_sources(project, seg)) if seg else set()
    for name in sorted(unknown):
        warnings.append(f"reference_cameras.{name}: no reference image or mask with that name")

    for name, src in _sources(project, seg).items():
        size = _image_size(src["image"])
        if size is None or not src.get("bbox_xywh"):
            warnings.append(f"reference view '{name}': image or mask box missing; no camera")
            continue
        w, h = size
        bx, by, bw, bh = src["bbox_xywh"]
        spec: Dict[str, Any] = {
            "image": src["image"], "mask": src["mask"], "image_size": [w, h], "render_size": list(_render_size(w, h)),
            "target_box": [bx / w, by / h, (bx + bw) / w, (by + bh) / h],
        }
        cfg = configured.get(name)
        if cfg:
            spec.update({
                "azimuth": float(cfg.get("azimuth", 0.0)), "elevation": float(cfg.get("elevation", 0.0)),
                "ortho": bool(cfg.get("ortho", "lens" not in cfg)), "lens": float(cfg.get("lens", DEFAULT_LENS_MM)),
                "source": "project_yaml",
            })
        elif rotational and os.path.isfile(src["mask"]):
            import cv2
            m = cv2.imread(src["mask"], cv2.IMREAD_GRAYSCALE)
            est = estimate_rim_elevation(m > 127) if m is not None else {"ok": False, "reason": "mask unreadable"}
            spec["estimate"] = est
            if est.get("ok"):
                focal_px = est.get("focal_px")
                lens = focal_px * 36.0 / w if focal_px else None
                spec.update({"azimuth": 0.0, "elevation": float(est["elevation"]),
                             "ortho": lens is None, "lens": float(lens or DEFAULT_LENS_MM), "source": "estimated"})
            else:
                warnings.append(f"reference view '{name}': rim estimate failed ({est.get('reason')}); front default")
        if "source" not in spec:
            spec.update({"azimuth": 0.0, "elevation": 0.0, "ortho": True, "lens": DEFAULT_LENS_MM, "source": "default"})
            if name != "primary" or not rotational:
                warnings.append(f"reference view '{name}': no camera in project.yaml reference_cameras; "
                                f"assuming a front orthographic view")
        cameras[name] = spec
    return {"cameras": cameras, "warnings": warnings}
