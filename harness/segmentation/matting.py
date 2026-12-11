"""
Foreground matting: reference image -> soft alpha.

Backends, tried in this order by ``backend="auto"``:

1. ``alpha``      The image already has a usable alpha channel.
2. ``rembg``      A local background-removal model through the optional
                  ``rembg`` package (``pip install rembg``). The model is
                  chosen with ``HARNESS_MATTING_MODEL`` (default
                  ``isnet-general-use``); keep to models well under the
                  1.5-2 GB weight budget. Weights download on first use.
3. ``classical``  No model. Fits a smooth background surface (handles studio
                  gradients and vignettes) to the image border, marks
                  pixels by colour distance from it, treats neutral darker
                  pixels (contact shadows) as probable background, refines
                  with GrabCut, and feathers the edge with a guided filter.

Every result records which backend ran, why earlier ones were skipped, and a
heuristic confidence in 0..1 (edge contrast, object cut by the frame,
ambiguous pixels). After any backend, small detached blobs far from the
object (sheet labels such as "GRID 02", dust) are removed.

``HARNESS_MATTING_BACKEND`` overrides ``auto``.
"""

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

BACKENDS = ("alpha", "rembg", "classical")
DEFAULT_REMBG_MODEL = "isnet-general-use"
WORK_MAX_SIDE = 1024

_REMBG_SESSIONS: Dict[str, Any] = {}


@dataclass
class MattingResult:
    alpha: np.ndarray                     # float32, H x W, 0..1
    backend: str
    confidence: float
    notes: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def mask(self, threshold: float = 0.5) -> np.ndarray:
        """Binary uint8 mask (0/255)."""
        return ((self.alpha >= threshold) * 255).astype(np.uint8)

    def rgba(self, image_bgr: np.ndarray) -> np.ndarray:
        """BGRA uint8 image (cv2 channel order) with this alpha."""
        bgr = _as_bgr(image_bgr)
        a = np.clip(self.alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return np.dstack([bgr, a])

    def bbox(self) -> Optional[Tuple[int, int, int, int]]:
        """(x, y, w, h) of alpha >= 0.5, or None if empty."""
        ys, xs = np.nonzero(self.alpha >= 0.5)
        if ys.size == 0:
            return None
        return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "confidence": round(float(self.confidence), 3),
            "notes": list(self.notes),
            "bbox_xywh": self.bbox(),
            **self.stats,
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def matte(
    image: Union[str, np.ndarray],
    backend: Optional[str] = None,
    ignore_regions: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    keep_detached: bool = False,
) -> MattingResult:
    """
    Compute a soft alpha for ``image`` (a path, or a BGR/BGRA/gray array as
    cv2 loads it).

    ignore_regions: (x0, y0, x1, y1) boxes forced to background.
    keep_detached:  keep every blob instead of only the object and blobs
                    near it.
    """
    img = _load(image)
    bgr = _as_bgr(img)
    requested = (backend or os.environ.get("HARNESS_MATTING_BACKEND") or "auto").strip().lower()
    if requested not in ("auto",) + BACKENDS:
        raise ValueError(f"Unknown matting backend '{requested}' (expected auto, {', '.join(BACKENDS)})")

    order = BACKENDS if requested == "auto" else (requested,)
    notes: List[str] = []
    bg = _BackgroundModel.fit(bgr)

    alpha = None
    used = None
    for name in order:
        try:
            if name == "alpha":
                alpha = _existing_alpha(img)
                if alpha is None:
                    notes.append("alpha: image has no usable alpha channel")
            elif name == "rembg":
                alpha = _rembg_alpha(bgr)
            else:
                alpha = _classical_alpha(bgr, bg)
        except _Unavailable as e:
            notes.append(f"{name}: {e}")
            alpha = None
        if alpha is not None:
            used = name
            break
    if alpha is None:
        raise RuntimeError("No matting backend produced a result: " + "; ".join(notes))

    if used == "rembg":
        # Models sometimes cut dark glass or screens out as holes. A hole
        # that doesn't have the backdrop's colour can't be see-through.
        lo, _ = bg.thresholds()
        binary = alpha >= 0.5
        filled = _fill_object_holes(binary, bg.distance(), lo)
        added = filled & ~binary
        if added.any():
            alpha = alpha.copy()
            alpha[added] = 1.0
            notes.append(f"filled {int(added.sum())} px of enclosed non-backdrop holes in the model matte")

    if ignore_regions:
        for x0, y0, x1, y1 in ignore_regions:
            alpha[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0.0
    if not keep_detached:
        alpha, removed = _drop_detached_blobs(alpha)
        if removed:
            notes.append(f"removed {removed} detached blob(s) away from the object")

    confidence, stats = _confidence(alpha, bg, used)
    return MattingResult(alpha=alpha.astype(np.float32), backend=used, confidence=confidence, notes=notes, stats=stats)


def matte_file(
    image_path: str,
    rgba_path: Optional[str] = None,
    mask_path: Optional[str] = None,
    backend: Optional[str] = None,
    **kwargs,
) -> MattingResult:
    """Matte an image file and optionally write the RGBA cutout and binary mask."""
    img = _load(image_path)
    result = matte(img, backend=backend, **kwargs)
    if rgba_path:
        os.makedirs(os.path.dirname(os.path.abspath(rgba_path)), exist_ok=True)
        cv2.imwrite(rgba_path, result.rgba(img))
    if mask_path:
        os.makedirs(os.path.dirname(os.path.abspath(mask_path)), exist_ok=True)
        cv2.imwrite(mask_path, result.mask())
    return result


def load_alpha(path: str) -> np.ndarray:
    """Read a mask PNG or an RGBA cutout as float alpha 0..1."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = img[:, :, 3] if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class _Unavailable(Exception):
    """A backend that can't run here (missing package, model, alpha)."""


def _existing_alpha(img: np.ndarray) -> Optional[np.ndarray]:
    if img.ndim != 3 or img.shape[2] != 4:
        return None
    a = img[:, :, 3].astype(np.float32)
    a /= 65535.0 if img.dtype == np.uint16 else 255.0
    transparent = float(np.mean(a < 0.5))
    if transparent < 0.01 or transparent > 0.99:
        return None  # fully opaque (or empty) alpha carries no matte
    return a


def _rembg_alpha(bgr: np.ndarray) -> np.ndarray:
    try:
        from rembg import new_session, remove  # type: ignore
    except Exception as e:  # ImportError, or a broken onnxruntime
        raise _Unavailable(f"rembg not installed ({e.__class__.__name__})")
    model = os.environ.get("HARNESS_MATTING_MODEL", DEFAULT_REMBG_MODEL)
    try:
        session = _REMBG_SESSIONS.get(model)
        if session is None:
            session = new_session(model)
            _REMBG_SESSIONS[model] = session
        from PIL import Image
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = remove(Image.fromarray(rgb), session=session, only_mask=True)
        a = np.asarray(out).astype(np.float32) / 255.0
    except Exception as e:
        raise _Unavailable(f"model '{model}' failed: {e}")
    if a.shape != bgr.shape[:2]:
        a = cv2.resize(a, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return a


class _BackgroundModel:
    """Quadratic surface per Lab channel fitted robustly to the image border."""

    def __init__(self, coeffs: np.ndarray, sigma: float, sigma_ab: float, shape: Tuple[int, int]):
        self.coeffs = coeffs          # 3 x 6
        self.sigma = sigma            # residual std (Delta E 76) on the border
        self.sigma_ab = sigma_ab
        self.shape = shape
        self._lab_cache: Optional[np.ndarray] = None
        self._bg_cache: Optional[np.ndarray] = None

    @staticmethod
    def _design(xs: np.ndarray, ys: np.ndarray, w: int, h: int) -> np.ndarray:
        x = xs / max(1.0, w - 1) * 2.0 - 1.0
        y = ys / max(1.0, h - 1) * 2.0 - 1.0
        return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=1)

    @classmethod
    def fit(cls, bgr: np.ndarray) -> "_BackgroundModel":
        h, w = bgr.shape[:2]
        lab = _lab(bgr)
        b = max(3, int(round(0.03 * min(h, w))))
        band = np.zeros((h, w), dtype=bool)
        band[:b, :] = band[-b:, :] = True
        band[:, :b] = band[:, -b:] = True
        ys, xs = np.nonzero(band)
        if ys.size > 20000:
            pick = np.random.default_rng(0).choice(ys.size, 20000, replace=False)
            ys, xs = ys[pick], xs[pick]
        X = cls._design(xs.astype(np.float64), ys.astype(np.float64), w, h)
        V = lab[ys, xs].astype(np.float64)
        keep = np.ones(len(V), dtype=bool)
        coeffs = np.zeros((3, 6))
        for _ in range(4):
            coeffs = np.linalg.lstsq(X[keep], V[keep], rcond=None)[0].T
            res = np.linalg.norm(V - X @ coeffs.T, axis=1)
            mad = float(np.median(res[keep])) * 1.4826 + 1e-6
            new_keep = res <= max(3.0 * mad, 2.0)
            if new_keep.sum() < 50 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        resid = V[keep] - X[keep] @ coeffs.T
        sigma = float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1)))) if keep.any() else 2.0
        sigma_ab = float(np.sqrt(np.mean(np.sum(resid[:, 1:] ** 2, axis=1)))) if keep.any() else 1.0
        model = cls(coeffs, max(sigma, 0.5), max(sigma_ab, 0.3), (h, w))
        model._lab_cache = lab
        return model

    def lab(self) -> np.ndarray:
        return self._lab_cache

    def background(self) -> np.ndarray:
        if self._bg_cache is None:
            h, w = self.shape
            ys, xs = np.mgrid[0:h, 0:w]
            X = self._design(xs.ravel().astype(np.float64), ys.ravel().astype(np.float64), w, h)
            self._bg_cache = (X @ self.coeffs.T).reshape(h, w, 3).astype(np.float32)
        return self._bg_cache

    def distance(self) -> np.ndarray:
        return np.linalg.norm(self.lab() - self.background(), axis=2)

    def shadow_like(self) -> np.ndarray:
        """Darker than the backdrop with the backdrop's chroma: contact shadows."""
        lab, bg = self.lab(), self.background()
        dl = lab[:, :, 0] - bg[:, :, 0]
        dc = np.linalg.norm(lab[:, :, 1:] - bg[:, :, 1:], axis=2)
        ratio = lab[:, :, 0] / np.maximum(bg[:, :, 0], 1e-3)
        return (dl < 0) & (ratio > 0.3) & (dc < max(3.0 * self.sigma_ab, 4.0))

    def thresholds(self) -> Tuple[float, float]:
        lo = max(4.0 * self.sigma, 5.0)
        hi = max(10.0 * self.sigma, 15.0)
        return lo, hi


def _classical_alpha(bgr: np.ndarray, bg: "_BackgroundModel") -> np.ndarray:
    h, w = bgr.shape[:2]
    d = bg.distance()
    lo, hi = bg.thresholds()
    shadow = bg.shadow_like()

    # Sure foreground: far from the backdrop colour, minus detached specks
    # (sheet labels), eroded away from the edge.
    sure_fg = (d > hi) & ~shadow
    sure_fg = cv2.erode(sure_fg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    sure_fg = _drop_detached_blobs(sure_fg)[0] >= 0.5

    # A neutral grey part (top plate, prism) has the same colour signature as
    # a contact shadow, so the shadow rule only applies where floor shadows
    # fall: below the vertical midpoint of the sure foreground, and in each
    # column below its lowest sure-foreground pixel.
    if sure_fg.any():
        rows = np.flatnonzero(sure_fg.any(axis=1))
        y_mid = (int(rows[0]) + int(rows[-1])) // 2
        shadow[:y_mid, :] = False
        has = sure_fg.any(axis=0)
        lowest = np.where(has, h - 1 - np.argmax(sure_fg[::-1, :], axis=0), -1)
        below = np.arange(h)[:, None] > lowest[None, :]
        shadow &= below

    # Trimap for GrabCut, at a working resolution.
    gc = np.full((h, w), cv2.GC_PR_FGD, dtype=np.uint8)
    gc[(d < lo)] = cv2.GC_PR_BGD
    gc[shadow & (d >= lo)] = cv2.GC_PR_BGD
    border_bg = _connected_to_border(d < lo)
    gc[border_bg] = cv2.GC_BGD
    gc[sure_fg] = cv2.GC_FGD

    scale = min(1.0, WORK_MAX_SIDE / float(max(h, w)))
    binary = None
    if np.any(gc == cv2.GC_FGD) and np.any(gc == cv2.GC_BGD):
        img_s = bgr if scale == 1.0 else cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        gc_s = gc if scale == 1.0 else cv2.resize(gc, (img_s.shape[1], img_s.shape[0]), interpolation=cv2.INTER_NEAREST)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img_s, gc_s, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
            fg_s = ((gc_s == cv2.GC_FGD) | (gc_s == cv2.GC_PR_FGD)).astype(np.uint8)
            binary = fg_s if scale == 1.0 else cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_NEAREST)
            binary = binary.astype(bool)
        except cv2.error:
            binary = None
    if binary is None:
        binary = (d >= lo) & ~shadow

    binary = _fill_object_holes(binary, d, lo)

    # Thin parts (strap lugs, wires, antenna) are 1-2 px wide at reference
    # resolution; GrabCut and feathering erase them. Add back clearly
    # non-backdrop pixels that are connected to the object, and keep them
    # solid through feathering.
    thin = (d >= max(2.0 * lo, 10.0)) & ~shadow & ~binary
    added = np.zeros_like(binary)
    if thin.any():
        n, labels = cv2.connectedComponents((binary | thin).astype(np.uint8), connectivity=8)
        touching = np.unique(labels[binary])
        added = thin & np.isin(labels, touching[touching != 0])
        binary = binary | added
    alpha = _feather(binary, bgr)
    alpha[added] = 1.0
    return alpha


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(image: Union[str, np.ndarray]) -> np.ndarray:
    if isinstance(image, str):
        img = cv2.imread(image, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image}")
        return img
    return np.asarray(image)


def _as_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    return np.ascontiguousarray(img)


def _lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def _connected_to_border(mask: np.ndarray) -> np.ndarray:
    n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge = edge[edge != 0]
    return np.isin(labels, edge)


def _fill_object_holes(binary: np.ndarray, d: np.ndarray, lo: float) -> np.ndarray:
    """Fill enclosed holes unless they look like backdrop (real see-through gaps)."""
    background = ~binary
    outside = _connected_to_border(background)
    holes = background & ~outside
    if not holes.any():
        return binary
    n, labels = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
    out = binary.copy()
    for k in range(1, n):
        region = labels == k
        if float(np.median(d[region])) >= lo:
            out |= region
    return out


def _guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, cv2.CV_32F, k, borderType=cv2.BORDER_REFLECT)
    mi, mp = mean(guide), mean(src)
    cov = mean(guide * src) - mi * mp
    var = mean(guide * guide) - mi * mi
    a = cov / (var + eps)
    b = mp - a * mi
    return mean(a) * guide + mean(b)


def _feather(binary: np.ndarray, bgr: np.ndarray) -> np.ndarray:
    """Soft edge band (a few px) from a guided filter; solid elsewhere."""
    h, w = binary.shape
    r = max(1, int(round(min(h, w) / 300.0)))
    guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    src = binary.astype(np.float32)
    soft = np.clip(_guided_filter(guide, src, r, 1e-3), 0.0, 1.0)
    b8 = binary.astype(np.uint8)
    dist_in = cv2.distanceTransform(b8, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform(1 - b8, cv2.DIST_L2, 3)
    alpha = soft
    alpha[dist_in > r + 1] = 1.0
    alpha[dist_out > r + 1] = 0.0
    return alpha.astype(np.float32)


def _drop_detached_blobs(alpha: np.ndarray) -> Tuple[np.ndarray, int]:
    """Keep the largest blob plus blobs that are large or close to it."""
    fg = (alpha >= 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 2:
        return alpha, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    mx, my, mw, mh = stats[main, :4]
    diag = float(np.hypot(mw, mh))
    main_area = float(stats[main, cv2.CC_STAT_AREA])
    keep = np.zeros(n, dtype=bool)
    keep[main] = True
    for k in range(1, n):
        if k == main:
            continue
        x, y, bw, bh, area = stats[k]
        gap_x = max(0, max(mx - (x + bw), x - (mx + mw)))
        gap_y = max(0, max(my - (y + bh), y - (my + mh)))
        gap = float(np.hypot(gap_x, gap_y))
        if area >= 0.15 * main_area or (area >= 0.0005 * main_area and gap <= 0.05 * diag):
            keep[k] = True
    removed_labels = np.flatnonzero(~keep[1:]) + 1
    if removed_labels.size == 0:
        return alpha, 0
    drop = np.isin(labels, removed_labels)
    # also clear the soft fringe around dropped blobs
    drop = cv2.dilate(drop.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~np.isin(labels, np.flatnonzero(keep))
    out = alpha.copy()
    out[drop] = 0.0
    return out, int(removed_labels.size)


def _confidence(alpha: np.ndarray, bg: "_BackgroundModel", backend: str) -> Tuple[float, Dict[str, Any]]:
    fg = alpha >= 0.5
    area = int(fg.sum())
    h, w = alpha.shape
    stats: Dict[str, Any] = {
        "foreground_fraction": round(area / float(h * w), 4),
        "background_sigma": round(bg.sigma, 3),
    }
    if area == 0:
        return 0.0, stats
    d = bg.distance()
    lo, hi = bg.thresholds()
    f8 = fg.astype(np.uint8)
    ring_in = f8.astype(bool) & ~cv2.erode(f8, np.ones((5, 5), np.uint8)).astype(bool)
    contrast = float(np.median(d[ring_in])) if ring_in.any() else 0.0
    c_contrast = float(np.clip((contrast - lo) / max(hi, 1e-6), 0.0, 1.0))
    border = np.concatenate([fg[0], fg[-1], fg[:, 0], fg[:, -1]])
    touching = float(border.mean())
    c_frame = 1.0 - min(1.0, touching * 4.0)
    ambiguous = float(np.mean((d[fg] < lo)))
    c_ambig = 1.0 - min(1.0, ambiguous * 3.0)
    conf = 0.5 * c_contrast + 0.3 * c_frame + 0.2 * c_ambig
    if backend == "alpha":
        conf = max(conf, 0.95)
    stats.update({
        "edge_contrast_delta_e": round(contrast, 2),
        "frame_contact_fraction": round(touching, 4),
        "backdrop_coloured_foreground_fraction": round(ambiguous, 4),
    })
    return round(float(conf), 3), stats
