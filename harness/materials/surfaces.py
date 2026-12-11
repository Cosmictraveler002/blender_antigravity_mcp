"""
Alpha-derived textures (Stage 2B)
=================================

For one component mask in a white-balanced photo, split the surface into:

* a **base** layer: ``flat`` (one colour + scalar roughness) or ``tile`` (a
  repeating material made seamless from the largest clean patch), and
* **decal** layers: compact regions whose colour differs from the base
  (labels, logos, printed text, badges), cut out as RGBA with soft alpha.

All functions are pure numpy; ``harness.materials.builder`` writes the files.

Colour conventions: ``srgb`` images are display sRGB floats in [0, 1],
``lin`` images the same pixels in linear light. Textures are written as
sRGB-encoded PNGs (Blender reads Base Color images as sRGB); roughness and
normal maps are data (Non-Color). Normal maps use the OpenGL convention
(green = +Y up), which is what Blender expects.
"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from harness.utils.color_math import (
    linear_to_srgb_array, rgb_array_to_lab, srgb_to_linear_array,
)

_LUM = np.array([0.2126, 0.7152, 0.0722])


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _blobs(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def _normalized_blur(values: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian average of ``values`` using only pixels where weight > 0 (fills the rest)."""
    w = weight.astype(np.float32)
    if values.ndim == 3:
        num = cv2.GaussianBlur(values.astype(np.float32) * w[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    else:
        num = cv2.GaussianBlur(values.astype(np.float32) * w, (0, 0), sigma)
        den = cv2.GaussianBlur(w, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)


def _wrap_filter(img: np.ndarray, pad: int, fn) -> np.ndarray:
    """Apply ``fn`` with periodic borders (OpenCV filters don't all support BORDER_WRAP)."""
    widths = ((pad, pad), (pad, pad)) + ((0, 0),) * (img.ndim - 2)
    out = fn(np.pad(img, widths, mode="wrap"))
    return out[pad:-pad, pad:-pad]


def wrap_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    pad = int(np.ceil(3 * sigma)) + 1
    return _wrap_filter(img.astype(np.float32), pad, lambda a: cv2.GaussianBlur(a, (0, 0), sigma))


def _weighted_lab(lab: np.ndarray) -> np.ndarray:
    """Lightness counts half: shading changes L* far more than it changes hue."""
    out = lab.astype(np.float32).copy()
    out[..., 0] *= 0.5
    return out


# ─── Base / decal split and classification ───────────────────────────────────

def internal_boundary_contact(group: np.ndarray, mask: np.ndarray, object_mask: np.ndarray) -> float:
    """
    Fraction of a decal group's outline lying on the component's *internal*
    boundary (next to another part, not the object silhouette). High values
    mean a neighbouring part leaked into this mask, not a printed decal.
    """
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    outside_neighbour = (cv2.dilate(mask.astype(np.uint8), k3, iterations=2) > 0) & ~mask & object_mask
    near_internal = cv2.dilate(outside_neighbour.astype(np.uint8), k3, iterations=2) > 0
    g = group.astype(np.uint8)
    outline = (g > 0) & ~(cv2.erode(g, k3) > 0)
    n = int(outline.sum())
    return float((outline & near_internal).sum()) / n if n else 0.0


def split_surface(srgb: np.ndarray, mask: np.ndarray, spec: Optional[np.ndarray] = None,
                  max_clusters: int = 4, min_delta: float = 12.0,
                  object_mask: Optional[np.ndarray] = None, max_internal_contact: float = 0.3,
                  min_contrast: float = 15.0) -> Dict[str, Any]:
    """
    Find the base colour region and the decal candidates of one component.

    1. k-means (k <= 4) on (0.5 L*, a*, b*) of the diffuse pixels; the largest
       cluster is the base.
    2. A local base colour ``B`` is spread over the whole component by
       normalised blurring of the base pixels (follows the shading).
    3. Pixels further than ``T = max(min_delta, 3 * spread)`` from ``B`` are
       outliers. Outlier blobs above a minimum size, grouped by proximity
       (letters of one word join), become decal groups.
    4. A group is kept only if it stands out from the 2-px ring around it by
       ``min_contrast`` (ΔL* or Δa*b* between medians): print is crisp and
       contrasty; soft highlights, grain and dials blend into their ring.
    5. With ``object_mask`` (the whole object's alpha), groups hugging the
       component's internal boundary are dropped as leaked neighbour parts.

    Returns ``{"base_mask", "outlier_mask", "decal_groups": [mask...],
    "texture_strength", "base_fraction", "rejected_groups"}`` (masks are bool HxW).
    """
    m = mask > 0
    area = int(m.sum())
    H, W = m.shape
    empty = np.zeros_like(m)
    if area < 64:
        return {"base_mask": m, "outlier_mask": empty, "decal_groups": [],
                "texture_strength": 0.0, "base_fraction": 1.0}
    diffuse = m & ~spec if spec is not None else m
    if diffuse.sum() < 32:
        diffuse = m
    lab = rgb_array_to_lab(srgb).astype(np.float32)
    wl = _weighted_lab(lab)

    feats = wl[diffuse]
    if len(feats) > 20000:
        feats = feats[np.random.default_rng(0).choice(len(feats), 20000, replace=False)]
    uniq = len(np.unique(np.round(feats, 0), axis=0))
    k = int(max(1, min(max_clusters, uniq)))
    if k > 1:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        cv2.setRNGSeed(0)
        _, _, centres = cv2.kmeans(feats.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        d_all = np.linalg.norm(wl[..., None, :] - centres[None, None], axis=-1)
        labels = np.argmin(d_all, axis=-1)
        counts = np.bincount(labels[diffuse], minlength=k)
        base_id = int(np.argmax(counts))
        base_seed = diffuse & (labels == base_id)
    else:
        base_seed = diffuse

    size = np.sqrt(area)
    sigma = max(3.0, size / 10.0)
    B = _normalized_blur(wl, base_seed, sigma)
    d = np.linalg.norm(wl - B, axis=-1)
    spread = float(np.median(d[base_seed])) * 1.4826 if base_seed.any() else 0.0
    T = max(min_delta, 3.0 * spread)
    # Highlights are not excluded yet: white print is bright and unsaturated
    # too. A bright group made of several separate blobs (letters) is print;
    # one or two blobs that are mostly "specular" are highlights (below).
    outlier = m & (d > T)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    outlier = cv2.morphologyEx(outlier.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
    outlier &= m
    # Only speckles go here; letters are small, the size test is per group.
    outlier = _blobs(outlier, 4)

    # Group nearby blobs (letters, logo pieces) into one decal each.
    groups: List[np.ndarray] = []
    rejected = 0
    rejected_soft = 0
    highlights = 0
    if outlier.any():
        r = max(2, int(round(0.03 * size)))
        kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        grouped = cv2.dilate(outlier.astype(np.uint8), kg) > 0
        n, lab_g = cv2.connectedComponents(grouped.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            g = outlier & (lab_g == i)
            if g.sum() < max(20, int(0.002 * area)):
                continue
            if spec is not None and (g & spec).sum() > 0.5 * g.sum():
                n_parts = cv2.connectedComponents(g.astype(np.uint8), connectivity=8)[0] - 1
                if n_parts < 3:
                    highlights += 1
                    continue
            ring = (cv2.dilate(g.astype(np.uint8), k3, iterations=2) > 0) & ~g & m
            if ring.sum() < 8:
                ring = m & ~g
            gl, rl = np.median(lab[g], axis=0), np.median(lab[ring], axis=0)
            if max(abs(gl[0] - rl[0]), float(np.hypot(gl[1] - rl[1], gl[2] - rl[2]))) < min_contrast:
                rejected_soft += 1
                continue
            if object_mask is not None and \
                    internal_boundary_contact(g, m, object_mask > 0) > max_internal_contact:
                rejected += 1
                continue
            groups.append(g)

    kept = np.zeros_like(m)
    for g in groups:
        kept |= g
    base = m & ~outlier
    if spec is not None:
        base &= ~spec
    # Micro-texture strength: high-pass lightness spread on the base region,
    # away from part edges and seams (those are structure, not grain).
    L = lab[..., 0]
    hp = L - _normalized_blur(L, base, max(2.0, size / 20.0))
    grain = base & ~structure_edges(srgb, base)
    if grain.sum() < 0.25 * max(1, base.sum()):
        grain = base
    ts = float(np.std(hp[grain])) if grain.sum() > 16 else 0.0
    return {
        "base_mask": base,
        "outlier_mask": outlier,
        "decal_groups": groups,
        "texture_strength": round(ts, 3),
        "base_fraction": round(float(base.sum()) / area, 4),
        "outlier_threshold": round(T, 2),
        "rejected_groups": rejected,
        "low_contrast_groups": rejected_soft,
        "highlight_groups": highlights,
        "decal_mask": kept,
    }


def measure_and_split(srgb: np.ndarray, lin: np.ndarray, mask: np.ndarray, words=(),
                      roughness_prior: Optional[float] = None, metallic_prior: Optional[float] = None,
                      object_mask: Optional[np.ndarray] = None):
    """
    Find decals first, then measure albedo / roughness / metallic on the rest.
    Returns ``(measurement, split)``; used by both the materials stage and the
    colour analyzer so their numbers agree.
    """
    from harness.materials.photometry import measure_component, specular_mask
    spec = specular_mask(srgb, mask)
    split = split_surface(srgb, mask, spec, object_mask=object_mask)
    meas = measure_component(srgb, lin, mask, words, roughness_prior, metallic_prior,
                             exclude=split["decal_mask"])
    meas["_specular_mask"] = meas["_specular_mask"] | (spec & ~split["decal_mask"])
    return meas, split


def classify_base(texture_strength: float, uniform_below: float = 2.5) -> str:
    """``flat`` for plain paint/plastic, ``tile`` for a visible repeating structure."""
    return "flat" if texture_strength < uniform_below else "tile"


# ─── Tileable base texture ────────────────────────────────────────────────────

def largest_clean_square(clean: np.ndarray) -> Optional[Tuple[int, int, int]]:
    """(x, y, side) of the largest axis-aligned square fully inside ``clean``."""
    if not clean.any():
        return None
    dist = cv2.distanceTransform(np.pad(clean.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    half = int(np.floor(dist[y, x] / np.sqrt(2.0)))
    if half < 1:
        return None
    side = 2 * half
    x0, y0 = max(0, x - half), max(0, y - half)
    return int(x0), int(y0), int(side)


def remove_shading(lin_patch: np.ndarray, sigma: Optional[float] = None) -> np.ndarray:
    """Divide out the low-frequency light falloff, keep the mean colour."""
    s = sigma or max(2.0, min(lin_patch.shape[:2]) / 4.0)
    low = cv2.GaussianBlur(lin_patch.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT)
    mean = lin_patch.reshape(-1, 3).mean(axis=0)
    return np.clip(lin_patch / np.maximum(low, 1e-4) * mean, 0.0, 1.0)


def structure_edges(srgb: np.ndarray, mask: np.ndarray, sigma: float = 3.0,
                    min_grad: float = 2.5) -> np.ndarray:
    """
    Edges coarser than the micro-texture (part edges, seams, edge highlights):
    gradient of L* after a ``sigma`` blur that is a robust outlier (median +
    5 MAD, at least ``min_grad``) inside the mask, plus thin lines (residual
    from a 5x5 median above median + 5 MAD and 4 L*, in runs of 8+ px).
    A tile cut across one of these repeats it as a visible grid.
    """
    L = rgb_array_to_lab(srgb)[..., 0].astype(np.float32)
    Lb = cv2.GaussianBlur(L, (0, 0), sigma)
    g = np.hypot(cv2.Sobel(Lb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Lb, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    m = mask > 0
    if m.sum() < 16:
        return np.zeros_like(m)
    def _robust_thr(v, k, floor):
        med = float(np.median(v))
        return max(floor, med + k * 1.4826 * float(np.median(np.abs(v - med))))

    # Outliers relative to the surface's own statistics: a stationary grain
    # flags (almost) nothing, a seam or part edge stands out.
    e = (g > _robust_thr(g[m], 5.0, min_grad)) & m
    # Thin lines (panel seams, edge glints) vanish in the blur: find them as
    # strong residuals from a 5x5 median, kept only as elongated runs.
    med = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 5).astype(np.float32)
    res = np.abs(L - med)
    thin = (res > _robust_thr(res[m], 5.0, 4.0)) & m
    e |= _blobs(thin, 8)
    return cv2.dilate(e.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0


def flatten_tile(lin: np.ndarray, sigma: Optional[float] = None) -> np.ndarray:
    """Remove low-frequency light/blend variation from a tile (periodic blur, mean kept)."""
    s = sigma or max(2.0, min(lin.shape[:2]) / 6.0)
    low = wrap_blur(lin, s)
    mean = lin.reshape(-1, 3).mean(axis=0)
    return np.clip(lin / np.maximum(low, 1e-4) * mean, 0.0, 1.0).astype(np.float32)


def make_tileable(img: np.ndarray) -> np.ndarray:
    """
    Seamless version of ``img`` (HxWxC float): blend it with a copy shifted by
    half its size, using a weight that is 0 at the borders. The shifted copy is
    continuous across the wrap, so the result is too. The blend is
    variance-preserving (divides by sqrt(w² + (1-w)²)) so the texture does not
    wash out where the two copies mix.
    """
    H, W = img.shape[:2]
    rolled = np.roll(np.roll(img, H // 2, axis=0), W // 2, axis=1)
    wy = np.sin(np.pi * (np.arange(H) + 0.5) / H) ** 2
    wx = np.sin(np.pi * (np.arange(W) + 0.5) / W) ** 2
    w = np.outer(wy, wx)
    if img.ndim == 3:
        w = w[..., None]
    mu = img.reshape(-1, img.shape[-1]).mean(axis=0) if img.ndim == 3 else img.mean()
    out = (w * (img - mu) + (1 - w) * (rolled - mu)) / np.sqrt(w ** 2 + (1 - w) ** 2) + mu
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def seam_delta_e(tile_srgb: np.ndarray) -> Dict[str, float]:
    """
    Seam check across the wrap edge. Mean CIE76 ΔE between the first and last
    column (and row) of a lightly smoothed tile, next to the same measure for
    neighbouring interior columns/rows (the texture's own pixel-to-pixel change).
    """
    t = wrap_blur(tile_srgb, 1.0)
    lab = rgb_array_to_lab(np.clip(t, 0, 1))
    wrap = 0.5 * (np.linalg.norm(lab[:, 0] - lab[:, -1], axis=-1).mean()
                  + np.linalg.norm(lab[0] - lab[-1], axis=-1).mean())
    inner = 0.5 * (np.linalg.norm(np.diff(lab, axis=1), axis=-1).mean()
                   + np.linalg.norm(np.diff(lab, axis=0), axis=-1).mean())
    return {"wrap": round(float(wrap), 3), "interior": round(float(inner), 3)}


def is_tileable(tile_srgb: np.ndarray, max_delta: float = 2.0) -> bool:
    s = seam_delta_e(tile_srgb)
    return s["wrap"] <= max(max_delta, 1.25 * s["interior"])


def normalize_albedo(tile_lin: np.ndarray, target_lin: np.ndarray) -> np.ndarray:
    """``tex / mean(tex) * target`` per channel, in linear light (replaces the multiply tint)."""
    mean = tile_lin.reshape(-1, 3).mean(axis=0)
    out = tile_lin / np.maximum(mean, 1e-5) * np.asarray(target_lin, dtype=np.float64)
    out = np.clip(out, 0.0, 1.0)
    # Clipping can pull the mean down; one rescale pass fixes most of it.
    mean2 = out.reshape(-1, 3).mean(axis=0)
    return np.clip(out * (np.asarray(target_lin) / np.maximum(mean2, 1e-5)), 0.0, 1.0).astype(np.float32)


def height_from_albedo(tile_lin: np.ndarray, sigma: Optional[float] = None) -> np.ndarray:
    """High-pass luminance as a height field in [-1, 1] (brighter = raised)."""
    lum = tile_lin.astype(np.float32) @ _LUM.astype(np.float32)
    s = sigma or max(1.5, min(lum.shape) / 8.0)
    hp = lum - wrap_blur(lum, s)
    scale = float(np.percentile(np.abs(hp), 99)) or 1.0
    return np.clip(hp / scale, -1.0, 1.0)


def normal_from_height(height: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """
    Tangent-space normal map, OpenGL convention, as floats in [0, 1].
    Image rows go down while +Y (green) goes up, so ny = +dh/drow.
    Gradients wrap around the borders so the map stays tileable.
    """
    h = height.astype(np.float32)
    gx = _wrap_filter(h, 2, lambda a: cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)) / 8.0
    gy = _wrap_filter(h, 2, lambda a: cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    n = np.stack([-gx * strength, gy * strength, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(np.float32)


def roughness_from_height(height: np.ndarray, base: float, amplitude: float = 0.08) -> np.ndarray:
    """Raised (brighter) grain slightly smoother; the map's mean equals ``base``."""
    r = base - amplitude * height
    r = np.clip(r + (base - r.mean()), 0.02, 0.98)
    return r.astype(np.float32)


def build_tile(lin: np.ndarray, srgb: np.ndarray, clean: np.ndarray, target_lin: np.ndarray,
               roughness: float, min_side: int = 24, max_side: int = 512) -> Optional[Dict[str, Any]]:
    """
    In-house tile from the photo: largest clean square away from coarse edges
    -> shading removed -> seamless -> low frequencies flattened -> albedo
    normalised to ``target_lin`` -> height, normal and roughness maps. Returns None when no square of ``min_side`` px fits.
    """
    clean = clean & ~structure_edges(srgb, clean)
    sq = largest_clean_square(clean)
    if sq is None or sq[2] < min_side:
        return None
    x, y, s = sq
    s = min(s, max_side)
    patch = lin[y:y + s, x:x + s].astype(np.float32)
    patch = remove_shading(patch)
    tile = flatten_tile(make_tileable(patch))
    tile = normalize_albedo(tile, target_lin)
    height = height_from_albedo(tile)
    return {
        "albedo_linear": tile,
        "normal": normal_from_height(height),
        "roughness": roughness_from_height(height, roughness),
        "source_square_xywh": [x, y, s, s],
        "seam": seam_delta_e(linear_to_srgb_array(tile)),
    }


# ─── Decals ───────────────────────────────────────────────────────────────────

def bleed_edges(rgb: np.ndarray, alpha: np.ndarray, radius: int = 4) -> np.ndarray:
    """
    Fill the colour of transparent pixels with the nearest opaque colour so
    mipmaps and bilinear filtering don't pull a dark or light halo in.
    """
    hard = alpha >= 0.5
    if hard.all() or not hard.any():
        return rgb
    u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    filled = cv2.inpaint(u8, (~hard).astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    out = rgb.copy()
    out[~hard] = filled[~hard].astype(np.float32) / 255.0
    return out


def extract_decal(srgb: np.ndarray, group: np.ndarray, component: np.ndarray,
                  base_mask: Optional[np.ndarray] = None, pad: int = 4,
                  feather: float = 0.8, solid_spread: float = 0.35) -> Dict[str, Any]:
    """
    RGBA cut-out of one decal group.

    * **Solid print** (one ink colour: the purest print pixels vary little
      compared with their contrast to the surface): every pixel is unmixed in
      linear light as ``c = a * ink + (1 - a) * base_local``, giving a soft
      alpha and a constant ink colour. Thin, blurred strokes come out at full
      colour with the right coverage, and there is no halo.
    * **Multi-colour** (labels with artwork): photo pixels, alpha = the
      group's pixels (closed) with an outward feather, colour bled outward.
    """
    ys, xs = np.nonzero(group)
    H, W = group.shape
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    comp = component[y0:y1, x0:x1] > 0
    g = group[y0:y1, x0:x1].astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
    crop = srgb[y0:y1, x0:x1].astype(np.float32)
    lin = srgb_to_linear_array(crop).astype(np.float32)

    mode = "photo"
    rgb, a = None, None
    if base_mask is not None:
        bm = base_mask[y0:y1, x0:x1] & comp & ~(g > 0)
        if bm.sum() >= 8:
            b = _normalized_blur(lin, bm, 3.0)
            dist = np.linalg.norm(lin - b, axis=-1)
            gp = g > 0
            top = gp & (dist >= np.percentile(dist[gp], 70))
            ink = np.median(lin[top], axis=0)
            lab_top = rgb_array_to_lab(linear_to_srgb_array(lin[top]))
            contrast = float(np.linalg.norm(rgb_array_to_lab(linear_to_srgb_array(ink)[None])[0]
                                            - rgb_array_to_lab(linear_to_srgb_array(np.median(b[gp], axis=0))[None])[0]))
            spread = float(np.mean(np.std(lab_top, axis=0)))
            if contrast > 1e-3 and spread < solid_spread * contrast:
                fb = ink[None, None] - b
                den = np.maximum(np.sum(fb * fb, axis=-1), 1e-8)
                a = np.clip(np.sum((lin - b) * fb, axis=-1) / den, 0.0, 1.0)
                near = cv2.dilate(g, k, iterations=2) > 0
                a = (a * near * comp).astype(np.float32)
                rgb = np.broadcast_to(linear_to_srgb_array(ink), crop.shape).astype(np.float32).copy()
                mode = "solid_ink"
    if rgb is None:
        a = g.astype(np.float32)
        if feather > 0:
            a = np.maximum(cv2.GaussianBlur(a, (0, 0), feather), a)   # feather outward only
        a *= comp
        rgb = bleed_edges(crop, a)
    return {"rgba": np.dstack([rgb, a]).astype(np.float32),
            "bbox_xywh": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
            "coverage": round(float(g.sum()) / max(1, int((component > 0).sum())), 4),
            "mode": mode}


def unwrap_cylinder(img: np.ndarray, x_left: float, x_right: float) -> np.ndarray:
    """
    Cylindrical unwrap of an image region on a vertical-axis cylinder whose
    silhouette spans columns [x_left, x_right] in ``img`` coordinates (they may
    lie outside the image when it is a crop). Output columns are equal arc
    lengths, so print near the silhouette is stretched back to its true width.
    Columns outside the silhouette are dropped.
    """
    H, W = img.shape[:2]
    xc = 0.5 * (x_left + x_right)
    R = max(1.0, 0.5 * (x_right - x_left))
    lim = 0.98  # stay just inside the silhouette, where the mapping blows up
    a0 = np.arcsin(np.clip((max(0.0, x_left) - xc) / R, -lim, lim))
    a1 = np.arcsin(np.clip((min(W - 1.0, x_right) - xc) / R, -lim, lim))
    out_w = max(2, int(round(R * (a1 - a0))) + 1)
    ang = np.linspace(a0, a1, out_w)
    map_x = np.tile((xc + R * np.sin(ang)).astype(np.float32), (H, 1))
    map_y = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, out_w))
    return cv2.remap(img.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ─── Encoding for files ───────────────────────────────────────────────────────

def to_u8_srgb_from_linear(lin: np.ndarray) -> np.ndarray:
    return (np.clip(linear_to_srgb_array(lin), 0, 1) * 255 + 0.5).astype(np.uint8)


def to_u8(data: np.ndarray) -> np.ndarray:
    return (np.clip(data, 0, 1) * 255 + 0.5).astype(np.uint8)


def srgb_u8_to_linear(img_u8: np.ndarray) -> np.ndarray:
    return srgb_to_linear_array(img_u8.astype(np.float64) / 255.0).astype(np.float32)
