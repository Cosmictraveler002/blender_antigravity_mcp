"""
Photometric normalisation and per-component reflectance estimates (Stage 2A)
============================================================================

Everything downstream (textures, BSDF values, comparisons) needs colours that
describe the surface, not the lighting. This module:

1. **White balance**: neutralises the backdrop (pixels with alpha ~ 0) in
   linear light. The overall exposure is kept unless a grey card region is
   given, in which case the card is mapped to its known reflectance.
   Strongly coloured backdrops (green screen, coloured paper) are not used:
   the result says ``method: none``.
2. **Specular mask**: unsaturated pixels much brighter than the component's
   own median, inside the component mask only (works on dark parts too, where
   a fixed "V > 215" rule never fires).
3. **Component estimates**: ``albedo_srgb`` / ``albedo_linear`` (median of the
   diffuse pixels after white balance), ``roughness_estimate`` (from the size
   of the highlight relative to the part, not from gradient energy),
   ``metallic_hint`` (category words, then highlight colour), each with a
   confidence in [0, 1].

These are single-photo estimates: an albedo taken from one lit photo still
contains shading. Confidence values say how far to trust each number.
"""

from typing import Any, Dict, Optional, Sequence

import cv2
import numpy as np

from harness.utils.color_math import (
    linear_to_srgb_array, rgb_array_to_lab, rgb_to_hex, srgb_to_linear_array,
)

# Words that settle the metallic question better than the pixels can.
METAL_WORDS = {"metal", "metallic", "aluminum", "aluminium", "steel", "brass", "copper", "chrome",
               "chromed", "magnesium", "alloy", "titanium", "silver", "gold", "nickel", "zinc", "iron",
               "bayonet", "mount"}
DIELECTRIC_WORDS = {"plastic", "rubber", "leather", "leatherette", "glass", "lens", "screen", "display",
                    "ceramic", "wood", "bamboo", "paper", "cardboard", "fabric", "cloth", "paint", "painted",
                    "label", "polymer", "silicone", "foam", "cork", "stone", "concrete", "vinyl"}

# Typical roughness when the photo shows no usable highlight.
CATEGORY_ROUGHNESS = {
    "glass": 0.05, "lens": 0.05, "screen": 0.1, "chrome": 0.1, "metal": 0.35, "aluminum": 0.35,
    "plastic": 0.45, "paint": 0.4, "rubber": 0.8, "leather": 0.6, "leatherette": 0.65,
    "wood": 0.6, "bamboo": 0.55, "paper": 0.75, "cardboard": 0.8, "fabric": 0.85, "ceramic": 0.3,
}


def _words(*texts: Any) -> set:
    out = set()
    for t in texts:
        if isinstance(t, (list, tuple)):
            out |= _words(*t)
        elif t:
            out |= set(str(t).lower().replace("_", " ").replace("-", " ").split())
    return out


def _to_float_srgb(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb.dtype == np.uint8:
        return img_rgb.astype(np.float64) / 255.0
    return np.clip(img_rgb.astype(np.float64), 0.0, 1.0)


# ─── 1. White balance ─────────────────────────────────────────────────────────

def white_balance(
    img_rgb: np.ndarray,
    alpha: Optional[np.ndarray] = None,
    grey_card: Optional[Sequence[int]] = None,
    grey_card_reflectance: Optional[float] = None,
    max_backdrop_chroma: float = 18.0,
    gain_limits: Sequence[float] = (0.6, 1.6),
) -> Dict[str, Any]:
    """
    Return ``{"srgb": HxWx3 float, "linear": HxWx3 float, "gains": [r,g,b],
    "exposure": float, "method": str, "notes": [...]}``.

    ``grey_card`` is an ``[x, y, w, h]`` pixel region of a neutral patch; with
    ``grey_card_reflectance`` (e.g. 0.18) the exposure is set from it too.
    Otherwise the backdrop (alpha < 0.05) is made neutral and exposure is kept.
    """
    srgb = _to_float_srgb(img_rgb)
    lin = srgb_to_linear_array(srgb)
    notes = []
    gains = np.ones(3)
    exposure = 1.0
    method = "none"

    ref = None
    if grey_card is not None:
        x, y, w, h = (int(v) for v in grey_card)
        patch = lin[max(0, y):y + h, max(0, x):x + w].reshape(-1, 3)
        if len(patch) >= 16:
            ref = np.median(patch, axis=0)
            method = "grey_card"
        else:
            notes.append("grey card region is empty; ignored")
    if ref is None and alpha is not None:
        a = alpha.astype(np.float64)
        if a.max() > 1.0:
            a = a / 255.0
        bg = lin[a < 0.05]
        if len(bg) >= max(64, 0.02 * a.size):
            lum = bg @ np.array([0.2126, 0.7152, 0.0722])
            lo, hi = np.percentile(lum, [5, 95])
            bg = bg[(lum >= lo) & (lum <= hi)]
            cand = np.median(bg, axis=0)
            lab = rgb_array_to_lab(linear_to_srgb_array(cand)[None, :])[0]
            chroma = float(np.hypot(lab[1], lab[2]))
            if chroma > max_backdrop_chroma:
                notes.append(f"backdrop is coloured (chroma {chroma:.1f}); white balance skipped")
            elif cand.min() < 1e-3:
                notes.append("backdrop is black; white balance skipped")
            else:
                ref = cand
                method = "backdrop"
        else:
            notes.append("too little backdrop visible; white balance skipped")

    if ref is not None and ref.min() > 1e-4:
        lum_ref = float(ref @ np.array([0.2126, 0.7152, 0.0722]))
        gains = lum_ref / ref
        lo_g, hi_g = gain_limits
        if gains.min() < lo_g or gains.max() > hi_g:
            notes.append(f"white-balance gains {np.round(gains, 3).tolist()} clipped to {list(gain_limits)}")
        gains = np.clip(gains, lo_g, hi_g)
        if method == "grey_card" and grey_card_reflectance:
            exposure = float(grey_card_reflectance) / max(1e-4, lum_ref)

    lin_out = np.clip(lin * gains * exposure, 0.0, 1.0)
    return {
        "srgb": linear_to_srgb_array(lin_out),
        "linear": lin_out,
        "gains": [round(float(g), 4) for g in gains],
        "exposure": round(float(exposure), 4),
        "method": method,
        "notes": notes,
    }


# ─── 2. Specular mask ─────────────────────────────────────────────────────────

def specular_mask(srgb: np.ndarray, mask: np.ndarray, min_rise: float = 15.0,
                  max_saturation: float = 0.3) -> np.ndarray:
    """
    Highlights inside ``mask``: L* at least ``max(min_rise, 3 * MAD)`` above the
    component's median L*, and low HSV saturation (highlights on dielectrics
    are white; coloured metals are handled by the metallic estimate).
    """
    m = mask > 0
    out = np.zeros(m.shape, dtype=bool)
    if m.sum() < 16:
        return out
    lab = rgb_array_to_lab(srgb)
    L = lab[..., 0]
    vals = L[m]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    rise = max(min_rise, 3.0 * mad)
    mx = srgb.max(axis=-1)
    sat = (mx - srgb.min(axis=-1)) / np.maximum(mx, 1e-6)
    out = m & (L > med + rise) & (sat < max_saturation)
    return out


# ─── 3. Component estimates ───────────────────────────────────────────────────

def _erode(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    er = cv2.erode((mask > 0).astype(np.uint8), k) > 0
    return er if er.sum() >= 0.3 * (mask > 0).sum() else mask > 0


def estimate_albedo(srgb: np.ndarray, lin: np.ndarray, mask: np.ndarray,
                    spec: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Median of diffuse pixels (no highlights, L* between the 10th and 90th percentile)."""
    inner = _erode(mask, 2)
    if spec is not None:
        cand = inner & ~spec
        if cand.sum() >= 16:
            inner = cand
    n = int(inner.sum())
    if n == 0:
        return {"albedo_srgb": None, "albedo_linear": None, "confidence": 0.0, "pixels": 0}
    L = rgb_array_to_lab(srgb[inner])[:, 0]
    lo, hi = np.percentile(L, [10, 90])
    keep = (L >= lo) & (L <= hi)
    if keep.sum() < 8:
        keep = np.ones_like(L, dtype=bool)
    lin_med = np.median(lin[inner][keep], axis=0)
    s = linear_to_srgb_array(lin_med)
    iqr = float(np.subtract(*np.percentile(L, [75, 25])))
    # More pixels and a tighter lightness spread -> more trust.
    conf = min(1.0, n / 2000.0) * (1.0 - min(1.0, iqr / 40.0)) * 0.9 + 0.1 * min(1.0, n / 200.0)
    lab = rgb_array_to_lab(s[None, :])[0]
    return {
        "albedo_srgb": [round(float(c), 4) for c in s],
        "albedo_linear": [round(float(c), 4) for c in lin_med],
        "hex": rgb_to_hex(tuple(s)),
        "cie_lab": [round(float(c), 2) for c in lab],
        "lightness_iqr": round(iqr, 2),
        "confidence": round(float(np.clip(conf, 0.0, 1.0)), 3),
        "pixels": n,
    }


def estimate_roughness(srgb: np.ndarray, mask: np.ndarray, spec: np.ndarray,
                       words: set = frozenset(), prior: Optional[float] = None) -> Dict[str, Any]:
    """
    Highlight-size heuristic. A glossy surface gives a small, sharp highlight;
    a rough one a broad, dim lobe. We measure the radius of the region above
    half the highlight's rise over the body (half-maximum), relative to the
    component's equivalent radius ``r``, and the highlight contrast ``c``:

        roughness = 0.06 + 1.5 * r + 0.25 * (1 - c), clipped to [0.03, 0.95]

    Without a highlight the value comes from ``prior`` or the category table,
    with low confidence.
    """
    m = mask > 0
    area = int(m.sum())
    fallback = prior
    if fallback is None:
        for w, v in CATEGORY_ROUGHNESS.items():
            if w in words:
                fallback = v
                break
    if fallback is None:
        fallback = 0.5
    spec_frac = float(spec.sum()) / max(1, area)
    if area < 64 or spec.sum() < 4 or spec_frac > 0.5:
        return {"roughness": round(float(fallback), 3), "confidence": 0.2,
                "method": "prior", "highlight_fraction": round(spec_frac, 4)}

    L = cv2.GaussianBlur(rgb_array_to_lab(srgb)[..., 0].astype(np.float32), (0, 0), 1.0)
    body = float(np.median(L[m & ~spec]))
    n_lab, labels = cv2.connectedComponents(spec.astype(np.uint8), connectivity=8)
    best, best_peak = None, -1.0
    for i in range(1, n_lab):
        blob = labels == i
        peak = float(L[blob].max())
        if blob.sum() >= 2 and peak > best_peak:
            best, best_peak = blob, peak
    if best is None:
        return {"roughness": round(float(fallback), 3), "confidence": 0.2,
                "method": "prior", "highlight_fraction": round(spec_frac, 4)}
    half = body + 0.5 * (best_peak - body)
    above = (L >= half) & m
    # Keep only the half-max region connected to the brightest blob.
    n2, lab2 = cv2.connectedComponents(above.astype(np.uint8), connectivity=8)
    ids = np.unique(lab2[best & above])
    ids = ids[ids > 0]
    region = np.isin(lab2, ids) if len(ids) else best
    r = np.sqrt(region.sum() / np.pi) / max(1.0, np.sqrt(area / np.pi))
    c = float(np.clip((best_peak - body) / 60.0, 0.0, 1.0))
    rough = float(np.clip(0.06 + 1.5 * r + 0.25 * (1.0 - c), 0.03, 0.95))
    conf = 0.35 + 0.3 * c
    if prior is not None:
        rough = 0.8 * rough + 0.2 * float(prior)
    return {"roughness": round(rough, 3), "confidence": round(conf, 3), "method": "highlight",
            "highlight_fraction": round(spec_frac, 4), "highlight_radius_ratio": round(float(r), 4),
            "highlight_contrast": round(c, 3)}


def estimate_metallic(srgb: np.ndarray, mask: np.ndarray, spec: np.ndarray,
                      words: set = frozenset(), prior: Optional[float] = None) -> Dict[str, Any]:
    """Category words first; otherwise a coloured highlight over a coloured body suggests metal."""
    if words & METAL_WORDS and not words & {"painted", "paint", "plastic"}:
        return {"metallic": 1.0, "confidence": 0.6, "method": "category"}
    if words & DIELECTRIC_WORDS:
        return {"metallic": 0.0, "confidence": 0.6, "method": "category"}
    m = mask > 0
    if m.sum() >= 64:
        mx = srgb.max(axis=-1)
        sat = (mx - srgb.min(axis=-1)) / np.maximum(mx, 1e-6)
        # Coloured highlights are excluded from `spec`; look at the brightest 3% instead.
        L = rgb_array_to_lab(srgb)[..., 0]
        top = m & (L >= np.percentile(L[m], 97))
        body = m & ~top & ~spec
        if top.sum() >= 4 and body.sum() >= 16:
            s_top, s_body = float(np.median(sat[top])), float(np.median(sat[body]))
            if s_body > 0.25 and s_top > 0.6 * s_body:
                return {"metallic": 0.8, "confidence": 0.4, "method": "coloured_highlight"}
    if prior is not None:
        return {"metallic": round(float(np.clip(prior, 0, 1)), 3), "confidence": 0.3, "method": "prior"}
    return {"metallic": 0.0, "confidence": 0.2, "method": "default_dielectric"}


def measure_component(srgb: np.ndarray, lin: np.ndarray, mask: np.ndarray,
                      words: Sequence[str] = (), roughness_prior: Optional[float] = None,
                      metallic_prior: Optional[float] = None,
                      exclude: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    All 2A estimates for one component mask (white-balanced images in).
    ``exclude`` (decal pixels) is left out of the albedo and the highlight
    search: white print is as bright and unsaturated as a highlight.
    """
    w = _words(*words)
    m = mask > 0
    if exclude is not None:
        base = m & ~(exclude > 0)
        if base.sum() >= 0.4 * m.sum():
            mask = base
    spec = specular_mask(srgb, mask)
    alb = estimate_albedo(srgb, lin, mask, spec)
    rough = estimate_roughness(srgb, mask, spec, w, roughness_prior)
    metal = estimate_metallic(srgb, mask, spec, w, metallic_prior)
    return {
        "albedo": alb,
        "roughness": rough,
        "metallic": metal,
        "specular_fraction": round(float(spec.sum()) / max(1, int((mask > 0).sum())), 4),
        "_specular_mask": spec,
    }
