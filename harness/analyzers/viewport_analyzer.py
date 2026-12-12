"""
Viewport Analyzer (Stage 4)
===========================
Measures the captured orbit views from their alpha (transparent film):

* framing per view: clipped (subject touches the frame edge) and fill (the
  subject's extent over the frame in its limiting dimension, ``max(w/W, h/H)``;
  should lie in [0.35, 0.85]);
* bilateral symmetry (4.8): IoU of a view's silhouette with its mirror image
  about the vertical line through the projected subject centre (front and
  top views), a property of the model;
* capture sanity: IoU of opposite orthographic views after a left-right flip
  (front/back, left/right). Any object gives about 100%; less means a camera
  or framing bug, reported as a defect, never as model quality.

``overall_health_score`` is the share of analysed views that pass the
framing checks (a measured number, no weights). Metrics that can't be
computed are left out.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from harness.capture.views import OPPOSITE_PAIRS

FILL_MIN, FILL_MAX = 0.35, 0.85
OPPOSITE_MIN_IOU = 97.0
SYMMETRY_VIEWS = ("front", "top")


def _iou(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return None
    return float(np.logical_and(a, b).sum() / union * 100.0)


def mirror_about(mask: np.ndarray, cx: float) -> np.ndarray:
    """Mask mirrored about the vertical line x = cx (pixel centres at i + 0.5); outside pixels drop out."""
    h, w = mask.shape
    src = np.round(2.0 * cx - (np.arange(w) + 0.5) - 0.5).astype(int)
    out = np.zeros_like(mask)
    ok = (src >= 0) & (src < w)
    out[:, ok] = mask[:, src[ok]]
    return out


class ViewportAnalyzer:
    """Framing checks, bilateral symmetry and capture sanity for the orbit views."""

    def __init__(self, alpha_threshold: int = 128):
        self.alpha_threshold = alpha_threshold

    def mask_of(self, path: str) -> np.ndarray:
        img = Image.open(path)
        if img.mode != "RGBA":
            raise ValueError(f"{os.path.basename(path)} has no alpha channel (film_transparent off?)")
        return np.asarray(img)[:, :, 3] >= self.alpha_threshold

    def view_metrics(self, mask: np.ndarray) -> Dict[str, Any]:
        h, w = mask.shape
        fg = int(mask.sum())
        m: Dict[str, Any] = {"status": "success", "image_size": [w, h], "foreground_pixels": fg,
                             "coverage_percentage": round(fg / float(w * h) * 100.0, 2)}
        if fg == 0:
            m.update({"status": "empty", "is_clipped": False, "fill": 0.0})
            return m
        ys, xs = np.where(mask)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        fill = max(bw / float(w), bh / float(h))
        clipped = bool(x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1)
        m.update({
            "bbox": [x0, y0, bw, bh], "aspect_ratio": round(bh / float(bw), 3),
            "fill": round(fill, 3), "is_clipped": clipped,
            "framing_ok": bool(not clipped and FILL_MIN <= fill <= FILL_MAX),
        })
        return m

    def analyze_all(self, viewport_manifest: Dict[str, Any],
                    output_report_path: Optional[str] = None) -> Dict[str, Any]:
        per_view: Dict[str, Any] = {}
        masks: Dict[str, np.ndarray] = {}
        entries = {v.get("name"): v for v in viewport_manifest.get("viewports", [])}
        for name, vp in entries.items():
            path = vp.get("path") or vp.get("file_path")
            if not path or not os.path.isfile(path):
                per_view[name] = {"status": "missing"}
                continue
            try:
                mask = self.mask_of(path)
            except Exception as e:
                per_view[name] = {"status": "error", "message": str(e)}
                continue
            m = self.view_metrics(mask)
            m.update({k: vp.get(k) for k in ("azimuth", "elevation", "ortho")})
            if vp.get("image_box"):
                # Predicted (from geometry) vs measured fill: a check on the framing maths.
                bx0, by0, bx1, by1 = vp["image_box"]
                m["predicted_fill"] = round(max(bx1 - bx0, by1 - by0), 3)
            per_view[name] = m
            masks[name] = mask

        cross: Dict[str, Any] = {}
        for name in SYMMETRY_VIEWS:
            vp = entries.get(name) or {}
            if name in masks and vp.get("center_px"):
                iou = _iou(masks[name], mirror_about(masks[name], float(vp["center_px"][0])))
                if iou is not None:
                    cross[f"bilateral_symmetry_iou_{name}"] = round(iou, 2)
        for a, b in OPPOSITE_PAIRS:
            if a in masks and b in masks and masks[a].shape == masks[b].shape:
                iou = _iou(masks[a], np.fliplr(masks[b]))
                if iou is not None:
                    cross[f"opposite_view_iou_{a}_{b}"] = round(iou, 2)

        defects = self._defects(per_view, cross)
        analysed = [m for m in per_view.values() if m.get("status") == "success"]
        health = (100.0 * sum(1 for m in analysed if m.get("framing_ok")) / len(analysed)) if analysed else None
        fills = [m["fill"] for m in analysed]
        report = {
            "total_viewports": len(entries),
            "analyzed_viewports": len(analysed),
            "overall_health_score": round(health, 1) if health is not None else None,
            "framing": {
                "clipped_views": [n for n, m in per_view.items() if m.get("is_clipped")],
                "fill_min": round(min(fills), 3) if fills else None,
                "fill_max": round(max(fills), 3) if fills else None,
                "fill_limits": [FILL_MIN, FILL_MAX],
            },
            "defect_warnings": defects,
            "cross_viewport_metrics": cross,
            "per_viewport_metrics": per_view,
        }
        if output_report_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_report_path)), exist_ok=True)
            with open(output_report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"[ViewportAnalyzer] Report saved to: {output_report_path}")
        return report

    def _defects(self, per_view: Dict[str, Any], cross: Dict[str, Any]) -> List[Dict[str, Any]]:
        out = []
        for name, m in per_view.items():
            st = m.get("status")
            if st in ("missing", "error", "empty"):
                out.append({"severity": "HIGH", "viewport": name, "issue": f"view {st}" +
                            (f": {m.get('message')}" if m.get("message") else ""),
                            "recommendation": "check the capture job output and the subject tags"})
                continue
            if m.get("is_clipped"):
                out.append({"severity": "HIGH", "viewport": name, "issue": "subject clipped at the frame edge",
                            "recommendation": "framing bug: report it with viewport_manifest.json"})
            elif not (FILL_MIN <= m.get("fill", 0.0) <= FILL_MAX):
                out.append({"severity": "MEDIUM", "viewport": name,
                            "issue": f"subject fills {m.get('fill', 0.0):.0%} of the frame "
                                     f"(expected {FILL_MIN:.0%}-{FILL_MAX:.0%})",
                            "recommendation": "check viewport_capture.padding_factor"})
        for key, iou in cross.items():
            if key.startswith("opposite_view_iou_") and iou < OPPOSITE_MIN_IOU:
                pair = key[len("opposite_view_iou_"):]
                out.append({"severity": "HIGH", "viewport": pair,
                            "issue": f"opposite ortho views disagree (IoU {iou:.1f}% < {OPPOSITE_MIN_IOU:.0f}%)",
                            "recommendation": "capture sanity check failed: camera placement bug, not a model issue"})
        return out
