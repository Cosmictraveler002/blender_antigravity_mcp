"""
Component masks: per-component pixel masks from coarse boxes.

Input boxes come from the vision analysis. The canonical format is Gemini's
``box_2d``: ``[ymin, xmin, ymax, xmax]`` normalised to 0..1000. Older specs
use ``bounding_box`` in the same format, or ``pixel_bbox`` as pixel
``[x, y, w, h]``; ``component_box_px`` reads all three.

Each box is refined into a mask: object pixels in the box are seeded by
colour (like the box core, or like the object just outside the box), then
GrabCut refines the seeds using edges, and the result is clipped to the box
and the object alpha.

Boxes overlap (a lens sits inside the body's box), so masks are made
exclusive: a pixel claimed by several components goes to the one with the
smallest box, which on product shots is the part in front. Object pixels no
component claims are reported as ``unassigned_fraction`` and written to
``masks/_unassigned.png``; they are not silently given to anyone.

A component with no box gets no mask (``localized: false``). There are no
fallback bands.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive), pixels


def component_box_px(comp: Dict[str, Any], width: int, height: int) -> Optional[Box]:
    """Pixel box of a component spec, or None if it has none."""
    raw = comp.get("box_2d") or comp.get("bounding_box")
    if raw is not None and len(raw) == 4:
        ymin, xmin, ymax, xmax = [float(v) for v in raw]
        scale = 1.0 if max(ymin, xmin, ymax, xmax) <= 1.0 else 1000.0
        x0, x1 = xmin / scale * width, xmax / scale * width
        y0, y1 = ymin / scale * height, ymax / scale * height
    elif comp.get("pixel_bbox") is not None and len(comp["pixel_bbox"]) == 4:
        x, y, w, h = [float(v) for v in comp["pixel_bbox"]]
        x0, y0, x1, y1 = x, y, x + w, y + h
    else:
        return None
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    box = (int(np.floor(max(0, x0))), int(np.floor(max(0, y0))),
           int(np.ceil(min(width, x1))), int(np.ceil(min(height, y1))))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return None
    return box


def _safe_id(cid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", cid).strip("_") or "component"


def _kmeans_centres(samples: np.ndarray, k: int) -> np.ndarray:
    samples = samples.astype(np.float32)
    if len(samples) <= k:
        return samples
    if len(samples) > 4000:
        samples = samples[np.random.default_rng(0).choice(len(samples), 4000, replace=False)]
    k = min(k, len(np.unique(samples.round(0), axis=0)))
    if k <= 1:
        return samples.mean(axis=0, keepdims=True)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(0)
    _, _, centres = cv2.kmeans(samples, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    return centres


def refine_box(image_bgr: np.ndarray, object_mask: np.ndarray, box: Box, iterations: int = 4,
               nested: Optional[List[Box]] = None) -> np.ndarray:
    """
    Boolean mask of the component inside ``box``.

    1. Colour seeds: each object pixel in the box is compared (Lab) with the
       box core (its central half, which is mostly the component) and with
       the object just outside the box (which is mostly *other* parts).
    2. GrabCut refines from those seeds, using edges as well as colour.

    ``nested``: boxes of smaller components inside this one (a lens inside
    the body's box). They are left out of the core, so a container learns
    its own colours rather than those of the parts in front of it.
    """
    h, w = object_mask.shape
    x0, y0, x1, y1 = box
    box_obj = np.zeros((h, w), dtype=bool)
    box_obj[y0:y1, x0:x1] = object_mask[y0:y1, x0:x1]
    if box_obj.sum() < 30:
        return box_obj

    # Work in a crop around the box with a margin of context.
    m = max(8, int(0.15 * max(x1 - x0, y1 - y0)))
    cx0, cy0, cx1, cy1 = max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)
    crop = image_bgr[cy0:cy1, cx0:cx1, :3]
    # A little fixed dither keeps GrabCut's colour models from degenerating
    # on flat-coloured regions (renders, graphics, synthetic tests).
    noise = np.random.default_rng(0).normal(0.0, 1.5, crop.shape)
    crop = np.clip(crop.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    obj = object_mask[cy0:cy1, cx0:cx1]

    inside = np.zeros(obj.shape, dtype=bool)
    bx0, by0, bx1, by1 = x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0
    inside[by0:by1, bx0:bx1] = True
    core = np.zeros(obj.shape, dtype=bool)
    qw, qh = (bx1 - bx0) // 4, (by1 - by0) // 4
    core[by0 + qh:by1 - qh, bx0 + qw:bx1 - qw] = True
    core &= obj
    if nested:
        hole = np.zeros(obj.shape, dtype=bool)
        for nx0, ny0, nx1, ny1 in nested:
            hole[max(0, ny0 - cy0):max(0, ny1 - cy0), max(0, nx0 - cx0):max(0, nx1 - cx0)] = True
        core &= ~hole
        if core.sum() < 20:
            core = inside & obj & ~hole
    ring = obj & ~inside

    gc = np.full(obj.shape, cv2.GC_BGD, dtype=np.uint8)
    gc[ring] = cv2.GC_PR_BGD   # other parts of the object: likely not this component
    cand = inside & obj
    if ring.sum() >= 20 and core.sum() >= 20:
        c_in = _kmeans_centres(lab[core], 3)
        c_out = _kmeans_centres(lab[ring], 3)
        px = lab[cand]
        d_in = np.min(np.linalg.norm(px[:, None, :] - c_in[None], axis=2), axis=1)
        d_out = np.min(np.linalg.norm(px[:, None, :] - c_out[None], axis=2), axis=1)
        looks_in = np.zeros(obj.shape, dtype=bool)
        looks_in[cand] = d_in <= d_out
        gc[cand] = np.where(looks_in[cand], cv2.GC_PR_FGD, cv2.GC_PR_BGD)
        sure = cv2.erode((looks_in & core).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        gc[sure] = cv2.GC_FGD
    else:
        gc[cand] = cv2.GC_PR_FGD
    if not np.any((gc == cv2.GC_PR_FGD) | (gc == cv2.GC_FGD)):
        return box_obj

    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(crop, gc, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return box_obj
    sub = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)) & obj & inside
    sub = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    out = np.zeros((h, w), dtype=bool)
    out[cy0:cy1, cx0:cx1] = sub
    # Refinement can collapse on low-contrast parts; keep the box region then.
    if out.sum() < 0.15 * box_obj.sum():
        return box_obj
    return out


def build_component_masks(
    image_bgr: np.ndarray,
    object_alpha: np.ndarray,
    components: List[Dict[str, Any]],
    output_dir: Optional[str] = None,
    refine: bool = True,
) -> Dict[str, Any]:
    """
    Make exclusive per-component masks. Writes ``<output_dir>/masks/*.png``,
    ``component_masks.json`` and ``component_masks_overlay.png`` when
    ``output_dir`` is given. Returns the JSON document; the boolean masks are
    under the private key ``_masks`` (not written to JSON).
    """
    h, w = object_alpha.shape[:2]
    obj = object_alpha >= 0.5
    obj_area = int(obj.sum())

    entries: List[Dict[str, Any]] = []
    raw: Dict[str, np.ndarray] = {}
    all_boxes = [b for b in (component_box_px(c, w, h) for c in components) if b is not None]
    for comp in components:
        cid = str(comp.get("component_id") or f"component_{len(entries)}")
        box = component_box_px(comp, w, h)
        entry: Dict[str, Any] = {"component_id": cid, "localized": box is not None,
                                 "box_xyxy": list(box) if box else None}
        if box is not None:
            nested = [b for b in all_boxes if b != box and _area(b) < _area(box) and _overlap(b, box) >= 0.8 * _area(b)]
            mask = refine_box(image_bgr, obj, box, nested=nested) if refine else (obj & _box_mask(box, h, w))
            raw[cid] = mask
            entry["box_area_px"] = (box[2] - box[0]) * (box[3] - box[1])
        entries.append(entry)

    # Exclusive assignment: smallest box wins.
    owner = np.full((h, w), -1, dtype=np.int32)
    order = sorted([i for i, e in enumerate(entries) if e["component_id"] in raw],
                   key=lambda i: entries[i]["box_area_px"], reverse=True)
    for i in order:  # largest first, smaller ones overwrite
        owner[raw[entries[i]["component_id"]]] = i

    claimed = np.zeros((h, w), dtype=np.int32)
    for m in raw.values():
        claimed += m.astype(np.int32)
    overlap_px = int(np.sum(claimed > 1))

    masks: Dict[str, np.ndarray] = {}
    for i, e in enumerate(entries):
        cid = e["component_id"]
        if cid not in raw:
            e.update({"mask": None, "area_px": 0, "area_fraction_of_object": 0.0})
            continue
        m = owner == i
        masks[cid] = m
        ys, xs = np.nonzero(m)
        e["area_px"] = int(m.sum())
        e["area_fraction_of_object"] = round(e["area_px"] / float(max(1, obj_area)), 4)
        e["raw_area_px"] = int(raw[cid].sum())
        e["mask_bbox_xywh"] = ([int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
                               if ys.size else None)
        e["centroid_xy"] = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)] if ys.size else None

    unassigned = obj & (owner < 0)
    doc: Dict[str, Any] = {
        "schema_version": 1,
        "image_size": [w, h],
        "box_format": "box_2d = [ymin, xmin, ymax, xmax] in 0..1000",
        "assignment": "exclusive; overlapping claims go to the smallest box",
        "refinement": "grabcut_seeded_by_box" if refine else "box_clip",
        "object_area_px": obj_area,
        "raw_overlap_fraction_of_object": round(overlap_px / float(max(1, obj_area)), 4),
        "unassigned_fraction": round(float(unassigned.sum()) / float(max(1, obj_area)), 4),
        "components": entries,
    }

    if output_dir:
        mask_dir = os.path.join(output_dir, "masks")
        os.makedirs(mask_dir, exist_ok=True)
        for e in entries:
            cid = e["component_id"]
            if cid in masks:
                path = os.path.join(mask_dir, f"{_safe_id(cid)}.png")
                cv2.imwrite(path, masks[cid].astype(np.uint8) * 255)
                e["mask"] = os.path.relpath(path, output_dir).replace("\\", "/")
        cv2.imwrite(os.path.join(mask_dir, "_unassigned.png"), unassigned.astype(np.uint8) * 255)
        with open(os.path.join(output_dir, "component_masks.json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        cv2.imwrite(os.path.join(output_dir, "component_masks_overlay.png"),
                    overlay(image_bgr, masks, unassigned))

    doc["_masks"] = masks
    doc["_unassigned"] = unassigned
    return doc


def _area(b: Box) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _overlap(a: Box, b: Box) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _box_mask(box: Box, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


_PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
            (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
            (0, 128, 128), (220, 190, 255), (170, 110, 40), (128, 0, 0), (170, 255, 195)]


def overlay(image_bgr: np.ndarray, masks: Dict[str, np.ndarray], unassigned: Optional[np.ndarray] = None) -> np.ndarray:
    """Colour-coded overlay with a legend, for visual checks."""
    base = image_bgr[:, :, :3].astype(np.float32).copy()
    out = base.copy()
    for k, (cid, m) in enumerate(masks.items()):
        r, g, b = _PALETTE[k % len(_PALETTE)]
        out[m] = 0.45 * base[m] + 0.55 * np.array([b, g, r], dtype=np.float32)
    if unassigned is not None and unassigned.any():
        out[unassigned] = 0.4 * base[unassigned] + 0.6 * np.array([128, 128, 128], dtype=np.float32)
    out = out.astype(np.uint8)
    scale = max(1, int(round(600 / max(out.shape[:2]))))
    if scale > 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    y = 16
    for k, cid in enumerate(masks):
        r, g, b = _PALETTE[k % len(_PALETTE)]
        cv2.rectangle(out, (6, y - 10), (18, y + 2), (b, g, r), -1)
        cv2.putText(out, cid, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        y += 16
    return out
