"""
Benchmark measurements per refactor stage, on one project (the main
benchmark is ``projects/nexus_camera``; see REFACTOR_PLAN.md section 11).

``run_benchmark(project, out_dir)`` writes ``<out_dir>/benchmark.json``,
keeping the sections of other stages already in the file, so each stage
reports before/after numbers on the same subject.

Stage 1 section:
  - per view: matting backend, confidence, object box, foreground fraction,
    whether the sheet-label corner is clear, frame contact
  - per view: IoU against a hand-checked mask in ``reference/masks/<view>.png``
    when one exists (otherwise ``null``: no ground truth yet)
  - primary reference components: how many are localized, raw box overlap,
    unassigned fraction of the object

Stage 2 section (photo only: no AI, no library, project outputs untouched):
  - white balance method and gains
  - per component: source, base kind, colour, confidences, roughness and how
    it was estimated, tile size and seam, decals and their mode
"""

import json
import os
import tempfile
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from harness import __version__


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def _label_corner_clear(mask: np.ndarray) -> bool:
    h, w = mask.shape
    return not mask[: max(1, int(0.12 * h)), : max(1, int(0.18 * w))].any()


def stage1_measurements(project, work_dir: str) -> Dict[str, Any]:
    from harness.analyzers.gemini_analyzer import GeminiVisionAnalyzer
    from harness.segmentation.components import build_component_masks
    from harness.segmentation.grid_sheet import split_grid_sheet
    from harness.segmentation.matting import load_alpha, matte

    views: Dict[str, str] = {}
    sheet = getattr(project, "reference_sheet", None)
    if sheet is not None:
        cells = split_grid_sheet(sheet.path, os.path.join(work_dir, "views"), sheet.views, layout=sheet.layout)
        views = {k: v["path"] for k, v in cells.items()}
    views.setdefault("primary", project.reference_image)

    gt_dir = os.path.join(project.project_dir, "reference", "masks")
    per_view: Dict[str, Any] = {}
    t0 = time.perf_counter()
    for name, path in views.items():
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        res = matte(img)
        m = res.alpha >= 0.5
        gt_path = os.path.join(gt_dir, f"{name}.png")
        gt_iou = None
        if os.path.isfile(gt_path):
            gt = load_alpha(gt_path) >= 0.5
            gt_iou = round(_iou(m, gt), 4) if gt.shape == m.shape else None
        per_view[name] = {
            "backend": res.backend,
            "confidence": res.confidence,
            "bbox_xywh": res.bbox(),
            "foreground_fraction": res.stats.get("foreground_fraction"),
            "label_corner_clear": _label_corner_clear(m),
            "frame_contact_fraction": res.stats.get("frame_contact_fraction"),
            "hand_checked_iou": gt_iou,
        }
    matting_s = time.perf_counter() - t0

    # Components on the primary reference, from whatever analysis the
    # project has (real or fallback), so box quality shows up here too.
    specs = project.specs_dir
    spec = None
    for fname in ("gemini_vision_analysis.json", "gemini_vision_analysis.fallback.json"):
        p = os.path.join(specs, fname)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                spec = json.load(f)
            break
    if spec is None:
        spec = GeminiVisionAnalyzer(api_key="")._generate_fallback_analysis(project.reference_image)
    img = cv2.imread(project.reference_image, cv2.IMREAD_UNCHANGED)
    cdoc = build_component_masks(img[:, :, :3] if img.ndim == 3 else img, matte(img).alpha, spec.get("components", []))
    comps = cdoc["components"]

    confidences = [v["confidence"] for v in per_view.values()]
    return {
        "views": per_view,
        "summary": {
            "view_count": len(per_view),
            "min_confidence": round(min(confidences), 3) if confidences else None,
            "labels_cleared": sum(1 for v in per_view.values() if v["label_corner_clear"]),
            "hand_checked_views": sum(1 for v in per_view.values() if v["hand_checked_iou"] is not None),
            "matting_seconds": round(matting_s, 2),
        },
        "components": {
            "analysis_mode": spec.get("decomposition_mode", "unknown"),
            "count": len(comps),
            "localized": sum(1 for c in comps if c["localized"]),
            "empty_after_refinement": [c["component_id"] for c in comps if c["localized"] and not c.get("area_px")],
            "raw_overlap_fraction_of_object": cdoc["raw_overlap_fraction_of_object"],
            "unassigned_fraction": cdoc["unassigned_fraction"],
            "area_fraction_by_component": {c["component_id"]: c.get("area_fraction_of_object", 0.0) for c in comps},
        },
    }


def stage2_measurements(project, work_dir: str) -> Dict[str, Any]:
    """
    Materials on the primary reference, in ``work_dir`` (project outputs are
    not touched). No AI and no library, so the numbers are reproducible:
    they describe what the photo alone gives.
    """
    import types
    from harness.analyzers.gemini_analyzer import GeminiVisionAnalyzer
    from harness.materials.builder import build_materials
    from harness.segmentation import build_component_masks, matte

    specs = os.path.join(work_dir, "stage2", "specs")
    os.makedirs(specs, exist_ok=True)
    img = cv2.imread(project.reference_image, cv2.IMREAD_UNCHANGED)
    rgb = img[:, :, :3] if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    res = matte(img)
    cv2.imwrite(os.path.join(specs, "reference_rgba.png"), res.rgba(rgb))
    spec = None
    for fname in ("gemini_vision_analysis.json", "gemini_vision_analysis.fallback.json"):
        p = os.path.join(project.specs_dir, fname)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                spec = json.load(f)
            break
    if spec is None:
        spec = GeminiVisionAnalyzer(api_key="")._generate_fallback_analysis(project.reference_image)
    with open(os.path.join(specs, "gemini_vision_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f)
    cdoc = build_component_masks(rgb, res.alpha, spec.get("components", []), output_dir=specs)
    geom = {"overall_dimensions": {"bbox_pixels": list(res.bbox() or [0, 0, rgb.shape[1], rgb.shape[0]])},
            "components": {c["component_id"]: {"mask": c.get("mask"), "category": c.get("category")}
                           for c in cdoc["components"]}}
    with open(os.path.join(specs, "geometry_design_doc.json"), "w", encoding="utf-8") as f:
        json.dump(geom, f)
    outputs = os.path.dirname(specs)
    proj = types.SimpleNamespace(
        name=project.name, object_type=project.object_type, reference_image=project.reference_image,
        specs_dir=specs, outputs_dir=outputs, textures_dir=os.path.join(outputs, "textures"),
        materials=dict(getattr(project, "materials", {}) or {}))
    t0 = time.perf_counter()
    man = build_materials(proj, settings={"texture_backend": "inhouse", "library": False})
    secs = time.perf_counter() - t0
    comps = {}
    for cid, c in man["components"].items():
        base = c.get("base", {})
        comps[cid] = {
            "source": c["source"], "base": base.get("kind"), "hex": c.get("hex"),
            "albedo_confidence": c.get("confidence", {}).get("albedo"),
            "roughness": c.get("roughness"),
            "roughness_method": (c.get("estimates") or {}).get("roughness", {}).get("method"),
            "metallic": c.get("metallic"), "texture_strength": base.get("texture_strength"),
            "tile_px": base.get("tile_size_px"), "tile_seam": base.get("seam"),
            "decals": [{"bbox_xywh": d["bbox_xywh"], "mode": d["mode"]} for d in c.get("decals", [])],
            "glass_like": bool(c.get("glass_like")),
        }
    return {
        "photometry": man["photometry"],
        "components": comps,
        "summary": {
            "count": len(comps),
            "tiles": sum(1 for c in comps.values() if c["base"] == "tile"),
            "decals": sum(len(c["decals"]) for c in comps.values()),
            "measured": sum(1 for c in comps.values() if (c["albedo_confidence"] or 0) > 0.1),
            "seconds": round(secs, 2),
        },
    }


def run_benchmark(project, out_dir: Optional[str] = None, stages=("stage1", "stage2")) -> Dict[str, Any]:
    out_dir = out_dir or project.reports_dir
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "benchmark.json")
    report: Dict[str, Any] = {}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            report = json.load(f)
    report.update({"project": project.name, "harness_version": __version__})
    with tempfile.TemporaryDirectory() as work:
        if "stage1" in stages:
            report["stage1"] = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                **stage1_measurements(project, work)}
        if "stage2" in stages:
            report["stage2"] = {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                **stage2_measurements(project, work)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["_path"] = path
    return report
