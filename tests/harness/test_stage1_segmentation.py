"""
Stage 1 acceptance: matting, grid sheets, shared profile, component masks.

Targets from REFACTOR_PLAN.md: mask IoU >= 0.97 against ground truth on plain
and textured backdrops, radial profile MAE <= 1 px, component masks overlap
<= 2 %.
"""

import json
import os

import cv2
import numpy as np
import pytest

from harness.geometry.profile import compare_profiles, radial_profile, row_edges
from harness.segmentation.components import build_component_masks, component_box_px
from harness.segmentation.grid_sheet import detect_cells, split_grid_sheet
from harness.segmentation.matting import load_alpha, matte, matte_file
from tests.harness.synthetic import grid_sheet, iou, product_scene, radial_profile_silhouette


# ---------------------------------------------------------------- matting

@pytest.mark.parametrize("background", ["plain", "gradient", "textured"])
def test_matte_iou_on_product_scene(background):
    img, alpha, parts, _, regions = product_scene(background=background)
    res = matte(img, backend="classical")
    got = res.alpha >= 0.5
    assert iou(got, alpha >= 0.5) >= 0.97
    x0, y0, x1, y1 = regions["label"]
    assert not got[y0:y1, x0:x1].any(), "sheet label kept as foreground"
    sx0, sy0, sx1, sy1 = regions["shadow_only"]
    assert got[sy0:sy1, sx0:sx1].mean() < 0.05, "contact shadow kept as foreground"
    assert got[parts["prism"]].mean() > 0.95, "neutral grey part lost (treated as shadow)"
    assert got[parts["lugs"]].mean() > 0.8, "thin strap lugs lost"
    assert res.confidence >= 0.8


def test_matte_is_soft_only_at_edges():
    img, *_ = product_scene()
    a = matte(img, backend="classical").alpha
    soft = (a > 0.02) & (a < 0.98)
    assert 0 < soft.mean() < 0.05


@pytest.mark.skipif(os.environ.get("HARNESS_TEST_REMBG") != "1",
                    reason="opt-in: set HARNESS_TEST_REMBG=1 with rembg installed (downloads ~180 MB once)")
def test_rembg_backend_on_product_scene(monkeypatch):
    img, alpha, *_ = product_scene(background="gradient")
    res = matte(img, backend="rembg")
    assert res.backend == "rembg"
    assert iou(res.alpha >= 0.5, alpha >= 0.5) >= 0.97


def test_existing_alpha_is_used_first(monkeypatch):
    monkeypatch.delenv("HARNESS_MATTING_BACKEND")
    img, alpha, *_ = product_scene(label=False)
    bgra = np.dstack([img, (alpha * 255).astype(np.uint8)])
    res = matte(bgra)
    assert res.backend == "alpha"
    assert res.confidence >= 0.95
    assert iou(res.alpha >= 0.5, alpha >= 0.5) > 0.999


def test_opaque_alpha_channel_is_ignored():
    img, alpha, *_ = product_scene()
    bgra = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    from harness.segmentation.matting import _existing_alpha
    assert _existing_alpha(bgra) is None
    with pytest.raises(RuntimeError, match="alpha: image has no usable alpha channel"):
        matte(bgra, backend="alpha")


def test_rembg_absence_is_recorded(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_rembg(name, *a, **k):
        if name == "rembg":
            raise ImportError("no rembg")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_rembg)
    monkeypatch.delenv("HARNESS_MATTING_BACKEND")
    img, *_ = product_scene()
    res = matte(img)
    assert res.backend == "classical"
    assert any(n.startswith("rembg:") for n in res.notes)


def test_forced_unavailable_backend_raises(monkeypatch):
    img, *_ = product_scene()
    with pytest.raises(RuntimeError):
        matte(img, backend="alpha")  # no alpha channel and no other backend allowed


def test_unknown_backend_rejected():
    img, *_ = product_scene()
    with pytest.raises(ValueError):
        matte(img, backend="magic")


def test_low_contrast_object_gets_low_confidence():
    h, w = 200, 300
    img = np.full((h, w, 3), 170, np.uint8)
    cv2.rectangle(img, (100, 50), (200, 150), (174, 174, 174), -1)  # barely visible
    res = matte(img, backend="classical")
    assert res.confidence < 0.6


def test_matte_file_writes_outputs(tmp_path):
    img, alpha, *_ = product_scene()
    src = str(tmp_path / "in.png")
    cv2.imwrite(src, img)
    res = matte_file(src, rgba_path=str(tmp_path / "o_rgba.png"), mask_path=str(tmp_path / "o_mask.png"))
    rgba = cv2.imread(str(tmp_path / "o_rgba.png"), cv2.IMREAD_UNCHANGED)
    assert rgba.shape == (*img.shape[:2], 4)
    assert np.allclose(load_alpha(str(tmp_path / "o_rgba.png")), res.alpha, atol=1 / 255 + 1e-6)
    assert iou(load_alpha(str(tmp_path / "o_mask.png")) >= 0.5, alpha >= 0.5) >= 0.97


# ---------------------------------------------------------------- grid sheets

def test_grid_sheet_cells_detected_inside_lines():
    sheet, boxes = grid_sheet()
    cells = detect_cells(sheet)
    assert len(cells) == 6
    for (x0, y0, x1, y1), (bx0, by0, bx1, by1) in zip(cells, boxes):
        assert bx0 <= x0 <= bx0 + 3 and by0 <= y0 <= by0 + 3
        assert bx1 - 3 <= x1 <= bx1 and by1 - 3 <= y1 <= by1
        cell = sheet[y0:y1, x0:x1]
        assert (cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)[[0, -1], :] > 60).all(), "grid line left in the cell"


def test_split_grid_sheet_writes_named_views(tmp_path):
    sheet, _ = grid_sheet()
    path = str(tmp_path / "sheet.png")
    cv2.imwrite(path, sheet)
    out = split_grid_sheet(path, str(tmp_path / "views"), ["hero", "front", "left", "", "top", "bottom"])
    assert sorted(out) == ["bottom", "front", "hero", "left", "top"]
    assert out["front"]["cell_index"] == 1
    for v in out.values():
        assert os.path.isfile(v["path"])
        res = matte(v["path"])
        assert res.bbox() is not None and res.confidence > 0.8


def test_grid_sheet_count_mismatch_is_explicit(tmp_path):
    sheet, _ = grid_sheet()
    path = str(tmp_path / "sheet.png")
    cv2.imwrite(path, sheet)
    with pytest.raises(ValueError, match="layout"):
        split_grid_sheet(path, str(tmp_path / "v"), ["a", "b", "c"])


def test_grid_sheet_explicit_layout_without_lines():
    img = np.full((100, 300, 3), 180, np.uint8)
    cells = detect_cells(img, layout=(1, 3))
    assert cells == [(0, 0, 100, 100), (100, 0, 200, 100), (200, 0, 300, 100)]


# ---------------------------------------------------------------- profile

def test_binary_edges_follow_pixel_boundaries():
    row = np.zeros(30, np.float32)
    row[10:20] = 1.0
    left, right = row_edges(row)
    assert (left, right) == (9.5, 19.5)
    assert right - left == 10


def test_soft_edges_are_sub_pixel():
    row = np.zeros(30, np.float32)
    row[10:20] = 1.0
    row[9] = 0.25          # true edge 0.25 px left of the pixel boundary
    left, _ = row_edges(row)
    assert left == pytest.approx(9.5 - 0.25 / 0.75 * 0.75, abs=0.3)


def test_radial_profile_mae_within_one_pixel():
    """Anti-aliased bottle silhouette: matte -> profile vs analytic widths."""
    from tests.harness.synthetic import SS
    hi_mask, radii = radial_profile_silhouette(width=400 * SS, height=600 * SS, top=60 * SS, bottom=540 * SS)
    alpha = hi_mask.reshape(600, SS, 400, SS).mean(axis=(1, 3))
    img = np.full((600, 400, 3), 230, np.uint8)
    img = (img * (1 - alpha[..., None]) + np.array([150, 90, 40]) * alpha[..., None]).astype(np.uint8)
    res = matte(img, backend="classical")
    levels = radial_profile(res.alpha, num_levels=100)
    assert len(levels) == 100
    z_hi = np.linspace(0, 1, radii.size)[::-1]  # radii are listed top row first
    errors = []
    for lv in levels:
        y = lv["pixel_y"]
        rows_hi = slice(y * SS, (y + 1) * SS)
        true_width = hi_mask[rows_hi].sum(axis=1).mean() / SS
        errors.append(abs(lv["width_px"] - true_width))
    assert float(np.mean(errors)) <= 1.0
    assert levels[0]["rel_z"] == 0.0 and levels[-1]["rel_z"] == 1.0
    assert max(lv["radius_ratio"] for lv in levels) == pytest.approx(1.0, abs=0.01)


def test_compare_profiles_flags_resampling():
    same = compare_profiles([1, 0.5, 0.2], [1, 0.5, 0.2])
    assert same["mae"] == 0.0 and not same["resampled"]
    diff = compare_profiles([1.0] * 100, [1.0] * 101)
    assert diff["resampled"] and diff["levels"] == 100


# ---------------------------------------------------------------- components

def _components(boxes, without_box=()):
    comps = [{"component_id": k, "box_2d": v} for k, v in boxes.items()]
    comps += [{"component_id": k} for k in without_box]
    return comps


def test_component_masks_are_exclusive_and_accurate(tmp_path):
    img, alpha, parts, boxes, _ = product_scene(label=False)
    comps = _components({k: boxes[k] for k in ("body", "prism", "grip", "lens")}, without_box=["strap"])
    doc = build_component_masks(img, alpha, comps, output_dir=str(tmp_path))
    masks = doc["_masks"]

    stack = np.stack([m for m in masks.values()])
    assert (stack.sum(axis=0) <= 1).all(), "masks overlap"
    assert doc["raw_overlap_fraction_of_object"] > 0  # the boxes do overlap
    # Parts in front win over the body that contains them.
    assert iou(masks["lens"], parts["lens"]) >= 0.9
    assert iou(masks["prism"], parts["prism"]) >= 0.9
    grip_visible = parts["grip"] & ~parts["lens"]
    assert iou(masks["grip"], grip_visible) >= 0.9
    body_visible = parts["body"] & ~parts["lens"] & ~parts["grip"]
    assert iou(masks["body"], body_visible) >= 0.85

    by_id = {e["component_id"]: e for e in doc["components"]}
    assert by_id["strap"]["localized"] is False and by_id["strap"]["mask"] is None
    saved = json.load(open(tmp_path / "component_masks.json", encoding="utf-8"))
    assert saved["components"][0]["mask"].startswith("masks/")
    assert (tmp_path / "masks" / "lens.png").is_file()
    assert (tmp_path / "component_masks_overlay.png").is_file()
    assert doc["unassigned_fraction"] < 0.05


def test_component_box_formats():
    assert component_box_px({"box_2d": [100, 200, 500, 600]}, 1000, 500) == (200, 50, 600, 250)
    assert component_box_px({"bounding_box": [0.1, 0.2, 0.5, 0.6]}, 1000, 500) == (200, 50, 600, 250)
    assert component_box_px({"pixel_bbox": [10, 20, 30, 40]}, 1000, 500) == (10, 20, 40, 60)
    assert component_box_px({"box_2d": [500, 500, 500, 500]}, 1000, 500) is None
    assert component_box_px({}, 100, 100) is None


# ---------------------------------------------------------------- geometry analyzer

def test_geometry_doc_v5_from_masks(tmp_path):
    from harness.analyzers.geometry_analyzer import GeometryAnalyzer

    img, alpha, parts, boxes, _ = product_scene()
    img_path = str(tmp_path / "ref.png")
    cv2.imwrite(img_path, img)
    spec = {"decomposition_mode": "gemini_api",
            "components": _components({"body": boxes["body"], "lens": boxes["lens"]}, without_box=["strap"])}
    spec_path = str(tmp_path / "gemini_vision_analysis.json")
    json.dump(spec, open(spec_path, "w"))
    doc = GeometryAnalyzer(img_path).analyze(str(tmp_path / "geom.json"), str(tmp_path / "vis.png"),
                                             gemini_spec_path=spec_path, masks_output_dir=str(tmp_path))
    assert doc["schema_version"] == 5
    assert doc["segmentation"]["backend"] == "classical"
    x, y, w, h = doc["overall_dimensions"]["bbox_pixels"]
    ys, xs = np.nonzero(alpha >= 0.5)
    assert abs(x - xs.min()) <= 1 and abs(w - (xs.max() - xs.min() + 1)) <= 2
    assert abs(y - ys.min()) <= 1 and abs(h - (ys.max() - ys.min() + 1)) <= 2
    lens = doc["components"]["lens"]
    assert lens["localized"] and lens["matched_category"] == "optics"
    lx, ly, lw, lh = lens["pixel_bbox"]
    assert abs(lw - 110) <= 3 and abs(lh - 110) <= 3
    assert doc["components"]["strap"]["localized"] is False
