"""
Reviewed defects scheduled for later refactor stages.

Each test asserts the *correct* behaviour and is a strict xfail: it fails today
and starts "passing unexpectedly" (which errors) once the stage fixes it, so the
marker must be removed together with the fix.
"""

import json
import os

import numpy as np
import pytest
from PIL import Image

from tests.harness.synthetic import compose_rgba, radial_profile_silhouette

pytestmark = pytest.mark.known_defect


@pytest.mark.xfail(strict=True, reason="Stage 5: comparator samples 101 levels, analyzer writes 100, so the profile comparison never runs")
def test_radial_profile_lengths_match(tmp_path):
    from harness.analyzers.geometry_analyzer import GeometryAnalyzer
    from harness.comparators.render_geometry_comparator import RenderGeometryComparator

    mask, _ = radial_profile_silhouette()
    img_path = str(tmp_path / "ref.png")
    Image.fromarray(compose_rgba(mask)).save(img_path)
    geom_json = str(tmp_path / "geom.json")
    GeometryAnalyzer(img_path).analyze(output_json_path=geom_json, output_vis_path=str(tmp_path / "vis.png"))

    comparator = RenderGeometryComparator(img_path, geom_json, str(tmp_path / "missing_color.json"))
    rendered = comparator.analyze_rendered_scene()
    with open(geom_json, encoding="utf-8") as f:
        target = json.load(f)["radial_profile_mesh"]
    assert len(rendered["radial_profile_mesh"]) == len(target)


@pytest.mark.xfail(strict=True, reason="Stage 2: base_color_rgba holds display sRGB but is written to linear shader sockets")
def test_bsdf_base_color_is_linear(tmp_path):
    from harness.analyzers.color_texture_analyzer import ColorTextureAnalyzer
    from harness.analyzers.geometry_analyzer import GeometryAnalyzer
    from harness.utils.color_math import srgb_to_linear

    mask, _ = radial_profile_silhouette()
    img_path = str(tmp_path / "ref.png")
    img = compose_rgba(mask, fg_rgb=(128, 128, 128)).astype(np.int16)
    img += np.random.default_rng(0).integers(-3, 4, img.shape, dtype=np.int16)  # enough colours for k-means
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(img_path)
    geom_json = str(tmp_path / "geom.json")
    GeometryAnalyzer(img_path).analyze(output_json_path=geom_json, output_vis_path=str(tmp_path / "vis.png"))
    doc = ColorTextureAnalyzer(img_path, geometry_doc_path=geom_json).analyze(
        output_json_path=str(tmp_path / "c.json"), output_vis_path=str(tmp_path / "c.png"))
    mat = next(iter(doc["component_materials"].values()))
    rgba = mat["principled_bsdf"]["base_color_rgba"]
    expected = srgb_to_linear(tuple(mat["dominant_color"]["srgb_display"]))
    assert rgba[:3] == pytest.approx(list(expected), abs=0.01)


@pytest.mark.xfail(strict=True, reason="Stage 2: palette k-means indexes past bincount when the image has fewer distinct colours than k")
def test_palette_handles_flat_colour_image(tmp_path):
    from harness.analyzers.color_texture_analyzer import ColorTextureAnalyzer

    mask, _ = radial_profile_silhouette()
    img_path = str(tmp_path / "flat.png")
    Image.fromarray(compose_rgba(mask)).save(img_path)
    palette = ColorTextureAnalyzer(img_path).extract_dominant_palette(mask.astype(np.uint8) * 255, k=5)
    assert 1 <= len(palette) <= 5
