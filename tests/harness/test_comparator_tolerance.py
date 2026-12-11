"""RenderGeometryComparator: unverified component boundaries get a wider tolerance."""

import json

import cv2
import numpy as np

from harness.comparators.render_geometry_comparator import RenderGeometryComparator


def test_unverified_components_get_widened_tolerance(tmp_path):
    render = tmp_path / "render.png"
    cv2.imwrite(str(render), np.full((128, 128, 3), 128, dtype=np.uint8))
    geom = tmp_path / "geom.json"
    geom.write_text(json.dumps({
        "overall_dimensions": {"aspect_ratio_height_to_width": 2.0},
        "components": {
            "part_unverified": {"display_name": "Unverified", "height_ratio_to_total": 0.20,
                                "snapping_confidence": 0.0},
            "part_verified": {"display_name": "Verified", "height_ratio_to_total": 0.20,
                              "snapping_confidence": 1.0},
        },
        "radial_profile_mesh": [],
    }), encoding="utf-8")
    color = tmp_path / "color.json"
    color.write_text("{}", encoding="utf-8")

    comparator = RenderGeometryComparator(str(render), str(geom), str(color))
    # 10% relative error: above the 0.05 tolerance, below the widened 0.125.
    rendered = {"aspect_ratio": 2.0, "radial_profile_mesh": [],
                "components": {"part_unverified": {"height_ratio_to_total": 0.22},
                               "part_verified": {"height_ratio_to_total": 0.22}}}
    recs = [r["parameter"] for r in comparator.compare_against_target(rendered)["correction_recommendations"]]
    assert "part_verified_height_ratio" in recs
    assert "part_unverified_height_ratio" not in recs
