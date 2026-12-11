"""
Stage 1 and 2 benchmark on projects/nexus_camera (run with ``pytest -m benchmark``).

Writes benchmark.json to a temp folder; ``python -m harness benchmark
nexus_camera`` writes the same report into the project's reports folder.
"""

import os

import pytest

from harness.benchmark import run_benchmark
from harness.project_loader import load_project

pytestmark = pytest.mark.benchmark

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    project = load_project("nexus_camera", harness_root=REPO_ROOT)
    return run_benchmark(project, out_dir=str(tmp_path_factory.mktemp("bench")))


def test_all_sheet_views_matted(report):
    views = report["stage1"]["views"]
    assert set(views) == {"hero", "front", "left", "rear", "top", "bottom", "primary"}
    for name, v in views.items():
        assert v["confidence"] >= 0.9, name
        assert v["label_corner_clear"], f"{name}: GRID label kept"
        assert v["frame_contact_fraction"] == 0.0, f"{name}: object touches the frame"
        assert 0.1 < v["foreground_fraction"] < 0.5, name


def test_views_agree_on_object_height(report):
    # Same camera, similar framing: object heights within 10 % of each other.
    hs = [v["bbox_xywh"][3] for k, v in report["stage1"]["views"].items() if k != "primary"]
    assert max(hs) / min(hs) < 1.10


def test_hand_checked_masks_when_present(report):
    for name, v in report["stage1"]["views"].items():
        if v["hand_checked_iou"] is not None:
            assert v["hand_checked_iou"] >= 0.97, name


def test_component_report_present(report):
    c = report["stage1"]["components"]
    assert c["count"] >= 1
    assert 0.0 <= c["unassigned_fraction"] <= 1.0


# ---------------------------------------------------------------- Stage 2

def test_stage2_materials_measured(report):
    s2 = report["stage2"]
    assert s2["photometry"]["method"] == "backdrop"
    assert all(0.85 < g < 1.15 for g in s2["photometry"]["gains"])     # studio grey, mild cast
    assert s2["summary"]["count"] == report["stage1"]["components"]["count"]
    for cid, c in s2["components"].items():
        if c["tile_seam"]:
            assert c["tile_seam"]["wrap"] <= max(2.0, 1.25 * c["tile_seam"]["interior"]), cid
        if c["glass_like"]:
            assert not c["decals"], cid
