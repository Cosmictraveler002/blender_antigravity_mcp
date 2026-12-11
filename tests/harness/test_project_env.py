"""Project loading and the environment contract given to project scripts."""

import os

import pytest

from harness.config import HarnessConfig
from harness.project_loader import load_project

DOCUMENTED_KEYS = {
    "HARNESS_SPEC_DIR", "HARNESS_GEOM_JSON", "HARNESS_COLOR_JSON", "HARNESS_RENDER_DIR",
    "HARNESS_VIEWPORT_DIR", "HARNESS_TEXTURE_DIR", "HARNESS_REPORTS_DIR",
    "HARNESS_MATERIAL_MANIFEST", "HARNESS_COMPARISON_JSON", "HARNESS_PROJECT_DIR",
}


def test_env_contract_complete_and_absolute(make_project):
    root = make_project("mug")
    project = load_project("mug", root)
    env = project.harness_env(HarnessConfig())
    assert DOCUMENTED_KEYS <= set(env)
    assert all(isinstance(v, str) for v in env.values())
    for key in DOCUMENTED_KEYS:
        assert os.path.isabs(env[key]), key
    assert env["HARNESS_VIEWPORT_DIR"].startswith(env["HARNESS_RENDER_DIR"])


def test_env_uses_project_convergence(make_project):
    root = make_project("mug", manifest_extra="convergence:\n  max_iterations: 3\n  geometry_score_threshold: 0.9\n")
    env = load_project("mug", root).harness_env(HarnessConfig())
    assert env["HARNESS_MAX_ITERATIONS"] == "3"
    assert float(env["HARNESS_CONVERGENCE_THRESHOLD"]) == pytest.approx(90.0)


def test_env_carries_blender_endpoint(make_project):
    cfg = HarnessConfig()
    cfg.blender.port = 9999
    cfg.blender.timeout = 123.0
    env = load_project("mug", make_project("mug")).harness_env(cfg)
    assert env["BLENDER_PORT"] == "9999" and env["BLENDER_TIMEOUT"] == "123.0"


def test_viewport_timeout_override(make_project):
    root = make_project("mug", manifest_extra="viewport_capture:\n  timeout: 42\n")
    assert load_project("mug", root).viewport.timeout == 42.0


def test_empty_manifest_rejected(make_project, tmp_path):
    root = make_project("mug")
    (tmp_path / "projects" / "mug" / "project.yaml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_project("mug", root)


def test_missing_reference_rejected(make_project, tmp_path):
    root = make_project("mug")
    os.remove(tmp_path / "projects" / "mug" / "reference" / "reference.png")
    with pytest.raises(FileNotFoundError):
        load_project("mug", root)
