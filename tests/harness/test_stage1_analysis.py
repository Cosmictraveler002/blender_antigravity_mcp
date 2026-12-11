"""Stage 1: Gemini client and validation, fallback handling, objective generator, structural move."""

import ast
import io
import json
import os
import urllib.error

import cv2
import numpy as np
import pytest

from harness.analyzers import gemini_analyzer as ga
from harness.utils import gemini_client
from tests.harness.synthetic import product_scene


# ---------------------------------------------------------------- Gemini client

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _ok(payload):
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}],
            "usageMetadata": {"totalTokenCount": 10}}
    return _Resp(json.dumps(body).encode())


def _http_error(code):
    return urllib.error.HTTPError("https://x", code, "err", {}, io.BytesIO(b'{"error": "nope"}'))


def test_key_goes_in_header_and_schema_is_structured(tmp_path, monkeypatch):
    monkeypatch.setattr(gemini_client.time, "sleep", lambda s: None)
    img = tmp_path / "i.png"
    cv2.imwrite(str(img), np.zeros((4, 4, 3), np.uint8))
    seen = {}

    def urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["body"] = json.loads(req.data)
        return _ok({"a": 1})

    parsed, meta = gemini_client.generate_json("p", [str(img)], schema={"type": "object", "properties": {
        "a": {"type": "integer", "x-extra": 1}}}, key="SECRET", model="m1", _urlopen=urlopen)
    assert parsed == {"a": 1} and meta["model"] == "m1"
    assert "SECRET" not in seen["url"] and seen["url"].endswith("/m1:generateContent")
    assert seen["headers"]["x-goog-api-key"] == "SECRET"
    cfg = seen["body"]["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert cfg["responseSchema"] == {"type": "OBJECT", "properties": {"a": {"type": "INTEGER"}}}
    assert seen["body"]["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"


def test_retries_transient_errors_then_succeeds(monkeypatch):
    monkeypatch.setattr(gemini_client.time, "sleep", lambda s: None)
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise _http_error(503)
        return _ok({"ok": True})

    parsed, _ = gemini_client.generate_json("p", key="k", _urlopen=urlopen)
    assert parsed == {"ok": True} and len(calls) == 3


def test_client_errors_are_not_retried(monkeypatch):
    calls = []

    def urlopen(req, timeout):
        calls.append(1)
        raise _http_error(400)

    with pytest.raises(gemini_client.GeminiError, match="HTTP 400"):
        gemini_client.generate_json("p", key="k", _urlopen=urlopen)
    assert len(calls) == 1


def test_no_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(gemini_client.GeminiError):
        gemini_client.generate_json("p")


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "my-model")
    assert gemini_client.model_name() == "my-model"
    assert gemini_client.model_name("explicit") == "explicit"


# ---------------------------------------------------------------- validation

def _good():
    return {"object_summary": "x", "object_type": "camera", "typography_and_labels": [], "components": [
        {"component_id": "body", "category": "metal", "box_2d": [100, 100, 900, 900],
         "pbr_material_keywords": ["metal"], "color_hex": "#202020", "estimated_roughness": 0.4}]}


def test_validate_analysis_accepts_good_and_flags_problems():
    assert ga.validate_analysis(_good()) == []
    bad = _good()
    bad["components"].append(dict(bad["components"][0]))                    # duplicate id
    bad["components"][0]["box_2d"] = [500, 100, 400, 900]                     # ymin > ymax
    bad["components"][1]["color_hex"] = "grey"
    bad["components"][1]["estimated_roughness"] = 3
    problems = " | ".join(ga.validate_analysis(bad))
    assert "duplicate" in problems and "box_2d" in problems and "color_hex" in problems and "outside 0..1" in problems
    assert ga.validate_analysis({"components": []}) == ["no components"]


def test_component_ids_normalised_and_unique():
    doc = {"components": [{"component_id": "Lens Barrel"}, {"component_id": "lens-barrel"}]}
    ga.normalize_component_ids(doc)
    assert [c["component_id"] for c in doc["components"]] == ["lens_barrel", "lens_barrel_2"]


def test_api_answer_failing_validation_is_rejected(tmp_path, monkeypatch):
    img = tmp_path / "i.png"
    cv2.imwrite(str(img), np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(gemini_client, "generate_json", lambda *a, **k: ({"components": [
        {"component_id": "a", "box_2d": [0, 0, 2000, 10], "color_hex": "#000000"}]}, {"model": "m"}))
    analyzer = ga.GeminiVisionAnalyzer(api_key="k")
    assert analyzer._call_gemini_api(str(img)) is None
    assert analyzer.last_errors


def test_existing_fallback_file_is_not_trusted(tmp_path):
    img_path = str(tmp_path / "ref.png")
    img, *_ = product_scene()
    cv2.imwrite(img_path, img)
    spec = tmp_path / "gemini_vision_analysis.json"
    fb = _good()
    fb["is_fallback"] = True
    spec.write_text(json.dumps(fb))
    doc = ga.GeminiVisionAnalyzer(api_key="").analyze(img_path, existing_spec_path=str(spec))
    assert doc["is_fallback"] is True and doc["decomposition_mode"] == "classical_cv_fallback"
    assert (tmp_path / "multimodal_vision_prompt.md").is_file()

    spec.write_text(json.dumps(_good()))
    doc = ga.GeminiVisionAnalyzer(api_key="").analyze(img_path, existing_spec_path=str(spec))
    assert doc["components"][0]["component_id"] == "body"


def test_fallback_for_non_turned_object_is_one_component(tmp_path):
    img_path = str(tmp_path / "cam.png")
    img, *_ = product_scene()
    cv2.imwrite(img_path, img)
    doc = ga.GeminiVisionAnalyzer(api_key="")._generate_fallback_analysis(img_path)
    assert doc["is_fallback"] and len(doc["components"]) == 1
    assert ga.validate_analysis(doc) == []


def test_fallback_flat_substrate_does_not_crash(tmp_path):
    from tests.harness.synthetic import compose_rgba, radial_profile_silhouette
    mask, _ = radial_profile_silhouette(radii_px=lambda z: 100.0)   # plain cylinder -> "substrate" tier
    img_path = str(tmp_path / "cyl.png")
    cv2.imwrite(img_path, compose_rgba(mask, fg_rgb=(90, 90, 90))[:, :, ::-1])
    doc = ga.GeminiVisionAnalyzer(api_key="")._generate_fallback_analysis(img_path)
    assert doc["components"]


# ---------------------------------------------------------------- stage wiring

def test_analyze_stage_never_writes_fallback_as_real_analysis(make_project, monkeypatch):
    from harness.config import DEFAULT_CONFIG
    from harness.materials import pbr_engine
    from harness.pipeline.stage_analyze import run_analysis
    from harness.project_loader import load_project

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(pbr_engine.PBRMaterialEngine, "resolve_material", lambda self, **k: {"status": "skipped"})
    root = make_project("demo")
    # Noisy product shot: the flat silhouette trips the known Stage 2 palette defect.
    img, *_ = product_scene(background="textured")
    cv2.imwrite(os.path.join(root, "projects", "demo", "reference", "reference.png"), img)
    project = load_project("demo", harness_root=root)
    master = run_analysis(project, DEFAULT_CONFIG)

    specs = project.specs_dir
    assert not os.path.exists(os.path.join(specs, "gemini_vision_analysis.json"))
    assert os.path.isfile(os.path.join(specs, "gemini_vision_analysis.fallback.json"))
    for f in ("reference_rgba.png", "reference_mask.png", "segmentation.json", "component_masks.json"):
        assert os.path.isfile(os.path.join(specs, f)), f
    assert master["segmentation"]["primary"]["backend"] == "classical"
    assert master["geometry"]["schema_version"] == 5
    assert "structural_geometry" not in master
    assert not os.path.exists(os.path.join(specs, "structural_geometry_report.json"))


def test_project_reference_sheet_is_split(make_project, tmp_path):
    from harness.project_loader import load_project
    from harness.segmentation.reference_views import prepare_reference_views
    from tests.harness.synthetic import grid_sheet

    root = make_project("sheet", manifest_extra="reference_sheet:\n  path: reference/sheet.png\n"
                                                 "  views: [hero, front, left, rear, top, bottom]\n")
    sheet, _ = grid_sheet()
    cv2.imwrite(os.path.join(root, "projects", "sheet", "reference", "sheet.png"), sheet)
    project = load_project("sheet", harness_root=root)
    doc = prepare_reference_views(project)
    assert set(doc["views"]) == {"hero", "front", "left", "rear", "top", "bottom"}
    for v in doc["views"].values():
        assert os.path.isfile(os.path.join(project.specs_dir, v["mask"]))
        assert v["confidence"] > 0.8


def test_bad_reference_sheet_config_rejected(make_project):
    from harness.project_loader import load_project
    root = make_project("bad", manifest_extra="reference_sheet:\n  path: reference/missing.png\n  views: [a]\n")
    with pytest.raises(FileNotFoundError):
        load_project("bad", harness_root=root)


# ---------------------------------------------------------------- objective generator

def test_objective_generator_escapes_text_and_keeps_manual_edits(tmp_path):
    from harness.analyzers.objective_generator import GENERATED_MARKER, ObjectiveGenerator

    (tmp_path / "reference").mkdir()
    doc = {"object_type": "camera", "object_summary": 'A "quoted" """ summary\nwith ; import os',
           "components": [{"component_id": "a", "flag": True, "none": None}]}
    path = ObjectiveGenerator.generate_project_objective(str(tmp_path), gemini_doc=doc)
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)                      # valid Python despite the hostile summary
    assert GENERATED_MARKER in src.splitlines()[0]
    assert "Ø55" not in src and "212.0" not in src  # no Nexus-specific numbers for other cameras
    assert any(isinstance(n, ast.ClassDef) for n in tree.body)

    with open(path, "w", encoding="utf-8") as f:
        f.write(src.replace(GENERATED_MARKER + "\n", "") + "\n# my edit\n")
    again = ObjectiveGenerator.generate_project_objective(str(tmp_path), gemini_doc=doc)
    assert again == path and "# my edit" in open(path, encoding="utf-8").read()


def test_object_type_matching_uses_words():
    from harness.analyzers.objective_generator import ObjectiveGenerator
    code = ObjectiveGenerator._build_child_script_code("d", "p", "scanner", "s", "PObjective", [], [])
    assert "CAN_DIAMETER" not in code
    code = ObjectiveGenerator._build_child_script_code("d", "p", "beverage can", "s", "PObjective", [], [])
    assert "CAN_DIAMETER" in code


# ---------------------------------------------------------------- structural profile

def test_structural_profile_needs_blender_and_profiles_all_model_meshes(monkeypatch):
    import harness.blender.client as client
    from harness.analyzers.structural_geometry_analyzer import StructuralGeometryAnalyzer

    sent = {}

    def fake(code, *a, **k):
        sent["code"] = code
        return {"status": "error", "error_type": "connection", "message": "offline"}

    monkeypatch.setattr(client, "send_blender_code", fake)
    with pytest.raises(RuntimeError, match="offline"):
        StructuralGeometryAnalyzer().analyze_scene_object()
    code = sent["code"]
    compile(code, "structural", "exec")
    assert "evaluated_depsgraph_get" in code and "to_mesh()" in code
    ns = {}
    exec(code.split("def get_mesh_data")[0].replace("import bpy\n", "").replace("import bmesh\n", ""), ns)
    assert ns["_is_backdrop"]("StudioFloor") and ns["_is_backdrop"]("Backdrop.001")
    assert not ns["_is_backdrop"]("CameraChassis") and not ns["_is_backdrop"]("LensGlass")
