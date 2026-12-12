"""
Stage 3 (Generate): scene contract run against a fake bpy.

Covers 3.1 (colour management, materials from the manifest, camera, initial
render), 3.2 (env contract for scripts, including ones that forward
themselves into Blender) and 3.3 (harness_role tags, component map).
"""

import contextlib
import io
import json
import os
import sys

import pytest

from harness.blender import scene_contract as SC
from tests.harness import fake_bpy
from tests.harness.fake_bpy import CameraData, MeshObject, SceneObject


def _manifest(path, schema=2):
    comps = {}
    for cid, lin in (("body", [0.2, 0.1, 0.05]), ("grip", [0.02, 0.02, 0.02])):
        comps[cid] = {"material_name": cid.capitalize() + "Material", "albedo_linear": lin, "roughness": 0.5,
                      "metallic": 0.0, "base": {"kind": "flat", "maps": {}}, "decals": [], "source": "flat"}
    path.write_text(json.dumps({"schema_version": schema, "components": comps}), encoding="utf-8")
    return str(path)


def _exec(monkeypatch, bpy, code):
    """Run bpy code against the fake module; return its stdout."""
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "<blender>", "exec"), {"__name__": "__main__"})
    return out.getvalue()


def _scene(monkeypatch, made, before=()):
    """A fake scene where ``before`` existed at prebuild time and ``made`` came from the script."""
    bpy = fake_bpy.make_scene_module(before)
    _exec(monkeypatch, bpy, SC.prebuild_code("run-1"))
    for o in made:
        bpy.context.scene.link(o)
    return bpy


def _finalize(monkeypatch, bpy, **opts):
    options = {"run_id": "run-1", "view_transform": "Standard", "padding": 1.25}
    options.update(opts)
    out = _exec(monkeypatch, bpy, SC.finalize_code(options))
    return SC.parse_tagged_json(out, SC.SUMMARY_TAG)


def test_contract_code_compiles():
    compile(SC.prebuild_code("abc"), "<pre>", "exec")
    compile(SC.finalize_code({"run_id": "abc", "render_path": "C:/x/initial_render.png"}), "<fin>", "exec")
    with pytest.raises(ValueError):
        SC.finalize_code({})


def test_roles_components_materials_camera_and_render(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path / "material_manifest.json")
    old = MeshObject("LeftoverCube")
    made = [
        MeshObject("Chassis", dims=(2.0, 1.0, 1.0), props={"component_id": "body"}),
        MeshObject("Grip.001", dims=(0.5, 0.5, 1.0), location=(1.25, 0.0, 0.0)),
        MeshObject("Dial", dims=(0.2, 0.2, 0.1), location=(0.0, 0.0, 0.55)),
        MeshObject("StudioFloor", dims=(50.0, 50.0, 0.0), location=(0.0, 0.0, -0.5)),
        MeshObject("BoolCutter", hide_render=True),
        MeshObject("Sweep", props={"harness_role": "backdrop"}),
        MeshObject("Gizmo", props={"harness_role": "hero"}),
        SceneObject("KeyLight", "LIGHT"),
        SceneObject("AimTarget", "EMPTY"),
    ]
    bpy = _scene(monkeypatch, made, before=[old])
    scene = bpy.context.scene
    render_path = str(tmp_path / "initial_render.png")
    s = _finalize(monkeypatch, bpy, material_manifest=manifest, render_path=render_path)

    roles = {n: v["role"] for n, v in s["objects"].items()}
    assert roles == {"Chassis": "subject", "Grip.001": "subject", "Dial": "subject", "StudioFloor": "backdrop",
                     "BoolCutter": "helper", "Sweep": "backdrop", "Gizmo": "subject", "KeyLight": "light",
                     "AimTarget": "helper"}
    assert s["objects"]["Sweep"]["role_source"] == "script"
    assert s["invalid_roles"] == [{"object": "Gizmo", "role": "hero"}]
    # 3.3: every subject carries the tag; pre-existing objects are reported, not re-tagged.
    assert all(o.get("harness_role") for o in scene.objects if o is not old)
    assert old.get("harness_role") is None and s["preexisting"] == ["LeftoverCube"] and s["warnings"]
    assert all("harness_preexisting" not in o for o in bpy.data.objects)

    # Materials only on matched subjects; the match is written back as component_id.
    assert s["components"] == {"body": ["Chassis"], "grip": ["Grip.001"]}
    assert set(s["unmatched_subjects"]) == {"Dial", "Gizmo"}
    assert made[1]["component_id"] == "grip"
    assert s["materials"]["assigned"] == {"Chassis": "BodyMaterial_box", "Grip.001": "GripMaterial_box"}
    assert made[2].data.materials == [] and made[3].data.materials == []

    # 3.1: colour management.
    vs = scene.view_settings
    assert (vs.view_transform, vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping) == \
        ("Standard", "None", 0.0, 1.0, False)
    assert s["color_management"]["before"]["view_transform"] == "AgX"

    # No scene camera: a front ortho camera framed on the subjects (not the floor).
    cam = bpy.data.objects.get("HarnessReferenceCamera")
    assert s["camera"] == {"source": "harness_front", "name": "HarnessReferenceCamera", "type": "ORTHO",
                           "bbox_min": pytest.approx([-1.0, -0.5, -0.5]),
                           "bbox_max": pytest.approx([1.5, 0.5, 0.6]),
                           "ortho_scale": pytest.approx(2.5 * 1.25)}
    assert cam.data.sensor_fit == "HORIZONTAL" and cam.get("harness_role") == "camera"
    assert cam.location[1] < -0.5 and cam.location[0] == pytest.approx(0.25)

    # Render written with the harness camera; scene state restored.
    assert os.path.isfile(render_path) and s["render"]["written"]
    assert scene.renders == [(render_path, "HarnessReferenceCamera", "Standard")]
    assert scene.render.filepath == "//project_render" and scene.render.image_settings.file_format == "JPEG"
    assert scene.camera is None
    assert s["view_transform"] == "Standard"


def test_framing_uses_height_when_frame_is_wide(monkeypatch, tmp_path):
    bpy = _scene(monkeypatch, [MeshObject("Tall", dims=(1.0, 1.0, 4.0))])
    s = _finalize(monkeypatch, bpy)
    assert s["camera"]["ortho_scale"] == pytest.approx(4.0 * 1600 / 900 * 1.25)
    assert "render" not in s


def test_scene_camera_and_named_camera(monkeypatch, tmp_path):
    front = SceneObject("Cam_Front", "CAMERA", CameraData("Cam_Front"))
    hero = SceneObject("Cam_Hero", "CAMERA", CameraData("Cam_Hero"))
    bpy = _scene(monkeypatch, [MeshObject("Body"), front, hero])
    bpy.context.scene.camera = hero
    s = _finalize(monkeypatch, bpy, render_path=str(tmp_path / "a.png"))
    assert s["camera"]["source"] == "scene" and s["camera"]["name"] == "Cam_Hero"

    bpy = _scene(monkeypatch, [MeshObject("Body"), front, hero])
    bpy.context.scene.camera = hero
    s = _finalize(monkeypatch, bpy, camera="Cam_Front", render_path=str(tmp_path / "b.png"))
    assert s["camera"]["source"] == "project_yaml" and s["camera"]["name"] == "Cam_Front"
    assert bpy.context.scene.renders[0][1] == "Cam_Front" and bpy.context.scene.camera is hero

    # A harness camera left in another scene is reused and linked to this one.
    stray = SceneObject("HarnessReferenceCamera", "CAMERA", CameraData("HarnessReferenceCamera"))
    bpy = fake_bpy.make_scene_module(orphans=[stray])
    _exec(monkeypatch, bpy, SC.prebuild_code("run-1"))
    bpy.context.scene.link(MeshObject("Body"))
    s = _finalize(monkeypatch, bpy, render_path=str(tmp_path / "c.png"))
    assert s["camera"]["source"] == "harness_front" and stray in bpy.context.scene.objects
    assert bpy.context.scene.renders[0][1] == "HarnessReferenceCamera"

    bpy = _scene(monkeypatch, [MeshObject("Body")])
    with pytest.raises(ValueError, match="not a camera"):
        _finalize(monkeypatch, bpy, camera="Cam_Missing")


def test_old_manifest_and_opt_outs(monkeypatch, tmp_path):
    manifest = _manifest(tmp_path / "m.json", schema=1)
    body = MeshObject("Body", props={"component_id": "body"})
    bpy = _scene(monkeypatch, [body])
    s = _finalize(monkeypatch, bpy, material_manifest=manifest)
    assert "materials" not in s and any("schema" in w for w in s["warnings"])
    assert s["components"] == {"body": ["Body"]}       # the script's own tag is still recorded

    manifest = _manifest(tmp_path / "m2.json")
    bpy = _scene(monkeypatch, [MeshObject("Body", props={"component_id": "body"})])
    s = _finalize(monkeypatch, bpy, material_manifest=manifest, apply_materials=False, color_management=False)
    assert "materials" not in s and "color_management" not in s
    assert bpy.context.scene.view_settings.view_transform == "AgX"


def test_unknown_view_transform_fails(monkeypatch):
    bpy = _scene(monkeypatch, [MeshObject("Body")])
    with pytest.raises(ValueError, match="view transform"):
        _finalize(monkeypatch, bpy, view_transform="Khronos PBR Neutral")


# ───────────────────────────────────────────────────────────── host side

GENERATE_SCRIPT = r'''
import bpy, os, json
from tests.harness.fake_bpy import MeshObject, SceneObject
scene = bpy.context.scene
scene.link(MeshObject("Body", dims=(2.0, 1.0, 1.0), props={"component_id": "body"}))
scene.link(MeshObject("Floor"))
with open(os.path.join(os.environ["HARNESS_RENDER_DIR"], "env_seen.json"), "w") as f:
    json.dump({k: v for k, v in os.environ.items() if k.startswith("HARNESS_")}, f)
'''


def _stage_project(make_project, extra=""):
    from harness.project_loader import load_project
    root = make_project("gen", manifest_extra=(
        "execution_mode: bpy_script\n"
        "blender_scripts:\n  generate: scripts/generate.py\n" + extra))
    scripts = os.path.join(root, "projects", "gen", "scripts")
    os.makedirs(scripts)
    with open(os.path.join(scripts, "generate.py"), "w", encoding="utf-8") as f:
        f.write(GENERATE_SCRIPT)
    project = load_project("gen", harness_root=root)
    with open(os.path.join(project.specs_dir, "master_3d_design_specification.json"), "w") as f:
        json.dump({}, f)
    return project


def _wire_fake_blender(monkeypatch, bpy, calls):
    from harness.blender.client import build_script_preamble
    from harness.pipeline import stage_generate as G

    def run(code):
        try:
            return {"status": "success", "result": {"result": _exec(monkeypatch, bpy, code)}}
        except Exception as e:
            return {"status": "error", "error_type": "execution", "message": str(e)}

    def send_code(code, host=None, port=None, timeout=None):
        calls.append(("code", timeout))
        return run(code)

    def send_script(script_path=None, code=None, env=None, host=None, port=None, timeout=None):
        calls.append(("script", env))
        return run(build_script_preamble(env, script_path) + code)

    monkeypatch.setattr(G, "send_blender_code", send_code)
    monkeypatch.setattr(G, "send_blender_script", send_script)


def test_stage_runs_script_finalises_and_writes_scene_manifest(make_project, monkeypatch, tmp_path):
    from harness.config import DEFAULT_CONFIG
    from harness.pipeline.stage_generate import run_generation

    project = _stage_project(make_project)
    _manifest(tmp_path / "unused.json")
    with open(os.path.join(project.specs_dir, "material_manifest.json"), "w") as f:
        f.write((tmp_path / "unused.json").read_text())
    stale = os.path.join(project.renders_dir, "initial_render.png")
    with open(stale, "wb") as f:
        f.write(b"old")
    bpy = fake_bpy.make_scene_module([MeshObject("OldModel")])
    calls = []
    _wire_fake_blender(monkeypatch, bpy, calls)

    result = run_generation(project, DEFAULT_CONFIG)

    assert result["status"] == "complete" and result["subjects"] == ["Body"]
    assert [c[0] for c in calls] == ["code", "script", "code"]
    assert calls[2][1] >= DEFAULT_CONFIG.viewport.timeout          # render budget, not the short timeout
    with open(stale, "rb") as f:
        assert f.read() == b"PNG"                                    # rendered again, not the stale file

    # 3.2: the script saw the full contract plus the run id.
    with open(os.path.join(project.renders_dir, "env_seen.json")) as f:
        env = json.load(f)
    for key in ("HARNESS_VIEWPORT_DIR", "HARNESS_MATERIAL_MANIFEST", "HARNESS_RUN_ID", "HARNESS_RENDERS_INITIAL"):
        assert env[key], key
    assert env["HARNESS_RENDERS_INITIAL"] == "1"

    with open(result["scene_manifest"], encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["schema_version"] == 1 and doc["run_id"] == env["HARNESS_RUN_ID"]
    assert doc["components"] == {"body": {"objects": ["Body"], "materials": ["BodyMaterial_box"]}}
    assert doc["objects"]["Floor"]["role"] == "backdrop"
    assert doc["preexisting_objects"] == ["OldModel"]
    assert doc["color_management"]["after"]["view_transform"] == "Standard"
    assert doc["camera"]["source"] == "harness_front"


def test_stage_settings_and_failures(make_project, monkeypatch):
    from harness.config import DEFAULT_CONFIG
    from harness.pipeline.stage_generate import generate_settings, run_generation

    project = _stage_project(make_project, "generate:\n  render_initial: false\n  camera: Cam_Front\n")
    s = generate_settings(project, DEFAULT_CONFIG)
    assert s["render_initial"] is False and s["camera"] == "Cam_Front" and s["apply_materials"] is True

    project.generate = {"render_inital": False}
    with pytest.raises(ValueError, match="unknown setting"):
        generate_settings(project, DEFAULT_CONFIG)

    # Named camera missing in the scene -> the stage fails with Blender's message.
    project.generate = {"camera": "Cam_Front"}
    _wire_fake_blender(monkeypatch, fake_bpy.make_scene_module(), [])
    with pytest.raises(RuntimeError, match="Cam_Front"):
        run_generation(project, DEFAULT_CONFIG)

    # Blender unreachable before the script runs -> readable error, script not run.
    from harness.pipeline import stage_generate as G
    monkeypatch.setattr(G, "send_blender_code", lambda *a, **k: {
        "status": "error", "error_type": "connection", "message": "Could not connect"})
    with pytest.raises(RuntimeError, match="not ready before generation"):
        run_generation(project, DEFAULT_CONFIG)


def test_check_scene_flags_missing_render_tags_and_transform():
    from harness.pipeline.stage_generate import check_scene
    settings = {"render_initial": True, "color_management": True, "view_transform": "Standard"}
    good = {"render": {"written": True}, "view_transform": "Standard", "subjects": ["Body"]}
    assert check_scene(good, settings) == []
    bad = {"render": {"written": False, "path": "x.png"}, "view_transform": "AgX", "subjects": []}
    assert len(check_scene(bad, settings)) == 3


def test_forward_script_sends_harness_env(monkeypatch, tmp_path):
    from harness.blender import client
    script = tmp_path / "gen.py"
    script.write_text("print('built')\n", encoding="utf-8")
    sent = {}

    def fake_send(code, host=None, port=None, timeout=None):
        sent["code"] = code
        return {"status": "success", "result": {"result": "built\n"}}

    monkeypatch.setattr(client, "send_blender_code", fake_send)
    monkeypatch.setenv("HARNESS_RUN_ID", "r42")
    monkeypatch.setenv("UNRELATED_SECRET", "nope")
    assert client.forward_script_to_blender(str(script)) == 0
    assert "r42" in sent["code"] and "UNRELATED_SECRET" not in sent["code"]
    assert repr(os.path.abspath(str(script))) in sent["code"]

    monkeypatch.setattr(client, "send_blender_code", lambda *a, **k: {"status": "error", "message": "boom"})
    assert client.forward_script_to_blender(str(script)) == 1
