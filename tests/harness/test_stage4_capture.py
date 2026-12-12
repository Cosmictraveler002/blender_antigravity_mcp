"""
Stage 4 (Capture): framing maths, reference cameras, the polled capture job
(against the fake bpy), the analyzer metrics and the stage wiring.
"""

import contextlib
import io
import json
import math
import os
import sys

import numpy as np
import pytest
from PIL import Image

from harness.capture import camera_math as M
from harness.capture import blender_code as BC
from harness.capture.views import VIEWS, estimate_rim_elevation, get_view, resolve_reference_cameras
from tests.harness import fake_bpy
from tests.harness.fake_bpy import MeshObject, SceneObject


def _box_points(dims, centre=(0.0, 0.0, 0.0)):
    return [(centre[0] + sx * dims[0] / 2, centre[1] + sy * dims[1] / 2, centre[2] + sz * dims[2] / 2)
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]


SHAPES = {
    "tall": _box_points((0.2, 0.2, 2.0)),
    "wide": _box_points((3.0, 0.5, 0.3)),
    "tiny": _box_points((0.01, 0.008, 0.012), (0.3, -0.2, 0.0)),
    "huge": _box_points((200.0, 80.0, 120.0), (1000.0, 500.0, 60.0)),
    # a sphere-ish point cloud (bounding box corners would over-frame it)
    "ball": [(math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b))
             for a in np.linspace(0, 2 * math.pi, 24) for b in np.linspace(-1.5, 1.5, 12)],
}


# ─────────────────────────────────────────────────────────── camera maths

def test_basis_is_orthonormal_and_matches_blender_conventions():
    for v in VIEWS:
        r, u, b = M.view_basis(v["azimuth"], v["elevation"])
        for a in (r, u, b):
            assert M._dot(a, a) == pytest.approx(1.0)
        assert M._dot(r, u) == pytest.approx(0.0, abs=1e-12) and M._dot(r, b) == pytest.approx(0.0, abs=1e-12)
    # Front: camera on -Y looking +Y, rotation (90°, 0, 0) like Blender's front camera.
    assert M.basis_to_euler(*M.view_basis(0, 0)) == pytest.approx((math.pi / 2, 0.0, 0.0))
    # Top at az 180: looking down with -Y up (lens towards the top of the image).
    r, u, b = M.view_basis(180, 90)
    assert b == pytest.approx((0.0, 0.0, 1.0), abs=1e-12) and u == pytest.approx((0.0, -1.0, 0.0), abs=1e-12)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_every_view_frames_without_clipping_and_fills_80_percent(shape):
    pts = SHAPES[shape]
    aspect = 16 / 9
    for v in VIEWS:
        cam = M.frame_view(pts, v, aspect, 1.25)
        x0, y0, x1, y1 = M.image_box(pts, cam, aspect)
        assert min(x0, y0) > 0.0 and max(x1, y1) < 1.0, (shape, v["name"])
        fill = max(x1 - x0, y1 - y0)
        if v["ortho"]:
            assert fill == pytest.approx(0.8, abs=1e-9), (shape, v["name"])
        else:
            # Aimed at the bbox centre, so one side touches 1/padding; asymmetric depth costs a little.
            assert 0.55 <= fill <= 0.8 + 1e-9, (shape, v["name"], fill)
            assert max(0.5 - x0, x1 - 0.5, 0.5 - y0, y1 - 0.5) == pytest.approx(0.4, abs=1e-6)
        # Near and far clip planes contain the subject.
        depths = [-p[2] for p in M.project(pts, cam["location"], M.view_basis(*cam["view"]))]
        assert cam["clip_start"] < min(depths) and cam["clip_end"] > max(depths)


def test_fit_reference_recovers_a_known_camera():
    pts = SHAPES["wide"]
    for ortho, view in ((True, (0, 0)), (False, (322, 16.5))):
        aspect = 511 / 185
        known = M.frame_view(pts, {"azimuth": view[0], "elevation": view[1], "ortho": ortho, "lens": 52}, aspect, 1.6)
        if ortho:
            known["location"] = M._add(known["location"], (0.3, 0.0, -0.05))      # off-centre subject
        else:
            known["shift_x"], known["shift_y"] = 0.08, -0.03
        target = M.image_box(pts, known, aspect)
        cam = M.fit_reference(pts, view[0], view[1], aspect, target, ortho=ortho, lens_mm=52)
        assert cam["box_error"] < 1e-4, (ortho, cam["box_error"])
        if ortho:
            assert cam["ortho_scale"] == pytest.approx(known["ortho_scale"], rel=1e-6)
        else:
            assert cam["shift_x"] == pytest.approx(0.08, abs=1e-4) and cam["shift_y"] == pytest.approx(-0.03, abs=1e-4)


def test_shift_units_follow_the_larger_frame_side():
    assert M.shift_units(2.0) == (1.0, 2.0)
    assert M.shift_units(0.5) == (2.0, 1.0)


# ─────────────────────────────────────────────────── reference cameras (4.4)

def _cylinder_mask(e_top, e_bot, a=100, top=100, bot=300, size=(400, 300)):
    m = np.zeros(size, bool)
    for x in range(size[1]):
        dx = (x - size[1] / 2) / a
        if abs(dx) > 1:
            continue
        t = math.sqrt(1 - dx * dx)
        y0 = top - a * math.sin(math.radians(e_top)) * t
        y1 = bot + a * math.sin(math.radians(e_bot)) * t
        m[int(round(y0)):int(round(y1)) + 1, x] = True
    return m


def test_rim_elevation_and_focal_from_ellipses():
    for e in (0, 8, 20, 35):
        est = estimate_rim_elevation(_cylinder_mask(e, e))
        assert est["ok"] and est["elevation"] == pytest.approx(e, abs=0.5) and est["focal_px"] is None
    est = estimate_rim_elevation(_cylinder_mask(15, 25))
    expected = 200 / (math.tan(math.radians(25)) - math.tan(math.radians(15)))
    assert est["focal_px"] == pytest.approx(expected, rel=0.05)
    # A box with a notch is not a pair of rim arcs.
    m = np.zeros((300, 300), bool)
    m[50:250, 50:250] = True
    m[50:120, 140:160] = False
    assert not estimate_rim_elevation(m)["ok"]


def _seg_project(make_project, object_type="camera", cameras_yaml=""):
    from harness.project_loader import load_project
    root = make_project("refcam", manifest_extra=cameras_yaml)
    yaml = os.path.join(root, "projects", "refcam", "project.yaml")
    txt = open(yaml, encoding="utf-8").read().replace('object_type: "vessel"', f'object_type: "{object_type}"')
    open(yaml, "w", encoding="utf-8").write(txt)
    p = load_project("refcam", harness_root=root)
    views = os.path.join(p.specs_dir, "views")
    os.makedirs(views)
    w, h = Image.open(p.reference_image).size
    mask = _cylinder_mask(20, 20, size=(h, w), a=min(w, h) // 5, top=h // 3, bot=2 * h // 3)
    Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(p.specs_dir, "reference_mask.png"))
    Image.new("RGB", (400, 200)).save(os.path.join(views, "hero.png"))
    Image.new("L", (400, 200)).save(os.path.join(views, "hero_mask.png"))
    ys, xs = np.where(mask)
    seg = {"primary": {"mask": "reference_mask.png",
                       "bbox_xywh": [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]},
           "views": {"hero": {"image": "views/hero.png", "mask": "views/hero_mask.png", "bbox_xywh": [100, 50, 200, 100]}}}
    with open(os.path.join(p.specs_dir, "segmentation.json"), "w") as f:
        json.dump(seg, f)
    return p, (w, h)


def test_reference_cameras_from_yaml_estimate_and_default(make_project):
    p, (w, h) = _seg_project(make_project, cameras_yaml=(
        "reference_cameras:\n  hero: {azimuth: 322, elevation: 16.5, lens: 52}\n  side: {azimuth: 90}\n"))
    refs = resolve_reference_cameras(p)
    hero = refs["cameras"]["hero"]
    assert (hero["source"], hero["azimuth"], hero["ortho"], hero["lens"]) == ("project_yaml", 322.0, False, 52.0)
    assert hero["target_box"] == pytest.approx([0.25, 0.25, 0.75, 0.75])
    assert hero["render_size"] == [768, 384]
    prim = refs["cameras"]["primary"]
    assert prim["source"] == "default" and prim["ortho"]
    assert any("side" in w for w in refs["warnings"]) and any("'primary'" in w for w in refs["warnings"])


def test_reference_camera_estimated_for_rotational_objects(make_project):
    p, _ = _seg_project(make_project, object_type="bottle")
    prim = resolve_reference_cameras(p)["cameras"]["primary"]
    assert prim["source"] == "estimated" and prim["elevation"] == pytest.approx(20, abs=1.0)


# ─────────────────────────────────────────────── capture job (fake Blender)

def _png_hook(shape=(0.3, 0.2, 0.7, 0.8)):
    """Render hook that writes an RGBA PNG with an opaque box at the given normalised position."""
    def hook(scene):
        w, h = scene.render.resolution_x, scene.render.resolution_y
        a = np.zeros((h, w, 4), np.uint8)
        x0, y0, x1, y1 = shape
        a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = (120, 110, 100, 255)
        hook.calls.append({"path": scene.render.filepath, "camera": scene.camera.name if scene.camera else None,
                           "hidden": sorted(o.name for o in scene.objects if o.hide_render),
                           "transparent": scene.render.film_transparent, "size": (w, h),
                           "view_transform": scene.view_settings.view_transform})
        Image.fromarray(a, "RGBA").save(scene.render.filepath)
    hook.calls = []
    hook.writes = True
    return hook


def _fake_send(monkeypatch, bpy, steps_per_poll=1):
    """send_blender_code stand-in: exec in the fake bpy; each status poll first runs timer steps."""
    calls = []

    def send(code, host=None, port=None, timeout=None):
        calls.append(code)
        if "harness_capture_status(" in code.splitlines()[-1]:
            for _ in range(steps_per_poll):
                if bpy.app.timers.pending:
                    fn = bpy.app.timers.pending.pop(0)
                    if fn() is not None:
                        bpy.app.timers.pending.append(fn)
        monkeypatch.setitem(sys.modules, "bpy", bpy)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                exec(compile(code, "<blender>", "exec"), {"__name__": "__main__"})
        except Exception as e:
            return {"status": "error", "error_type": "execution", "message": str(e)}
        return {"status": "success", "result": {"result": out.getvalue()}}
    send.calls = calls
    return send


def _capture_scene(hook):
    from harness.materials.material_node_builder import build_material_script
    body = MeshObject("Body", dims=(2.0, 1.0, 1.0), props={"harness_role": "subject"})
    knob = MeshObject("Knob", dims=(0.2, 0.2, 0.2), location=(0.5, 0.0, 0.6), props={"harness_role": "subject"})
    floor = MeshObject("StudioFloor", dims=(20.0, 20.0, 0.0), props={"harness_role": "backdrop"})
    lamp = SceneObject("Key", "LIGHT")
    bpy = fake_bpy.make_scene_module([body, knob, floor, lamp], render_hook=hook)
    # One node material on the body (built by the Stage 2 builder) to exercise the albedo swap.
    mat = bpy.data.materials.new("BodyMat")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.2, 0.1, 0.05, 1.0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    body.data.materials.append(mat)
    return bpy, mat, (bsdf, out)


def _params(tmp_path, views=("front", "back", "left", "right", "high_front"), reference=True):
    p = {"output_dir": str(tmp_path / "vp"), "resolution": [320, 180], "samples": 32, "padding": 1.25,
         "views": [get_view(v) for v in views], "albedo_pass": True, "reference": {}}
    if reference:
        p["reference"]["primary"] = {"azimuth": 0.0, "elevation": 0.0, "ortho": True, "lens": 50.0,
                                     "target_box": [0.2, 0.3, 0.8, 0.7], "render_size": [400, 200]}
    return p


def test_capture_job_renders_restores_and_reports(monkeypatch, tmp_path):
    hook = _png_hook()
    bpy, mat, (bsdf, out) = _capture_scene(hook)
    scene = bpy.context.scene
    send = _fake_send(monkeypatch, bpy)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    ns = {}
    exec(BC.capture_library_code(), ns)
    before = ns["harness_scene_state"](scene, [mat])

    st = BC.run_capture_job(_params(tmp_path), send=send, sleep=lambda s: None)

    assert st["status"] == "complete" and st["done"] == st["total"] == 7
    assert st["subjects"] == {"source": "tag", "objects": ["Body", "Knob"], "backdrops_hidden": ["StudioFloor"],
                              "points": 16}
    names = [(r["name"], r["pass"]) for r in st["results"]]
    assert names[-2:] == [("primary", "beauty"), ("primary", "albedo")]
    assert all(os.path.isfile(r["path"]) for r in st["results"])
    # During renders: harness camera, floor hidden, transparent film; albedo pass under Standard.
    assert all(c["camera"] == "HarnessCaptureCam" and "StudioFloor" in c["hidden"] and c["transparent"]
               for c in hook.calls)
    assert hook.calls[-1]["size"] == (400, 200) and hook.calls[0]["size"] == (320, 180)
    assert hook.calls[-1]["view_transform"] == "Standard"
    # Predicted framing: ortho orbit views fill 80%; the reference camera hits its target box.
    front = next(r for r in st["results"] if r["name"] == "front")
    assert max(front["image_box"][2] - front["image_box"][0], front["image_box"][3] - front["image_box"][1]) \
        == pytest.approx(0.8)
    ref = next(r for r in st["results"] if r["pass"] == "beauty" and r["kind"] == "reference")
    assert ref["target_box"] == [0.2, 0.3, 0.8, 0.7] and ref["box_error"] < 0.15
    # 4.6: everything restored, temporary objects gone, material wiring back.
    after = ns["harness_scene_state"](scene, [mat])
    assert after == before and st["state_changes"] == []
    assert not any(o.name.startswith("HarnessCapture") for o in bpy.data.objects)
    assert out.inputs["Surface"].links[0].from_node is bsdf
    assert not any(n.bl_idname == "ShaderNodeEmission" for n in mat.node_tree.nodes)
    # Polling: the start call returned before any render; the job is forgotten once reported.
    assert sum("harness_capture_status(" in c.splitlines()[-1] for c in send.calls) >= 7
    assert bpy.app.driver_namespace["harness_capture_jobs"] == {}


def test_albedo_swap_routes_base_colour_to_emission(monkeypatch):
    bpy, mat, (bsdf, out) = _capture_scene(_png_hook())
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    ns = {}
    exec(BC.capture_library_code(), ns)
    undo = ns["_cj_albedo_swap"]([mat])
    em = out.inputs["Surface"].links[0].from_node
    assert em.bl_idname == "ShaderNodeEmission" and em.inputs["Strength"].default_value == 1.0
    assert tuple(em.inputs["Color"].default_value) == (0.2, 0.1, 0.05, 1.0)
    ns["_cj_albedo_undo"](undo)
    assert out.inputs["Surface"].links[0].from_node is bsdf


def test_capture_job_errors_and_timeout_cancel(monkeypatch, tmp_path):
    # No subjects -> the job fails and says why.
    bpy = fake_bpy.make_scene_module([SceneObject("Key", "LIGHT")], render_hook=_png_hook())
    with pytest.raises(RuntimeError, match="no subject objects"):
        BC.run_capture_job(_params(tmp_path), send=_fake_send(monkeypatch, bpy), sleep=lambda s: None)

    # Timeout: cancel is sent and the scene is restored by the job.
    hook = _png_hook()
    bpy, mat, _ = _capture_scene(hook)
    scene = bpy.context.scene
    send = _fake_send(monkeypatch, bpy)
    t = iter(range(0, 10000, 100))
    with pytest.raises(RuntimeError, match="exceeded"):
        BC.run_capture_job(_params(tmp_path), send=send, sleep=lambda s: None, total_timeout=150,
                           clock=lambda: next(t))
    assert "harness_capture_cancel(" in send.calls[-1].splitlines()[-1]
    assert 0 < len(hook.calls) < 7
    assert scene.camera is None and scene.render.film_transparent is False
    assert not any(o.name.startswith("HarnessCapture") for o in bpy.data.objects)


def test_name_heuristic_when_untagged(monkeypatch):
    bpy = fake_bpy.make_scene_module([MeshObject("Body"), MeshObject("Backdrop.001"), MeshObject("Cutter", hide_render=True)])
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    ns = {}
    exec(BC.capture_library_code(), ns)
    subjects, backdrops, source = ns["harness_subjects"](bpy.context.scene)
    assert [o.name for o in subjects] == ["Body"] and [o.name for o in backdrops] == ["Backdrop.001"]
    assert source == "name_heuristic"


# ─────────────────────────────────────────────────────────── analyzer (4.8)

def _rgba(path, mask):
    a = np.zeros(mask.shape + (4,), np.uint8)
    a[mask] = (100, 100, 100, 255)
    Image.fromarray(a, "RGBA").save(path)
    return str(path)


def test_analyzer_fill_clipping_symmetry_and_opposite_views(tmp_path):
    from harness.analyzers.viewport_analyzer import ViewportAnalyzer, mirror_about
    h, w = 90, 160
    sym = np.zeros((h, w), bool)
    sym[20:70, 40:120] = True                    # symmetric about x = 80
    lshape = sym.copy()
    lshape[20:45, 80:120] = False                # an L: not symmetric
    clipped = np.zeros((h, w), bool)
    clipped[10:80, 0:50] = True
    tiny = np.zeros((h, w), bool)
    tiny[40:50, 70:80] = True
    entries = [
        {"name": "front", "path": _rgba(tmp_path / "f.png", sym), "center_px": [80.0, 45.0]},
        {"name": "back", "path": _rgba(tmp_path / "b.png", np.fliplr(sym)), "center_px": [80.0, 45.0]},
        {"name": "left", "path": _rgba(tmp_path / "l.png", lshape)},
        {"name": "right", "path": _rgba(tmp_path / "r.png", lshape)},       # not mirrored: camera bug
        {"name": "top", "path": _rgba(tmp_path / "t.png", lshape), "center_px": [80.0, 45.0]},
        {"name": "high_front", "path": _rgba(tmp_path / "c.png", clipped)},
        {"name": "low_front", "path": _rgba(tmp_path / "s.png", tiny)},
        {"name": "low_back", "path": str(tmp_path / "missing.png")},
    ]
    rep = ViewportAnalyzer().analyze_all({"viewports": entries}, str(tmp_path / "rep.json"))
    pv = rep["per_viewport_metrics"]
    assert pv["front"]["fill"] == pytest.approx(0.556, abs=1e-3) and pv["front"]["framing_ok"]
    assert pv["high_front"]["is_clipped"] and not pv["high_front"]["framing_ok"]
    assert pv["low_front"]["fill"] < 0.35 and pv["low_back"]["status"] == "missing"
    cross = rep["cross_viewport_metrics"]
    assert cross["bilateral_symmetry_iou_front"] == 100.0
    assert cross["bilateral_symmetry_iou_top"] < 70.0
    assert cross["opposite_view_iou_front_back"] == 100.0
    assert cross["opposite_view_iou_left_right"] < 97.0
    issues = {(d["viewport"], d["severity"]) for d in rep["defect_warnings"]}
    assert {("left_right", "HIGH"), ("high_front", "HIGH"), ("low_front", "MEDIUM"), ("low_back", "HIGH")} <= issues
    assert rep["overall_health_score"] == pytest.approx(100.0 * 5 / 7, abs=0.1)
    assert rep["framing"]["clipped_views"] == ["high_front"]
    # mirror_about on an off-centre axis
    m = np.zeros((3, 10), bool)
    m[:, 2] = True
    assert np.where(mirror_about(m, 4.0)[0])[0].tolist() == [5]


# ───────────────────────────────────────────────────────────── stage wiring

def test_capture_stage_writes_manifest_report_and_sheets(make_project, monkeypatch, tmp_path):
    from harness.config import DEFAULT_CONFIG
    from harness.pipeline.stage_capture import run_capture
    p, _ = _seg_project(make_project)
    hook = _png_hook((0.1, 0.1, 0.9, 0.9))
    bpy, _, _ = _capture_scene(hook)
    send = _fake_send(monkeypatch, bpy, steps_per_poll=30)
    monkeypatch.setattr(BC.time, "sleep", lambda s: None)
    res = run_capture(p, DEFAULT_CONFIG, send=send)
    m = res["manifest"]
    assert m["captured_count"] == m["total_viewports"] == 14 and res["status"] == "success"
    assert {r["name"] for r in m["reference_views"]} == {"primary", "hero"}
    assert len(m["reference_views"]) == 4
    assert os.path.isfile(os.path.join(p.viewports_dir, "viewport_manifest.json"))
    assert os.path.isfile(res["contact_sheet_path"]) and os.path.isfile(res["reference_sheet_path"])
    assert res["analysis"]["overall_health_score"] == 100.0       # 80% box in every view
