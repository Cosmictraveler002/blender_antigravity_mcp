"""
Stage 4 acceptance in real Blender, in a scratch scene (the open file is left
alone):

* tall, wide, tiny (1 cm) and huge (200 m) subjects: no clipped view and
  subject fill within 35-85% in every orbit view; opposite ortho views agree;
* the scene state is identical before and after (diffed);
* 14 views at 64 samples finish through the polled job (no socket timeout);
* reference cameras (ortho and perspective with lens shift) put the subject's
  alpha on the target box; the albedo pass reproduces a flat albedo.

Run with:  pytest -m blender
"""

import json
import os

import numpy as np
import pytest
from PIL import Image

from harness.analyzers.viewport_analyzer import ViewportAnalyzer
from harness.blender.client import get_stdout, is_error, send_blender_code
from harness.capture.blender_code import capture_library_code, run_capture_job
from harness.capture.views import VIEWS
from harness.utils.color_math import delta_e_srgb

pytestmark = pytest.mark.blender

SCENE = "HarnessCaptureCheck"

SETUP = r'''
import bpy, json
scene = bpy.data.scenes.get(__SCENE__) or bpy.data.scenes.new(__SCENE__)
for o in list(scene.objects):
    bpy.data.objects.remove(o)
scene.render.engine = "CYCLES"
scene.cycles.samples = 64
scene.cycles.use_denoising = False
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x, scene.render.resolution_y = 1000, 600
scene.render.filepath = "//untouched"
def box(name, size, loc):
    sx, sy, sz = size
    v = [(x * sx / 2, y * sy / 2, z * sz / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new(name); me.from_pydata(v, [], f)
    ob = bpy.data.objects.new(name, me); scene.collection.objects.link(ob)
    ob.location = loc
    return ob
SHAPE = __SHAPE__
ob = box("HarnessCapSubject", SHAPE["size"], SHAPE["loc"])
ob["harness_role"] = "subject"
knob = box("HarnessCapKnob", [s * 0.2 for s in SHAPE["size"]],
           [SHAPE["loc"][0] + SHAPE["size"][0] * 0.3, SHAPE["loc"][1], SHAPE["loc"][2] + SHAPE["size"][2] * 0.55])
knob["harness_role"] = "subject"
floor = box("HarnessCapStudioFloor", [SHAPE["size"][0] * 20, SHAPE["size"][1] * 20, 0.0],
            [SHAPE["loc"][0], SHAPE["loc"][1], SHAPE["loc"][2] - SHAPE["size"][2] / 2])
floor["harness_role"] = "backdrop"
mat = bpy.data.materials.get("HarnessCapMat") or bpy.data.materials.new("HarnessCapMat")
mat.use_nodes = True
b = next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
b.inputs["Base Color"].default_value = (0.6, 0.1, 0.05, 1.0)
ob.data.materials.append(mat); knob.data.materials.append(mat)
print("__STATE__" + json.dumps(harness_scene_state(scene, [mat])))
'''

STATE = r'''
import bpy, json
scene = bpy.data.scenes[__SCENE__]
print("__STATE__" + json.dumps(harness_scene_state(scene, [bpy.data.materials["HarnessCapMat"]])))
'''

TEARDOWN = r'''
import bpy
scene = bpy.data.scenes.get(__SCENE__)
if scene is not None:
    for o in list(scene.objects):
        me = o.data
        bpy.data.objects.remove(o)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)
    bpy.data.scenes.remove(scene)
m = bpy.data.materials.get("HarnessCapMat")
if m is not None and m.users == 0:
    bpy.data.materials.remove(m)
'''

SHAPES = {
    "tall": {"size": [0.2, 0.2, 2.0], "loc": [0.0, 0.0, 1.0]},
    "wide": {"size": [3.0, 0.5, 0.3], "loc": [1.0, 0.0, 0.0]},
    "tiny": {"size": [0.01, 0.008, 0.012], "loc": [0.3, -0.2, 0.0]},
    "huge": {"size": [200.0, 80.0, 120.0], "loc": [1000.0, 500.0, 60.0]},
}


def _run(code):
    res = send_blender_code(capture_library_code() + code.replace("__SCENE__", json.dumps(SCENE)), timeout=120)
    assert not is_error(res), res
    return get_stdout(res)


def _state(out):
    return json.loads(out.split("__STATE__", 1)[1].splitlines()[0])


def _alpha_box(path):
    a = np.asarray(Image.open(path))[:, :, 3] >= 128
    ys, xs = np.where(a)
    h, w = a.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


@pytest.fixture
def scratch():
    yield
    send_blender_code(TEARDOWN.replace("__SCENE__", json.dumps(SCENE)), timeout=60)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_framing_state_and_reference_cameras(shape, tmp_path, scratch):
    before = _state(_run(SETUP.replace("__SHAPE__", json.dumps(SHAPES[shape]))))
    full = shape == "tall"            # one shape does all 14 views at 64 samples
    views = VIEWS if full else [v for v in VIEWS if v["name"] in ("front", "back", "left", "right", "top",
                                                                   "front_right_45", "low_back")]
    params = {
        "scene": SCENE, "output_dir": str(tmp_path).replace("\\", "/"), "resolution": [320, 180],
        "samples": 64 if full else 8, "albedo_samples": 16, "padding": 1.25, "views": [dict(v) for v in views],
        "albedo_pass": True,
        "reference": {
            "ref_ortho": {"azimuth": 0.0, "elevation": 0.0, "ortho": True, "lens": 50.0,
                          "target_box": [0.30, 0.25, 0.60, 0.80], "render_size": [400, 300]},
            "ref_persp": {"azimuth": 322.0, "elevation": 16.5, "ortho": False, "lens": 52.0,
                          "target_box": [0.15, 0.20, 0.55, 0.70], "render_size": [511, 185]},
        },
    }
    st = run_capture_job(params, call_timeout=120, total_timeout=1200, poll_interval=0.5)
    assert st["status"] == "complete" and st["state_changes"] == []
    assert st["subjects"]["source"] == "tag" and st["subjects"]["backdrops_hidden"] == ["HarnessCapStudioFloor"]

    after = _state(_run(STATE))
    assert after == before

    orbit = [r for r in st["results"] if r["kind"] == "orbit"]
    rep = ViewportAnalyzer().analyze_all({"viewports": orbit})
    assert rep["framing"]["clipped_views"] == [], rep["defect_warnings"]
    for name, m in rep["per_viewport_metrics"].items():
        assert 0.35 <= m["fill"] <= 0.85, (shape, name, m["fill"])
        assert m["fill"] == pytest.approx(m["predicted_fill"], abs=0.02), (shape, name)
    for k, v in rep["cross_viewport_metrics"].items():
        if k.startswith("opposite_view_iou_"):
            assert v >= 97.0, (shape, k, v)

    # Reference cameras: the rendered alpha lies on the fitted image box (ortho and perspective + shift).
    for r in st["results"]:
        if r["kind"] == "reference" and r["pass"] == "beauty":
            got = _alpha_box(r["path"])
            assert max(abs(a - b) for a, b in zip(got, r["image_box"])) <= 0.02, (shape, r["name"], got, r["image_box"])
    # Albedo pass: the flat base colour, as display sRGB.
    alb = next(r for r in st["results"] if r["pass"] == "albedo" and r["name"] == "ref_ortho")
    img = np.asarray(Image.open(alb["path"]).convert("RGBA"), dtype=np.float64) / 255.0
    inside = img[..., 3] > 0.99
    mean = img[..., :3][inside].mean(axis=0)
    lin = np.array([0.6, 0.1, 0.05])
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    assert delta_e_srgb(mean, srgb) <= 2.0, (mean, srgb)
