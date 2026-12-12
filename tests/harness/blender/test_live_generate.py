"""
Stage 3 acceptance in real Blender: after a "generate script" runs, the
finaliser tags the subject, sets the Standard view transform, applies the
manifest material and writes initial_render.png.

Works in a scene of its own (made current in the first window, then removed)
so the open file is left alone. Needs Blender on this machine (shared file
paths). Run with:  pytest -m blender
"""

import json
import os

import pytest

from harness.blender.client import get_stdout, is_error, send_blender_code
from harness.blender.compat import BLENDER_COMPAT_SNIPPET
from harness.blender.scene_contract import CONTRACT_CODE, SUMMARY_TAG, parse_tagged_json, prebuild_code
from harness.materials.material_node_builder import APPLIER_CODE

pytestmark = pytest.mark.blender

TEST = r'''
import bpy, json
OPTS = __OPTS__
wm = bpy.context.window_manager
win = wm.windows[0] if wm.windows else None
if win is None:
    print("__GENERATE_SKIP__no window to switch scenes in")
else:
    old_scene = win.scene
    scene = bpy.data.scenes.new("HarnessGenerateCheck")
    win.scene = scene
    made = []
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 4
        scene.render.resolution_x, scene.render.resolution_y = 96, 64
        scene.view_settings.view_transform = "Filmic" if "Filmic" in _hc_view_transforms(scene) else "AgX"
        __PREBUILD__
        # "Generate script": one cylinder (subject by name), one floor, one light.
        mesh = bpy.data.meshes.new("HarnessGenCan")
        import math
        n = 24
        verts = [(math.cos(2 * math.pi * i / n) * 0.3, math.sin(2 * math.pi * i / n) * 0.3, z)
                 for z in (0.0, 1.0) for i in range(n)]
        faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        mesh.from_pydata(verts, [], faces)
        can = bpy.data.objects.new("HarnessGenCan", mesh); scene.collection.objects.link(can); made.append(can)
        can["component_id"] = "swatch"
        fmesh = bpy.data.meshes.new("HarnessGenFloor")
        fmesh.from_pydata([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], [], [(0, 1, 2, 3)])
        floor = bpy.data.objects.new("HarnessGenStudioFloor", fmesh); scene.collection.objects.link(floor); made.append(floor)
        ld = bpy.data.lights.new("HarnessGenSun", "SUN")
        sun = bpy.data.objects.new("HarnessGenSun", ld); scene.collection.objects.link(sun); made.append(sun)
        harness_finalize_scene(OPTS)
        cam = bpy.data.objects.get("HarnessReferenceCamera")
        if cam is not None:
            made.append(cam)
        print("__ROLES__" + json.dumps({o.name: o.get("harness_role") for o in made}))
    finally:
        win.scene = old_scene
        for o in made:
            data = o.data
            bpy.data.objects.remove(o)
            if data is not None and data.users == 0:
                for coll in (bpy.data.meshes, bpy.data.lights, bpy.data.cameras):
                    if data.name in coll and coll[data.name] == data:
                        coll.remove(data)
                        break
        for m in [m for m in bpy.data.materials if m.name.startswith("HarnessGenSwatch") and m.users == 0]:
            bpy.data.materials.remove(m)
        bpy.data.scenes.remove(scene)
'''


def test_finaliser_in_real_blender(tmp_path):
    manifest = tmp_path / "material_manifest.json"
    manifest.write_text(json.dumps({"schema_version": 2, "components": {"swatch": {
        "material_name": "HarnessGenSwatch", "albedo_linear": [0.6, 0.1, 0.05], "roughness": 0.4,
        "metallic": 0.0, "base": {"kind": "flat", "maps": {}}, "decals": [], "source": "flat"}}}),
        encoding="utf-8")
    render = str(tmp_path / "initial_render.png").replace("\\", "/")
    opts = {"run_id": "live-check", "view_transform": "Standard", "padding": 1.25,
            "material_manifest": str(manifest), "render_path": render}
    prebuild = prebuild_code("live-check").strip().replace("\n", "\n        ")
    code = (BLENDER_COMPAT_SNIPPET + APPLIER_CODE + CONTRACT_CODE
            + TEST.replace("__OPTS__", json.dumps(opts)).replace("__PREBUILD__", prebuild))
    res = send_blender_code(code, timeout=600)
    assert not is_error(res), res
    out = get_stdout(res)
    if "__GENERATE_SKIP__" in out:
        pytest.skip(out.split("__GENERATE_SKIP__", 1)[1].splitlines()[0])
    summary = parse_tagged_json(out, SUMMARY_TAG)
    roles = json.loads(out.split("__ROLES__", 1)[1].splitlines()[0])

    assert os.path.isfile(render) and summary["render"]["written"]
    assert summary["view_transform"] == "Standard"
    assert summary["color_management"]["after"]["look"] == "None"
    assert roles == {"HarnessGenCan": "subject", "HarnessGenStudioFloor": "backdrop", "HarnessGenSun": "light",
                     "HarnessReferenceCamera": "camera"}
    assert summary["components"] == {"swatch": ["HarnessGenCan"]}
    assert summary["materials"]["assigned"]["HarnessGenCan"].startswith("HarnessGenSwatch")
    assert summary["camera"]["source"] == "harness_front"
