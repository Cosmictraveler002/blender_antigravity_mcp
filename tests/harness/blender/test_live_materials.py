"""
Stage 2 acceptance in real Blender: each material from a manifest, on a plane
lit by a uniform white world, renders to its measured ``albedo_srgb`` within
ΔE00 <= 2 under the Standard view transform.

Why this works: a Lambertian surface under uniform radiance L reflects
albedo * L, so with L = 1 the linear pixel equals the linear albedo and the
Standard transform turns it back into display sRGB. Specular is switched off
for the measurement. Needs Blender on this machine (shared file paths).
Run with:  pytest -m blender
"""

import json
import os

import numpy as np
import pytest
from PIL import Image

from harness.blender.client import get_stdout, is_error, send_blender_code
from harness.materials.material_node_builder import build_material_script
from harness.utils.color_math import delta_e_srgb

pytestmark = pytest.mark.blender


def _manifest(tmp_path, colours):
    comps = {}
    for i, srgb in enumerate(colours):
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
        comps[f"swatch_{i}"] = {"material_name": f"Swatch{i}", "albedo_srgb": list(srgb), "albedo_linear": lin,
                                "roughness": 0.5, "metallic": 0.0, "base": {"kind": "flat", "maps": {}},
                                "decals": [], "source": "flat"}
    path = tmp_path / "material_manifest.json"
    path.write_text(json.dumps({"schema_version": 2, "components": comps}), encoding="utf-8")
    return str(path)


RENDER = r'''
import bpy, json
MANIFEST = __MANIFEST__
OUT = __OUT__
# A scene of our own: never reset the file (that would unload the MCP add-on).
scene = bpy.data.scenes.new("HarnessMaterialCheck")
scene.render.engine = "CYCLES"
scene.cycles.samples = 64
scene.cycles.use_denoising = False
scene.render.resolution_x = scene.render.resolution_y = 64
scene.view_settings.view_transform = "Standard"
try:
    scene.view_settings.look = "None"
except TypeError:
    pass
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
world = bpy.data.worlds.new("HarnessMaterialCheckWorld"); scene.world = world; world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (1, 1, 1, 1); bg.inputs["Strength"].default_value = 1.0
cam_data = bpy.data.cameras.new("HarnessMaterialCheckCam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = 1.0
cam = bpy.data.objects.new("HarnessMaterialCheckCam", cam_data); scene.collection.objects.link(cam)
cam.location = (0, 0, 2); scene.camera = cam
mesh = bpy.data.meshes.new("HarnessMaterialCheckPlane")
mesh.from_pydata([(-2, -2, 0), (2, -2, 0), (2, 2, 0), (-2, 2, 0)], [], [(0, 1, 2, 3)])
mesh.uv_layers.new(name="UVMap")
with open(MANIFEST) as f:
    comps = json.load(f)["components"]
results = {}
try:
    for cid in comps:
        plane = bpy.data.objects.new("HarnessMaterialCheckPlane", mesh)
        scene.collection.objects.link(plane)
        plane["component_id"] = cid
        mesh.materials.clear()
        apply_material_manifest(MANIFEST, objects=[plane], build_unassigned=False)
        b = next(n for n in mesh.materials[0].node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
        _hc_bsdf_input(b, "Specular IOR Level").default_value = 0.0
        scene.render.filepath = OUT + cid + ".png"
        bpy.ops.render.render(write_still=True, scene=scene.name)
        results[cid] = scene.render.filepath
        bpy.data.objects.remove(plane)
finally:
    bpy.data.scenes.remove(scene)
print("__RENDERS__" + json.dumps(results))
'''


def test_flat_materials_render_to_measured_albedo(tmp_path):
    colours = [(0.18, 0.17, 0.18), (0.51, 0.50, 0.51), (0.80, 0.25, 0.10), (0.10, 0.35, 0.70)]
    manifest = _manifest(tmp_path, colours)
    code = build_material_script(apply=False) + RENDER.replace("__MANIFEST__", json.dumps(manifest)) \
        .replace("__OUT__", json.dumps(str(tmp_path) + os.sep))
    res = send_blender_code(code, timeout=600)
    assert not is_error(res), res
    out = get_stdout(res)
    renders = json.loads(out.split("__RENDERS__", 1)[1].splitlines()[0])
    for i, srgb in enumerate(colours):
        img = np.asarray(Image.open(renders[f"swatch_{i}"]).convert("RGB"), dtype=np.float64) / 255.0
        mean = img[16:48, 16:48].reshape(-1, 3).mean(axis=0)
        assert delta_e_srgb(mean, srgb) <= 2.0, (i, mean, srgb)
