"""
Scene contract (Stage 3)
========================
What the harness does in Blender around a project's generate script, so later
stages read a known scene instead of guessing:

1. ``prebuild_code(run_id)``: before the script runs, every object in the file
   gets the custom property ``harness_preexisting = run_id``. Objects without
   it afterwards were made by the script.
2. ``finalize_code(options)``: after the script runs:

   * **Tags.** Every object the script made gets ``harness_role``, one of
     ``subject``, ``backdrop``, ``camera``, ``light``, ``helper``. A role the
     script set itself is kept. Otherwise: cameras and lights by type;
     render-visible geometry is ``backdrop`` when its name says so
     (``StudioFloor``, ``backdrop.001``) and ``subject`` otherwise; anything
     else (empties, hidden geometry) is ``helper``. Objects that existed
     before keep their tags and are reported.
   * **Colour management.** View transform from the project's render settings
     (default Standard), look None, exposure 0, gamma 1, no curves.
   * **Materials.** ``material_manifest.json`` (schema 2) applied to the
     subjects with the Stage 2 builder. Subjects are matched to components by
     their ``component_id`` property, else by name; the match is written back
     as ``component_id`` so later stages don't match again.
   * **Camera.** ``generate.camera`` from ``project.yaml``, else the camera
     matched to the primary reference image (Stage 4.4: direction from
     ``reference_cameras`` or the rim estimate, placed so the subjects cover
     the reference mask's box; rendered at the reference's aspect), else the
     scene camera, else a front orthographic camera framed on the subjects.
   * **Render.** ``initial_render.png`` (PNG, RGBA), with the scene's file
     path, format and camera restored afterwards.

   It prints one JSON summary line prefixed with ``__GENERATE__``.

Only the options dict (paths and switches) is pasted into the code; nothing
from the analysis.
"""

import json
from typing import Any, Dict, Optional

from harness.blender.compat import BLENDER_COMPAT_SNIPPET
from harness.materials.material_node_builder import APPLIER_CODE

ROLES = ("subject", "backdrop", "camera", "light", "helper")
PREBUILD_TAG = "__PREBUILD__"
SUMMARY_TAG = "__GENERATE__"

PREBUILD_CODE = r'''
import bpy, json
_n = 0
for _obj in bpy.data.objects:
    _obj["harness_preexisting"] = __RUN_ID__
    _n += 1
print("__PREBUILD__" + json.dumps({"run_id": __RUN_ID__, "existing": _n}))
'''

CONTRACT_CODE = r'''
import bpy, json, math, os, re

_SC_ROLES = ("subject", "backdrop", "camera", "light", "helper")
_SC_BACKDROP = {"backdrop", "floor", "ground", "wall", "table", "studio", "cyclorama", "sweep"}
_SC_MARK = "harness_preexisting"
_SC_GEOMETRY = {"MESH", "CURVE", "CURVES", "SURFACE", "META", "FONT", "GPENCIL", "GREASEPENCIL",
                "POINTCLOUD", "VOLUME"}

def _sc_words(name):
    return {w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", str(name))}

def _sc_is_backdrop(name):
    return bool(_SC_BACKDROP & _sc_words(name))

def _sc_geometry_types():
    try:
        return set(_hc_geometry_types()) or _SC_GEOMETRY
    except Exception:
        return _SC_GEOMETRY

def _sc_default_role(obj, geometry):
    if obj.type == "CAMERA":
        return "camera"
    if obj.type == "LIGHT":
        return "light"
    if obj.type in geometry and not obj.hide_render:
        return "backdrop" if _sc_is_backdrop(obj.name) else "subject"
    return "helper"

def harness_tag_objects(run_id, scene):
    geometry = _sc_geometry_types()
    in_scene = {o.name for o in scene.objects}
    out = {"objects": {}, "preexisting": [], "invalid_roles": []}
    for obj in list(bpy.data.objects):
        pre = obj.get(_SC_MARK) == run_id
        if obj.get(_SC_MARK) is not None:
            del obj[_SC_MARK]
        if obj.name not in in_scene:
            continue
        if pre:
            out["preexisting"].append(obj.name)
            continue
        role, source = obj.get("harness_role"), "script"
        if role not in _SC_ROLES:
            if role is not None:
                out["invalid_roles"].append({"object": obj.name, "role": str(role)})
            role, source = _sc_default_role(obj, geometry), "harness"
            obj["harness_role"] = role
        out["objects"][obj.name] = {"role": role, "role_source": source, "type": obj.type}
    return out

def harness_colour_management(scene, view_transform):
    vs = scene.view_settings
    before = {"view_transform": vs.view_transform, "look": vs.look,
              "exposure": float(vs.exposure), "gamma": float(vs.gamma)}
    available = _hc_view_transforms(scene)
    if view_transform not in available:
        raise ValueError(f"view transform '{view_transform}' not in this Blender: {available}")
    vs.view_transform = view_transform
    try:
        vs.look = "None"
    except TypeError:
        pass
    vs.exposure = 0.0
    vs.gamma = 1.0
    try:
        vs.use_curve_mapping = False
    except AttributeError:
        pass
    after = {"view_transform": vs.view_transform, "look": vs.look,
             "exposure": float(vs.exposure), "gamma": float(vs.gamma)}
    return {"before": before, "after": after}

def _sc_world_bbox(objs):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for o in objs:
        ev = o.evaluated_get(depsgraph)
        m = ev.matrix_world
        for c in ev.bound_box:
            for i in range(3):
                v = m[i][0] * c[0] + m[i][1] * c[1] + m[i][2] * c[2] + m[i][3]
                lo[i] = min(lo[i], v)
                hi[i] = max(hi[i], v)
    if lo[0] == math.inf:
        return None
    return lo, hi

def _sc_camera_object(scene, name):
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "CAMERA":
        data = bpy.data.cameras.new(name)
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
    elif obj.name not in {o.name for o in scene.objects}:
        scene.collection.objects.link(obj)     # left over in another scene
    obj["harness_role"] = "camera"
    return obj

def harness_front_camera(scene, subjects, padding, name="HarnessReferenceCamera"):
    box = _sc_world_bbox(subjects)
    if box is None:
        raise ValueError("no subject objects to frame")
    lo, hi = box
    w, d, h = (hi[0] - lo[0]), (hi[1] - lo[1]), (hi[2] - lo[2])
    r = scene.render
    aspect = (r.resolution_x * r.pixel_aspect_x) / max(1e-9, r.resolution_y * r.pixel_aspect_y)
    size = max(w, h * aspect, 1e-6) * padding
    reach = max(w, d, h, 1e-6)
    obj = _sc_camera_object(scene, name)
    cam = obj.data
    cam.type = "ORTHO"
    cam.sensor_fit = "HORIZONTAL"
    cam.ortho_scale = size
    cam.clip_start = reach * 0.01
    cam.clip_end = reach * 3.0 + d
    # Looking along +Y (front view, Blender's -Y side), +Z up.
    obj.location = ((lo[0] + hi[0]) / 2, lo[1] - reach, (lo[2] + hi[2]) / 2)
    obj.rotation_euler = (math.pi / 2, 0.0, 0.0)
    return obj, {"bbox_min": lo, "bbox_max": hi, "ortho_scale": size}

def harness_matched_camera(scene, subjects, spec, name="HarnessReferenceCamera"):
    """Camera placing the subjects on the reference image's mask box (Stage 4.4)."""
    c = harness_reference_camera(harness_subject_points(scene, subjects), spec)
    obj = _sc_camera_object(scene, name)
    harness_apply_camera(obj, c)
    obj["harness_reference_view"] = spec.get("name", "primary")
    return obj, {"view": spec.get("name", "primary"), "azimuth": spec["azimuth"], "elevation": spec["elevation"],
                 "box_error": c["box_error"], "reference_source": spec.get("source")}

def harness_render_still(scene, camera, path, size=None):
    r = scene.render
    saved = (r.filepath, r.image_settings.file_format, r.image_settings.color_mode, scene.camera)
    saved_size = (r.resolution_x, r.resolution_y, r.resolution_percentage)
    try:
        if size:
            r.resolution_x, r.resolution_y, r.resolution_percentage = int(size[0]), int(size[1]), 100
        r.filepath = path
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        scene.camera = camera
        bpy.ops.render.render(write_still=True)
    finally:
        r.filepath, r.image_settings.file_format, r.image_settings.color_mode, scene.camera = saved
        r.resolution_x, r.resolution_y, r.resolution_percentage = saved_size
    return os.path.isfile(path)

def harness_finalize_scene(opts):
    scene = bpy.context.scene
    summary = {"run_id": opts["run_id"], "blender_version": list(_hc_version()), "warnings": []}
    tags = harness_tag_objects(opts["run_id"], scene)
    summary.update(tags)
    if tags["preexisting"]:
        summary["warnings"].append(
            f"{len(tags['preexisting'])} object(s) were in the scene before the script ran and kept their tags; "
            "clear the scene in the generate script if they are not part of the model")
    subjects = [o for o in scene.objects if o.get("harness_role") == "subject"]
    summary["subjects"] = [o.name for o in subjects]
    if not subjects:
        summary["warnings"].append("no subject objects after the generate script")

    if opts.get("color_management", True):
        summary["color_management"] = harness_colour_management(scene, opts.get("view_transform") or "Standard")

    manifest_path = opts.get("material_manifest")
    comps = {}
    if opts.get("apply_materials", True) and manifest_path and os.path.isfile(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("schema_version") == 2:
            comps = manifest.get("components") or {}
            summary["materials"] = apply_material_manifest(manifest_path, objects=subjects, build_unassigned=False)
        else:
            summary["warnings"].append(
                f"material manifest schema {manifest.get('schema_version')!r} is not 2; materials not applied "
                "(re-run the materials stage)")
    elif opts.get("apply_materials", True):
        summary["warnings"].append("no material_manifest.json; project materials kept")

    component_map, unmatched = {}, []
    for o in subjects:
        cid = _mb_component_for(o, comps) if comps else o.get("component_id")
        if cid:
            o["component_id"] = cid
            component_map.setdefault(cid, []).append(o.name)
            summary["objects"].setdefault(o.name, {})["component_id"] = cid
        else:
            unmatched.append(o.name)
    summary["components"] = component_map
    summary["unmatched_subjects"] = unmatched

    cam_name = opts.get("camera")
    ref = opts.get("reference_camera")
    size = None
    if cam_name:
        cam = bpy.data.objects.get(cam_name)
        if cam is None or cam.type != "CAMERA":
            raise ValueError(f"generate.camera '{cam_name}' is not a camera in the scene")
        camera, cam_info = cam, {"source": "project_yaml"}
    elif ref and subjects:
        camera, cam_info = harness_matched_camera(scene, subjects, ref)
        cam_info["source"] = "reference"
        size = ref["render_size"]
    elif scene.camera is not None:
        camera, cam_info = scene.camera, {"source": "scene"}
    else:
        camera, cam_info = harness_front_camera(scene, subjects, float(opts.get("padding", 1.25)))
        cam_info["source"] = "harness_front"
    cam_info.update({"name": camera.name, "type": camera.data.type})
    summary["camera"] = cam_info

    if opts.get("render_path"):
        ok = harness_render_still(scene, camera, opts["render_path"], size)
        summary["render"] = {"path": opts["render_path"], "written": ok,
                             "resolution": list(size) if size else [scene.render.resolution_x,
                                                                    scene.render.resolution_y],
                             "engine": scene.render.engine}
    summary["view_transform"] = scene.view_settings.view_transform
    print("__GENERATE__" + json.dumps(summary))
    return summary
'''


def prebuild_code(run_id: str) -> str:
    """bpy code that marks every existing object with ``run_id``."""
    return PREBUILD_CODE.replace("__RUN_ID__", json.dumps(run_id))


def finalize_code(options: Dict[str, Any]) -> str:
    """bpy code that tags, sets colour management, applies materials and renders (see module doc)."""
    if not options.get("run_id"):
        raise ValueError("finalize_code needs options['run_id']")
    from harness.capture.blender_code import capture_library_code
    return (capture_library_code() + APPLIER_CODE + CONTRACT_CODE
            + f"\nharness_finalize_scene(json.loads({json.dumps(json.dumps(options))}))\n")


def parse_tagged_json(stdout: str, tag: str) -> Optional[Dict[str, Any]]:
    """The JSON object printed after ``tag`` on one line (None if absent)."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(tag):
            return json.loads(line[len(tag):])
    return None
