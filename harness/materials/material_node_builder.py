"""
Blender material builder (Stage 2D)
===================================

``build_material_script(manifest_path)`` returns bpy code that reads
``material_manifest.json`` (schema 2) inside Blender and builds one material
per component:

    Base (flat colour, or tile albedo normalised to the measured colour)
      -> Decal layers (Mix, factor = decal alpha, one UV map per decal)
      -> Principled BSDF  (roughness map or value, metallic, normal / bump)

Rules:
* Values come from the JSON file at run time; nothing from the analysis is
  pasted into code.
* Sockets are found by name **and type** (the Mix node has three "A" inputs),
  Principled inputs through the Stage 0 compat aliases; tested names exist on
  3.6 LTS, 4.2 LTS and 5.x.
* Colour images are tagged sRGB, data images (roughness, normal, height) as
  non-colour data, whatever the colour-space name is called in that build.
* Meshes without UVs get box projection in object space with the tile's
  real-world size, and a Bump node from the height map instead of a
  tangent-space normal map (which needs UVs).
* Decals need a UV map named as in the manifest (``decal_<component>_<n>``),
  made by the generator when it places the decal; layers whose UV map is
  missing are skipped and reported.

Objects are matched to components by the custom property ``component_id``,
else by name (``lens_barrel``, ``Lens_Barrel.001`` and ``lens barrel`` all
match ``lens_barrel``). The script prints a JSON summary line prefixed with
``__MATERIALS__``.
"""

import json
from typing import Optional

from harness.blender.compat import BLENDER_COMPAT_SNIPPET

APPLIER_CODE = r'''
import bpy, json, os, re

def _mb_norm(name):
    name = re.sub(r"\.\d{3}$", "", str(name))
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

def _mb_sock(sockets, name, type_=None):
    found = None
    for s in sockets:
        if s.name == name and (type_ is None or s.type == type_):
            if getattr(s, "enabled", True):
                return s
            found = found or s
    return found

def _mb_colorspace(img, data):
    names = ("Non-Color", "Generic Data", "Raw", "Linear") if data else ("sRGB", "sRGB 2.1")
    for n in names:
        try:
            img.colorspace_settings.name = n
            return n
        except TypeError:
            continue
    return None

def _mb_image(path, data):
    img = bpy.data.images.load(path, check_existing=True)
    _mb_colorspace(img, data)
    if not data:
        try:
            img.alpha_mode = "STRAIGHT"
        except Exception:
            pass
    return img

def _mb_tex(nodes, links, path, data, vector, loc, box=False, clip=False):
    t = nodes.new("ShaderNodeTexImage")
    t.location = loc
    t.image = _mb_image(path, data)
    if box:
        t.projection = "BOX"
        t.projection_blend = 0.2
    if clip:
        t.extension = "CLIP"
    links.new(vector, t.inputs["Vector"])
    return t

def _mb_mix(nodes, links, a, b, fac, loc):
    m = nodes.new("ShaderNodeMix")
    m.data_type = "RGBA"
    m.blend_type = "MIX"
    m.location = loc
    links.new(fac, _mb_sock(m.inputs, "Factor", "VALUE"))
    links.new(a, _mb_sock(m.inputs, "A", "RGBA"))
    links.new(b, _mb_sock(m.inputs, "B", "RGBA"))
    return _mb_sock(m.outputs, "Result", "RGBA")

def _mb_abs(base_dir, rel):
    if not rel:
        return None
    p = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(base_dir, rel))
    return p if os.path.isfile(p) else None

def build_material(cid, spec, base_dir, obj=None):
    has_uv = bool(obj is not None and getattr(obj.data, "uv_layers", None) and len(obj.data.uv_layers))
    suffix = "" if has_uv or obj is None else "_box"
    name = (spec.get("material_name") or cid) + suffix
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    report = {"material": name, "uv": has_uv, "layers": [], "skipped": []}

    out = nodes.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    lin = list(spec.get("albedo_linear") or [0.5, 0.5, 0.5])[:3]
    _hc_bsdf_input(bsdf, "Base Color").default_value = (lin[0], lin[1], lin[2], 1.0)
    _hc_bsdf_input(bsdf, "Roughness").default_value = float(spec.get("roughness", 0.5))
    _hc_bsdf_input(bsdf, "Metallic").default_value = float(spec.get("metallic", 0.0))

    coord = nodes.new("ShaderNodeTexCoord"); coord.location = (-1100, 0)
    mapping = nodes.new("ShaderNodeMapping"); mapping.location = (-900, 0)
    base = spec.get("base") or {}
    tile_bu = base.get("tile_size_bu") or (spec.get("detail") or {}).get("tile_size_bu")
    if has_uv:
        links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        rep = 1.0
        if tile_bu and obj is not None:
            rep = max(1.0, max(obj.dimensions) / float(tile_bu))
        mapping.inputs["Scale"].default_value = (rep, rep, rep)
    else:
        links.new(coord.outputs["Object"], mapping.inputs["Vector"])
        s = 1.0 / float(tile_bu) if tile_bu else 1.0
        mapping.inputs["Scale"].default_value = (s, s, s)
    vec = mapping.outputs["Vector"]
    box = not has_uv

    colour = None
    maps = base.get("maps") or {}
    detail = (spec.get("detail") or {}).get("maps") or {}
    p = _mb_abs(base_dir, maps.get("albedo"))
    if p:
        t = _mb_tex(nodes, links, p, False, vec, (-600, 300), box=box)
        colour = t.outputs["Color"]
        report["layers"].append("base_albedo")
    rough_path = _mb_abs(base_dir, maps.get("roughness")) or _mb_abs(base_dir, detail.get("roughness"))
    if rough_path:
        t = _mb_tex(nodes, links, rough_path, True, vec, (-600, 0), box=box)
        links.new(t.outputs["Color"], _hc_bsdf_input(bsdf, "Roughness"))
        report["layers"].append("roughness_map")
    normal_path = _mb_abs(base_dir, maps.get("normal")) or _mb_abs(base_dir, detail.get("normal"))
    height_path = _mb_abs(base_dir, maps.get("height"))
    if has_uv and normal_path:
        t = _mb_tex(nodes, links, normal_path, True, vec, (-600, -300))
        nm = nodes.new("ShaderNodeNormalMap"); nm.location = (300, -300)
        nm.space = "TANGENT"
        try:
            nm.uv_map = obj.data.uv_layers.active.name
        except Exception:
            pass
        links.new(t.outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs["Normal"], _hc_bsdf_input(bsdf, "Normal"))
        report["layers"].append("normal_map")
    elif height_path:
        t = _mb_tex(nodes, links, height_path, True, vec, (-600, -300), box=box)
        bump = nodes.new("ShaderNodeBump"); bump.location = (300, -300)
        bump.inputs["Strength"].default_value = 0.3
        links.new(t.outputs["Color"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], _hc_bsdf_input(bsdf, "Normal"))
        report["layers"].append("bump_from_height")

    y = 600
    for d in spec.get("decals") or []:
        path = _mb_abs(base_dir, d.get("image"))
        uv_name = d.get("uv_map")
        if not path:
            report["skipped"].append({"decal": d.get("id"), "reason": "image missing"}); continue
        if obj is None or not has_uv or obj.data.uv_layers.get(uv_name) is None:
            report["skipped"].append({"decal": d.get("id"), "reason": f"no UV map '{uv_name}'"}); continue
        uv = nodes.new("ShaderNodeUVMap"); uv.location = (-900, y)
        uv.uv_map = uv_name
        t = _mb_tex(nodes, links, path, False, uv.outputs["UV"], (-600, y), clip=True)
        if colour is None:
            rgb = nodes.new("ShaderNodeRGB"); rgb.location = (-600, y + 200)
            rgb.outputs[0].default_value = (lin[0], lin[1], lin[2], 1.0)
            colour = rgb.outputs[0]
        colour = _mb_mix(nodes, links, colour, t.outputs["Color"], t.outputs["Alpha"], (200, y))
        report["layers"].append(f"decal:{d.get('id')}")
        y += 300
    if colour is not None:
        links.new(colour, _hc_bsdf_input(bsdf, "Base Color"))
    return mat, report

def _mb_component_for(obj, comps):
    cid = obj.get("component_id") if hasattr(obj, "get") else None
    if cid in comps:
        return cid
    n = _mb_norm(obj.name)
    if n in comps:
        return n
    best = None
    for c in comps:
        if n.startswith(c + "_") or n.endswith("_" + c) or ("_" + c + "_") in ("_" + n + "_"):
            if best is None or len(c) > len(best):
                best = c
    return best

def apply_material_manifest(manifest_path, objects=None, build_unassigned=True):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    comps = manifest.get("components") or {}
    base_dir = os.path.dirname(os.path.abspath(manifest_path))
    summary = {"assigned": {}, "unmatched_objects": [], "materials": {}}
    used = set()
    for obj in (objects or list(bpy.data.objects)):
        if obj.type != "MESH":
            continue
        cid = _mb_component_for(obj, comps)
        if cid is None:
            summary["unmatched_objects"].append(obj.name); continue
        mat, rep = build_material(cid, comps[cid], base_dir, obj)
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
        summary["assigned"][obj.name] = mat.name
        summary["materials"][mat.name] = rep
        used.add(cid)
    if build_unassigned:
        for cid, spec in comps.items():
            if cid not in used:
                mat, rep = build_material(cid, spec, base_dir, None)
                summary["materials"].setdefault(mat.name, rep)
    print("__MATERIALS__" + json.dumps(summary))
    return summary
'''


def build_material_script(manifest_path: Optional[str] = None, apply: bool = True) -> str:
    """
    bpy code that defines ``build_material`` / ``apply_material_manifest`` and,
    when ``apply`` is set, applies the manifest (path given here, or from the
    ``HARNESS_MATERIAL_MANIFEST`` environment variable inside Blender).
    """
    code = BLENDER_COMPAT_SNIPPET + APPLIER_CODE
    if apply:
        path_expr = json.dumps(manifest_path) if manifest_path else 'os.environ["HARNESS_MATERIAL_MANIFEST"]'
        code += f"\napply_material_manifest({path_expr})\n"
    return code
