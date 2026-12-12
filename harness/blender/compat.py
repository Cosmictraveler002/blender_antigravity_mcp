"""
Blender Version Compatibility
=============================
Supported range: Blender 3.6 LTS up to the 5.x series.

Two halves:

* Host side (plain Python): version range checks and a ``probe_blender`` call
  that asks the running Blender what it supports.
* Blender side: ``BLENDER_COMPAT_SNIPPET`` is bpy code that harness scripts
  prepend to get version-independent helpers. It discovers names at run time
  (enum items, socket names) instead of hard-coding them per version.

Known API differences this covers:

* Principled BSDF sockets renamed in 4.0 (``Specular`` -> ``Specular IOR Level``,
  ``Subsurface`` -> ``Subsurface Weight``, ``Emission`` -> ``Emission Color``, ...).
* EEVEE engine id: ``BLENDER_EEVEE`` (<= 4.1 and 5.x), ``BLENDER_EEVEE_NEXT`` (4.2 - 4.x).
* Grease Pencil object type: ``GPENCIL`` (< 4.3), ``GREASEPENCIL`` (>= 4.3).
* EEVEE sample setting ``taa_render_samples`` (all supported versions, checked anyway).
"""

import json
from typing import Any, Dict, Optional, Sequence, Tuple

MIN_SUPPORTED_VERSION: Tuple[int, int] = (3, 6)
MAX_TESTED_MAJOR: int = 5

# Canonical (4.0+) Principled BSDF input name -> names used across supported versions.
BSDF_INPUT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Base Color": ("Base Color",),
    "Metallic": ("Metallic",),
    "Roughness": ("Roughness",),
    "IOR": ("IOR",),
    "Alpha": ("Alpha",),
    "Normal": ("Normal",),
    "Specular IOR Level": ("Specular IOR Level", "Specular"),
    "Specular Tint": ("Specular Tint",),
    "Subsurface Weight": ("Subsurface Weight", "Subsurface"),
    "Subsurface Radius": ("Subsurface Radius",),
    "Transmission Weight": ("Transmission Weight", "Transmission"),
    "Coat Weight": ("Coat Weight", "Clearcoat"),
    "Coat Roughness": ("Coat Roughness", "Clearcoat Roughness"),
    "Sheen Weight": ("Sheen Weight", "Sheen"),
    "Sheen Tint": ("Sheen Tint",),
    "Emission Color": ("Emission Color", "Emission"),
    "Emission Strength": ("Emission Strength",),
    "Anisotropic": ("Anisotropic",),
}


def parse_version(version: Sequence[int]) -> Tuple[int, int, int]:
    v = tuple(int(x) for x in version)
    return (v + (0, 0, 0))[:3]  # type: ignore[return-value]


def version_support(version: Sequence[int]) -> Dict[str, Any]:
    """
    Classify a Blender version.

    Returns ``{"version": (M, m, p), "supported": bool, "status": str, "message": str}``
    where status is ``supported``, ``too_old`` or ``untested_newer``.
    Untested newer versions are allowed (``supported`` is True) with a warning.
    """
    v = parse_version(version)
    label = ".".join(str(x) for x in v)
    if v[:2] < MIN_SUPPORTED_VERSION:
        return {
            "version": v,
            "supported": False,
            "status": "too_old",
            "message": f"Blender {label} is older than the minimum supported "
                       f"{MIN_SUPPORTED_VERSION[0]}.{MIN_SUPPORTED_VERSION[1]}.",
        }
    if v[0] > MAX_TESTED_MAJOR:
        return {
            "version": v,
            "supported": True,
            "status": "untested_newer",
            "message": f"Blender {label} is newer than the tested range "
                       f"(up to {MAX_TESTED_MAJOR}.x); continuing, but report issues.",
        }
    return {"version": v, "supported": True, "status": "supported", "message": f"Blender {label} is supported."}


def bsdf_input_candidates(name: str) -> Tuple[str, ...]:
    """Socket names to try, in order, for a canonical Principled BSDF input name."""
    return BSDF_INPUT_ALIASES.get(name, (name,))


# ---------------------------------------------------------------------------
# Blender-side helpers (executed inside Blender). Keep names prefixed `_hc_`.
# ---------------------------------------------------------------------------

BLENDER_COMPAT_SNIPPET = (
    "import bpy as _hc_bpy\n"
    f"_HC_BSDF_ALIASES = {json.dumps(BSDF_INPUT_ALIASES)}\n"
    '''
def _hc_version():
    return tuple(_hc_bpy.app.version)

def _hc_bsdf_input(node, name):
    """Version-independent Principled BSDF input lookup (None if absent)."""
    for candidate in _HC_BSDF_ALIASES.get(name, [name]):
        sock = node.inputs.get(candidate)
        if sock is not None:
            return sock
    return None

def _hc_enum_values(owner, prop):
    """
    Identifiers an enum property accepts. Dynamic enums (view transform, look,
    display device, render engine) report placeholders through bl_rna in
    Blender 5.x (['NONE'], or only the built-in engine), so ask Blender itself:
    assigning an invalid value raises a TypeError listing the valid ones, and
    leaves the property unchanged.
    """
    import ast, re
    try:
        setattr(owner, prop, "__harness_probe__")
    except TypeError as e:
        m = re.search(r"not found in (\\(.*\\))", str(e))
        if m:
            try:
                vals = ast.literal_eval(m.group(1))
                vals = [vals] if isinstance(vals, str) else list(vals)
                if vals:
                    return vals
            except (ValueError, SyntaxError):
                pass
    except Exception:
        pass
    return [item.identifier for item in owner.bl_rna.properties[prop].enum_items]

def _hc_render_engines(scene=None):
    scene = scene or _hc_bpy.context.scene
    if scene is not None:
        return _hc_enum_values(scene.render, "engine")
    prop = _hc_bpy.types.RenderSettings.bl_rna.properties["engine"]
    return [item.identifier for item in prop.enum_items]

def _hc_eevee_engine():
    engines = _hc_render_engines()
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if candidate in engines:
            return candidate
    return None

def _hc_object_types():
    prop = _hc_bpy.types.Object.bl_rna.properties["type"]
    return [item.identifier for item in prop.enum_items]

def _hc_geometry_types():
    wanted = {"MESH", "CURVE", "CURVES", "SURFACE", "META", "FONT", "GPENCIL", "GREASEPENCIL", "POINTCLOUD", "VOLUME"}
    return [t for t in _hc_object_types() if t in wanted]

def _hc_view_transforms(scene=None):
    scene = scene or _hc_bpy.context.scene
    return _hc_enum_values(scene.view_settings, "view_transform")

def _hc_looks(scene=None):
    scene = scene or _hc_bpy.context.scene
    return _hc_enum_values(scene.view_settings, "look")
'''
)

_PROBE_CODE = BLENDER_COMPAT_SNIPPET + '''
import json as _hc_json
_hc_scene = _hc_bpy.context.scene
try:
    _hc_vts = _hc_view_transforms(_hc_scene)
except Exception:
    _hc_vts = []
print("__HARNESS_PROBE__" + _hc_json.dumps({
    "version": list(_hc_version()),
    "version_string": _hc_bpy.app.version_string,
    "engines": _hc_render_engines(),
    "eevee_engine": _hc_eevee_engine(),
    "geometry_types": _hc_geometry_types(),
    "view_transforms": _hc_vts,
    "current_engine": _hc_scene.render.engine,
    "background": bool(_hc_bpy.app.background),
}) + "__HARNESS_PROBE_END__")
'''


def parse_probe_output(stdout: str) -> Optional[Dict[str, Any]]:
    if "__HARNESS_PROBE__" not in stdout:
        return None
    payload = stdout.split("__HARNESS_PROBE__", 1)[1].split("__HARNESS_PROBE_END__", 1)[0]
    return json.loads(payload)


def probe_blender(host: Optional[str] = None, port: Optional[int] = None,
                  timeout: Optional[float] = None) -> Dict[str, Any]:
    """
    Ask the running Blender for its version and capabilities.

    Returns the probe dict plus a ``support`` entry from ``version_support``,
    or ``{"status": "error", ...}`` if Blender could not be reached.
    """
    from harness.blender.client import send_blender_code, get_stdout, is_error

    res = send_blender_code(_PROBE_CODE, host=host, port=port, timeout=timeout)
    if is_error(res):
        return res
    info = parse_probe_output(get_stdout(res))
    if info is None:
        return {"status": "error", "error_type": "protocol",
                "message": "Blender probe produced no output (stdout capture unavailable?)"}
    info["status"] = "success"
    info["support"] = version_support(info["version"])
    return info
