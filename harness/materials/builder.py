"""
Stage 2 orchestration: photo -> per-component materials
=======================================================

``build_materials(project)`` reads the Stage 1 outputs (reference image,
``reference_rgba.png``, ``geometry_design_doc.json`` with component masks, the
vision analysis) and writes:

* ``outputs/textures/<component>/{albedo,roughness,normal,height}.png`` for
  tiled bases, ``outputs/textures/<component>/decals/decal_<n>.png`` (RGBA)
* ``outputs/texture_requests/<component>/`` for tiles no AI made
* ``outputs/specs/material_manifest.json`` (schema 2)
* ``outputs/specs/material_layers_overlay.png`` (decals and tile squares)
* ``outputs/specs/apply_materials.py`` (run inside Blender to build them)

Settings (``project.yaml`` ``materials:``, all optional)::

    materials:
      texture_backend: auto      # auto | nano_banana | inhouse | manual
      library: true              # PolyHaven detail maps when the photo can't give them
      grey_card: [x, y, w, h]    # neutral patch in the reference image
      grey_card_reflectance: 0.18
      cylindrical_decals: false  # unwrap decals on vertical cylinders (default: on for bottles/cans/jars)
      uniform_below: 2.5         # micro-texture strength (L*) below which a base is flat

``auto``: user result > Nano Banana (with a key) > in-house tile, and a
request is written whenever no AI result was used. ``inhouse``: no AI, no
requests. ``manual``: no AI; requests always written.
"""

import json
import os
import shutil
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from harness import __version__
from harness.materials import nano_banana as NB
from harness.materials import surfaces as S
from harness.materials.photometry import white_balance
from harness.utils.color_math import (
    hex_to_rgb, linear_to_srgb_array, rgb_to_hex, srgb_to_linear,
)
from harness.utils import gemini_client

MANIFEST_SCHEMA = 2
# Parts seen through (lens elements, screens behind glass): reflections in them
# are not printed detail, so no decals or tiles are cut from them.
GLASS_WORDS = {"glass", "element", "window", "screen", "display", "visor", "mirror", "lcd", "evf", "optic", "optics"}
CYLINDER_TYPES = {"bottle", "can", "jar", "tube", "cylinder", "vessel", "cup", "mug", "tin"}


def _rel(path: str, start: str) -> str:
    return os.path.relpath(path, start).replace("\\", "/")


def _write_rgb(path: str, rgb_u8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))


def _write_gray(path: str, g_u8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, g_u8)


def _write_rgba(path: str, rgba_float: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    u8 = S.to_u8(rgba_float)
    cv2.imwrite(path, cv2.cvtColor(u8, cv2.COLOR_RGBA2BGRA))


def _load_json(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _vision_components(specs_dir: str) -> Dict[str, Dict[str, Any]]:
    doc = _load_json(os.path.join(specs_dir, "gemini_vision_analysis.json")) or \
        _load_json(os.path.join(specs_dir, "gemini_vision_analysis.fallback.json"))
    return {c.get("component_id"): c for c in doc.get("components", []) if c.get("component_id")}


def _write_tile(tile: Dict[str, Any], out_dir: str) -> Dict[str, str]:
    paths = {k: os.path.join(out_dir, f"{k}.png") for k in ("albedo", "roughness", "normal", "height")}
    _write_rgb(paths["albedo"], S.to_u8_srgb_from_linear(tile["albedo_linear"]))
    _write_gray(paths["roughness"], S.to_u8(tile["roughness"]))
    _write_rgb(paths["normal"], S.to_u8(tile["normal"]))
    height = S.height_from_albedo(tile["albedo_linear"])
    _write_gray(paths["height"], S.to_u8(height * 0.5 + 0.5))
    return paths


def build_materials(project, settings: Optional[Dict[str, Any]] = None,
                    _generate_image=None, library_engine=None) -> Dict[str, Any]:
    cfg = dict(getattr(project, "materials", {}) or {})
    cfg.update(settings or {})
    backend = str(cfg.get("texture_backend", "auto")).lower()
    use_library = bool(cfg.get("library", True))
    uniform_below = float(cfg.get("uniform_below", 2.5))
    cyl = cfg.get("cylindrical_decals")
    if cyl is None:
        cyl = bool(set(str(project.object_type).lower().replace("-", "_").split("_")) & CYLINDER_TYPES)

    specs = project.specs_dir
    outputs = project.outputs_dir
    tex_root = project.textures_dir
    req_root = os.path.join(outputs, "texture_requests")
    geom = _load_json(os.path.join(specs, "geometry_design_doc.json"))
    if not geom:
        raise FileNotFoundError(f"{os.path.join(specs, 'geometry_design_doc.json')} missing: run the analyze stage first")
    vision = _vision_components(specs)

    bgr = cv2.imread(project.reference_image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(project.reference_image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    alpha = None
    rgba_path = os.path.join(specs, "reference_rgba.png")
    if os.path.isfile(rgba_path):
        a = cv2.imread(rgba_path, cv2.IMREAD_UNCHANGED)
        if a is not None and a.ndim == 3 and a.shape[2] == 4 and a.shape[:2] == rgb.shape[:2]:
            alpha = a[..., 3].astype(np.float32) / 255.0
    wb = white_balance(rgb, alpha, cfg.get("grey_card"), cfg.get("grey_card_reflectance"))
    srgb, lin = wb["srgb"], wb["linear"]
    H, W = rgb.shape[:2]

    bw = (geom.get("overall_dimensions") or {}).get("bbox_pixels", [0, 0, W, H])[2]
    bu_per_px = 2.0 / max(1.0, float(bw))   # same scale as the geometry doc
    have_key = bool(gemini_client.api_key())
    overlay = (srgb * 255).astype(np.uint8).copy()

    library = None
    if use_library:
        if library_engine is not None:
            library = library_engine
        else:
            from harness.materials.pbr_engine import PBRMaterialEngine
            library = PBRMaterialEngine()

    comps_out: Dict[str, Any] = {}
    for cid, comp in (geom.get("components") or {}).items():
        v = vision.get(cid, {})
        words = [cid, comp.get("category"), comp.get("semantic_role"), v.get("category"),
                 v.get("pbr_material_keywords") or []]
        info = {"component_id": cid, "display_name": comp.get("display_name") or v.get("display_name"),
                "category": v.get("category") or comp.get("category"),
                "pbr_material_keywords": v.get("pbr_material_keywords") or []}
        name = "".join(p.capitalize() for p in cid.split("_")) + "Material"
        entry: Dict[str, Any] = {"material_name": name, "notes": [], "decals": [],
                                 "texture_request": None, "pending_user_texture": False}

        mask = None
        if comp.get("mask"):
            m = cv2.imread(os.path.join(specs, comp["mask"]), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape == (H, W):
                mask = m > 127
        if mask is None or mask.sum() < 64:
            hexv = v.get("color_hex") or comp.get("color_hex") or "#808080"
            try:
                s = hex_to_rgb(hexv)
            except (ValueError, TypeError):
                s = (0.5, 0.5, 0.5)
            entry.update({
                "source": "flat", "albedo_srgb": [round(c, 4) for c in s],
                "albedo_linear": [round(c, 4) for c in srgb_to_linear(s)], "hex": rgb_to_hex(s),
                "roughness": float(v.get("estimated_roughness", comp.get("estimated_roughness", 0.5))),
                "metallic": float(v.get("estimated_metallic", comp.get("estimated_metallic", 0.0))),
                "confidence": {"albedo": 0.1, "roughness": 0.1, "metallic": 0.1},
                "base": {"kind": "flat", "source": "analysis_hint", "maps": {}},
            })
            entry["notes"].append("no component mask: colour from the analysis hint, not measured")
            comps_out[cid] = entry
            continue

        obj_mask = alpha > 0.5 if alpha is not None else None
        meas, split = S.measure_and_split(srgb, lin, mask, words,
                                          roughness_prior=v.get("estimated_roughness"),
                                          metallic_prior=v.get("estimated_metallic"),
                                          object_mask=obj_mask)
        alb = meas["albedo"]
        rough = meas["roughness"]["roughness"]
        metal = meas["metallic"]["metallic"]
        target_lin = np.asarray(alb["albedo_linear"], dtype=np.float64)
        entry.update({
            "albedo_srgb": alb["albedo_srgb"], "albedo_linear": alb["albedo_linear"], "hex": alb["hex"],
            "roughness": rough, "metallic": metal,
            "confidence": {"albedo": alb["confidence"], "roughness": meas["roughness"]["confidence"],
                           "metallic": meas["metallic"]["confidence"]},
            "estimates": {"albedo": {k: v2 for k, v2 in alb.items() if k not in ("albedo_srgb", "albedo_linear", "hex")},
                          "roughness": meas["roughness"], "metallic": meas["metallic"],
                          "specular_fraction": meas["specular_fraction"]},
        })

        word_set = set()
        for w in words:
            for t in (w if isinstance(w, list) else [w]):
                word_set |= set(str(t or "").lower().replace("-", "_").replace(" ", "_").split("_"))
        is_glass = bool(word_set & GLASS_WORDS)
        if split.get("rejected_groups"):
            entry["notes"].append(f"{split['rejected_groups']} decal candidate(s) along the boundary with "
                                  "neighbouring parts ignored (mask leakage)")
        kind = S.classify_base(split["texture_strength"], uniform_below)
        if is_glass:
            kind = "flat"
            split["decal_groups"] = []
            entry["glass_like"] = True
            entry["notes"].append("glass-like part: reflections are not decals; flat base, see roughness/metallic")
        comp_dir = os.path.join(tex_root, cid)
        if os.path.isdir(comp_dir):
            shutil.rmtree(comp_dir)   # outputs of an earlier run; the stage rewrites all of them
        base: Dict[str, Any] = {"kind": kind, "source": "flat", "maps": {},
                                "texture_strength": split["texture_strength"]}

        # ── Decals ──
        ys, xs = np.nonzero(mask)
        for n, g in enumerate(split["decal_groups"]):
            d = S.extract_decal(srgb, g, mask, base_mask=split["base_mask"])
            rgba = d["rgba"]
            rectified = False
            if cyl:
                x0, y0, w, h = d["bbox_xywh"]
                cols = np.nonzero(mask[y0:y0 + h].any(axis=0))[0]
                if len(cols) > 2:
                    # Silhouette at the decal's rows, in crop coordinates.
                    rgba = S.unwrap_cylinder(rgba, float(cols.min()) - x0, float(cols.max()) - x0)
                    rectified = True
            path = os.path.join(comp_dir, "decals", f"decal_{n}.png")
            _write_rgba(path, rgba)
            entry["decals"].append({
                "id": f"{cid}_decal_{n}", "image": _rel(path, specs), "bbox_xywh": d["bbox_xywh"],
                "bbox_in_component": [round((d["bbox_xywh"][0] - xs.min()) / max(1, np.ptp(xs)), 4),
                                      round((d["bbox_xywh"][1] - ys.min()) / max(1, np.ptp(ys)), 4),
                                      round(d["bbox_xywh"][2] / max(1, np.ptp(xs)), 4),
                                      round(d["bbox_xywh"][3] / max(1, np.ptp(ys)), 4)],
                "coverage": d["coverage"], "mode": d["mode"], "uv_map": f"decal_{cid}_{n}",
                "cylindrical_unwrap": rectified,
            })
            x0, y0, w, h = d["bbox_xywh"]
            cv2.rectangle(overlay, (x0, y0), (x0 + w - 1, y0 + h - 1), (255, 0, 160), 1)

        # ── Base ──
        if kind == "tile":
            req_dir = os.path.join(req_root, cid)
            tile = None
            ext_path = NB.find_result(req_dir)
            if ext_path:
                img = cv2.imread(ext_path, cv2.IMREAD_COLOR)
                if img is not None:
                    chk = NB.check_external_tile(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), alb["albedo_srgb"])
                    base["external_check"] = chk
                    if chk["ok"]:
                        tile = NB.tile_from_external(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), target_lin, rough)
                        base["source"] = "user_texture"
                    else:
                        entry["notes"].append(f"{_rel(ext_path, outputs)} rejected: {'; '.join(chk['reasons'])}")
            inhouse = S.build_tile(lin, srgb, split["base_mask"] & ~meas["_specular_mask"], target_lin, rough)
            prompt = NB.tile_prompt(info, alb["hex"], rough)
            if inhouse is not None:
                x, y, s, _ = inhouse["source_square_xywh"]
                cv2.rectangle(overlay, (x, y), (x + s - 1, y + s - 1), (0, 220, 255), 1)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            crop_rgba = np.dstack([(srgb[y0:y1, x0:x1] * 255).astype(np.uint8),
                                   (mask[y0:y1, x0:x1] * 255).astype(np.uint8)])

            if tile is None and backend in ("auto", "nano_banana") and have_key:
                try:
                    os.makedirs(req_dir, exist_ok=True)
                    inp = os.path.join(req_dir, "input.png")
                    cv2.imwrite(inp, cv2.cvtColor(crop_rgba, cv2.COLOR_RGBA2BGRA))
                    gen = NB.generate_tile(prompt, inp, os.path.join(req_dir, "nano_banana.png"),
                                           _generate=_generate_image)
                    img = cv2.cvtColor(cv2.imread(gen["path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    chk = NB.check_external_tile(img, alb["albedo_srgb"])
                    base["external_check"] = chk
                    if chk["ok"]:
                        tile = NB.tile_from_external(img, target_lin, rough)
                        base["source"] = "nano_banana"
                        base["model"] = gen["meta"].get("model")
                    else:
                        entry["notes"].append(f"Nano Banana tile rejected: {'; '.join(chk['reasons'])}")
                except gemini_client.GeminiError as e:
                    entry["notes"].append(f"Nano Banana unavailable: {e}")

            if tile is None and inhouse is not None:
                tile = inhouse
                base["source"] = "alpha_tile"
                base["source_square_xywh"] = inhouse["source_square_xywh"]

            if base["source"] not in ("nano_banana", "user_texture") and backend != "inhouse":
                paths = NB.write_request(req_dir, info, prompt, crop_rgba, alb["hex"])
                entry["texture_request"] = _rel(req_dir, outputs)
                entry["pending_user_texture"] = tile is None
                base["request_files"] = {k: _rel(p, outputs) for k, p in paths.items()}

            if tile is not None:
                paths = _write_tile(tile, comp_dir)
                base["maps"] = {k: _rel(p, specs) for k, p in paths.items()}
                side = tile["albedo_linear"].shape[0]
                sq = inhouse["source_square_xywh"][2] if (inhouse and base["source"] == "alpha_tile") else None
                base["tile_size_px"] = int(side)
                # Real-world repeat: the photo patch's own size for in-house tiles; for AI/user tiles
                # assume the same physical scale as the largest clean patch (or 1/4 of the part).
                ref_px = sq or (inhouse["source_square_xywh"][2] if inhouse else max(8, int(np.ptp(xs) / 4)))
                base["tile_size_bu"] = round(float(ref_px) * bu_per_px, 5)
                base["seam"] = S.seam_delta_e(linear_to_srgb_array(tile["albedo_linear"]))
                mean = tile["albedo_linear"].reshape(-1, 3).mean(axis=0)
                base["albedo_mean_linear"] = [round(float(c), 4) for c in mean]
            else:
                base["kind"] = "flat"
                base["source"] = "flat"
                entry["notes"].append("textured surface but no clean patch large enough for a tile")
                if library is not None:
                    try:
                        det = library.resolve_detail_maps(info["pbr_material_keywords"] or [cid],
                                                          info["category"] or "", alb["albedo_srgb"],
                                                          os.path.join(comp_dir, "library"))
                    except Exception as e:  # network or decode trouble never stops the stage
                        det = None
                        entry["notes"].append(f"library lookup failed: {e}")
                    if det:
                        lib_dir = os.path.join(comp_dir, "library")
                        os.makedirs(lib_dir, exist_ok=True)
                        local = {}
                        for k, p in det["maps"].items():
                            dst = os.path.join(lib_dir, f"{k}{os.path.splitext(p)[1]}")
                            if os.path.abspath(p) != os.path.abspath(dst):
                                shutil.copyfile(p, dst)
                            local[k] = _rel(dst, specs)
                        det["maps"] = local
                        det["source"] = "library"
                        # Library scans have no known scale here: repeat about 4 times across the part.
                        det["tile_size_bu"] = round(float(np.ptp(xs)) * bu_per_px / 4.0, 5)
                        entry["detail"] = det

        entry["base"] = base
        coverage = sum(d["coverage"] for d in entry["decals"])
        if entry["decals"] and coverage >= 0.3:
            entry["source"] = "decal"
        elif entry.get("detail"):
            entry["source"] = "library"
        else:
            entry["source"] = base["source"]
        comps_out[cid] = entry

    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "framework_version": __version__,
        "source_image": os.path.basename(project.reference_image),
        "photometry": {k: wb[k] for k in ("method", "gains", "exposure", "notes")},
        "settings": {"texture_backend": backend, "library": use_library, "uniform_below": uniform_below,
                     "cylindrical_decals": bool(cyl), "nano_banana_key": have_key},
        "paths_relative_to": "this file's folder",
        "components": comps_out,
    }
    os.makedirs(specs, exist_ok=True)
    with open(os.path.join(specs, "material_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    cv2.imwrite(os.path.join(specs, "material_layers_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    from harness.materials.material_node_builder import build_material_script
    with open(os.path.join(specs, "apply_materials.py"), "w", encoding="utf-8") as f:
        f.write("# Run inside Blender (the harness sets HARNESS_MATERIAL_MANIFEST).\n")
        f.write(build_material_script(None))
    return manifest
