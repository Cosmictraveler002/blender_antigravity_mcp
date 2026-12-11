"""
Gemini Vision Semantic Analyzer
===============================
Extracts semantic descriptors from the reference image:
  - Components with a coarse box each (``box_2d`` = [ymin, xmin, ymax, xmax]
    in 0..1000), categories, finishes, roughness/metallic estimates
  - PBR search keywords, typography and labels, lighting

Sources, in order:
  1. An existing ``gemini_vision_analysis.json`` written by the API or by an
     agent (``decomposition_mode`` "gemini_api" / "multimodal_agent").
  2. The Gemini API (structured output, key in a header) when
     GEMINI_API_KEY / GOOGLE_API_KEY is set. Responses are validated.
  3. A classical CV fallback. It is returned with ``is_fallback: true`` and
     the caller writes it to ``gemini_vision_analysis.fallback.json``, never
     over the real analysis file.
"""

import os
import sys
import json
import re
from typing import Dict, Any, Optional, List

import cv2
import numpy as np

from harness.utils.optical_material_math import (
    estimate_physical_roughness, estimate_physical_metallic
)
from harness.utils import gemini_client


BOX_2D_SCHEMA = {
    "type": "array",
    "description": "Tight box around the component: [ymin, xmin, ymax, xmax], integers 0..1000 relative to the image",
    "items": {"type": "integer"},
    "minItems": 4,
    "maxItems": 4,
}

GEMINI_ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "object_summary": {"type": "string"},
        "object_type": {"type": "string", "description": "Short lowercase noun, e.g. camera, bottle, can, mug"},
        "components": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "component_id": {"type": "string", "description": "snake_case, unique"},
                    "display_name": {"type": "string"},
                    "category": {"type": "string"},
                    "sub_category": {"type": "string"},
                    "visual_description": {"type": "string"},
                    "box_2d": BOX_2D_SCHEMA,
                    "pbr_material_keywords": {"type": "array", "items": {"type": "string"}},
                    "color_hex": {"type": "string", "description": "#RRGGBB as seen in the image"},
                    "estimated_roughness": {"type": "number"},
                    "estimated_metallic": {"type": "number"},
                    "normal_intensity": {"type": "number"}
                },
                "required": ["component_id", "category", "box_2d", "pbr_material_keywords", "color_hex"]
            }
        },
        "typography_and_labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "target_component": {"type": "string"},
                    "box_2d": BOX_2D_SCHEMA,
                    "placement": {"type": "string"},
                    "orientation": {"type": "string"},
                    "font_style": {"type": "string"},
                    "color_hex": {"type": "string"},
                    "application_method": {"type": "string"}
                },
                "required": ["text", "target_component", "font_style"]
            }
        },
        "lighting_and_environment": {
            "type": "object",
            "properties": {
                "recommended_hdri_type": {"type": "string"},
                "recommended_hdri_keywords": {"type": "array", "items": {"type": "string"}},
                "key_light_direction": {"type": "string"}
            }
        }
    },
    "required": ["object_summary", "object_type", "components", "typography_and_labels"]
}

VISION_PROMPT = (
    "Analyze this product reference image for 3D reconstruction in Blender. "
    "List every visually distinct physical component (body, grip, lens barrel, glass, screen, "
    "cap, label, buttons grouped where small). For each give a tight box_2d "
    "[ymin, xmin, ymax, xmax] on a 0-1000 scale, its material category, the colour as seen, "
    "roughness and metallic estimates in 0..1, and PBR library search keywords. "
    "Boxes of parts in front (a lens in front of a body) should cover only that part. "
    "Also list all visible text and logos with exact text, the component they are on, "
    "a box_2d, orientation and font style, and the studio lighting."
)

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9_]*$")


def validate_analysis(data: Dict[str, Any]) -> List[str]:
    """Problems with an analysis document; empty list means usable."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["analysis is not an object"]
    comps = data.get("components")
    if not isinstance(comps, list) or not comps:
        return ["no components"]
    seen = set()
    for i, c in enumerate(comps):
        cid = c.get("component_id")
        where = f"components[{i}]"
        if not isinstance(cid, str) or not cid:
            errors.append(f"{where}: missing component_id")
            continue
        if cid in seen:
            errors.append(f"{where}: duplicate component_id '{cid}'")
        seen.add(cid)
        hx = c.get("color_hex")
        if hx is not None and not (isinstance(hx, str) and _HEX.match(hx)):
            errors.append(f"{cid}: color_hex '{hx}' is not #RRGGBB")
        for key in ("estimated_roughness", "estimated_metallic"):
            v = c.get(key)
            if v is not None and not (isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0):
                errors.append(f"{cid}: {key} {v!r} outside 0..1")
        box = c.get("box_2d", c.get("bounding_box"))
        if box is not None:
            ok = (isinstance(box, (list, tuple)) and len(box) == 4
                  and all(isinstance(v, (int, float)) for v in box))
            if ok:
                ymin, xmin, ymax, xmax = box
                ok = 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000
            if not ok:
                errors.append(f"{cid}: box_2d {box!r} is not [ymin, xmin, ymax, xmax] within 0..1000")
    return errors


def is_fallback(data: Dict[str, Any]) -> bool:
    return bool(data.get("is_fallback")) or data.get("decomposition_mode") == "classical_cv_fallback"


def normalize_component_ids(data: Dict[str, Any]) -> None:
    """snake_case ids, made unique; keeps the original as display_name."""
    used = set()
    for c in data.get("components", []):
        raw = str(c.get("component_id") or c.get("display_name") or "component")
        cid = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_") or "component"
        base, k = cid, 2
        while cid in used:
            cid = f"{base}_{k}"
            k += 1
        used.add(cid)
        c.setdefault("display_name", raw.replace("_", " ").title())
        c["component_id"] = cid


class GeminiVisionAnalyzer:
    """Multi-modal vision analyzer for extracting semantic material and textual descriptors."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key if api_key is not None else gemini_client.api_key()
        self.model_name = gemini_client.model_name(model_name)
        self.last_errors: List[str] = []

    def analyze(self, image_path: str, existing_spec_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Return the analysis for ``image_path``: an existing valid analysis,
        else a fresh Gemini API result, else the classical fallback (marked
        ``is_fallback: true``). The caller decides where to write it.
        """
        image_path = os.path.abspath(image_path)
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Reference image not found: {image_path}")

        if existing_spec_path and os.path.isfile(existing_spec_path):
            try:
                with open(existing_spec_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                problems = validate_analysis(data)
                if is_fallback(data):
                    print(f"[GeminiVision] Ignoring {existing_spec_path}: it holds a fallback, not a real analysis")
                elif problems:
                    print(f"[GeminiVision] Ignoring {existing_spec_path}: " + "; ".join(problems[:5]))
                else:
                    mode = data.get("decomposition_mode", "agent_seeded")
                    print(f"[GeminiVision] Using existing analysis {existing_spec_path} (mode: {mode})")
                    return data
            except (OSError, json.JSONDecodeError) as e:
                print(f"[GeminiVision] Warning reading existing spec: {e}")

        if self.api_key:
            print(f"[GeminiVision] Calling Gemini API ({self.model_name}) for image analysis...")
            try:
                result = self._call_gemini_api(image_path)
                if result:
                    return result
            except gemini_client.GeminiError as e:
                print(f"[GeminiVision] WARNING: Gemini API call failed: {e}")
        else:
            print("[GeminiVision] NOTICE: No GEMINI_API_KEY or GOOGLE_API_KEY in the environment.")

        if existing_spec_path:
            prompt_dir = os.path.dirname(existing_spec_path)
            os.makedirs(prompt_dir, exist_ok=True)
            prompt_file = os.path.join(prompt_dir, "multimodal_vision_prompt.md")
            with open(prompt_file, "w", encoding="utf-8") as pf:
                pf.write(self.get_vision_prompt(image_path))
            print(f"[GeminiVision] Prompt for a manual or agent analysis -> {prompt_file}")

        print("!" * 76)
        print("[GeminiVision] WARNING: using the classical CV fallback (no semantic analysis).")
        print("  To get a real analysis, set GEMINI_API_KEY, or have an agent answer the")
        print(f"  exported prompt and save gemini_vision_analysis.json in {os.path.dirname(existing_spec_path or '') or 'the specs folder'}.")
        print("!" * 76)
        return self._generate_fallback_analysis(image_path)

    def get_vision_prompt(self, image_path: str) -> str:
        """Prompt and schema for an agent or a manual run."""
        return (
            "# Multimodal Vision Reference Analysis Prompt\n\n"
            f"**Target Image**: `{image_path}`\n\n"
            "## Instructions\n"
            + VISION_PROMPT + "\n\n"
            "Set `decomposition_mode` to 'multimodal_agent' and `decomposition_confidence` to 'high'. "
            "Save the answer as `gemini_vision_analysis.json` next to this file.\n\n"
            "## Output Schema (JSON)\n"
            "```json\n"
            + json.dumps(GEMINI_ANALYSIS_SCHEMA, indent=2)
            + "\n```\n"
        )

    def generate_project_objective(self, project_or_dir: Any, gemini_doc: Optional[Dict[str, Any]] = None) -> str:
        """Synthesize a project objective script from this analysis (see ObjectiveGenerator)."""
        from harness.analyzers.objective_generator import ObjectiveGenerator
        return ObjectiveGenerator.generate_project_objective(project_or_dir, gemini_doc=gemini_doc)

    def _call_gemini_api(self, image_path: str) -> Optional[Dict[str, Any]]:
        """Structured-output Gemini call; returns None if the answer fails validation."""
        parsed, meta = gemini_client.generate_json(
            VISION_PROMPT, [image_path], schema=GEMINI_ANALYSIS_SCHEMA,
            model=self.model_name, key=self.api_key,
        )
        normalize_component_ids(parsed)
        problems = validate_analysis(parsed)
        self.last_errors = problems
        if problems:
            print("[GeminiVision] WARNING: Gemini answer failed validation: " + "; ".join(problems[:5]))
            return None
        parsed["decomposition_mode"] = "gemini_api"
        parsed["decomposition_confidence"] = "high"
        parsed["is_fallback"] = False
        parsed["analysis_meta"] = {"model": meta.get("model"), "usage": meta.get("usage", {}),
                                   "source_image": os.path.basename(image_path)}
        for c in parsed.get("components", []):
            c.setdefault("metallic_confidence", "medium")
            c.setdefault("roughness_confidence", "medium")
        return parsed

    def _validate_analysis(self, data: Dict[str, Any]) -> bool:
        """Kept for callers of the old API: usable and not a fallback."""
        return not validate_analysis(data) and not is_fallback(data)

    def _generate_fallback_analysis(self, image_path: str) -> Dict[str, Any]:
        """
        Generate dynamic, image-grounded baseline descriptors if Gemini API is offline
        or returns 0 components (PIPELINE_SOLUTIONS_SPEC.md § 4.1).
        Uses Otsu contouring, 100-slice radial inflection clustering, and CIE Lab K-Means.
        Never hardcodes static dark grey #202022.
        """
        base_name = os.path.splitext(os.path.basename(image_path))[0].replace("_", " ")
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            # Terminal basic fallback if image cannot be read
            return {
                "object_summary": f"Reconstruction target: {base_name}",
                "object_type": "object",
                "decomposition_mode": "classical_cv_fallback",
                "decomposition_confidence": "low",
                "is_fallback": True,
                "components": [
                    {
                        "component_id": "primary_body",
                        "display_name": "Primary Body",
                        "category": "enclosure",
                        "sub_category": "generic",
                        "visual_description": "Primary structural body",
                        "pbr_material_keywords": ["matte", "solid"],
                        "color_hex": "#808080",
                        "estimated_roughness": 0.50,
                        "estimated_metallic": 0.0,
                        "normal_intensity": 0.2
                    }
                ],
                "typography_and_labels": [],
                "lighting_and_environment": {
                    "recommended_hdri_type": "studio",
                    "recommended_hdri_keywords": ["studio", "neutral", "softbox"],
                    "key_light_direction": "front_left"
                }
            }

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # 1. Silhouette from the shared matting step
        from harness.segmentation.matting import matte
        mres = matte(img_bgr)
        thresh = mres.mask()
        box = mres.bbox() or (0, 0, w, h)
        bx, by, bw, bh = box

        # 2. Curvature Inflection Slicing on radial profile
        y_top = max(0, by)
        y_bot = min(h, by + bh)
        num_slices = max(10, min(100, y_bot - y_top))
        slice_ys = np.linspace(y_top, y_bot - 1, num_slices, dtype=int)
        widths = []

        for y in slice_ys:
            row = thresh[y, bx:bx + bw]
            nz = np.where(row > 0)[0]
            if len(nz) > 0:
                widths.append(float(nz[-1] - nz[0]))
            else:
                widths.append(float(bw * 0.5))

        widths = np.array(widths, dtype=np.float32)

        # Check cylindrical uniformity across central span (15% to 85%)
        mid_s = int(len(widths) * 0.15)
        mid_e = int(len(widths) * 0.85)
        is_cylindrical = False
        if mid_e > mid_s + 5:
            mid_slice = widths[mid_s:mid_e]
            mid_cv = float(np.std(mid_slice) / (np.mean(mid_slice) + 1e-5))
            if mid_cv < 0.04:
                is_cylindrical = True

        tier_bounds = []
        if is_cylindrical and len(widths) >= 10:
            # Physical container decomposition (Upper Structure, Main Cylindrical Body, Base Section)
            body_w = float(np.median(widths[int(len(widths) * 0.30):int(len(widths) * 0.70)]))
            
            # Find top shoulder transition: moving down from top, where width reaches 0.96 * body_w
            top_seam_idx = None
            for i in range(len(widths)):
                if widths[i] >= 0.96 * body_w:
                    top_seam_idx = i
                    break
            
            # Find bottom taper transition: moving up from bottom, where width reaches 0.96 * body_w
            bot_seam_idx = None
            start_search = max(int(len(widths) * 0.60), len(widths) - 2)
            for i in range(start_search, int(len(widths) * 0.60), -1):
                if widths[i] >= 0.96 * body_w:
                    bot_seam_idx = i
                    break
            
            y_shoulder = int(slice_ys[top_seam_idx]) if top_seam_idx is not None else y_top
            y_taper = int(slice_ys[bot_seam_idx]) if bot_seam_idx is not None else y_bot
            
            # Require minimum height of 8px for distinct upper/lower sections
            has_top = (y_shoulder - y_top >= 8)
            has_bot = (y_bot - y_taper >= 8)
            
            if has_top and has_bot:
                tier_bounds = [(y_top, y_shoulder), (y_shoulder, y_taper), (y_taper, y_bot)]
            elif has_top:
                tier_bounds = [(y_top, y_shoulder), (y_shoulder, y_bot)]
            elif has_bot:
                tier_bounds = [(y_top, y_taper), (y_taper, y_bot)]
            else:
                tier_bounds = [(y_top, y_bot)]
        else:
            # Not a turned/cylindrical shape: horizontal tiers would be
            # invented, so the fallback reports one component for the whole
            # object and leaves the breakdown to a real analysis.
            tier_bounds = [(y_top, y_bot)]

        # 3. Image-Grounded Color & Roughness Extraction per tier (Top-to-Bottom order)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        components = []
        total_tiers = len(tier_bounds)
        for idx, (ty1, ty2) in enumerate(tier_bounds):
            tier_h = max(5, ty2 - ty1)
            crop = img_rgb[ty1:ty2, bx:bx + bw]
            crop_gray = gray[ty1:ty2, bx:bx + bw].astype(np.float32) / 255.0

            if total_tiers == 1:
                name = "main_body"
                cat = "substrate"
            elif total_tiers == 2:
                name = "upper_structure" if idx == 0 else "base_section"
                cat = "enclosure" if idx == 0 else "structural_base"
            elif total_tiers == 3:
                names = ["upper_structure", "main_body", "base_section"]
                cats = ["collar", "substrate", "structural_base"]
                name = names[idx]
                cat = cats[idx]
            elif total_tiers == 4:
                names = ["apex_crown", "upper_structure", "main_body", "base_section"]
                cats = ["closure", "collar", "substrate", "structural_base"]
                name = names[idx]
                cat = cats[idx]
            else:
                name = f"component_{idx}"
                cat = "generic"

            # Color and PBR material property extraction per tier
            crop_thresh = thresh[ty1:ty2, bx:bx + bw]
            fg_px = crop[crop_thresh > 0]

            if len(fg_px) > 20:
                if cat in ["substrate", "decal_layer"]:
                    # Delight substrate: isolate clean background albedo from printed dark artwork/ink
                    lum = 0.2126 * fg_px[:, 0] + 0.7152 * fg_px[:, 1] + 0.0722 * fg_px[:, 2]
                    med_rgb = np.median(fg_px, axis=0).astype(int)
                    if np.std(lum) > 25.0:
                        bright_mask = (lum >= np.percentile(lum, 60)) & (lum <= np.percentile(lum, 92))
                        if np.any(bright_mask):
                            med_rgb = np.median(fg_px[bright_mask], axis=0).astype(int)
                    est_roughness = round(estimate_physical_roughness(crop_rgb=crop), 2)
                    est_metallic = round(estimate_physical_metallic(crop_rgb=crop, category_hint=None), 2)
                else:
                    med_rgb = np.median(fg_px, axis=0).astype(int)
                    est_roughness = round(estimate_physical_roughness(crop_rgb=crop), 2)
                    est_metallic = round(estimate_physical_metallic(crop_rgb=crop, category_hint=None), 2)
            else:
                med_rgb = np.median(crop.reshape(-1, 3), axis=0).astype(int)
                est_roughness = round(estimate_physical_roughness(crop_rgb=crop), 2)
                est_metallic = round(estimate_physical_metallic(crop_rgb=crop, category_hint=None), 2)

            hex_color = f"#{int(med_rgb[0]):02X}{int(med_rgb[1]):02X}{int(med_rgb[2]):02X}"
            display_name = name.replace("_", " ").title()

            components.append({
                "component_id": f"comp_{name}",
                "display_name": display_name,
                "category": cat,
                "sub_category": "procedural_tier",
                "visual_description": f"Extracted tier ({ty1}px to {ty2}px) with grounded palette",
                "pbr_material_keywords": ["smooth", "metallic" if est_metallic > 0.5 else "matte"],
                "color_hex": hex_color,
                "estimated_roughness": est_roughness,
                "estimated_metallic": est_metallic,
                "metallic_confidence": "low",
                "roughness_confidence": "low",
                "normal_intensity": 0.25,
                "box_2d": [
                    round(ty1 / float(h) * 1000.0, 1),
                    round(bx / float(w) * 1000.0, 1),
                    round(ty2 / float(h) * 1000.0, 1),
                    round((bx + bw) / float(w) * 1000.0, 1)
                ]
            })

        print(f"[GeminiVision] Dynamic CV Fallback generated {len(components)} components from image analysis (no static hardcoding).")
        return {
            "object_summary": f"Classical CV reconstruction decomposition: {base_name}",
            "object_type": "manufactured_object",
            "decomposition_mode": "classical_cv_fallback",
            "decomposition_confidence": "low",
            "is_fallback": True,
            "components": components,
            "typography_and_labels": [],
            "lighting_and_environment": {
                "recommended_hdri_type": "studio",
                "recommended_hdri_keywords": ["studio", "white", "softbox"],
                "key_light_direction": "front_left"
            }
        }
