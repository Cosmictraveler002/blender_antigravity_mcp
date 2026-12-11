"""
Image Geometry Analyzer
=======================
Measures the object in a reference image (or a render) for 3D reconstruction:
  - Foreground from the shared matting step (harness.segmentation.matting),
    or from an alpha supplied by the caller
  - Bounding box, aspect ratio, centre of mass, fullness
  - Silhouette profile from harness.geometry.profile (the same definition
    the render comparison uses)
  - Silhouette polynomials and edge curvature
  - Components as pixel masks refined from the vision analysis boxes
    (harness.segmentation.components); a component without a box is kept
    with ``localized: false`` instead of being given an invented band
  - An annotated measurement image

Geometry design doc schema version 5.
"""

import os
import re
import sys
import json
import cv2
import numpy as np
from typing import Dict, Any, Tuple, List, Optional, Union

from harness.geometry.profile import DEFAULT_LEVELS, radial_profile, silhouette_rows, to_alpha

GEOMETRY_DOC_SCHEMA_VERSION = 5


class GeometryAnalyzer:
    """Object-agnostic 2D geometry extractor for automated 3D modeling."""

    def __init__(self, image_path: str, alpha: Optional[Union[str, np.ndarray]] = None,
                 matting_backend: Optional[str] = None):
        self.image_path = os.path.abspath(image_path)
        if not os.path.exists(self.image_path):
            raise FileNotFoundError(f"Image not found: {self.image_path}")

        self.img_raw = cv2.imread(self.image_path, cv2.IMREAD_UNCHANGED)
        if self.img_raw is None:
            raise ValueError(f"Failed to read image at {self.image_path}")

        if len(self.img_raw.shape) == 3 and self.img_raw.shape[2] == 4:
            self.has_alpha = True
            self.alpha = self.img_raw[:, :, 3]
            self.img_bgr = self.img_raw[:, :, :3]
        else:
            self.has_alpha = False
            self.alpha = None
            self.img_bgr = self.img_raw if len(self.img_raw.shape) == 3 else cv2.cvtColor(self.img_raw, cv2.COLOR_GRAY2BGR)
        if self.img_bgr.dtype != np.uint8:
            self.img_bgr = (self.img_bgr / 257).astype(np.uint8)

        self.img_rgb = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2RGB)
        self.h, self.w = self.img_rgb.shape[:2]

        self._alpha_override = alpha
        self.matting_backend = matting_backend
        self.matting_info: Dict[str, Any] = {}
        self.soft_alpha: Optional[np.ndarray] = None
        self.component_mask_doc: Dict[str, Any] = {}

    def segment_foreground(self) -> np.ndarray:
        """
        Binary foreground mask (uint8 0/255). Uses, in order: an alpha passed
        to the constructor, then the matting step (which itself prefers the
        image's own alpha). Also keeps the soft alpha in ``self.soft_alpha``.
        """
        if self._alpha_override is not None:
            from harness.segmentation.matting import load_alpha
            a = load_alpha(self._alpha_override) if isinstance(self._alpha_override, str) else to_alpha(self._alpha_override)
            if a.shape != (self.h, self.w):
                raise ValueError(f"Alpha size {a.shape[::-1]} does not match image size {(self.w, self.h)}")
            self.soft_alpha = a
            self.matting_info = {"backend": "supplied", "confidence": None}
        else:
            from harness.segmentation.matting import matte
            res = matte(self.img_raw, backend=self.matting_backend)
            self.soft_alpha = res.alpha
            self.matting_info = res.to_dict()
        return ((self.soft_alpha >= 0.5) * 255).astype(np.uint8)

    def extract_bounds_and_center(self, fg_mask: np.ndarray) -> Tuple[int, int, int, int, float, float]:
        """Bounding box [x, y, w, h] (inclusive pixel extent) and centroid (cx, cy)."""
        y_indices, x_indices = np.where(fg_mask > 0)
        if len(y_indices) == 0:
            return 0, 0, self.w, self.h, self.w / 2.0, self.h / 2.0
        x_min, x_max = int(x_indices.min()), int(x_indices.max())
        y_min, y_max = int(y_indices.min()), int(y_indices.max())
        return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1,
                float(np.mean(x_indices)), float(np.mean(y_indices)))

    def extract_silhouette_profile(self, fg_mask: np.ndarray, y_top: int = 0, y_bot: int = 0,
                                   cx: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sub-pixel left/right edges for every object row (empty rows take the centre)."""
        alpha = self.soft_alpha if self.soft_alpha is not None and self.soft_alpha.shape == fg_mask.shape else fg_mask
        rows = silhouette_rows(alpha)
        left, right = rows["left"].copy(), rows["right"].copy()
        centre = cx if cx is not None else (np.nanmean((left + right) / 2.0) if left.size else 0.0)
        left[np.isnan(left)] = centre
        right[np.isnan(right)] = centre
        return rows["y"], left.astype(np.float32), right.astype(np.float32)

    def fit_silhouette_polynomials(self, y_coords: np.ndarray, left_edges: np.ndarray, right_edges: np.ndarray, degree: int = 6) -> Dict[str, Any]:
        """Fits polynomials to silhouette edges for procedural contour synthesis."""
        if len(y_coords) < degree + 1:
            degree = max(1, len(y_coords) - 1)

        y_norm = (y_coords - y_coords[0]) / float(max(1, y_coords[-1] - y_coords[0]))
        left_coeffs = np.polyfit(y_norm, left_edges, degree).tolist()
        right_coeffs = np.polyfit(y_norm, right_edges, degree).tolist()

        # Curvature metrics
        dx_left = np.gradient(left_edges)
        ddx_left = np.gradient(dx_left)
        curv_left = np.abs(ddx_left) / (1.0 + dx_left**2)**1.5

        dx_right = np.gradient(right_edges)
        ddx_right = np.gradient(dx_right)
        curv_right = np.abs(ddx_right) / (1.0 + dx_right**2)**1.5

        return {
            "polynomial_degree": degree,
            "y_normalized_domain": [0.0, 1.0],
            "left_edge_coeffs": [round(float(c), 4) for c in left_coeffs],
            "right_edge_coeffs": [round(float(c), 4) for c in right_coeffs],
            "mean_left_curvature": round(float(np.mean(curv_left)), 5),
            "mean_right_curvature": round(float(np.mean(curv_right)), 5),
            "max_left_curvature": round(float(np.max(curv_left)), 5),
            "max_right_curvature": round(float(np.max(curv_right)), 5)
        }

    def generate_radial_profile_mesh(self, fg_mask: np.ndarray, num_levels: int = DEFAULT_LEVELS) -> List[Dict[str, Any]]:
        """Shared silhouette profile (harness.geometry.profile.radial_profile)."""
        alpha = self.soft_alpha if self.soft_alpha is not None and self.soft_alpha.shape == fg_mask.shape else fg_mask
        return radial_profile(alpha, num_levels=num_levels)

    _CATEGORY_MAP = {
        "rim": ("collar", "lathe_profile"), "chime": ("collar", "lathe_profile"),
        "collar": ("collar", "lathe_profile"), "neck": ("collar", "lathe_profile"),
        "cap": ("closure", "cylinder"), "closure": ("closure", "cylinder"), "lid": ("closure", "cylinder"),
        "body": ("substrate", "cylinder"), "substrate": ("substrate", "cylinder"),
        "base": ("structural_base", "concave_lathe"), "foot": ("structural_base", "concave_lathe"),
        "dome": ("structural_base", "concave_lathe"),
        "handle": ("attachment", "torus"), "label": ("decal_layer", "cylinder"),
        "lens": ("optics", "cylinder"), "barrel": ("optics", "cylinder"), "glass": ("optics", "cylinder"),
        "grip": ("ergonomic_grip", "box"), "screen": ("display", "plane"), "display": ("display", "plane"),
    }

    @staticmethod
    def _tokens(*texts: str) -> List[str]:
        out: List[str] = []
        for t in texts:
            out.extend(x for x in re.split(r"[^a-z0-9]+", str(t).lower()) if x)
        return out

    def _load_vision_components(self, gemini_spec_path: Optional[str]) -> Tuple[List[Dict[str, Any]], str]:
        if gemini_spec_path and os.path.exists(gemini_spec_path):
            try:
                with open(gemini_spec_path, "r", encoding="utf-8") as f:
                    gdata = json.load(f)
                comps = gdata.get("components", [])
                if comps:
                    return comps, gdata.get("decomposition_mode", "unknown")
            except (OSError, json.JSONDecodeError):
                pass
        from harness.analyzers.gemini_analyzer import GeminiVisionAnalyzer
        fb = GeminiVisionAnalyzer(api_key="")._generate_fallback_analysis(self.image_path)
        return fb.get("components", []), "classical_cv_fallback"

    def decompose_components(self, fg_mask: np.ndarray, bbox: Tuple[int, int, int, int], cx: float,
                             gemini_spec_path: Optional[str] = None,
                             masks_output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Components as pixel masks from the vision analysis boxes. Pixel
        bounds, elevation range and dimensions come from each mask.
        """
        from harness.segmentation.components import build_component_masks

        bx, by, bw, bh = bbox
        bu_scale = 2.0 / max(1.0, float(bw))  # object width normalised to 2.0 BU
        vision_comps, source = self._load_vision_components(gemini_spec_path)
        alpha = self.soft_alpha if self.soft_alpha is not None else fg_mask.astype(np.float32) / 255.0
        mdoc = build_component_masks(self.img_bgr, alpha, vision_comps, output_dir=masks_output_dir)
        self.component_mask_doc = {k: v for k, v in mdoc.items() if not k.startswith("_")}
        self.component_mask_doc["vision_source"] = source
        entries = {e["component_id"]: e for e in mdoc["components"]}

        components: Dict[str, Any] = {}
        for c_meta in vision_comps:
            cid = str(c_meta.get("component_id"))
            e = entries.get(cid, {})
            box = e.get("mask_bbox_xywh")
            localized = bool(box)
            if localized:
                x0, y_top_px, w_px, h_px = box
            else:
                x0, y_top_px, w_px, h_px = bx, by, bw, bh
            y_bot_px = y_top_px + h_px
            z_bot = round(float((by + bh - y_bot_px) / float(max(1, bh))), 3)
            z_top = round(float((by + bh - y_top_px) / float(max(1, bh))), 3)

            tokens = self._tokens(cid, c_meta.get("semantic_role", ""), c_meta.get("category", ""))
            matched_cat, matched_prim = "enclosure", "cylinder"
            for key, (cat, prim) in self._CATEGORY_MAP.items():
                if key in tokens:
                    matched_cat, matched_prim = cat, prim
                    break

            centroid = e.get("centroid_xy") or [cx, y_top_px + h_px / 2.0]
            color_hex = c_meta.get("color_hex", "#A0A0A0")
            roughness = float(c_meta.get("estimated_roughness", 0.50))
            metallic = float(c_meta.get("estimated_metallic", 0.0))
            components[cid] = {
                "display_name": c_meta.get("display_name", cid.replace("_", " ").title()),
                "category": c_meta.get("category") or matched_cat,
                "matched_category": matched_cat,
                "semantic_role": c_meta.get("semantic_role", cid),
                "localized": localized,
                "mask": e.get("mask"),
                "area_px": e.get("area_px", 0),
                "area_fraction_of_object": e.get("area_fraction_of_object", 0.0),
                "elevation_z_range": [z_bot, z_top],
                "snapped_pixel_y_bounds": [int(y_top_px), int(y_bot_px)],
                "snapping_confidence": 1.0 if localized else 0.0,
                "dimensions_bu": {
                    "width": round(float(w_px * bu_scale), 3),
                    "depth": round(float(w_px * bu_scale), 3),
                    "height": round(float(h_px * bu_scale), 3),
                },
                "geometry_primitive": matched_prim,
                "pixel_bbox": [int(x0), int(y_top_px), int(w_px), int(h_px)],
                "pixel_y_top": int(y_top_px),
                "pixel_y_bottom": int(y_bot_px),
                "height_px": int(h_px),
                "height_ratio_to_total": round(float(h_px / float(max(1, bh))), 3),
                "center_x_px": round(float(centroid[0]), 1),
                "center_y_px": round(float(centroid[1]), 1),
                "pbr_material": {
                    "material_id": f"mat_{cid}",
                    "base_color_hex": color_hex,
                    "metallic": metallic,
                    "roughness": roughness,
                    "texture_maps": {},
                },
                "color_hex": color_hex,
                "estimated_roughness": roughness,
                "estimated_metallic": metallic,
                "metallic_confidence": c_meta.get("metallic_confidence", "low"),
                "roughness_confidence": c_meta.get("roughness_confidence", "low"),
                "pbr_material_keywords": c_meta.get("pbr_material_keywords", [matched_cat]),
            }
        return components

    def generate_annotated_image(self, doc: Dict[str, Any], output_path: str):
        """
        Draws high-fidelity optical inspection & modular component decomposition diagram.
        Expands canvas with dedicated padding margins to ensure all text banners,
        metric callouts, leader lines, and component cards are 100% visible with zero cropping.
        Scales UI elements with ui_scale so that diagrams remain resolution-invariant across all render sizes.
        """
        dims = doc["overall_dimensions"]
        bx, by, bw, bh = dims["bbox_pixels"]
        cx = dims["center_x_px"]

        # Scale UI annotations relative to object height (normalized to baseline bh=270px)
        ui_scale = max(0.8, bh / 270.0)

        pad_left = int(60 * ui_scale)
        pad_right = int(280 * ui_scale)
        pad_top = int(65 * ui_scale)
        pad_bottom = int(50 * ui_scale)
        W = self.w + pad_left + pad_right
        H = self.h + pad_top + pad_bottom

        # Create dark slate canvas and place source reference
        vis = np.full((H, W, 3), (26, 24, 24), dtype=np.uint8)
        vis[pad_top:pad_top + self.h, pad_left:pad_left + self.w] = self.img_bgr
        cv2.rectangle(vis, (pad_left, pad_top), (pad_left + self.w, pad_top + self.h), (50, 50, 55), 1)

        bx_c = bx + pad_left
        by_c = by + pad_top
        cx_c = int(cx + pad_left)

        thick_2 = max(1, int(round(2 * ui_scale)))
        thick_1 = max(1, int(round(1 * ui_scale)))

        # 1. Bounding box & Centerline
        cv2.rectangle(vis, (bx_c, by_c), (bx_c + bw, by_c + bh), (0, 255, 0), thick_2)
        cv2.line(vis, (cx_c, by_c - int(12 * ui_scale)), (cx_c, by_c + bh + int(12 * ui_scale)), (255, 255, 0), thick_1, cv2.LINE_AA)

        # 2. Radial profile mesh sample points
        pt_r = max(2, int(round(2.5 * ui_scale)))
        for m in doc.get("radial_profile_mesh", [])[::5]:
            if m.get("left_x") is None or m.get("right_x") is None:
                continue
            py = int(m["pixel_y"]) + pad_top
            lx = int(m["left_x"]) + pad_left
            rx = int(m["right_x"]) + pad_left
            cv2.circle(vis, (lx, py), pt_r, (0, 255, 255), -1)
            cv2.circle(vis, (rx, py), pt_r, (0, 255, 255), -1)

        # 3. Top Banner (Uncropped inside padded area)
        ar = dims["aspect_ratio_height_to_width"]
        f_banner = 0.52 * ui_scale
        f_sub = 0.40 * ui_scale
        cv2.putText(vis, f"Dim: {bw}x{bh}px | Aspect: {ar:.2f}:1 | Edge-Snapped Seams",
                    (int(20 * ui_scale), int(28 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, f_banner, (0, 255, 180), thick_2, cv2.LINE_AA)
        num_comps = len(doc.get("components", {}))
        fullness = dims.get("silhouette_fullness_ratio", 0.90) * 100
        cv2.putText(vis, f"{num_comps} Modular Components Detected | Silhouette Fullness: {fullness:.1f}%",
                    (int(20 * ui_scale), int(48 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, f_sub, (180, 180, 180), thick_1, cv2.LINE_AA)

        # 4. Component strata lines, brackets, leader lines, and annotation cards
        colors = [
            (255, 180, 0),   # Sky blue / cyan
            (50, 230, 80),   # Vibrant green
            (0, 140, 255),   # Coral / Orange
            (255, 0, 255),   # Magenta
            (0, 220, 255)    # Yellow
        ]

        comps_list = list(doc.get("components", {}).items())
        
        # Calculate non-overlapping card Y positions in the right margin
        card_ys = []
        for idx, (cid, comp) in enumerate(comps_list):
            bounds = comp.get("snapped_pixel_y_bounds", [comp.get("pixel_y_top", by), comp.get("pixel_y_bottom", by + bh)])
            mid_y = (bounds[0] + bounds[1]) // 2 + pad_top
            card_ys.append(mid_y)

        # Enforce minimum vertical separation
        card_sep = int(55 * ui_scale)
        for i in range(1, len(card_ys)):
            if card_ys[i] - card_ys[i - 1] < card_sep:
                card_ys[i] = card_ys[i - 1] + card_sep

        card_x = bx_c + bw + int(38 * ui_scale)

        f_card_title = 0.40 * ui_scale
        f_card_sub = 0.34 * ui_scale
        f_card_det = 0.32 * ui_scale
        f_card_swatch = 0.30 * ui_scale

        for idx, (cid, comp) in enumerate(comps_list):
            color = colors[idx % len(colors)]
            bounds = comp.get("snapped_pixel_y_bounds", [comp.get("pixel_y_top", by), comp.get("pixel_y_bottom", by + bh)])
            y_top_orig, y_bot_orig = bounds[0], bounds[1]
            y1_c = y_top_orig + pad_top
            y2_c = y_bot_orig + pad_top
            conf = comp.get("snapping_confidence", 1.0)
            h_px = max(1, y_bot_orig - y_top_orig)
            h_pct = (h_px / float(max(1, bh))) * 100.0

            # Horizontal seam lines across can
            seam_th = thick_2 if conf >= 0.7 else thick_1
            cv2.line(vis, (bx_c - int(15 * ui_scale), y1_c), (bx_c + bw + int(15 * ui_scale), y1_c), color, seam_th, cv2.LINE_AA)
            cv2.line(vis, (bx_c - int(15 * ui_scale), y2_c), (bx_c + bw + int(15 * ui_scale), y2_c), color, seam_th, cv2.LINE_AA)

            # Vertical bracket on right edge of silhouette
            br_x = bx_c + bw + int(8 * ui_scale)
            cv2.line(vis, (br_x, y1_c), (br_x, y2_c), color, thick_2, cv2.LINE_AA)
            cv2.line(vis, (br_x - int(4 * ui_scale), y1_c), (br_x + int(4 * ui_scale), y1_c), color, thick_2, cv2.LINE_AA)
            cv2.line(vis, (br_x - int(4 * ui_scale), y2_c), (br_x + int(4 * ui_scale), y2_c), color, thick_2, cv2.LINE_AA)

            # Leader line to annotation card
            card_y = card_ys[idx]
            mid_can_y = (y1_c + y2_c) // 2
            cv2.line(vis, (br_x + int(4 * ui_scale), mid_can_y), (card_x - int(8 * ui_scale), card_y), color, thick_1, cv2.LINE_AA)
            cv2.circle(vis, (card_x - int(8 * ui_scale), card_y), max(2, int(3 * ui_scale)), color, -1)

            # Annotation Card in right margin
            dname = comp.get("display_name", cid.replace("_", " ").title())
            cat = comp.get("category", "substrate")
            prim = comp.get("geometry_primitive", "cylinder")
            cv2.putText(vis, f"[{dname}] (C={conf:.2f})", (card_x, card_y - int(12 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, f_card_title, color, thick_1, cv2.LINE_AA)
            cv2.putText(vis, f"{cat} | {prim}", (card_x, card_y + int(2 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, f_card_sub, (220, 220, 220), thick_1, cv2.LINE_AA)
            cv2.putText(vis, f"y: [{y_top_orig}, {y_bot_orig}]px ({h_px}px, {h_pct:.1f}%)", (card_x, card_y + int(15 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, f_card_det, (160, 160, 160), thick_1, cv2.LINE_AA)

            # Color swatch & material properties
            hex_col = comp.get("color_hex", "#808080")
            met = comp.get("estimated_metallic", 0.0)
            rough = comp.get("estimated_roughness", 0.5)
            clean_hex = hex_col.lstrip("#")
            if len(clean_hex) == 6:
                try:
                    sw_rgb = tuple(int(clean_hex[i:i + 2], 16) for i in (0, 2, 4))
                    sw_bgr = (sw_rgb[2], sw_rgb[1], sw_rgb[0])
                except Exception:
                    sw_bgr = (128, 128, 128)
            else:
                sw_bgr = (128, 128, 128)

            sw_sz = int(10 * ui_scale)
            cv2.rectangle(vis, (card_x, card_y + int(20 * ui_scale)), (card_x + sw_sz, card_y + int(20 * ui_scale) + sw_sz), sw_bgr, -1)
            cv2.rectangle(vis, (card_x, card_y + int(20 * ui_scale)), (card_x + sw_sz, card_y + int(20 * ui_scale) + sw_sz), (200, 200, 200), thick_1)
            cv2.putText(vis, f"{hex_col} | Met:{met:.1f} | R:{rough:.2f}", (card_x + int(14 * ui_scale), card_y + int(29 * ui_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, f_card_swatch, (180, 180, 180), thick_1, cv2.LINE_AA)

        # 5. Bottom Footer (Uncropped inside padded area)
        bu_scale = 2.0 / max(1.0, float(bw))
        bh_bu = bh * bu_scale
        f_foot_main = 0.42 * ui_scale
        f_foot_sub = 0.35 * ui_scale
        cv2.putText(vis, f"Body Diam: {bw}px (2.00 BU) | Total H: {bh}px ({bh_bu:.2f} BU) | Edge Snapped",
                    (int(20 * ui_scale), H - int(24 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, f_foot_main, (0, 230, 255), thick_1, cv2.LINE_AA)
        cv2.putText(vis, "High-Fidelity Optical Inspection & Modular Component Decomposition",
                    (int(20 * ui_scale), H - int(8 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, f_foot_sub, (140, 140, 140), thick_1, cv2.LINE_AA)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, vis)

    def analyze(self, output_json_path: str = "geometry_design_doc.json",
                output_vis_path: str = "geometry_analysis_annotated.png",
                gemini_spec_path: Optional[str] = None,
                masks_output_dir: Optional[str] = None) -> Dict[str, Any]:
        """Run the full analysis and write the design doc and annotated image."""
        print(f"[GeometryAnalyzer] Measuring {self.image_path}...")
        fg_mask = self.segment_foreground()
        bx, by, bw, bh, cx, cy = self.extract_bounds_and_center(fg_mask)
        total_pixels = int(np.sum(fg_mask > 0))
        fullness = round(total_pixels / float(max(1, bw * bh)), 3)
        aspect_ratio = round(float(bh / max(1, bw)), 3)

        y_coords, left_edges, right_edges = self.extract_silhouette_profile(fg_mask, cx=cx)
        poly_data = self.fit_silhouette_polynomials(y_coords, left_edges, right_edges) if len(y_coords) > 1 else {}
        profile_mesh = self.generate_radial_profile_mesh(fg_mask)

        # Reuse the project's vision analysis only if it was made for this image.
        if not gemini_spec_path:
            cand = os.path.join(os.path.dirname(os.path.abspath(output_json_path)), "gemini_vision_analysis.json")
            if os.path.exists(cand):
                try:
                    with open(cand, "r", encoding="utf-8") as f:
                        g_data = json.load(f)
                    src = (g_data.get("analysis_meta", {}).get("source_image")
                           or g_data.get("image_metadata", {}).get("source_path", ""))
                    if os.path.basename(src).lower() == os.path.basename(self.image_path).lower():
                        gemini_spec_path = cand
                except (OSError, json.JSONDecodeError):
                    pass

        components = self.decompose_components(fg_mask, (bx, by, bw, bh), cx, gemini_spec_path,
                                               masks_output_dir=masks_output_dir)

        doc = {
            "schema_version": GEOMETRY_DOC_SCHEMA_VERSION,
            "image_metadata": {
                "source_path": self.image_path,
                "image_width_px": self.w,
                "image_height_px": self.h,
                "has_alpha_channel": self.has_alpha,
            },
            "segmentation": self.matting_info,
            "overall_dimensions": {
                "bbox_pixels": [bx, by, bw, bh],
                "body_diameter_px": bw,
                "body_radius_px": round(bw / 2.0, 1),
                "height_px": bh,
                "aspect_ratio_height_to_width": aspect_ratio,
                "center_x_px": round(cx, 1),
                "center_y_px": round(cy, 1),
                "foreground_area_pixels": total_pixels,
                "silhouette_fullness_ratio": fullness,
            },
            "silhouette_contours": poly_data,
            "radial_profile_definition": "harness.geometry.profile.radial_profile (alpha 0.5 crossing, rel_z 0=bottom, ratio to widest row)",
            "radial_profile_mesh": profile_mesh,
            "component_masks": self.component_mask_doc,
            "components": components,
        }

        os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        print(f"[GeometryAnalyzer] Saved geometry design doc -> {output_json_path}")

        self.generate_annotated_image(doc, output_vis_path)
        print(f"[GeometryAnalyzer] Saved annotated measurement image -> {output_vis_path}")
        return doc


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "reference.png"
    analyzer = GeometryAnalyzer(target)
    doc = analyzer.analyze()
    print(f"Overall Dimensions: {doc['overall_dimensions']['bbox_pixels']}")
    print(f"Components: {list(doc['components'].keys())}")
