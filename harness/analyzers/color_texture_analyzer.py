import os
import sys
import json
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Tuple, List, Optional
from harness import __version__
from sklearn.cluster import KMeans
from skimage.feature import local_binary_pattern
import scipy.ndimage as ndi

from harness.utils.color_math import (
    srgb_to_xyz, xyz_to_lab, rgb_to_lab, srgb_to_linear, rgb_to_hex,
)
from harness.materials.photometry import white_balance
from harness.materials.surfaces import measure_and_split

class ColorTextureAnalyzer:
    """
    Colour and texture profile of the reference, per component:

    - Works on the Stage 1 component masks (not rectangles) and the matted
      object alpha, after white balance (``harness.materials.photometry``).
    - Albedo, roughness and metallic come from the same estimators the
      materials stage uses, so both documents agree.
    - ``principled_bsdf.base_color_rgba`` is **linear** (what Blender's
      sockets expect); ``base_color_rgb`` stays display sRGB because the
      comparator measures it against rendered (display) images.
    - Palette: k-means in CIE Lab, k reduced to the number of distinct colours.
    - Gabor / LBP descriptors describe the micro-texture (not used for roughness).
    """

    def __init__(self, image_path: str, geometry_doc_path: Optional[str] = None,
                 alpha_path: Optional[str] = None, materials_settings: Optional[Dict[str, Any]] = None):
        self.image_path = os.path.abspath(image_path)
        if not os.path.exists(self.image_path):
            raise FileNotFoundError(f"Image not found: {self.image_path}")
        
        self.img_bgr = cv2.imread(self.image_path)
        self.img_rgb = cv2.cvtColor(self.img_bgr, cv2.COLOR_BGR2RGB)
        self.h, self.w, _ = self.img_rgb.shape

        self.geom_doc = None
        self.geom_dir = None
        if geometry_doc_path and os.path.exists(geometry_doc_path):
            with open(geometry_doc_path, "r", encoding="utf-8") as f:
                self.geom_doc = json.load(f)
            self.geom_dir = os.path.dirname(os.path.abspath(geometry_doc_path))

        self.alpha = None
        if alpha_path and os.path.exists(alpha_path):
            a = cv2.imread(alpha_path, cv2.IMREAD_UNCHANGED)
            if a is not None and a.ndim == 3 and a.shape[2] == 4 and a.shape[:2] == (self.h, self.w):
                self.alpha = a[:, :, 3].astype(np.float32) / 255.0
        ms = materials_settings or {}
        self.wb = white_balance(self.img_rgb, self.alpha, ms.get("grey_card"), ms.get("grey_card_reflectance"))
        self.srgb_wb = self.wb["srgb"]
        self.lin_wb = self.wb["linear"]
        self.img_rgb_wb = (np.clip(self.srgb_wb, 0, 1) * 255 + 0.5).astype(np.uint8)

    def extract_dominant_palette(self, fg_mask: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """Performs K-Means clustering in CIE L*a*b* space on foreground pixels."""
        rgb_norm = self.img_rgb_wb.astype(np.float32) / 255.0
        mask_bool = fg_mask > 128
        fg_pixels = rgb_norm[mask_bool]

        if len(fg_pixels) == 0:
            return []

        # Subsample for speed and uniformity
        if len(fg_pixels) > 50000:
            indices = np.random.choice(len(fg_pixels), 50000, replace=False)
            fg_sample = fg_pixels[indices]
        else:
            fg_sample = fg_pixels

        xyz = srgb_to_xyz(fg_sample)
        lab = xyz_to_lab(xyz)

        # Fewer distinct colours than k (flat renders, posterised art) would
        # leave empty clusters and break the bincount indexing.
        k = int(max(1, min(k, len(np.unique(np.round(lab, 1), axis=0)))))
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=5).fit(lab)
        cluster_labels = kmeans.labels_
        counts = np.bincount(cluster_labels, minlength=k)
        total_pts = len(fg_sample)

        palette = []
        for i in range(k):
            if counts[i] == 0:
                continue
            centroid_lab = kmeans.cluster_centers_[i]
            cluster_rgb = np.median(fg_sample[cluster_labels == i], axis=0)
            cluster_rgb = np.clip(cluster_rgb, 0.0, 1.0)
            coverage_pct = round(float(counts[i] / total_pts * 100.0), 1)
            lin_rgb = srgb_to_linear(tuple(cluster_rgb))

            palette.append({
                "rank": i + 1,
                "coverage_pct": coverage_pct,
                "srgb": [round(float(c), 3) for c in cluster_rgb],
                "srgb_linear": [round(float(c), 3) for c in lin_rgb],
                "hex": rgb_to_hex(cluster_rgb),
                "cie_lab": {
                    "L": round(float(centroid_lab[0]), 1),
                    "a": round(float(centroid_lab[1]), 1),
                    "b": round(float(centroid_lab[2]), 1)
                }
            })

        palette = sorted(palette, key=lambda p: p["coverage_pct"], reverse=True)
        for rank, p in enumerate(palette, 1):
            p["rank"] = rank
        return palette

    def detect_specular_highlights(self, crop_rgb: np.ndarray) -> Tuple[np.ndarray, float]:
        """Detects specular highlights (glare) and computes coverage percentage."""
        hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
        # Specular highlight: very high brightness and low saturation
        spec_mask = (hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 45)
        coverage = float(np.sum(spec_mask) / max(1, crop_rgb.shape[0] * crop_rgb.shape[1]) * 100.0)
        return spec_mask, round(coverage, 2)

    def analyze_texture_and_gabor(self, region_crop: np.ndarray) -> Dict[str, Any]:
        """
        Advanced micro-surface texture analysis:
        - Multi-scale Gabor filter bank (4 angles) for grain orientation & isotropy.
        - High-frequency gradient energy.
        - Uniform Local Binary Pattern (LBP) entropy.
        """
        if region_crop.size == 0 or region_crop.shape[0] < 8 or region_crop.shape[1] < 8:
            return {
                "texture_category": "UNKNOWN",
                "gradient_energy": 0.0,
                "lbp_entropy": 0.0,
                "gabor_grain_direction_deg": 0.0,
                "gabor_isotropy_score": 1.0
            }

        gray = cv2.cvtColor(region_crop, cv2.COLOR_RGB2GRAY) if len(region_crop.shape) == 3 else region_crop
        gray_f = gray.astype(np.float32) / 255.0

        # 1. Gradient energy
        gy, gx = np.gradient(gray_f)
        energy = float(np.mean(gx**2 + gy**2))

        # 2. Local Binary Pattern entropy
        radius = 2
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), density=True)
        hist = hist[hist > 0]
        entropy = float(-np.sum(hist * np.log2(hist)))

        # 3. Gabor Filter Bank (orientations: 0, 45, 90, 135 deg)
        angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
        deg_map = [0.0, 45.0, 90.0, 135.0]
        responses = []

        for theta in angles:
            kernel = cv2.getGaborKernel((15, 15), sigma=3.0, theta=theta, lambd=8.0, gamma=0.5, psi=0, ktype=cv2.CV_32F)
            f_img = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
            responses.append(float(np.mean(np.abs(f_img))))

        max_idx = int(np.argmax(responses))
        min_r = min(responses)
        max_r = max(responses)
        isotropy = float(min_r / max(1e-5, max_r))

        # Eliminate forced argmax trap: If surface is isotropic or gradient energy is negligible,
        # do not force a directional grain angle (PIPELINE_SOLUTIONS_SPEC.md § 1.1)
        is_isotropic = bool(isotropy >= 0.72 or energy < 0.004)
        grain_direction = None if is_isotropic else deg_map[max_idx]

        if energy > 0.015:
            cat = "GRAINED_OR_ROUGH"
        elif energy > 0.005:
            cat = "FINE_MATTE_POWDER"
        else:
            cat = "SMOOTH_ISOTROPIC" if is_isotropic else "SMOOTH_SATIN"

        return {
            "gradient_energy": round(energy, 4),
            "lbp_entropy": round(entropy, 2),
            "gabor_grain_direction_deg": grain_direction,
            "gabor_isotropy_score": round(isotropy, 3),
            "is_isotropic": is_isotropic,
            "texture_category": cat
        }

    def compute_lab_histogram(self, crop_rgb: np.ndarray, bins: int = 20) -> Dict[str, List[float]]:
        """Computes normalized 20-bin Lab histograms for structural color comparison."""
        if crop_rgb.size == 0:
            return {"L": [0.0] * bins, "a": [0.0] * bins, "b": [0.0] * bins}

        rgb_norm = crop_rgb.astype(np.float32) / 255.0
        flat_rgb = rgb_norm.reshape(-1, 3)
        xyz = srgb_to_xyz(flat_rgb)
        lab = xyz_to_lab(xyz)

        hist_L, _ = np.histogram(lab[:, 0], bins=bins, range=(0, 100), density=True)
        hist_a, _ = np.histogram(lab[:, 1], bins=bins, range=(-86, 98), density=True)
        hist_b, _ = np.histogram(lab[:, 2], bins=bins, range=(-107, 94), density=True)

        return {
            "L": [round(float(v), 5) for v in hist_L],
            "a": [round(float(v), 5) for v in hist_a],
            "b": [round(float(v), 5) for v in hist_b]
        }

    def _component_mask(self, comp: Dict[str, Any]) -> Optional[np.ndarray]:
        rel = comp.get("mask")
        if not rel or not self.geom_dir:
            return None
        m = cv2.imread(os.path.join(self.geom_dir, rel), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != (self.h, self.w):
            return None
        return m > 127

    @staticmethod
    def make_spec(name: str, rgb, spec_cov: float, tex: Dict[str, Any], rough: float, metallic: float,
                  notes: str, confidence: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        rgb_tup = tuple(float(np.clip(c, 0, 1)) for c in rgb[:3])
        lab = rgb_to_lab(rgb_tup)
        lin_rgb = srgb_to_linear(rgb_tup)
        return {
            "material_name": name,
            "dominant_color": {
                "srgb_display": [round(c, 4) for c in rgb_tup],
                "srgb_linear": [round(c, 4) for c in lin_rgb],
                "hex": rgb_to_hex(rgb_tup),
                "cie_lab": {"L": round(float(lab[0]), 1), "a": round(float(lab[1]), 1), "b": round(float(lab[2]), 1)},
            },
            "specular_coverage_pct": round(spec_cov * 100.0, 2),
            "principled_bsdf": {
                # Display sRGB, for comparisons against rendered images.
                "base_color_rgb": [round(c, 4) for c in rgb_tup],
                "base_color_srgb_linear": [round(c, 4) for c in lin_rgb],
                # Linear: this is what goes into the Base Color socket.
                "base_color_rgba": [round(c, 4) for c in lin_rgb] + [1.0],
                "roughness": round(float(rough), 3),
                "metallic": round(float(metallic), 3),
            },
            "confidence": confidence or {},
            "surface_texture": tex,
            "notes": notes,
        }

    def analyze_component_materials_dynamic(self) -> Dict[str, Any]:
        """
        Per-component colour and BSDF estimates from the Stage 1 masks.
        Components without a mask keep the analysis hint, marked low confidence.
        """
        materials = {}
        comps = (self.geom_doc or {}).get("components") or {}
        for cid, comp in comps.items():
            disp_name = "".join(p.capitalize() for p in cid.split("_")) + "Material"
            words = [cid, comp.get("category"), comp.get("semantic_role")]
            mask = self._component_mask(comp)
            if mask is None or mask.sum() < 64:
                try:
                    from harness.utils.color_math import hex_to_rgb
                    rgb = hex_to_rgb(comp.get("color_hex") or "#808080")
                except (ValueError, TypeError):
                    rgb = (0.5, 0.5, 0.5)
                materials[cid] = self.make_spec(
                    disp_name, rgb, 0.0, {"texture_category": "UNKNOWN"},
                    float(comp.get("estimated_roughness", 0.5)), float(comp.get("estimated_metallic", 0.0)),
                    notes="no component mask: analysis hint, not measured",
                    confidence={"albedo": 0.1, "roughness": 0.1, "metallic": 0.1})
                continue

            meas, _split = measure_and_split(self.srgb_wb, self.lin_wb, mask, words,
                                             roughness_prior=comp.get("estimated_roughness"),
                                             metallic_prior=comp.get("estimated_metallic"),
                                             object_mask=(self.alpha > 0.5) if self.alpha is not None else None)
            ys, xs = np.nonzero(mask)
            crop = self.img_rgb_wb[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy()
            crop_mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            # Outside the mask: fill with the component's median so texture
            # descriptors don't see the neighbouring parts.
            crop[~crop_mask] = np.median(crop[crop_mask], axis=0).astype(np.uint8)
            tex = self.analyze_texture_and_gabor(crop)
            alb = meas["albedo"]
            spec = self.make_spec(
                disp_name, alb["albedo_srgb"], meas["specular_fraction"], tex,
                meas["roughness"]["roughness"], meas["metallic"]["metallic"],
                notes=comp.get("description", ""),
                confidence={"albedo": alb["confidence"], "roughness": meas["roughness"]["confidence"],
                            "metallic": meas["metallic"]["confidence"]})
            spec["estimates"] = {"roughness": meas["roughness"], "metallic": meas["metallic"]}
            pix = self.img_rgb_wb[mask & ~meas["_specular_mask"]]
            spec["color_histogram_lab"] = self.compute_lab_histogram(pix.reshape(-1, 1, 3))
            materials[cid] = spec

        if not materials:
            fg = self._foreground_mask()
            for idx, p in enumerate(self.extract_dominant_palette(fg, k=3)):
                materials[f"palette_material_{idx}"] = self.make_spec(
                    f"PaletteMat{idx}", p["srgb"], 0.0, {"texture_category": "UNKNOWN"}, 0.5, 0.0,
                    notes=f"Auto-extracted dominant palette color {p['hex']}",
                    confidence={"albedo": 0.3, "roughness": 0.1, "metallic": 0.1})
        return materials

    def _foreground_mask(self) -> np.ndarray:
        if self.alpha is not None:
            return (self.alpha > 0.5).astype(np.uint8) * 255
        fg = np.zeros((self.h, self.w), dtype=np.uint8)
        if self.geom_doc and "overall_dimensions" in self.geom_doc:
            bx, by, bw, bh = self.geom_doc["overall_dimensions"]["bbox_pixels"]
            fg[by:by + bh, bx:bx + bw] = 255
        else:
            fg[:] = 255
        return fg

    def generate_palette_swatch_image(self, palette: List[Dict[str, Any]], materials: Dict[str, Any], output_path: str):
        """Generates visual color swatch & material parameter diagnostic image."""
        swatch_h = 130
        swatch_w = 750
        canvas = np.ones((swatch_h * 2 + 70, swatch_w, 3), dtype=np.uint8) * 245

        # Row 1: Dominant Palette Clusters
        cv2.putText(canvas, "DOMINANT PALETTE (K-Means CIE Lab)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)
        x_offset = 20
        block_w = (swatch_w - 40) // max(1, len(palette))
        for p in palette:
            rgb = [int(c * 255) for c in p["srgb"]]
            bgr = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(canvas, (x_offset, 45), (x_offset + block_w - 8, 45 + 65), bgr, -1)
            cv2.rectangle(canvas, (x_offset, 45), (x_offset + block_w - 8, 45 + 65), (180, 180, 180), 1)
            cv2.putText(canvas, f"{p['coverage_pct']}%", (x_offset + 5, 45 + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (50, 50, 50), 1)
            cv2.putText(canvas, p["hex"], (x_offset + 5, 45 + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1)
            x_offset += block_w

        # Row 2: Target Material Colors
        y_m = swatch_h + 40
        cv2.putText(canvas, "COMPONENT MATERIALS (Blender Principled BSDF)", (20, y_m), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2)
        x_offset = 20
        mat_list = list(materials.values())
        block_w = (swatch_w - 40) // max(1, len(mat_list))
        for m in mat_list:
            rgb = [int(c * 255) for c in m["principled_bsdf"]["base_color_rgb"]]
            bgr = (rgb[2], rgb[1], rgb[0])
            cv2.rectangle(canvas, (x_offset, y_m + 15), (x_offset + block_w - 8, y_m + 15 + 65), bgr, -1)
            cv2.rectangle(canvas, (x_offset, y_m + 15), (x_offset + block_w - 8, y_m + 15 + 65), (180, 180, 180), 1)
            short_name = m["material_name"].replace("Material", "")
            cv2.putText(canvas, short_name[:11], (x_offset + 2, y_m + 15 + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 40, 40), 1)
            cv2.putText(canvas, f"R:{m['principled_bsdf']['roughness']}", (x_offset + 2, y_m + 15 + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 80, 80), 1)
            x_offset += block_w

        cv2.imwrite(output_path, canvas)

    def analyze(self, output_json_path: str = "color_texture_design_doc.json", output_vis_path: str = "color_texture_swatches.png") -> Dict[str, Any]:
        print(f"[ColorTextureAnalyzer] Analyzing color and texture for {self.image_path}...")

        fg_mask = self._foreground_mask()

        print("[ColorTextureAnalyzer] Extracting dominant palette via CIE Lab K-Means...")
        palette = self.extract_dominant_palette(fg_mask, k=5)

        print("[ColorTextureAnalyzer] Extracting geometry-driven component materials & BSDF parameters...")
        materials = self.analyze_component_materials_dynamic()

        doc = {
            "meta": {
                "source_image": os.path.basename(self.image_path),
                "framework_version": __version__,
                "geometry_doc_used": bool(self.geom_doc is not None),
                "alpha_used": self.alpha is not None,
                "white_balance": {k: self.wb[k] for k in ("method", "gains", "exposure", "notes")},
                "color_space_note": "base_color_rgba is linear (Blender socket); base_color_rgb is display sRGB",
            },
            "dominant_palette": palette,
            "component_materials": materials
        }

        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        print(f"[ColorTextureAnalyzer] Saved color/texture design doc -> {output_json_path}")

        self.generate_palette_swatch_image(palette, materials, output_vis_path)
        print(f"[ColorTextureAnalyzer] Saved visual swatch image -> {output_vis_path}")

        return doc

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "reference_bottle.jpg"
    geom_doc = sys.argv[2] if len(sys.argv) > 2 else "geometry_design_doc.json"
    analyzer = ColorTextureAnalyzer(target, geom_doc)
    doc = analyzer.analyze()
    print("\n--- Summary of Extracted Colors & Shaders ---")
    for k, m in doc["component_materials"].items():
        rgb = m["principled_bsdf"]["base_color_rgb"]
        rough = m["principled_bsdf"]["roughness"]
        tex = m["surface_texture"].get("texture_category")
        print(f"{m['material_name']:<25}: RGB=({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}) | Rough={rough} | Tex={tex}")
