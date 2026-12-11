"""
Stage 1: Multi-Modal Image Analysis & PBR Material Retrieval
=============================================================
Orchestrates the unified multi-modal vision and material pipeline:
  0. Reference preparation → grid sheet split, soft-alpha matting of every view
  1. GeminiVisionAnalyzer → Semantic descriptors with per-component boxes
  2. GeometryAnalyzer → Dimensions, shared silhouette profile, component masks
  3. ColorTextureAnalyzer → CIE Lab K-Means palette, Gabor texture isotropy, BSDF
  4. PlacementReportGenerator → 6-view spatial element placement report
  5. PBRMaterialEngine → Queries PolyHaven/ambientCG, downloads maps & procedural fallback
  6. Merges all into master_3d_design_specification.json
"""

import os
import json
from typing import Any, Dict
from harness import __version__

from harness.config import HarnessConfig
from harness.project_loader import ProjectDefinition


def run_analysis(project: ProjectDefinition, config: HarnessConfig) -> Dict[str, Any]:
    """
    Execute Stage 1: Analyze reference image and resolve PBR materials.

    Reads:
        - project.reference_image
        - Optional: projects/<project>/outputs/specs/gemini_vision_analysis.json

    Writes to project.specs_dir:
        - reference_rgba.png, reference_mask.png, segmentation.json, views/
        - gemini_vision_analysis.json (real analysis) or
          gemini_vision_analysis.fallback.json (classical fallback)
        - masks/<component>.png, component_masks.json, component_masks_overlay.png
        - geometry_design_doc.json
        - geometry_analysis_annotated.png
        - color_texture_design_doc.json
        - color_texture_swatches.png
        - placement_report.json
        - material_manifest.json
        - master_3d_design_specification.json
    Writes to project.reports_dir:
        - placement_report.md
    (The structural mesh profile runs in the Compare stage, against the
    generated model.)
    Writes to project.textures_dir:
        - Downloaded or synthesized PBR texture maps per component

    Returns:
        The master design specification dict.
    """
    from harness.analyzers.gemini_analyzer import GeminiVisionAnalyzer
    from harness.analyzers.geometry_analyzer import GeometryAnalyzer
    from harness.analyzers.color_texture_analyzer import ColorTextureAnalyzer
    from harness.analyzers.placement_report_generator import PlacementReportGenerator
    from harness.materials.pbr_engine import PBRMaterialEngine

    image_path = project.reference_image
    output_dir = project.specs_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(project.reports_dir, exist_ok=True)
    os.makedirs(project.textures_dir, exist_ok=True)

    gemini_json = os.path.join(output_dir, "gemini_vision_analysis.json")
    geom_json = os.path.join(output_dir, "geometry_design_doc.json")
    geom_vis = os.path.join(output_dir, "geometry_analysis_annotated.png")
    color_json = os.path.join(output_dir, "color_texture_design_doc.json")
    color_vis = os.path.join(output_dir, "color_texture_swatches.png")
    placement_json = os.path.join(output_dir, "placement_report.json")
    placement_md = os.path.join(project.reports_dir, "placement_report.md")
    material_manifest_json = os.path.join(output_dir, "material_manifest.json")
    master_json = os.path.join(output_dir, "master_3d_design_specification.json")

    print("=" * 76)
    print(f" ADVANCED MULTI-MODAL 2D IMAGE TO 3D DESIGN ANALYSIS FRAMEWORK (v{__version__})")
    print(f" Project: {project.name}")
    print(f" Reference Image: {image_path}")
    print("=" * 76)

    # 0. Reference preparation: grid sheet split + matting
    print("\n>>> STAGE 1.0: REFERENCE MATTING & VIEW SPLITTING")
    from harness.segmentation.reference_views import prepare_reference_views
    seg_doc = prepare_reference_views(project)
    prim = seg_doc["primary"]
    print(f"[Segmentation] Primary reference: backend={prim['backend']} confidence={prim['confidence']}")
    for note in prim.get("notes", []):
        print(f"  - {note}")
    for vname, v in seg_doc.get("views", {}).items():
        print(f"  - view '{vname}': backend={v['backend']} confidence={v['confidence']} bbox={v.get('bbox_xywh')}")
    if seg_doc.get("low_confidence"):
        print(f"[Segmentation] WARNING: low matting confidence for {', '.join(seg_doc['low_confidence'])}; "
              "check the *_mask.png files")
    reference_alpha_path = os.path.join(output_dir, "reference_rgba.png")

    # 1. Gemini Vision Semantic Analysis
    print("\n>>> STAGE 1.1: GEMINI VISION SEMANTIC & TYPOGRAPHY PROFILING")
    from harness.analyzers.gemini_analyzer import is_fallback
    gemini_fallback_json = os.path.join(output_dir, "gemini_vision_analysis.fallback.json")
    gemini_engine = GeminiVisionAnalyzer()
    gemini_doc = gemini_engine.analyze(image_path=image_path, existing_spec_path=gemini_json)
    gemini_doc.setdefault("analysis_meta", {}).setdefault("source_image", os.path.basename(image_path))
    if is_fallback(gemini_doc):
        # Never overwrite (or pose as) the real analysis.
        vision_json = gemini_fallback_json
    else:
        vision_json = gemini_json
        if os.path.exists(gemini_fallback_json):
            os.remove(gemini_fallback_json)
    with open(vision_json, "w", encoding="utf-8") as f:
        json.dump(gemini_doc, f, indent=2)
    print(f"[GeminiVision] Analysis written -> {vision_json}")
    print(f"[GeminiVision] Components Identified: {len(gemini_doc.get('components', []))}")
    for c in gemini_doc.get("components", []):
        print(f"  - {c.get('display_name', c['component_id'])}: {c.get('category')} ({c.get('color_hex', 'N/A')})")
    print(f"[GeminiVision] Typography & Labels: {len(gemini_doc.get('typography_and_labels', []))} found")
    for t in gemini_doc.get("typography_and_labels", []):
        print(f"  - Text '{t.get('text')}': {t.get('font_style')} on {t.get('target_component')} ({t.get('orientation')})")

    if gemini_doc.get("decomposition_mode") == "classical_cv_fallback":
        print("\n" + "!" * 76)
        print(" [Stage 1.1 DIAGNOSTIC] CLASSICAL CV FALLBACK WAS USED FOR COMPONENT SPECIFICATION")
        print("  Confidence is marked 'low'. Semantic vision analysis was not performed.")
        print("  For complex non-axisymmetric objects (cameras, electronics, multi-part assemblies),")
        print("  component boundaries and material estimates are heuristics.")
        print("!" * 76 + "\n")

    # 1.1b Multi-POV Objective Synthesis & Execution (Inheriting from root BaseObjective)
    print("\n>>> STAGE 1.1b: MULTI-POV OBJECTIVE SPECIFICATION SYNTHESIS (BASEOBJECTIVE)")
    from harness.analyzers.objective_generator import ObjectiveGenerator
    obj_script = ObjectiveGenerator.generate_project_objective(project, gemini_doc=gemini_doc)
    multi_pov_spec = {}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("project_objective", obj_script)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for attr_name in dir(mod):
                attr = getattr(mod, attr_name)
                if isinstance(attr, type) and issubclass(attr, mod.BaseObjective) and attr is not mod.BaseObjective:
                    engine_instance = attr(project_dir=project.project_dir)
                    multi_pov_spec = engine_instance.run()
                    break
    except Exception as e:
        print(f"[Stage 1.1b] Multi-POV execution notice: {e}")

    # 2. Geometry Analysis
    print("\n>>> STAGE 1.2: GEOMETRIC PROPORTIONS, RADIAL PROFILE MESH & SILHOUETTE")
    geom_engine = GeometryAnalyzer(image_path, alpha=reference_alpha_path)
    geom_doc = geom_engine.analyze(output_json_path=geom_json, output_vis_path=geom_vis,
                                   gemini_spec_path=vision_json, masks_output_dir=output_dir)
    cm = geom_doc.get("component_masks", {})
    print(f"[Components] {sum(1 for c in geom_doc['components'].values() if c.get('localized'))}/"
          f"{len(geom_doc['components'])} localized; raw overlap {cm.get('raw_overlap_fraction_of_object')}, "
          f"unassigned {cm.get('unassigned_fraction')} of the object -> component_masks_overlay.png")

    # 3. Color & Texture Analysis
    print("\n>>> STAGE 1.3: SCIENTIFIC COLOR PALETTE, CIEDE2000 & SURFACE TEXTURE PROFILING")
    color_engine = ColorTextureAnalyzer(image_path, geometry_doc_path=geom_json)
    color_doc = color_engine.analyze(output_json_path=color_json, output_vis_path=color_vis)

    # 4. Element Placement & Multi-Viewpoint Report
    print("\n>>> STAGE 1.4: ELEMENT PLACEMENT & MULTI-VIEWPOINT SPATIAL SYNTHESIS")
    placement_gen = PlacementReportGenerator(geom_json_path=geom_json, color_json_path=color_json)
    placement_doc = placement_gen.generate_report(output_json=placement_json, output_md=placement_md)

    # 5. PBR Material Retrieval & Download Engine
    print("\n>>> STAGE 1.5: PBR REPOSITORY SEARCH (POLYHAVEN/AMBIENTCG) & TEXTURE DOWNLOAD")
    pbr_engine = PBRMaterialEngine()
    materials_resolved = {}

    components = gemini_doc.get("components", [])
    if not components:
        # Fallback to color doc components if Gemini has none
        components = [{"component_id": "main_body", "category": "metal", "pbr_material_keywords": ["metal"]}]

    for comp in components:
        cid = comp["component_id"]
        cat = comp.get("category", "generic")
        keywords = comp.get("pbr_material_keywords", [cat])
        target_color = comp.get("color_hex")

        # Prioritize physical measured parameters from ColorTextureAnalyzer if available
        comp_mat = color_doc.get("component_materials", {}).get(cid, {}).get("principled_bsdf", {})
        roughness = comp_mat.get("roughness", comp.get("estimated_roughness", 0.5))
        metallic = comp_mat.get("metallic", comp.get("estimated_metallic", 0.0))

        comp_tex_dir = os.path.join(project.textures_dir, cid)
        resolved = pbr_engine.resolve_material(
            component_id=cid,
            keywords=keywords,
            category=cat,
            target_dir=comp_tex_dir,
            target_color_hex=target_color,
            estimated_roughness=roughness,
            estimated_metallic=metallic,
            resolution="1k"
        )
        materials_resolved[cid] = resolved

    with open(material_manifest_json, "w", encoding="utf-8") as f:
        json.dump(materials_resolved, f, indent=2)
    print(f"[PBREngine] Material manifest saved -> {material_manifest_json}")

    # 7. Master Specification Merge
    master_spec = {
        "analysis_meta": {
            "source_image": os.path.basename(image_path),
            "project_name": project.name,
            "project_version": project.version,
            "framework_version": __version__,
            "pipeline": [
                "GeminiVisionAnalyzer",
                "GeometryAnalyzer",
                "ColorTextureAnalyzer",
                "PlacementReportGenerator",
                "PBRMaterialEngine"
            ]
        },
        "segmentation": seg_doc,
        "gemini_vision": gemini_doc,
        "multi_pov_photogrammetry": multi_pov_spec,
        "geometry": geom_doc,
        "materials_and_colors": color_doc,
        "placement_and_viewpoints": placement_doc,
        "pbr_materials": materials_resolved,
    }

    with open(master_json, "w", encoding="utf-8") as f:
        json.dump(master_spec, f, indent=2)

    # 8. Post-Analysis Project Refiner Synthesis (Zero Hardcoded Objects)
    print("\n>>> STAGE 1.7: PROJECT REFINER SYNTHESIS FROM ANALYZED SCHEMA")
    from harness.refiners.refiner_generator import RefinerGenerator
    refiner_path = os.path.join(project.project_dir, "scripts", "refine_geometry.py")
    if not os.path.exists(refiner_path) or not project.refine_script:
        RefinerGenerator.generate_project_refiner(project, output_script_path=refiner_path)

    print("\n" + "=" * 76)
    print(" ANALYSIS COMPLETE — DESIGN SPECIFICATION & PBR TEXTURES GENERATED")
    print(f" 0. Segmentation             : {os.path.join(output_dir, 'segmentation.json')}")
    print(f" 1. Gemini Vision Analysis    : {vision_json}")
    print(f" 2. Multi-POV Objective Spec  : {os.path.join(output_dir, 'multi_pov_dimensional_specification.json')}")
    print(f" 3. Geometry Design Doc       : {geom_json}")
    print(f" 3. Geometry Annotation Image : {geom_vis}")
    print(f" 4. Color & Texture Doc       : {color_json}")
    print(f" 5. Color Swatches Image      : {color_vis}")
    print(f" 6. Placement Report (JSON)   : {placement_json}")
    print(f" 7. Placement Report (Markdown): {placement_md}")
    print(f" 8. Component Masks           : {os.path.join(output_dir, 'component_masks.json')}")
    print(f"10. Material Manifest (JSON)  : {material_manifest_json}")
    print(f"11. Master Specification      : {master_json}")
    print(f"12. Textures Directory        : {project.textures_dir}")
    print("=" * 76)

    return master_spec
