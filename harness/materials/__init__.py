"""
Stage 2: materials and textures.

- photometry: white balance, specular mask, albedo / roughness / metallic estimates
- surfaces: base / decal split, seamless tiles, normal and roughness maps, decal cut-outs
- nano_banana: Gemini image backend and the manual texture-request fallback
- pbr_engine: PolyHaven detail maps (secondary source)
- material_node_builder: Blender-side material construction from the manifest
- builder: orchestration (writes material_manifest.json, schema 2)
"""

from harness.materials.builder import build_materials
from harness.materials.material_node_builder import build_material_script
from harness.materials.pbr_engine import PBRMaterialEngine, PolyHavenClient

__all__ = ["build_materials", "build_material_script", "PBRMaterialEngine", "PolyHavenClient"]
