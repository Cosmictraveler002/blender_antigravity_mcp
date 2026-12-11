"""
Stage 2 (materials): photo-derived textures and the material manifest
=====================================================================
Runs at the end of ``analyze`` and on its own with
``python -m harness run <project> --stage materials`` (for example after
dropping a ``result.png`` into ``outputs/texture_requests/<component>/``).

See ``harness/materials/builder.py`` for inputs, outputs and settings.
"""

import os
from typing import Any, Dict

from harness.config import HarnessConfig
from harness.project_loader import ProjectDefinition


def run_materials(project: ProjectDefinition, config: HarnessConfig = None) -> Dict[str, Any]:
    from harness.materials.builder import build_materials

    print("\n>>> STAGE 2: MATERIALS (PHOTO-DERIVED TEXTURES, DECALS, BSDF VALUES)")
    manifest = build_materials(project)
    ph = manifest["photometry"]
    print(f"[Materials] White balance: {ph['method']} gains={ph['gains']} exposure={ph['exposure']}")
    for note in ph.get("notes", []):
        print(f"  - {note}")
    pending = []
    for cid, c in manifest["components"].items():
        base = c.get("base", {})
        print(f"[Materials] {cid:<24} {c['source']:<13} albedo {c.get('hex')} "
              f"rough {c.get('roughness'):.2f} metal {c.get('metallic'):.2f} "
              f"base={base.get('kind')}/{base.get('source')} decals={len(c.get('decals', []))}")
        for note in c.get("notes", []):
            print(f"    - {note}")
        if c.get("texture_request"):
            pending.append(c["texture_request"])
    if pending:
        print("[Materials] Texture requests written (paste prompt.md into an image generator, save result.png "
              "next to it, re-run '--stage materials'):")
        for p in pending:
            print(f"    outputs/{p}")
    print(f"[Materials] Manifest -> {os.path.join(project.specs_dir, 'material_manifest.json')}")
    return manifest
