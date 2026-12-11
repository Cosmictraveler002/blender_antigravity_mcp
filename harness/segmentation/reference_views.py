"""
Stage 1 reference preparation: split the grid sheet (if the project has
one), matte the primary reference and every view, and record what ran.

Writes to ``<specs_dir>``:
  reference_rgba.png, reference_mask.png   primary reference cutout + mask
  views/<view>.png                         sheet cells at sheet resolution
  views/<view>_rgba.png, <view>_mask.png   per-view cutouts + masks
  segmentation.json                        backend, confidence, notes, boxes
"""

import json
import os
from typing import Any, Dict, Optional

from harness.segmentation.grid_sheet import split_grid_sheet
from harness.segmentation.matting import matte_file

SEGMENTATION_SCHEMA_VERSION = 1


def prepare_reference_views(project, backend: Optional[str] = None) -> Dict[str, Any]:
    specs = project.specs_dir
    os.makedirs(specs, exist_ok=True)
    backend = backend or (project.segmentation or {}).get("backend")

    primary = matte_file(
        project.reference_image,
        rgba_path=os.path.join(specs, "reference_rgba.png"),
        mask_path=os.path.join(specs, "reference_mask.png"),
        backend=backend,
    )
    doc: Dict[str, Any] = {
        "schema_version": SEGMENTATION_SCHEMA_VERSION,
        "primary": {
            "source": os.path.relpath(project.reference_image, project.project_dir).replace("\\", "/"),
            "rgba": "reference_rgba.png",
            "mask": "reference_mask.png",
            **primary.to_dict(),
        },
        "views": {},
    }

    sheet = getattr(project, "reference_sheet", None)
    if sheet is not None:
        views_dir = os.path.join(specs, "views")
        cells = split_grid_sheet(sheet.path, views_dir, sheet.views, layout=sheet.layout)
        doc["sheet"] = {
            "source": os.path.relpath(sheet.path, project.project_dir).replace("\\", "/"),
            "layout": list(sheet.layout) if sheet.layout else "detected",
        }
        for name, cell in cells.items():
            res = matte_file(
                cell["path"],
                rgba_path=os.path.join(views_dir, f"{name}_rgba.png"),
                mask_path=os.path.join(views_dir, f"{name}_mask.png"),
                backend=backend,
            )
            doc["views"][name] = {
                "image": f"views/{name}.png",
                "rgba": f"views/{name}_rgba.png",
                "mask": f"views/{name}_mask.png",
                "sheet_box_xyxy": cell["sheet_box_xyxy"],
                **res.to_dict(),
            }

    low = [k for k, v in doc["views"].items() if v["confidence"] < 0.6]
    if primary.confidence < 0.6:
        low.insert(0, "primary")
    doc["low_confidence"] = low

    with open(os.path.join(specs, "segmentation.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc
