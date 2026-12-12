"""
Multi-Viewport Renderer (Stage 4)
=================================
Renders the orbit views (``harness/capture/views.py``) and the reference
views (one camera per reference image, 4.4) of the subjects in the open
Blender scene, through the polled capture job (``blender_code.py``).

Per reference view it writes ``reference_<view>.png`` (lit, transparent
background) and ``albedo_<view>.png`` (base colour as emission under the
Standard transform: the render's albedo for colour checks, 4.5).

Writes ``viewport_manifest.json`` with what was actually rendered: one entry
per file, with its camera, the subject's predicted image box and the
projected centre (for the symmetry metric), plus the subject set and any
scene settings that failed to restore.
"""

import json
import os
from typing import Any, Dict, List, Optional

from harness.capture.blender_code import run_capture_job
from harness.capture.views import VIEWS, resolve_reference_cameras
from harness.config import DEFAULT_CONFIG, HarnessConfig
from harness.project_loader import ProjectDefinition

MANIFEST_SCHEMA = 2


class MultiViewportRenderer:
    """Captures orbit and reference views in Blender."""

    def __init__(self, config: Optional[HarnessConfig] = None, send=None):
        self.config = config or DEFAULT_CONFIG
        self._send = send           # tests inject a fake Blender here

    def build_params(self, project: ProjectDefinition, filter_views: str = "all",
                     reference: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        vp = project.viewport or self.config.viewport
        render = project.render or self.config.render
        w = max(256, int(render.resolution[0] * vp.resolution_scale))
        h = max(256, int(render.resolution[1] * vp.resolution_scale))
        views: List[Dict[str, Any]] = [dict(v) for v in VIEWS]
        if filter_views == "primary_ortho":
            views = [v for v in views if v["ortho"]]
        elif filter_views == "none":
            views = []
        if reference is None:
            reference = resolve_reference_cameras(project)["cameras"]
        ref = {name: {k: spec[k] for k in ("azimuth", "elevation", "ortho", "lens", "target_box", "render_size")}
               for name, spec in reference.items()}
        return {
            "output_dir": project.viewports_dir.replace("\\", "/"),
            "resolution": [w, h],
            "samples": int(vp.samples),
            "padding": float(vp.padding_factor),
            "views": views,
            "reference": ref,
            "albedo_pass": True,
        }

    def capture_all(self, project: ProjectDefinition, quality: str = "high",
                    filter_views: str = "all") -> Dict[str, Any]:
        os.makedirs(project.viewports_dir, exist_ok=True)
        vp = project.viewport or self.config.viewport
        refs = resolve_reference_cameras(project)
        params = self.build_params(project, filter_views, refs["cameras"])
        if quality == "fast":
            params["samples"] = max(8, params["samples"] // 4)
        for w in refs["warnings"]:
            print(f"[Capture] WARNING: {w}")
        n_ref = len(params["reference"])
        print(f"[Capture] {len(params['views'])} orbit views at {params['resolution'][0]}x{params['resolution'][1]}, "
              f"{n_ref} reference view(s) (+ albedo), {params['samples']} samples -> {project.viewports_dir}")

        def progress(st):
            print(f"[Capture]   {st.get('done', 0)}/{st.get('total', '?')} rendered")

        status = run_capture_job(
            params, host=self.config.blender.host, port=self.config.blender.port,
            call_timeout=float(self.config.blender.timeout), total_timeout=float(vp.timeout),
            send=self._send, on_progress=progress)

        entries = status.get("results", [])
        for e in entries:
            e["exists"] = os.path.isfile(e["path"])
        orbit = [e for e in entries if e["kind"] == "orbit"]
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "project_name": project.name,
            "viewports_dir": project.viewports_dir,
            "resolution": params["resolution"],
            "total_viewports": len(params["views"]),
            "captured_count": sum(1 for e in orbit if e["exists"]),
            "viewports": orbit,
            "reference_views": [e for e in entries if e["kind"] == "reference"],
            "reference_cameras": {k: dict(v) for k, v in refs["cameras"].items()},
            "reference_warnings": refs["warnings"],
            "subjects": status.get("subjects"),
            "bbox": status.get("bbox"),
            "state_changes": status.get("state_changes", []),
        }
        path = os.path.join(project.viewports_dir, "viewport_manifest.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(f"[Capture] Captured {manifest['captured_count']}/{manifest['total_viewports']} orbit views, "
              f"{sum(1 for e in manifest['reference_views'] if e['exists'])} reference files; manifest {path}")
        if manifest["state_changes"]:
            print(f"[Capture] WARNING: scene settings not restored: {manifest['state_changes']}")
        return manifest
