"""
Stage 4: Capture
================
Renders the subjects (Stage 3 tags) from the orbit views and from one camera
per reference image, then checks the capture itself:

1. ``MultiViewportRenderer``: polled Blender job, exact framing, camera-aligned
   sun, albedo pass for the reference views, scene state restored.
2. ``ViewportAnalyzer``: fill and clipping per view, bilateral symmetry,
   opposite-view sanity check.
3. Contact sheet (orbit views) and reference sheet (reference vs render).

Writes ``renders/viewports/viewport_manifest.json``,
``reports/viewport_analysis_report.json``, ``reports/viewport_contact_sheet.png``
and ``reports/reference_views_sheet.png``.
"""

import os
from typing import Any, Dict

from harness.analyzers.viewport_analyzer import ViewportAnalyzer
from harness.capture.contact_sheet_generator import ContactSheetGenerator
from harness.capture.multi_viewport_renderer import MultiViewportRenderer
from harness.config import DEFAULT_CONFIG, HarnessConfig
from harness.project_loader import ProjectDefinition


def run_capture(project: ProjectDefinition, config: HarnessConfig = DEFAULT_CONFIG, send=None) -> Dict[str, Any]:
    print(f"\n[Stage:Capture] Starting capture for '{project.name}'...")
    os.makedirs(project.viewports_dir, exist_ok=True)
    os.makedirs(project.reports_dir, exist_ok=True)

    manifest = MultiViewportRenderer(config=config, send=send).capture_all(project)

    report_path = os.path.join(project.reports_dir, "viewport_analysis_report.json")
    analysis = ViewportAnalyzer().analyze_all(manifest, output_report_path=report_path)

    sheets = ContactSheetGenerator()
    contact = sheets.generate(manifest, os.path.join(project.reports_dir, "viewport_contact_sheet.png"),
                              reference_image_path=project.reference_image, project_name=project.name,
                              analysis=analysis)
    ref_sheet = sheets.generate_reference_sheet(
        manifest, os.path.join(project.reports_dir, "reference_views_sheet.png"))

    fr = analysis["framing"]
    subjects = manifest.get("subjects") or {}
    print("\n[Stage:Capture] Complete:")
    print(f"  - Subjects:        {len(subjects.get('objects', []))} ({subjects.get('source')})")
    print(f"  - Orbit views:     {manifest['captured_count']}/{manifest['total_viewports']}")
    print(f"  - Reference views: {len(manifest['reference_cameras'])}")
    if fr["fill_min"] is not None:
        print(f"  - Fill range:      {fr['fill_min']:.0%}-{fr['fill_max']:.0%}, clipped: {fr['clipped_views'] or 'none'}")
    for k, v in analysis["cross_viewport_metrics"].items():
        print(f"  - {k}: {v:.1f}%")
    for d in analysis["defect_warnings"]:
        print(f"  - [{d['severity']}] {d['viewport']}: {d['issue']}")
    print(f"  - Contact sheet:   {contact}")
    if ref_sheet:
        print(f"  - Reference sheet: {ref_sheet}")

    complete = manifest["captured_count"] == manifest["total_viewports"] and not manifest["state_changes"]
    return {
        "status": "success" if complete else "partial",
        "captured_count": manifest["captured_count"],
        "total_viewports": manifest["total_viewports"],
        "manifest": manifest,
        "analysis": analysis,
        "contact_sheet_path": contact,
        "reference_sheet_path": ref_sheet,
        "report_path": report_path,
        "health_score": analysis.get("overall_health_score"),
    }
