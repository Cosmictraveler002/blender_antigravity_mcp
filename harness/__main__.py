"""
Harness CLI Entry Point
========================
Usage:
    python -m harness run <project-name> [--stage <stage>] [--dry-run]
    python -m harness list
    python -m harness info <project-name>
    python -m harness doctor
"""

import sys
import os
import argparse
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from harness import __version__, __harness_name__
from harness.config import DEFAULT_CONFIG
from harness.project_loader import load_project, discover_projects, list_projects
from harness.pipeline import STAGE_ORDER


def cmd_run(args):
    """Execute the pipeline for a project."""
    print("=" * 76)
    print(f" {__harness_name__} v{__version__}")
    print(f" Project: {args.project}")
    print(f" Stage:   {args.stage or 'all'}")
    print(f" Dry Run: {args.dry_run}")
    print("=" * 76)

    harness_root = os.getcwd()
    project = load_project(args.project, harness_root)

    print(f"\n[Config] Project '{project.name}' loaded from {project.project_dir}")
    print(f"[Config] Reference: {project.reference_image}")
    print(f"[Config] Object Type: {project.object_type}")

    # Import pipeline stages
    from harness.pipeline.stage_analyze import run_analysis
    from harness.pipeline.stage_generate import run_generation
    from harness.pipeline.stage_capture import run_capture
    from harness.pipeline.stage_compare import run_comparison
    from harness.pipeline.stage_refine import run_refinement
    from harness.pipeline.stage_report import run_report
    from harness.pipeline.stage_materials import run_materials

    stages = {
        "analyze": run_analysis,
        "materials": run_materials,   # part of analyze; runnable alone
        "generate": run_generation,
        "capture": run_capture,
        "compare": run_comparison,
        "refine": run_refinement,
        "report": run_report,
    }

    valid_stages = list(STAGE_ORDER)
    stage_order = list(STAGE_ORDER)

    if args.stage:
        if args.stage not in stages:
            print(f"ERROR: Unknown stage '{args.stage}'. Valid: {', '.join(valid_stages + ['materials'])}")
            sys.exit(1)
        stage_order = [args.stage]

    for stage_name in stage_order:
        print(f"\n{'=' * 76}")
        print(f" STAGE: {stage_name.upper()}")
        print(f"{'=' * 76}")

        if args.dry_run:
            print(f"  [DRY RUN] Would execute stage '{stage_name}'")
            continue

        t0 = time.time()
        try:
            stages[stage_name](project, DEFAULT_CONFIG)
            elapsed = time.time() - t0
            print(f"\n  [DONE] Stage '{stage_name}' completed in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"\n  [FAIL] Stage '{stage_name}' failed after {elapsed:.1f}s: {e}")
            if not args.continue_on_error:
                sys.exit(1)

    print(f"\n{'=' * 76}")
    print(" PIPELINE COMPLETE")
    print(f"{'=' * 76}")


def cmd_list(args):
    """List all discovered projects."""
    list_projects()


def cmd_info(args):
    """Show detailed info about a project."""
    project = load_project(args.project)
    print(f"Project: {project.name}")
    print(f"Version: {project.version}")
    print(f"Type:    {project.object_type}")
    print(f"Dir:     {project.project_dir}")
    print(f"Ref:     {project.reference_image}")
    print(f"Gen:     {project.generate_script or 'N/A'}")
    print(f"Verify:  {project.verify_script or 'N/A'}")
    if project.convergence:
        c = project.convergence
        print(f"Convergence: max_iter={c.max_iterations}, dE<{c.ciede2000_threshold}, SSIM>{c.ssim_threshold}")
    if project.render:
        r = project.render
        print(f"Render: {r.resolution[0]}x{r.resolution[1]}, {r.samples}spp, {r.view_transform}")


def cmd_doctor(args):
    """Check the Blender connection and version support."""
    from harness.blender.compat import probe_blender
    cfg = DEFAULT_CONFIG.blender
    print(f"Blender endpoint: {cfg.host}:{cfg.port} (timeout {cfg.timeout:.0f}s)")
    info = probe_blender(host=cfg.host, port=cfg.port, timeout=min(cfg.timeout, 30.0))
    if info.get("status") != "success":
        print(f"  [FAIL] {info.get('error_type', 'error')}: {info.get('message')}")
        sys.exit(1)
    support = info["support"]
    tag = {"supported": "OK", "untested_newer": "WARN", "too_old": "FAIL"}[support["status"]]
    print(f"  [{tag}] Blender {info['version_string']} - {support['message']}")
    print(f"  EEVEE engine id: {info.get('eevee_engine')}")
    print(f"  Render engines:  {', '.join(info.get('engines', []))}")
    print(f"  'Standard' view transform available: {'Standard' in info.get('view_transforms', [])}")
    if not support["supported"]:
        sys.exit(1)


def cmd_benchmark(args):
    """Run the benchmark measurements for a project and write benchmark.json."""
    from harness.benchmark import run_benchmark
    project = load_project(args.project)
    report = run_benchmark(project, out_dir=args.out)
    s1 = report["stage1"]
    print(f"Benchmark ({project.name}) -> {report['_path']}")
    for name, v in s1["views"].items():
        iou = v["hand_checked_iou"]
        print(f"  {name:10s} {v['backend']:9s} conf={v['confidence']:.3f} bbox={v['bbox_xywh']} "
              f"label_clear={v['label_corner_clear']} iou={'n/a' if iou is None else iou}")
    c = s1["components"]
    print(f"  components: {c['localized']}/{c['count']} localized ({c['analysis_mode']}), "
          f"raw overlap {c['raw_overlap_fraction_of_object']}, unassigned {c['unassigned_fraction']}")
    if c["empty_after_refinement"]:
        print(f"  boxes that miss the object: {', '.join(c['empty_after_refinement'])}")


def main():
    parser = argparse.ArgumentParser(
        prog="harness",
        description=f"{__harness_name__} v{__version__} - Multi-project 2D->3D reconstruction pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # run
    run_parser = subparsers.add_parser("run", help="Execute pipeline for a project")
    run_parser.add_argument("project", help="Project name (directory name under projects/)")
    run_parser.add_argument("--stage", choices=list(STAGE_ORDER) + ["materials"],
                           help="Run only a specific stage (default: all)")
    run_parser.add_argument("--dry-run", action="store_true", help="Show what would run without executing")
    run_parser.add_argument("--continue-on-error", action="store_true", help="Don't stop on stage failure")
    run_parser.set_defaults(func=cmd_run)

    # list
    list_parser = subparsers.add_parser("list", help="List all discovered projects")
    list_parser.set_defaults(func=cmd_list)

    # info
    info_parser = subparsers.add_parser("info", help="Show project details")
    info_parser.add_argument("project", help="Project name")
    info_parser.set_defaults(func=cmd_info)

    # doctor
    doctor_parser = subparsers.add_parser("doctor", help="Check Blender connection and version support")
    doctor_parser.set_defaults(func=cmd_doctor)

    # benchmark
    bench_parser = subparsers.add_parser("benchmark", help="Measure the refactor benchmarks on a project")
    bench_parser.add_argument("project", help="Project name (the main benchmark is nexus_camera)")
    bench_parser.add_argument("--out", default=None, help="Output folder (default: the project's reports folder)")
    bench_parser.set_defaults(func=cmd_benchmark)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
