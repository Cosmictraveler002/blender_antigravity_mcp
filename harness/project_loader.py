"""
Project Loader
===============
Discovers and validates projects under the projects/ directory.
Each project must contain a project.yaml manifest.
"""

import os
import sys
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

from harness.config import DEFAULT_CONFIG, HarnessConfig, ConvergenceConfig, RenderConfig, ViewportCaptureConfig


@dataclass
class ReferenceSheet:
    """A grid sheet holding several reference views (project.yaml ``reference_sheet``)."""
    path: str                                   # absolute path to the sheet image
    views: List[str]                            # cell names, row-major; "" skips a cell
    layout: Optional[Tuple[int, int]] = None    # (rows, cols) when the sheet has no grid lines


@dataclass
class ProjectDefinition:
    """Validated project definition from project.yaml."""
    name: str
    version: str
    object_type: str
    project_dir: str  # Absolute path to project root
    reference_image: str  # Absolute path to reference image

    # Script paths (absolute)
    generate_script: Optional[str] = None
    verify_script: Optional[str] = None
    refine_script: Optional[str] = None
    objective_script: Optional[str] = None

    execution_mode: str = "socket_client"

    # Optional multi-view grid sheet and segmentation settings
    reference_sheet: Optional[ReferenceSheet] = None
    segmentation: Dict[str, Any] = field(default_factory=dict)
    # Stage 2 material settings (see harness/materials/builder.py)
    materials: Dict[str, Any] = field(default_factory=dict)
    # Stage 3 settings (see harness/pipeline/stage_generate.py)
    generate: Dict[str, Any] = field(default_factory=dict)

    # Override-able config
    convergence: Optional[ConvergenceConfig] = None
    render: Optional[RenderConfig] = None
    viewport: Optional[ViewportCaptureConfig] = None

    # Output directories (absolute)
    outputs_dir: str = ""
    renders_dir: str = ""
    viewports_dir: str = ""
    specs_dir: str = ""
    reports_dir: str = ""
    textures_dir: str = ""

    # Raw YAML content
    raw_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.outputs_dir = os.path.join(self.project_dir, "outputs")
        self.renders_dir = os.path.join(self.outputs_dir, "renders")
        self.viewports_dir = os.path.join(self.renders_dir, "viewports")
        self.specs_dir = os.path.join(self.outputs_dir, "specs")
        self.reports_dir = os.path.join(self.outputs_dir, "reports")
        self.textures_dir = os.path.join(self.outputs_dir, "textures")

    def harness_env(self, config: Optional[HarnessConfig] = None) -> Dict[str, str]:
        """
        Environment contract for project scripts (see AGENT.md section 4).

        The same dict is given to host-side scripts (subprocess environment) and
        to bpy scripts sent to Blender (injected by ``send_blender_script``).
        """
        config = config or DEFAULT_CONFIG
        convergence = self.convergence or config.convergence
        env = {
            "HARNESS_PROJECT_NAME": self.name,
            "HARNESS_PROJECT_DIR": self.project_dir,
            "HARNESS_REFERENCE_IMAGE": self.reference_image,
            "HARNESS_SPEC_DIR": self.specs_dir,
            "HARNESS_GEOM_JSON": os.path.join(self.specs_dir, "geometry_design_doc.json"),
            "HARNESS_COLOR_JSON": os.path.join(self.specs_dir, "color_texture_design_doc.json"),
            "HARNESS_MASTER_SPEC_JSON": os.path.join(self.specs_dir, "master_3d_design_specification.json"),
            "HARNESS_MULTI_POV_JSON": os.path.join(self.specs_dir, "multi_pov_dimensional_specification.json"),
            "HARNESS_MATERIAL_MANIFEST": os.path.join(self.specs_dir, "material_manifest.json"),
            "HARNESS_RENDER_DIR": self.renders_dir,
            "HARNESS_VIEWPORT_DIR": self.viewports_dir,
            "HARNESS_REPORTS_DIR": self.reports_dir,
            "HARNESS_TEXTURE_DIR": self.textures_dir,
            "HARNESS_COMPARISON_JSON": os.path.join(self.reports_dir, "comparison_report.json"),
            "HARNESS_MAX_ITERATIONS": str(convergence.max_iterations),
            "HARNESS_CONVERGENCE_THRESHOLD": str(convergence.geometry_score_threshold * 100),
            "HARNESS_CIEDE2000_THRESHOLD": str(convergence.ciede2000_threshold),
            "HARNESS_GENERATE_SCRIPT": self.generate_script or "",
            "HARNESS_OBJECTIVE_SCRIPT": self.objective_script or "",
            "BLENDER_HOST": config.blender.host,
            "BLENDER_PORT": str(config.blender.port),
            "BLENDER_TIMEOUT": str(config.blender.timeout),
        }
        return {k: str(v) for k, v in env.items()}


def _resolve_path(project_dir: str, relative_path: str) -> str:
    """Resolve a path relative to the project directory."""
    return os.path.normpath(os.path.join(project_dir, relative_path))


def load_project(project_name: str, harness_root: Optional[str] = None) -> ProjectDefinition:
    """
    Load and validate a single project by name.

    Args:
        project_name: Name of the project directory under projects/.
        harness_root: Root directory of the harness (defaults to cwd).

    Returns:
        Validated ProjectDefinition instance.

    Raises:
        FileNotFoundError: If project directory or manifest doesn't exist.
        ValueError: If required fields are missing from project.yaml.
    """
    if harness_root is None:
        harness_root = os.getcwd()

    project_dir = os.path.join(harness_root, DEFAULT_CONFIG.projects_dir, project_name)
    manifest_path = os.path.join(project_dir, "project.yaml")

    if not os.path.isdir(project_dir):
        raise FileNotFoundError(f"Project directory not found: {project_dir}")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Project manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"project.yaml must be a mapping: {manifest_path}")

    # Validate required fields
    required_fields = ["name", "object_type", "reference_image"]
    for field_name in required_fields:
        if field_name not in cfg:
            raise ValueError(f"project.yaml missing required field: '{field_name}'")

    # Resolve reference image
    ref_image = _resolve_path(project_dir, cfg["reference_image"])
    if not os.path.isfile(ref_image):
        raise FileNotFoundError(f"Reference image not found: {ref_image}")

    # Resolve scripts
    scripts = cfg.get("blender_scripts", {})
    gen_script = None
    if "generate" in scripts:
        gen_script = _resolve_path(project_dir, scripts["generate"])
    verify_script = None
    if "verify" in scripts:
        verify_script = _resolve_path(project_dir, scripts["verify"])
    refine_script = None
    if "refine" in scripts:
        refine_script = _resolve_path(project_dir, scripts["refine"])
    elif verify_script:
        refine_script = verify_script
    objective_script = None
    if "objective" in scripts:
        objective_script = _resolve_path(project_dir, scripts["objective"])

    # Parse convergence overrides
    convergence = None
    if "convergence" in cfg:
        conv_cfg = cfg["convergence"]
        convergence = ConvergenceConfig(
            max_iterations=conv_cfg.get("max_iterations", DEFAULT_CONFIG.convergence.max_iterations),
            ciede2000_threshold=conv_cfg.get("ciede2000_threshold", DEFAULT_CONFIG.convergence.ciede2000_threshold),
            ssim_threshold=conv_cfg.get("ssim_threshold", DEFAULT_CONFIG.convergence.ssim_threshold),
            geometry_score_threshold=conv_cfg.get("geometry_score_threshold", DEFAULT_CONFIG.convergence.geometry_score_threshold),
        )

    # Parse render overrides
    render = None
    if "render" in cfg:
        r_cfg = cfg["render"]
        res = r_cfg.get("resolution", list(DEFAULT_CONFIG.render.resolution))
        render = RenderConfig(
            resolution=tuple(res),
            view_transform=r_cfg.get("view_transform", DEFAULT_CONFIG.render.view_transform),
            samples=r_cfg.get("samples", DEFAULT_CONFIG.render.samples),
        )

    # Parse viewport capture overrides
    viewport = None
    if "viewport_capture" in cfg:
        vp_cfg = cfg["viewport_capture"]
        viewport = ViewportCaptureConfig(
            enabled=vp_cfg.get("enabled", DEFAULT_CONFIG.viewport.enabled),
            resolution_scale=vp_cfg.get("resolution_scale", DEFAULT_CONFIG.viewport.resolution_scale),
            samples=vp_cfg.get("samples", DEFAULT_CONFIG.viewport.samples),
            padding_factor=vp_cfg.get("padding_factor", DEFAULT_CONFIG.viewport.padding_factor),
            camera_distance_factor=vp_cfg.get("camera_distance_factor", DEFAULT_CONFIG.viewport.camera_distance_factor),
            include_gemini_analysis=vp_cfg.get("include_gemini_analysis", DEFAULT_CONFIG.viewport.include_gemini_analysis),
            timeout=float(vp_cfg.get("timeout", DEFAULT_CONFIG.viewport.timeout)),
        )

    # Optional reference grid sheet
    reference_sheet = None
    if cfg.get("reference_sheet"):
        rs = cfg["reference_sheet"]
        if not isinstance(rs, dict) or "path" not in rs or not rs.get("views"):
            raise ValueError("project.yaml reference_sheet needs 'path' and a 'views' list")
        sheet_path = _resolve_path(project_dir, rs["path"])
        if not os.path.isfile(sheet_path):
            raise FileNotFoundError(f"Reference sheet not found: {sheet_path}")
        layout = rs.get("layout")
        if layout is not None and (len(layout) != 2 or min(layout) < 1):
            raise ValueError("project.yaml reference_sheet.layout must be [rows, cols]")
        reference_sheet = ReferenceSheet(
            path=sheet_path,
            views=[str(v) if v else "" for v in rs["views"]],
            layout=tuple(int(v) for v in layout) if layout else None,
        )

    project = ProjectDefinition(
        name=cfg["name"],
        version=cfg.get("version", "1.0.0"),
        object_type=cfg["object_type"],
        project_dir=project_dir,
        reference_image=ref_image,
        generate_script=gen_script,
        verify_script=verify_script,
        refine_script=refine_script,
        objective_script=objective_script,
        execution_mode=cfg.get("execution_mode", "socket_client"),
        reference_sheet=reference_sheet,
        segmentation=dict(cfg.get("segmentation") or {}),
        materials=dict(cfg.get("materials") or {}),
        generate=dict(cfg.get("generate") or {}),
        convergence=convergence,
        render=render,
        viewport=viewport,
        raw_config=cfg,
    )

    # Ensure output directories exist
    for d in [project.outputs_dir, project.renders_dir, project.viewports_dir,
              project.specs_dir, project.reports_dir, project.textures_dir]:
        os.makedirs(d, exist_ok=True)

    return project


def discover_projects(harness_root: Optional[str] = None) -> List[str]:
    """
    Discover all valid project names in the projects/ directory.

    Returns:
        List of project directory names that contain a project.yaml.
    """
    if harness_root is None:
        harness_root = os.getcwd()

    projects_dir = os.path.join(harness_root, DEFAULT_CONFIG.projects_dir)
    if not os.path.isdir(projects_dir):
        return []

    found = []
    for entry in sorted(os.listdir(projects_dir)):
        full_path = os.path.join(projects_dir, entry)
        if os.path.isdir(full_path) and os.path.isfile(os.path.join(full_path, "project.yaml")):
            found.append(entry)
    return found


def list_projects(harness_root: Optional[str] = None) -> None:
    """Print a formatted list of discovered projects."""
    projects = discover_projects(harness_root)
    if not projects:
        print("No projects found in projects/ directory.")
        return

    print(f"Found {len(projects)} project(s):")
    for name in projects:
        try:
            proj = load_project(name, harness_root)
            print(f"  - {name}: {proj.name} (v{proj.version}) [{proj.object_type}]")
        except Exception as e:
            print(f"  - {name}: ERROR - {e}")
