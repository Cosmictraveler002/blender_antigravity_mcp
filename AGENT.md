# AGENT.md — Autonomous Agent Operational Guide

> **Target Audience**: AI Coding & Reasoning Agents (e.g. Antigravity, Gemini, Claude) operating in this repository.

---

## 1. System Architecture & Core Philosophy

This repository is an **automated 2D image to 3D Blender reconstruction & closed-loop self-refining harness**. It is structured into two strictly decoupled layers:

1. **The Harness (`harness/`)**: Object-agnostic, reusable engine containing computer vision algorithms, comparison metrics, closed-loop controllers, Blender socket client, and CLI orchestration.
2. **Projects (`projects/<name>/`)**: Object-specific configurations, reference photographs, procedural Blender generation scripts, and generated artifacts.

### ⛔ Critical Agent Guardrails
- **NEVER put project-specific logic or component names in `harness/`**. Terms like `"BottleBody"`, `"BambooCap"`, or bottle dimensions MUST NOT exist in `harness/`. The harness must remain 100% object-agnostic.
- **MANDATORY POST-STAGE 1 REQUIREMENT**: In every new project, after Stage 1 analysis produces the specifications, the LLM/Agent MUST generate BOTH `scripts/generate_<name>.py` AND `scripts/refine_<name>.py` (subclassing `BaseRefinementEngine`) before running Stage 2 and Stage 4.
- **NEVER hardcode absolute paths in project scripts**. Always resolve paths relative to `os.path.dirname(__file__)` or inspect `os.environ` keys injected by the harness.
- **NEVER run long-running Blender operations without socket timeout handling**. The socket client timeout defaults to 60 s (`BLENDER_TIMEOUT`); pass `timeout=` for long jobs. `send_blender_code` never raises for transport problems: always check `is_error(response)` and `response["error_type"]` (`connection`, `timeout`, `protocol`, `execution`).
- **NEVER compare rendered images using raw RGB Euclidean distance**. Always use perceptual CIE $L^*a^*b^*$ and **CIEDE2000 ($\Delta E_{00}$)** from `harness.utils.color_math`.
- **NEVER alter color math implementations in individual files**. Use canonical functions from `harness.utils.color_math`.
- **APU ENVIRONMENT RULE**: On systems without discrete NVIDIA GPUs (e.g. AMD Ryzen APUs, Intel Iris Xe), the pipeline operates on Tier 3 with OpenCL acceleration. Do not attempt to force PyTorch CUDA or allocate GPU-exclusive VRAM.
- **LOW-CONFIDENCE JOINT RULE**: When `snapping_confidence == 0.0` for a component (unverified semantic prior), Stage 3 verification automatically widens geometric tolerances by $2.5\times$ ($0.05 \to 0.125$ error, $0.08 \to 0.20$ structural). Do not trigger structural rebuilds on unverified boundaries unless the widened threshold is exceeded.
- **MATERIALS RULE**: Build materials from `outputs/specs/material_manifest.json` (schema 2) by running `outputs/specs/apply_materials.py` in Blender after the geometry exists. Set the custom property `component_id` on each object (or name objects after the component ids). Base colours in the manifest are **linear** (`albedo_linear`); never paste display sRGB values into a Base Color socket. A decal needs a UV map named as in the manifest (`decal_<component>_<n>`) on the object it goes on.
- **STAGE SEQUENCE GUARDRAIL**: Pipeline stages MUST be executed in strictly linear order: `Stage 1 (Analyze)` $\to$ `Stage 2 (Generate)` $\to$ `Stage Capture (Multi-Viewport)` $\to$ `Stage 3 (Compare)` $\to$ `Stage 4 (Refine)` $\to$ `Stage 5 (Report)`. Never skip or reorder stages.
- **STAGE 1 ARTIFACT INVARIANT**: Stage 2 generation is strictly blocked until all Stage 1 specification artifacts exist in `outputs/specs/` (`multi_pov_dimensional_specification.json`, `multi_pov_dimensional_report.md`, `geometry_design_doc.json`, `geometry_analysis_annotated.png`, `color_texture_design_doc.json`, `color_texture_swatches.png`, `placement_report.json`, `placement_report.md`, `segmentation.json`, `reference_rgba.png`, `material_manifest.json`, `apply_materials.py`, `master_3d_design_specification.json`). Crucially, `master_3d_design_specification.json` is synthesized directly from `multi_pov_dimensional_specification.json` (alongside segmentation, vision, geometry and color/texture analysis) and serves as the single source of truth used for generating the 3D model in Stage 2.
- **STAGE 3 DUAL GEOMETRY INVARIANT**: In Stage 3, the rendered image MUST be analyzed with the exact same `GeometryAnalyzer` used on the reference image, outputting `render_geometry_doc.json` and `render_geometry_annotated.png`. Raw pixel-only comparisons without dual geometric decomposition are forbidden.
- **STAGE 4 AUTO-REBUILD ESCALATION**: When `comparison_report.json` flags structural recommendations (`requires_rebuild == True`, aspect error $> 3.0\%$, height error $> 8.0\%$, or contour MAE $> 0.040$), the refiner MUST escalate to `trigger_rebuild()` to regenerate geometry procedurally (max 2 rebuilds) before attempting micro-vertex tweaks.
- **STAGE 5 COMPLETION INVARIANT**: A project is only complete when all multi-gate convergence thresholds are met (Fidelity $\ge 92.0\%$, Aspect $\le 2.0\%$, Height $\le 0.8\%$, $\Delta E_{00} \le 6.5$, Contour MAE $\le 0.040$) or max iterations exhausted, and Stage 5 has emitted `final_report.md` (with 360° contact sheet) and `final_report.json`.

---

## 2. Directory Ownership & Contract

| Path | Purpose | Editable by Agent? |
| :--- | :--- | :--- |
| `harness/` | Reusable core engine (analyzers, capture, comparators, refiners, pipeline orchestration) | ✅ Only when improving reusable algorithms or adding harness capabilities |
| `harness/capture/` | 14-camera spherical orbit renderer, contact sheet generator, and Blender bpy capture scripts | ✅ Only for system-wide capture improvements |
| `projects/<name>/project.yaml` | Project manifest declaring inputs, scripts, tolerances, and viewport capture settings | ✅ Always when configuring or tweaking a project |
| `projects/<name>/reference/` | Reference images (ground truth) | ⚠️ Read-only (do not overwrite original reference) |
| `projects/<name>/scripts/` | Procedural scripts (`generate_*.py`, `refine_*.py`, `verify_*.py`) | ✅ Main working area for object-specific 3D modeling & refinement |
| `projects/<name>/outputs/` | Pipeline outputs (`renders/`, `renders/viewports/`, `specs/`, `reports/`, `textures/`) | 🤖 Generated automatically by the harness |
| `mcp_server/` | Fast stdio binary MCP server and Blender addon | ✅ For MCP protocol fixes or new tools |

---

## 3. The 6-Stage Pipeline Workflow

Every 3D reconstruction follows this deterministic sequence:

```mermaid
graph TD
    Ref[Reference Images Multi-POV] --> S1[Stage 1: Analyze]
    S1 --> MultiPOVSpec[multi_pov_dimensional_specification.json]
    S1 --> SubSpecs[Analyzers: Geometry, Color, Placement, Structural]
    MultiPOVSpec --> MasterSpec[master_3d_design_specification.json]
    SubSpecs --> MasterSpec
    MasterSpec -->|Primary Blueprint for Model Generation| S2[Stage 2: Generate 3D Model]
    S2 --> Render[Initial Render PNG]
    Render --> S_Cap[Stage: Capture]
    S_Cap --> VP_Renders[14 Viewport PNGs & Contact Sheet]
    VP_Renders --> S3[Stage 3: Compare]
    MasterSpec --> S3
    S3 --> CompReport[Comparison Report & Scores]
    CompReport --> S4[Stage 4: Refine]
    S4 -->|Iterate until convergence| S2
    S4 --> FinalData[Refinement Log]
    FinalData --> S5[Stage 5: Report]
    S5 --> MarkdownDoc[Final Report MD & JSON with 360 Contact Sheet]
```

### Command Reference
```bash
# Run entire pipeline
python -m harness run <project_name>

# Run individual stages
python -m harness run <project_name> --stage analyze
python -m harness run <project_name> --stage generate
python -m harness run <project_name> --stage capture   # 14-camera 360° orbit & analysis
python -m harness run <project_name> --stage compare
python -m harness run <project_name> --stage refine
python -m harness run <project_name> --stage report

# Preview execution without modifying files
python -m harness run <project_name> --dry-run
```

---

## 4. Environment Variables Contract for Project Scripts

When Stage 2 (`generate`) or Stage 4 (`refine`) invokes a project script, the harness injects the following environment variables. This holds both for host-side scripts (run as a subprocess) and for bpy scripts sent to Blender: those are sent with `send_blender_script`, which also sets `__file__` to the script path and `__name__ = "__main__"`. The full contract is built by `ProjectDefinition.harness_env()`.

| Variable | Description |
| :--- | :--- |
| `HARNESS_PROJECT_NAME` / `HARNESS_PROJECT_DIR` | Project display name / absolute project root |
| `HARNESS_REFERENCE_IMAGE` | Absolute path to the reference image |
| `HARNESS_SPEC_DIR` | Absolute path to `projects/<project>/outputs/specs/` |
| `HARNESS_MASTER_SPEC_JSON` | Absolute path to `master_3d_design_specification.json` (compiled blueprint for model generation) |
| `HARNESS_MULTI_POV_JSON` | Absolute path to `multi_pov_dimensional_specification.json` (multi-viewpoint photogrammetry) |
| `HARNESS_MATERIAL_MANIFEST` | Absolute path to `material_manifest.json` |
| `HARNESS_REPORTS_DIR` | Absolute path to `projects/<project>/outputs/reports/` |
| `HARNESS_COMPARISON_JSON` | Absolute path to `comparison_report.json` |
| `HARNESS_GENERATE_SCRIPT`, `HARNESS_OBJECTIVE_SCRIPT` | Absolute paths of the project's generate / objective scripts ('' if not configured) |
| `HARNESS_MAX_ITERATIONS`, `HARNESS_CONVERGENCE_THRESHOLD`, `HARNESS_CIEDE2000_THRESHOLD` | Convergence settings |
| `BLENDER_HOST`, `BLENDER_PORT`, `BLENDER_TIMEOUT` | Blender endpoint (lets host-side scripts reach the same Blender) |
| `HARNESS_GEOM_JSON` | Absolute path to `geometry_design_doc.json` |
| `HARNESS_COLOR_JSON` | Absolute path to `color_texture_design_doc.json` |
| `HARNESS_RENDER_DIR` | Absolute path to `projects/<project>/outputs/renders/` |
| `HARNESS_VIEWPORT_DIR` | Absolute path to `projects/<project>/outputs/renders/viewports/` |
| `HARNESS_TEXTURE_DIR` | Absolute path to `projects/<project>/outputs/textures/` |
| `HARNESS_GENERATE_SCRIPT` | Absolute path to project's procedural generate script (`scripts/generate_<name>.py`) |
| `HARNESS_RUN_ID` | Generate only: id of this generate run |
| `HARNESS_RENDERS_INITIAL` | Generate only: `"1"` when the harness renders `initial_render.png` itself (the script may skip its own renders) |

A host-side generate script that sends itself into Blender should do it with `harness.blender.client.forward_script_to_blender(__file__)`, which forwards the `HARNESS_*` variables above (plain `send_blender_code` drops them).

### What the harness does after the generate script (Stage 3)

`harness/blender/scene_contract.py` runs in Blender after the script and writes `outputs/specs/scene_manifest.json`:

* **Tags.** Each object the script made gets the custom property `harness_role`: `subject`, `backdrop`, `camera`, `light` or `helper`. Set it yourself where the default guess is wrong; otherwise cameras and lights go by type, render-visible geometry is `backdrop` when its name says so (`StudioFloor`, `Backdrop.001`) and `subject` otherwise, and the rest is `helper`.
* **Components.** Set `obj["component_id"] = "<component id from the analysis>"` on the parts that show an analysed component. Those subjects (or subjects whose name matches a component id) get the component's photo-derived material from `material_manifest.json`; other parts keep the script's materials.
* **Colour management.** Standard view transform (or `render.view_transform`), look None, exposure 0, gamma 1.
* **Initial render.** `initial_render.png` from `generate.camera` in `project.yaml`, else the scene camera, else a front orthographic camera framed on the subjects.

`project.yaml` switches (all optional): `generate: {apply_materials: true, color_management: true, render_initial: true, camera: Cam_Front, reference_camera: true}`. By default `initial_render.png` comes from the camera matched to the primary reference image (see `reference_cameras` below).

### Reference cameras (Stage 4)

Capture renders every reference image's view with a camera that puts the model on the subject's box in that image, so Compare can overlay the masks. Give each view's direction in `project.yaml` (`primary` is `reference_image`, other names are the grid-sheet views):

```yaml
reference_cameras:
  primary: {azimuth: 0, elevation: 0, ortho: true}
  hero: {azimuth: 322, elevation: 16.5, lens: 52}   # with a lens: perspective
```

Azimuth 0 is the front (-Y), 90 the +X side, 180 the back; elevation 90 looks straight down. Rotational objects (bottle, can, jar, ...) get the elevation, and the focal length when measurable, estimated from the rim ellipses; anything else unconfigured defaults to a front orthographic view, with a warning. The stage fails if the render is missing, the view transform is wrong, or no object is tagged `subject`.

### How Project Scripts Must Read Configuration
```python
import os
import json

# Primary: Ingest the unified master 3D design specification (created from multi_pov_dimensional_specification.json)
master_spec_path = os.environ.get("HARNESS_MASTER_SPEC_JSON")
if not master_spec_path or not os.path.exists(master_spec_path):
    master_spec_path = os.path.join(os.path.dirname(__file__), "..", "outputs", "specs", "master_3d_design_specification.json")

with open(master_spec_path, "r", encoding="utf-8") as f:
    master_spec = json.load(f)

# Extract calibrated multi-POV photogrammetry and procedural constants for 3D model generation
multi_pov_data = master_spec.get("multi_pov_photogrammetry", {})
gen_constants = multi_pov_data.get("procedural_generator_constants", {})

# Auxiliary geometry & color access if needed
geom_spec = master_spec.get("geometry", {})
color_spec = master_spec.get("materials_and_colors", {})
```

---

## 5. How to Add a New Reconstruction Project

When a user asks you to reconstruct a new object (e.g. "Create a coffee mug from this picture"):

### Step 1: Create Project Structure
```powershell
mkdir projects/<name>/reference
mkdir projects/<name>/scripts
mkdir projects/<name>/outputs
```

### Step 2: Place Reference Image
Save the user's reference image as `projects/<name>/reference/reference.<ext>`.

### Step 3: Write `projects/<name>/project.yaml`
```yaml
name: "Ceramic Coffee Mug"
version: "1.0.0"
object_type: "mug"
reference_image: "reference/reference.jpg"
blender_scripts:
  generate: "scripts/generate_mug.py"
  refine: "scripts/refine_mug.py"
  verify: "scripts/verify_mug.py"
convergence:
  max_iterations: 6
  ciede2000_threshold: 3.5
  ssim_threshold: 0.85
  geometry_score_threshold: 0.85
render:
  resolution: [1920, 1080]
  view_transform: "Standard"
  samples: 128
viewport_capture:
  enabled: true
  resolution_scale: 0.5
  samples: 64
```

### Step 4: Run Stage 1 (Analyze)
```bash
python -m harness run <name> --stage analyze
```
This inspects the reference images, producing:
- `reference_rgba.png`, `reference_mask.png`, `views/<view>.png` (+ `_rgba`, `_mask`), `segmentation.json` (matting backend and confidence per view)
- `gemini_vision_analysis.json` (semantic breakdown, components with `box_2d`, typography) — or `gemini_vision_analysis.fallback.json` when no real analysis was possible
- `masks/<component>.png`, `component_masks.json`, `component_masks_overlay.png` (exclusive per-component masks)
- `multi_pov_dimensional_specification.json` & `multi_pov_dimensional_report.md` (multi-viewpoint photogrammetric calibration, mm/px scale, cross-view coherence, procedural generator constants)
- `geometry_design_doc.json` (aspect ratios, radial mesh, component bounds)
- `color_texture_design_doc.json` (CIE L\*a\*b\* dominant clusters, Principled BSDF parameters, Gabor textures)
- `placement_report.json` / `placement_report.md` (6-view spatial coordinates)
- `material_manifest.json` (PolyHaven/ambientCG PBR downloaded texture maps)
- `material_manifest.json` (schema 2: per component `source`, linear and sRGB albedo, roughness, metallic, confidences, base tile maps, decals), `material_layers_overlay.png`, `apply_materials.py`; textures in `outputs/textures/<component>/`
- `outputs/texture_requests/<component>/prompt.md` + `input.png` for textured parts no AI generated: if you can generate images, make the texture from the prompt, save it as `result.png` in that folder, and run `python -m harness run <project> --stage materials`
- `master_3d_design_specification.json` (**Unified Master Blueprint**: Created directly by merging `multi_pov_dimensional_specification.json` with the segmentation, vision, geometry, color and placement outputs)

The structural mesh profile (`structural_geometry_report.json` / `.md`) is made in the Compare stage, from the generated model.

The objective script (`scripts/objective_<type>.py`) is generated only if it doesn't exist or still starts with the `# harness: generated` marker line; delete that line to keep your edits.

### Step 5: Post-Stage 1 Requirement (Project-Level Script Creation from Analyzed Specs)
> [!IMPORTANT]
> **Separation of Concerns**:
> - The base code in `harness/` is strictly general and contains **zero** hardcoded object names (no "BottleBody", "BambooCap", "handle", etc.).
> - For **every project**, after Stage 1 analysis generates the specification reports in `outputs/specs/`, the project-specific scripts **MUST be created inside the project folder** (`projects/<name>/scripts/`) derived entirely from the analyzed report:

#### Step 5a: Implement Procedural Generation Script (`projects/<name>/scripts/generate_<name>.py`)
- **Primary Data Source**: Reads `master_3d_design_specification.json` (which incorporates `multi_pov_dimensional_specification.json`'s procedural constants, calibrated dimensions, and component bounding boxes) as the definitive specification for generating the 3D model.
- Ingests dimensions, coordinates, and primitives dynamically from `master_spec["multi_pov_photogrammetry"]` and `master_spec["geometry"]` for parametric accuracy.
- Reads resolved PBR texture maps from `material_manifest.json` (or `master_spec["pbr_materials"]`).
- When using diffuse packaging textures, inserts a `LabelTint` (`ShaderNodeMix`, RGBA Multiply, Factor 1.0) node between the texture color and the Principled BSDF `Base Color` to allow closed-loop color tuning without texture override blockage.
- Constructs the 3D geometry in Blender using `bpy` and `bmesh`.
- Transmits commands via `harness.blender.client.send_blender_code`.

#### Step 5b: Implement Closed-Loop Refinement Script (`projects/<name>/scripts/refine_<name>.py`)
- Subclasses `harness.refiners.base_refiner.BaseRefinementEngine`.
- Passes `generate_script_path` (resolved from `HARNESS_GENERATE_SCRIPT`) to enable automated procedural rebuilds when structural discrepancies arise.
- Can be generated automatically via `harness.refiners.refiner_generator.RefinerGenerator` or tailored by the LLM/Agent.
- Takes the analyzed geometry schema and detected material zones with **zero hardcoded objects**.
- Implements `apply_adjustments(pass_num: int, recommendations: List[Dict[str, Any]]) -> bool`:
  1. Inspects the `recommendations` emitted by Stage 3 (`comparison_report.json`).
  2. If structural recommendations are present, synchronizes updated target dimensions into `geometry_design_doc.json` so the generator incorporates them on rebuild.
  3. Maps micro corrective actions directly to specific Blender objects and material nodes created in Step 5a.
  4. Strictly converts all target sRGB colors to linear space (`srgb_to_linear`) before assigning to shader inputs.
  5. Formulates targeted `bpy` updates (e.g. scale mesh vertices, adjust `LabelTint` color).
  6. Returns `True` if adjustments were applied, or `False` if converged/no actions needed.
- Registers `refine: "scripts/refine_<name>.py"` in `project.yaml`.

### Step 6: Run Stages 2 to 5 (Full Automated Loop)
```bash
py -m harness run <name>
```
The harness will execute Stage 2 (Generate) $\to$ Stage Capture (14-camera 360° orbit & analysis) $\to$ Stage 3 (Compare) $\to$ Stage 4 (Refine using your project's `refine_<name>.py` loop until convergence, with auto-rebuild escalation) $\to$ Stage 5 (Diagnostic Report with 360° contact sheet montage).

---

## 6. How the Closed-Loop Refinement Engine Works

The refinement engine (`harness/refiners/`) implements closed-loop proportional control:

1. **Auto-Rebuild on Structural Recommendations**:
   - `RenderGeometryComparator` flags recommendations with `"is_structural": True` and `"requires_rebuild": True` when:
     - Aspect ratio deviation $> 3.0\%$.
     - Component vertical height ratio error $> 8.0\%$ (or span delta $> 0.015$).
     - Silhouette radial profile contour MAE $> 0.040$.
   - When detected, `BaseRefinementEngine` escalates directly to `trigger_rebuild()`:
     - Re-executes the procedural `generate_<name>.py` script in Blender over the socket connection.
     - Safely replaces distorted geometry while preserving cameras and lights.
     - Renders a clean baseline (`refine_pass_{pass}_rebuild.png`) and evaluates fresh metrics.
     - Enforces a safety quota (`max_rebuilds = 2`) to prevent infinite rebuild oscillations.

2. **Geometry Discrepancy Micro-Correction**:
   - Compares rendered silhouette against target radial profile (100 elevation slices).
   - If rendered radius at slice $i$ is smaller than target, computes $\Delta r_i = r_{target} - r_{rendered}$.
   - Sends parameter adjustments to Blender to scale mesh vertices or profile curve control points when within micro-adjustment limits.

3. **Material & Color Correction**:
   - Samples rendered pixel colors across functional component masks.
   - Calculates **$\Delta E_{00}$ (CIEDE2000)** between rendered color and target reference color.
   - Converts color corrections using canonical $sRGB \to \text{linear}$ transformation.
   - Updates `LabelTint` node color or Principled BSDF `Base Color`.

4. **Multi-Gate Convergence Enforcement**:
   - Convergence strictly requires:
     - Overall fidelity score $\ge 92.0\%$.
     - Aspect ratio error $\le 2.0\%$.
     - Component height ratio errors $\le 0.8\%$.
     - Component color differences $\Delta E_{00} \le 6.5$.
     - Contour profile MAE $\le 0.040$.

---

## 7. Troubleshooting & Common Failure Modes

### Issue 1: `Could not connect to Blender at localhost:9876`
- **Cause**: Blender is not running or the add-on server is not activated.
- **Resolution**: Ensure Blender is launched, the add-on **Interface: Blender MCP** is enabled in `Edit > Preferences > Add-ons`, and its server is started from the BlenderMCP sidebar panel ("Connect to MCP server"). With the add-on enabled you can also start the server from the command line:
  ```powershell
  & "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" --python-expr "import bpy; bpy.ops.blendermcp.start_server()"
  ```
  Run `python -m harness doctor` to confirm the connection, session token and version. If it reports `auth`, the harness and Blender disagree on the session token: delete `~/.blender_mcp/session.token`, restart the add-on server, or set the same `BLENDER_MCP_TOKEN` for both.

### Issue 2: Colors in Render Appear Too Bright / Washed Out
- **Cause**: Blender's color management defaults to `AgX` or `Filmic`, applying nonlinear tone-mapping.
- **Resolution**: Force view transform to `Standard`:
  ```python
  bpy.context.scene.view_settings.view_transform = 'Standard'
  bpy.context.scene.view_settings.look = 'None'
  ```

### Issue 3: Textures Block Material Color Tuning
- **Cause**: In Blender, connecting an Image Texture directly to `Base Color` overrides socket inputs, preventing closed-loop color adjustments.
- **Resolution**: Always insert a `ShaderNodeMix` (RGBA Multiply, Factor 1.0) named `LabelTint` between the texture and the BSDF.

### Issue 4: Python Command Not Found in Windows PowerShell
- **Cause**: Windows may not have `python` in system PATH or it invokes the Microsoft Store stub.
- **Resolution**: Use `py` (the official Windows Python launcher):
  ```powershell
  py -m harness run <project_name>
  ```

### Issue 5: Windows Unicode or Stdio Encoding Errors
- **Cause**: Windows cmd/powershell standard stream default code page (cp1252).
- **Resolution**: Always set `PYTHONUTF8=1` in the process environment.
