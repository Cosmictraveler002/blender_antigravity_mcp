# Blender MCP Reconstruction Harness & Multi-Project Pipeline

[![Windows](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)](https://www.microsoft.com/windows)
[![Antigravity](https://img.shields.io/badge/Editor-Antigravity-purple?logo=visual-studio-code&logoColor=white)](https://antigravity.google)
[![Blender](https://img.shields.io/badge/Blender-3.6%20LTS%E2%80%935.x-orange?logo=blender&logoColor=white)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)

A production-grade, multi-modal **2D Reference Image to 3D Blender Reconstruction & Self-Refining Harness** with integrated **Model Context Protocol (MCP)** server for AI-driven 3D modeling in Google Antigravity.

### Key Capabilities & Architectural Highlights
- 🔄 **Auto-Rebuild on Structural Recommendations**: Automatically escalates from micro parameter nudges to clean procedural re-generation in Blender whenever topological or aspect ratio discrepancies are detected.
- 📐 **Multi-POV Photogrammetry & Master Specification Pipeline**: Calibrates spatial resolution (mm/px) and verifies cross-view coherence to emit `multi_pov_dimensional_specification.json`, which compiles directly into `master_3d_design_specification.json` as the authoritative blueprint for 3D model generation.
- 🎨 **Photo-Derived Materials**: White-balanced colours measured inside each part's mask, seamless tiles cut from the photo (or made by Nano Banana), labels and logos extracted as RGBA decals, and a manifest that builds layered Principled BSDF materials in Blender.
- 🎯 **Multi-Gate Component Convergence**: Rigorous validation enforcing aspect ratio ($\le 2\%$), component vertical span ($\le 0.8\%$), perceptual color difference ($\Delta E_{00} \le 6.5$), and radial contour MAE ($\le 0.040$) for $\ge 92.0\%$ fidelity.
- 📸 **14-Camera Multi-Viewport 360° Capture**: Automated spherical orbit verification capturing orthographic and perspective views with symmetry IoU analysis.

---

## 🌟 Architecture Overview

The codebase is split into two cleanly separated tiers:
1. **The Reusable Harness (`harness/`)**: An analysis, comparison, and iterative self-refining engine that is completely object-agnostic.
2. **Isolated Project Workspaces (`projects/<name>/`)**: Standalone project directories containing reference inputs, Blender scripts, and generated outputs.

```
Blender-MCP/
├── harness/                           # Reusable Reconstruction Engine
│   ├── __main__.py                    # CLI: python -m harness run <project>
│   ├── config.py                      # Global defaults & convergence thresholds
│   ├── project_loader.py              # Manifest parser & workspace discovery
│   ├── pipeline/                      # 6-Stage Orchestration
│   │   ├── stage_analyze.py           # Stage 1: Computer vision & feature extraction
│   │   ├── stage_generate.py          # Stage 2: Blender model synthesis
│   │   ├── stage_capture.py           # Stage Capture: Multi-viewport 360° orbit & montage
│   │   ├── stage_compare.py           # Stage 3: Render vs reference multi-modal comparison
│   │   ├── stage_refine.py            # Stage 4: Closed-loop parameter correction
│   │   └── stage_report.py            # Stage 5: Diagnostics, verdicts & summary docs
│   ├── capture/                       # Stage 4 capture
│   │   ├── views.py                   # The orbit view list + reference cameras (rim estimate)
│   │   ├── camera_math.py             # Framing / reference fitting (plain Python, also sent to Blender)
│   │   ├── blender_code.py            # Polled capture job: start / status / cancel
│   │   ├── multi_viewport_renderer.py # Orbit + reference + albedo renders, viewport_manifest.json
│   │   ├── contact_sheet_generator.py # Contact sheet and reference-vs-render sheet
│   │   └── blender_scripts/
│   │       └── capture_job.py         # Blender-side job (code fragment)
│   ├── analyzers/                     # Vision & Profiling Modules
│   │   ├── gemini_analyzer.py         # Multi-modal semantic & typography extraction
│   │   ├── geometry_analyzer.py       # Radial profile mesh, aspect ratios, landmarks
│   │   ├── structural_geometry_analyzer.py # 7-Step BMesh profiling, symmetry & primitives
│   │   ├── color_texture_analyzer.py  # Mask-based colour, palette, texture descriptors
│   │   ├── placement_report_generator.py # Multi-viewpoint spatial element placement
│   │   └── viewport_analyzer.py       # 360° silhouette, coverage & symmetry analyzer
│   ├── comparators/                   # Verification Engine
│   │   └── render_geometry_comparator.py # 100-level radial mesh, CIEDE2000 ΔE, Procrustes
│   ├── materials/                     # Stage 2: photo-derived materials
│   │   ├── photometry.py              # White balance, highlights, albedo / roughness / metallic
│   │   ├── surfaces.py                # Base vs decal split, seamless tiles, normal/roughness maps
│   │   ├── nano_banana.py             # Gemini image backend + manual texture requests
│   │   ├── pbr_engine.py              # PolyHaven detail maps (secondary source)
│   │   ├── material_node_builder.py   # Blender-side material construction from the manifest
│   │   └── builder.py                 # Orchestration -> material_manifest.json (schema 2)
│   ├── refiners/                      # Closed-Loop Feedback Optimization Engine
│   │   ├── base_refiner.py            # Abstract controller, render triggers & convergence
│   │   ├── refiner_generator.py       # Spec-driven refiner synthesizer (zero hardcoding)
│   │   └── template_refiner.py        # LLM generation blueprint for projects
│   ├── blender/                       # Blender Communication Layer
│   │   ├── client.py                  # Socket client (port 9876, NDJSON framing, error contract)
│   │   └── compat.py                  # Blender 3.6–5.x compatibility helpers & version probe
│   └── utils/                         # Shared Mathematics & Tools
│       └── color_math.py              # Canonical sRGB ↔ XYZ ↔ Lab & CIEDE2000
│
├── projects/                          # Per-Project Workspaces
│   └── bottle/                        # Example: Water Bottle Project
│       ├── project.yaml               # Project manifest declaring scripts & tolerances
│       ├── reference/                 # Input reference imagery
│       │   └── reference_bottle.jpg
│       ├── scripts/                   # Procedural Blender construction & tuning
│       │   ├── generate_bottle_3d.py  # 3D scene construction (bpy)
│       │   ├── refine_geometry.py     # Closed-loop tuner (subclasses BaseRefinementEngine)
│       │   └── verify_and_refine_bottle.py
│       └── outputs/                   # Generated artifacts
│           ├── renders/               # Viewport & Cycles renders (plus viewports/ 14 angles)
│           ├── specs/                 # JSON design specifications (multi_pov_dimensional_specification.json, master_3d_design_specification.json)
│           ├── reports/               # Markdown summaries, contact sheets & collages
│           ├── textures/              # <component>/{albedo,roughness,normal,height}.png, decals/
│           └── texture_requests/      # Prompts for textures to make by hand (drop result.png here)
│
└── mcp_server/                        # Antigravity Model Context Protocol Server
    ├── server.py                      # Windows-native binary stdio server
    └── addon.py                       # Blender socket add-on
```

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure Blender Add-on
1. Open Blender (3.6 LTS up to 5.x; check with `python -m harness doctor`).
2. Go to `Edit > Preferences > Add-ons > Install...`.
3. Select `mcp_server/addon.py`.
4. Enable **"Interface: Blender MCP"**.
5. Start the server from the BlenderMCP sidebar panel with "Connect to MCP server" (defaults to `localhost:9876`), then run `python -m harness doctor`.

### 3. Connect Antigravity MCP Server
Add the following to your Antigravity MCP configuration (`mcp_config.json`):
```json
{
  "mcpServers": {
    "blender": {
      "command": "C:/Path/To/Your/python.exe",
      "args": [
        "C:/path/to/blender_antigravity_mcp/server.py"
      ],
      "env": {
        "PYTHONUTF8": "1"
      }
    }
  }
}
```

---

## ⚡ Using the Harness CLI

> [!NOTE]
> On Windows, use `py` (Python Launcher for Windows) to ensure execution with the active Python 3.12 environment. On macOS/Linux, use `python` or `python3`.

### Discover Projects
```bash
py -m harness list
```
Output:
```
Found 2 project(s):
  - bottle: Abhinav Bottle (v1.0.0) [bottle]
  - pyana_reka_can: Pyana Reka Beverage Can (v1.0.0) [can]
```

### Inspect Project Configuration
```bash
py -m harness info pyana_reka_can
```

### Execute the Full Pipeline
```bash
py -m harness run pyana_reka_can
```

### Execute a Specific Stage
```bash
# Stage 1: Computer Vision & Feature Extraction
py -m harness run pyana_reka_can --stage analyze

# Materials only (part of analyze; re-run after dropping a result.png into texture_requests/)
py -m harness run pyana_reka_can --stage materials

# Stage 2: Blender 3D Model Generation
py -m harness run pyana_reka_can --stage generate

# Stage: Multi-Viewport 360° Capture & Analysis
py -m harness run pyana_reka_can --stage capture

# Stage 3: Render vs Reference Comparison
py -m harness run pyana_reka_can --stage compare

# Stage 4: Closed-Loop Refinement Loop (with Auto-Rebuild)
py -m harness run pyana_reka_can --stage refine

# Stage 5: Final Quality Report & Metrics
py -m harness run pyana_reka_can --stage report
```

### Dry Run
```bash
py -m harness run pyana_reka_can --dry-run
```

---

## 🔬 The 6-Stage Pipeline Explained

| Stage | Name | Key Algorithms & Operations | Output Artifacts |
| :--- | :--- | :--- | :--- |
| **Stage 1** | **Analyze** | • Soft-alpha matting of every reference view (model, existing alpha, or classical backdrop fit)<br>• Grid-sheet splitting into named views<br>• Component masks refined from vision-analysis boxes<br>• Shared silhouette profile (100 levels, sub-pixel edges)<br>• White-balanced, mask-based colours; CIE L\*a\*b\* palette<br>• Materials: seamless tiles, RGBA decals, roughness/metallic estimates, layered BSDF manifest<br>• Spatial coordinate mapping from 6 orthographic views<br>• Multi-POV photogrammetry & cross-view coherence (`BaseObjective`) | `reference_rgba.png`, `views/*`, `segmentation.json`<br>`masks/*.png`, `component_masks.json`<br>`multi_pov_dimensional_specification.json`<br>`multi_pov_dimensional_report.md`<br>`geometry_design_doc.json` (schema 5)<br>`color_texture_design_doc.json`<br>`material_manifest.json` (schema 2), `apply_materials.py`<br>`textures/<component>/*`, `texture_requests/*`<br>`placement_report.json` / `.md`<br>`master_3d_design_specification.json` (compiled blueprint) |
| **Stage 2** | **Generate** | • Procedural mesh synthesis in Blender driven by `master_3d_design_specification.json` (compiled directly from `multi_pov_dimensional_specification.json`)<br>• Materials built from `material_manifest.json` (`apply_materials.py`)<br>• Studio lighting & camera framing | Active 3D Blender scene<br>`initial_render.png` |
| **Stage Capture** | **Capture** | • 14-camera spherical orbit (6 ortho + 8 perspective)<br>• Transparent film background capture with headlight fill<br>• Lateral & anterior-posterior silhouette symmetry IoU<br>• 4×4 visual contact sheet montage generation | `renders/viewports/*.png`<br>`viewport_manifest.json`<br>`viewport_analysis_report.json`<br>`viewport_contact_sheet.png` |
| **Stage 3** | **Compare** | • Dual-analysis `GeometryAnalyzer` (identical model)<br>• 100-level radial mesh MAE & Procrustes metric<br>• Component CIEDE2000 color delta ($\Delta E_{00}$)<br>• Structural recommendation tagging (`is_structural`, `requires_rebuild`)<br>• 7-step structural profile of the generated mesh (needs Blender)<br>• 1:1 normalized baseline side-by-side diagnostic | `comparison_report.json`<br>`structural_geometry_report.json` / `.md`<br>`render_geometry_annotated.png`<br>`comparison_side_by_side.png` |
| **Stage 4** | **Refine** | • Closed-loop proportional feedback controller<br>• Auto-Rebuild escalation on structural recommendations<br>• Multi-gate component convergence validation<br>• Diffuse substrate tinting (`LabelTint` multiplier) | Updated Blender scene<br>`refinement_log.json` |
| **Stage 5** | **Report** | • Multi-metric aggregation<br>• Pass/Fail verdicts against configurable tolerances<br>• Actionable recommendations for human review | `final_report.json`<br>`final_report.md` |

---

## 📁 Creating a New Project

Creating a new reconstruction project is as simple as creating a directory under `projects/`:

1. Create directory `projects/<your_project>/` with subfolders:
   ```
   projects/<your_project>/
   ├── project.yaml
   ├── reference/
   │   └── reference.jpg
   └── scripts/
       └── generate_model.py          # Consumes master_3d_design_specification.json to generate 3D model
   ```
2. Define `project.yaml`:
   ```yaml
   name: "My Custom Model"
   version: "1.0.0"
   object_type: "custom"
   reference_image: "reference/reference.jpg"
   # Optional: several views in one grid image, split by Stage 1
   # reference_sheet:
   #   path: "reference/grid_sheet.png"
   #   views: [hero, front, left, rear, top, bottom]   # row-major cell names
   #   layout: [3, 2]                                  # only if the sheet has no grid lines
   # segmentation:
   #   backend: auto                                   # auto | alpha | rembg | classical
   blender_scripts:
     generate: "scripts/generate_model.py"
   convergence:
     max_iterations: 6
     ciede2000_threshold: 4.0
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
     padding_factor: 1.25
     camera_distance_factor: 3.2
     timeout: 1800            # seconds for the whole multi-view render job
   ```
3. Run the harness:
   ```bash
   python -m harness run <your_project>
   ```

---

## ✂️ Segmentation and vision settings (Stage 1)

Stage 1 cuts the object out of every reference view before measuring anything.

| Backend | When it runs | Notes |
| :--- | :--- | :--- |
| `alpha` | The image already has a real alpha channel | Used as is |
| `rembg` | `pip install -e ".[matting]"` (installs `rembg`) | Local background-removal model; default `isnet-general-use` (~180 MB, downloaded once). Enclosed holes that don't look like the backdrop (dark glass) are filled back in |
| `classical` | Always available | Fits the studio backdrop (gradients, vignette), treats neutral shadows below the object as background, GrabCut refinement, thin-part recovery (strap lugs), soft edge |

Every result records its backend and a confidence in `segmentation.json`; check the `*_mask.png` files for anything listed under `low_confidence`.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HARNESS_MATTING_BACKEND` | `auto` | Force one backend |
| `HARNESS_MATTING_MODEL` | `isnet-general-use` | rembg model name (keep within the ~1.5–2 GB weight budget) |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | – | Enables the Gemini vision analysis (key sent in a header) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `GEMINI_TIMEOUT` | `60` | Seconds per Gemini request |

Without a Gemini key, Stage 1 writes `multimodal_vision_prompt.md` for a manual or agent answer, and uses a classical fallback that is saved as `gemini_vision_analysis.fallback.json`, never as the real analysis.

Benchmark: `python -m harness benchmark nexus_camera` writes `outputs/reports/benchmark.json` (per-view matting results, component mask coverage). `pytest -m benchmark` runs the same checks.

---

## 🎨 Materials and textures (Stage 2)

Materials come from the reference photo, not from a texture library:

1. **Photometry**: the backdrop is made neutral (white balance in linear light; exposure kept unless you give a grey card). Each part's albedo is the median of its diffuse pixels inside its mask, highlights excluded; roughness comes from the size of the highlight; metallic from the part's material words, then highlight colour. Every value has a confidence.
2. **Surfaces**: each part is split into a **base** and **decals**.
   - Base `flat`: one colour and a roughness value (plain paint, plastic).
   - Base `tile`: a visible grain (leatherette, knurling). A seamless tile is cut from the largest clean patch, de-lit, made seamless, normalised to the measured colour, with normal, height and roughness maps.
   - Decals: printed text and logos found by contrast against the surface around them. Single-colour print is unmixed into a constant ink colour plus soft alpha (no halo); multi-colour artwork keeps the photo pixels. Glass parts get no decals (reflections aren't print).
3. **Better tiles**: if `GEMINI_API_KEY` is set, Nano Banana (`gemini-2.5-flash-image`) makes the tile from the cut-out; the answer is cached. Without a key, the stage writes `outputs/texture_requests/<part>/prompt.md` + `input.png`: generate the image anywhere, save it as `result.png` there and run `--stage materials` again. Every external image is checked (size, colour, seams) and colour-normalised before use.
4. **Library (secondary)**: PolyHaven is only used for normal/roughness detail when a textured part has no usable patch. It needs two matching words including a shared material class, a colour close to the part's, and no weathered or architectural look; its albedo is never used.
5. **Blender**: `outputs/specs/apply_materials.py` builds one material per part (base → decal Mix layers → Principled BSDF), matched to objects by the `component_id` custom property or by name. Meshes without UVs get box projection and bump from height. Each decal needs a UV map named as in the manifest (`decal_<part>_<n>`), made by the generator when it places the decal.

`project.yaml` settings (all optional):

```yaml
materials:
  texture_backend: auto      # auto | nano_banana | inhouse | manual
  library: true              # PolyHaven detail maps as a last resort
  grey_card: [x, y, w, h]    # neutral patch in the reference image
  grey_card_reflectance: 0.18
  cylindrical_decals: false  # unwrap decals on vertical cylinders (default on for bottles, cans, jars)
  uniform_below: 2.5         # grain strength (L*) below which a base is flat
```

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `NANO_BANANA_MODEL` | `gemini-2.5-flash-image` | Gemini image model for tiles |
| `HARNESS_TEXTURE_CACHE` | `~/.blender_mcp/texture_cache` | PolyHaven catalogue and map cache |

Check `outputs/specs/material_layers_overlay.png` (decal boxes in magenta, tile patches in cyan). Resolution matters: a 500-px-wide reference gives 30-px tiles and barely legible logos; use the largest source image you have.

---

## 🛠️ Testing & Quality Verification

```bash
# Check the Blender connection and version support (3.6 LTS – 5.x)
python -m harness doctor

# Unit tests (no Blender needed); Blender-side tests skip if Blender isn't reachable
pytest

# Only the live Blender checks (Blender running with the add-on server started)
pytest -m blender
```

Tests marked `known_defect` are strict expected failures that document reviewed bugs
scheduled in [`REFACTOR_PLAN.md`](REFACTOR_PLAN.md); remove the marker together with the fix.

### Connection settings

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BLENDER_HOST` | `localhost` | Add-on server host |
| `BLENDER_PORT` | `9876` | Add-on server port |
| `BLENDER_TIMEOUT` | `60` | Seconds to wait for one command (capture uses `viewport_capture.timeout`, default 1800) |

---

## 📄 License & Credits

Personal Use & Non-Commercial License. Strictly for personal, educational, and non-monetized hobbyist use. Commercial use, resale, and monetization are strictly prohibited. See [LICENSE](LICENSE) for full legal terms.
