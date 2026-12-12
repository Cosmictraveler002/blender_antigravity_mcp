# Harness Refactor Plan: Staged Remediation and Alpha-Based Texturing

**Status:** Stage 0 implemented (awaiting Blender-side check on your machine); Stage 1 implemented (component boxes for the benchmark still need real Gemini output); Stage 2 implemented (live Blender render check to run on your machine); Stage 3 implemented and checked in Blender 5.2.1; Stage 4 implemented and checked in Blender 5.2.1; Stage 5 next
**Branch:** `claude/repo-review-pipelines-4c1xoh` (based on `features`, which is now the main line; `main` is behind it)
**Working rule:** We fix one stage at a time. Each stage ends with its own acceptance tests and a short review before the next stage starts. No stage depends on a later stage being correct.

---

## 0. Guiding decisions

1. **Measure first, then optimise.** Every stage gets synthetic fixtures with a known ground truth (for example, a numpy-drawn silhouette or a Blender cylinder of known radius) so it can be checked on its own. We don't rely on the comparator, which is currently unreliable, to tell us whether a stage works.
2. **The alpha mask is the backbone artifact.** Stage 1 produces a matted RGBA cutout of the reference (`reference_rgba.png`) and per-component masks. Geometry, colour, texturing and comparison all read from these masks. The rectangles and equal-height bands used today go away.
3. **Linear colour everywhere inside Blender.** JSON artifacts store both `srgb` (for display and comparison) and `linear` (for sockets). Only `linear` is ever written to a shader socket.
4. **No object-specific code in `harness/`.** Bottle, house and tree logic moves to `projects/<name>/` hooks or is replaced by generic mask-based logic.
5. **Every score is measured or absent.** No constant placeholder scores. A metric that cannot be computed is reported as `null` and left out of the aggregate.

### Decisions taken (from review)
| Topic | Decision |
|---|---|
| Segmentation model | Local model allowed, **total weights ≤ 1.5–2 GB** (BiRefNet-class matting + SAM-class box-to-mask fit this) |
| AI texture generation | **Nano Banana** (Gemini 2.5 Flash Image; model id configurable for newer versions). Without API access the harness writes the exact prompt plus input crops to a `texture_requests/` folder so the user can generate the image and drop it back in |
| Blender support | **3.6 LTS through 5.x**, with run-time capability discovery instead of per-version branches; newer untested majors run with a warning |
| Legacy code | `legacy_src/` deleted (recoverable from git history) |
| Benchmark | **`projects/nexus_camera`** (Nexus Mirrorless Camera, 6-view grid sheet) is the main test subject and benchmark; see §11 |

### Where tests run
| Test type | Runs where |
|---|---|
| Pure Python (analyzers, colour maths, texture synthesis, scoring) | CI / any machine, `pytest` |
| Blender-side (capture, node graphs, bake) | Your machine with Blender, `pytest -m blender` (skipped automatically when Blender isn't reachable) |

---

## Stage 0: Foundation (prerequisite, small)

**Goal:** Make the plumbing trustworthy before touching algorithms.

| # | Change | Files |
|---|---|---|
| 0.1 | Socket client: read timeout from `config.blender.timeout`, catch `socket.timeout`, return a structured error, and use length-prefixed or newline-delimited framing (matching change in the addon) | `harness/blender/client.py`, `mcp_server/addon.py` |
| 0.2 | Pass harness context into Blender: prepend `HARNESS_*` values (and a fake `__file__`) to code sent over the socket, so direct bpy scripts receive the same contract as subprocess scripts | `harness/blender/client.py` (new `send_blender_script(path, env)`) |
| 0.3 | Remove the committed Rodin key, dead `iterative_blender_loop.py`, root duplicates `addon.py` / `server.py`, broken `main.py` / `start_server.bat` paths, `legacy_src/` (or move it to an archive branch) | various |
| 0.4 | Single version constant (`harness.__version__`) used everywhere | docs, reports |
| 0.5 | Real test scaffold: `tests/harness/`, fixtures generator, `conftest.py` with a `blender` marker; move the MCP stdio experiments to `tests/mcp_protocol/` | `tests/` |
| 0.6 | Blender compatibility layer: supported range 3.6 LTS–5.x, version probe, Blender-side helpers (BSDF socket aliases, EEVEE engine id, geometry object types discovered at run time), `python -m harness doctor` | `harness/blender/compat.py`, `harness/__main__.py` |

**Acceptance:** `pytest` passes; a 5-minute dummy Blender job returns cleanly or times out with a readable error; `grep` finds no secrets or absolute user paths.

**Stage 0 status:**
- Done: 0.1–0.6. Socket protocol is the one from `features` (4-byte big-endian length prefix, bare-JSON fallback for old clients, session token from `BLENDER_MCP_TOKEN` or `~/.blender_mcp/session.token`, loopback only); the harness client speaks it with configurable timeouts with a structured error contract, `send_blender_script` injects env + `__file__` + `__name__`, `ProjectDefinition.harness_env()` is the single env contract, version comes from `harness.__version__`, capture has its own `viewport_capture.timeout` (default 1800 s).
- Removed: root `addon.py` / `server.py` duplicates, `iterative_blender_loop.py` (hardcoded `C:/Users/...` paths), the cloud/MatSynth demo modules (fabricated URLs, hardcoded Rodin key).
- Not changed: `mcp_server/addon.py` still embeds the upstream add-on's public Rodin free-trial key, which its Hyper3D "free trial" option depends on.
- Also removed after review: `legacy_src/` (old telemetry-based server) and its stale `.gitignore` entry.
- Merged onto `features`: the harness client's error contract (`error_type` now also has `auth`), env injection and timeouts sit on top of the length-prefixed protocol; the MCP server reconnects once on a stale socket (the add-on drops idle clients after 30 s) and reads `BLENDER_TIMEOUT` (default 180 s) instead of a hardcoded 30 s; `stage_generate` passes `harness_env()` in both execution modes; `PolyHavenClient` accepts `cache_dir` (the PBR engine crashed with a `TypeError`); `features`' tests moved under `tests/harness/`.
- Tests: 72 pass (including the add-on socket handler and the MCP server connection against a fake length-prefixed Blender), 2 strict `known_defect` xfails (sRGB in linear sockets, palette crash on flat-colour images; the profile length mismatch was fixed on `features` and is now a regression test), 4 live-Blender tests skipped here. **To do on your machine:** `python -m harness doctor` and `pytest -m blender` with the reinstalled add-on.

---

## Stage 1: Analyze (segmentation, geometry, semantics)

**Problems fixed:** rectangle foreground masks; equal-height "component" bands; Gemini fallback cached as if it were real; structural analyzer running before any model exists; hardcoded fallback bbox.

| # | Change |
|---|---|
| 1.1 | **Matting module** `harness/segmentation/matting.py`: produce `reference_rgba.png` with a soft alpha. Backends are pluggable: (a) use an existing alpha; (b) a local background-removal model (BiRefNet / rembg class); (c) the current GrabCut / Otsu path as a last resort. Record which backend ran and a confidence value. |
| 1.2 | **Component masks** `harness/segmentation/components.py`: ask Gemini for per-component **bounding boxes** (structured output via `response_schema`), then refine each box into a pixel mask (SAM-class model, or GrabCut seeded by the box). Output `masks/<component_id>.png` and `component_masks.json`. Replaces `decompose_components` banding. |
| 1.3 | Gemini client: API key in the `x-goog-api-key` header, `response_schema` instead of a schema pasted into the prompt, schema validation, and **never persist the fallback** (write it as `gemini_vision_analysis.fallback.json` with `"is_fallback": true`). |
| 1.4 | Geometry analyzer reads the alpha mask; one radial profile definition (N levels, normalised to max width) shared with the comparator through `harness/geometry/profile.py`. |
| 1.5 | Move `StructuralGeometryAnalyzer` out of Stage 1 into Capture/Compare (it profiles the *generated* mesh), and make it use the evaluated depsgraph mesh. |

**Artifacts:** `reference_rgba.png`, `masks/*.png`, `component_masks.json`, `geometry_design_doc.json` (schema v5).
**Acceptance:** On synthetic images (drawn shapes on plain and textured backgrounds): mask IoU ≥ 0.97 against ground truth; radial profile MAE ≤ 1 px; component masks don't overlap more than 2%. On the existing bottle reference, run a visual check of the mask overlay.

### Stage 1 status (implemented)

- 1.1 Matting: `alpha` → `rembg` (`isnet-general-use`, ~180 MB, optional extra `.[matting]`) → `classical` (quadratic Lab backdrop fit, shadow handling below the object, GrabCut, thin-part add-back, guided-filter edge, detached-blob removal so the "GRID 0x" labels go). Backend and confidence recorded in `segmentation.json`.
- Grid sheet: `reference_sheet` in `project.yaml`; separator-line detection (or an explicit `layout`) splits it into `specs/views/<view>.png`.
- 1.2 Component masks from `box_2d` (Gemini format, 0..1000), refined with colour-seeded GrabCut (box core vs object ring, nested boxes excluded), exclusive ownership (smallest box wins), `masks/_unassigned.png`, overlay image.
- 1.3 `harness/utils/gemini_client.py`: header key, `responseSchema`, retries, validation; fallback written only to `gemini_vision_analysis.fallback.json` and never reused as real. The fidelity comparator's fallback no longer invents a score.
- 1.4 `harness/geometry/profile.py` (sub-pixel silhouette, 100 levels) shared by the geometry analyzer; bottle-specific heuristics removed.
- 1.5 Structural profile now runs in Compare on evaluated meshes, skipping backdrop objects.
- Also: objective generator no longer overwrites hand-edited scripts (marker line) or hardcodes Nexus numbers; `BaseObjective` uses the Stage 1 views and masks; `python -m harness benchmark <project>` and `pytest -m benchmark`.

Measured: synthetic matting IoU 0.9997–1.0 on plain, gradient and textured backdrops (label and shadow excluded, thin lugs kept); component IoU 0.98–1.0. Nexus: all views matted with confidence 0.96–0.997, labels removed (visual check of overlays); rembg agrees with classical at IoU 0.96.

**Still open for Stage 1:**
- Nexus component masks are poor with the hand-entered boxes (raw box overlap 0.66, ~10% unassigned). Needs a real Gemini run (`GEMINI_API_KEY`) and, if boxes stay loose, a SAM-class box-prompted backend inside the 1.5–2 GB weight budget (e.g. SAM 2 small / EfficientSAM).
- Hand-checked masks in `projects/nexus_camera/reference/masks/<view>.png` so the benchmark reports IoU instead of null.
- The colour analyzer still samples rectangles; it moves to masks in Stage 2.

---

## Stage 2: Materials and textures (BSDF and the alpha-based texture pipeline)

This is where your proposal goes. See §9 for my assessment.

**Problems fixed:** sRGB values in linear sockets; inverted tint mix; colours sampled from fake regions; roughness estimate discarded; bad PBR matching; DirectX normals not flipped; AO and displacement unwired; corrupt cache files; weak procedural fallback.

### 2A. Photometric normalisation (needed by everything else)
- White balance and exposure from the background / grey-world on the non-object pixels (alpha = 0), with an optional grey-card override in `project.yaml`.
- Specular mask (existing HSV rule, but only inside the component mask).
- Fix the palette crash on images with fewer distinct colours than k (known-defect test).
- Optional de-lighting: plug-in interface for an intrinsic-decomposition model. Off by default; the simple path is "median of diffuse pixels after white balance".
- Output per component: `albedo_srgb`, `albedo_linear`, `roughness_estimate` (from highlight size and spread, not gradient energy), `metallic_hint`, plus a confidence value for each.

### 2B. Alpha-derived textures (new main path)
For each component mask, classify the surface region into:
1. **Unique detail** (labels, logos, printed text, decals): extract an RGBA **decal** (photo pixels + mask alpha), rectify it if the profile says the surface is curved (cylindrical unwrap using the Stage 1 radial profile), and dilate edge colour to avoid halos.
2. **Repeating material** (wood, fabric, coating): take the largest clean diffuse patch, rectify it, and make it **tileable** (image quilting / patch-based synthesis in-house; Nano Banana as the AI backend). Derive roughness and normal maps from it (high-pass height → normal; luminance variance → roughness modulation, centred on the 2A roughness estimate).

### 2B′. Nano Banana backend and manual fallback
- `harness/materials/generators/nano_banana.py`: sends the cut-out crop (RGBA) plus a structured prompt (tileable / decal clean-up / fill unseen side, target albedo, "no lighting, no shadows, orthographic, flat") to the Gemini image model; key read from `GEMINI_API_KEY` in a header, model id from config.
- Without access (no key, quota, or error), the stage does not fail: it writes `outputs/texture_requests/<component>/{prompt.md, input.png, expected_output.txt}` and marks the component `source: pending_user_texture`. Re-running Stage 2 picks up any `outputs/texture_requests/<component>/result.png` the user drops in.
- Every generated image is checked before use: tileability (seam ΔE), mean colour against the 2A albedo (ΔE₀₀ ≤ 5), and size; failures fall back to the in-house synthesis.
3. **Uniform** (plain paint, plastic): no image; flat linear albedo plus scalar roughness.

### 2C. PBR library as a secondary source
- Use PolyHaven / ambientCG **only for micro-detail maps** (normal, roughness, AO) when 2B can't derive good ones, and for categories the photo can't show (for example, metal anisotropy).
- Re-rank candidates by keyword score **plus** the ΔE between the candidate's mean albedo and the 2A albedo; require both a keyword and a colour threshold.
- Atomic downloads (temp file then rename), flip green for `nor_dx`, wire AO and displacement, and handle ARM and metal maps.

### 2D. Node graph builder (rewrite)
- Layered graph: `Base (tileable or flat) → Decal layers (Mix, factor = decal alpha) → Principled BSDF`.
- Albedo normalisation instead of multiply-tint: `tex / mean(tex) * target_linear`.
- Sockets looked up by name and type, never by index, using the Stage 0.6 compat helpers; tested on 3.6 LTS, 4.2 LTS and 5.x.
- UV-less fallback: box / triplanar projection when the mesh has no UV map; texture scale from real-world size.

**Artifacts:** `material_manifest.json` (schema v2: per component `source: alpha_tile | decal | flat | library`, maps, linear albedo, confidences), `textures/<component>/{albedo,roughness,normal}.png`, `textures/<component>/decals/*.png`.
**Acceptance:**
- Unit: sRGB↔linear round-trip; tileability check (seam ΔE across wrap edge ≤ 2); albedo normalisation reproduces the target mean within ΔE ≤ 1.
- Blender: render a flat-lit plane with each material; measured mean colour within ΔE₀₀ ≤ 2 of `albedo_srgb` under the Standard view transform.

### Stage 2 status (implemented)

- 2A `harness/materials/photometry.py`: backdrop white balance in linear light (grey-card override with reflectance; coloured or black backdrops skipped), adaptive specular mask inside the mask, albedo / roughness (highlight half-max radius and contrast) / metallic (material words, then highlight colour), each with a confidence. Palette crash and sRGB-in-linear-socket defects fixed (now regression tests). The colour analyzer uses the Stage 1 masks and the same estimators.
- 2B `harness/materials/surfaces.py`: base / decal split (k-means base colour, locally spread; outliers grouped into decals; groups must beat their ring by ΔL* or Δa*b* ≥ 15; groups hugging an internal part boundary are dropped as mask leakage; bright single blobs are highlights, multi-blob bright groups are print). Single-colour print is unmixed into ink colour + soft alpha; multi-colour keeps photo pixels with bled edges. Tiles: largest square away from coarse edges and thin lines, de-lit, seamless (variance-preserving half-shift blend), low frequencies flattened, albedo normalised, OpenGL normal / height / roughness maps. Cylindrical decal unwrap (on for bottle/can/jar types). Glass-like parts: flat, no decals.
- 2B′ `harness/materials/nano_banana.py`: Gemini image model (default `gemini-2.5-flash-image`, `NANO_BANANA_MODEL`), key in a header, answers cached by prompt + input hash. Order: user `result.png` > Nano Banana > in-house tile; a request folder is written whenever no AI result was used (the in-house tile is used meanwhile). External images: size ≥ 128, raw mean ΔE₀₀ ≤ 15 (only rejects wrong content, since the albedo is normalised afterwards), made seamless if they aren't.
- 2C `harness/materials/pbr_engine.py`: PolyHaven detail maps only (never albedo), only when a textured part has no usable patch. Gates: ≥ 2 matching words, a shared material class, thumbnail ΔE₀₀ ≤ 20, no weathered or architectural assets unless asked. Atomic downloads, DirectX normals flipped, ARM split. ambientCG client removed (it never downloaded anything).
- 2D `harness/materials/material_node_builder.py`: Blender-side builder reading the manifest at run time (no values pasted into code); sockets by name and type; colour-space names discovered; box projection + bump when there are no UVs; decal layers need a per-decal UV map. Tested against a strict fake `bpy`; live render test in `tests/harness/blender/test_live_materials.py`.
- Orchestration: `harness/materials/builder.py`, stage `materials` (runs inside `analyze`, and alone with `--stage materials`). Removed: the fake SVBRDF engine (no weights; its cloud tier posted the photo to a non-existent model and ignored the answer; its "gates" injected noise), the hardware prober, `optical_material_math.py`, the procedural Voronoi micro-bump.

Measured: synthetic scene: logo found (IoU 0.97 with ground truth, solid ink), grip classified as tile, broad highlights not taken as print, white balance under a strong cast changes body albedo by ΔE 1.1, roughness rises monotonically with highlight width. Nexus front view (511 px wide): backdrop WB gains (0.99, 1.01, 0.95); "NEXUS" logo extracted; handgrip gets a 32-px in-house tile; metal parts flat with texture requests written; lens front element treated as glass.

**Still open for Stage 2:**
- Run `pytest -m blender` (flat-lit plane renders within ΔE₀₀ ≤ 2).
- The Nexus reference is too small for good tiles and logos (30-px tiles, 5-px letters). A higher-resolution source (or Nano Banana tiles) is the real fix.
- Nexus component masks are still the loose hand-entered boxes (Stage 1 open item); several parts' measurements will move once real Gemini boxes exist.
- Decal placement on the mesh (the `decal_<part>_<n>` UV maps) belongs to Stage 3 generation, as does running `apply_materials.py` after the model is built.
- AI decal clean-up (glare removal) and "fill unseen side" prompts are not done; decals come straight from the photo.
- `LabelTint` (multiply tint) is still used by the refine scripts (Stage 6 will move them to the albedo-normalised graph).

---

## Stage 3: Generate

| # | Change |
|---|---|
| 3.1 | After the project script runs, the harness itself sets the colour management (Standard, look None), applies `material_manifest.json` through the 2D builder (opt-out flag), and renders `initial_render.png` with a **reference-matched camera** (see 4.4). |
| 3.2 | Project scripts receive the full env contract (from 0.2), including `HARNESS_VIEWPORT_DIR` and `HARNESS_MATERIAL_MANIFEST`. |
| 3.3 | Objects created by the project are tagged (custom property `harness_role = "subject"` or a `Subject` collection) so later stages stop guessing by name. |

**Acceptance:** `initial_render.png` exists after the stage; the scene has the Standard view transform; every subject object has the tag.

### Stage 3 status (implemented)

- `harness/blender/scene_contract.py`: before the script, every object in the file is marked with a run id; afterwards the objects without the mark are the script's. They get `harness_role` (`subject` / `backdrop` / `camera` / `light` / `helper`; a role the script set is kept, an invalid one is reported and replaced). Objects that were already in the scene keep their tags and raise a warning.
- 3.1: colour management (view transform from `render.view_transform`, look None, exposure 0, gamma 1, no curves; before/after recorded); `material_manifest.json` (schema 2 only) applied to subjects through the 2D builder, the matched component written back as `component_id`; camera = `generate.camera`, else the scene camera, else a front ortho camera framed on the evaluated subject bbox (`ortho_scale = max(w, h·aspect) · padding`); `initial_render.png` as RGBA PNG with file path, format and camera restored. The finaliser uses the capture timeout, not the short command timeout. A stale `initial_render.png` is deleted first.
- 3.2: scripts get `harness_env()` plus `HARNESS_RUN_ID` and `HARNESS_RENDERS_INITIAL`; `forward_script_to_blender()` for host-side scripts that send themselves into Blender (the Nexus script used to drop the env that way).
- 3.3 and 6.3 groundwork: `outputs/specs/scene_manifest.json` (schema 1) records roles, component → objects → materials, unmatched subjects, colour management, camera and render.
- `project.yaml` `generate:` switches: `apply_materials`, `color_management`, `render_initial`, `camera` (unknown keys are an error). The stage fails when the render is missing, the view transform is wrong or nothing is a subject.
- Nexus: the generator tags its main parts with component ids (chassis, grip, prism, lens barrel, base plate; the glass element keeps its own shader because the builder makes opaque surfaces), marks the floor as backdrop, skips its own seven renders when the harness renders, and no longer has a hardcoded `C:/Users/...` fallback path (also removed from `generate_decals.py`).
- Tests: `tests/harness/test_stage3_generate.py` runs the Blender-side code against an extended fake `bpy` (roles, component map, materials, colour management, framing, render and restore, opt-outs, end-to-end stage with env check); `tests/harness/blender/test_live_generate.py` is the real-Blender acceptance (scratch scene, open file untouched).

Tested in Blender 5.2.1 LTS: all 6 live tests pass (`pytest -m blender`: socket round trip, version, env injection, error reporting, the Stage 2 flat-material render check within ΔE₀₀ ≤ 2, and the Stage 3 finaliser). Nexus, analyze + generate on a scratch copy: 62 objects tagged (50 subject, 6 camera, 4 light, 1 backdrop, 1 helper), 5 components mapped to 7 objects, exposure 0.65 → 0, `initial_render.png` from `Cam_Front` (Cycles, 1024×576), stage time 38 s.

Found by the live run and fixed:
- Blender 5.x reports placeholders for dynamic enums through `bl_rna` (`view_transform` / `look` → `['NONE']`, engines → only EEVEE), so `doctor` said Standard was missing and the finaliser would have refused it. `_hc_enum_values` now reads the accepted values from Blender's own error for an invalid assignment (falls back to `bl_rna`); the fake `bpy` copies that behaviour.
- The live tests never ran against a real add-on: the autouse fixture replaced the session token for every test. Tests marked `blender` now get the real token (read only).
- A `HarnessReferenceCamera` left in another scene is linked to the current scene before use.

**Still open for Stage 3:**
- The reference-matched camera is the project's own (`Cam_Front` for Nexus) or a framed front view until 4.4 estimates it from the reference.
- Decal placement (`decal_<part>_<n>` UV maps) is still not generated, so manifest decals are skipped and reported; the Nexus meshes have no UVs, so their manifest materials use box projection.
- The legacy "Stage 2.1" packaging-art synthesizer still runs inside `stage_generate` before the script; it should be retired in favour of the Stage 2 decals.
- `stage_capture` still finds the subject by name; Stage 4.1 switches it to `harness_role`.

---

## Stage 4: Capture (camera pipeline)

| # | Change |
|---|---|
| 4.1 | Subject set from the Stage 3 tag (name heuristics only as a fallback); bbox from evaluated geometry. |
| 4.2 | **Ortho framing per view:** project the bbox corners into the view plane, take width and height, and set `ortho_scale = max(w, h·aspect_x/aspect_y) · padding` with the correct `sensor_fit`. |
| 4.3 | **Perspective framing per view:** distance from FOV, `d = r·padding / sin(min(h_fov, v_fov)/2)`; set `clip_start` / `clip_end` relative to `d` and `r`; drop the 0.5 and 0.1 minimum clamps. |
| 4.4 | **Reference camera estimation:** estimate elevation and focal length from the reference (rim ellipse ratio for rotational objects, or a user value in `project.yaml`), creating a `reference` view used by Generate and Compare. |
| 4.5 | Lighting: replace the fixed 50 W point headlight with a camera-aligned sun (distance-independent), on only for the silhouette pass; render a separate unlit or flat-lit **albedo pass** (Emission or Diffuse Color AOV) for colour checks. |
| 4.6 | Restore *all* modified scene state (filepath, format, colour mode, engine settings). |
| 4.7 | Long-job protocol: the capture returns a job id at once; the client polls for progress, so long renders don't hit the socket timeout. |
| 4.8 | Replace the always-passing symmetry metrics: bilateral symmetry = IoU(front, mirror(front) around the projected centre); keep the opposite-view IoU only as a **capture sanity check** (it should be about 100%; lower means a camera bug). |
| 4.9 | Single source of truth for the view list (`harness/capture/views.py`); contact sheet shows real counts and status. |

**Acceptance (Blender):** With test objects that are tall, wide, tiny (1 cm) and huge (200 m): zero clipped views, subject fill between 35% and 85% of the frame in every view; scene state identical before and after (diffed); a capture of 14 views at 64 spp finishes without a timeout.

### Stage 4 status (implemented)

- 4.9 `harness/capture/views.py`: the one view list (renderer, analyzer and contact sheet read it) and `OPPOSITE_PAIRS`.
- 4.1 Subjects from the Stage 3 `harness_role` tags (backdrops hidden during capture); names only when nothing is tagged. Framing points are the evaluated mesh vertices (bounding box corners for other geometry), in world space.
- 4.2 / 4.3 `harness/capture/camera_math.py` (plain Python, unit-tested, sent to Blender unchanged): ortho centred on the projected extent with `ortho_scale = max(w, h·aspect) · padding` and `sensor_fit = HORIZONTAL`; perspective aimed at the bbox centre at the smallest distance where every point fits (`d ≥ z + |x|·padding / tan(fov/2)`), clip planes from the nearest and farthest point. No minimum clamps. The camera basis has no gimbal case (right vector always horizontal).
- 4.4 Reference cameras: direction from `project.yaml` `reference_cameras`, or for rotational types the rim-ellipse estimate (elevation within 0.5°, focal from the top/bottom ellipse difference within 5% on synthetic cylinders), else a front ortho default with a warning. Each camera is fitted so the subject covers the Stage 1 mask box (least squares on size; lateral move for ortho, lens shift for perspective) at the reference's aspect. Generate now renders `initial_render.png` from the primary reference camera.
- 4.5 Camera-side sun (tilted 20° / 25° off the view axis so flat metal doesn't mirror it back), on for the lit pass only; `albedo_<view>.png` per reference view: base colour routed to an Emission shader under Standard / exposure 0, undone afterwards.
- 4.6 Snapshot of camera, file path, format, colour mode and depth, film transparency, engine, samples, colour management, per-object `hide_render`, object list and material links; restored in a `finally` and diffed (`state_changes` in the manifest).
- 4.7 The capture is a Blender timer job: start returns a job id at once, one render per step, the host polls status (short calls) within the capture timeout and cancels on timeout (the job restores the scene).
- 4.8 Analyzer: fill and clipping per view from the alpha; `overall_health_score` = share of views framed correctly (measured, no weights); bilateral symmetry = IoU with the mirror about the projected centre (front, top); opposite-view IoU only as a capture sanity check (≥ 97%, else a HIGH defect "camera bug").
- Contact sheet shows real counts and each view's fill / clipping; new `reference_views_sheet.png`: reference | matched render | albedo | mask overlay, with box error.

Measured in Blender 5.2.1 (`tests/harness/blender/test_live_capture.py`): tall, wide, 1 cm and 200 m subjects with zero clipped views and every fill within 35–85% (and within 2% of the predicted fill), opposite views ≥ 97%, scene state identical before and after, 14 views at 64 spp through the polled job, reference alpha on the fitted box within 2% (ortho and perspective with lens shift, so the shift sign is right), albedo pass within ΔE₀₀ ≤ 2 of the flat albedo. Nexus (scratch copy): 50 tagged subjects, 14/14 views, fill 60–80%, none clipped, opposite views 100%, front bilateral symmetry 86%, 7 reference cameras from `project.yaml` with box errors 0.003–0.019, capture 116 s.

**Still open for Stage 4:**
- The Nexus `reference_cameras` come from its generator's hand-placed cameras; the AI-generated views aren't guaranteed to be consistent, so some overlay mismatch is the reference, not the model.
- Rim estimation covers rotational objects only; other objects need `reference_cameras` in `project.yaml` (a general pose estimate would need the model, which belongs with Stage 6).
- The albedo pass covers the reference views only; add orbit views if Compare needs them.

---

## Stage 5: Compare

| # | Change |
|---|---|
| 5.1 | Delete the bottle-specific landmark code. Compare **mask vs. mask** (reference alpha against reference-camera render alpha): silhouette IoU, radial-profile MAE (shared module from 1.4), contour distance. |
| 5.2 | Per-component colour: ΔE₀₀ between the reference albedo (2A) and the render's albedo pass inside each component mask, projected through the reference camera. Also a per-pixel ΔE heatmap. |
| 5.3 | Texture similarity: per-component SSIM / LBP-histogram distance between the reference crop and the render crop, replacing the constant 90. |
| 5.4 | Recommendations become **typed errors**, not prose: `{component, kind: scale_z | radius_profile | albedo | roughness, measured, target, error}`. |
| 5.5 | Component fidelity via Gemini: generic over the component list, results kept separate and never mixed into the numeric score; no fake fallback report. |

**Acceptance:** Synthetic pairs with known perturbations (radius +10%, albedo +ΔE 5) produce the expected errors within ±10%; identical inputs give a perfect score; no constants remain in the scoring code (lint test).

---

## Stage 6: Refine (closed loop)

| # | Change |
|---|---|
| 6.1 | Each pass: apply → render (reference camera + albedo pass) → compare → **write the new report** → next pass reads it. Pass 0 is a baseline evaluation with no changes. |
| 6.2 | Controller works on typed errors: `x_{k+1} = x_k + Kp·e_k` in linear colour space and in object-local scale, with clamping; keep the best pass and roll back if the score drops. |
| 6.3 | Generic actuators driven by tags and manifest: component → object(s) → material(s) mapping recorded in Stage 3, so generated refiners don't guess names. |
| 6.4 | Analyze never overwrites a user's refiner or rewrites `project.yaml`; the generated refiner goes to `scripts/refine_generated.py` only when none is configured. |
| 6.5 | Convergence uses the configured thresholds (ΔE, geometry, SSIM) per metric, not one blended score. |

**Acceptance (Blender):** Start from a cylinder with radius ×1.2 and wrong albedo; the loop converges below thresholds in ≤ 6 passes with monotonic or rolled-back scores.

---

## Stage 7: Report

- Read the keys that Stages 5 and 6 actually write (shared schema module); per-metric pass/fail from configured thresholds; recommendations rendered as tables; embed the ΔE heatmap, mask overlays, contact sheet and texture sources (which component used alpha-tile, decal, flat or library).

**Acceptance:** Golden-file test of `final_report.md` from fixture JSONs.

---

## 8. Proposed order and rough size

| Order | Stage | Size | Blender needed |
|---|---|---|---|
| 1 | 0 Foundation | S | Partly |
| 2 | 1 Analyze | M | No |
| 3 | 2 Materials and textures | L | Partly |
| 4 | 3 Generate | S | Yes |
| 5 | 4 Capture | M | Yes |
| 6 | 5 Compare | M | No (fixtures) |
| 7 | 6 Refine | M | Yes |
| 8 | 7 Report | S | No |

Stages 1, 2 and 5 can be tested completely without Blender, so most of the work can be checked here; the Blender acceptance runs need your machine.

---

## 9. Assessment of the proposal: alpha-channel images as the texture source

**Proposal (as I understand it):** Instead of relying mainly on matched PBR library sets, cut the object out of the reference with an alpha matte and build the textures from those cutout images (plus AI image tools where useful), using the alpha as the mask.

### Verdict: yes, as the primary path, with the library kept for micro-detail.

**Why it's better**
- **Consistency.** Every component's colour comes from the same photo, under the same white balance and exposure, so the materials agree with each other and with the reference. Today's inconsistency comes mostly from loose keyword matching pulling textures with unrelated colours and scales.
- **Fidelity.** Labels, logos, printed text and unique wear can't come from a library at all; RGBA decals capture them directly, and the alpha gives exact edges.
- **One mask for everything.** The same alpha drives segmentation, colour sampling, texture extraction and comparison, which removes a whole class of the current bugs (rectangles, fake bands, background contamination).
- **Measurable.** Because texture and reference come from the same pixels, the compare stage can check textures per pixel inside the masks.

**What it doesn't solve (and how the plan handles it)**
| Limitation | Mitigation in plan |
|---|---|
| Lighting and shadows are baked into photo pixels | 2A white balance and exposure normalisation, specular masking, optional de-lighting plug-in |
| One view shows only the front; the back is unseen | Tileable synthesis from visible patches for repeating surfaces; flat albedo for uniform ones; library or AI generation only to fill gaps |
| Curvature and perspective distort surface detail | Rectify using the Stage 1 radial profile (cylindrical unwrap) and the estimated reference camera |
| Photos don't contain roughness, normal or metallic data | Derive from the albedo tile (height → normal, variance → roughness) around the measured scalar; library maps as a fallback |
| Limited resolution for close-ups | Upscaling backend optional; tileable synthesis can output at any size |
| Alpha edge halos in mip-maps | Edge-colour dilation and premultiplied-alpha handling when writing decals |

**On "new tech" (AI image generation):** It's useful for two narrow jobs: making a crop seamless/tileable, and filling texture the photo never shows. It shouldn't be the main source, because generated pixels drift from the reference, which is exactly the inconsistency we're trying to remove. The backend is Nano Banana (see 2B′), with a manual prompt hand-off when it isn't available; its outputs are labelled `source: generated` in the manifest so the compare stage can tell them apart.

---

## 10. Open decisions

1. **Integration base:** settled: `features` is the main line. `main` should be fast-forwarded to it (or this branch merged into it) when you're ready.
2. **Root `addon.py` proxy:** on `features` the root `addon.py` imports `mcp_server.addon`. Installed in Blender as a single file, that import fails because the repo isn't on Blender's path. Install `mcp_server/addon.py` directly (as the README says), or we make the root file a real copy again.

## 11. Benchmark: `nexus_camera`

**Where it is:** `projects/nexus_camera`, which came in with `features` (now merged into this branch).

**Why it is a good benchmark**
- Six registered views (front, rear, left, top, bottom/three-quarter, hero) on a plain grey backdrop: ideal for matting and for multi-view comparison.
- Not rotationally symmetric, with many small parts, so it breaks every bottle assumption (radial profile, horizontal "tiers", single silhouette).
- Mixed materials: textured leatherette grip, matte and metal body, glass lens with coatings, LCD screen, printed text and logos. It exercises every texture source in Stage 2 (alpha tiles, decals, flat, library).

**Issues already visible in the reference set**
- The per-view crops (`front_view.png` etc.) are only 511×185 px and still include the "GRID 0x" label text in the top-left corner, which segmentation will pick up as foreground. Stage 1 must crop the grid sheet itself (detect cell borders, drop labels) and prefer a higher-resolution source if you have one.
- The views come from an image generator, so they aren't guaranteed to be geometrically consistent with each other (small proportion drift between views). Multi-view metrics need a tolerance, and the benchmark should record per-view agreement rather than assume a single true shape.

**How each stage will use it**
| Stage | Benchmark measurement |
|---|---|
| 1 Analyze | Mask IoU per view vs. hand-checked masks for 2 views; component masks for grip, body, lens, screen, top plate |
| 2 Materials | ΔE₀₀ of per-component albedo vs. reference; decals extracted for logo, lens ring text, LCD |
| 4 Capture | All 14 views framed without clipping; matched cameras for the 6 reference views |
| 5 Compare | Per-view silhouette IoU and per-component ΔE for the 6 reference views |
| 6 Refine | Score improves monotonically (or rolls back) across passes on this project |

A `benchmark` pytest marker will run these against the project and write `outputs/reports/benchmark.json`, so every stage reports before/after numbers on the same subject.
