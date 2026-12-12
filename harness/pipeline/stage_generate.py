"""
Stage 3: Generate
=================
Runs the project's generate script, then puts the scene into the state the
later stages rely on (see ``harness/blender/scene_contract.py``):

* objects the script made are tagged ``harness_role`` (subject, backdrop,
  camera, light, helper) and subjects get their ``component_id``;
* colour management is set to the project's view transform (Standard), look
  None, exposure 0;
* ``material_manifest.json`` (Stage 2) is applied to the subjects;
* ``initial_render.png`` is rendered from the camera matched to the primary
  reference image (``harness/capture/views.py``), at the reference's aspect.

Writes ``outputs/specs/scene_manifest.json`` (component -> objects ->
materials, roles, camera, render) and fails when the render is missing, the
view transform is wrong or nothing was tagged as a subject.

Settings (``project.yaml`` ``generate:``, all optional)::

    generate:
      apply_materials: true     # false keeps the script's own materials
      color_management: true
      render_initial: true
      camera: Cam_Front         # default: the camera matched to the reference image (Stage 4.4)
      reference_camera: true    # false: scene camera, else a framed front ortho camera

Scripts get the env contract (``ProjectDefinition.harness_env``) plus
``HARNESS_RUN_ID`` and ``HARNESS_RENDERS_INITIAL`` ("1" when the harness
renders ``initial_render.png``, so the script can skip its own renders).
"""

import os
import sys
import json
import subprocess
import uuid
from typing import Any, Dict, List, Optional

from harness import __version__
from harness.config import HarnessConfig
from harness.project_loader import ProjectDefinition
from harness.blender.client import send_blender_code, send_blender_script, get_stdout, is_error
from harness.blender.scene_contract import SUMMARY_TAG, finalize_code, parse_tagged_json, prebuild_code

SCENE_MANIFEST_SCHEMA = 1


def run_generation(project: ProjectDefinition, config: HarnessConfig) -> Dict[str, Any]:
    """
    Stage 3: build the model in Blender and finalise the scene.

    Reads ``master_3d_design_specification.json``, ``material_manifest.json``
    and the generate script. Produces the scene, ``initial_render.png`` and
    ``scene_manifest.json``. Returns status, render path, manifest path,
    subject names and warnings.
    """
    master_json = os.path.join(project.specs_dir, "master_3d_design_specification.json")
    if not os.path.isfile(master_json):
        raise FileNotFoundError(
            f"Master spec not found: {master_json}. Run 'analyze' stage first."
        )

    print(f"[Generate] Loading master specification: {master_json}")
    with open(master_json, "r", encoding="utf-8") as f:
        master_spec = json.load(f)

    # -------------------------------------------------------------
    # Stage 2.1: Parametric 2D Graphic Surface & Packaging Art (PIPELINE_SOLUTIONS_SPEC.md § 6)
    # -------------------------------------------------------------
    try:
        # Check if project has dedicated high-resolution label generation script
        custom_label_script = None
        for cand in ["generate_label_hires.py", "generate_label.py"]:
            cand_p = os.path.join(project.project_dir, "scripts", cand)
            if os.path.isfile(cand_p):
                custom_label_script = cand_p
                break

        has_custom_label = False
        if custom_label_script:
            print(f"[Generate] Stage 2.1: Executing project high-resolution label script: {custom_label_script}")
            try:
                subprocess.run([sys.executable, custom_label_script], check=True, cwd=project.project_dir)
                has_custom_label = True
            except Exception as e_script:
                print(f"[Generate] Notice: Custom label script execution returned: {e_script}")

        from harness.generators.graphic_synthesizer import GraphicArtSynthesizer
        synth = GraphicArtSynthesizer()
        typo_manifest = master_spec.get("gemini_vision", {}).get("typography_and_labels", [])
        geom_comps = master_spec.get("geometry", {}).get("components", {})

        for cid, cdata in geom_comps.items():
            cat = cdata.get("category", "")
            # Synthesize if component is a substrate, decal layer, or has typography
            if cat in ["substrate", "decal_layer"] or len(typo_manifest) > 0:
                sub_dir = os.path.join(project.textures_dir, cid)
                base_color = cdata.get("pbr_material", {}).get("base_color_hex") or cdata.get("color_hex", "#F0F0F0")
                roughness = float(cdata.get("pbr_material", {}).get("roughness") or cdata.get("estimated_roughness", 0.45))
                manifest = synth.synthesize_packaging(
                    component_id=cid,
                    geometry_spec=cdata,
                    typography_manifest=typo_manifest,
                    output_dir=sub_dir,
                    reference_image_path=project.reference_image,
                    substrate_color_hex=base_color,
                    substrate_roughness=roughness
                )
                print(f"[Generate] Stage 2.1: Baked packaging textures for '{cid}' -> {sub_dir}")

                # Sync to project root textures/ only if project does NOT have a dedicated vector label script
                if not has_custom_label:
                    proj_tex_root = os.path.join(project.project_dir, "textures")
                    if os.path.isdir(proj_tex_root):
                        import shutil
                        for tex_file in ["label_diffuse.png", "label_roughness.png", "label_normal.png"]:
                            src = os.path.join(sub_dir, tex_file)
                            dst = os.path.join(proj_tex_root, tex_file)
                            if os.path.isfile(src):
                                try:
                                    shutil.copyfile(src, dst)
                                except Exception:
                                    pass
    except Exception as e:
        print(f"[Generate] Stage 2.1 Packaging art synthesis note: {e}")

    if not (project.generate_script and os.path.isfile(project.generate_script)):
        print("[Generate] WARNING: No generation script configured in project.yaml")
        print("[Generate] Skipping model construction. Set blender_scripts.generate in project.yaml.")
        return {"status": "skipped", "render_path": None}

    settings = generate_settings(project, config)
    run_id = uuid.uuid4().hex
    render_path = os.path.join(project.renders_dir, "initial_render.png")

    # 3.3: mark what is already in the file, so the finaliser can tell what the script made.
    pre = send_blender_code(prebuild_code(run_id), host=config.blender.host, port=config.blender.port,
                            timeout=config.blender.timeout)
    if is_error(pre):
        raise RuntimeError(f"Blender not ready before generation ({pre.get('error_type', 'error')}): "
                           f"{pre.get('message', 'unknown error')}")

    harness_env = project.harness_env(config)
    harness_env["HARNESS_RUN_ID"] = run_id
    # The harness renders initial_render.png itself; scripts may skip their own renders.
    harness_env["HARNESS_RENDERS_INITIAL"] = "1" if settings["render_initial"] else "0"
    _run_project_script(project, config, harness_env)

    # 3.1: colour management, materials, camera, initial render; 3.3: tags.
    if settings["render_initial"] and os.path.isfile(render_path):
        os.remove(render_path)   # a stale render must not pass the check below
    options = {
        "run_id": run_id,
        "color_management": settings["color_management"],
        "view_transform": settings["view_transform"],
        "apply_materials": settings["apply_materials"],
        "material_manifest": harness_env["HARNESS_MATERIAL_MANIFEST"],
        "camera": settings["camera"],
        "reference_camera": _primary_reference(project) if settings["reference_camera"] else None,
        "padding": settings["padding"],
        "render_path": render_path.replace("\\", "/") if settings["render_initial"] else None,
    }
    print(f"[Generate] Finalising scene (tags, colour management, materials, camera, render; "
          f"timeout {settings['timeout']:.0f}s)...")
    res = send_blender_code(finalize_code(options), host=config.blender.host, port=config.blender.port,
                            timeout=settings["timeout"])
    if is_error(res):
        raise RuntimeError(f"Scene finalisation failed ({res.get('error_type', 'error')}): "
                           f"{res.get('message', 'unknown error')}")
    summary = parse_tagged_json(get_stdout(res), SUMMARY_TAG)
    if summary is None:
        raise RuntimeError("Scene finalisation printed no summary (stdout capture unavailable?)")

    scene_manifest = write_scene_manifest(project, summary, settings)
    _print_summary(summary)
    problems = check_scene(summary, settings)
    if problems:
        raise RuntimeError("Generate stage checks failed: " + "; ".join(problems))

    return {
        "status": "complete",
        "render_path": options["render_path"],
        "scene_manifest": scene_manifest,
        "subjects": summary.get("subjects", []),
        "warnings": summary.get("warnings", []),
    }


def generate_settings(project: ProjectDefinition, config: HarnessConfig) -> Dict[str, Any]:
    """``project.yaml`` ``generate:`` settings with defaults (see module doc)."""
    g = dict(getattr(project, "generate", {}) or {})
    unknown = set(g) - {"apply_materials", "color_management", "render_initial", "camera", "reference_camera"}
    if unknown:
        raise ValueError(f"project.yaml generate: unknown setting(s) {sorted(unknown)}")
    render = project.render or config.render
    viewport = project.viewport or config.viewport
    return {
        "apply_materials": bool(g.get("apply_materials", True)),
        "color_management": bool(g.get("color_management", True)),
        "render_initial": bool(g.get("render_initial", True)),
        "camera": g.get("camera") or None,
        "reference_camera": bool(g.get("reference_camera", True)),
        "view_transform": render.view_transform or "Standard",
        "padding": float(viewport.padding_factor),
        # A Cycles still can take minutes; use the capture budget, not the short command timeout.
        "timeout": max(float(config.blender.timeout), float(viewport.timeout)),
    }


def _primary_reference(project: ProjectDefinition) -> Optional[Dict[str, Any]]:
    """Camera spec for the primary reference image (Stage 4.4), or None without Stage 1 masks."""
    from harness.capture.views import resolve_reference_cameras
    refs = resolve_reference_cameras(project)
    spec = refs["cameras"].get("primary")
    if spec is None:
        return None
    keys = ("azimuth", "elevation", "ortho", "lens", "target_box", "render_size", "source")
    return {"name": "primary", **{k: spec[k] for k in keys}}


def check_scene(summary: Dict[str, Any], settings: Dict[str, Any]) -> List[str]:
    """Stage 3 acceptance on the finaliser's summary: render written, view transform, tags."""
    problems = []
    if settings["render_initial"]:
        render = summary.get("render") or {}
        if not render.get("written"):
            problems.append(f"initial render not written to {render.get('path')}")
    if settings["color_management"] and summary.get("view_transform") != settings["view_transform"]:
        problems.append(f"view transform is {summary.get('view_transform')!r}, "
                        f"expected {settings['view_transform']!r}")
    if not summary.get("subjects"):
        problems.append("no subject objects tagged (did the generate script create any geometry?)")
    return problems


def write_scene_manifest(project: ProjectDefinition, summary: Dict[str, Any],
                         settings: Dict[str, Any]) -> str:
    """``outputs/specs/scene_manifest.json``: roles, component -> objects -> materials, camera, render."""
    materials = summary.get("materials") or {}
    assigned = materials.get("assigned") or {}
    components = {
        cid: {"objects": objs, "materials": sorted({assigned[o] for o in objs if o in assigned})}
        for cid, objs in (summary.get("components") or {}).items()
    }
    doc = {
        "schema_version": SCENE_MANIFEST_SCHEMA,
        "harness_version": __version__,
        "run_id": summary.get("run_id"),
        "blender_version": summary.get("blender_version"),
        "settings": {k: v for k, v in settings.items() if k != "timeout"},
        "objects": summary.get("objects", {}),
        "subjects": summary.get("subjects", []),
        "components": components,
        "unmatched_subjects": summary.get("unmatched_subjects", []),
        "preexisting_objects": summary.get("preexisting", []),
        "invalid_roles": summary.get("invalid_roles", []),
        "materials": materials,
        "color_management": summary.get("color_management"),
        "camera": summary.get("camera"),
        "render": summary.get("render"),
        "warnings": summary.get("warnings", []),
    }
    path = os.path.join(project.specs_dir, "scene_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return path


def _print_summary(summary: Dict[str, Any]) -> None:
    roles: Dict[str, int] = {}
    for info in (summary.get("objects") or {}).values():
        roles[info.get("role", "?")] = roles.get(info.get("role", "?"), 0) + 1
    print(f"[Generate] Tagged objects: {roles}")
    for cid, objs in (summary.get("components") or {}).items():
        print(f"[Generate]   {cid:<26} <- {', '.join(objs)}")
    if summary.get("unmatched_subjects"):
        print(f"[Generate]   {len(summary['unmatched_subjects'])} subject(s) without a component keep "
              f"their project materials")
    cam = summary.get("camera") or {}
    print(f"[Generate] Camera: {cam.get('name')} ({cam.get('source')}, {cam.get('type')})")
    if summary.get("render"):
        print(f"[Generate] Initial render: {summary['render']['path']}")
    for w in summary.get("warnings", []):
        print(f"[Generate] WARNING: {w}")


def _run_project_script(project: ProjectDefinition, config: HarnessConfig, harness_env: Dict[str, str]) -> None:
    """Run the generate script with the env contract, in its execution mode."""
    print(f"[Generate] Executing project script: {project.generate_script}")
    with open(project.generate_script, "r", encoding="utf-8") as f:
        script_content = f.read()

    #   socket_client (default): host-side script that talks to Blender itself
    #   bpy_script: script is sent into Blender with the same env contract
    if getattr(project, "execution_mode", "socket_client") != "bpy_script":
        env = os.environ.copy()
        env.update(harness_env)
        env["PYTHONPATH"] = os.getcwd() + (os.pathsep + env["PYTHONPATH"] if "PYTHONPATH" in env else "")
        proc = subprocess.run(
            [sys.executable, project.generate_script],
            env=env,
            capture_output=True,
            text=True,
            cwd=os.getcwd(),
            timeout=max(300.0, float(config.blender.timeout) + 60.0),
        )
        if proc.stdout:
            print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr)
            raise RuntimeError(
                f"Project generation script failed with code {proc.returncode}: {proc.stderr}"
            )
    else:
        print(f"[Generate] Sending script to Blender ({config.blender.host}:{config.blender.port})...")
        response = send_blender_script(
            project.generate_script,
            code=script_content,
            env=harness_env,
            host=config.blender.host,
            port=config.blender.port,
            timeout=config.blender.timeout,
        )
        print(f"[Generate] Blender response status: {response.get('status', 'unknown')}")
        stdout = get_stdout(response)
        if stdout.strip():
            print(stdout.strip())
        if is_error(response):
            raise RuntimeError(
                f"Blender generation failed ({response.get('error_type', 'error')}): "
                f"{response.get('message', 'unknown error')}"
            )
