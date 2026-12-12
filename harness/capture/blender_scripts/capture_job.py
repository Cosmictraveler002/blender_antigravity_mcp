# Blender-side capture job (Stage 4). A code fragment, not a module: it is
# sent into Blender after BLENDER_COMPAT_SNIPPET and the source of
# harness/capture/camera_math.py (see harness/capture/blender_code.py).
#
# harness_capture_start(params) returns at once with a job id and renders one
# pass per timer step, so the add-on keeps answering harness_capture_status
# polls between renders (4.7). Scene state is restored when the job ends,
# fails or is cancelled (4.6).

import bpy, json, math, os, re, traceback, uuid

_CJ_BACKDROP = {"backdrop", "floor", "ground", "wall", "table", "studio", "cyclorama", "sweep"}
_CJ_GEOMETRY = {"MESH", "CURVE", "CURVES", "SURFACE", "META", "FONT", "GPENCIL", "GREASEPENCIL",
                "POINTCLOUD", "VOLUME"}
_CJ_MAX_POINTS = 60000          # per object; denser meshes are subsampled
_CJ_TEMP_PREFIX = "HarnessCapture"


def _cj_words(name):
    return {w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+", str(name))}


def _cj_is_geometry(obj):
    return obj.type in _CJ_GEOMETRY


def harness_subjects(scene):
    """(subjects, backdrops, source): Stage 3 tags, else names (4.1)."""
    objs = list(scene.objects)
    tagged = [o for o in objs if o.get("harness_role") == "subject" and not o.hide_render]
    if tagged:
        backdrops = [o for o in objs if o.get("harness_role") == "backdrop"]
        return tagged, backdrops, "tag"
    geo = [o for o in objs if _cj_is_geometry(o) and not o.hide_render]
    backdrops = [o for o in geo if _CJ_BACKDROP & _cj_words(o.name)]
    subjects = [o for o in geo if o not in backdrops and not o.name.startswith(_CJ_TEMP_PREFIX)]
    return subjects, backdrops, "name_heuristic"


def _cj_depsgraph(scene):
    if scene == bpy.context.scene:
        return bpy.context.evaluated_depsgraph_get()
    dg = scene.view_layers[0].depsgraph
    try:
        dg.update()
    except Exception:
        pass
    return dg


def harness_subject_points(scene, objs):
    """World-space points of the evaluated subjects: mesh vertices, else bounding box corners."""
    dg = _cj_depsgraph(scene)
    pts = []
    for o in objs:
        ev = o.evaluated_get(dg)
        m = ev.matrix_world
        local = []
        data = getattr(ev, "data", None)
        verts = getattr(data, "vertices", None) if o.type == "MESH" else None
        if verts is not None and len(verts):
            n = len(verts)
            co = [0.0] * (3 * n)
            verts.foreach_get("co", co)
            step = max(1, n // _CJ_MAX_POINTS)
            local = [(co[3 * i], co[3 * i + 1], co[3 * i + 2]) for i in range(0, n, step)]
        else:
            local = [tuple(c) for c in ev.bound_box]
        for c in local:
            pts.append(tuple(m[i][0] * c[0] + m[i][1] * c[1] + m[i][2] * c[2] + m[i][3] for i in range(3)))
    return pts


def harness_apply_camera(cam_obj, cam):
    """Put a camera dict from camera_math onto a Blender camera object."""
    data = cam_obj.data
    data.type = cam["type"]
    data.sensor_fit = "HORIZONTAL"
    if cam["type"] == "ORTHO":
        data.ortho_scale = cam["ortho_scale"]
        data.shift_x = data.shift_y = 0.0
    else:
        data.lens = cam["lens"]
        data.sensor_width = cam.get("sensor_width", SENSOR_WIDTH_MM)
        data.shift_x = cam.get("shift_x", 0.0)
        data.shift_y = cam.get("shift_y", 0.0)
    data.clip_start = cam["clip_start"]
    data.clip_end = cam["clip_end"]
    cam_obj.location = tuple(cam["location"])
    cam_obj.rotation_mode = "XYZ"
    cam_obj.rotation_euler = tuple(cam["rotation_euler"])


def harness_reference_camera(points, spec):
    """camera_math camera for a reference spec (direction + target box)."""
    w, h = spec["render_size"]
    return fit_reference(points, spec["azimuth"], spec["elevation"], w / float(h), tuple(spec["target_box"]),
                         ortho=spec["ortho"], lens_mm=spec.get("lens", 50.0))


# ─────────────────────────────────────────────── scene state (4.6)

def _cj_links(mat):
    if not mat.use_nodes or mat.node_tree is None:
        return []
    return sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier)
                  for l in mat.node_tree.links)


def harness_scene_state(scene, materials=()):
    """JSON-able snapshot of everything capture touches (for restore and for diffing)."""
    r, im, vs = scene.render, scene.render.image_settings, scene.view_settings
    st = {
        "camera": scene.camera.name if scene.camera else None,
        "filepath": r.filepath, "resolution": [r.resolution_x, r.resolution_y, r.resolution_percentage],
        "file_format": im.file_format, "color_mode": im.color_mode, "color_depth": im.color_depth,
        "film_transparent": bool(r.film_transparent), "engine": r.engine,
        "view_transform": vs.view_transform, "look": vs.look, "exposure": float(vs.exposure),
        "gamma": float(vs.gamma),
        "hide_render": {o.name: bool(o.hide_render) for o in scene.objects},
        "objects": sorted(o.name for o in bpy.data.objects),
        "materials": {m.name: _cj_links(m) for m in materials},
    }
    if hasattr(scene, "cycles"):
        st["cycles_samples"] = int(scene.cycles.samples)
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        st["eevee_samples"] = int(scene.eevee.taa_render_samples)
    return st


def _cj_restore(scene, st):
    r, im, vs = scene.render, scene.render.image_settings, scene.view_settings
    scene.camera = bpy.data.objects.get(st["camera"]) if st["camera"] else None
    r.filepath = st["filepath"]
    r.resolution_x, r.resolution_y, r.resolution_percentage = st["resolution"]
    im.file_format = st["file_format"]
    im.color_mode = st["color_mode"]
    im.color_depth = st["color_depth"]
    r.film_transparent = st["film_transparent"]
    r.engine = st["engine"]
    vs.view_transform = st["view_transform"]
    vs.look = st["look"]
    vs.exposure = st["exposure"]
    vs.gamma = st["gamma"]
    for o in scene.objects:
        if o.name in st["hide_render"]:
            o.hide_render = st["hide_render"][o.name]
    if "cycles_samples" in st:
        scene.cycles.samples = st["cycles_samples"]
    if "eevee_samples" in st:
        scene.eevee.taa_render_samples = st["eevee_samples"]


# ─────────────────────────────────────────────── albedo pass (4.5)

def _cj_colour_source(node):
    for name in ("Base Color", "Color"):
        sock = node.inputs.get(name) if hasattr(node.inputs, "get") else None
        if sock is not None:
            return sock
    return None


def _cj_albedo_swap(materials):
    """Route each material's base colour to an Emission shader (strength 1). Returns undo records."""
    undo = []
    for mat in materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        outs = [n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
        out = next((n for n in outs if getattr(n, "is_active_output", False)), outs[0] if outs else None)
        if out is None:
            continue
        surf = out.inputs["Surface"]
        old = surf.links[0].from_socket if surf.links else None
        shader = old.node if old is not None else None
        src = _cj_colour_source(shader) if shader is not None else None
        em = nodes.new("ShaderNodeEmission")
        em.name = _CJ_TEMP_PREFIX + "Albedo"
        em.inputs["Strength"].default_value = 1.0
        if src is not None and src.links:
            links.new(src.links[0].from_socket, em.inputs["Color"])
        elif src is not None:
            em.inputs["Color"].default_value = tuple(src.default_value)
        else:
            em.inputs["Color"].default_value = tuple(mat.diffuse_color)
        links.new(em.outputs["Emission"], surf)
        undo.append((mat, em, old, surf))
    return undo


def _cj_albedo_undo(undo):
    for mat, em, old, surf in undo:
        links = mat.node_tree.links
        if old is not None:
            links.new(old, surf)
        else:
            for l in list(surf.links):
                links.remove(l)
        mat.node_tree.nodes.remove(em)


# ─────────────────────────────────────────────── the job

def _cj_materials(objs):
    seen = {}
    for o in objs:
        for slot in getattr(o, "material_slots", []):
            if slot.material is not None:
                seen[slot.material.name] = slot.material
    return list(seen.values())


def _cj_tasks(params):
    tasks = []
    for v in params.get("views", []):
        tasks.append({"name": v["name"], "kind": "orbit", "pass": "beauty", "view": v})
    for name, spec in (params.get("reference") or {}).items():
        tasks.append({"name": name, "kind": "reference", "pass": "beauty", "spec": spec})
        if params.get("albedo_pass", True):
            tasks.append({"name": name, "kind": "reference", "pass": "albedo", "spec": spec})
    return tasks


def _cj_run(job, params):
    scene = bpy.data.scenes.get(params["scene"]) if params.get("scene") else bpy.context.scene
    subjects, backdrops, source = harness_subjects(scene)
    if not subjects:
        raise RuntimeError("no subject objects to capture (tag them harness_role='subject' or add geometry)")
    points = harness_subject_points(scene, subjects)
    materials = _cj_materials(subjects)
    state = harness_scene_state(scene, materials)
    job["subjects"] = {"source": source, "objects": [o.name for o in subjects],
                       "backdrops_hidden": [o.name for o in backdrops], "points": len(points)}
    lo, hi = bbox(points)
    job["bbox"] = {"min": list(lo), "max": list(hi)}
    out_dir = params["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    temp = []
    undo = []
    try:
        cam_data = bpy.data.cameras.new(_CJ_TEMP_PREFIX + "Cam")
        cam = bpy.data.objects.new(_CJ_TEMP_PREFIX + "Cam", cam_data)
        scene.collection.objects.link(cam)
        temp.append((cam, cam_data, bpy.data.cameras))
        sun_data = bpy.data.lights.new(_CJ_TEMP_PREFIX + "Sun", "SUN")
        sun_data.energy = float(params.get("sun_strength", 2.0))
        sun = bpy.data.objects.new(_CJ_TEMP_PREFIX + "Sun", sun_data)
        scene.collection.objects.link(sun)
        temp.append((sun, sun_data, bpy.data.lights))
        scene.camera = cam

        r = scene.render
        r.resolution_percentage = 100
        r.image_settings.file_format = "PNG"
        r.image_settings.color_mode = "RGBA"
        r.image_settings.color_depth = "8"
        r.film_transparent = True
        for o in backdrops:
            o.hide_render = True
        samples = int(params.get("samples", 64))
        albedo_samples = int(params.get("albedo_samples", 16))

        for task in job["tasks"]:
            if task["kind"] == "orbit":
                w, h = params["resolution"]
                v = task["view"]
                c = frame_view(points, v, w / float(h), float(params.get("padding", 1.25)))
                fname = f"viewport_{task['name']}.png"
            else:
                w, h = task["spec"]["render_size"]
                c = harness_reference_camera(points, task["spec"])
                fname = f"{'reference' if task['pass'] == 'beauty' else 'albedo'}_{task['name']}.png"
            r.resolution_x, r.resolution_y = int(w), int(h)
            harness_apply_camera(cam, c)
            # Sun from the camera's side, tilted 20° sideways and 25° up so flat metal
            # faces don't mirror it straight back; distance-independent.
            az, el = c["view"]
            sun.rotation_mode = "XYZ"
            sun.rotation_euler = basis_to_euler(*view_basis(az + 20.0, max(-89.0, min(89.0, el + 25.0))))
            if task["pass"] == "albedo":
                sun.hide_render = True
                scene.view_settings.view_transform = "Standard"
                try:
                    scene.view_settings.look = "None"
                except TypeError:
                    pass
                scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
                undo = _cj_albedo_swap(materials)
                n = albedo_samples
            else:
                sun.hide_render = False
                n = samples
            if hasattr(scene, "cycles"):
                scene.cycles.samples = min(state.get("cycles_samples", n), n) if task["pass"] == "beauty" else n
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = n
            path = os.path.join(out_dir, fname)
            r.filepath = path
            bpy.ops.render.render(write_still=True, scene=scene.name)
            if undo:
                _cj_albedo_undo(undo)
                undo = []
                scene.view_settings.view_transform = state["view_transform"]
                scene.view_settings.look = state["look"]
                scene.view_settings.exposure, scene.view_settings.gamma = state["exposure"], state["gamma"]
            aspect = w / float(h)
            centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
            cbox = image_box([centre], c, aspect)
            entry = {
                "name": task["name"], "kind": task["kind"], "pass": task["pass"], "path": path,
                "file_name": fname, "exists": os.path.isfile(path), "resolution": [int(w), int(h)],
                "camera": {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
                "image_box": list(image_box(points, c, aspect)),
                "center_px": [cbox[0] * w, cbox[1] * h],
            }
            if task["kind"] == "orbit":
                entry.update({"azimuth": task["view"]["azimuth"], "elevation": task["view"]["elevation"],
                              "ortho": bool(task["view"].get("ortho"))})
            else:
                s = task["spec"]
                entry.update({"azimuth": s["azimuth"], "elevation": s["elevation"], "ortho": bool(s["ortho"]),
                              "target_box": s["target_box"], "box_error": c.get("box_error")})
            job["results"].append(entry)
            job["done"] += 1
            yield
    finally:
        if undo:
            _cj_albedo_undo(undo)
        for obj, data, coll in temp:
            try:
                bpy.data.objects.remove(obj)
                coll.remove(data)
            except Exception:
                pass
        _cj_restore(scene, state)
        after = harness_scene_state(scene, materials)
        job["state_changes"] = sorted(k for k in state if state[k] != after.get(k))


def _cj_jobs():
    return bpy.app.driver_namespace.setdefault("harness_capture_jobs", {})


def _cj_public(job):
    return {k: v for k, v in job.items() if not k.startswith("_")}


def harness_capture_start(params):
    job_id = uuid.uuid4().hex[:12]
    job = {"id": job_id, "status": "running", "done": 0, "results": [], "error": None}
    job["tasks"] = _cj_tasks(params)
    job["total"] = len(job["tasks"])
    gen = _cj_run(job, params)
    job["_gen"] = gen
    _cj_jobs()[job_id] = job

    def step():
        if job["status"] != "running":
            return None
        try:
            next(gen)
            return 0.01
        except StopIteration:
            job["status"] = "complete"
        except Exception as e:
            job["status"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
            job["traceback"] = traceback.format_exc()
        return None

    bpy.app.timers.register(step, first_interval=0.05)
    print("__CAPTURE_JOB__" + json.dumps({"job_id": job_id, "total": job["total"]}))
    return job_id


def harness_capture_status(job_id):
    job = _cj_jobs().get(job_id)
    if job is None:
        print("__CAPTURE_STATUS__" + json.dumps({"id": job_id, "status": "unknown"}))
        return
    pub = _cj_public(job)
    pub.pop("tasks", None)
    print("__CAPTURE_STATUS__" + json.dumps(pub))
    if job["status"] != "running":
        _cj_jobs().pop(job_id, None)


def harness_capture_cancel(job_id):
    job = _cj_jobs().get(job_id)
    if job is not None and job["status"] == "running":
        job["status"] = "cancelled"
        try:
            job["_gen"].close()          # runs the restore in the generator's finally
        except Exception:
            pass
    print("__CAPTURE_STATUS__" + json.dumps({"id": job_id, "status": job["status"] if job else "unknown"}))
