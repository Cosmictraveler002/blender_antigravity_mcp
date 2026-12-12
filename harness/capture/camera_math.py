"""
Camera maths for capture (Stage 4)
==================================
Plain Python (``math`` only, no bpy / mathutils) so it is unit-tested here and
the same source is sent into Blender (``CAMERA_MATH_SOURCE``).

Conventions (Blender world, as the rest of the harness):
  front is -Y, +Z is up. A view is (azimuth, elevation) in degrees: the camera
  sits at ``centre + r * (sin az * cos el, -cos az * cos el, sin el)``, so
  az 0 = front, 90 = the +X side, 180 = back; el 90 looks straight down.
  Camera basis: ``right = (cos az, sin az, 0)`` (always horizontal, no gimbal
  case), ``back = direction to the camera``, ``up = back x right``. The camera
  object's matrix has columns (right, up, back), as Blender cameras look down
  their local -Z with +Y up.

Framing is exact for the given points (evaluated mesh vertices, or bounding
box corners for other geometry):

* ortho: centre on the projected extent, ``ortho_scale = max(w, h * aspect) * padding``
  with ``sensor_fit = HORIZONTAL`` (aspect = width / height of the frame);
* perspective: aim at the bounding box centre and take the smallest distance
  at which every point lies inside the frame shrunk by ``padding``:
  ``d >= z + |x| * padding / tan(hfov / 2)`` (and the same for y), z being the
  point's offset towards the camera.

Reference fitting places the projected subject on a target box in the image
(the Stage 1 mask's bounding box), by least squares on size, with lateral
camera movement (ortho) or lens shift (perspective) for the position.
"""

import math

SENSOR_WIDTH_MM = 36.0


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def view_basis(azimuth_deg, elevation_deg):
    """(right, up, back) unit vectors for a view."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    back = (math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))
    right = (math.cos(az), math.sin(az), 0.0)
    up = (back[1] * right[2] - back[2] * right[1],
          back[2] * right[0] - back[0] * right[2],
          back[0] * right[1] - back[1] * right[0])
    return right, up, back


def basis_to_euler(right, up, back):
    """XYZ Euler angles (radians) of the rotation with columns (right, up, back)."""
    # R = Rz * Ry * Rx; right has no z component, so y = asin(-right_z) = 0.
    x = math.atan2(up[2], back[2])
    y = math.asin(max(-1.0, min(1.0, -right[2])))
    z = math.atan2(right[1], right[0])
    return (x, y, z)


def bbox(points):
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return lo, hi


def project(points, origin, basis):
    """Points in the view frame: (x right, y up, z towards the camera), relative to origin."""
    right, up, back = basis
    out = []
    for p in points:
        r = _sub(p, origin)
        out.append((_dot(r, right), _dot(r, up), _dot(r, back)))
    return out


def tan_half_fov(lens_mm, aspect, sensor_mm=SENSOR_WIDTH_MM):
    """(tan(hfov/2), tan(vfov/2)) for a horizontal sensor fit."""
    th = sensor_mm / 2.0 / lens_mm
    return th, th / aspect


def frame_ortho(points, azimuth, elevation, aspect, padding):
    """Camera that shows all points with ``padding`` (ortho, sensor fit horizontal)."""
    basis = view_basis(azimuth, elevation)
    right, up, back = basis
    lo, hi = bbox(points)
    centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
    q = project(points, centre, basis)
    x0, x1 = min(p[0] for p in q), max(p[0] for p in q)
    y0, y1 = min(p[1] for p in q), max(p[1] for p in q)
    z0, z1 = min(p[2] for p in q), max(p[2] for p in q)
    w, h = x1 - x0, y1 - y0
    span = max(w, h, z1 - z0, 1e-9)
    scale = max(w, h * aspect, 1e-9) * padding
    aim = _add(centre, _add(_scale(right, (x0 + x1) / 2.0), _scale(up, (y0 + y1) / 2.0)))
    standoff = z1 + span
    location = _add(aim, _scale(back, standoff))
    return {
        "type": "ORTHO", "location": location, "rotation_euler": basis_to_euler(*basis),
        "ortho_scale": scale, "clip_start": span * 0.5, "clip_end": standoff - z0 + span,
        "target": aim, "distance": standoff,
    }


def frame_perspective(points, azimuth, elevation, aspect, padding, lens_mm=50.0, sensor_mm=SENSOR_WIDTH_MM):
    """Closest perspective camera aimed at the bbox centre that shows all points with ``padding``."""
    basis = view_basis(azimuth, elevation)
    _, _, back = basis
    lo, hi = bbox(points)
    centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
    q = project(points, centre, basis)
    th, tv = tan_half_fov(lens_mm, aspect, sensor_mm)
    span = max(max(hi[i] - lo[i] for i in range(3)), 1e-9)
    d = max(max(z + abs(x) * padding / th, z + abs(y) * padding / tv) for x, y, z in q)
    d = max(d, max(p[2] for p in q) + span * 1e-3)
    near = min(d - p[2] for p in q)
    far = max(d - p[2] for p in q)
    return {
        "type": "PERSP", "location": _add(centre, _scale(back, d)), "rotation_euler": basis_to_euler(*basis),
        "lens": lens_mm, "sensor_width": sensor_mm, "shift_x": 0.0, "shift_y": 0.0,
        "clip_start": max(near * 0.5, span * 1e-6), "clip_end": far * 1.5 + span,
        "target": centre, "distance": d,
    }


def image_box_ortho(points, cam, aspect):
    """Normalised image box (x0, y0, x1, y1; y down) of the points under an ortho camera."""
    basis = view_basis(*cam["view"])
    q = project(points, cam["location"], basis)
    s = cam["ortho_scale"]
    xs = [0.5 + p[0] / s for p in q]
    ys = [0.5 - p[1] * aspect / s for p in q]
    return min(xs), min(ys), max(xs), max(ys)


def image_box_perspective(points, cam, aspect):
    """Normalised image box (y down) under a perspective camera with lens shift."""
    basis = view_basis(*cam["view"])
    q = project(points, cam["location"], basis)
    th, tv = tan_half_fov(cam["lens"], aspect, cam.get("sensor_width", SENSOR_WIDTH_MM))
    uw, uh = shift_units(aspect)
    xs, ys = [], []
    for x, y, z in q:
        depth = -z
        if depth <= 0:
            raise ValueError("point behind the camera")
        xs.append(0.5 + x / (depth * 2.0 * th) - cam.get("shift_x", 0.0) * uw)
        ys.append(0.5 - y / (depth * 2.0 * tv) + cam.get("shift_y", 0.0) * uh)
    return min(xs), min(ys), max(xs), max(ys)


def shift_units(aspect):
    """
    Size of one unit of Blender lens shift in frame widths and heights: shift
    is measured in the larger frame dimension. A positive shift moves the
    frame right / up, so the subject moves left / down in the image.
    """
    return max(1.0, 1.0 / aspect), max(aspect, 1.0)


def _ls_scale(pw, ph, mw, mh):
    """Factor k minimising (k*pw - mw)^2 + (k*ph - mh)^2."""
    return (pw * mw + ph * mh) / max(pw * pw + ph * ph, 1e-18)


def fit_reference(points, azimuth, elevation, aspect, target_box, ortho=True, lens_mm=50.0,
                  sensor_mm=SENSOR_WIDTH_MM):
    """
    Camera whose image of the points best covers ``target_box`` (normalised
    x0, y0, x1, y1 with y down): size by least squares over width and height,
    position exact. Returns the camera dict plus the residual box error.
    """
    tx0, ty0, tx1, ty1 = target_box
    mw, mh = tx1 - tx0, ty1 - ty0
    mcx, mcy = (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0
    basis = view_basis(azimuth, elevation)
    right, up, back = basis
    lo, hi = bbox(points)
    centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
    q = project(points, centre, basis)
    span = max(max(hi[i] - lo[i] for i in range(3)), 1e-9)
    z0, z1 = min(p[2] for p in q), max(p[2] for p in q)

    if ortho:
        x0, x1 = min(p[0] for p in q), max(p[0] for p in q)
        y0, y1 = min(p[1] for p in q), max(p[1] for p in q)
        w, h = x1 - x0, y1 - y0
        # w = mw * S and h = mh * S / aspect, solved for S by least squares.
        s = (w * mw + h * mh / aspect) / max(mw * mw + (mh / aspect) ** 2, 1e-18)
        s = max(s, 1e-9)
        u = (x0 + x1) / 2.0 - (mcx - 0.5) * s
        v = (y0 + y1) / 2.0 + (mcy - 0.5) * s / aspect
        standoff = z1 + span
        cam = {"type": "ORTHO", "view": (azimuth, elevation), "ortho_scale": s,
               "location": _add(centre, _add(_add(_scale(right, u), _scale(up, v)), _scale(back, standoff))),
               "clip_start": span * 0.5, "clip_end": standoff - z0 + span}
        box = image_box_ortho(points, cam, aspect)
    else:
        th, tv = tan_half_fov(lens_mm, aspect, sensor_mm)
        cam = {"type": "PERSP", "view": (azimuth, elevation), "lens": lens_mm, "sensor_width": sensor_mm,
               "shift_x": 0.0, "shift_y": 0.0}

        def size_ratio(d):
            cam["location"] = _add(centre, _scale(back, d))
            bx0, by0, bx1, by1 = image_box_perspective(points, cam, aspect)
            return _ls_scale(bx1 - bx0, by1 - by0, mw, mh)

        lo_d = z1 + span * 1e-3
        hi_d = z1 + span * 1e4
        # size_ratio grows with distance (the subject shrinks); find ratio == 1.
        for _ in range(200):
            mid = math.sqrt(lo_d * hi_d) if lo_d > 0 else (lo_d + hi_d) / 2.0
            if size_ratio(mid) < 1.0:
                lo_d = mid
            else:
                hi_d = mid
            if hi_d - lo_d < span * 1e-9:
                break
        d = (lo_d + hi_d) / 2.0
        cam["location"] = _add(centre, _scale(back, d))
        bx0, by0, bx1, by1 = image_box_perspective(points, cam, aspect)
        uw, uh = shift_units(aspect)
        cam["shift_x"] = ((bx0 + bx1) / 2.0 - mcx) / uw
        cam["shift_y"] = (mcy - (by0 + by1) / 2.0) / uh
        near = min(d - p[2] for p in q)
        far = max(d - p[2] for p in q)
        cam["clip_start"] = max(near * 0.5, span * 1e-6)
        cam["clip_end"] = far * 1.5 + span
        box = image_box_perspective(points, cam, aspect)

    cam["rotation_euler"] = basis_to_euler(*basis)
    cam["image_box"] = box
    cam["box_error"] = max(abs(box[0] - tx0), abs(box[1] - ty0), abs(box[2] - tx1), abs(box[3] - ty1))
    return cam


def frame_view(points, view, aspect, padding):
    """Frame one capture view (dict with azimuth, elevation, ortho, optional lens)."""
    if view.get("ortho"):
        cam = frame_ortho(points, view["azimuth"], view["elevation"], aspect, padding)
    else:
        cam = frame_perspective(points, view["azimuth"], view["elevation"], aspect, padding,
                                view.get("lens", 50.0))
    cam["view"] = (view["azimuth"], view["elevation"])
    return cam


def image_box(points, cam, aspect):
    """Normalised image box of the points under either camera type."""
    if cam["type"] == "ORTHO":
        return image_box_ortho(points, cam, aspect)
    return image_box_perspective(points, cam, aspect)
