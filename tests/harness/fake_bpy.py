"""
A very small stand-in for ``bpy``: just enough of the node API to run the
material builder's Blender-side code and check what it wires, without Blender.
Socket names and types follow Blender 4.x (the Mix node has typed duplicates).
It is strict where mistakes are likely: unknown socket names raise KeyError,
links must go output -> input, colour-space names are validated.
"""

import os
import types

_SOCKETS = {
    "ShaderNodeOutputMaterial": ([("Surface", "SHADER"), ("Volume", "SHADER")], []),
    "ShaderNodeBsdfPrincipled": ([("Base Color", "RGBA"), ("Metallic", "VALUE"), ("Roughness", "VALUE"),
                                  ("IOR", "VALUE"), ("Alpha", "VALUE"), ("Normal", "VECTOR"),
                                  ("Specular IOR Level", "VALUE")], [("BSDF", "SHADER")]),
    "ShaderNodeTexCoord": ([], [("Generated", "VECTOR"), ("Normal", "VECTOR"), ("UV", "VECTOR"),
                                ("Object", "VECTOR")]),
    "ShaderNodeMapping": ([("Vector", "VECTOR"), ("Location", "VECTOR"), ("Rotation", "VECTOR"),
                           ("Scale", "VECTOR")], [("Vector", "VECTOR")]),
    "ShaderNodeTexImage": ([("Vector", "VECTOR")], [("Color", "RGBA"), ("Alpha", "VALUE")]),
    "ShaderNodeNormalMap": ([("Strength", "VALUE"), ("Color", "RGBA")], [("Normal", "VECTOR")]),
    "ShaderNodeBump": ([("Strength", "VALUE"), ("Distance", "VALUE"), ("Height", "VALUE"), ("Normal", "VECTOR")],
                       [("Normal", "VECTOR")]),
    "ShaderNodeMix": ([("Factor", "VALUE"), ("Factor", "VECTOR"), ("A", "VALUE"), ("B", "VALUE"),
                       ("A", "VECTOR"), ("B", "VECTOR"), ("A", "RGBA"), ("B", "RGBA")],
                      [("Result", "VALUE"), ("Result", "VECTOR"), ("Result", "RGBA")]),
    "ShaderNodeUVMap": ([], [("UV", "VECTOR")]),
    "ShaderNodeRGB": ([], [("Color", "RGBA")]),
    "ShaderNodeEmission": ([("Color", "RGBA"), ("Strength", "VALUE")], [("Emission", "SHADER")]),
}
COLORSPACES = {"sRGB", "Non-Color", "Linear Rec.709", "Filmic Log"}


class Socket:
    def __init__(self, node, name, type_, is_output):
        self.node, self.name, self.type, self.is_output = node, name, type_, is_output
        self.identifier = name
        self.enabled = True
        self.default_value = (0.0, 0.0, 0.0, 1.0) if type_ == "RGBA" else (
            (1.0, 1.0, 1.0) if type_ == "VECTOR" else 0.0)
        self.links = []


class Sockets(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for s in self:
                if s.name == key:
                    return s
            raise KeyError(key)
        return list.__getitem__(self, key)

    def get(self, key, default=None):
        for s in self:
            if s.name == key:
                return s
        return default


class Node:
    def __init__(self, bl_idname):
        if bl_idname not in _SOCKETS:
            raise RuntimeError(f"fake bpy: unknown node type {bl_idname}")
        self.bl_idname = bl_idname
        self.name = bl_idname
        self.is_active_output = bl_idname == "ShaderNodeOutputMaterial"
        ins, outs = _SOCKETS[bl_idname]
        self.inputs = Sockets(Socket(self, n, t, False) for n, t in ins)
        self.outputs = Sockets(Socket(self, n, t, True) for n, t in outs)
        self.location = (0, 0)
        if bl_idname == "ShaderNodeMix":
            self._data_type = "FLOAT"
            self._sync_mix()

    # The Mix node shows only the sockets of its data type.
    def _sync_mix(self):
        for s in list(self.inputs) + list(self.outputs):
            if s.name == "Factor":
                s.enabled = s.type == "VALUE"
            else:
                s.enabled = s.type == {"FLOAT": "VALUE", "VECTOR": "VECTOR", "RGBA": "RGBA"}[self._data_type]

    @property
    def data_type(self):
        return self._data_type

    @data_type.setter
    def data_type(self, v):
        if v not in ("FLOAT", "VECTOR", "RGBA"):
            raise TypeError(v)
        self._data_type = v
        self._sync_mix()


class Nodes(list):
    def new(self, type):
        n = Node(type)
        names = {x.name for x in self}
        base, i = n.name, 1
        while n.name in names:
            n.name = f"{base}.{i:03d}"
            i += 1
        self.append(n)
        return n

    def remove(self, node):
        list.remove(self, node)


class Links(list):
    def new(self, from_socket, to_socket):
        if not from_socket.is_output or to_socket.is_output:
            raise RuntimeError(f"fake bpy: bad link {from_socket.name} -> {to_socket.name}")
        if not from_socket.enabled or not to_socket.enabled:
            raise RuntimeError(f"fake bpy: link to a hidden socket {from_socket.name} -> {to_socket.name}")
        link = types.SimpleNamespace(from_socket=from_socket, to_socket=to_socket,
                                     from_node=from_socket.node, to_node=to_socket.node)
        for old in list(to_socket.links):
            self.remove(old)
        to_socket.links = [link]
        from_socket.links.append(link)
        self.append(link)
        return link

    def remove(self, link):
        if link in self:
            list.remove(self, link)
        if link in link.to_socket.links:
            link.to_socket.links.remove(link)
        if link in link.from_socket.links:
            link.from_socket.links.remove(link)


class Material:
    def __init__(self, name):
        self.name = name
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.use_nodes = False
        self.node_tree = types.SimpleNamespace(nodes=Nodes(), links=Links())


class ColorSpace:
    def __init__(self):
        self._name = "sRGB"

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, v):
        if v not in COLORSPACES:
            raise TypeError(f"enum '{v}' not found")
        self._name = v


class Image:
    def __init__(self, path):
        self.filepath = path
        self.colorspace_settings = ColorSpace()
        self.alpha_mode = "STRAIGHT"


class Named(list):
    def __init__(self, factory):
        super().__init__()
        self._factory = factory

    def get(self, name, default=None):
        for x in self:
            if x.name == name:
                return x
        return default

    def new(self, name):
        x = self._factory(name)
        self.append(x)
        return x


class Images(list):
    def load(self, path, check_existing=False):
        for im in self:
            if check_existing and im.filepath == path:
                return im
        im = Image(path)
        self.append(im)
        return im


class UVLayers(list):
    def get(self, name, default=None):
        for u in self:
            if u.name == name:
                return u
        return default

    @property
    def active(self):
        return self[0] if self else None


class IDProps:
    """Custom properties (obj["key"]) as on Blender ID blocks."""

    def _props_dict(self):
        if "_props" not in self.__dict__:
            self._props = {}
        return self._props

    def get(self, key, default=None):
        return self._props_dict().get(key, default)

    def __getitem__(self, key):
        return self._props_dict()[key]

    def __setitem__(self, key, value):
        self._props_dict()[key] = value

    def __delitem__(self, key):
        del self._props_dict()[key]

    def __contains__(self, key):
        return key in self._props_dict()

    def keys(self):
        return list(self._props_dict())


class SceneObject(IDProps):
    """Object with a world transform (translation only) and a box of size ``dims``."""

    def __init__(self, name, type_="MESH", data=None, dims=(1.0, 1.0, 1.0), location=(0.0, 0.0, 0.0),
                 props=None, hide_render=False):
        self.name = name
        self.type = type_
        self.data = data
        self.dimensions = dims
        self.location = location
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.hide_render = hide_render
        self._props = dict(props or {})

    @property
    def matrix_world(self):
        x, y, z = self.location
        return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]

    @property
    def bound_box(self):
        hx, hy, hz = (d / 2.0 for d in self.dimensions)
        return [(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]

    def evaluated_get(self, depsgraph):
        return self


class MeshObject(SceneObject):
    def __init__(self, name, uv_maps=(), dims=(1.0, 1.0, 1.0), props=None, location=(0.0, 0.0, 0.0),
                 hide_render=False):
        data = types.SimpleNamespace(materials=[], uv_layers=UVLayers(types.SimpleNamespace(name=n) for n in uv_maps))
        super().__init__(name, "MESH", data, dims, location, props, hide_render)

    @property
    def material_slots(self):
        return [types.SimpleNamespace(material=m) for m in self.data.materials]


class CameraData:
    def __init__(self, name):
        self.name = name
        self.type = "PERSP"
        self.sensor_fit = "AUTO"
        self.ortho_scale = 6.0
        self.lens = 50.0
        self.sensor_width = 36.0
        self.shift_x = self.shift_y = 0.0
        self.clip_start = 0.1
        self.clip_end = 100.0


def _enum(items):
    return types.SimpleNamespace(enum_items=[types.SimpleNamespace(identifier=i) for i in items])


def _enum_error(value, allowed):
    # Blender's wording; the compat layer parses the list out of it.
    return TypeError(f'bpy_struct: item.attr = val: enum "{value}" not found in {tuple(allowed)!r}')


class ViewSettings:
    TRANSFORMS = ("Standard", "Filmic", "AgX", "Raw")
    LOOKS = ("None", "Medium High Contrast")
    # Blender 5.x: dynamic enums report a placeholder through bl_rna.
    bl_rna = types.SimpleNamespace(properties={"view_transform": _enum(["NONE"]), "look": _enum(["NONE"])})

    def __init__(self):
        self._vt, self._look = "AgX", "Medium High Contrast"
        self.exposure, self.gamma = 0.65, 1.2
        self.use_curve_mapping = True

    @property
    def view_transform(self):
        return self._vt

    @view_transform.setter
    def view_transform(self, v):
        if v not in self.TRANSFORMS:
            raise _enum_error(v, self.TRANSFORMS)
        self._vt = v

    @property
    def look(self):
        return self._look

    @look.setter
    def look(self, v):
        if v not in self.LOOKS:
            raise _enum_error(v, self.LOOKS)
        self._look = v


class Scene:
    def __init__(self, bpy):
        self._bpy = bpy
        self.objects = []
        self.camera = None
        self.view_settings = ViewSettings()
        self.name = "Scene"
        self.render = types.SimpleNamespace(
            resolution_x=1600, resolution_y=900, resolution_percentage=50, pixel_aspect_x=1.0, pixel_aspect_y=1.0,
            filepath="//project_render", engine="CYCLES", film_transparent=False,
            image_settings=types.SimpleNamespace(file_format="JPEG", color_mode="RGB", color_depth="16"))
        self.cycles = types.SimpleNamespace(samples=256)
        self.eevee = types.SimpleNamespace(taa_render_samples=64)
        self.collection = types.SimpleNamespace(objects=types.SimpleNamespace(link=self.link))
        self.renders = []   # (filepath, camera name, view transform) per render

    def link(self, obj):
        self.objects.append(obj)
        if obj not in self._bpy.data.objects:
            self._bpy.data.objects.append(obj)


class LightData:
    def __init__(self, name, type_="POINT"):
        self.name, self.type, self.energy = name, type_, 10.0


class DataCollection(Named):
    """bpy.data.<collection> with new/remove."""

    def remove(self, item, **kw):
        if item in self:
            list.remove(self, item)


class Timers:
    """bpy.app.timers: registered functions are run by ``run_all`` (tests drive them)."""

    def __init__(self):
        self.pending = []

    def register(self, fn, first_interval=0.0, **kw):
        self.pending.append(fn)

    def run_all(self, limit=10000):
        n = 0
        while self.pending and n < limit:
            fn = self.pending.pop(0)
            if fn() is not None:
                self.pending.append(fn)
            n += 1
        return n


def _append(coll, item):
    coll.append(item)
    return item


def make_scene_module(objects=(), orphans=(), render_hook=None):
    """
    A bpy with one scene holding ``objects`` (``orphans`` exist only in
    bpy.data), cameras, colour management and a render operator that writes
    an empty file at ``scene.render.filepath``.
    """
    bpy = make_module()
    bpy.data.objects = DataCollection(lambda name, data=None: SceneObject(name, "MESH", data))
    bpy.data.objects.new = lambda name, data=None, object_data=None: _new_object(bpy, name, data or object_data)
    bpy.data.cameras = DataCollection(CameraData)
    bpy.data.lights = DataCollection(LightData)
    bpy.data.lights.new = lambda name, type="POINT": _append(bpy.data.lights, LightData(name, type))
    scene = Scene(bpy)
    bpy.data.scenes = DataCollection(lambda n: None)
    bpy.data.scenes.append(scene)
    _remove_obj = bpy.data.objects.remove

    def remove_object(obj, **kw):
        _remove_obj(obj)
        if obj in scene.objects:
            scene.objects.remove(obj)

    bpy.data.objects.remove = remove_object
    bpy.app.driver_namespace = {}
    bpy.app.timers = Timers()
    for o in objects:
        scene.link(o)
    for o in orphans:
        bpy.data.objects.append(o)
    bpy.context = types.SimpleNamespace(scene=scene, evaluated_depsgraph_get=lambda: object())
    geometry = ["MESH", "CURVE", "SURFACE", "META", "FONT", "GREASEPENCIL", "POINTCLOUD", "VOLUME"]
    bpy.types = types.SimpleNamespace(
        Object=types.SimpleNamespace(bl_rna=types.SimpleNamespace(
            properties={"type": _enum(geometry + ["CAMERA", "LIGHT", "EMPTY", "ARMATURE"])})),
        RenderSettings=types.SimpleNamespace(bl_rna=types.SimpleNamespace(
            properties={"engine": _enum(["BLENDER_EEVEE_NEXT", "CYCLES", "BLENDER_WORKBENCH"])})))

    def render(write_still=False, **kw):
        path = scene.render.filepath
        if render_hook is not None:
            render_hook(scene)
        scene.renders.append((path, scene.camera.name if scene.camera else None,
                              scene.view_settings.view_transform))
        if write_still and not (render_hook is not None and os.path.isfile(path) and
                                getattr(render_hook, "writes", False)):
            with open(path, "wb") as f:
                f.write(b"PNG")
        return {"FINISHED"}

    bpy.ops = types.SimpleNamespace(render=types.SimpleNamespace(render=render))
    return bpy


def _new_object(bpy, name, data):
    type_ = ("CAMERA" if isinstance(data, CameraData) else "LIGHT" if isinstance(data, LightData)
             else "EMPTY" if data is None else "MESH")
    obj = SceneObject(name, type_, data)
    bpy.data.objects.append(obj)
    return obj


def make_module(objects=()):
    bpy = types.ModuleType("bpy")
    bpy.data = types.SimpleNamespace(materials=Named(Material), images=Images(), objects=list(objects))
    bpy.app = types.SimpleNamespace(version=(4, 2, 0), version_string="4.2.0", background=True)
    bpy.types = types.SimpleNamespace()
    bpy.context = types.SimpleNamespace(scene=None)
    return bpy
