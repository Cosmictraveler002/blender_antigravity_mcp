"""
A very small stand-in for ``bpy``: just enough of the node API to run the
material builder's Blender-side code and check what it wires, without Blender.
Socket names and types follow Blender 4.x (the Mix node has typed duplicates).
It is strict where mistakes are likely: unknown socket names raise KeyError,
links must go output -> input, colour-space names are validated.
"""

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
}
COLORSPACES = {"sRGB", "Non-Color", "Linear Rec.709", "Filmic Log"}


class Socket:
    def __init__(self, node, name, type_, is_output):
        self.node, self.name, self.type, self.is_output = node, name, type_, is_output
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
        self.append(n)
        return n


class Links(list):
    def new(self, from_socket, to_socket):
        if not from_socket.is_output or to_socket.is_output:
            raise RuntimeError(f"fake bpy: bad link {from_socket.name} -> {to_socket.name}")
        if not from_socket.enabled or not to_socket.enabled:
            raise RuntimeError(f"fake bpy: link to a hidden socket {from_socket.name} -> {to_socket.name}")
        link = types.SimpleNamespace(from_socket=from_socket, to_socket=to_socket,
                                     from_node=from_socket.node, to_node=to_socket.node)
        to_socket.links = [link]
        self.append(link)
        return link


class Material:
    def __init__(self, name):
        self.name = name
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


class MeshObject:
    type = "MESH"

    def __init__(self, name, uv_maps=(), dims=(1.0, 1.0, 1.0), props=None):
        self.name = name
        self.dimensions = dims
        self.data = types.SimpleNamespace(materials=[], uv_layers=UVLayers(types.SimpleNamespace(name=n) for n in uv_maps))
        self._props = dict(props or {})

    def get(self, key, default=None):
        return self._props.get(key, default)


def make_module(objects=()):
    bpy = types.ModuleType("bpy")
    bpy.data = types.SimpleNamespace(materials=Named(Material), images=Images(), objects=list(objects))
    bpy.app = types.SimpleNamespace(version=(4, 2, 0), version_string="4.2.0", background=True)
    bpy.types = types.SimpleNamespace()
    bpy.context = types.SimpleNamespace(scene=None)
    return bpy
