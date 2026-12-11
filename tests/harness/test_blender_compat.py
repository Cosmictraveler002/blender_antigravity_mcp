"""Blender version support and Blender-side compat helpers."""

import pytest

from harness.blender.compat import (
    BLENDER_COMPAT_SNIPPET,
    BSDF_INPUT_ALIASES,
    bsdf_input_candidates,
    parse_probe_output,
    probe_blender,
    version_support,
)


@pytest.mark.parametrize("version,status,supported", [
    ((3, 5, 1), "too_old", False),
    ((3, 6, 0), "supported", True),
    ((4, 2, 3), "supported", True),
    ((4, 5, 0), "supported", True),
    ((5, 0, 0), "supported", True),
    ((6, 0, 0), "untested_newer", True),
    ((4, 2), "supported", True),
])
def test_version_support(version, status, supported):
    res = version_support(version)
    assert res["status"] == status and res["supported"] is supported


def test_bsdf_aliases_prefer_new_names():
    assert bsdf_input_candidates("Specular IOR Level") == ("Specular IOR Level", "Specular")
    assert bsdf_input_candidates("Emission Color")[-1] == "Emission"
    assert bsdf_input_candidates("Unknown Socket") == ("Unknown Socket",)
    for canonical, names in BSDF_INPUT_ALIASES.items():
        assert names[0] == canonical


class _FakeInputs(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _FakeNode:
    def __init__(self, names):
        self.inputs = _FakeInputs({n: f"socket:{n}" for n in names})


def _snippet_namespace():
    # Run the Blender-side snippet with a stub bpy module.
    import sys
    import types
    stub = types.ModuleType("bpy")
    sys.modules["bpy"] = stub
    try:
        ns = {}
        exec(BLENDER_COMPAT_SNIPPET, ns)
        return ns
    finally:
        del sys.modules["bpy"]


def test_snippet_bsdf_lookup_old_and_new_blender():
    ns = _snippet_namespace()
    lookup = ns["_hc_bsdf_input"]
    blender_3 = _FakeNode(["Base Color", "Specular", "Subsurface", "Emission", "Clearcoat"])
    blender_4 = _FakeNode(["Base Color", "Specular IOR Level", "Subsurface Weight", "Emission Color", "Coat Weight"])
    for node, suffix in ((blender_3, ["Specular", "Subsurface", "Emission", "Clearcoat"]),
                         (blender_4, ["Specular IOR Level", "Subsurface Weight", "Emission Color", "Coat Weight"])):
        got = [lookup(node, n) for n in ("Specular IOR Level", "Subsurface Weight", "Emission Color", "Coat Weight")]
        assert got == [f"socket:{s}" for s in suffix]
    assert lookup(blender_4, "Sheen Weight") is None


def test_parse_probe_output():
    out = 'noise\n__HARNESS_PROBE__{"version": [4, 2, 1]}__HARNESS_PROBE_END__\n'
    assert parse_probe_output(out) == {"version": [4, 2, 1]}
    assert parse_probe_output("nothing") is None


def test_probe_reports_unreachable(unused_port):
    res = probe_blender(host="127.0.0.1", port=unused_port, timeout=1)
    assert res["status"] == "error" and res["error_type"] == "connection"


def test_probe_via_fake_server(fake_blender):
    stdout = ('__HARNESS_PROBE__{"version": [4, 2, 0], "version_string": "4.2.0", "engines": ["CYCLES"],'
              ' "eevee_engine": "BLENDER_EEVEE_NEXT", "geometry_types": ["MESH"], "view_transforms": ["Standard"],'
              ' "current_engine": "CYCLES", "background": false}__HARNESS_PROBE_END__')
    srv = fake_blender("ndjson", response={"status": "success", "result": {"executed": True, "result": stdout}})
    info = probe_blender(host="127.0.0.1", port=srv.port, timeout=5)
    assert info["status"] == "success"
    assert info["support"]["status"] == "supported"
    assert info["eevee_engine"] == "BLENDER_EEVEE_NEXT"
