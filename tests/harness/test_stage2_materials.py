"""Stage 2: photometry, alpha-derived textures, Nano Banana / manual fallback, library, manifest."""

import json
import os
import urllib.request

import cv2
import numpy as np
import pytest

from harness.materials import nano_banana as NB
from harness.materials import surfaces as S
from harness.materials.photometry import (
    estimate_metallic, measure_component, specular_mask, white_balance,
)
from harness.utils.color_math import (
    delta_e_srgb, linear_to_srgb_array, rgb_array_to_lab, srgb_to_linear_array,
)
from tests.harness.synthetic import product_scene


def _scene(**kw):
    img, alpha, parts, boxes, regions = product_scene(**kw)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), alpha, parts, boxes, regions


def _body(parts):
    return parts["body"] & ~parts["grip"] & ~parts["lens"] & ~parts["prism"]


def _noise_tile(n=96, seed=0, amp=0.25):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 2.0)
    g /= g.std()
    ramp = np.linspace(0.0, 0.15, n, dtype=np.float32)[None, :]   # makes the raw seam obvious
    base = np.array([0.20, 0.12, 0.08], dtype=np.float32)
    return np.clip(base * (1 + amp * g[..., None]) + ramp[..., None] * 0.3, 0, 1)


# ─────────────────────────────────────────────────────────── colour space

def test_srgb_linear_round_trip():
    x = np.linspace(0, 1, 1001)
    assert np.allclose(linear_to_srgb_array(srgb_to_linear_array(x)), x, atol=1e-9)
    assert srgb_to_linear_array(np.array([0.5]))[0] == pytest.approx(0.2140, abs=1e-4)


# ─────────────────────────────────────────────────────────── 2A photometry

def test_white_balance_removes_cast_and_keeps_exposure():
    rgb, alpha, parts, *_ = _scene()
    rgb_c, *_ = _scene(cast=(1.2, 1.0, 0.75))
    wb = white_balance(rgb_c, alpha)
    assert wb["method"] == "backdrop"
    bg = wb["linear"][alpha < 0.05]
    med = np.median(bg, axis=0)
    assert med.max() / med.min() < 1.02                      # neutral backdrop
    body = _body(parts)
    ref = white_balance(rgb, alpha)
    a_ref = measure_component(ref["srgb"], ref["linear"], body)["albedo"]["albedo_srgb"]
    a_cast = measure_component(wb["srgb"], wb["linear"], body)["albedo"]["albedo_srgb"]
    assert delta_e_srgb(a_ref, a_cast) < 2.0
    lum = lambda im: float(np.median(im[alpha < 0.05] @ np.array([0.2126, 0.7152, 0.0722])))
    assert lum(wb["linear"]) == pytest.approx(lum(srgb_to_linear_array(rgb_c / 255.0)), rel=0.03)


def test_white_balance_grey_card_sets_exposure():
    rgb, alpha, *_ = _scene()
    wb = white_balance(rgb, alpha, grey_card=[400, 20, 40, 30], grey_card_reflectance=0.18)
    assert wb["method"] == "grey_card"
    patch = wb["linear"][20:50, 400:440].reshape(-1, 3)
    assert np.median(patch @ np.array([0.2126, 0.7152, 0.0722])) == pytest.approx(0.18, rel=0.02)


def test_white_balance_skips_coloured_backdrop():
    rgb, alpha, *_ = _scene()
    rgb = rgb.copy()
    rgb[alpha < 0.05] = (40, 160, 60)          # green screen
    wb = white_balance(rgb, alpha)
    assert wb["method"] == "none" and wb["gains"] == [1.0, 1.0, 1.0]
    assert any("coloured" in n for n in wb["notes"])


def test_specular_mask_works_on_dark_parts_and_stays_inside_mask():
    rgb, alpha, parts, *_ = _scene(highlight=1.0)
    srgb = rgb / 255.0
    body = _body(parts)
    spec = specular_mask(srgb, body)
    assert spec.any() and not (spec & ~body).any()
    x, y = 318, 200
    assert spec[y - 2:y + 3, x - 2:x + 3].any()
    rgb0, *_ = _scene()
    assert not specular_mask(rgb0 / 255.0, body).any()


def test_roughness_grows_with_highlight_size_and_albedo_ignores_it():
    values, albedos = [], []
    for width in (0.3, 1.0, 2.0):
        rgb, alpha, parts, *_ = _scene(highlight=width, logo=True)
        wb = white_balance(rgb, alpha)
        meas, _ = S.measure_and_split(wb["srgb"], wb["linear"], _body(parts), object_mask=alpha > 0.5)
        assert meas["roughness"]["method"] == "highlight"
        values.append(meas["roughness"]["roughness"])
        albedos.append(meas["albedo"]["albedo_srgb"])
    assert values[0] < values[1] < values[2]
    assert max(delta_e_srgb(albedos[0], a) for a in albedos) < 1.0


def test_roughness_without_highlight_uses_prior_with_low_confidence():
    rgb, alpha, parts, *_ = _scene()
    srgb = rgb / 255.0
    m = measure_component(srgb, srgb_to_linear_array(srgb), _body(parts), words=["rubber grip"])
    assert m["roughness"]["method"] == "prior"
    assert m["roughness"]["roughness"] == pytest.approx(0.8)
    assert m["roughness"]["confidence"] <= 0.2


def test_metallic_from_category_words():
    srgb = np.full((20, 20, 3), 0.3)
    mask = np.ones((20, 20), bool)
    spec = np.zeros_like(mask)
    assert estimate_metallic(srgb, mask, spec, {"anodized", "aluminum"})["metallic"] == 1.0
    assert estimate_metallic(srgb, mask, spec, {"painted", "metal"})["metallic"] == 0.0   # paint is the surface
    assert estimate_metallic(srgb, mask, spec, {"rubber"})["metallic"] == 0.0


# ─────────────────────────────────────────────────────────── 2B surfaces

def test_logo_becomes_solid_ink_decal_and_grip_a_tile():
    rgb, alpha, parts, _, regions = _scene(logo=True, grip_texture=True, highlight=1.0)
    wb = white_balance(rgb, alpha)
    body = _body(parts)
    meas, split = S.measure_and_split(wb["srgb"], wb["linear"], body, object_mask=alpha > 0.5)
    assert len(split["decal_groups"]) == 1
    g = split["decal_groups"][0]
    logo = regions["logo"]
    assert (g & logo).sum() / (g | logo).sum() > 0.85
    assert S.classify_base(split["texture_strength"]) == "flat"
    d = S.extract_decal(wb["srgb"], g, body, base_mask=split["base_mask"])
    assert d["mode"] == "solid_ink"
    rgba = d["rgba"]
    assert np.allclose(rgba[..., :3].reshape(-1, 3).mean(axis=0), np.array([232, 235, 235]) / 255.0, atol=0.05)
    assert rgba[..., 3].max() > 0.95 and rgba[0, 0, 3] == 0.0

    _, gsplit = S.measure_and_split(wb["srgb"], wb["linear"], parts["grip"], object_mask=alpha > 0.5)
    assert S.classify_base(gsplit["texture_strength"]) == "tile"
    assert not gsplit["decal_groups"]


def test_plain_parts_have_no_decals():
    rgb, alpha, parts, *_ = _scene(highlight=2.0)
    wb = white_balance(rgb, alpha)
    for name in ("prism", "grip"):
        _, split = S.measure_and_split(wb["srgb"], wb["linear"], parts[name], object_mask=alpha > 0.5)
        assert not split["decal_groups"], name
    _, split = S.measure_and_split(wb["srgb"], wb["linear"], _body(parts), object_mask=alpha > 0.5)
    assert not split["decal_groups"]                 # the broad highlight is not print


def test_make_tileable_removes_the_seam():
    tile = _noise_tile()
    raw = S.seam_delta_e(linear_to_srgb_array(tile))
    assert raw["wrap"] > 2 * raw["interior"]
    out = S.make_tileable(tile)
    seam = S.seam_delta_e(linear_to_srgb_array(out))
    assert seam["wrap"] <= max(2.0, 1.25 * seam["interior"])
    assert S.is_tileable(linear_to_srgb_array(out))


def test_albedo_normalisation_hits_target_mean():
    tile = _noise_tile()
    target = np.array([0.05, 0.30, 0.10])
    out = S.normalize_albedo(tile, target)
    mean_srgb = linear_to_srgb_array(out.reshape(-1, 3).mean(axis=0))
    assert delta_e_srgb(mean_srgb, linear_to_srgb_array(target)) <= 1.0


def test_normal_map_uses_opengl_convention():
    n = 32
    ramp_x = np.tile(np.linspace(-1, 1, n, dtype=np.float32), (n, 1))       # rises to the right
    nm = S.normal_from_height(np.sin(np.pi * ramp_x) * 0 + ramp_x * 0.5)
    centre = nm[n // 2, n // 2] * 2 - 1
    assert centre[0] < -0.05 and abs(centre[1]) < 1e-3 and centre[2] > 0.5   # tilts left
    ramp_rows = ramp_x.T                                                      # rises downward
    centre = S.normal_from_height(ramp_rows * 0.5)[n // 2, n // 2] * 2 - 1
    assert centre[1] > 0.05                                                   # faces up (+Y green)


def test_roughness_map_mean_equals_estimate():
    h = S.height_from_albedo(_noise_tile())
    r = S.roughness_from_height(h, 0.42)
    assert r.mean() == pytest.approx(0.42, abs=0.005) and r.std() > 0.005


def test_build_tile_from_photo_patch():
    rgb, alpha, parts, *_ = _scene(grip_texture=True)
    wb = white_balance(rgb, alpha)
    grip = parts["grip"]
    target = np.array([0.02, 0.02, 0.025])
    tile = S.build_tile(wb["linear"], wb["srgb"], grip, target, 0.7)
    assert tile is not None and tile["source_square_xywh"][2] >= 24
    x, y, s, _ = tile["source_square_xywh"]
    assert grip[y:y + s, x:x + s].all()
    assert S.is_tileable(linear_to_srgb_array(tile["albedo_linear"]))
    mean = tile["albedo_linear"].reshape(-1, 3).mean(axis=0)
    assert delta_e_srgb(linear_to_srgb_array(mean), linear_to_srgb_array(target)) <= 1.0
    assert S.build_tile(wb["linear"], wb["srgb"], np.zeros_like(grip), target, 0.7) is None


def test_cylindrical_unwrap_evens_out_stripes():
    R, xc, H = 60.0, 80.0, 10
    img = np.zeros((H, 160, 3), np.float32)
    angles = np.linspace(-1.2, 1.2, 9)        # equal arc spacing on the cylinder
    for a in angles:
        x = xc + R * np.sin(a)
        img[:, int(round(x))] = 1.0
    out = S.unwrap_cylinder(img, xc - R, xc + R)
    prof = out[H // 2, :, 0]
    peaks = [i for i in range(1, len(prof) - 1) if prof[i] > 0.3 and prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]]
    gaps = np.diff(peaks)
    assert len(peaks) == 9
    assert gaps.std() / gaps.mean() < 0.12


# ─────────────────────────────────────────────────────────── 2B' Nano Banana and manual fallback

def test_external_tile_gate_and_normalisation():
    img = (linear_to_srgb_array(_noise_tile(256)) * 255).astype(np.uint8)
    target_srgb = linear_to_srgb_array(np.array([0.2, 0.12, 0.08]))
    ok = NB.check_external_tile(img, target_srgb)
    assert ok["ok"] and not ok["tileable"]
    bad = NB.check_external_tile(np.full((256, 256, 3), (20, 200, 40), np.uint8), target_srgb)
    assert not bad["ok"] and "colour" in bad["reasons"][0]
    small = NB.check_external_tile(img[:64, :64], target_srgb)
    assert any("too small" in r for r in small["reasons"])
    tile = NB.tile_from_external(img, [0.2, 0.12, 0.08], 0.6)
    assert tile["made_seamless"] and S.is_tileable(linear_to_srgb_array(tile["albedo_linear"]))


def test_prompt_is_plain_text_without_code_fences():
    p = NB.tile_prompt({"component_id": "grip", "display_name": "Grip ```rm -rf```", "category": "rubber",
                        "pbr_material_keywords": ["pebbled", "leatherette"]}, "#2e2d2f", 0.8)
    assert "```" not in p and "seamless" in p and "#2e2d2f" in p and "matte" in p


def _png_bytes(img_rgb):
    return cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))[1].tobytes()


def test_generate_tile_caches_answer(tmp_path):
    inp = tmp_path / "input.png"
    cv2.imwrite(str(inp), np.zeros((8, 8, 3), np.uint8))
    calls = []

    def fake(prompt, paths):
        calls.append(prompt)
        return _png_bytes(np.full((300, 300, 3), 60, np.uint8)), {"model": "fake"}

    out = tmp_path / "nb.png"
    NB.generate_tile("p1", str(inp), str(out), _generate=fake)
    r2 = NB.generate_tile("p1", str(inp), str(out), _generate=fake)
    assert len(calls) == 1 and r2["meta"]["cached"]
    NB.generate_tile("p2", str(inp), str(out), _generate=fake)
    assert len(calls) == 2


def test_gemini_generate_image_parses_inline_data_and_keeps_key_out_of_url():
    import base64
    from harness.utils import gemini_client

    seen = {}

    class Resp:
        def __init__(self, data):
            self.data = data

        def read(self):
            return self.data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["key"] = req.get_header("X-goog-api-key")
        seen["body"] = json.loads(req.data)
        payload = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "here"}, {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(b"PNGDATA").decode()}}]}}]}
        return Resp(json.dumps(payload).encode())

    data, meta = gemini_client.generate_image("make a tile", key="secret", _urlopen=fake_urlopen)
    assert data == b"PNGDATA" and meta["mime_type"] == "image/png"
    assert "secret" not in seen["url"] and seen["key"] == "secret"
    assert seen["url"].endswith("gemini-2.5-flash-image:generateContent")
    assert seen["body"]["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]


# ─────────────────────────────────────────────────────────── 2C library

def test_library_keyword_gates():
    from harness.materials.pbr_engine import PolyHavenClient as P
    kw = ["dark", "pebbled", "leather"]
    assert P.keyword_score("leather_red_02", {"categories": ["leather"], "tags": ["pebbled"]}, kw) > 15
    assert P.keyword_score("rusty_metal_04", {"categories": ["metal"], "tags": ["rust"]}, ["satin", "metal"]) == 0
    assert P.keyword_score("dark_brick_wall", {"categories": ["brick"], "tags": ["dark"]}, ["dark", "metal"]) == 0
    assert P.keyword_score("metal_plate", {"categories": ["metal"], "tags": []}, ["metal"]) == 0   # one word
    assert P.keyword_score("smooth_dark_thing", {"categories": [], "tags": ["smooth"]}, ["smooth", "dark"]) == 0


def test_atomic_write_flip_green_and_arm_split(tmp_path):
    from harness.materials.pbr_engine import atomic_write, flip_green, split_arm, _is_image
    bad = tmp_path / "x.png"
    assert not atomic_write(str(bad), b"not an image", _is_image)
    assert not bad.exists() and not list(tmp_path.glob("*.part"))
    nrm = np.zeros((4, 4, 3), np.uint8)
    nrm[..., 1] = 200   # BGR: G
    cv2.imwrite(str(tmp_path / "n.png"), nrm)
    flip_green(str(tmp_path / "n.png"), str(tmp_path / "n_gl.png"))
    assert cv2.imread(str(tmp_path / "n_gl.png"))[0, 0, 1] == 55
    arm = np.zeros((4, 4, 3), np.uint8)
    arm[..., 2], arm[..., 1], arm[..., 0] = 10, 20, 30   # BGR: R=AO, G=rough, B=metal
    cv2.imwrite(str(tmp_path / "arm.png"), arm)
    maps = split_arm(str(tmp_path / "arm.png"), str(tmp_path))
    assert [cv2.imread(maps[k], 0)[0, 0] for k in ("ao", "roughness", "metallic")] == [10, 20, 30]


class _FakeLibrary:
    def __init__(self, normal_path):
        self.normal_path = normal_path
        self.calls = 0

    def resolve_detail_maps(self, keywords, category, target_srgb, dest_dir, resolution="1k"):
        self.calls += 1
        return {"asset_id": "leather_test", "keyword_score": 20, "delta_e": 3.0,
                "maps": {"normal": self.normal_path}, "license": "CC0"}


# ─────────────────────────────────────────────────────────── stage

def _analysis(boxes):
    comp = lambda cid, cat, kw, hx: {"component_id": cid, "display_name": cid.title(), "category": cat,
                                     "box_2d": boxes[cid], "pbr_material_keywords": kw, "color_hex": hx}
    return {"object_summary": "synthetic camera", "object_type": "camera", "typography_and_labels": [],
            "components": [comp("body", "plastic", ["matte", "plastic"], "#302c2e"),
                           comp("prism", "plastic", ["painted", "plastic"], "#838380"),
                           comp("grip", "rubber", ["pebbled", "leatherette", "rubber"], "#201e1e"),
                           comp("lens", "glass element", ["optical", "glass"], "#181616")]}


def _materials_project(make_project, extra="", **scene):
    """A project whose vision analysis has the scene's true part boxes."""
    from harness.config import DEFAULT_CONFIG
    from harness.pipeline.stage_analyze import run_analysis
    from harness.project_loader import load_project

    root = make_project("mat", manifest_extra=extra)
    img, _, _, boxes, _ = product_scene(**scene)
    cv2.imwrite(os.path.join(root, "projects", "mat", "reference", "reference.png"), img)
    project = load_project("mat", harness_root=root)
    os.makedirs(project.specs_dir, exist_ok=True)
    with open(os.path.join(project.specs_dir, "gemini_vision_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(_analysis(boxes), f)
    master = run_analysis(project, DEFAULT_CONFIG)
    return project, master


def test_stage_writes_manifest_v2_textures_and_requests(make_project):
    project, master = _materials_project(make_project, logo=True, grip_texture=True)
    specs = project.specs_dir
    with open(os.path.join(specs, "material_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    assert man["schema_version"] == 2 and master["materials"]["schema_version"] == 2
    assert man["photometry"]["method"] == "backdrop"
    assert os.path.isfile(os.path.join(specs, "apply_materials.py"))
    assert os.path.isfile(os.path.join(specs, "material_layers_overlay.png"))
    comps = man["components"]
    assert set(comps) == {"body", "prism", "grip", "lens"}
    assert comps["grip"]["base"]["kind"] == "tile" and comps["grip"]["base"]["source"] == "alpha_tile"
    assert comps["body"]["base"]["kind"] == "flat" and len(comps["body"]["decals"]) == 1
    assert comps["body"]["decals"][0]["mode"] == "solid_ink"
    assert comps["lens"].get("glass_like") and not comps["lens"]["decals"]
    assert delta_e_srgb(comps["prism"]["albedo_srgb"], np.array([131, 128, 128]) / 255.0) < 3.0
    for cid, c in comps.items():
        assert c["source"] in {"alpha_tile", "decal", "flat", "library", "nano_banana", "user_texture"}
        lin = np.array(c["albedo_linear"])
        assert np.allclose(srgb_to_linear_array(np.array(c["albedo_srgb"])), lin, atol=2e-3)
        for rel in list(c["base"].get("maps", {}).values()) + [d["image"] for d in c["decals"]]:
            assert os.path.isfile(os.path.join(specs, rel)), rel
        if c["base"]["kind"] == "tile" and c["base"]["source"] == "alpha_tile":
            assert c["texture_request"], cid
            req = os.path.join(project.outputs_dir, c["texture_request"])
            for f in ("prompt.md", "input.png", "expected_output.txt"):
                assert os.path.isfile(os.path.join(req, f))
    # the colour doc's socket value is linear now
    with open(os.path.join(specs, "color_texture_design_doc.json"), encoding="utf-8") as f:
        color = json.load(f)
    for m in color["component_materials"].values():
        rgba = m["principled_bsdf"]["base_color_rgba"]
        assert rgba[:3] == pytest.approx(m["dominant_color"]["srgb_linear"], abs=1e-3)


def test_user_result_is_picked_up_on_rerun(make_project):
    from harness.pipeline.stage_materials import run_materials

    project, _ = _materials_project(make_project, grip_texture=True)
    with open(os.path.join(project.specs_dir, "material_manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    req = man["components"]["grip"]
    assert req["texture_request"] == "texture_requests/grip"
    req_dir = os.path.join(project.outputs_dir, req["texture_request"])
    target = np.array(req["albedo_srgb"])
    tile = np.clip(target[None, None] + np.random.default_rng(0).normal(0, 0.03, (256, 256, 3)), 0, 1)
    cv2.imwrite(os.path.join(req_dir, "result.png"), cv2.cvtColor((tile * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    man2 = run_materials(project)
    c2 = man2["components"]["grip"]
    assert c2["base"]["source"] == "user_texture" and c2["texture_request"] is None
    assert c2["base"]["external_check"]["ok"]


def test_nano_banana_used_when_key_present(make_project, monkeypatch):
    from harness.materials.builder import build_materials

    project, _ = _materials_project(make_project, extra="materials:\n  library: false\n", grip_texture=True)
    with open(os.path.join(project.specs_dir, "material_manifest.json"), encoding="utf-8") as f:
        before = json.load(f)
    tiled = [cid for cid, c in before["components"].items() if c["base"]["kind"] == "tile"]
    assert tiled == ["grip"]
    target = np.array(before["components"][tiled[0]]["albedo_srgb"])
    calls = []

    def fake(prompt, paths):
        calls.append(paths)
        t = np.clip(target[None, None] + np.random.default_rng(1).normal(0, 0.03, (512, 512, 3)), 0, 1)
        return _png_bytes((t * 255).astype(np.uint8)), {"model": "fake-image"}

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    man = build_materials(project, _generate_image=fake)
    c = man["components"][tiled[0]]
    assert calls and c["base"]["source"] == "nano_banana" and c["texture_request"] is None
    build_materials(project, _generate_image=fake)
    assert len(calls) == len(tiled)                  # cached on the second run


def test_library_detail_maps_when_no_tile_fits(make_project, tmp_path, monkeypatch):
    from harness.materials import builder

    project, _ = _materials_project(make_project, grip_texture=True)
    normal = tmp_path / "lib_normal.png"
    cv2.imwrite(str(normal), np.full((16, 16, 3), (255, 128, 128), np.uint8))
    lib = _FakeLibrary(str(normal))
    monkeypatch.setattr(builder.S, "build_tile", lambda *a, **k: None)   # no clean patch anywhere
    man = builder.build_materials(project, settings={"texture_backend": "manual"}, library_engine=lib)
    grip = man["components"]["grip"]
    assert lib.calls == 1 and grip["source"] == "library" and grip["base"]["kind"] == "flat"
    assert grip["pending_user_texture"] and grip["texture_request"]
    assert os.path.isfile(os.path.join(project.specs_dir, grip["detail"]["maps"]["normal"]))


# ─────────────────────────────────────────────────────────── 2D node builder

def test_material_script_compiles_and_reads_values_from_json():
    from harness.materials.material_node_builder import build_material_script
    code = build_material_script("/tmp/some/material_manifest.json")
    compile(code, "<materials>", "exec")
    assert "apply_material_manifest(\"/tmp/some/material_manifest.json\")" in code
    assert "HARNESS_MATERIAL_MANIFEST" in build_material_script(None)
    for needle in ("_hc_bsdf_input", "ShaderNodeMix", "\"BOX\"", "ShaderNodeBump", "\"CLIP\"", "Non-Color"):
        assert needle in code


def _run_applier(monkeypatch, manifest_path, objects):
    import sys
    from harness.materials.material_node_builder import build_material_script
    from tests.harness import fake_bpy

    bpy = fake_bpy.make_module(objects)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    ns = {}
    exec(build_material_script(None, apply=False), ns)
    return bpy, ns["apply_material_manifest"](manifest_path)


def _incoming(sock):
    return sock.links[0].from_node if sock.links else None


def test_material_builder_wiring_with_fake_bpy(make_project, monkeypatch):
    from tests.harness.fake_bpy import MeshObject

    project, _ = _materials_project(make_project, logo=True, grip_texture=True)
    manifest = os.path.join(project.specs_dir, "material_manifest.json")
    with open(manifest, encoding="utf-8") as f:
        man = json.load(f)
    decal_uv = man["components"]["body"]["decals"][0]["uv_map"]
    objs = [MeshObject("Body", uv_maps=["UVMap", decal_uv], dims=(2.0, 1.0, 1.3)),
            MeshObject("Grip.001", uv_maps=["UVMap"]),
            MeshObject("thing", props={"component_id": "prism"}),        # no UVs -> box projection
            MeshObject("Lens_Glass", uv_maps=["UVMap"], props={"component_id": "lens"}),
            MeshObject("Backdrop")]
    bpy, summary = _run_applier(monkeypatch, manifest, objs)

    assert summary["assigned"] == {"Body": "BodyMaterial", "Grip.001": "GripMaterial",
                                   "thing": "PrismMaterial_box", "Lens_Glass": "LensMaterial"}
    assert summary["unmatched_objects"] == ["Backdrop"]
    mats = {m.name: m for m in bpy.data.materials}

    def bsdf(m):
        return next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")

    # Body: flat base + one decal layer through a Mix node on the decal's UV map.
    b = bsdf(mats["BodyMaterial"])
    mix = _incoming(b.inputs["Base Color"])
    assert mix.bl_idname == "ShaderNodeMix" and mix.data_type == "RGBA"
    uvn = [n for n in mats["BodyMaterial"].node_tree.nodes if n.bl_idname == "ShaderNodeUVMap"]
    assert [n.uv_map for n in uvn] == [decal_uv]
    tex = [n for n in mats["BodyMaterial"].node_tree.nodes if n.bl_idname == "ShaderNodeTexImage"]
    assert tex[0].extension == "CLIP" and tex[0].image.colorspace_settings.name == "sRGB"
    lin = man["components"]["body"]["albedo_linear"]
    assert b.inputs["Base Color"].default_value[:3] == pytest.approx(tuple(lin))

    # Grip: tile albedo (sRGB) / roughness (Non-Color) / tangent normal map.
    g = bsdf(mats["GripMaterial"])
    assert _incoming(g.inputs["Base Color"]).image.colorspace_settings.name == "sRGB"
    assert _incoming(g.inputs["Roughness"]).image.colorspace_settings.name == "Non-Color"
    assert _incoming(g.inputs["Normal"]).bl_idname == "ShaderNodeNormalMap"

    # Prism without UVs: no textures needed (flat), but coordinates are object-space.
    p = mats["PrismMaterial_box"]
    coord = next(n for n in p.node_tree.nodes if n.bl_idname == "ShaderNodeMapping")
    assert _incoming(coord.inputs["Vector"]).bl_idname == "ShaderNodeTexCoord"
    assert coord.inputs["Vector"].links[0].from_socket.name == "Object"

    # Glass part: flat, no layers.
    assert summary["materials"]["LensMaterial"]["layers"] == []


def test_material_builder_box_projection_and_bump_without_uvs(make_project, monkeypatch):
    from tests.harness.fake_bpy import MeshObject

    project, _ = _materials_project(make_project, grip_texture=True, logo=True)
    manifest = os.path.join(project.specs_dir, "material_manifest.json")
    bpy, summary = _run_applier(monkeypatch, manifest, [MeshObject("grip"), MeshObject("body", uv_maps=["UVMap"])])
    m = bpy.data.materials.get("GripMaterial_box")
    tex = [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage"]
    assert tex and all(t.projection == "BOX" for t in tex)
    b = next(n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    assert _incoming(b.inputs["Normal"]).bl_idname == "ShaderNodeBump"
    assert "bump_from_height" in summary["materials"]["GripMaterial_box"]["layers"]
    # decal UV map missing -> reported, not silently dropped
    skipped = summary["materials"]["BodyMaterial"]["skipped"]
    assert skipped and "no UV map" in skipped[0]["reason"]
