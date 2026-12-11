"""
Nano Banana texture backend and manual fallback (Stage 2B')
===========================================================

A repeating surface (leatherette, wood, knurling, fabric...) needs a clean,
seamless tile. The photo usually has a small, lit, perspective-distorted patch
of it. Three sources, in this order:

1. ``outputs/texture_requests/<component>/result.png`` dropped in by the user
   (any of .png/.jpg/.jpeg/.webp). Always wins.
2. The Gemini image model ("Nano Banana", ``gemini-2.5-flash-image`` by
   default, override with ``NANO_BANANA_MODEL``) given the RGBA cut-out and a
   structured prompt. Needs ``GEMINI_API_KEY``; the key goes in a header.
3. The in-house tile built from the photo (``surfaces.build_tile``).

Whenever no AI result was used, a request folder is written so the user can
make the texture with any image tool and re-run the materials step:
``prompt.md`` (paste into Gemini / any generator), ``input.png`` (the crop to
attach) and ``expected_output.txt`` (what to save, where).

Every external image is checked before use (``check_external_tile``): size,
mean colour against the measured albedo, and seams. A tile that isn't
seamless is made seamless; one whose colour is far off is rejected.
"""

import hashlib
import json
import os
from typing import Any, Dict, Optional

import cv2
import numpy as np

from harness.utils.color_math import compute_ciede2000, rgb_array_to_lab, srgb_to_linear_array
from harness.utils import gemini_client
from harness.materials import surfaces as S

RESULT_NAMES = ("result.png", "result.jpg", "result.jpeg", "result.webp")


def _clean(text: Any, limit: int = 80) -> str:
    """Short single-line text for prompts (analysis strings are data, keep them tame)."""
    s = " ".join(str(text or "").replace("`", "'").split())
    return s[:limit]


def tile_prompt(component: Dict[str, Any], albedo_hex: str, roughness: float, size: int = 1024) -> str:
    name = _clean(component.get("display_name") or component.get("component_id"), 60)
    material = _clean(component.get("category") or "", 40)
    words = ", ".join(_clean(w, 24) for w in (component.get("pbr_material_keywords") or [])[:6])
    finish = "glossy" if roughness < 0.25 else ("satin" if roughness < 0.55 else "matte")
    return (
        f"Create a seamless, tileable texture of the surface material of the {name}"
        f"{f' ({material})' if material else ''}"
        f"{f', described as: {words}' if words else ''}.\n"
        f"Use the attached cut-out photo only as a reference for the material's pattern, grain and scale.\n"
        f"Requirements:\n"
        f"- Square, {size}x{size} pixels, edges wrap seamlessly left-right and top-bottom.\n"
        f"- Orthographic, viewed straight on, completely flat: no perspective, no curvature.\n"
        f"- Albedo only: no lighting, no shadows, no highlights, no reflections, no vignetting.\n"
        f"- Average colour close to {albedo_hex} ({finish} finish).\n"
        f"- Only the material: no labels, logos, text, edges, screws, background or object outline.\n"
    )


def write_request(request_dir: str, component: Dict[str, Any], prompt: str,
                  input_rgba_u8: Optional[np.ndarray], albedo_hex: str) -> Dict[str, str]:
    """Write prompt.md, input.png and expected_output.txt; returns their paths."""
    os.makedirs(request_dir, exist_ok=True)
    paths = {"prompt": os.path.join(request_dir, "prompt.md"),
             "expected": os.path.join(request_dir, "expected_output.txt")}
    with open(paths["prompt"], "w", encoding="utf-8") as f:
        f.write(f"# Texture request: {_clean(component.get('component_id'), 60)}\n\n")
        f.write("Paste the prompt below into an image generator (Gemini / Nano Banana or any other) "
                "and attach `input.png`.\n\n```text\n" + prompt + "```\n")
    if input_rgba_u8 is not None and input_rgba_u8.size:
        paths["input"] = os.path.join(request_dir, "input.png")
        cv2.imwrite(paths["input"], cv2.cvtColor(input_rgba_u8, cv2.COLOR_RGBA2BGRA))
    with open(paths["expected"], "w", encoding="utf-8") as f:
        f.write(
            "Save the generated image in this folder as result.png (or .jpg/.webp).\n"
            "It should be a square, seamless, flat, unlit texture of the material only.\n"
            f"Target average colour: {albedo_hex}. The harness corrects small colour and seam errors.\n"
            "Then run:  python -m harness run <project> --stage materials\n"
        )
    return paths


def find_result(request_dir: str) -> Optional[str]:
    for name in RESULT_NAMES:
        p = os.path.join(request_dir, name)
        if os.path.isfile(p):
            return p
    return None


def check_external_tile(img_rgb_u8: np.ndarray, target_srgb, min_size: int = 128,
                        max_raw_delta_e: float = 15.0) -> Dict[str, Any]:
    """
    Gate for AI / user tiles. ``max_raw_delta_e`` only rejects clearly wrong
    content: the albedo is normalised to the measured colour afterwards, so
    the final mean matches it within ΔE ~ 1 anyway.
    """
    reasons = []
    h, w = img_rgb_u8.shape[:2]
    if min(h, w) < min_size:
        reasons.append(f"too small ({w}x{h} < {min_size})")
    mean_srgb = (img_rgb_u8.reshape(-1, 3).astype(np.float64) / 255.0).mean(axis=0)
    de = compute_ciede2000(rgb_array_to_lab(mean_srgb[None])[0], rgb_array_to_lab(np.asarray(target_srgb)[None])[0])
    if de > max_raw_delta_e:
        reasons.append(f"mean colour ΔE00 {de:.1f} > {max_raw_delta_e}")
    seam = S.seam_delta_e(img_rgb_u8.astype(np.float32) / 255.0)
    return {"ok": not reasons, "reasons": reasons, "raw_delta_e": round(float(de), 2),
            "seam": seam, "tileable": seam["wrap"] <= max(2.0, 1.25 * seam["interior"])}


def tile_from_external(img_rgb_u8: np.ndarray, target_lin, roughness: float, max_side: int = 1024) -> Dict[str, Any]:
    """Square-crop, resize, make seamless if needed, normalise albedo, derive maps."""
    h, w = img_rgb_u8.shape[:2]
    s = min(h, w)
    img = img_rgb_u8[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    if s > max_side:
        img = cv2.resize(img, (max_side, max_side), interpolation=cv2.INTER_AREA)
    lin = srgb_to_linear_array(img.astype(np.float64) / 255.0).astype(np.float32)
    made_seamless = False
    if not S.is_tileable(img.astype(np.float32) / 255.0):
        lin = S.make_tileable(lin)
        made_seamless = True
    lin = S.flatten_tile(lin)   # generators often bake in a light gradient
    lin = S.normalize_albedo(lin, np.asarray(target_lin))
    height = S.height_from_albedo(lin)
    return {"albedo_linear": lin, "normal": S.normal_from_height(height),
            "roughness": S.roughness_from_height(height, roughness), "made_seamless": made_seamless}


def generate_tile(prompt: str, input_png: str, out_path: str, _generate=None) -> Dict[str, Any]:
    """
    Call Nano Banana; saves the raw answer to ``out_path``. Raises GeminiError
    on failure. The answer is cached next to ``out_path`` (keyed on the prompt
    and the input image), so re-running the stage doesn't pay for it again.
    """
    with open(input_png, "rb") as f:
        key = hashlib.sha256(prompt.encode("utf-8") + f.read()).hexdigest()
    meta_path = os.path.splitext(out_path)[0] + ".json"
    if os.path.isfile(out_path) and os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("key") == key and cv2.imread(out_path, cv2.IMREAD_COLOR) is not None:
                return {"path": out_path, "meta": dict(cached.get("meta", {}), cached=True)}
        except (OSError, ValueError):
            pass
    gen = _generate or gemini_client.generate_image
    data, meta = gen(prompt, [input_png])
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise gemini_client.GeminiError("Nano Banana returned bytes that are not an image")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, arr)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"key": key, "meta": meta}, f, indent=2)
    return {"path": out_path, "meta": meta}
