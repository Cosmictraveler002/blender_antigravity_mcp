"""
Minimal Gemini REST client shared by the analyzers and comparators.

- The API key goes in the ``x-goog-api-key`` header, never the URL (URLs end
  up in logs and exception messages).
- Structured output: the JSON schema is sent as ``responseSchema`` with
  ``responseMimeType: application/json`` instead of being pasted into the
  prompt.
- Retries 429 / 5xx / network errors twice with backoff; anything else
  raises ``GeminiError``.

Environment: ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``); ``GEMINI_MODEL``
overrides the default model; ``GEMINI_TIMEOUT`` (seconds);
``NANO_BANANA_MODEL`` overrides the image model used by ``generate_image``.
"""

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_IMAGE_MODEL = "gemini-2.5-flash-image"   # "Nano Banana"
API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

# Keys the Gemini Schema object accepts (an OpenAPI subset).
_SCHEMA_KEYS = {"type", "format", "description", "nullable", "enum", "properties", "required",
                "items", "minItems", "maxItems", "minimum", "maximum", "propertyOrdering"}


class GeminiError(RuntimeError):
    pass


def api_key() -> Optional[str]:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def model_name(explicit: Optional[str] = None) -> str:
    return explicit or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL


def image_model_name(explicit: Optional[str] = None) -> str:
    return explicit or os.environ.get("NANO_BANANA_MODEL") or DEFAULT_IMAGE_MODEL


def to_gemini_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a JSON-Schema-style dict to Gemini's Schema (uppercase types, supported keys only)."""
    out: Dict[str, Any] = {}
    for k, v in schema.items():
        if k not in _SCHEMA_KEYS:
            continue
        if k == "type":
            out[k] = str(v).upper()
        elif k == "properties":
            out[k] = {name: to_gemini_schema(sub) for name, sub in v.items()}
        elif k == "items":
            out[k] = to_gemini_schema(v)
        else:
            out[k] = v
    return out


def image_part(path: str) -> Dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return {"inline_data": {"mime_type": mime, "data": data}}


def _post(model: str, body: Dict[str, Any], key: str, timeout: float, retries: int,
          _urlopen) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{API_ROOT}/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            with _urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last = GeminiError(f"Gemini HTTP {e.code} for model {model}: {detail}")
            if e.code not in (429, 500, 502, 503, 504):
                raise last
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = GeminiError(f"Gemini request failed: {e}")
        if attempt < retries:
            time.sleep(2.0 * (attempt + 1))
    raise last  # type: ignore[misc]


def _first_candidate(data: Dict[str, Any]) -> Dict[str, Any]:
    try:
        cand = data["candidates"][0]
        cand["content"]["parts"]
        return cand
    except (KeyError, IndexError, TypeError):
        reason = (data.get("promptFeedback") or {}).get("blockReason") or data.get("error") or "no candidates"
        raise GeminiError(f"Gemini returned no content ({reason})")


def generate_json(
    prompt: str,
    image_paths: Sequence[str] = (),
    schema: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
    key: Optional[str] = None,
    temperature: float = 0.1,
    timeout: Optional[float] = None,
    retries: int = 2,
    _urlopen=urllib.request.urlopen,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Ask Gemini for a JSON answer. Returns ``(parsed, meta)`` where meta has
    the model name and token usage when the API reports it.
    """
    key = key or api_key()
    if not key:
        raise GeminiError("No GEMINI_API_KEY or GOOGLE_API_KEY set")
    model = model_name(model)
    timeout = float(timeout or os.environ.get("GEMINI_TIMEOUT", "60"))

    parts: List[Dict[str, Any]] = [{"text": prompt}] + [image_part(p) for p in image_paths]
    gen_cfg: Dict[str, Any] = {"temperature": temperature, "responseMimeType": "application/json"}
    if schema:
        gen_cfg["responseSchema"] = to_gemini_schema(schema)
    data = _post(model, {"contents": [{"parts": parts}], "generationConfig": gen_cfg},
                 key, timeout, retries, _urlopen)

    cand = _first_candidate(data)
    text = "".join(p.get("text", "") for p in cand["content"]["parts"])
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as e:
        raise GeminiError(f"Gemini returned invalid JSON: {e}")
    meta = {"model": model, "usage": data.get("usageMetadata", {}),
            "finish_reason": cand.get("finishReason")}
    return parsed, meta


def generate_image(
    prompt: str,
    image_paths: Sequence[str] = (),
    model: Optional[str] = None,
    key: Optional[str] = None,
    timeout: Optional[float] = None,
    retries: int = 2,
    _urlopen=urllib.request.urlopen,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Ask the Gemini image model ("Nano Banana") for one image. Input images go
    after the prompt. Returns ``(image_bytes, meta)``; meta holds the model,
    mime type, any text the model returned, and token usage.
    """
    key = key or api_key()
    if not key:
        raise GeminiError("No GEMINI_API_KEY or GOOGLE_API_KEY set")
    model = image_model_name(model)
    timeout = float(timeout or os.environ.get("GEMINI_TIMEOUT", "120"))

    parts: List[Dict[str, Any]] = [{"text": prompt}] + [image_part(p) for p in image_paths]
    body = {"contents": [{"parts": parts}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]}}
    data = _post(model, body, key, timeout, retries, _urlopen)

    cand = _first_candidate(data)
    texts, image, mime = [], None, None
    for p in cand["content"]["parts"]:
        inline = p.get("inlineData") or p.get("inline_data")
        if inline and image is None:
            image = base64.b64decode(inline.get("data", ""))
            mime = inline.get("mimeType") or inline.get("mime_type")
        elif p.get("text"):
            texts.append(p["text"])
    if not image:
        raise GeminiError(f"Gemini image model returned no image (finish: {cand.get('finishReason')})")
    meta = {"model": model, "mime_type": mime, "text": " ".join(texts)[:500],
            "usage": data.get("usageMetadata", {}), "finish_reason": cand.get("finishReason")}
    return image, meta
