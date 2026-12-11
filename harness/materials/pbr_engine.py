"""
PBR library as a secondary source (Stage 2C)
============================================

The photo is the primary texture source (``surfaces`` / ``nano_banana``). A
CC0 library (PolyHaven) is only used for **micro-detail maps** (normal,
roughness, AO, displacement) when the photo can't give them, e.g. a grained
surface too small in the photo to cut a tile from. The library's albedo is
never used: the colour always comes from the photo.

A candidate must pass both gates:
* keyword score >= ``min_keyword_score`` (asset id, categories, tags) with
  at least two matching words, one of them a material class shared with the
  component (metal, leather, wood...); weathered and architectural assets
  (rust, brick, corrugated sheet...) are excluded unless asked for, and
* ΔE00 between the asset's thumbnail mean colour and the measured albedo
  <= ``max_delta_e`` (a dark grain for a dark part, not a light one).

Downloads are atomic (temp file, decode check, rename), so an interrupted
download never leaves a corrupt cached map. DirectX normal maps get their
green channel flipped to OpenGL; packed ARM maps are split into AO,
roughness and metallic.
"""

import json
import os
import tempfile
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from harness import __version__
from harness.utils.color_math import compute_ciede2000, rgb_array_to_lab

USER_AGENT = f"blender-harness/{__version__} (+python-urllib)"
_FMT_ORDER = ("png", "jpg", "exr")
# Material classes: a library asset must share one with the component, so
# generic words ("dark", "smooth", "matte") alone never pick a brick wall.
MATERIAL_CLASSES = {"metal", "aluminum", "aluminium", "steel", "brass", "copper", "chrome", "iron", "gold",
                    "silver", "plastic", "rubber", "leather", "leatherette", "fabric", "cloth", "wood",
                    "bamboo", "paper", "cardboard", "ceramic", "stone", "concrete", "glass", "cork",
                    "carbon", "vinyl", "foam", "paint", "painted", "marble", "granite", "denim", "knurled"}
CLASS_SYNONYMS = {"leatherette": {"leather"}, "aluminium": {"aluminum", "metal"}, "aluminum": {"metal"},
                  "steel": {"metal"}, "brass": {"metal"}, "copper": {"metal"}, "chrome": {"metal"},
                  "iron": {"metal"}, "painted": {"paint"}, "cloth": {"fabric"}, "knurled": {"metal"}}
# Architectural / large-scale patterns: wrong scale and look for a product.
UNSUITABLE_WORDS = {"brick", "bricks", "wall", "floor", "roof", "roofing", "tiles", "tile", "planks", "fence",
                    "corrugated", "profile", "pavement", "cobblestone", "cobble", "gravel", "ground", "terrain",
                    "asphalt", "road", "plaster", "shutter", "grate", "facade", "sand", "soil", "rock"}
# Weathering a product shot almost never wants, unless the analysis asks for it.
WEATHERING_WORDS = {"rust", "rusty", "dirty", "damaged", "old", "worn", "grunge", "grungy", "broken",
                    "cracked", "moss", "mossy", "peeling", "corroded", "weathered", "scratched", "stained"}


def default_cache_dir() -> str:
    return os.environ.get("HARNESS_TEXTURE_CACHE") or os.path.join(
        os.path.expanduser("~"), ".blender_mcp", "texture_cache")


def _fetch(url: str, timeout: float = 20.0, _urlopen=urllib.request.urlopen) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with _urlopen(req, timeout=timeout) as resp:
        return resp.read()


def atomic_write(path: str, data: bytes, validate: Optional[Callable[[str], bool]] = None) -> bool:
    """Write to a temp file in the same folder, check it, then rename into place."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=os.path.splitext(path)[1] + ".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if validate and not validate(tmp):
            os.remove(tmp)
            return False
        os.replace(tmp, path)
        return True
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _is_image(path: str) -> bool:
    return cv2.imread(path, cv2.IMREAD_UNCHANGED) is not None


def flip_green(path_in: str, path_out: str) -> None:
    """DirectX -> OpenGL normal map (invert G)."""
    img = cv2.imread(path_in, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"not an image: {path_in}")
    maxv = 65535 if img.dtype == np.uint16 else 255
    img = img.copy()
    img[..., 1] = maxv - img[..., 1]  # BGR order: index 1 is G either way
    cv2.imwrite(path_out, img)


def split_arm(path_in: str, out_dir: str) -> Dict[str, str]:
    """ARM packed map: R = AO, G = roughness, B = metallic."""
    img = cv2.imread(path_in, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim < 3:
        raise ValueError(f"ARM map is not a colour image: {path_in}")
    out = {}
    for name, ch in (("ao", 2), ("roughness", 1), ("metallic", 0)):  # BGR indices
        p = os.path.join(out_dir, f"{name}.png")
        cv2.imwrite(p, img[..., ch])
        out[name] = p
    return out


class PolyHavenClient:
    """Public CC0 PolyHaven API (catalogue cached 24 h)."""

    BASE_API = "https://api.polyhaven.com"

    def __init__(self, cache_dir: Optional[str] = None, _urlopen=urllib.request.urlopen):
        self.cache_dir = cache_dir or default_cache_dir()
        self._urlopen = _urlopen
        self._catalogue: Optional[Dict[str, Any]] = None

    def catalogue(self) -> Dict[str, Any]:
        if self._catalogue is not None:
            return self._catalogue
        path = os.path.join(self.cache_dir, "catalogue_polyhaven.json")
        if os.path.isfile(path) and time.time() - os.path.getmtime(path) < 86400:
            try:
                with open(path, encoding="utf-8") as f:
                    self._catalogue = json.load(f)
                return self._catalogue
            except (OSError, ValueError):
                pass
        try:
            data = _fetch(f"{self.BASE_API}/assets?t=textures", 15, self._urlopen)
            self._catalogue = json.loads(data.decode("utf-8"))
            atomic_write(path, data)
        except Exception as e:  # offline, blocked, bad JSON
            print(f"[PolyHaven] catalogue unavailable: {e}")
            self._catalogue = {}
        return self._catalogue

    @staticmethod
    def keyword_score(asset_id: str, meta: Dict[str, Any], keywords: List[str], category: str = "") -> float:
        tokens = set()
        for kw in list(keywords) + ([category] if category else []):
            tokens |= {t for t in str(kw).lower().replace("_", " ").replace("-", " ").split() if len(t) > 2}
        name = asset_id.lower()
        cats = [c.lower() for c in meta.get("categories", [])]
        tags = [t.lower() for t in meta.get("tags", [])]
        asset_words = set(name.split("_")) | set(cats) | set(tags)
        if (asset_words & WEATHERING_WORDS) and not (tokens & WEATHERING_WORDS):
            return 0.0
        if (asset_words & UNSUITABLE_WORDS) and not (tokens & UNSUITABLE_WORDS):
            return 0.0
        classes = set()
        for t in tokens & MATERIAL_CLASSES:
            classes |= {t} | CLASS_SYNONYMS.get(t, set())
        if not classes or not (asset_words & classes):
            return 0.0
        score = 0.0
        matched = set()
        for t in tokens:
            hit = 0.0
            if t in name.split("_"):
                hit += 10.0
            elif t in name:
                hit += 5.0
            if t in cats:
                hit += 4.0
            if t in tags:
                hit += 3.0
            if hit:
                matched.add(t)
                score += hit
        # One shared word (usually just "metal") is not a match.
        return score if len(matched) >= 2 else 0.0

    def search(self, keywords: List[str], category: str = "", limit: int = 5) -> List[Dict[str, Any]]:
        out = []
        for aid, meta in self.catalogue().items():
            s = self.keyword_score(aid, meta, keywords, category)
            if s > 0:
                out.append({"asset_id": aid, "keyword_score": s,
                            "thumbnail_url": meta.get("thumbnail_url"),
                            "tags": meta.get("tags", [])[:6]})
        out.sort(key=lambda c: c["keyword_score"], reverse=True)
        return out[:limit]

    def thumbnail_mean_srgb(self, asset_id: str, url: Optional[str]) -> Optional[List[float]]:
        if not url:
            return None
        path = os.path.join(self.cache_dir, "thumbs", f"{asset_id}.img")
        if not os.path.isfile(path):
            try:
                if not atomic_write(path, _fetch(url, 15, self._urlopen), _is_image):
                    return None
            except Exception as e:
                print(f"[PolyHaven] thumbnail for {asset_id} unavailable: {e}")
                return None
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        centre = img[h // 4:3 * h // 4, w // 4:3 * w // 4]  # thumbnails are often spheres on grey
        return (centre.reshape(-1, 3)[:, ::-1].astype(np.float64) / 255.0).mean(axis=0).tolist()

    def files(self, asset_id: str) -> Dict[str, Any]:
        try:
            return json.loads(_fetch(f"{self.BASE_API}/files/{asset_id}", 15, self._urlopen).decode("utf-8"))
        except Exception as e:
            print(f"[PolyHaven] file list for {asset_id} unavailable: {e}")
            return {}

    @staticmethod
    def pick_urls(files: Dict[str, Any], resolution: str = "1k") -> Dict[str, str]:
        """Map PolyHaven file keys to our names; prefers nor_gl over nor_dx."""
        keys = {"normal_gl": "nor_gl", "normal_dx": "nor_dx", "roughness": "Rough", "ao": "AO",
                "displacement": "Displacement", "arm": "arm", "metallic": "Metal"}
        out = {}
        for ours, theirs in keys.items():
            res = (files.get(theirs) or {}).get(resolution) or {}
            for fmt in _FMT_ORDER:
                if fmt in res and res[fmt].get("url"):
                    out[ours] = res[fmt]["url"]
                    break
        if "normal_gl" in out:
            out.pop("normal_dx", None)
        return out


class PBRMaterialEngine:
    """Secondary detail-map source; see module docstring."""

    def __init__(self, cache_dir: Optional[str] = None, client: Optional[PolyHavenClient] = None,
                 min_keyword_score: float = 15.0, max_delta_e: float = 20.0):
        self.cache_dir = cache_dir or default_cache_dir()
        self.client = client or PolyHavenClient(self.cache_dir)
        self.min_keyword_score = min_keyword_score
        self.max_delta_e = max_delta_e

    def rank(self, keywords: List[str], category: str, target_srgb: List[float]) -> List[Dict[str, Any]]:
        target_lab = rgb_array_to_lab(np.asarray(target_srgb, dtype=np.float64)[None])[0]
        ranked = []
        for c in self.client.search(keywords, category, limit=8):
            if c["keyword_score"] < self.min_keyword_score:
                continue
            mean = self.client.thumbnail_mean_srgb(c["asset_id"], c.get("thumbnail_url"))
            if mean is None:
                continue  # both gates are required
            de = compute_ciede2000(rgb_array_to_lab(np.asarray(mean)[None])[0], target_lab)
            c = dict(c, thumbnail_mean_srgb=[round(v, 3) for v in mean], delta_e=round(float(de), 2))
            if de <= self.max_delta_e:
                c["rank_score"] = c["keyword_score"] - 0.5 * de
                ranked.append(c)
        ranked.sort(key=lambda c: c["rank_score"], reverse=True)
        return ranked

    def download_maps(self, asset_id: str, dest_dir: str, resolution: str = "1k") -> Dict[str, str]:
        """Detail maps only (no albedo), OpenGL normals, ARM split. Cached across runs."""
        cache = os.path.join(self.cache_dir, f"polyhaven_{asset_id}_{resolution}")
        urls = self.client.pick_urls(self.client.files(asset_id), resolution)
        got: Dict[str, str] = {}
        for name, url in urls.items():
            ext = os.path.splitext(url.split("?")[0])[1] or ".png"
            cpath = os.path.join(cache, name + ext)
            if not (os.path.isfile(cpath) and _is_image(cpath)):
                try:
                    if not atomic_write(cpath, _fetch(url, 30, self.client._urlopen), _is_image):
                        print(f"[PBRLibrary] {asset_id}/{name}: download is not an image, skipped")
                        continue
                except Exception as e:
                    print(f"[PBRLibrary] {asset_id}/{name}: download failed: {e}")
                    continue
            got[name] = cpath
        if not got:
            return {}
        os.makedirs(dest_dir, exist_ok=True)
        maps: Dict[str, str] = {}
        if "normal_gl" in got:
            maps["normal"] = got["normal_gl"]
        elif "normal_dx" in got:
            p = os.path.join(dest_dir, "library_normal_gl.png")
            flip_green(got["normal_dx"], p)
            maps["normal"] = p
        if "arm" in got:
            for k, p in split_arm(got["arm"], dest_dir).items():
                maps.setdefault(k, p)
        for k in ("roughness", "ao", "displacement", "metallic"):
            if k in got:
                maps[k] = got[k]
        return maps

    def resolve_detail_maps(self, keywords: List[str], category: str, target_srgb: List[float],
                            dest_dir: str, resolution: str = "1k") -> Optional[Dict[str, Any]]:
        for cand in self.rank(keywords, category, target_srgb)[:3]:
            maps = self.download_maps(cand["asset_id"], dest_dir, resolution)
            if maps.get("normal") or maps.get("roughness"):
                return {"asset_id": cand["asset_id"], "keyword_score": cand["keyword_score"],
                        "delta_e": cand["delta_e"], "maps": maps, "license": "CC0 (PolyHaven)"}
        return None
