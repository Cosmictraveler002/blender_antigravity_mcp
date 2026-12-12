"""
Contact sheets (Stage 4.9)
==========================
``generate``: the orbit views in the order of ``harness/capture/views.py``,
each captioned with its measured fill and clipping status, then the
reference image and a summary card with the real counts and defects.

``generate_reference_sheet``: one row per reference view: the reference
image, the matched render, the albedo pass and an overlay of the reference
mask (red) and the render's alpha (green; yellow where they agree).
"""

import math
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from harness import __version__
from harness.capture.views import VIEWS

BG = (18, 20, 24)
CARD = (28, 32, 38)
TEXT = (225, 230, 240)
DIM = (150, 160, 175)
OK = (80, 220, 130)
BAD = (240, 110, 100)


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", img.size, CARD)
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    k = min(w / img.width, h / img.height)
    return img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.Resampling.LANCZOS)


class ContactSheetGenerator:
    def __init__(self, cell_size: Tuple[int, int] = (480, 270), padding: int = 12, cols: int = 4):
        self.cell_w, self.cell_h = cell_size
        self.padding = padding
        self.cols = cols
        self.font = ImageFont.load_default()

    def _cell(self, sheet, draw, x, y, img, title, status=None, status_ok=True):
        banner = 24
        view_h = self.cell_h - banner
        draw.rectangle([x, y, x + self.cell_w, y + self.cell_h], fill=CARD, outline=(45, 52, 64))
        if img is not None:
            fitted = _fit(img, self.cell_w, view_h)
            sheet.paste(fitted, (x + (self.cell_w - fitted.width) // 2, y + (view_h - fitted.height) // 2))
        else:
            draw.text((x + self.cell_w // 3, y + view_h // 2), "[ not rendered ]", fill=BAD, font=self.font)
        draw.rectangle([x, y + view_h, x + self.cell_w, y + self.cell_h], fill=(16, 18, 22))
        draw.text((x + 8, y + view_h + 6), title, fill=TEXT, font=self.font)
        if status:
            draw.text((x + self.cell_w - 8 - 7 * len(status), y + view_h + 6), status,
                      fill=OK if status_ok else BAD, font=self.font)

    def generate(self, viewport_manifest: Dict[str, Any], output_path: str,
                 reference_image_path: Optional[str] = None, project_name: Optional[str] = None,
                 analysis: Optional[Dict[str, Any]] = None) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        paths = {v.get("name"): v.get("path") for v in viewport_manifest.get("viewports", [])}
        per_view = (analysis or {}).get("per_viewport_metrics", {})
        cells = [{"id": v["name"], "title": v["title"]} for v in VIEWS]
        cells += [{"id": "_reference", "title": "REFERENCE IMAGE"}, {"id": "_summary", "title": "SUMMARY"}]
        rows = math.ceil(len(cells) / self.cols)
        header, footer = 70, 30
        W = self.cols * self.cell_w + (self.cols + 1) * self.padding
        H = header + rows * self.cell_h + (rows + 1) * self.padding + footer
        sheet = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(sheet)
        captured = sum(1 for v in VIEWS if paths.get(v["name"]) and os.path.isfile(paths[v["name"]]))
        title = "MULTI-VIEW CAPTURE" + (f" | {project_name.upper()}" if project_name else "")
        draw.text((self.padding, 18), title, fill=(240, 242, 246), font=self.font)
        n_ortho = sum(1 for v in VIEWS if v["ortho"])
        draw.text((self.padding, 42), f"{captured}/{len(VIEWS)} views rendered "
                  f"({n_ortho} orthographic, {len(VIEWS) - n_ortho} perspective)", fill=DIM, font=self.font)

        for i, c in enumerate(cells):
            x = self.padding + (i % self.cols) * (self.cell_w + self.padding)
            y = header + self.padding + (i // self.cols) * (self.cell_h + self.padding)
            if c["id"] == "_reference":
                img = Image.open(reference_image_path) if reference_image_path and os.path.isfile(reference_image_path) else None
                self._cell(sheet, draw, x, y, img, c["title"])
            elif c["id"] == "_summary":
                self._summary(draw, x, y, captured, analysis)
            else:
                p = paths.get(c["id"])
                img = Image.open(p) if p and os.path.isfile(p) else None
                m = per_view.get(c["id"], {})
                status, ok = None, True
                if m.get("status") == "success":
                    ok = bool(m.get("framing_ok"))
                    status = ("CLIPPED " if m.get("is_clipped") else "") + f"fill {m.get('fill', 0):.0%}"
                elif m:
                    status, ok = m.get("status", "").upper(), False
                self._cell(sheet, draw, x, y, img, c["title"], status, ok)

        draw.text((self.padding, H - 22), f"Blender MCP Reconstruction Harness v{__version__}", fill=(100, 110, 125),
                  font=self.font)
        sheet.save(output_path, "PNG", optimize=True)
        print(f"[ContactSheetGenerator] Montage saved to: {output_path}")
        return os.path.abspath(output_path)

    def _summary(self, draw, x, y, captured, analysis):
        draw.rectangle([x, y, x + self.cell_w, y + self.cell_h], fill=CARD, outline=(45, 52, 64))
        lines = [("CAPTURE SUMMARY", (90, 180, 255)), (f"Rendered: {captured}/{len(VIEWS)}", TEXT)]
        if analysis:
            fr = analysis.get("framing", {})
            health = analysis.get("overall_health_score")
            lines.append((f"Framed correctly: {health:.0f}%" if health is not None else "Framed correctly: n/a", TEXT))
            if fr.get("fill_min") is not None:
                lines.append((f"Fill range: {fr['fill_min']:.0%}-{fr['fill_max']:.0%}", TEXT))
            lines.append((f"Clipped views: {len(fr.get('clipped_views', []))}", TEXT))
            for k, v in analysis.get("cross_viewport_metrics", {}).items():
                lines.append((f"{k.replace('_', ' ')}: {v:.1f}%", DIM))
            n = len(analysis.get("defect_warnings", []))
            lines.append((f"Defects: {n}", OK if n == 0 else BAD))
        for i, (t, col) in enumerate(lines):
            draw.text((x + 16, y + 14 + i * 18), t, fill=col, font=self.font)

    def generate_reference_sheet(self, viewport_manifest: Dict[str, Any], output_path: str) -> Optional[str]:
        refs = viewport_manifest.get("reference_views", [])
        cams = viewport_manifest.get("reference_cameras", {})
        names = [n for n in cams if any(r["name"] == n for r in refs)]
        if not names:
            return None
        cw, ch, pad, banner = 360, 220, 10, 22
        W = 4 * cw + 5 * pad
        H = 40 + len(names) * (ch + banner + pad) + pad
        sheet = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 14), "REFERENCE VIEWS: reference | matched render | albedo pass | "
                  "mask overlay (red reference, green render)", fill=TEXT, font=self.font)
        for row, name in enumerate(names):
            spec = cams[name]
            beauty = next((r for r in refs if r["name"] == name and r["pass"] == "beauty"), None)
            albedo = next((r for r in refs if r["name"] == name and r["pass"] == "albedo"), None)
            imgs = [Image.open(spec["image"]) if os.path.isfile(spec["image"]) else None,
                    Image.open(beauty["path"]) if beauty and os.path.isfile(beauty["path"]) else None,
                    Image.open(albedo["path"]) if albedo and os.path.isfile(albedo["path"]) else None,
                    self._overlay(spec.get("mask"), beauty["path"] if beauty else None)]
            y = 40 + row * (ch + banner + pad)
            for col, img in enumerate(imgs):
                x = pad + col * (cw + pad)
                draw.rectangle([x, y, x + cw, y + ch], fill=CARD)
                if img is not None:
                    f = _fit(img, cw, ch)
                    sheet.paste(f, (x + (cw - f.width) // 2, y + (ch - f.height) // 2))
            err = beauty.get("box_error") if beauty else None
            caption = (f"{name}: az {spec['azimuth']:.0f}°, el {spec['elevation']:.0f}°, "
                       f"{'ortho' if spec['ortho'] else str(round(spec['lens'])) + ' mm'}, source {spec['source']}"
                       + (f", box error {err:.3f}" if err is not None else ""))
            draw.text((pad, y + ch + 4), caption, fill=DIM, font=self.font)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sheet.save(output_path, "PNG", optimize=True)
        return os.path.abspath(output_path)

    @staticmethod
    def _overlay(mask_path: Optional[str], render_path: Optional[str]) -> Optional[Image.Image]:
        if not (mask_path and render_path and os.path.isfile(mask_path) and os.path.isfile(render_path)):
            return None
        render = Image.open(render_path)
        if render.mode != "RGBA":
            return None
        ref = Image.open(mask_path).convert("L").resize(render.size, Image.Resampling.NEAREST)
        a = np.asarray(ref) > 127
        b = np.asarray(render)[:, :, 3] >= 128
        out = np.zeros(a.shape + (3,), np.uint8)
        out[a] = (200, 60, 60)
        out[b] = (60, 200, 60)
        out[a & b] = (220, 220, 80)
        return Image.fromarray(out)
