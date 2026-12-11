"""
Reference grid sheets: one image holding several views in a grid (for
example ``projects/nexus_camera/reference/grid_sheet.png``, 3 rows x 2
columns with "GRID 0x" labels).

``split_grid_sheet`` finds the separator lines (long dark rows/columns),
cuts the cells at full sheet resolution just inside the lines, and writes
one PNG per view. Labels inside a cell are left for the matting step, which
drops small blobs away from the object.

If a sheet has no visible lines, pass ``layout=(rows, cols)`` to split it
evenly.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Cell = Tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive)


def _runs(flags: np.ndarray) -> List[Tuple[int, int]]:
    """[start, end) runs of True."""
    runs, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs


def find_separators(gray: np.ndarray, axis: int, coverage: float = 0.8) -> List[Tuple[int, int]]:
    """
    Runs of rows (axis=0) or columns (axis=1) that are dark across at least
    ``coverage`` of the sheet: the grid lines.
    """
    ref = float(np.median(gray))
    dark = gray < ref * 0.5
    frac = dark.mean(axis=1 - axis)
    runs = _runs(frac >= coverage)
    limit = max(2, int(0.02 * gray.shape[axis]))
    return [r for r in runs if r[1] - r[0] <= limit]


def _spans(length: int, separators: List[Tuple[int, int]], inset: int, min_size: int) -> List[Tuple[int, int]]:
    edges = [(-inset, 0)] + separators + [(length, length + inset)]
    spans = []
    for (_, a_end), (b_start, _) in zip(edges[:-1], edges[1:]):
        s, e = a_end + inset, b_start - inset
        if e - s >= min_size:
            spans.append((max(0, s), min(length, e)))
    return spans


def detect_cells(image: np.ndarray, layout: Optional[Tuple[int, int]] = None, inset: int = 2) -> List[Cell]:
    """Cells in row-major order (left to right, top to bottom)."""
    h, w = image.shape[:2]
    if layout:
        rows, cols = layout
        ys = np.linspace(0, h, rows + 1).round().astype(int)
        xs = np.linspace(0, w, cols + 1).round().astype(int)
        return [(int(xs[c]), int(ys[r]), int(xs[c + 1]), int(ys[r + 1])) for r in range(rows) for c in range(cols)]
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    row_seps = find_separators(gray, axis=0)
    col_seps = find_separators(gray, axis=1)
    row_spans = _spans(h, row_seps, inset, max(8, h // 10))
    col_spans = _spans(w, col_seps, inset, max(8, w // 10))
    return [(x0, y0, x1, y1) for (y0, y1) in row_spans for (x0, x1) in col_spans]


def split_grid_sheet(
    sheet_path: str,
    output_dir: str,
    view_names: Sequence[str],
    layout: Optional[Tuple[int, int]] = None,
) -> Dict[str, Dict[str, object]]:
    """
    Cut ``sheet_path`` into cells and save them as ``<output_dir>/<view>.png``.
    ``view_names`` names the cells in row-major order; use "" or None to skip
    a cell. Raises if the number of cells found differs from the names given.
    """
    sheet = cv2.imread(sheet_path, cv2.IMREAD_UNCHANGED)
    if sheet is None:
        raise FileNotFoundError(f"Cannot read grid sheet: {sheet_path}")
    cells = detect_cells(sheet, layout=layout)
    if len(cells) != len(view_names):
        raise ValueError(
            f"Grid sheet {os.path.basename(sheet_path)}: found {len(cells)} cells but "
            f"{len(view_names)} view names were given; set reference_sheet.layout [rows, cols] in project.yaml"
        )
    os.makedirs(output_dir, exist_ok=True)
    out: Dict[str, Dict[str, object]] = {}
    for index, (name, (x0, y0, x1, y1)) in enumerate(zip(view_names, cells)):
        if not name:
            continue
        path = os.path.join(output_dir, f"{name}.png")
        cv2.imwrite(path, sheet[y0:y1, x0:x1])
        out[name] = {"path": path, "cell_index": index, "sheet_box_xyxy": [x0, y0, x1, y1],
                     "size": [x1 - x0, y1 - y0]}
    return out
