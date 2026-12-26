"""Extract native images and sub-panels from PDFs and raster figure files.

reuse-checked: _tools/img_sheet.py - builds contact sheets only; no PDF image extraction or panel splitting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Iterable

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_EXTS = {".pdf"}


@dataclass
class ExtractedPanel:
    """One extracted image or segmented sub-panel with source provenance."""

    panel_id: str
    source_path: str
    source_sha256: str
    source_kind: str  # "image", "pdf_embedded", "pdf_page"
    page: int | None
    xref: int | None
    parent_box: list[int]  # [x0, y0, x1, y1] in parent image pixels
    width: int
    height: int
    image_path: str
    label: str
    parent_id: str
    rotation_applied: int = 0
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_rgb_array(path: Path):
    """Load any supported raster image into an RGB uint8 numpy array."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
            if hi > lo:
                arr = (arr - lo) * (255.0 / (hi - lo))
            else:
                arr = np.zeros_like(arr)
            u8 = np.clip(arr, 0, 255).astype(np.uint8)
            if u8.ndim == 2:
                return np.stack([u8, u8, u8], axis=-1)
            return u8[:, :, :3]
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            return np.asarray(bg, dtype=np.uint8)
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _find_gutter_splits(gray, axis: int, min_gutter: int = 6, min_panel: int = 64) -> list[tuple[int, int]]:
    """Find contiguous non-gutter slices along axis (0 = rows, 1 = cols)."""
    import numpy as np

    length = gray.shape[axis]
    if length < min_panel * 2 + min_gutter:
        return [(0, length)]

    other = 1 - axis
    row_std = gray.std(axis=other)
    row_mean = gray.mean(axis=other)
    # Uniform white or near-black separator band
    is_gutter = (row_std < 3.5) & ((row_mean > 246.0) | (row_mean < 9.0))

    # Locate contiguous gutter runs >= min_gutter pixels wide
    padded = np.concatenate(([False], is_gutter, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    cuts = []
    for s, e in zip(starts, ends):
        if (e - s) >= min_gutter and s > 0 and e < length:
            cuts.append((int(s), int(e)))
    if not cuts:
        return [(0, length)]

    spans = []
    cur = 0
    for s, e in cuts:
        if s - cur >= min_panel:
            spans.append((cur, s))
            cur = e
        else:
            # Too thin to stand alone; skip cutting here if it's leading margin
            if cur == 0:
                cur = e
    if length - cur >= min_panel:
        spans.append((cur, length))
    elif spans:
        prev_s, _ = spans[-1]
        spans[-1] = (prev_s, length)

    # Trim outer uniform margin if a single span covers everything
    if len(spans) <= 1:
        if len(spans) == 1 and (spans[0][1] - spans[0][0]) >= min_panel:
            return spans
        return [(0, length)]
    return spans


def _trim_uniform_margin(rgb, min_size: int = 48) -> tuple[int, int, int, int]:
    """Return [x0, y0, x1, y1] after trimming pure uniform white/black margins."""
    import numpy as np

    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)
    row_std = gray.std(axis=1)
    row_mean = gray.mean(axis=1)
    col_std = gray.std(axis=0)
    col_mean = gray.mean(axis=0)

    row_active = ~((row_std < 3.0) & ((row_mean > 248.0) | (row_mean < 7.0)))
    col_active = ~((col_std < 3.0) & ((col_mean > 248.0) | (col_mean < 7.0)))
    ys = np.flatnonzero(row_active)
    xs = np.flatnonzero(col_active)
    if ys.size == 0 or xs.size == 0:
        return 0, 0, w, h
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    if (x1 - x0) < min_size or (y1 - y0) < min_size:
        return 0, 0, w, h
    return x0, y0, x1, y1


def split_composite_panels(
    rgb,
    *,
    min_panel: int = 64,
    min_gutter: int = 6,
    max_depth: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a composite figure along clean uniform gutters.

    Returns list of [x0, y0, x1, y1] boxes in original image coordinates.
    """
    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2)

    def _recurse(x0: int, y0: int, x1: int, y1: int, depth: int) -> list[tuple[int, int, int, int]]:
        sub = gray[y0:y1, x0:x1]
        if depth >= max_depth or sub.shape[0] < min_panel or sub.shape[1] < min_panel:
            return [(x0, y0, x1, y1)]
        row_spans = _find_gutter_splits(sub, axis=0, min_gutter=min_gutter, min_panel=min_panel)
        if len(row_spans) > 1:
            out = []
            for rs, re in row_spans:
                out.extend(_recurse(x0, y0 + rs, x1, y0 + re, depth + 1))
            return out
        col_spans = _find_gutter_splits(sub, axis=1, min_gutter=min_gutter, min_panel=min_panel)
        if len(col_spans) > 1:
            out = []
            for cs, ce in col_spans:
                out.extend(_recurse(x0 + cs, y0, x0 + ce, y1, depth + 1))
            return out
        return [(x0, y0, x1, y1)]

    tx0, ty0, tx1, ty1 = _trim_uniform_margin(rgb, min_size=min_panel)
    boxes = _recurse(tx0, ty0, tx1, ty1, 0)
    refined = []
    for bx0, by0, bx1, by1 in boxes:
        cx0, cy0, cx1, cy1 = _trim_uniform_margin(rgb[by0:by1, bx0:bx1], min_size=min_panel)
        rx0, ry0, rx1, ry1 = bx0 + cx0, by0 + cy0, bx0 + cx1, by0 + cy1
        if (rx1 - rx0) >= min_panel and (ry1 - ry0) >= min_panel:
            refined.append((rx0, ry0, rx1, ry1))
    return refined or [(0, 0, w, h)]


def _is_informative_panel(rgb, min_std: float = 4.5) -> bool:
    """Filter out completely blank or flat single-color boxes."""
    return float(rgb.std()) >= min_std


def _save_rgb_png(rgb, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")


def _rotate_rgb(rgb, degrees_cw: int):
    import numpy as np

    rot = degrees_cw % 360
    if rot == 90:
        return np.rot90(rgb, k=3)
    if rot == 180:
        return np.rot90(rgb, k=2)
    if rot == 270:
        return np.rot90(rgb, k=1)
    return rgb


def _extract_pdf_images(
    pdf_path: Path,
    source_sha: str,
    out_dir: Path,
    *,
    min_size: int = 48,
    split_panels: bool = True,
    render_pages: bool = False,
    render_dpi: int = 200,
) -> tuple[list[ExtractedPanel], list[str]]:
    """Extract embedded images (respecting page rotation) or rendered pages from a PDF."""
    import fitz
    import numpy as np
    from PIL import Image

    panels: list[ExtractedPanel] = []
    errors: list[str] = []
    seen_xrefs: dict[int, list[int]] = {}
    stem = pdf_path.stem

    try:
        doc = fitz.open(pdf_path)
    except Exception as exc:
        return [], [f"{pdf_path}: failed to open PDF ({exc})"]

    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_rot = int(page.rotation or 0) % 360
            page_imgs = page.get_images(full=True) if not render_pages else []

            extracted_on_page = 0
            for img_idx, info in enumerate(page_imgs, 1):
                xref = int(info[0])
                if xref in seen_xrefs:
                    seen_xrefs[xref].append(page_num)
                    continue
                seen_xrefs[xref] = [page_num]
                try:
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n - pix.alpha > 3:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    elif pix.n == 1:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    if pix.alpha:
                        # Composite over white so transparent masks don't turn black
                        im = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
                        bg = Image.new("RGB", im.size, (255, 255, 255))
                        bg.paste(im, mask=im.split()[3])
                        rgb = np.asarray(bg, dtype=np.uint8)
                    else:
                        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                    pix = None
                except Exception as exc:
                    errors.append(f"{pdf_path.name} p.{page_num} xref={xref}: extract failed ({exc})")
                    continue

                if page_rot:
                    rgb = _rotate_rgb(rgb, page_rot)

                h, w = rgb.shape[:2]
                if w < min_size or h < min_size or not _is_informative_panel(rgb):
                    continue

                extracted_on_page += 1
                parent_id = f"{stem}_p{page_num:03d}_x{xref}"
                boxes = split_composite_panels(rgb, min_panel=max(min_size, 64)) if split_panels else [(0, 0, w, h)]
                for sub_i, (x0, y0, x1, y1) in enumerate(boxes, 1):
                    crop = rgb[y0:y1, x0:x1]
                    if not _is_informative_panel(crop):
                        continue
                    pid = parent_id if len(boxes) == 1 else f"{parent_id}_sub{sub_i:02d}"
                    out_file = out_dir / f"{pid}.png"
                    _save_rgb_png(crop, out_file)
                    panels.append(
                        ExtractedPanel(
                            panel_id=pid,
                            source_path=str(pdf_path),
                            source_sha256=source_sha,
                            source_kind="pdf_embedded",
                            page=page_num,
                            xref=xref,
                            parent_box=[int(x0), int(y0), int(x1), int(y1)],
                            width=int(x1 - x0),
                            height=int(y1 - y0),
                            image_path=str(out_file),
                            label=f"{pdf_path.name} p.{page_num} img#{img_idx}"
                            + (f" [{sub_i}/{len(boxes)}]" if len(boxes) > 1 else ""),
                            parent_id=parent_id,
                            rotation_applied=page_rot,
                        )
                    )

            if render_pages or (extracted_on_page == 0 and len(page.get_drawings()) > 10):
                # Render page when explicitly requested or vector-only page has drawings
                if render_pages:
                    zoom = render_dpi / 72.0
                    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
                    pix = None
                    parent_id = f"{stem}_p{page_num:03d}_render"
                    boxes = (
                        split_composite_panels(rgb, min_panel=max(min_size, 80))
                        if split_panels
                        else [(0, 0, rgb.shape[1], rgb.shape[0])]
                    )
                    for sub_i, (x0, y0, x1, y1) in enumerate(boxes, 1):
                        crop = rgb[y0:y1, x0:x1]
                        if not _is_informative_panel(crop):
                            continue
                        pid = parent_id if len(boxes) == 1 else f"{parent_id}_sub{sub_i:02d}"
                        out_file = out_dir / f"{pid}.png"
                        _save_rgb_png(crop, out_file)
                        panels.append(
                            ExtractedPanel(
                                panel_id=pid,
                                source_path=str(pdf_path),
                                source_sha256=source_sha,
                                source_kind="pdf_page",
                                page=page_num,
                                xref=None,
                                parent_box=[int(x0), int(y0), int(x1), int(y1)],
                                width=int(x1 - x0),
                                height=int(y1 - y0),
                                image_path=str(out_file),
                                label=f"{pdf_path.name} p.{page_num} render"
                                + (f" [{sub_i}/{len(boxes)}]" if len(boxes) > 1 else ""),
                                parent_id=parent_id,
                                rotation_applied=0,
                            )
                        )
    finally:
        doc.close()

    return panels, errors


def collect_input_files(paths: Iterable[Path]) -> list[Path]:
    """Expand files and directories recursively into sorted image/PDF paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        if p.is_file():
            if p.suffix.lower() in IMAGE_EXTS or p.suffix.lower() in PDF_EXTS:
                if p not in seen:
                    seen.add(p)
                    found.append(p)
            else:
                raise ValueError(f"Unsupported image/PDF input: {p}")
        else:
            for item in sorted(p.rglob("*")):
                if item.is_file() and (item.suffix.lower() in IMAGE_EXTS or item.suffix.lower() in PDF_EXTS):
                    r = item.resolve()
                    if r not in seen:
                        seen.add(r)
                        found.append(r)
    return found


def extract_panels(
    inputs: Iterable[Path],
    out_dir: Path,
    *,
    min_size: int = 48,
    split_panels: bool = True,
    render_pages: bool = False,
    render_dpi: int = 200,
) -> tuple[list[ExtractedPanel], list[str]]:
    """Extract all panels from the given files/directories into out_dir."""
    files = collect_input_files(inputs)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    panels: list[ExtractedPanel] = []
    errors: list[str] = []
    used_ids: set[str] = set()

    def _unique_id(base: str) -> str:
        clean = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
        cand = clean
        idx = 2
        while cand in used_ids:
            cand = f"{clean}_{idx}"
            idx += 1
        used_ids.add(cand)
        return cand

    for path in files:
        digest = sha256_file(path)
        ext = path.suffix.lower()
        if ext in PDF_EXTS:
            pdf_panels, pdf_errors = _extract_pdf_images(
                path,
                digest,
                out_dir,
                min_size=min_size,
                split_panels=split_panels,
                render_pages=render_pages,
                render_dpi=render_dpi,
            )
            for item in pdf_panels:
                if item.panel_id in used_ids:
                    new_id = _unique_id(item.panel_id)
                    new_path = out_dir / f"{new_id}.png"
                    Path(item.image_path).replace(new_path)
                    item.panel_id = new_id
                    item.image_path = str(new_path)
                else:
                    used_ids.add(item.panel_id)
                panels.append(item)
            errors.extend(pdf_errors)
            continue

        try:
            rgb = _load_rgb_array(path)
        except Exception as exc:
            errors.append(f"{path}: failed to read image ({exc})")
            continue

        h, w = rgb.shape[:2]
        if w < min_size or h < min_size or not _is_informative_panel(rgb):
            continue

        parent_id = _unique_id(path.stem)
        boxes = split_composite_panels(rgb, min_panel=max(min_size, 64)) if split_panels else [(0, 0, w, h)]
        for sub_i, (x0, y0, x1, y1) in enumerate(boxes, 1):
            crop = rgb[y0:y1, x0:x1]
            if not _is_informative_panel(crop):
                continue
            if len(boxes) == 1 and x0 == 0 and y0 == 0 and x1 == w and y1 == h:
                pid = parent_id
                out_file = out_dir / f"{pid}.png"
                _save_rgb_png(crop, out_file)
            else:
                pid = _unique_id(f"{parent_id}_sub{sub_i:02d}")
                out_file = out_dir / f"{pid}.png"
                _save_rgb_png(crop, out_file)
            panels.append(
                ExtractedPanel(
                    panel_id=pid,
                    source_path=str(path),
                    source_sha256=digest,
                    source_kind="image",
                    page=None,
                    xref=None,
                    parent_box=[int(x0), int(y0), int(x1), int(y1)],
                    width=int(x1 - x0),
                    height=int(y1 - y0),
                    image_path=str(out_file),
                    label=path.name + (f" [{sub_i}/{len(boxes)}]" if len(boxes) > 1 else ""),
                    parent_id=parent_id,
                    rotation_applied=0,
                )
            )

    return panels, errors
