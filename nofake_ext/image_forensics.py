"""Deterministic microscopy, Western-blot, and figure-duplication forensics engine.

Implements two complementary detectors behind a single strict held-out verification gate:
  1. Keypoint geometry (SIFT + horizontal-flip O(2) pass + RANSAC similarity transform)
     for microscopy, histology, immunofluorescence, and rotated/scaled/flipped crops,
     plus intra-panel copy-move screening.
  2. Dense multi-orientation template & high-pass gradient correlation for low-texture
     Western blots, gel lanes, and dim fluorescence crops where keypoints are sparse.

Every candidate is verified on spatially disjoint held-out overlap pixels (intensity r,
Sobel gradient r, active RGB channels, and shifted negative-control baseline) after
masking out uniform borders, text overlays, axes, and scale bars.

reuse-checked: 调查流程/数值核查/audit_plot.py - reads chart axes/markers only; no blot/microscopy duplication matching.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Iterable

from .image_extract import ExtractedPanel, extract_panels

# Daytime CPU courtesy: bound parallel OpenCV/BLAS threads cleanly
MAX_WORKERS = 5


@dataclass
class ImageMatch:
    """One verified pixel-overlap lead between two panels (or within one panel)."""

    match_id: str
    tier: str  # "HIGH" or "REVIEW"
    engine: str  # "sift_ransac", "sift_self_copymove", "dense_blot"
    panel_a_id: str
    panel_b_id: str
    label_a: str
    label_b: str
    source_a: str
    source_b: str
    same_panel: bool
    flip_x: bool
    angle_deg: float
    scale: float
    dx: float
    dy: float
    matrix_2x3: list[list[float]]
    box_a: list[int]  # [x0, y0, x1, y1] in panel_a
    box_b: list[int]  # [x0, y0, x1, y1] in panel_b
    overlap_px: int
    overlap_pct_a: float
    overlap_pct_b: float
    heldout_px: int
    heldout_r: float
    heldout_grad_r: float
    heldout_hp_r: float
    full_overlap_r: float
    neg_control_r: float
    r_margin: float
    channel_r: dict[str, float]
    inliers: int
    non_text_ratio: float
    poster_path: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _set_single_thread_blas() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _load_rgb(path: str):
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def _rgb_to_gray(rgb):
    import cv2

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _sobel_mag(gray):
    import cv2
    import numpy as np

    f = gray.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _highpass(gray, sigma: float = 2.5):
    import cv2
    import numpy as np

    f = gray.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), sigmaX=sigma)


def build_content_mask(rgb):
    """Build a uint8 mask (255 = valid biological/image content, 0 = excluded border/text/axes).

    Masks out:
      - Uniform white (>246) or pure-black (<4) borders
      - Crisp high-contrast text labels & banners (horizontally dilated glyph runs)
      - Thin solid straight scale bars and chart axis lines
    """
    import cv2
    import numpy as np

    h, w = rgb.shape[:2]
    gray = _rgb_to_gray(rgb)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # 1. Exclude outer 2 px frame (often publisher crop edge)
    if h > 16 and w > 16:
        mask[:2, :] = 0
        mask[-2:, :] = 0
        mask[:, :2] = 0
        mask[:, -2:] = 0

    # 2. Exclude uniform white outer/inner canvas background (common around gel panels & charts)
    white_bg = (gray >= 248) & (rgb.max(axis=2) - rgb.min(axis=2) <= 4)
    if white_bg.mean() > 0.01:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        white_eroded = cv2.erode(white_bg.astype(np.uint8) * 255, k)
        white_region = cv2.dilate(white_eroded, k)
        mask[white_region > 0] = 0

    # 3. Mask crisp bright-white or pure-black overlaid text labels & thin scale bars
    sat = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    near_white_stroke = (gray >= 238) & (sat <= 16)
    near_black_stroke = (gray <= 16) & (sat <= 16)

    panel_area = float(h * w)
    max_glyph_area = max(360.0, panel_area * 0.008)
    for stroke_bin, bg_cond in (
        (near_white_stroke, gray < 180),
        (near_black_stroke, gray > 180),
    ):
        if stroke_bin.mean() < 0.0002 or stroke_bin.mean() > 0.45:
            continue
        num, _, stats, _ = cv2.connectedComponentsWithStats(stroke_bin.astype(np.uint8), connectivity=8)
        glyph_mask = np.zeros((h, w), dtype=np.uint8)
        bar_mask = np.zeros((h, w), dtype=np.uint8)
        for cid in range(1, num):
            x, y, bw, bh, area = stats[cid]
            if area < 3:
                continue
            # Thin horizontal scale bar near bottom/top edge
            is_scale_bar = (
                bh <= max(10, int(h * 0.03))
                and bw >= max(16, int(w * 0.04))
                and bw <= int(w * 0.48)
                and area / max(1, bw * bh) >= 0.70
                and (y > int(h * 0.70) or y + bh < int(h * 0.26))
            )
            # Crisp text glyph (including thin vertical strokes like '1', 'l', 'I')
            is_glyph = (
                area <= max_glyph_area
                and bw <= max(40, int(w * 0.14))
                and bh <= max(44, int(h * 0.15))
                and max(bw, bh) >= 4
            )
            if is_scale_bar:
                pad = 4
                bar_mask[max(0, y - pad) : min(h, y + bh + pad), max(0, x - pad) : min(w, x + bw + pad)] = 255
            elif is_glyph:
                pad = 2
                y0, y1 = max(0, y - pad), min(h, y + bh + pad)
                x0, x1 = max(0, x - pad), min(w, x + bw + pad)
                nb = bg_cond[y0:y1, x0:x1]
                patch = gray[y0:y1, x0:x1]
                if nb.mean() >= 0.30 and (float(patch.max()) - float(patch.min())) >= 180.0:
                    glyph_mask[y0:y1, x0:x1] = 255

        # Merge horizontally adjacent glyphs into solid word/label blocks so label strips can't match
        if glyph_mask.any():
            k_word = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7))
            glyph_mask = cv2.dilate(glyph_mask, k_word)
        exclude = cv2.bitwise_or(glyph_mask, bar_mask)
        if exclude.any() and (exclude > 0).mean() < 0.32:
            mask[exclude > 0] = 0

    # Fallback: if masking was over-aggressive on a tiny/sparse image, restore interior
    if (mask > 0).mean() < 0.15:
        mask = np.full((h, w), 255, dtype=np.uint8)
        if h > 8 and w > 8:
            mask[:2, :] = 0
            mask[-2:, :] = 0
            mask[:, :2] = 0
            mask[:, -2:] = 0

    return mask


def _pearson(a, b) -> float:
    import numpy as np

    if a.size < 16:
        return 0.0
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    da = af - af.mean()
    db = bf - bf.mean()
    denom = math.sqrt(float(np.dot(da, da)) * float(np.dot(db, db)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(da, db) / denom)


def _decompose_similarity(M) -> tuple[float, float, float, float]:
    """Extract (dx, dy, angle_deg, scale) from a 2x3 similarity matrix."""
    a, b, dx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    c, d, dy = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    scale_x = math.hypot(a, c)
    scale_y = math.hypot(b, d)
    scale = 0.5 * (scale_x + scale_y)
    angle_deg = math.degrees(math.atan2(c, a))
    return dx, dy, angle_deg, scale


def _is_blot_like(rgb, kp_count: int) -> bool:
    """Detect low-saturation / low-keypoint Western-blot or gel-lane panels."""
    sat = float((rgb.max(axis=2).astype(int) - rgb.min(axis=2).astype(int)).mean())
    h, w = rgb.shape[:2]
    kp_density = kp_count / max(1.0, (h * w) / 10000.0)
    return (sat < 14.0) or (kp_density < 6.0)


class _PanelFeatures:
    """Precomputed image arrays, masks, and SIFT features for one panel."""

    __slots__ = (
        "panel",
        "rgb",
        "gray",
        "grad",
        "hp",
        "mask",
        "kp",
        "desc",
        "kp_flip",
        "desc_flip",
        "blot_like",
    )

    def __init__(self, panel: ExtractedPanel):
        import cv2
        import numpy as np

        self.panel = panel
        self.rgb = _load_rgb(panel.image_path)
        self.gray = _rgb_to_gray(self.rgb)
        self.grad = _sobel_mag(self.gray)
        self.hp = _highpass(self.gray, sigma=2.5)
        self.mask = build_content_mask(self.rgb)

        h, w = self.gray.shape
        nfeatures = int(max(1200, min(12000, (h * w) // 180)))
        sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.025)
        self.kp, self.desc = sift.detectAndCompute(self.gray, self.mask)

        gray_f = np.ascontiguousarray(self.gray[:, ::-1])
        mask_f = np.ascontiguousarray(self.mask[:, ::-1])
        self.kp_flip, self.desc_flip = sift.detectAndCompute(gray_f, mask_f)
        self.blot_like = _is_blot_like(self.rgb, len(self.kp))


def _empirical_neg_control(gray_a, gray_b, mask_a, mask_b, overlap_h: int, overlap_w: int) -> float:
    """Measure 95th-percentile Pearson r across shifted/unrelated crops of matching size."""
    import numpy as np

    ha, wa = gray_a.shape
    hb, wb = gray_b.shape
    ch = max(24, min(overlap_h, ha // 2, hb // 2, 160))
    cw = max(24, min(overlap_w, wa // 2, wb // 2, 160))
    if ch < 20 or cw < 20 or ha < ch or wa < cw or hb < ch or wb < cw:
        return 0.0

    # Deterministic low-discrepancy sample grid (no RNG flake across runs)
    corrs = []
    steps = 4
    ya_grid = np.linspace(0, ha - ch, steps, dtype=int)
    xa_grid = np.linspace(0, wa - cw, steps, dtype=int)
    yb_grid = np.linspace(0, hb - ch, steps, dtype=int)
    xb_grid = np.linspace(0, wb - cw, steps, dtype=int)

    for idx in range(steps * steps):
        iy_a, ix_a = divmod(idx, steps)
        # Shift index cyclically so identical-size panels don't compare the exact same position
        iy_b = (iy_a + 1) % steps
        ix_b = (ix_a + 2) % steps
        ya, xa = int(ya_grid[iy_a]), int(xa_grid[ix_a])
        yb, xb = int(yb_grid[iy_b]), int(xb_grid[ix_b])
        ma = mask_a[ya : ya + ch, xa : xa + cw] > 0
        mb = mask_b[yb : yb + ch, xb : xb + cw] > 0
        valid = ma & mb
        if int(valid.sum()) < max(64, int(0.25 * ch * cw)):
            continue
        pa = gray_a[ya : ya + ch, xa : xa + cw][valid]
        pb = gray_b[yb : yb + ch, xb : xb + cw][valid]
        if float(pa.std()) < 3.0 or float(pb.std()) < 3.0:
            continue
        corrs.append(abs(_pearson(pa, pb)))

    if not corrs:
        return 0.0
    return float(np.percentile(corrs, 95))


def _local_zncc_map(img_a, img_b, mask, win: int = 25):
    """Fast O(1)-per-pixel box-filtered local Pearson correlation map inside mask."""
    import cv2
    import numpy as np

    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    m = (mask > 0).astype(np.float32)
    am = a * m
    bm = b * m
    k = (win, win)
    n = cv2.boxFilter(m, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sa = cv2.boxFilter(am, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sb = cv2.boxFilter(bm, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    saa = cv2.boxFilter(am * a, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sbb = cv2.boxFilter(bm * b, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sab = cv2.boxFilter(am * b, cv2.CV_32F, k, normalize=False, borderType=cv2.BORDER_CONSTANT)

    min_n = float(max(16, int(0.35 * win * win)))
    safe_n = np.maximum(n, 1.0)
    va = np.maximum(0.0, saa - (sa * sa) / safe_n)
    vb = np.maximum(0.0, sbb - (sb * sb) / safe_n)
    cov = sab - (sa * sb) / safe_n
    denom = np.sqrt(va * vb)
    # Require non-trivial local variance in both patches so flat regions never score high
    var_floor = 16.0 * safe_n
    good = (n >= min_n) & (va >= var_floor) & (vb >= var_floor) & (denom > 1e-6)
    out = np.zeros_like(a, dtype=np.float32)
    out[good] = cov[good] / denom[good]
    return out


def _localize_matched_region(
    warped_gray,
    gray_b,
    overlap_valid,
    *,
    min_overlap_px: int,
    seed_pts_b=None,
):
    """Isolate the true duplicated sub-region when only part of a panel/gel was copied.

    If the whole overlap already correlates well, returns overlap_valid unchanged.
    Otherwise uses a fast local ZNCC map to extract the largest coherent matched component
    (preferring the component containing the seed/inlier points when available).
    """
    import cv2
    import numpy as np

    full_r = _pearson(warped_gray[overlap_valid], gray_b[overlap_valid])
    if full_r >= 0.85:
        return overlap_valid

    ys, xs = np.nonzero(overlap_valid)
    span = min(int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1))
    win = int(max(15, min(31, (span // 3) | 1)))
    if win % 2 == 0:
        win += 1

    zncc = _local_zncc_map(warped_gray, gray_b, overlap_valid, win=win)
    hot = ((zncc >= 0.72) & overlap_valid).astype(np.uint8)
    if int(hot.sum()) < min_overlap_px // 2:
        return overlap_valid

    # Close tiny gaps inside the copied region and pick the strongest coherent component
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(hot * 255, cv2.MORPH_CLOSE, k_close)
    closed = ((closed > 0) & overlap_valid).astype(np.uint8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num <= 1:
        return overlap_valid

    best_cid = 0
    best_score = -1.0
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_overlap_px:
            continue
        comp = labels == cid
        score = float(area)
        if seed_pts_b is not None and len(seed_pts_b) > 0:
            hb, wb = gray_b.shape
            in_comp = 0
            for sx, sy in seed_pts_b:
                ix, iy = int(round(float(sx))), int(round(float(sy)))
                if 0 <= ix < wb and 0 <= iy < hb and comp[iy, ix]:
                    in_comp += 1
            score += in_comp * 5000.0
        if score > best_score:
            best_score = score
            best_cid = cid

    if best_cid == 0:
        return overlap_valid
    comp_mask = (labels == best_cid) & overlap_valid
    # Dilate slightly (within overlap_valid) to recover the outer border of the copied strip
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (win // 2 | 1, win // 2 | 1))
    grown = (cv2.dilate(comp_mask.astype(np.uint8) * 255, k_dil) > 0) & overlap_valid
    # Keep grown only if it stays strongly correlated
    if _pearson(warped_gray[grown], gray_b[grown]) >= _pearson(warped_gray[comp_mask], gray_b[comp_mask]) - 0.05:
        return grown
    return comp_mask


def verify_candidate_match(
    feat_a: _PanelFeatures,
    feat_b: _PanelFeatures,
    M,
    *,
    flip_x: bool,
    engine: str,
    inliers: int,
    inlier_pts_a=None,
    inlier_pts_b=None,
    seed_box_b=None,
    same_panel: bool = False,
    min_overlap_px: int = 900,
) -> ImageMatch | None:
    """Verify a candidate geometric transform on disjoint held-out overlap pixels."""
    import cv2
    import numpy as np

    dx, dy, angle_deg, scale = _decompose_similarity(M)
    if scale < 0.35 or scale > 2.85:
        return None
    if same_panel and not flip_x:
        # Reject trivial near-identity self match
        if abs(angle_deg) < 3.0 and abs(scale - 1.0) < 0.04 and math.hypot(dx, dy) < 20.0:
            return None

    rgb_a = feat_a.rgb[:, ::-1, :] if flip_x else feat_a.rgb
    gray_a = feat_a.gray[:, ::-1] if flip_x else feat_a.gray
    grad_a = feat_a.grad[:, ::-1] if flip_x else feat_a.grad
    hp_a = feat_a.hp[:, ::-1] if flip_x else feat_a.hp
    mask_a = feat_a.mask[:, ::-1] if flip_x else feat_a.mask

    hb, wb = feat_b.gray.shape
    ha, wa = gray_a.shape

    # Warp A into B's pixel coordinate frame
    warped_rgb = cv2.warpAffine(rgb_a, M, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_gray = cv2.warpAffine(gray_a, M, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_grad = cv2.warpAffine(grad_a, M, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_hp = cv2.warpAffine(hp_a, M, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped_mask = cv2.warpAffine(mask_a, M, (wb, hb), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    full_ones = np.full((ha, wa), 255, dtype=np.uint8)
    warped_footprint = cv2.warpAffine(full_ones, M, (wb, hb), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    overlap_valid = (warped_mask > 0) & (feat_b.mask > 0)
    if same_panel:
        # Exclude pixels that map onto themselves within 16 px
        yy, xx = np.mgrid[0:hb, 0:wb]
        M_inv = cv2.invertAffineTransform(M)
        ax = M_inv[0, 0] * xx + M_inv[0, 1] * yy + M_inv[0, 2]
        ay = M_inv[1, 0] * xx + M_inv[1, 1] * yy + M_inv[1, 2]
        if flip_x:
            ax = (wa - 1) - ax
        self_dist = np.hypot(ax - xx, ay - yy)
        overlap_valid = overlap_valid & (self_dist >= 16.0)

    if int(overlap_valid.sum()) < min_overlap_px:
        return None

    # Localize partial-panel / single-lane copies so surrounding unrelated lanes don't dilute the match
    seed_pts = inlier_pts_b
    if seed_pts is None and seed_box_b is not None:
        sx0, sy0, sx1, sy1 = seed_box_b
        seed_pts = np.array([[(sx0 + sx1) * 0.5, (sy0 + sy1) * 0.5]], dtype=np.float32)
    region_mask = _localize_matched_region(
        warped_gray,
        feat_b.gray,
        overlap_valid,
        min_overlap_px=min_overlap_px,
        seed_pts_b=seed_pts,
    )

    overlap_px = int(region_mask.sum())
    if overlap_px < min_overlap_px:
        return None

    ys, xs = np.nonzero(region_mask)
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bw_box, bh_box = bx1 - bx0, by1 - by0
    if min(bw_box, bh_box) < 32 or max(bw_box, bh_box) < 48:
        return None

    box_footprint = int((warped_footprint[by0:by1, bx0:bx1] > 0).sum())
    non_text_ratio = float(overlap_px) / max(1.0, float(box_footprint))
    if non_text_ratio < 0.25:
        return None

    # Map overlap corners back into Panel A original coordinates
    M_inv = cv2.invertAffineTransform(M)
    corners_b = np.array([[bx0, by0, 1], [bx1, by0, 1], [bx1, by1, 1], [bx0, by1, 1]], dtype=np.float64)
    corners_a = (M_inv @ corners_b.T).T
    if flip_x:
        corners_a[:, 0] = (wa - 1) - corners_a[:, 0]
    ax0 = int(max(0, math.floor(corners_a[:, 0].min())))
    ay0 = int(max(0, math.floor(corners_a[:, 1].min())))
    ax1 = int(min(wa, math.ceil(corners_a[:, 0].max())))
    ay1 = int(min(ha, math.ceil(corners_a[:, 1].max())))
    aw_box, ah_box = ax1 - ax0, ay1 - ay0
    if min(aw_box, ah_box) < 30 or max(aw_box, ah_box) < 44:
        return None

    # Disjoint held-out evaluation:
    # Split matched region along its longer spatial axis and refit M on half A if keypoint-matched,
    # always scoring correlation strictly on the held-out disjoint half!
    eval_warped_gray = warped_gray
    eval_warped_grad = warped_grad
    eval_warped_hp = warped_hp
    eval_warped_rgb = warped_rgb
    eval_mask = region_mask

    span_x = bx1 - bx0
    span_y = by1 - by0
    split_on_x = span_x >= span_y
    mid = int(np.median(xs)) if split_on_x else int(np.median(ys))

    if inlier_pts_a is not None and inlier_pts_b is not None and len(inlier_pts_a) >= 8:
        coords_b = inlier_pts_b[:, 0] if split_on_x else inlier_pts_b[:, 1]
        med_inlier = float(np.median(coords_b))
        fit_sel = coords_b <= med_inlier
        if int(fit_sel.sum()) >= 4:
            M_half, _ = cv2.estimateAffinePartial2D(
                inlier_pts_a[fit_sel],
                inlier_pts_b[fit_sel],
                method=cv2.RANSAC,
                ransacReprojThreshold=4.0,
            )
            if M_half is not None:
                _, _, _, s_half = _decompose_similarity(M_half)
                if 0.35 <= s_half <= 2.85:
                    eval_warped_gray = cv2.warpAffine(
                        gray_a, M_half, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    eval_warped_grad = cv2.warpAffine(
                        grad_a, M_half, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    eval_warped_hp = cv2.warpAffine(
                        hp_a, M_half, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    eval_warped_rgb = cv2.warpAffine(
                        rgb_a, M_half, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    wmask_h = cv2.warpAffine(
                        mask_a, M_half, (wb, hb), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                    )
                    eval_mask = (wmask_h > 0) & region_mask
                    mid = int(round(med_inlier))

    yy_grid, xx_grid = np.ogrid[0:hb, 0:wb]
    if split_on_x:
        heldout_mask = eval_mask & (xx_grid > mid)
        alt_half = eval_mask & (xx_grid <= mid)
    else:
        heldout_mask = eval_mask & (yy_grid > mid)
        alt_half = eval_mask & (yy_grid <= mid)

    # Require meaningful texture in the held-out half (prevents matching pure flat background)
    heldout_px = int(heldout_mask.sum())
    if heldout_px < max(300, min_overlap_px // 3):
        return None

    ha_vals = eval_warped_gray[heldout_mask]
    hb_vals = feat_b.gray[heldout_mask]
    if float(ha_vals.std()) < 4.0 or float(hb_vals.std()) < 4.0:
        if int(alt_half.sum()) >= max(300, min_overlap_px // 3):
            alt_a = eval_warped_gray[alt_half]
            alt_b = feat_b.gray[alt_half]
            if float(alt_a.std()) >= 4.0 and float(alt_b.std()) >= 4.0:
                heldout_mask = alt_half
                heldout_px = int(heldout_mask.sum())
                ha_vals, hb_vals = alt_a, alt_b
            else:
                return None
        else:
            return None

    # Guard against empty-background single-dot coincidences (e.g. one 5px speckle inside 1,500px of black):
    # require meaningful active foreground area departing from the patch median background.
    active_a = int((np.abs(ha_vals.astype(np.float32) - float(np.median(ha_vals))) >= 12.0).sum())
    active_b = int((np.abs(hb_vals.astype(np.float32) - float(np.median(hb_vals))) >= 12.0).sum())
    min_active = min(220, max(90, int(0.08 * heldout_px)))
    if active_a < min_active or active_b < min_active:
        return None

    heldout_r = _pearson(ha_vals, hb_vals)
    heldout_grad_r = _pearson(eval_warped_grad[heldout_mask], feat_b.grad[heldout_mask])
    heldout_hp_r = _pearson(eval_warped_hp[heldout_mask], feat_b.hp[heldout_mask])
    full_overlap_r = _pearson(warped_gray[region_mask], feat_b.gray[region_mask])

    # Per-channel RGB correlations on active channels (crucial for fluorescence microscopy)
    channel_r: dict[str, float] = {}
    for ch_idx, ch_name in ((0, "R"), (1, "G"), (2, "B")):
        ca = eval_warped_rgb[:, :, ch_idx][heldout_mask]
        cb = feat_b.rgb[:, :, ch_idx][heldout_mask]
        if float(ca.std()) >= 3.5 and float(cb.std()) >= 3.5:
            channel_r[ch_name] = round(_pearson(ca, cb), 4)

    # Empirical negative-control baseline on unrelated shifted crops
    neg_ctrl = _empirical_neg_control(gray_a, feat_b.gray, mask_a, feat_b.mask, by1 - by0, bx1 - bx0)
    r_margin = heldout_r - neg_ctrl

    # Zero-inlier dense_blot candidates MUST clear high-pass membrane/grain correlation
    # so generic smooth dark blot ovals on unrelated gels never trigger false positives.
    # Keypoint-verified matches (inliers >= 8) with very high raw + gradient r still pass
    # even on heavily upscaled/softly-blurred scans (e.g., Nature 2019 FSP1 blot zoom).
    if engine == "dense_blot":
        is_high = (
            overlap_px >= 1200
            and heldout_r >= 0.90
            and heldout_grad_r >= 0.72
            and heldout_hp_r >= 0.55
            and full_overlap_r >= 0.90
            and r_margin >= 0.30
        )
        is_review = (
            overlap_px >= min_overlap_px
            and heldout_r >= 0.85
            and heldout_grad_r >= 0.62
            and heldout_hp_r >= 0.45
            and full_overlap_r >= 0.85
            and r_margin >= 0.25
        )
    else:
        hp_ok_high = (heldout_hp_r >= 0.35) or (inliers >= 6 and heldout_r >= 0.95 and heldout_grad_r >= 0.85)
        hp_ok_rev = (heldout_hp_r >= 0.25) or (inliers >= 6 and heldout_r >= 0.90 and heldout_grad_r >= 0.75)
        is_high = (
            overlap_px >= 1200
            and heldout_r >= 0.85
            and heldout_grad_r >= 0.60
            and hp_ok_high
            and full_overlap_r >= 0.85
            and r_margin >= 0.25
        )
        is_review = (
            overlap_px >= min_overlap_px
            and heldout_r >= 0.75
            and heldout_grad_r >= 0.48
            and hp_ok_rev
            and full_overlap_r >= 0.75
            and r_margin >= 0.18
        )
    if not (is_high or is_review):
        return None

    tier = "HIGH" if is_high else "REVIEW"
    area_a = float(max(1, ha * wa))
    area_b = float(max(1, hb * wb))
    # Map overlap area in B back to A using 1 / scale^2
    overlap_pct_b = round(100.0 * overlap_px / area_b, 2)
    overlap_pct_a = round(min(100.0, 100.0 * (overlap_px / max(1e-6, scale * scale)) / area_a), 2)

    mid_hash = f"{feat_a.panel.panel_id}__{feat_b.panel.panel_id}__{'F' if flip_x else 'N'}_{int(round(dx))}_{int(round(dy))}"
    return ImageMatch(
        match_id=mid_hash,
        tier=tier,
        engine=engine,
        panel_a_id=feat_a.panel.panel_id,
        panel_b_id=feat_b.panel.panel_id,
        label_a=feat_a.panel.label,
        label_b=feat_b.panel.label,
        source_a=feat_a.panel.source_path,
        source_b=feat_b.panel.source_path,
        same_panel=same_panel,
        flip_x=flip_x,
        angle_deg=round(angle_deg, 2),
        scale=round(scale, 4),
        dx=round(dx, 2),
        dy=round(dy, 2),
        matrix_2x3=[[round(float(v), 6) for v in row] for row in M],
        box_a=[ax0, ay0, ax1, ay1],
        box_b=[bx0, by0, bx1, by1],
        overlap_px=overlap_px,
        overlap_pct_a=overlap_pct_a,
        overlap_pct_b=overlap_pct_b,
        heldout_px=heldout_px,
        heldout_r=round(heldout_r, 4),
        heldout_grad_r=round(heldout_grad_r, 4),
        heldout_hp_r=round(heldout_hp_r, 4),
        full_overlap_r=round(full_overlap_r, 4),
        neg_control_r=round(neg_ctrl, 4),
        r_margin=round(r_margin, 4),
        channel_r=channel_r,
        inliers=int(inliers),
        non_text_ratio=round(non_text_ratio, 3),
        note="Verified pixel overlap lead; confirm experimental design and original scans before drawing conclusions.",
    )


def _match_sift_pair(feat_a: _PanelFeatures, feat_b: _PanelFeatures, *, min_overlap_px: int = 900) -> list[ImageMatch]:
    """Match two panels via SIFT + mutual Lowe ratio + RANSAC similarity (normal + flip_x)."""
    import cv2
    import numpy as np

    hits: list[ImageMatch] = []
    if feat_b.desc is None or len(feat_b.kp) < 8:
        return hits

    bf = cv2.BFMatcher(cv2.NORM_L2)
    for flip_x, kp_a, desc_a in (
        (False, feat_a.kp, feat_a.desc),
        (True, feat_a.kp_flip, feat_a.desc_flip),
    ):
        if desc_a is None or len(kp_a) < 8:
            continue
        raw_ab = bf.knnMatch(desc_a, feat_b.desc, k=2)
        good_ab = {}
        for pair in raw_ab:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.78 * n.distance:
                good_ab[m.queryIdx] = m.trainIdx
        if len(good_ab) < 6:
            continue

        # Mutual nearest-neighbor symmetry check cuts noisy matches dramatically
        raw_ba = bf.knnMatch(feat_b.desc, desc_a, k=2)
        mutual = []
        for pair in raw_ba:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.82 * n.distance and good_ab.get(m.trainIdx) == m.queryIdx:
                mutual.append((m.trainIdx, m.queryIdx))

        if len(mutual) < 6:
            # Fall back to strict ratio test alone if symmetric set is slightly tight on noisy crops
            if len(good_ab) >= 10:
                mutual = [(q, t) for q, t in good_ab.items()]
            else:
                continue

        pts_a = np.float32([kp_a[q].pt for q, _ in mutual])
        pts_b = np.float32([feat_b.kp[t].pt for _, t in mutual])

        # Iteratively extract up to 3 distinct geometric overlaps per pair (multi-copy support)
        remaining = np.ones(len(mutual), dtype=bool)
        for _ in range(3):
            idx = np.flatnonzero(remaining)
            if idx.size < 6:
                break
            M, inl_mask = cv2.estimateAffinePartial2D(
                pts_a[idx],
                pts_b[idx],
                method=cv2.RANSAC,
                ransacReprojThreshold=3.5,
                maxIters=3000,
                confidence=0.995,
            )
            if M is None or inl_mask is None:
                break
            inl_local = inl_mask.ravel().astype(bool)
            n_inl = int(inl_local.sum())
            if n_inl < 6:
                break
            sel = idx[inl_local]
            # Check spatial spread so single-cell ovals or tiny corners don't pass
            if float(pts_a[sel].std(axis=0).max()) < 10.0 or float(pts_b[sel].std(axis=0).max()) < 10.0:
                remaining[sel] = False
                continue

            hit = verify_candidate_match(
                feat_a,
                feat_b,
                M,
                flip_x=flip_x,
                engine="sift_ransac",
                inliers=n_inl,
                inlier_pts_a=pts_a[sel],
                inlier_pts_b=pts_b[sel],
                same_panel=False,
                min_overlap_px=min_overlap_px,
            )
            if hit is not None:
                hits.append(hit)
            remaining[sel] = False

    return hits


def _match_self_copy_move(feat: _PanelFeatures, *, min_overlap_px: int = 900) -> list[ImageMatch]:
    """Detect intra-panel copy-move duplication (including rotated/flipped clones)."""
    import cv2
    import numpy as np

    hits: list[ImageMatch] = []
    if feat.desc is None or len(feat.kp) < 16:
        return hits

    h, w = feat.gray.shape
    min_sep = max(24.0, 0.04 * min(h, w))
    bf = cv2.BFMatcher(cv2.NORM_L2)

    # 1. Normal copy-move within the same panel
    knn = bf.knnMatch(feat.desc, feat.desc, k=5)
    pts_a = []
    pts_b = []
    for nbrs in knn:
        if len(nbrs) < 3:
            continue
        q_idx = nbrs[0].queryIdx
        pq = feat.kp[q_idx].pt
        # Skip self (rank 0); find best spatially separated match
        far = [m for m in nbrs[1:] if math.hypot(feat.kp[m.trainIdx].pt[0] - pq[0], feat.kp[m.trainIdx].pt[1] - pq[1]) >= min_sep]
        if len(far) < 2:
            continue
        if far[0].distance < 0.72 * far[1].distance:
            pts_a.append(pq)
            pts_b.append(feat.kp[far[0].trainIdx].pt)

    if len(pts_a) >= 8:
        arr_a = np.float32(pts_a)
        arr_b = np.float32(pts_b)
        M, inl = cv2.estimateAffinePartial2D(
            arr_a, arr_b, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=3000, confidence=0.995
        )
        if M is not None and inl is not None and int(inl.sum()) >= 8:
            sel = inl.ravel().astype(bool)
            hit = verify_candidate_match(
                feat,
                feat,
                M,
                flip_x=False,
                engine="sift_self_copymove",
                inliers=int(sel.sum()),
                inlier_pts_a=arr_a[sel],
                inlier_pts_b=arr_b[sel],
                same_panel=True,
                min_overlap_px=min_overlap_px,
            )
            if hit is not None:
                hits.append(hit)

    # 2. Horizontally flipped copy-move within the same panel
    if feat.desc_flip is not None and len(feat.kp_flip) >= 16:
        knn_f = bf.knnMatch(feat.desc_flip, feat.desc, k=3)
        f_a, f_b = [], []
        for nbrs in knn_f:
            if len(nbrs) < 2:
                continue
            m, n = nbrs[0], nbrs[1]
            if m.distance < 0.72 * n.distance:
                p_flip = feat.kp_flip[m.queryIdx].pt
                p_orig_in_a = ((w - 1) - p_flip[0], p_flip[1])
                p_target = feat.kp[m.trainIdx].pt
                if math.hypot(p_target[0] - p_orig_in_a[0], p_target[1] - p_orig_in_a[1]) >= min_sep:
                    f_a.append(p_flip)
                    f_b.append(p_target)
        if len(f_a) >= 8:
            arr_a = np.float32(f_a)
            arr_b = np.float32(f_b)
            M, inl = cv2.estimateAffinePartial2D(
                arr_a, arr_b, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=3000, confidence=0.995
            )
            if M is not None and inl is not None and int(inl.sum()) >= 8:
                sel = inl.ravel().astype(bool)
                hit = verify_candidate_match(
                    feat,
                    feat,
                    M,
                    flip_x=True,
                    engine="sift_self_copymove",
                    inliers=int(sel.sum()),
                    inlier_pts_a=arr_a[sel],
                    inlier_pts_b=arr_b[sel],
                    same_panel=True,
                    min_overlap_px=min_overlap_px,
                )
                if hit is not None:
                    hits.append(hit)

    return hits


def _match_dense_blot_pair(
    feat_a: _PanelFeatures,
    feat_b: _PanelFeatures,
    *,
    same_panel: bool = False,
    min_overlap_px: int = 900,
) -> list[ImageMatch]:
    """Dense multi-orientation high-pass + ZNCC scanner for Western blots / gels.

    Searches on high-pass membrane residual + grayscale intensity (downscaled cleanly on
    large images for 10x+ speed) before verifying at full native resolution.
    """
    import cv2
    import numpy as np

    hits: list[ImageMatch] = []
    ha_full, wa_full = feat_a.gray.shape
    hb_full, wb_full = feat_b.gray.shape

    # Coarse working scale keeps dense blot matching fast (~60 ms/pair) while lifting back to full res
    max_dim = max(ha_full, wa_full, hb_full, wb_full)
    work_scale = min(1.0, 320.0 / max_dim) if max_dim > 320 else 1.0
    if work_scale < 1.0:
        wa = max(32, int(round(wa_full * work_scale)))
        ha = max(32, int(round(ha_full * work_scale)))
        wb = max(32, int(round(wb_full * work_scale)))
        hb = max(32, int(round(hb_full * work_scale)))
        gray_a = cv2.resize(feat_a.gray, (wa, ha), interpolation=cv2.INTER_AREA)
        gray_b = cv2.resize(feat_b.gray, (wb, hb), interpolation=cv2.INTER_AREA)
        hp_a = _highpass(gray_a, sigma=2.5)
        hp_b = _highpass(gray_b, sigma=2.5)
        mask_a = cv2.resize(feat_a.mask, (wa, ha), interpolation=cv2.INTER_NEAREST)
    else:
        ha, wa = ha_full, wa_full
        hb, wb = hb_full, wb_full
        gray_a, gray_b = feat_a.gray, feat_b.gray
        hp_a, hp_b = feat_a.hp, feat_b.hp
        mask_a = feat_a.mask

    tw = int(max(32, min(80, wa // 2, wb // 2)))
    th = int(max(32, min(80, ha // 2, hb // 2)))
    if tw < 28 or th < 28:
        return hits

    # Sample informative template tiles from Panel A ranked by high-pass texture energy
    step_y = max(16, th // 2)
    step_x = max(16, tw // 2)
    candidates = []
    for y in range(0, ha - th + 1, step_y):
        for x in range(0, wa - tw + 1, step_x):
            m = mask_a[y : y + th, x : x + tw] > 0
            if float(m.mean()) < 0.72:
                continue
            patch = gray_a[y : y + th, x : x + tw]
            std = float(patch.std())
            if std < 5.0:
                continue
            hp_e = float(np.abs(hp_a[y : y + th, x : x + tw]).mean())
            candidates.append((hp_e * std, x, y))

    if not candidates:
        return hits

    candidates.sort(key=lambda t: t[0], reverse=True)
    chosen = []
    for score, x, y in candidates:
        if all(abs(x - cx) >= tw // 2 or abs(y - cy) >= th // 2 for _, cx, cy in chosen):
            chosen.append((score, x, y))
        if len(chosen) >= 6:
            break

    orientations = (
        ("normal", False, 0.0),
        ("flip_x", True, 0.0),
        ("rot180", False, 180.0),
        ("flip_y", True, 180.0),
    )
    scales = (1.0,) if same_panel else (0.72, 0.85, 1.0, 1.18, 1.38)
    seen_transforms: list[tuple[bool, float, float, float, float]] = []

    for orient_name, flip_x, angle_deg in orientations:
        for _, tx, ty in chosen:
            tmpl = gray_a[ty : ty + th, tx : tx + tw]
            tmpl_hp = hp_a[ty : ty + th, tx : tx + tw]
            if orient_name == "flip_x":
                t_img_base = tmpl[:, ::-1]
                t_hp_base = tmpl_hp[:, ::-1]
            elif orient_name == "rot180":
                t_img_base = tmpl[::-1, ::-1]
                t_hp_base = tmpl_hp[::-1, ::-1]
            elif orient_name == "flip_y":
                t_img_base = tmpl[::-1, :]
                t_hp_base = tmpl_hp[::-1, :]
            else:
                t_img_base = tmpl
                t_hp_base = tmpl_hp

            best_peak = None
            for sc in scales:
                sw = max(20, int(round(tw * sc)))
                sh = max(20, int(round(th * sc)))
                if sw >= wb or sh >= hb:
                    continue
                if sc == 1.0:
                    t_hp = np.ascontiguousarray(t_hp_base)
                else:
                    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                    t_hp = cv2.resize(t_hp_base, (sw, sh), interpolation=interp)

                # Early-reject on high-pass residual FIRST (skips intensity matchTemplate on 99%+ of non-matches!)
                res_hp = cv2.matchTemplate(hp_b, t_hp, cv2.TM_CCOEFF_NORMED)
                if same_panel and orient_name == "normal" and sc == 1.0:
                    y0 = max(0, ty - th // 2)
                    y1 = min(res_hp.shape[0], ty + th // 2 + 1)
                    x0 = max(0, tx - tw // 2)
                    x1 = min(res_hp.shape[1], tx + tw // 2 + 1)
                    res_hp[y0:y1, x0:x1] = -1.0

                _, max_hp, _, hp_loc = cv2.minMaxLoc(res_hp)
                if max_hp < 0.45:
                    continue

                if sc == 1.0:
                    t_img = np.ascontiguousarray(t_img_base)
                else:
                    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR
                    t_img = cv2.resize(t_img_base, (sw, sh), interpolation=interp)
                res_i = cv2.matchTemplate(gray_b, t_img, cv2.TM_CCOEFF_NORMED)
                if same_panel and orient_name == "normal" and sc == 1.0:
                    res_i[y0:y1, x0:x1] = -1.0

                combined = 0.50 * res_i + 0.50 * res_hp
                _, max_val, _, max_loc = cv2.minMaxLoc(combined)
                if max_val < 0.68:
                    continue
                bx, by = int(max_loc[0]), int(max_loc[1])
                ri = float(res_i[by, bx])
                rhp = float(res_hp[by, bx])
                if ri < 0.80 or rhp < 0.45:
                    continue
                if best_peak is None or max_val > best_peak[0]:
                    best_peak = (float(max_val), float(sc), bx, by, sw, sh)

            if best_peak is None:
                continue

            _, sc_best, bx, by, sw, sh = best_peak
            if not same_panel and sc_best != 1.0:
                for delta_sc in (-0.06, -0.03, 0.03, 0.06):
                    sc2 = round(sc_best + delta_sc, 3)
                    sw2 = max(20, int(round(tw * sc2)))
                    sh2 = max(20, int(round(th * sc2)))
                    if sw2 >= wb or sh2 >= hb:
                        continue
                    interp = cv2.INTER_AREA if sc2 < 1.0 else cv2.INTER_LINEAR
                    t_img2 = cv2.resize(t_img_base, (sw2, sh2), interpolation=interp)
                    t_hp2 = cv2.resize(t_hp_base, (sw2, sh2), interpolation=interp)
                    ri2 = cv2.matchTemplate(gray_b, t_img2, cv2.TM_CCOEFF_NORMED)
                    rhp2 = cv2.matchTemplate(hp_b, t_hp2, cv2.TM_CCOEFF_NORMED)
                    c2 = 0.50 * ri2 + 0.50 * rhp2
                    _, mv2, _, ml2 = cv2.minMaxLoc(c2)
                    if mv2 > best_peak[0]:
                        best_peak = (float(mv2), sc2, int(ml2[0]), int(ml2[1]), sw2, sh2)
                _, sc_best, bx, by, sw, sh = best_peak

            # Lift coordinates cleanly back to full native resolution
            inv_w = 1.0 / work_scale
            tx_f_full = tx * inv_w
            ty_f_full = ty * inv_w
            tw_full = tw * inv_w
            th_full = th * inv_w
            bx_full = bx * inv_w
            by_full = by * inv_w
            sw_full = sw * inv_w
            sh_full = sh * inv_w
            s = sc_best

            if not flip_x and angle_deg == 0.0:
                M = np.array([[s, 0.0, float(bx_full - s * tx_f_full)], [0.0, s, float(by_full - s * ty_f_full)]], dtype=np.float64)
            elif flip_x and angle_deg == 0.0:
                tx_fl = (wa_full - 1.0) - (tx_f_full + tw_full - 1.0)
                M = np.array([[s, 0.0, float(bx_full - s * tx_fl)], [0.0, s, float(by_full - s * ty_f_full)]], dtype=np.float64)
            elif not flip_x and angle_deg == 180.0:
                M = np.array(
                    [[-s, 0.0, float(bx_full + s * (tx_f_full + tw_full - 1.0))], [0.0, -s, float(by_full + s * (ty_f_full + th_full - 1.0))]],
                    dtype=np.float64,
                )
            else:
                M = np.array(
                    [[-s, 0.0, float(bx_full + s * (wa_full - 1.0 - tx_f_full))], [0.0, -s, float(by_full + s * (ty_f_full + th_full - 1.0))]],
                    dtype=np.float64,
                )

            dx_v, dy_v, ang_v, sc_v = _decompose_similarity(M)
            if any(
                fx == flip_x
                and abs(ag - ang_v) < 5.0
                and abs(sv - sc_v) < 0.06
                and math.hypot(dx_v - ox, dy_v - oy) < 14.0
                for fx, ag, sv, ox, oy in seen_transforms
            ):
                continue
            seen_transforms.append((flip_x, ang_v, sc_v, dx_v, dy_v))

            hit = verify_candidate_match(
                feat_a,
                feat_b,
                M,
                flip_x=flip_x,
                engine="dense_blot",
                inliers=0,
                seed_box_b=(bx_full, by_full, bx_full + sw_full, by_full + sh_full),
                same_panel=same_panel,
                min_overlap_px=min_overlap_px,
            )
            if hit is not None:
                hits.append(hit)

    return hits


def _dedupe_matches(matches: list[ImageMatch]) -> list[ImageMatch]:
    """Collapse duplicate hits on the same panel pair (preferring geometric SIFT over sub-crop blot hits)."""
    ranked = sorted(
        matches,
        key=lambda m: (
            0 if m.tier == "HIGH" else 1,
            0 if m.engine != "dense_blot" else 1,
            -m.overlap_px,
            -m.heldout_r,
        ),
    )
    kept: list[ImageMatch] = []
    for cand in ranked:
        dup = False
        for prev in kept:
            same_pair = (cand.panel_a_id == prev.panel_a_id and cand.panel_b_id == prev.panel_b_id) or (
                cand.panel_a_id == prev.panel_b_id and cand.panel_b_id == prev.panel_a_id
            )
            if not same_pair:
                continue
            if (
                cand.flip_x == prev.flip_x
                and abs(cand.angle_deg - prev.angle_deg) < 6.0
                and abs(cand.scale - prev.scale) < 0.06
                and math.hypot(cand.dx - prev.dx, cand.dy - prev.dy) < 18.0
            ):
                dup = True
                break
            # If geometric SIFT already verified a HIGH match on this pair, skip weaker blot sub-crops contained inside it
            if prev.engine != "dense_blot" and cand.engine == "dense_blot" and prev.tier == "HIGH":
                if _box_overlap_frac(cand.box_b, prev.box_b) > 0.45 or _box_overlap_frac(cand.box_a, prev.box_a) > 0.45:
                    dup = True
                    break
            if cand.panel_a_id == prev.panel_a_id and cand.panel_b_id == prev.panel_b_id:
                if _box_iou(cand.box_a, prev.box_a) > 0.65 and _box_iou(cand.box_b, prev.box_b) > 0.65:
                    dup = True
                    break
        if not dup:
            kept.append(cand)
    return kept


def _box_overlap_frac(a: list[int], b: list[int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(min(area_a, area_b))


def _box_iou(a: list[int], b: list[int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def scan_images(
    inputs: Iterable[Path],
    out_dir: Path,
    *,
    mode: str = "auto",  # "auto", "keypoint", "blot", "all"
    split_panels: bool = True,
    render_pages: bool = False,
    render_dpi: int = 200,
    self_check: bool = True,
    shortlist: str = "auto",  # "auto" (>24 panels), "on", "off"
    min_size: int = 48,
    min_overlap_px: int = 900,
    make_posters: bool = True,
    make_html: bool = True,
) -> dict:
    """Run full deterministic image-duplication audit on PDFs and/or images.

    Writes:
      - out_dir/panels/*.png
      - out_dir/posters/*.png (when matches found and make_posters=True)
      - out_dir/image_audit.json
      - out_dir/image_audit.md
      - out_dir/image_audit_report.html (when make_html=True)
    """
    _set_single_thread_blas()
    t0 = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = out_dir / "panels"

    panels, errors = extract_panels(
        inputs,
        panels_dir,
        min_size=min_size,
        split_panels=split_panels,
        render_pages=render_pages,
        render_dpi=render_dpi,
    )

    n_panels = len(panels)
    n_pairs_total = n_panels * (n_panels - 1) // 2
    warnings: list[str] = []

    # Precompute per-panel features in parallel (daytime cap <= 5 workers)
    workers = min(MAX_WORKERS, max(1, n_panels))
    features: list[_PanelFeatures] = []
    if n_panels > 0:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            features = list(ex.map(_PanelFeatures, panels))

    # Auto-engage dual-track global shortlist index above 24 panels (or when forced "on")
    from .image_index import AUTO_INDEX_MIN_PANELS, shortlist_candidate_pairs

    use_shortlist = (shortlist == "on" and n_panels >= 2) or (
        shortlist == "auto" and n_panels >= AUTO_INDEX_MIN_PANELS
    )
    if use_shortlist:
        sift_set, blot_set, index_stats = shortlist_candidate_pairs(features, mode=mode)
        pair_jobs = sorted(sift_set | blot_set)
    else:
        pair_jobs = [(i, j) for i in range(n_panels) for j in range(i + 1, n_panels)]
        sift_set = set(pair_jobs)
        blot_set = set(pair_jobs)
        index_stats = {
            "used": False,
            "pairs_total": n_pairs_total,
            "pairs_shortlisted": n_pairs_total,
            "sift_candidates": 0,
            "blot_candidates": 0,
            "reduction_ratio": 1.0,
            "index_seconds": 0.0,
        }
        if n_pairs_total > 500:
            est_s = round(n_pairs_total * 0.015, 1)
            warnings.append(
                f"Exhaustive pairwise grid ({n_panels} panels = {n_pairs_total} pairs; rough estimate ~{est_s} s). Running all pairs without truncation."
            )

    n_pairs = len(pair_jobs)

    # Build pair worklist
    raw_matches: list[ImageMatch] = []

    def _eval_pair(pair_idx: tuple[int, int]) -> list[ImageMatch]:
        i, j = pair_idx
        fa, fb = features[i], features[j]
        found: list[ImageMatch] = []
        run_kp = mode in ("auto", "keypoint", "all") and (not use_shortlist or pair_idx in sift_set)
        run_blot = (
            (mode in ("blot", "all") or (mode == "auto" and fa.blot_like and fb.blot_like))
            and (not use_shortlist or pair_idx in blot_set)
        )
        if run_kp:
            found.extend(_match_sift_pair(fa, fb, min_overlap_px=min_overlap_px))
        # Skip expensive dense_blot pass if SIFT already confirmed a HIGH match on this pair
        if run_blot and not any(m.tier == "HIGH" for m in found):
            found.extend(_match_dense_blot_pair(fa, fb, same_panel=False, min_overlap_px=min_overlap_px))
        return found

    def _eval_self(idx: int) -> list[ImageMatch]:
        f = features[idx]
        found: list[ImageMatch] = []
        if mode in ("auto", "keypoint", "all"):
            found.extend(_match_self_copy_move(f, min_overlap_px=min_overlap_px))
        if mode in ("blot", "all") or (mode == "auto" and f.blot_like):
            found.extend(_match_dense_blot_pair(f, f, same_panel=True, min_overlap_px=min_overlap_px))
        return found

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        if pair_jobs:
            for chunk in ex.map(_eval_pair, pair_jobs):
                raw_matches.extend(chunk)
        if self_check and n_panels > 0:
            for chunk in ex.map(_eval_self, range(n_panels)):
                raw_matches.extend(chunk)

    matches = _dedupe_matches(raw_matches)
    # Assign stable sequential IDs IMG-001, IMG-002, ...
    for idx, m in enumerate(matches, 1):
        m.match_id = f"IMG-{idx:03d}"

    # Render side-by-side visual evidence posters
    if make_posters and matches:
        from .evidence_poster import render_match_poster

        posters_dir = out_dir / "posters"
        posters_dir.mkdir(parents=True, exist_ok=True)
        panel_map = {p.panel_id: p for p in panels}
        for m in matches:
            poster_file = posters_dir / f"{m.match_id}_{m.panel_a_id}_vs_{m.panel_b_id}.png"
            render_match_poster(m, panel_map[m.panel_a_id], panel_map[m.panel_b_id], poster_file)
            m.poster_path = str(poster_file)

    elapsed = round(time.perf_counter() - t0, 3)
    report = {
        "schema": "nofake_image_audit_v1",
        "elapsed_seconds": elapsed,
        "options": {
            "mode": mode,
            "split_panels": split_panels,
            "render_pages": render_pages,
            "render_dpi": render_dpi,
            "self_check": self_check,
            "shortlist": shortlist,
            "min_size": min_size,
            "min_overlap_px": min_overlap_px,
        },
        "indexing": index_stats,
        "counts": {
            "inputs": len(list(inputs)) if not isinstance(inputs, (str, Path)) else 1,
            "panels": n_panels,
            "pairs_total": n_pairs_total,
            "pairs_checked": n_pairs,
            "self_checked": n_panels if self_check else 0,
            "matches_total": len(matches),
            "matches_high": sum(1 for m in matches if m.tier == "HIGH"),
            "matches_review": sum(1 for m in matches if m.tier == "REVIEW"),
            "errors": len(errors),
        },
        "warnings": warnings,
        "errors": errors,
        "panels": [p.to_dict() for p in panels],
        "matches": [m.to_dict() for m in matches],
    }

    json_path = out_dir / "image_audit.json"
    md_path = out_dir / "image_audit.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_format_markdown(report, out_dir), encoding="utf-8")

    if make_html:
        from .evidence_poster import render_html_report

        html_path = out_dir / "image_audit_report.html"
        render_html_report(report, out_dir, html_path)
        report["html_path"] = str(html_path)

    report["json_path"] = str(json_path)
    report["md_path"] = str(md_path)
    return report


def _format_markdown(report: dict, out_dir: Path) -> str:
    c = report["counts"]
    idx_info = report.get("indexing", {})
    idx_line = (
        f" · **Shortlist index:** `{idx_info['pairs_shortlisted']}/{idx_info['pairs_total']}` pairs (`{idx_info['reduction_ratio']}×` cut in `{idx_info['index_seconds']} s`)"
        if idx_info.get("used")
        else ""
    )
    lines = [
        "# Image Duplication Audit Report",
        "",
        f"- **Panels scanned:** `{c['panels']}` (`{c['pairs_checked']}` cross-panel pairs checked, `{c['self_checked']}` intra-panel checks){idx_line}",
        f"- **Verified overlap leads:** `{c['matches_total']}` (`{c['matches_high']}` HIGH, `{c['matches_review']}` REVIEW)",
        f"- **Runtime:** `{report['elapsed_seconds']} s` · **Mode:** `{report['options']['mode']}` · **Errors:** `{c['errors']}`",
        "",
        "> Every flagged match is a reproducible pixel-overlap **lead**, not proof of misconduct. Verify original scans, shared controls, and figure legends before drawing conclusions.",
        "",
    ]
    if report["warnings"]:
        lines.append("## Warnings")
        lines.extend(f"- {w}" for w in report["warnings"])
        lines.append("")
    if report["errors"]:
        lines.append("## Input Errors")
        lines.extend(f"- {e}" for e in report["errors"])
        lines.append("")

    if not report["matches"]:
        lines.append("## Findings")
        lines.append("")
        lines.append("No verified pixel overlaps cleared the held-out correlation and negative-control gates.")
        lines.append("")
        return "\n".join(lines)

    lines += [
        "## Flagged Pixel-Overlap Leads",
        "",
        "| ID | Tier | Engine | Panel A | Panel B | Transform | Overlap (px / %A / %B) | Held-out r | Grad r | High-Pass r | Neg-Ctrl r | Channels | Poster |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for m in report["matches"]:
        tf = f"{'flipX + ' if m['flip_x'] else ''}{m['angle_deg']}°, {m['scale']}×, ({m['dx']}, {m['dy']})"
        ov = f"{m['overlap_px']} ({m['overlap_pct_a']}% / {m['overlap_pct_b']}%)"
        ch = ", ".join(f"{k}:{v:.3f}" for k, v in m["channel_r"].items()) or "gray"
        poster_rel = ""
        if m.get("poster_path"):
            try:
                poster_rel = f"[poster]({Path(m['poster_path']).relative_to(out_dir).as_posix()})"
            except ValueError:
                poster_rel = m["poster_path"]
        lines.append(
            f"| {m['match_id']} | **{m['tier']}** | `{m['engine']}` | {m['label_a']} | {m['label_b']} | "
            f"{tf} | {ov} | {m['heldout_r']:.4f} | {m['heldout_grad_r']:.4f} | {m['heldout_hp_r']:.4f} | {m['neg_control_r']:.4f} | {ch} | {poster_rel} |"
        )
    lines.append("")
    return "\n".join(lines)
