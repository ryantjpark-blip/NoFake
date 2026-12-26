"""Pure-Pillow visual evidence poster and self-contained HTML report renderer."""

from __future__ import annotations

import html
from pathlib import Path


def _fit_box(im, max_w: int, max_h: int):
    from PIL import Image

    w, h = im.size
    scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if nw == w and nh == h:
        return im.copy(), 1.0
    return im.resize((nw, nh), Image.Resampling.LANCZOS), scale


def _load_font(size: int):
    from PIL import ImageFont

    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        p = Path(candidate)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_match_poster(match, panel_a, panel_b, out_path: Path) -> Path:
    """Render a side-by-side forensic evidence sheet PNG for one verified overlap."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    im_a = Image.open(panel_a.image_path).convert("RGB")
    im_b = Image.open(panel_b.image_path).convert("RGB")
    arr_a = np.asarray(im_a, dtype=np.uint8)
    arr_b = np.asarray(im_b, dtype=np.uint8)

    M = np.array(match.matrix_2x3, dtype=np.float64)
    src_a = arr_a[:, ::-1, :] if match.flip_x else arr_a
    hb, wb = arr_b.shape[:2]
    warped_a = cv2.warpAffine(src_a, M, (wb, hb), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    bx0, by0, bx1, by1 = match.box_b
    crop_a_aligned = Image.fromarray(warped_a[by0:by1, bx0:bx1], mode="RGB")
    crop_b = Image.fromarray(arr_b[by0:by1, bx0:bx1], mode="RGB")

    # Cyan-magenta alignment overlay: gray/neutral where aligned, bright color where pixels differ
    ga = cv2.cvtColor(warped_a[by0:by1, bx0:bx1], cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(arr_b[by0:by1, bx0:bx1], cv2.COLOR_RGB2GRAY)
    overlay = np.stack([ga, gb, ga], axis=-1)
    overlay_im = Image.fromarray(overlay, mode="RGB")

    # Layout canvas (clean light scientific styling, 1480 x 820)
    W, H = 1480, 820
    canvas = Image.new("RGB", (W, H), (250, 250, 251))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_sub = _load_font(15)
    f_small = _load_font(13)

    # Header
    tf_desc = f"{'Horizontal flip + ' if match.flip_x else ''}{match.angle_deg:.1f}° · {match.scale:.3f}× · shift ({match.dx:.1f}, {match.dy:.1f}) px"
    title = f"{match.match_id} [{match.tier}] · {match.label_a}  ↔  {match.label_b}"
    draw.text((28, 20), title, fill=(17, 24, 39), font=f_title)
    draw.text(
        (28, 52),
        f"Transform: {tf_desc}  |  Engine: {match.engine}  |  Overlap: {match.overlap_px:,} px ({match.overlap_pct_a}% of A, {match.overlap_pct_b}% of B)",
        fill=(71, 85, 105),
        font=f_sub,
    )
    draw.line([(28, 82), (W - 28, 82)], fill=(226, 232, 240), width=1)

    # Left & Middle: Full panels with yellow highlight rectangles
    panel_w, panel_h = 440, 560
    for col_idx, (im, box, caption, origin_x) in enumerate(
        (
            (im_a, match.box_a, f"Panel A: {match.label_a} ({im_a.width}×{im_a.height})", 28),
            (im_b, match.box_b, f"Panel B: {match.label_b} ({im_b.width}×{im_b.height})", 494),
        )
    ):
        draw.text((origin_x, 96), caption[:56], fill=(30, 41, 59), font=f_sub)
        thumb, sc = _fit_box(im, panel_w, panel_h)
        px = origin_x + (panel_w - thumb.width) // 2
        py = 124 + (panel_h - thumb.height) // 2
        draw.rectangle([origin_x, 124, origin_x + panel_w, 124 + panel_h], fill=(241, 245, 249), outline=(203, 213, 225))
        canvas.paste(thumb, (px, py))
        rx0 = px + int(round(box[0] * sc))
        ry0 = py + int(round(box[1] * sc))
        rx1 = px + int(round(box[2] * sc))
        ry1 = py + int(round(box[3] * sc))
        draw.rectangle([rx0, ry0, rx1, ry1], outline=(250, 204, 21), width=3)

    # Right column: Aligned Crop A, Crop B, Magenta/Green alignment overlay
    right_x = 964
    crop_w, crop_h = 232, 260
    for sub_im, cap, cx, cy in (
        (crop_a_aligned, "Warped Crop A (aligned)", right_x, 96),
        (crop_b, "Original Crop B", right_x + crop_w + 20, 96),
    ):
        draw.text((cx, cy), cap, fill=(30, 41, 59), font=f_sub)
        t, _ = _fit_box(sub_im, crop_w, crop_h)
        draw.rectangle([cx, cy + 28, cx + crop_w, cy + 28 + crop_h], fill=(241, 245, 249), outline=(203, 213, 225))
        canvas.paste(t, (cx + (crop_w - t.width) // 2, cy + 28 + (crop_h - t.height) // 2))

    ov_y = 406
    ov_w, ov_h = crop_w * 2 + 20, 250
    draw.text((right_x, ov_y), "Alignment Overlay (neutral = match, magenta/green = difference)", fill=(30, 41, 59), font=f_sub)
    t_ov, _ = _fit_box(overlay_im, ov_w, ov_h)
    draw.rectangle([right_x, ov_y + 28, right_x + ov_w, ov_y + 28 + ov_h], fill=(241, 245, 249), outline=(203, 213, 225))
    canvas.paste(t_ov, (right_x + (ov_w - t_ov.width) // 2, ov_y + 28 + (ov_h - t_ov.height) // 2))

    # Footer metrics strip
    draw.line([(28, 706), (W - 28, 706)], fill=(226, 232, 240), width=1)
    ch_text = ", ".join(f"{k}={v:.3f}" for k, v in match.channel_r.items()) or "grayscale"
    metrics_line = (
        f"Held-out r = {match.heldout_r:.4f} (n = {match.heldout_px:,} px)   ·   "
        f"Gradient r = {match.heldout_grad_r:.4f}   ·   "
        f"High-pass r = {match.heldout_hp_r:.4f}   ·   "
        f"Neg-control 95th r = {match.neg_control_r:.4f} (margin +{match.r_margin:.4f})"
    )
    draw.text((28, 722), metrics_line, fill=(15, 23, 42), font=f_sub)
    draw.text(
        (28, 750),
        f"Active channels: {ch_text}   ·   SIFT inliers: {match.inliers}   ·   Box A: {match.box_a}   ·   Box B: {match.box_b}",
        fill=(71, 85, 105),
        font=f_small,
    )
    draw.text(
        (28, 778),
        "Lead only: confirm original scans, figure legends, and disclosed shared controls before concluding duplication.",
        fill=(100, 116, 139),
        font=f_small,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def render_html_report(report: dict, out_dir: Path, out_html: Path) -> Path:
    """Write a self-contained HTML inspection report (no external CDNs)."""
    c = report["counts"]
    cards = []
    for m in report["matches"]:
        rel_poster = ""
        if m.get("poster_path"):
            try:
                rel_poster = Path(m["poster_path"]).relative_to(out_dir).as_posix()
            except ValueError:
                rel_poster = m["poster_path"]
        ch = ", ".join(f"{k}: {v:.3f}" for k, v in m["channel_r"].items()) or "Grayscale"
        tf = f"{'FlipX + ' if m['flip_x'] else ''}{m['angle_deg']}°, {m['scale']}×, shift ({m['dx']}, {m['dy']}) px"
        badge_cls = "badge-high" if m["tier"] == "HIGH" else "badge-review"
        img_tag = (
            f'<a href="{html.escape(rel_poster)}" target="_blank"><img src="{html.escape(rel_poster)}" alt="{html.escape(m["match_id"])}"></a>'
            if rel_poster
            else ""
        )
        cards.append(
            f"""<article class="card">
  <div class="card-head">
    <div>
      <span class="badge {badge_cls}">{html.escape(m['tier'])}</span>
      <strong>{html.escape(m['match_id'])}</strong>
      <span class="pair">{html.escape(m['label_a'])} ↔ {html.escape(m['label_b'])}</span>
    </div>
    <span class="meta">{html.escape(m['engine'])}</span>
  </div>
  <div class="metrics">
    <div><span class="k">Held-out r</span><span class="v">{m['heldout_r']:.4f}</span></div>
    <div><span class="k">Gradient r</span><span class="v">{m['heldout_grad_r']:.4f}</span></div>
    <div><span class="k">Neg-control r</span><span class="v">{m['neg_control_r']:.4f}</span></div>
    <div><span class="k">Overlap</span><span class="v">{m['overlap_px']:,} px ({m['overlap_pct_a']}% / {m['overlap_pct_b']}%)</span></div>
    <div><span class="k">Transform</span><span class="v">{html.escape(tf)}</span></div>
    <div><span class="k">Channels</span><span class="v">{html.escape(ch)}</span></div>
  </div>
  {img_tag}
</article>"""
        )

    body = "\n".join(cards) if cards else '<p class="empty">No verified pixel overlaps cleared the held-out and negative-control gates.</p>'
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NoFake Image Duplication Audit</title>
<style>
:root {{
  --bg: #f8fafc;
  --surface: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --border: #e2e8f0;
  --high-bg: #fee2e2;
  --high-ink: #991b1b;
  --rev-bg: #fef3c7;
  --rev-ink: #92400e;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 28px;
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--ink);
}}
header {{ max-width: 1440px; margin: 0 auto 24px; }}
h1 {{ margin: 0 0 8px; font-size: 22px; }}
.summary {{ display: flex; flex-wrap: wrap; gap: 16px; color: var(--muted); font-size: 13px; }}
.note {{ margin-top: 10px; color: var(--muted); font-size: 13px; }}
main {{ max-width: 1440px; margin: 0 auto; display: grid; gap: 20px; }}
.card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
}}
.card-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 12px; }}
.pair {{ margin-left: 8px; color: var(--ink); }}
.meta {{ color: var(--muted); font-size: 12px; font-family: ui-monospace, Consolas, monospace; }}
.badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  margin-right: 6px;
}}
.badge-high {{ background: var(--high-bg); color: var(--high-ink); }}
.badge-review {{ background: var(--rev-bg); color: var(--rev-ink); }}
.metrics {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 8px 16px;
  padding: 10px 12px;
  background: var(--bg);
  border-radius: 8px;
  margin-bottom: 12px;
}}
.metrics .k {{ display: block; font-size: 12px; color: var(--muted); }}
.metrics .v {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
.card img {{ width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; display: block; }}
.empty {{ padding: 24px; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>NoFake Image Duplication Audit</h1>
  <div class="summary">
    <span>Panels: <strong>{c['panels']}</strong></span>
    <span>Cross-panel pairs: <strong>{c['pairs_checked']}</strong></span>
    <span>Intra-panel checks: <strong>{c['self_checked']}</strong></span>
    <span>Matches: <strong>{c['matches_total']}</strong> ({c['matches_high']} HIGH, {c['matches_review']} REVIEW)</span>
    <span>Runtime: <strong>{report['elapsed_seconds']} s</strong></span>
  </div>
  <p class="note">Flagged overlaps are verifiable leads. Always inspect full original scans, figure legends, and disclosed shared controls.</p>
</header>
<main>
{body}
</main>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html
