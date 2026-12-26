"""Deterministic image-duplication forensics test suite (synthetic + real Nature asset + negative controls)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nofake_ext.image_extract import extract_panels, split_composite_panels  # noqa: E402
from nofake_ext.image_forensics import scan_images  # noqa: E402


def _make_fluorescence_field(h: int, w: int, seed: int) -> np.ndarray:
    """Create a realistic synthetic multi-channel fluorescence microscopy canvas (blue nuclei + green puncta)."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    # Subtle textured dark background
    canvas += rng.normal(6.0, 2.2, (h, w, 3))
    # DAPI blue nuclei (ellipses with internal chromatin speckles)
    for _ in range(int((h * w) / 4200)):
        cx = int(rng.integers(24, w - 24))
        cy = int(rng.integers(24, h - 24))
        rx = int(rng.integers(14, 28))
        ry = int(rng.integers(11, 24))
        ang = float(rng.uniform(0, 180))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (cx, cy), (rx, ry), ang, 0, 360, 255, -1)
        blur = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 2.5)
        chrom = rng.uniform(0.65, 1.25, (h, w))
        chrom = cv2.GaussianBlur(chrom.astype(np.float32), (5, 5), 1.0)
        canvas[:, :, 2] += blur * chrom * float(rng.uniform(135, 220))
        canvas[:, :, 1] += blur * 18.0
    # Green lysosomal puncta (clusters around nuclei + distinct speckles)
    green = np.zeros((h, w), dtype=np.float32)
    for _ in range(int((h * w) / 550)):
        px = int(rng.integers(10, w - 10))
        py = int(rng.integers(10, h - 10))
        rad = int(rng.integers(2, 6))
        amp = float(rng.uniform(110, 240))
        cv2.circle(green, (px, py), rad, amp, -1)
    canvas[:, :, 1] += cv2.GaussianBlur(green, (3, 3), 0.9)
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _add_label_and_scalebar(rgb: np.ndarray, label: str) -> np.ndarray:
    im = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(im)
    draw.text((14, 12), label, fill=(255, 255, 255))
    h, w = rgb.shape[:2]
    draw.rectangle([16, h - 22, 86, h - 16], fill=(255, 255, 255))
    draw.text((16, h - 38), "10 um", fill=(255, 255, 255))
    return np.asarray(im, dtype=np.uint8)


def _make_western_blot(h: int, w: int, seed: int, lanes: int = 4) -> np.ndarray:
    """Create a realistic grayscale Western-blot gel strip with unique film background grain + bands."""
    rng = np.random.default_rng(seed)
    # Correlated film background grain (unique fingerprint of a real membrane scan)
    coarse = rng.normal(218.0, 9.0, (h // 4 + 2, w // 4 + 2)).astype(np.float32)
    bg = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.normal(0.0, 5.5, (h, w)).astype(np.float32), (3, 3), 0.8)
    # Random micro-specks / dust on the membrane
    for _ in range(22):
        sx = int(rng.integers(6, w - 6))
        sy = int(rng.integers(6, h - 6))
        cv2.circle(fine, (sx, sy), int(rng.integers(1, 3)), float(rng.uniform(-24, -10)), -1)
    img = bg + fine
    lane_xs = np.linspace(w * 0.16, w * 0.84, lanes)
    for lx in lane_xs:
        for by in (h * 0.28, h * 0.66):
            bw = float(rng.uniform(12, 18))
            bh = float(rng.uniform(5, 10))
            amp = float(rng.uniform(85, 165))
            yy, xx = np.ogrid[0:h, 0:w]
            band = np.exp(-(((xx - lx) / bw) ** 2 + ((yy - by) / bh) ** 2))
            img -= amp * band
    u8 = np.clip(img, 8, 250).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def _save_png(arr: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


class TestImageForensics(unittest.TestCase):
    def test_fluorescence_shifted_crop_and_brightness_tweak(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nf-img-shift-") as tmp:
            t = Path(tmp)
            big = _make_fluorescence_field(460, 560, seed=101)
            panel_a = _add_label_and_scalebar(big[20:320, 20:360].copy(), "Metformin 4h")
            # Shifted by (+75 px x, +55 px y) in big canvas, plus brightness/contrast tweak & different label
            crop_b = big[75:375, 95:435].astype(np.float32) * 1.12 + 6.0
            panel_b = _add_label_and_scalebar(np.clip(crop_b, 0, 255).astype(np.uint8), "Saline + NAC")
            p_a = _save_png(panel_a, t / "panel_14a.png")
            p_b = _save_png(panel_b, t / "panel_14h.png")

            rep = scan_images([p_a, p_b], t / "out", split_panels=False, self_check=False)
            self.assertEqual(rep["counts"]["panels"], 2)
            self.assertEqual(rep["counts"]["pairs_checked"], 1)
            self.assertEqual(rep["counts"]["matches_total"], 1)
            m = rep["matches"][0]
            self.assertEqual(m["tier"], "HIGH")
            self.assertFalse(m["flip_x"])
            self.assertGreaterEqual(m["heldout_r"], 0.92)
            self.assertGreaterEqual(m["heldout_grad_r"], 0.80)
            self.assertGreaterEqual(m["channel_r"].get("B", 0.0), 0.90)
            self.assertGreaterEqual(m["channel_r"].get("G", 0.0), 0.90)
            self.assertAlmostEqual(abs(m["dx"]), 75.0, delta=3.0)
            self.assertAlmostEqual(abs(m["dy"]), 55.0, delta=3.0)
            self.assertTrue(Path(m["poster_path"]).is_file())
            self.assertTrue(Path(rep["html_path"]).is_file())

    def test_rotated_scaled_and_flipped_microscopy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nf-img-fliprot-") as tmp:
            t = Path(tmp)
            src = _make_fluorescence_field(340, 380, seed=202)
            # Horizontal flip + 18 deg rotation + 1.15x zoom
            flipped = src[:, ::-1, :].copy()
            M = cv2.getRotationMatrix2D((190.0, 170.0), -18.0, 1.15)
            warped = cv2.warpAffine(flipped, M, (380, 340), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            p_a = _save_png(src, t / "orig.png")
            p_b = _save_png(warped, t / "flipped_rot_scaled.png")

            rep = scan_images([p_a, p_b], t / "out", split_panels=False, self_check=False, make_posters=False)
            self.assertEqual(rep["counts"]["matches_total"], 1)
            m = rep["matches"][0]
            self.assertEqual(m["tier"], "HIGH")
            self.assertTrue(m["flip_x"])
            self.assertAlmostEqual(m["angle_deg"], 18.0, delta=2.5)
            self.assertAlmostEqual(m["scale"], 1.15, delta=0.05)
            self.assertGreaterEqual(m["heldout_r"], 0.90)

    def test_western_blot_flipped_and_rescaled_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nf-blot-") as tmp:
            t = Path(tmp)
            gel_a = _make_western_blot(190, 320, seed=303, lanes=4)
            # Extract lanes 2-3 (160x140), horizontally flip, rescale 1.20x, paste inside a different gel B
            lane_crop = gel_a[18:172, 95:245][:, ::-1, :]
            scaled = cv2.resize(lane_crop, None, fx=1.20, fy=1.20, interpolation=cv2.INTER_CUBIC)
            gel_b = _make_western_blot(220, 360, seed=404, lanes=4)
            sh, sw = scaled.shape[:2]
            gel_b[15 : 15 + sh, 40 : 40 + sw] = scaled

            p_a = _save_png(gel_a, t / "fig2d_blot.png")
            p_b = _save_png(gel_b, t / "ed3c_blot.png")

            rep = scan_images([p_a, p_b], t / "out", mode="blot", split_panels=False, self_check=False, make_posters=False)
            self.assertGreaterEqual(rep["counts"]["matches_total"], 1)
            m = rep["matches"][0]
            self.assertEqual(m["tier"], "HIGH")
            self.assertTrue(m["flip_x"])
            self.assertAlmostEqual(m["scale"], 1.20, delta=0.08)
            self.assertGreaterEqual(m["heldout_r"], 0.90)

    def test_intra_panel_copy_move_splice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nf-self-") as tmp:
            t = Path(tmp)
            panel = _make_fluorescence_field(340, 440, seed=505)
            # Clone a 110x110 patch from top-left into bottom-right
            panel[195:305, 280:390] = panel[30:140, 35:145]
            p = _save_png(panel, t / "spliced.png")

            rep = scan_images([p], t / "out", split_panels=False, self_check=True, make_posters=False)
            self.assertEqual(rep["counts"]["self_checked"], 1)
            self.assertGreaterEqual(rep["counts"]["matches_total"], 1)
            m = rep["matches"][0]
            self.assertTrue(m["same_panel"])
            self.assertEqual(m["tier"], "HIGH")
            self.assertGreaterEqual(m["heldout_r"], 0.95)

    def test_negative_controls_zero_false_positives(self) -> None:
        """Two unrelated microscopy images with IDENTICAL white labels/scale bars AND two unrelated blots must yield 0 hits."""
        with tempfile.TemporaryDirectory(prefix="nf-neg-") as tmp:
            t = Path(tmp)
            # Microscopy pair: completely different seeds, identical text labels & scale bars
            f1 = _add_label_and_scalebar(_make_fluorescence_field(300, 340, seed=601), "Control 10 uM")
            f2 = _add_label_and_scalebar(_make_fluorescence_field(300, 340, seed=602), "Control 10 uM")
            # Blot pair: completely different seeds
            b1 = _make_western_blot(190, 320, seed=701, lanes=4)
            b2 = _make_western_blot(190, 320, seed=702, lanes=4)

            paths = [
                _save_png(f1, t / "f1.png"),
                _save_png(f2, t / "f2.png"),
                _save_png(b1, t / "b1.png"),
                _save_png(b2, t / "b2.png"),
            ]
            rep = scan_images(paths, t / "out", mode="all", split_panels=False, self_check=True, make_posters=False)
            self.assertEqual(rep["counts"]["panels"], 4)
            self.assertEqual(rep["counts"]["pairs_checked"], 6)
            self.assertEqual(rep["counts"]["matches_total"], 0, f"Unexpected false positives: {rep['matches']}")

    def test_composite_panel_splitter_and_rotated_pdf_extraction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nf-pdf-") as tmp:
            t = Path(tmp)
            # Build a 2x2 composite figure separated by clean 20px white gutters, where panel 4 duplicates panel 1
            a = _make_fluorescence_field(220, 240, seed=801)
            b = _make_fluorescence_field(220, 240, seed=802)
            c = _make_fluorescence_field(220, 240, seed=803)
            comp = np.full((220 * 2 + 24, 240 * 2 + 24, 3), 255, dtype=np.uint8)
            comp[0:220, 0:240] = a
            comp[0:220, 264:504] = b
            comp[244:464, 0:240] = c
            comp[244:464, 264:504] = a  # duplicate of top-left

            boxes = split_composite_panels(comp)
            self.assertEqual(len(boxes), 4)

            comp_png = _save_png(comp, t / "comp.png")
            # Embed into a 90-degree rotated PDF page (guards F19 rotated-PDF extraction)
            pdf_path = t / "paper_fig.pdf"
            doc = fitz.open()
            page = doc.new_page(width=612, height=792)
            page.insert_image(fitz.Rect(40, 40, 560, 520), filename=str(comp_png))
            page.set_rotation(90)
            doc.save(pdf_path)
            doc.close()

            panels, errs = extract_panels([pdf_path], t / "ext", split_panels=True)
            self.assertEqual(errs, [])
            self.assertEqual(len(panels), 4)
            self.assertTrue(all(p.rotation_applied == 90 for p in panels))

            rep = scan_images([pdf_path], t / "out", split_panels=True, self_check=False, make_posters=False)
            self.assertEqual(rep["counts"]["panels"], 4)
            self.assertEqual(rep["counts"]["matches_total"], 1)
            self.assertEqual(rep["matches"][0]["tier"], "HIGH")
            self.assertGreaterEqual(rep["matches"][0]["heldout_r"], 0.98)

    def test_real_published_nature_fsp1_blot_lanes(self) -> None:
        """External real-world oracle: extract the two enlarged Nature FSP1 lanes from docs/assets/fsp1-lane-en.png."""
        asset = ROOT / "docs" / "assets" / "fsp1-lane-en.png"
        self.assertTrue(asset.is_file(), f"Missing real asset: {asset}")
        rgb = np.asarray(Image.open(asset).convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        # Left enlarged blot strip (x: 41.5%..48.4%, y: 31.5%..63.8%) and right enlarged strip (x: 89.5%..96.6%, y: 29.4%..66.0%)
        left_lane = rgb[int(h * 0.320) : int(h * 0.635), int(w * 0.417) : int(w * 0.483)]
        right_lane = rgb[int(h * 0.298) : int(h * 0.656), int(w * 0.897) : int(w * 0.964)]

        with tempfile.TemporaryDirectory(prefix="nf-real-fsp1-") as tmp:
            t = Path(tmp)
            p_a = _save_png(left_lane, t / "fig2d_ap_lane4.png")
            p_b = _save_png(right_lane, t / "ed3c_ap_lane1.png")
            rep = scan_images(
                [p_a, p_b],
                t / "out",
                mode="all",
                split_panels=False,
                self_check=False,
                min_overlap_px=600,
                make_posters=True,
            )
            self.assertGreaterEqual(rep["counts"]["matches_total"], 1, f"Failed to detect real Nature FSP1 blot reuse: {rep}")
            m = rep["matches"][0]
            self.assertEqual(m["tier"], "HIGH")
            self.assertGreaterEqual(m["heldout_r"], 0.92)
            self.assertTrue(Path(m["poster_path"]).is_file())

    def test_large_batch_shortlist_exact_parity(self) -> None:
        """28-panel (378-pair) mixed microscopy+blot batch: dual-track index must match exhaustive 100% with >=4x pair reduction."""
        asset = ROOT / "docs" / "assets" / "fsp1-lane-en.png"
        rgb = np.asarray(Image.open(asset).convert("RGB"), dtype=np.uint8)
        ah, aw = rgb.shape[:2]

        with tempfile.TemporaryDirectory(prefix="nf-idx-parity-") as tmp:
            t = Path(tmp)
            paths: list[Path] = []
            # 1. Shifted fluorescence pair
            big = _make_fluorescence_field(340, 420, seed=1101)
            paths.append(_save_png(big[15:265, 15:305], t / "TP1_a.png"))
            paths.append(_save_png(big[60:310, 80:370], t / "TP1_b.png"))
            # 2. Flipped + rotated fluorescence pair
            src = _make_fluorescence_field(260, 300, seed=1102)
            M = cv2.getRotationMatrix2D((150.0, 130.0), -16.0, 1.12)
            warped = cv2.warpAffine(src[:, ::-1, :].copy(), M, (300, 260), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            paths.append(_save_png(src, t / "TP2_a.png"))
            paths.append(_save_png(warped, t / "TP2_b.png"))
            # 3. Flipped + rescaled Western blot lane pair
            ga = _make_western_blot(190, 320, seed=1103, lanes=4)
            scaled = cv2.resize(ga[18:172, 95:245][:, ::-1, :], None, fx=1.20, fy=1.20, interpolation=cv2.INTER_CUBIC)
            gb = _make_western_blot(220, 360, seed=1104, lanes=4)
            gb[15 : 15 + scaled.shape[0], 40 : 40 + scaled.shape[1]] = scaled
            paths.append(_save_png(ga, t / "TP3_a.png"))
            paths.append(_save_png(gb, t / "TP3_b.png"))
            # 4. Real published Nature 2019 FSP1 blot pair
            paths.append(_save_png(rgb[int(ah * 0.320) : int(ah * 0.635), int(aw * 0.417) : int(aw * 0.483)], t / "TP4_a.png"))
            paths.append(_save_png(rgb[int(ah * 0.298) : int(ah * 0.656), int(aw * 0.897) : int(aw * 0.964)], t / "TP4_b.png"))
            # 20 unrelated distractors (10 fluorescence + 10 Western blots) -> 28 panels = 378 pairs
            for i in range(10):
                paths.append(_save_png(_make_fluorescence_field(250, 290, seed=3100 + i), t / f"D_m_{i:02d}.png"))
                paths.append(_save_png(_make_western_blot(190, 300, seed=4100 + i, lanes=4), t / f"D_b_{i:02d}.png"))

            rep_ex = scan_images(paths, t / "ex", mode="auto", split_panels=False, self_check=False, shortlist="off", min_overlap_px=600, make_posters=False, make_html=False)
            rep_idx = scan_images(paths, t / "idx", mode="auto", split_panels=False, self_check=False, shortlist="auto", min_overlap_px=600, make_posters=False, make_html=False)

            self.assertTrue(rep_idx["indexing"]["used"])
            self.assertEqual(rep_idx["indexing"]["pairs_total"], 378)
            self.assertGreaterEqual(rep_idx["indexing"]["reduction_ratio"], 4.0)

            keys_ex = {(*sorted((m["label_a"], m["label_b"])), m["tier"]) for m in rep_ex["matches"]}
            keys_idx = {(*sorted((m["label_a"], m["label_b"])), m["tier"]) for m in rep_idx["matches"]}
            expected = {
                ("TP1_a.png", "TP1_b.png", "HIGH"),
                ("TP2_a.png", "TP2_b.png", "HIGH"),
                ("TP3_a.png", "TP3_b.png", "HIGH"),
                ("TP4_a.png", "TP4_b.png", "HIGH"),
            }
            self.assertEqual(keys_idx, expected, f"Indexed mismatch: {keys_idx}")
            self.assertEqual(keys_ex, expected, f"Exhaustive mismatch: {keys_ex}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
