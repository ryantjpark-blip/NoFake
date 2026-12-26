"""Slow-tier scale & end-to-end integration tests for NoFake (run via run_tests.py --slow / --all)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from openpyxl import Workbook
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nofake_ext.english_report import run_full_audit  # noqa: E402
from nofake_ext.image_forensics import scan_images  # noqa: E402
from tests.test_image_forensics import _make_fluorescence_field, _make_western_blot, _save_png  # noqa: E402


class TestSlowIntegration(unittest.TestCase):
    def test_large_batch_shortlist_exact_parity(self) -> None:
        """28-panel (378-pair) mixed microscopy+blot batch: dual-track index matches exhaustive 100% with >=4x pair cut."""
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

            rep_ex = scan_images(
                paths, t / "ex", mode="auto", split_panels=False, self_check=False,
                shortlist="off", min_overlap_px=600, make_posters=False, make_html=False,
            )
            rep_idx = scan_images(
                paths, t / "idx", mode="auto", split_panels=False, self_check=False,
                shortlist="auto", min_overlap_px=600, make_posters=False, make_html=False,
            )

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

    def test_full_combined_audit_cli(self) -> None:
        """End-to-end test: one paper folder with BOTH tampered Excel (full PRNG sweep) + duplicated image pair."""
        with tempfile.TemporaryDirectory(prefix="nf-audit-") as tmp:
            t = Path(tmp)
            paper_dir = t / "paper_alpha"
            paper_dir.mkdir()

            wb = Workbook()
            ws = wb.active
            ws.title = "Readings"
            ws.append(["Sample", "Control", "Treated"])
            rng = np.random.default_rng(123)
            vals = np.round(rng.uniform(10.0, 90.0, 24), 4)
            for idx, v in enumerate(vals, 1):
                ws.append([f"S{idx:02d}", float(v), round(float(v * 1.5), 6)])
            wb.save(paper_dir / "source_data.xlsx")
            wb.close()

            big = _make_fluorescence_field(340, 420, seed=909)
            Image.fromarray(big[10:260, 10:280]).save(paper_dir / "fig1a.png")
            Image.fromarray(big[60:310, 90:360]).save(paper_dir / "fig1b.png")

            out_dir = t / "audit_out"
            summary = run_full_audit(paper_dir, out_dir, root_dir=ROOT, split_panels=False, self_check=False)

            self.assertIsNotNone(summary["numerical"])
            self.assertIsNotNone(summary["images"])
            self.assertGreaterEqual(len(summary["numerical"]["numerical_leads"]), 1)
            self.assertEqual(summary["images"]["counts"]["matches_total"], 1)
            self.assertEqual(summary["images"]["matches"][0]["tier"], "HIGH")
            self.assertTrue((out_dir / "audit_summary_en.md").is_file())
            self.assertTrue((out_dir / "audit_summary_en.html").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
