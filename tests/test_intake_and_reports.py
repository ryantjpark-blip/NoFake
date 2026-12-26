"""Tests for Airlock Browser intake, unified English reporting, and one-command full audit."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nofake_ext.airlock_intake import intake_paper, list_airlock_files, sanitize_slug  # noqa: E402
from nofake_ext.english_report import build_english_report  # noqa: E402


class TestIntakeAndReports(unittest.TestCase):
    def test_sanitize_slug_blocks_windows_reserved_names(self) -> None:
        self.assertEqual(sanitize_slug("Nature 2022 / PEN2"), "Nature_2022_PEN2")
        for bad in ("CON", "nul", "NUL.1.pdf", "COM1", "LPT9.txt", "   "):
            with self.assertRaises(ValueError):
                sanitize_slug(bad)

    def test_airlock_intake_copy_dedupe_and_collision(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nf-intake-") as tmp:
            t = Path(tmp)
            mock_airlock = t / "clean_downloads"
            mock_airlock.mkdir()
            pdf1 = mock_airlock / "2026_Biotech_Paper.pdf"
            pdf1.write_bytes(b"%PDF-1.4\nhello paper bytes\n")
            (mock_airlock / "airlock_log.jsonl").write_text('{"event":"ok"}\n', encoding="utf-8")
            sup1 = t / "table_s1.csv"
            sup1.write_text("id,a,b\n1,10,20\n", encoding="utf-8")

            listed = list_airlock_files(mock_airlock)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["name"], "2026_Biotech_Paper.pdf")

            ws = t / "workspace"
            meta = intake_paper(
                "biotech-2026",
                ws,
                files=[sup1],
                airlock_patterns=["*Biotech*"],
                airlock_dir=mock_airlock,
                doi="10.1000/test-doi",
            )
            self.assertEqual(len(meta["files"]), 2)
            self.assertEqual(meta["doi"], "10.1000/test-doi")
            self.assertTrue((ws / "inbox" / "biotech-2026" / "intake_meta.json").is_file())
            # Original clean_downloads file stays untouched
            self.assertTrue(pdf1.is_file())

            # Re-intaking same bytes should record unchanged without duplicating
            meta2 = intake_paper("biotech-2026", ws, airlock_patterns=["2026_Biotech_Paper.pdf"], airlock_dir=mock_airlock)
            self.assertEqual(len(meta2["files"]), 2)
            statuses = {Path(f["dest_path"]).name: f["status"] for f in meta2["files"]}
            self.assertEqual(statuses["2026_Biotech_Paper.pdf"], "unchanged")

            # Changing content with same filename disambiguates rather than clobbering
            pdf1.write_bytes(b"%PDF-1.4\nupdated version bytes\n")
            meta3 = intake_paper("biotech-2026", ws, airlock_patterns=["2026_Biotech_Paper.pdf"], airlock_dir=mock_airlock)
            self.assertEqual(len(meta3["files"]), 3)

    def test_english_report_on_real_demo_output(self) -> None:
        demo_results = ROOT / "workspace" / "demo" / "results"
        if not demo_results.is_dir():
            self.skipTest("workspace/demo/results not initialized")
        with tempfile.TemporaryDirectory(prefix="nf-rep-") as tmp:
            out = Path(tmp) / "en_report"
            summary = build_english_report(num_run_dir=demo_results, out_dir=out)
            md = Path(summary["md_path"]).read_text(encoding="utf-8")
            html_txt = Path(summary["html_path"]).read_text(encoding="utf-8")
            self.assertGreaterEqual(len(summary["numerical"]["numerical_leads"]), 4)
            self.assertGreaterEqual(len(summary["numerical"]["rng_leads"]), 1)
            self.assertIn("numpy_legacy.normal", md)
            self.assertIn("y = x + 0.375", md)
            self.assertIn("Panel-A", md)
            self.assertIn("<!doctype html>", html_txt)

    def test_cli_subcommand_help_fast(self) -> None:
        """Fast smoke-check that all four vault CLI subcommands dispatch cleanly without heavy imports."""
        for subcmd in ("images", "intake", "report", "audit"):
            res = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(ROOT / "nofake.py"), subcmd, "--help"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{subcmd} --help failed: {res.stderr}")
            self.assertIn("usage:", res.stdout.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
