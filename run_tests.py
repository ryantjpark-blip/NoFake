"""Golden Path 4-tier test runner for NoFake (forked vault edition)."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
TOOLS = (ROOT / "../_tools").resolve()
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from test_runner import Suite, run_cli  # noqa: E402

VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV_PY) if VENV_PY.is_file() else sys.executable

SUITES: tuple[Suite, ...] = (
    Suite(
        name="image_forensics",
        cmd=(PY, "-B", "-X", "utf8", str(ROOT / "tests" / "test_image_forensics.py")),
        cwd=ROOT,
        tier="fast",
        cache_inputs=(
            ROOT / "nofake_ext" / "__init__.py",
            ROOT / "nofake_ext" / "image_extract.py",
            ROOT / "nofake_ext" / "image_forensics.py",
            ROOT / "nofake_ext" / "image_index.py",
            ROOT / "nofake_ext" / "evidence_poster.py",
            ROOT / "docs" / "assets" / "fsp1-lane-en.png",
            ROOT / "tests" / "test_image_forensics.py",
        ),
    ),
    Suite(
        name="intake_and_reports",
        cmd=(PY, "-B", "-X", "utf8", str(ROOT / "tests" / "test_intake_and_reports.py")),
        cwd=ROOT,
        tier="fast",
        cache_inputs=(
            ROOT / "nofake.py",
            ROOT / "nofake_ext" / "__init__.py",
            ROOT / "nofake_ext" / "airlock_intake.py",
            ROOT / "nofake_ext" / "english_report.py",
            ROOT / "tests" / "test_intake_and_reports.py",
        ),
    ),
    Suite(
        name="upstream_pubpeer",
        cmd=(PY, "-B", "-X", "utf8", "-m", "unittest", "discover", "-s", str(ROOT / "调查流程" / "PubPeer"), "-v"),
        cwd=ROOT,
        tier="fast",
        cache_inputs=(
            ROOT / "调查流程" / "PubPeer" / "prepare.py",
            ROOT / "调查流程" / "PubPeer" / "reconcile.py",
            ROOT / "调查流程" / "PubPeer" / "test_prepare.py",
            ROOT / "调查流程" / "PubPeer" / "test_reconcile.py",
        ),
    ),
    Suite(
        name="slow_integration",
        cmd=(PY, "-B", "-X", "utf8", str(ROOT / "tests" / "test_slow_integration.py")),
        cwd=ROOT,
        tier="slow",
        cache_inputs=(
            ROOT / "nofake.py",
            ROOT / "nofake_ext" / "__init__.py",
            ROOT / "nofake_ext" / "english_report.py",
            ROOT / "nofake_ext" / "image_extract.py",
            ROOT / "nofake_ext" / "image_forensics.py",
            ROOT / "nofake_ext" / "image_index.py",
            ROOT / "nofake_ext" / "evidence_poster.py",
            ROOT / "docs" / "assets" / "fsp1-lane-en.png",
            ROOT / "tests" / "test_image_forensics.py",
            ROOT / "tests" / "test_slow_integration.py",
        ),
    ),
    Suite(
        name="upstream_full_self_test",
        cmd=(PY, "-B", "-X", "utf8", str(ROOT / "nofake.py"), "test"),
        cwd=ROOT,
        tier="slow",
        cache_inputs=(
            ROOT / "nofake.py",
            ROOT / "scripts" / "demo.py",
            ROOT / "requirements.txt",
        ),
    ),
)

if __name__ == "__main__":
    raise SystemExit(
        run_cli(
            "NoFake",
            SUITES,
            root_dir=ROOT,
            warn_fast_s=10.0,
        )
    )
