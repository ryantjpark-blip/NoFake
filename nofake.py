"""NoFake | Local research integrity workflow. Run from the repository root."""

from __future__ import annotations

import argparse
from importlib import import_module, metadata
from pathlib import Path
import subprocess
import sys
import tempfile

from scripts import __version__

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "调查流程" / "数值核查"
DEFAULT_WORK = ROOT / "workspace"
INDEX = """# 科研诚信核查 · 本地案件目录

请把收到的材料放在 inbox/ 。原件和检查结果仅留在此工作区。
示例是合成数据，不作为调查记录。

## 单篇调查

| 日期 | 标识与版本 | 案卷 | 图表与原件覆盖 | 复算及排除 | 缺件 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |

## PI 调查

| 日期 | 范围与身份依据 | 总览 | 篇数和配对覆盖 | 跨篇实证 | 缺件 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
"""


def init_workspace(folder: Path) -> Path:
    """只建缺少的文件夹和索引。再次运行不会覆盖已有记录。"""
    base = folder.resolve()
    if base.is_relative_to(ROOT) and not base.is_relative_to(DEFAULT_WORK):
        raise ValueError("Keep private files in workspace/ or outside the repository.")
    for name in ("inbox", "单篇调查", "PI调查"):
        (base / name).mkdir(parents=True, exist_ok=True)
    index = base / "案件目录.md"
    if not index.exists():
        with index.open("x", encoding="utf-8") as f:
            f.write(INDEX)
    elif not index.is_file():
        raise ValueError("The case index path is not a file.")
    return base


def check() -> int:
    """对照工具自己的依赖清单，实际导入计算库。"""
    modules = {"pillow": "PIL.Image", "scipy": "scipy.stats",
               "lxml": "lxml.etree", "opencv-python-headless": "cv2"}
    issues = 0
    print("Python", sys.version.split()[0])
    for line in (TOOLS / "requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        package, expected = line.split("==")
        try:
            version = metadata.version(package)
            import_module(modules.get(package, package))
        except Exception as exc:
            print(f"FAIL {package}: {exc}")
            issues += 1
            continue
        same = version == expected
        print(f"OK   {package} {version}" if same else f"DIFF {package} {version}, expected {expected}")
        issues += int(not same)
    if issues:
        print("Use a dedicated environment and run python -m pip install -r requirements.txt")
    return int(bool(issues))


def execute(args: argparse.Namespace) -> int:
    if args.command == "init":
        print(init_workspace(args.workspace) / "案件目录.md")
        return 0
    if args.command == "check":
        return check()
    if args.command == "test":
        if check():
            return 1
        from check_annotations import check_files
        from scripts.demo import run_demo

        with tempfile.TemporaryDirectory(prefix="NoFake-") as temp:
            demo = run_demo(Path(temp).resolve(), show_paths=False)
            try:
                sheets = check_files(demo / "rng")
            except AssertionError as exc:
                raise RuntimeError("Workbook verification failed") from exc
            if not sheets or sum(s["marked"] for s in sheets) != 32:
                raise RuntimeError("Expected 32 annotated cells in the example workbook")
        review = TOOLS.parent / "PubPeer"
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest",
                                 "discover", "-s", str(review)])
        if result.returncode:
            return result.returncode
        print("PASS · 环境、合成数据核查、Excel 标注与本地评论核对均已通过")
        return 0
    if args.command == "scan":
        interpreter = [sys.executable, "-B", "-X", "utf8"]
        cmd = interpreter + [str(TOOLS / "batch.py"), str(args.manifest), "--out", str(args.out)]
        if args.fresh:
            cmd.append("--fresh")
        return subprocess.run(cmd).returncode
    if args.command == "demo":
        from scripts.demo import run_demo

        base = init_workspace(args.workspace)
        run_demo(base)
        return 0
    if args.command == "images":
        from nofake_ext.image_forensics import scan_images

        report = scan_images(
            args.inputs,
            args.out,
            mode=args.mode,
            split_panels=not args.no_split,
            render_pages=args.render_pages,
            render_dpi=args.dpi,
            self_check=not args.no_self_check,
            shortlist="off" if args.exhaustive else ("on" if args.shortlist else "auto"),
            min_size=args.min_size,
            min_overlap_px=args.min_overlap_px,
            make_posters=not args.no_posters,
            make_html=not args.no_html,
        )
        c = report["counts"]
        print(
            f"Images scanned: {c['panels']} panels ({c['pairs_checked']} pairs, {c['self_checked']} self) "
            f"-> {c['matches_total']} leads ({c['matches_high']} HIGH, {c['matches_review']} REVIEW) "
            f"in {report['elapsed_seconds']}s"
        )
        print(f"Markdown -> {report['md_path']}")
        if report.get("html_path"):
            print(f"HTML     -> {report['html_path']}")
        return 2 if c["errors"] > 0 else 0
    if args.command == "intake":
        from nofake_ext.airlock_intake import intake_paper, list_airlock_files

        if args.list_airlock:
            rows = list_airlock_files(args.airlock_dir)
            if not rows:
                print("No files found in airlock clean_downloads.")
                return 0
            for r in rows:
                print(f"{r['modified_utc']}  {r['size_bytes']:>10,} B  {r['name']}")
            return 0
        if not args.slug:
            raise ValueError("Provide a paper slug (or pass --list-airlock).")
        base = init_workspace(args.workspace)
        meta = intake_paper(
            args.slug,
            base,
            files=args.files or (),
            airlock_patterns=args.from_airlock or (),
            airlock_dir=args.airlock_dir,
            doi=args.doi or "",
        )
        print(f"Staged {len(meta['files'])} file(s) -> {meta['inbox_dir']}")
        return 0
    if args.command == "report":
        from nofake_ext.english_report import build_english_report

        summary = build_english_report(
            num_run_dir=args.run_dir,
            image_audit_json=args.images,
            out_dir=args.out,
            title=args.title,
        )
        print(f"English Markdown -> {summary['md_path']}")
        print(f"English HTML     -> {summary['html_path']}")
        return 0
    if args.command == "audit":
        from nofake_ext.english_report import run_full_audit

        summary = run_full_audit(
            args.target,
            args.out,
            root_dir=ROOT,
            image_mode=args.mode,
            split_panels=not args.no_split,
            render_pages=args.render_pages,
            render_dpi=args.dpi,
            self_check=not args.no_self_check,
            shortlist="off" if args.exhaustive else ("on" if args.shortlist else "auto"),
            fresh=args.fresh,
        )
        print(f"English Markdown -> {summary['md_path']}")
        print(f"English HTML     -> {summary['html_path']}")
        return 0
    raise ValueError("Unknown command")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"NoFake v{__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("init", "Create a private workspace"),
                            ("demo", "Build two synthetic workbooks and verify the results")):
        part = sub.add_parser(name, help=help_text)
        part.add_argument("--workspace", type=Path, default=DEFAULT_WORK,
                          help="Local folder, defaults to workspace/ beside this script")
    sub.add_parser("check", help="Check versions and import the core packages")
    sub.add_parser("test", help="Check the environment and verify a synthetic review without using your files")
    scan = sub.add_parser("scan", help="Run the full numerical workflow from a reviewed manifest")
    scan.add_argument("manifest", type=Path)
    scan.add_argument("--out", type=Path, required=True)
    scan.add_argument("--fresh", action="store_true")

    img = sub.add_parser("images", help="Run deterministic microscopy/Western-blot image duplication checks")
    img.add_argument("inputs", nargs="+", type=Path, help="PDFs, image files, or folders")
    img.add_argument("--out", type=Path, required=True, help="Output folder for panels, posters, JSON, and HTML")
    img.add_argument("--mode", choices=("auto", "keypoint", "blot", "all"), default="auto")
    img.add_argument("--no-split", action="store_true", help="Disable automatic multi-panel gutter splitting")
    img.add_argument("--render-pages", action="store_true", help="Render PDF pages instead of extracting embedded images")
    img.add_argument("--dpi", type=int, default=200)
    img.add_argument("--no-self-check", action="store_true", help="Skip intra-panel copy-move screening")
    img.add_argument("--exhaustive", action="store_true", help="Force brute-force O(N^2) pair scan on large batches")
    img.add_argument("--shortlist", action="store_true", help="Force dual-track global shortlist index even on small batches")
    img.add_argument("--min-size", type=int, default=48)
    img.add_argument("--min-overlap-px", type=int, default=900)
    img.add_argument("--no-posters", action="store_true")
    img.add_argument("--no-html", action="store_true")

    intake = sub.add_parser("intake", help="Stage local or Airlock Browser clean_downloads files into workspace/inbox/")
    intake.add_argument("slug", nargs="?", help="Paper folder name under workspace/inbox/")
    intake.add_argument("--list-airlock", action="store_true", help="List available files in airlock clean_downloads/")
    intake.add_argument("--from-airlock", action="append", default=[], help="Filename or glob inside airlock clean_downloads/")
    intake.add_argument("--files", nargs="+", type=Path, default=[], help="Local PDF/image/table files to copy")
    intake.add_argument("--airlock-dir", type=Path, default=None, help="Override clean_downloads folder path")
    intake.add_argument("--doi", default="", help="Optional paper DOI recorded in intake_meta.json")
    intake.add_argument("--workspace", type=Path, default=DEFAULT_WORK)

    rep = sub.add_parser("report", help="Generate unified English Markdown and HTML summaries from scan results")
    rep.add_argument("--run-dir", type=Path, default=None, help="NoFake numerical run-* or results folder")
    rep.add_argument("--images", type=Path, default=None, help="Path to image_audit.json")
    rep.add_argument("--out", type=Path, required=True, help="Output folder for English summary")
    rep.add_argument("--title", default="NoFake Paper Integrity Audit (English Summary)")

    aud = sub.add_parser("audit", help="One-command numerical + image forensics audit with English summary")
    aud.add_argument("target", type=Path, help="Paper folder or inbox directory")
    aud.add_argument("--out", type=Path, required=True, help="Output folder")
    aud.add_argument("--mode", choices=("auto", "keypoint", "blot", "all"), default="auto")
    aud.add_argument("--no-split", action="store_true")
    aud.add_argument("--render-pages", action="store_true")
    aud.add_argument("--dpi", type=int, default=200)
    aud.add_argument("--no-self-check", action="store_true")
    aud.add_argument("--exhaustive", action="store_true")
    aud.add_argument("--shortlist", action="store_true")
    aud.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(TOOLS))
    try:
        return execute(args)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"NoFake: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
