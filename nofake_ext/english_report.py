"""Unified English audit report generator and one-command paper audit runner.

Reads NoFake's structured run outputs (run.json, coverage.json, hits.jsonl,
rng_hits.jsonl, audit.jsonl) plus image_audit.json directly—no brittle scraping
of Chinese markdown—and emits clean English Markdown + self-contained HTML summaries.

reuse-checked: 调查流程/数值核查/review.py - emits Chinese per-job review pages; this reads the same JSON artifacts into unified English summaries.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
import subprocess
import sys

TABLE_EXTS = {".xlsx", ".xls", ".xlsm", ".csv", ".tsv"}
IMAGE_OR_PDF_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _format_rule(kind: str, a: float, b: float) -> str:
    if kind == "copy":
        return "y = x"
    if kind == "shift":
        sign = "+" if b >= 0 else "-"
        return f"y = x {sign} {abs(b):g}"
    if kind == "scale":
        return f"y = {a:g} × x"
    sign = "+" if b >= 0 else "-"
    return f"y = {a:g} × x {sign} {abs(b):g}"


def _locate_run_dir(path: Path) -> Path:
    p = Path(path).resolve()
    if (p / "run.json").is_file():
        return p
    runs = sorted(p.glob("run-*"), key=lambda d: d.stat().st_mtime, reverse=True)
    for r in runs:
        if (r / "run.json").is_file():
            return r
    raise FileNotFoundError(f"No run.json found in {p} or its run-* subfolders.")


def collect_numerical_summary(run_dir: Path) -> dict:
    """Parse structured NoFake numerical & PRNG outputs into a clean English dict."""
    run_dir = _locate_run_dir(run_dir)
    run_data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    jobs_root = run_dir.parent / "jobs"

    papers = []
    for p in run_data.get("papers", []):
        files = []
        for f in p.get("files", []):
            files.append(
                {
                    "name": Path(f["path"]).name,
                    "path": f["path"],
                    "sha256": f.get("sha256", "")[:12],
                    "sheets": [s.get("name", "") for s in f.get("sheets", [])],
                }
            )
        papers.append({"id": p.get("id", ""), "doi": p.get("doi", ""), "files": files, "gaps": p.get("gaps", [])})

    job_rows = []
    numerical_leads = []
    rng_leads = []
    panel_audits = []
    total_gaps = 0

    for j in run_data.get("jobs", []):
        folder = jobs_root / j["folder"]
        label = " × ".join(j.get("papers", []))
        cov_path = folder / "coverage.json"
        cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.is_file() else {}
        pair_lookup = {}
        for chk in cov.get("checks", []):
            pid = chk.get("pair_id")
            if pid:
                pair_lookup[pid] = (chk.get("left", {}), chk.get("right", {}))

        gaps_list = cov.get("gaps", [])
        total_gaps += len(gaps_list)

        hits = _read_jsonl(folder / "hits.jsonl")
        for h in hits:
            left_meta, right_meta = pair_lookup.get(h.get("pair_id", ""), ({}, {}))
            left_loc = f"{left_meta.get('paper', '')}:{Path(left_meta.get('path', '')).name}!{left_meta.get('sheet', '')}!{':'.join(h.get('left', []))}"
            right_loc = f"{right_meta.get('paper', '')}:{Path(right_meta.get('path', '')).name}!{right_meta.get('sheet', '')}!{':'.join(h.get('right', []))}"
            numerical_leads.append(
                {
                    "job": label,
                    "id": h.get("id", ""),
                    "kind": h.get("kind", ""),
                    "mode": h.get("mode", ""),
                    "rule": _format_rule(h.get("kind", ""), float(h.get("a", 1.0)), float(h.get("b", 0.0))),
                    "left": left_loc.strip(":!"),
                    "right": right_loc.strip(":!"),
                    "hits": int(h.get("hits", 0)),
                    "valid": int(h.get("valid", 0)),
                    "longest": int(h.get("longest", 0)),
                    "max_abs_hit_error": float(h.get("max_abs_hit_error", 0.0)),
                }
            )

        for r in _read_jsonl(folder / "rng_hits.jsonl"):
            src = r.get("source", {})
            rule = r.get("rule", {})
            rule_str = f"round({rule.get('a', 0):g} + {rule.get('b', 1):g}×Z, step={rule.get('step', '')})" if rule else ""
            rng_leads.append(
                {
                    "job": label,
                    "id": r.get("id", ""),
                    "category": r.get("category", ""),
                    "location": f"{src.get('paper', '')}:{Path(src.get('path', '')).name}!{src.get('sheet', '')}!{':'.join(src.get('vector', []))}",
                    "stream": r.get("stream", ""),
                    "seed": r.get("seed"),
                    "draws": f"{r.get('start')}-{r.get('end')}",
                    "hits": int(r.get("hits", 0)),
                    "valid": int(r.get("valid", 0)),
                    "score": round(float(r.get("score", 0.0)), 2),
                    "rule": rule_str,
                }
            )

        for a in _read_jsonl(folder / "audit.jsonl"):
            kind = a.get("kind", "")
            data = a.get("data", {})
            if kind == "panel":
                mapping = data.get("mapping", {})
                panel_audits.append(
                    {
                        "job": label,
                        "id": a.get("id", ""),
                        "kind": "panel_legend",
                        "state": a.get("state", ""),
                        "detail": f"Panel `{data.get('id', '')}`: observed series map in order `{mapping.get('order')}` (stated={mapping.get('stated')}, ambiguous={mapping.get('ambiguous')})",
                    }
                )
            elif kind == "verify":
                panel_audits.append(
                    {
                        "job": label,
                        "id": a.get("id", ""),
                        "kind": "locked_replay",
                        "state": a.get("state", ""),
                        "detail": f"Replayed y = {data.get('a')}×x + {data.get('b')} on {data.get('x', {}).get('range')} ↔ {data.get('y', {}).get('range')}: exact {data.get('exact')}/{data.get('valid')} (mismatches: {data.get('mismatch')})",
                    }
                )
            elif kind == "permutation":
                panel_audits.append(
                    {
                        "job": label,
                        "id": a.get("id", ""),
                        "kind": "reordered_match",
                        "state": a.get("state", ""),
                        "detail": f"Order-independent match y = {data.get('a')}×x + {data.get('b')}: {data.get('matched')}/{data.get('valid', [0])[0]} values",
                    }
                )

        job_rows.append(
            {
                "job": label,
                "single": bool(j.get("single")),
                "searched": int(j.get("searched", 0)),
                "effective": int(j.get("effective", 0)),
                "kinds": j.get("kinds", {}),
                "rng_hits": j.get("rng"),
                "formulas": j.get("formulas"),
                "gaps": int(j.get("gaps", 0)),
            }
        )

    return {
        "run_dir": str(run_dir),
        "python": run_data.get("engine", {}).get("python", ""),
        "papers": papers,
        "jobs": job_rows,
        "total_gaps": total_gaps,
        "numerical_leads": numerical_leads,
        "rng_leads": rng_leads,
        "panel_audits": panel_audits,
    }


def build_english_report(
    *,
    num_run_dir: Path | None = None,
    image_audit_json: Path | None = None,
    out_dir: Path,
    title: str = "NoFake Paper Integrity Audit (English Summary)",
) -> dict:
    """Build unified English Markdown + HTML summary from numerical and/or image results."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    num_data = collect_numerical_summary(num_run_dir) if num_run_dir is not None else None
    img_data = json.loads(Path(image_audit_json).read_text(encoding="utf-8")) if image_audit_json is not None else None

    md_lines = [f"# {title}", ""]
    md_lines.append(
        "> Every item below is a reproducible **lead**, not proof of misconduct. Confirm against original scans, experimental design, shared controls, and published corrigenda."
    )
    md_lines.append("")

    # Executive counts
    md_lines.append("## Summary")
    md_lines.append("")
    if num_data:
        md_lines.append(
            f"- **Spreadsheet & PRNG screening:** `{len(num_data['papers'])}` paper(s), `{len(num_data['numerical_leads'])}` table-pattern lead(s), `{len(num_data['rng_leads'])}` PRNG sequence lead(s), `{len(num_data['panel_audits'])}` panel/replay check(s), `{num_data['total_gaps']}` coverage gap(s)."
        )
    else:
        md_lines.append("- **Spreadsheet & PRNG screening:** Not run (no source tables provided).")
    if img_data:
        ic = img_data["counts"]
        md_lines.append(
            f"- **Image duplication screening:** `{ic['panels']}` panel(s) (`{ic['pairs_checked']}` cross-panel pairs + `{ic['self_checked']}` intra-panel checks), `{ic['matches_total']}` verified overlap lead(s) (`{ic['matches_high']}` HIGH, `{ic['matches_review']}` REVIEW) in `{img_data['elapsed_seconds']} s`."
        )
    else:
        md_lines.append("- **Image duplication screening:** Not run (no PDFs/images provided).")
    md_lines.append("")

    if num_data:
        md_lines += ["## 1. Spreadsheet & Source-Data Leads", ""]
        if num_data["numerical_leads"]:
            md_lines += [
                "| Scope | Kind | Rule | Source Range | Target Range | Matches | Longest Run | Max Hit Err |",
                "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
            ]
            for row in num_data["numerical_leads"]:
                md_lines.append(
                    f"| {row['job']} | `{row['kind']}` ({row['mode']}) | `{row['rule']}` | `{row['left']}` | `{row['right']}` | "
                    f"{row['hits']}/{row['valid']} | {row['longest']} | {row['max_abs_hit_error']:.2e} |"
                )
            md_lines.append("")
        else:
            md_lines += ["No spreadsheet shift, scale, copy, or affine manipulation leads found in the scanned ranges.", ""]

        md_lines += ["## 2. Computer-Generated (PRNG) Sequence Leads", ""]
        if num_data["rng_leads"]:
            md_lines += [
                "| ID | Category | Location | PRNG Stream | Seed | Draws | Matches | Rule | Score |",
                "| --- | --- | --- | --- | ---: | --- | ---: | --- | ---: |",
            ]
            for row in num_data["rng_leads"]:
                md_lines.append(
                    f"| `{row['id']}` | `{row['category']}` | `{row['location']}` | `{row['stream']}` | {row['seed']} | "
                    f"{row['draws']} | {row['hits']}/{row['valid']} | `{row['rule']}` | {row['score']} |"
                )
            md_lines.append("")
        else:
            md_lines += ["No synthetic PRNG sequence matches found.", ""]

        if num_data["panel_audits"]:
            md_lines += ["## 3. Chart, Legend & Locked Replay Checks", ""]
            for pa in num_data["panel_audits"]:
                md_lines.append(f"- **[{pa['kind']}]** (`{pa['job']}`, `{pa['id']}`): {pa['detail']}")
            md_lines.append("")

    if img_data:
        md_lines += ["## 4. Image Duplication Leads", ""]
        if img_data["matches"]:
            md_lines += [
                "| ID | Tier | Engine | Panel A | Panel B | Transform | Overlap (px / %A / %B) | Held-out r | Grad r | Neg-Ctrl r | Channels |",
                "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
            ]
            for m in img_data["matches"]:
                tf = f"{'flipX + ' if m['flip_x'] else ''}{m['angle_deg']}°, {m['scale']}×, ({m['dx']}, {m['dy']})"
                ov = f"{m['overlap_px']} ({m['overlap_pct_a']}% / {m['overlap_pct_b']}%)"
                ch = ", ".join(f"{k}:{v:.3f}" for k, v in m["channel_r"].items()) or "gray"
                md_lines.append(
                    f"| `{m['match_id']}` | **{m['tier']}** | `{m['engine']}` | {m['label_a']} | {m['label_b']} | "
                    f"{tf} | {ov} | {m['heldout_r']:.4f} | {m['heldout_grad_r']:.4f} | {m['neg_control_r']:.4f} | {ch} |"
                )
            md_lines.append("")
        else:
            md_lines += ["No verified pixel overlaps cleared the held-out and negative-control gates.", ""]

    md_path = out_dir / "audit_summary_en.md"
    json_path = out_dir / "audit_summary_en.json"
    html_path = out_dir / "audit_summary_en.html"

    summary_obj = {
        "schema": "nofake_english_summary_v1",
        "title": title,
        "numerical": num_data,
        "images": img_data,
        "md_path": str(md_path),
        "html_path": str(html_path),
    }
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(_render_unified_html(summary_obj, out_dir), encoding="utf-8")
    return summary_obj


def _render_unified_html(summary: dict, out_dir: Path) -> str:
    num = summary.get("numerical")
    img = summary.get("images")

    sections = []
    if num:
        rows = "".join(
            f"<tr><td>{html.escape(r['job'])}</td><td><code>{html.escape(r['kind'])}</code></td>"
            f"<td><code>{html.escape(r['rule'])}</code></td><td><code>{html.escape(r['left'])}</code></td>"
            f"<td><code>{html.escape(r['right'])}</code></td><td>{r['hits']}/{r['valid']}</td>"
            f"<td>{r['longest']}</td><td>{r['max_abs_hit_error']:.2e}</td></tr>"
            for r in num["numerical_leads"]
        )
        tbl = (
            f"<table><thead><tr><th>Scope</th><th>Kind</th><th>Rule</th><th>Source</th><th>Target</th>"
            f"<th>Matches</th><th>Longest</th><th>Max Err</th></tr></thead><tbody>{rows}</tbody></table>"
            if rows
            else '<p class="muted">No table-manipulation leads found.</p>'
        )
        rng_rows = "".join(
            f"<tr><td><code>{html.escape(r['id'])}</code></td><td>{html.escape(r['category'])}</td>"
            f"<td><code>{html.escape(r['location'])}</code></td><td><code>{html.escape(r['stream'])}</code></td>"
            f"<td>{r['seed']}</td><td>{html.escape(r['draws'])}</td><td>{r['hits']}/{r['valid']}</td>"
            f"<td>{r['score']}</td></tr>"
            for r in num["rng_leads"]
        )
        rng_tbl = (
            f"<table><thead><tr><th>ID</th><th>Category</th><th>Location</th><th>Stream</th>"
            f"<th>Seed</th><th>Draws</th><th>Matches</th><th>Score</th></tr></thead><tbody>{rng_rows}</tbody></table>"
            if rng_rows
            else '<p class="muted">No synthetic PRNG leads found.</p>'
        )
        sections.append(f"<section><h2>Spreadsheet &amp; Source-Data Leads</h2>{tbl}</section>")
        sections.append(f"<section><h2>PRNG / Synthetic Sequence Leads</h2>{rng_tbl}</section>")

    if img:
        cards = []
        for m in img["matches"]:
            poster_html = ""
            if m.get("poster_path"):
                try:
                    rel = Path(m["poster_path"]).relative_to(out_dir).as_posix()
                except ValueError:
                    rel = Path(m["poster_path"]).as_uri()
                poster_html = f'<a href="{html.escape(rel)}" target="_blank"><img src="{html.escape(rel)}" alt="{html.escape(m["match_id"])}"></a>'
            cards.append(
                f"<div class='card'><div class='card-top'><strong>{html.escape(m['match_id'])} [{html.escape(m['tier'])}]</strong>"
                f"<span>{html.escape(m['label_a'])} ↔ {html.escape(m['label_b'])}</span>"
                f"<span>held-out r={m['heldout_r']:.4f}, grad r={m['heldout_grad_r']:.4f}, neg-ctrl r={m['neg_control_r']:.4f}</span></div>"
                f"{poster_html}</div>"
            )
        img_body = "\n".join(cards) if cards else '<p class="muted">No verified image overlaps found.</p>'
        sections.append(f"<section><h2>Image Duplication Leads</h2>{img_body}</section>")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(summary['title'])}</title>
<style>
:root {{ --bg:#f8fafc; --surface:#fff; --ink:#0f172a; --muted:#475569; --border:#e2e8f0; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:28px; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--ink); }}
main {{ max-width:1400px; margin:0 auto; display:grid; gap:20px; }}
section {{ background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:18px; }}
h1 {{ margin:0 0 6px; font-size:22px; }}
h2 {{ margin:0 0 12px; font-size:17px; }}
.muted {{ color:var(--muted); }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); font-variant-numeric:tabular-nums; }}
th {{ background:var(--bg); color:var(--muted); font-weight:600; }}
code {{ font-family:ui-monospace,Consolas,monospace; font-size:12px; }}
.card {{ border:1px solid var(--border); border-radius:8px; padding:12px; margin-bottom:12px; }}
.card-top {{ display:flex; flex-wrap:wrap; gap:12px; justify-content:space-between; margin-bottom:10px; }}
.card img {{ width:100%; height:auto; border-radius:6px; border:1px solid var(--border); display:block; }}
</style>
</head>
<body>
<main>
  <header>
    <h1>{html.escape(summary['title'])}</h1>
    <p class="muted">Reproducible forensic leads only. Verify against original scans, experimental design, and published corrections.</p>
  </header>
  {"".join(sections)}
</main>
</body>
</html>
"""


def run_full_audit(
    target_dir: Path,
    out_dir: Path,
    *,
    root_dir: Path,
    image_mode: str = "auto",
    split_panels: bool = True,
    render_pages: bool = False,
    render_dpi: int = 200,
    self_check: bool = True,
    shortlist: str = "auto",
    fresh: bool = False,
) -> dict:
    """Run numerical (if tables exist) + image forensics (if PDFs/images exist) + English report."""
    from .image_forensics import scan_images

    target = Path(target_dir).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Audit target not found: {target}")
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    all_files = [target] if target.is_file() else [p for p in sorted(target.rglob("*")) if p.is_file()]
    has_tables = any(p.suffix.lower() in TABLE_EXTS for p in all_files)
    has_visuals = any(p.suffix.lower() in IMAGE_OR_PDF_EXTS for p in all_files)

    num_run_dir: Path | None = None
    num_exit: int | None = None
    if has_tables:
        # Upstream batch.py --init expects one subfolder per paper inside inbox_root
        inbox_root = target
        if target.is_dir() and any(p.is_file() and p.suffix.lower() in TABLE_EXTS for p in target.iterdir()):
            # Single-paper folder passed directly: wrap in a staged inbox pointer manifest via parent
            stage_root = out / "_num_inbox"
            paper_sub = stage_root / target.name
            paper_sub.mkdir(parents=True, exist_ok=True)
            for tf in all_files:
                if tf.suffix.lower() in TABLE_EXTS:
                    dst = paper_sub / tf.name
                    if not dst.exists():
                        dst.write_bytes(tf.read_bytes())
            inbox_root = stage_root
        manifest_path = out / "manifest.json"
        num_out = out / "numerical"
        batch_py = Path(root_dir) / "调查流程" / "数值核查" / "batch.py"
        py = [sys.executable, "-B", "-X", "utf8"]
        init_res = subprocess.run(py + [str(batch_py), str(manifest_path), "--init", str(inbox_root)], check=False)
        if init_res.returncode != 0 or not manifest_path.is_file():
            raise RuntimeError(f"Failed to initialize numerical manifest (exit {init_res.returncode}).")
        cmd = py + [str(batch_py), str(manifest_path), "--out", str(num_out)]
        if fresh:
            cmd.append("--fresh")
        scan_res = subprocess.run(cmd, check=False)
        num_exit = scan_res.returncode
        # Exit 0 or Exit 2 (with a new run folder) are valid completed runs in NoFake
        num_run_dir = _locate_run_dir(num_out)

    img_json: Path | None = None
    img_report: dict | None = None
    if has_visuals:
        img_out = out / "images"
        img_report = scan_images(
            [target],
            img_out,
            mode=image_mode,
            split_panels=split_panels,
            render_pages=render_pages,
            render_dpi=render_dpi,
            self_check=self_check,
            shortlist=shortlist,
        )
        img_json = Path(img_report["json_path"])

    summary = build_english_report(
        num_run_dir=num_run_dir,
        image_audit_json=img_json,
        out_dir=out,
        title=f"NoFake Audit Summary — {target.name}",
    )
    summary["numerical_exit_code"] = num_exit
    return summary
