"""Safe local & Airlock Browser paper intake into NoFake's workspace/inbox/.

Strictly reads ONLY verified files from airlock-browser/clean_downloads/ or explicit
caller-provided local paths. Never touches any restricted airlock configuration files.

reuse-checked: airlock-browser/host/airlock.py - host sanitizer; this module only reads clean_downloads/ outputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import fnmatch
import json
from pathlib import Path
import re
import shutil
from typing import Iterable

from .image_extract import sha256_file

DEFAULT_AIRLOCK_DOWNLOADS = Path(r"G:\0.work\_Projects\airlock-browser\clean_downloads")

_WIN_RESERVED = {
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_slug(raw: str) -> str:
    """Validate and normalize a paper folder slug safely for Windows paths."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._-")
    if not slug:
        raise ValueError(f"Invalid empty paper slug from {raw!r}")
    base = slug.split(".", 1)[0].upper()
    if base in _WIN_RESERVED:
        raise ValueError(f"Reserved Windows device name not allowed as slug: {raw!r}")
    return slug


_IGNORED_AIRLOCK_NAMES = {"airlock_log.jsonl", "desktop.ini", "thumbs.db"}
_IGNORED_AIRLOCK_EXTS = {".jsonl", ".log", ".tmp", ".part"}


def list_airlock_files(airlock_dir: Path | None = None) -> list[dict]:
    """List verified clean downloads available in airlock-browser/clean_downloads/."""
    base = Path(airlock_dir) if airlock_dir is not None else DEFAULT_AIRLOCK_DOWNLOADS
    if not base.is_dir():
        return []
    rows = []
    for item in sorted(base.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not item.is_file():
            continue
        if item.name.startswith(".") or item.name.lower() in _IGNORED_AIRLOCK_NAMES or item.suffix.lower() in _IGNORED_AIRLOCK_EXTS:
            continue
        st = item.stat()
        rows.append(
            {
                "name": item.name,
                "path": str(item.resolve()),
                "size_bytes": int(st.st_size),
                "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "ext": item.suffix.lower(),
            }
        )
    return rows


def resolve_airlock_matches(patterns: Iterable[str], airlock_dir: Path | None = None) -> list[Path]:
    """Match filename or glob patterns strictly inside airlock clean_downloads/."""
    base = (Path(airlock_dir) if airlock_dir is not None else DEFAULT_AIRLOCK_DOWNLOADS).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"Airlock clean_downloads folder not found: {base}")
    available = [
        p for p in sorted(base.iterdir())
        if p.is_file()
        and not p.name.startswith(".")
        and p.name.lower() not in _IGNORED_AIRLOCK_NAMES
        and p.suffix.lower() not in _IGNORED_AIRLOCK_EXTS
    ]
    matched: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        pat_low = pat.lower()
        hits = [
            p for p in available
            if p.name.lower() == pat_low
            or fnmatch.fnmatch(p.name.lower(), pat_low)
            or (pat_low in p.name.lower() and "*" not in pat and "?" not in pat)
        ]
        if not hits:
            raise FileNotFoundError(f"No file matching {pat!r} in {base}")
        for h in hits:
            r = h.resolve()
            if not r.is_relative_to(base):
                raise ValueError(f"Path escaped clean_downloads boundary: {r}")
            if r not in seen:
                seen.add(r)
                matched.append(r)
    return matched


def intake_paper(
    slug: str,
    workspace: Path,
    *,
    files: Iterable[Path] = (),
    airlock_patterns: Iterable[str] = (),
    airlock_dir: Path | None = None,
    doi: str = "",
) -> dict:
    """Copy local and/or Airlock clean_downloads files into workspace/inbox/<slug>/."""
    safe_slug = sanitize_slug(slug)
    ws = Path(workspace).resolve()
    dest_dir = ws / "inbox" / safe_slug
    dest_dir.mkdir(parents=True, exist_ok=True)

    sources: list[tuple[Path, str]] = []
    for raw in files:
        p = Path(raw).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Input file not found: {p}")
        sources.append((p, "local"))
    if airlock_patterns:
        for p in resolve_airlock_matches(airlock_patterns, airlock_dir=airlock_dir):
            sources.append((p, "airlock_clean_downloads"))

    if not sources:
        raise ValueError("Provide at least one --files path or --from-airlock pattern.")

    copied = []
    for src, origin in sources:
        digest = sha256_file(src)
        target = dest_dir / src.name
        status = "copied"
        if target.exists():
            if sha256_file(target) == digest:
                status = "unchanged"
            else:
                stem, suf = src.stem, src.suffix
                idx = 2
                while (dest_dir / f"{stem}_{idx}{suf}").exists():
                    idx += 1
                target = dest_dir / f"{stem}_{idx}{suf}"
                shutil.copy2(src, target)
                status = "copied_renamed"
        else:
            shutil.copy2(src, target)
        copied.append(
            {
                "name": target.name,
                "dest_path": str(target),
                "source_path": str(src),
                "origin": origin,
                "sha256": digest,
                "size_bytes": int(target.stat().st_size),
                "status": status,
            }
        )

    meta_path = dest_dir / "intake_meta.json"
    existing_files = []
    if meta_path.is_file():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            existing_files = old.get("files", [])
        except Exception:
            existing_files = []

    by_dest = {entry["dest_path"]: entry for entry in existing_files if "dest_path" in entry}
    for entry in copied:
        by_dest[entry["dest_path"]] = entry

    meta = {
        "slug": safe_slug,
        "doi": doi.strip(),
        "inbox_dir": str(dest_dir),
        "updated_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": list(by_dest.values()),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
