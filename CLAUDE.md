# NoFake (Vault Fork)

Local scientific-paper integrity and forensics toolkit (forked from `LagouSage/NoFake` to `ryantjpark-blip/NoFake`). Upstream Chinese spreadsheet/PRNG/PubPeer tools remain intact for clean merges; vault customizations live in `nofake_ext/`, `tests/`, `run_tests.py`, and four additive subcommands in `nofake.py`.

## Interpreter & Tests

Always run with the isolated Python 3.13 environment inside `.venv` (system Python 3.14 does not match the pinned binary stack):

```powershell
$PY = "G:\0.work\_Projects\NoFake\.venv\Scripts\python.exe"
& $PY -B -X utf8 nofake.py check
python -X utf8 G:\0.work\_Projects\NoFake\run_tests.py --fast   # image forensics + intake/reports + PubPeer unit tests
python -X utf8 G:\0.work\_Projects\NoFake\run_tests.py --all    # includes upstream nofake.py test
```

## Vault CLI Commands

- **Stage files from Airlock Browser or local disk:**
  - `nofake.py intake --list-airlock` (reads ONLY `G:\0.work\_Projects\airlock-browser\clean_downloads\`)
  - `nofake.py intake <paper-slug> --from-airlock "*pattern*" --files extra.xlsx --doi "10.xxxx/..."`
- **Deterministic image duplication audit (PDFs, microscopy, Western blots):**
  - `nofake.py images <file-or-dir...> --out workspace/results/<slug>/images [--mode auto|keypoint|blot|all] [--exhaustive|--shortlist]`
  - Extracts native PDF images (respecting page rotation) + splits multi-panel composites, masks borders/text/scale bars, auto-engages the dual-track global shortlist index (`nofake_ext/image_index.py`: 4-DOF SIFT FLANN Hough voting + multi-scale high-pass blot SGEMM) above 24 panels for PI-scale batches, runs `SIFT + flipped O(2) RANSAC` + intra-panel copy-move + multi-scale high-pass `dense_blot` matching, verifies every lead on spatially disjoint held-out pixels (`heldout_r`, `heldout_grad_r`, `heldout_hp_r`, active RGB channels, shifted negative-control baseline), and outputs `image_audit.{json,md}`, `image_audit_report.html`, and side-by-side PNG evidence posters.
- **Unified English summary from any numerical run and/or image scan:**
  - `nofake.py report --run-dir <run-or-results-dir> --images <image_audit.json> --out <out-dir>`
- **One-command full audit (tables + PDFs/images -> unified English Markdown + HTML):**
  - `nofake.py audit workspace/inbox/<paper-slug> --out workspace/results/<paper-slug>`

## Guardrails

- Keep all papers, spreadsheets, scripts, posters, and drafts inside git-ignored `workspace/`. Never auto-post to PubPeer.
- Every flagged numerical or visual match is a **lead**, not proof of misconduct—verify against original scans, experimental design, shared controls, and published corrigenda.
- Before merging `upstream/main`, run `python -I -X utf8 G:\0.work\_Projects\_tools\supply_chain_check.py vet G:\0.work\_Projects\NoFake` and `python -X utf8 run_tests.py --all`.
- When used on biotech/pharma papers for investing research (`investing/dd/frameworks/biotech.md`), outputs are study material, never financial advice.
