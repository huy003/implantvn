# A10-01 DONE — Windows & QA Scripts (`wp/A10-01`)
- Branch: `wp/A10-01` · Model tier: `flash` (Hydrogen role) · Dependencies added: none.
- Verification level: `synthetic/unit` (Windows `.ps1`/`.bat` syntax checked, not yet executed on Windows workstation).
- Created: `scripts/setup_windows.ps1`, `scripts/run_tests_windows.bat`, `scripts/collect_logs.py`, `scripts/make_snapshot.py`, `tests/test_collect_logs.py`.
- `.gitignore`: `inbox/` and `logs/` already present in `main` (preserved unchanged).
- Key checks: `collect_logs.py` enforces strict PHI/cases denylist (`cases/` at any depth, `.dcm`/`.dicom`/`.stl`/`.ply`/`.obj`/`.nii`/`.nii.gz`/`.nrrd`/`.nhdr`/`.mha`/`.mhd`/raster images case-insensitive), sanitizes home/user paths, supports `--dry-run`; `make_snapshot.py` runs `git archive` and outputs SHA-256.
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A10-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest output (last line): `89 passed in 3.94s`
- TIẾP: Lead review wp/A10-01
