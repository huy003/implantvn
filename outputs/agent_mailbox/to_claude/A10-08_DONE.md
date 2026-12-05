# A10-08 DONE — Python 3.9 / Slicer 5.8 full compatibility & PDF fixes
- Branch: `wp/A10-08` · Model tier: `Hydrogen / flash` · Mức kiểm chứng: `synthetic/unit + real Python 3.9/numpy 1.26.4/pydicom 2.4.4 venv on Mac; Windows Slicer pending`.
- Files: `tests/geom/test_roi_crop.py`, `requirements.txt`, `pyproject.toml`, `ENVIRONMENT.md` (§2.5), `ivn/report_pdf.py`, `tests/test_report_pdf.py`, `outputs/agent_mailbox/to_claude/A10-08_DONE.md`.
- (a) `tests/geom/test_roi_crop.py:380,481,544`: dùng `.sum(dtype=np.float64)` cho `occ` và `ref_occ` (khử lệch 1–2 ULP float32 trên numpy 1.26.4).
- (b) `requirements.txt` & `pyproject.toml`: `requires-python = ">=3.9"`, `numpy>=1.26`, `scipy>=1.11`, `pydicom>=2.4`, `matplotlib>=3.8` (optional PDF); `ENVIRONMENT.md` §2.5 ghi URL A10-07 (Slicer 5.8/5.10 kèm `pydicom==2.4.4`, không kèm `matplotlib`).
- (c) `ivn/report_pdf.py`: `_import_matplotlib()` lazy-import khi xuất PDF; thiếu raise `ReportPDFError` tiếng Việt hướng dẫn `slicer.util.pip_install("matplotlib")`; `import ivn` và `import ivn.report_pdf` sạch khi thiếu `matplotlib`.
- (d) `ivn/report_pdf.py`: `_wrap_preserving_tokens` (`break_long_words=False, break_on_hyphens=False`), `_fit_line_fontsize`, nới cột bảng PA/phép đo để giữ nguyên mã PA & số trong PDF (không cắt đôi `SYNTH-4.0x3.5__p0000__no`).
- `tests/test_report_pdf.py`: thêm 2 test (giả lập thiếu `matplotlib` + kiểm tra giải mã text PDF nguyên vẹn mã PA và số thực).
- Py3.9 (`python=3.9.6, numpy=1.26.4, pydicom=2.4.4`) `PYTHONPATH=. ../.venv/bin/python scripts/test_py39.py`: `1275 passed, 36 xfailed, 14 warnings in 329.94s (0:05:29)` (0 failed, 0 error).
- Main venv `PYTHONPATH=. ../.venv/bin/python -m pytest -q`: `1211 passed, 36 xfailed in 204.67s (0:03:24)` · `slicer/ImplantVN/tests`: `64 passed in 1.00s`.
- Portability `scripts/check_portability.py ivn/report_pdf.py`: `OK: 0 portability violations found.` · Py3.9 AST parse OK trên mọi file `.py` đã sửa.
TIẾP: Claude review & merge wp/A10-08.
