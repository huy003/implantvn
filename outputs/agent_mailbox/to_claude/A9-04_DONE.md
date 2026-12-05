# A9-04 DONE — Vỏ 3D Slicer Extension (`slicer/ImplantVN/`, WP-03)

- **Model/Vai:** `flash` (Hydrogen role), nhánh `wp/A9-04`
- **File tạo mới:** `slicer/ImplantVN/CMakeLists.txt`, `ImplantVN.py`, `decision_panel.py`, `ui/__init__.py`, `ui/main_shell.py`, `logic/__init__.py`, `logic/env_check.py`, `logic/workflow_gate.py`, `logic/reslice.py`, `logic/layers.py`, `logic/mrml_bridge.py`, `logic/shell_logic.py`, `tests/test_slicer_shell.py`
- **Lệnh kiểm 1:** `PYTHONPATH=. .venv/bin/python -m pytest -q tests slicer/ImplantVN/tests` -> `633 passed, 55 xfailed, 7 warnings in 8.87s`
- **Lệnh kiểm 2:** `PYTHONPATH=. .venv/bin/python -m pytest -q` -> `610 passed, 55 xfailed, 7 warnings in 7.24s`
- **Portability & Py3.9 AST:** `scripts/check_portability.py slicer/ImplantVN` -> `OK: 0 portability violations found.`; 12 file `.py` parse sạch `feature_version=(3, 9)`.
- **Ghi chú:** Kiểm định giải tích `Slice_BL`, `Slice_MD`, `Slice_AxialImplant` trên trục thẳng đứng & xiên 30° qua `ivn.frames`; không có `* -1` nội tuyến; không có `safety_margin` mặc định (`THAM_SO_MO`); Bước 8 giữ slot SPEC I017.
- **Mức kiểm chứng:** synthetic/unit outside Slicer — Slicer ≥5.8 load test awaits Huy on Mac/Windows
- **TIẾP:** Lead review wp/A9-04; Huy nạp thử trong Slicer ≥5.8
