# A2-04c DONE — Lõi bắn tia chung _trace_axial_bone_height, sửa flicker 0.290 mm, R1 & implant_sinus_protrusion_mm
- File sửa: ivn/geom/geometry.py (_trace_axial_bone_height, axial_height_to_structure), ivn/sinus.py (ủy quyền residual_bone_height, xóa helper bắn tia trùng, thêm implant_sinus_protrusion_mm + __all__), tests/test_rbh_equivalence.py (+4 test hồi quy), tests/test_sinus_extra.py (+2 test protrusion).
- Test cũ sửa do R1: 0 file / 0 dòng (toàn bộ tests/contracts/* và test cũ pass nguyên trạng với float không làm tròn R1).
- Lệnh kiểm 1: PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_rbh_equivalence.py tests/contracts/test_wp04b_sinus.py tests/test_sinus_extra.py tests/geom/test_f05_ext.py -> 67 passed in 6.13s.
- Lệnh kiểm 2: PYTHONPATH=. .venv/bin/python -m pytest -q -> 1220 passed, 36 xfailed in 237.91s; slicer/ImplantVN/tests -> 64 passed in 1.23s.
- Lệnh kiểm 3 (Py3.9.6 + numpy 1.26.4 + pydicom 2.4.4): scripts/test_py39.py -- -q <10 file sinus/geom/RBH/lift/adapter/planner> -> 158 passed in 211.04s (0 failed; full test_py39.py chờ A10-08 cho 3 lỗi sẵn có ở test_roi_crop & test_e2e_r46_r16).
- Portability: scripts/check_portability.py ivn/geom/geometry.py ivn/sinus.py -> OK: 0 portability violations found.
| Ca kiểm chứng (CBCT_LPS, mm) | Giải tích | Đo được (RBH / axial / protrusion) | Lệch / ghi chú |
|---|---|---|---|
| R16 thẳng đứng (0,0,5) muc4 & xiên 15° muc4 | 5.000 / 5.273 | 4.800000 / 4.981558 (cả hai hàm) | \|rbh-ax\| = 0.000e+00 (R1 unrounded) |
| Tia sát đáy 0.290 mm (-1.0336,5.1212,4.2877) | 6.059663 | ax0=6.058931, ax4=6.058931 | \|muc0-muc4\| = 0.000e+00 (trước: 0.290) |
| 300 tia xiên ngẫu nhiên (0.5°–18°) & 1-voxel floor | — | 300/300 & 500/500 pass, 0 reversed false-pass | max \|muc0-muc4\| = 8.88e-16, \|rbh-ax\| <= 2.66e-15 |
| implant_sinus_protrusion_mm (L=10: mào/dưới 1mm/15°/15°+1mm) | 5.000 / 6.000 / 4.727214 / 5.727214 | 5.000000 / 6.000000 / 4.727214 / 5.727214 | sai số <= 1e-12; L<=t_floor->0.0; None->None; bad->SinusError |
- Mức kiểm chứng: synthetic/unit (chưa chạy Windows/ca thật) | Model: Neon / inherit.
TIẾP: Carbon kiểm chéo A2-04cR.
