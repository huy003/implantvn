# A2-04c DONE — Lõi bắn tia chung _trace_axial_bone_height, sửa flicker 0.290 mm, R1, protrusion & vá A2-04cR
- File sửa: ivn/geom/geometry.py (_trace_axial_bone_height + chặn mặt vào struct_tri>0 + nửa thoát fl_bone + vec3 object-dtype), ivn/sinus.py (ủy quyền RBH, implant_sinus_protrusion_mm + kiểm rbh_mm/crest + vec3 object-dtype), tests/test_rbh_equivalence.py (+7 test hồi quy/A2-04cR), tests/test_sinus_extra.py (+2 test protrusion/corrupt).
- Test cũ sửa do R1: 0 file / 0 dòng (toàn bộ tests/contracts/* và test cũ pass nguyên trạng với float không làm tròn R1).
- Lệnh kiểm 1: PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_rbh_equivalence.py tests/contracts/test_wp04b_sinus.py tests/test_sinus_extra.py tests/geom/test_f05_ext.py -> 70 passed in 17.86s.
- Lệnh kiểm 2: PYTHONPATH=. .venv/bin/python -m pytest -q -> 1223 passed, 36 xfailed in 520.35s; slicer/ImplantVN/tests -> 64 passed.
- Lệnh kiểm 3 (Py3.9.6 + numpy 1.26.4 + pydicom 2.4.4): scripts/test_py39.py -- -q <10 file sinus/geom/RBH/lift/adapter/planner> -> 161 passed in 439.08s (0 failed; full test_py39.py chờ A10-08 cho 3 lỗi sẵn có ở test_roi_crop & test_e2e_r46_r16).
- Portability: scripts/check_portability.py ivn/geom/geometry.py ivn/sinus.py -> OK: 0 portability violations found.
| Ca kiểm chứng (CBCT_LPS, mm) | Giải tích | Đo được (RBH / axial / protrusion) | Lệch / ghi chú |
|---|---|---|---|
| R16 thẳng đứng (0,0,5) muc4 & xiên 15° muc4 | 5.000 / 5.273 | 4.800000 / 4.981558 (cả hai hàm) | \|rbh-ax\| = 0.000e+00 (R1 unrounded) |
| Tia sát đáy 0.290 mm & 300 tia xiên (0.5°–18°) | 6.059663 | ax0=ax4=6.058931; 300/300 pass | \|muc0-muc4\| <= 8.88e-16 (trước: 0.290) |
| Vá A2-04cR tia ngược 1-voxel fl_bone (mỏng/bậc/mép/R16) | fail-closed | 0/9045 false-pass (cả RBH & axial); 410/410 tia xiên 25°–55° pass | 0 AttributeError (object-dtype); corrupt rbh->SinusError |
| implant_sinus_protrusion_mm (L=10: mào/dưới 1mm/15°/15°+1mm) | 5.000 / 6.000 / 4.727214 / 5.727214 | 5.000000 / 6.000000 / 4.727214 / 5.727214 | sai số <= 1e-12; L<=t_floor->0.0; None->None |
- Mức kiểm chứng: synthetic/unit (chưa chạy Windows/ca thật) | Model: Neon / inherit.
TIẾP: Carbon kiểm chéo A2-04cR.
