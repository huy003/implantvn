# A4-03 DONE — F05 geometry extensions (walls, adjacent roots, axial height)
- Branch: `wp/A4-03` | Models: Step 1 `pro`/Carbon (`ba6d24b`) + Step 2 `inherit`/Neon XHigh | Mức kiểm chứng: `synthetic/analytic-unit` (chưa chạy Windows/ca thật).
- File sửa: `ivn/geom/geometry.py`, `outputs/agent_mailbox/to_claude/A4-03_DONE.md` (0 diff trên `tests/geom/test_f05_ext.py`, `tests/geom/test_geometry.py`, `ivn/frames.py`, `ivn/geom/grid.py`).
- Impl: `bone_wall_profile` (cropped ray `order=0`, thành xương không chặn về 0, `axis_in_bone=False` trả `None`), `clearance_to_adjacent_roots` (ủy quyền `clearance_to_structure`, `error_budget_mm` bắt buộc), `axial_height_to_structure` (tia `O(N)` dừng tại `min(t_bone_exit, t_struct_hit)` chống đo xuyên niêm mạc xoang). Strict `LabelMap`, 0 ngưỡng lâm sàng mặc định, Python 3.9+ / NumPy 1.26+.
| Phép đo (phantom synthetic, CBCT_LPS) | Đáp án giải tích | Đo được | Sai số / Ghi chú |
|---|---|---|---|
| R46 walls tâm Ø4.0 (depth 0 / 6 mm, B/L) | 0.000 / 1.500 mm | 0.025, 0.175 / 1.525, 1.675 | +0.025..+0.175 mm; Ø5.0 d0: -0.475/-0.325 (`protrusion=True`) |
| R46 walls lệch +0.5 Ø3.0 (depth 6 mm, B/L) | 1.500 / 2.500 mm | 1.525 / 2.675 mm | +0.025 / +0.175 mm (đảo `bl_dir` hoán đổi chính xác) |
| R46 clearance chân răng kế cận (mesial -6) | 2.000 mm | 2.050 mm | +0.050 mm (trùng `clearance_to_structure` ±1e-6) |
| R46 chiều cao trục đứng / 15° (yz, xz) | 14.750 / 15.270, 9.068 mm | 14.600 / 15.115, 8.903 mm | -0.150 / -0.155, -0.165 mm |
| R16 chiều cao xoang (cavity / air+4mm niêm mạc) | 5.000 / 5.000 mm | 4.800 / 4.800 mm | -0.200 mm (KHÔNG đo thành 9.0 mm qua niêm mạc) |
- Bộ nhớ `600³` (`tracemalloc`, trần <100 MiB): `bone_wall_profile` `0.11 MiB`, `clearance_to_adjacent_roots` `11.56 MiB`, `axial_height_to_structure` `0.34 MiB`.
- Lệnh kiểm: `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest tests/geom/test_f05_ext.py -v` · `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest -q` · `scripts/check_portability.py ivn/geom/geometry.py`
- Kết quả: `20 passed in 1.80s` (`test_f05_ext.py`, `-W error` pass) · full suite `888 passed, 59 xfailed in 42.94s` (0 warnings) · `OK: 0 portability violations found.` · `PY39_AST_OK`.
TIẾP: Lead review từng dòng wp/A4-03
