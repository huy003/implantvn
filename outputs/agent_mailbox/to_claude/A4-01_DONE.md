# A4-01 DONE — Grid affine (`LabelMap`) & fail-closed `width_profile`
- Nhánh: `wp/A4-01` (Step 1 `96af03a`, model `pro`/Carbon + Step 2, model `inherit`/Neon XHigh). Mức kiểm chứng: **synthetic/analytic-unit** (chưa chạy Windows/ca thật).
- File mới/sửa: `ivn/geom/grid.py` (mới), `ivn/geom/geometry.py`, `ivn/geom/pipeline.py`, `tests/geom/test_grid.py` (Step 1), `outputs/agent_mailbox/to_claude/A4-01_DONE.md`.
- Bảo toàn 0 diff: `tests/geom/test_grid.py` (sau `96af03a`), `tests/geom/test_geometry.py`, `tests/contracts/`, `ivn/frames.py`. Không thêm dependency; Python 3.10+ / Windows-portable.
- Nội dung: `LabelMap(data, affine)` + `validate_voxel_affine`/`assert_affine_matches` (chặn dịch 0.5 voxel/5 mm, xoay, lật, sai spacing, shear, tay trái); adapter tương thích ngược cho ndarray trần phát `DeprecationWarning`; `width_profile`/`width_deficit` trả `None` (không bao giờ `0.0`) khi trục ngoài xương.
| Phép đo (phantom R46 synthetic) | Đáp án giải tích | Đo được | Sai số |
|---|---|---|---|
| Clearance (apex → ống thần kinh) | 4.750 mm | 4.600 mm | -0.150 mm (≤1 voxel) |
| Chiều rộng xương (depth 0–10 mm) | 4.000–7.000 mm | 4.200–7.200 mm | max \|err\| 0.200 mm |
| Thể tích ghép dự kiến (occupancy) | 72.000 mm³ | 73.841 mm³ | +2.56% (bất định ±14.115 mm³) |
- Lệnh kiểm: `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest -q`
- Output dòng cuối: `174 passed, 7 warnings in 3.14s` (85 test cũ + 89 test `test_grid.py`; 7 `DeprecationWarning` chỉ từ 6 chỗ gọi ndarray trần trong `test_geometry.py`, 0 từ `pipeline.py`/`test_grid.py`).
TIẾP: Lead kiểm từng dòng code lõi wp/A4-01 trước khi merge (mở A4-02, A4-03).
