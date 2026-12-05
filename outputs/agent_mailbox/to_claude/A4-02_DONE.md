# A4-02 DONE — ROI-crop EDT/occupancy/augmentation & gỡ ndarray trần
- Nhánh: `wp/A4-02` (Step 1 `93a0b93` Carbon + Step 2 Neon XHigh). Mức kiểm chứng: **synthetic/analytic-unit** (chưa chạy Windows/ca thật).
- File sửa: `ivn/geom/geometry.py`, `ivn/geom/pipeline.py`, `tests/geom/test_geometry.py` (chỉ chuyển 6 chỗ gọi ndarray trần sang `LabelMap`), `outputs/agent_mailbox/to_claude/A4-02_DONE.md`. Bảo toàn 0 diff: `tests/geom/test_roi_crop.py`, `tests/geom/test_grid.py`, `ivn/frames.py`, `ivn/geom/grid.py`.
- Nội dung: gỡ fallback ndarray trần (`GeometryError`, 0 `DeprecationWarning`); `clearance_to_structure` dùng ROI 3D EDT kèm chứng nhận tường cắt (`min_wall_gap > d.min() + cell_diag`) + dự phòng EDT tách lát 2D chính xác cho cấu trúc xa; thêm `CroppedOccupancy`/`CroppedMask` cho `rasterize_occupancy`, `planned_augmentation` (halo giãn 1 voxel, quét lát z), `width_profile`, `pipeline.run_case`. Tương thích Python 3.9+ / numpy 1.26+.
- Benchmark `600³` (`tracemalloc`, trần <100 MiB): clearance close `11.56 MiB` (far `7.28 MiB`), `rasterize_occupancy` `1.92 MiB`, `planned_augmentation(occ, roi)` `0.18 MiB`, `planned_augmentation(LabelMap, roi)` `0.10 MiB` (`roi=None` `3.45 MiB`), `width_profile` `0.11 MiB`.
| Phép đo (phantom R46 synthetic) | Đáp án giải tích | Đo được | Sai số / đối chiếu toàn volume |
|---|---|---|---|
| Clearance (apex → ống thần kinh) | 4.750 mm | 4.600 mm | -0.150 mm (≤1 voxel; lệch toàn vol 0.0) |
| Chiều rộng xương (depth 0–10 mm) | 4.000–7.000 mm | 4.200–7.200 mm | max \|err\| 0.200 mm |
| Thể tích ghép dự kiến (occupancy) | 72.000 mm³ | 73.841 mm³ | +2.56% (±14.115 mm³; lệch toàn vol ≤1e-6) |
- Lệnh kiểm: `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest -q` · `scripts/check_portability.py ivn/geom/geometry.py ivn/geom/pipeline.py`
- Output dòng cuối: `626 passed, 55 xfailed in 12.78s` (0 `DeprecationWarning`, 16/16 `test_roi_crop.py` pass); `check_portability.py`: `OK: 0 portability violations found.`; Python 3.9 AST clean.
TIẾP: Lead kiểm từng dòng code lõi `wp/A4-02` trước khi merge vào `main` (mở khóa A4-03, A6-01, A6-02).
