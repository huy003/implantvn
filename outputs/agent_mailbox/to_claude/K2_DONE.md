# K2 DONE (đã sửa theo K2R CHANGES-REQUESTED) — Sonnet R&D, nhánh wp/K2
- File: `ivn/canal.py`, `tests/test_canal.py` (40 test), `docs/knowledge/K2.md`, file này. Không sửa planner/geom.
- Đã sửa K2R: (1) `clearance_mm`/`collides` = cận dưới bảo thủ chứng minh được: polyline nội bộ, cận max‖C''‖Δu²/8 ≤ POLYLINE_TOL_MM=0.01, bán kính max đầu mút + cận; bỏ `canal_step_mm`; `clearance_estimate_mm` chỉ để hiển thị. Rasterize cùng cơ chế (mask ⊇ ống thật).
- (2) `from_mask`: thêm `radii_upper_mm` (max EDT 5³ + max spacing) và `axis_error_mm`; đo/rasterize dùng `conservative_radii_mm`. Probe dị hướng 4 spacing × 3 bán kính: luôn ≤ giải tích.
- (3) Từ chối bool/chuỗi/phức ở mọi tham số số; nhãn nón cụt = "lower_bound". (4) Test hồi quy mọi repro K2R.
- pytest tests/test_canal.py: 40 passed; portability 0 vi phạm; ast 3.9 OK. Chưa chạy full pytest / Python 3.9 thật. Mức kiểm: synthetic.
- Cái giá: bảo thủ thô — mất 0.4 mm (voxel 0.3 đẳng hướng) tới ~2.4 mm (lát 1.2 mm) so với giải tích; xem K2.md §5.
- Phát hiện phụ: EDT cũ (`clearance_to_structure`) có thể vượt giải tích +0.05 mm (đẳng hướng 0.3).
- BSR: cấu trúc nội suy xác minh, giá trị hằng/bán kính/khoảng cách/ngưỡng chưa xác minh; FNNNet không áp dụng.
- Mở cho Lead: tích hợp planner, ngưỡng gần/xuyên (config duyệt), duyệt `from_mask` qua `ivn.review`.
