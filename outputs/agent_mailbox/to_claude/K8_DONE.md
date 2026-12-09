# K8_DONE — hậu xử lý + QC mask (Sonnet), nhánh wp/K8
- `ivn/seg_post.py` mới: filter_islands, fill_holes, morph (cầu mm, dị hướng), mask_qc_report; mọi ngưỡng do người gọi cấp, không đổi review.
- `ivn/seg_runner.py`: `apply_island_filter` + tham số opt-in `island_filter_min_volume_mm3` (mặc định None = hành vi cũ); nhãn 5 không lọc; vẫn draft_ai; `island_filtered_labels` phản ánh thật.
- Lệch spec: `mask_qc_report(masks: Mapping[name, LabelMap], expectations=)` vì LabelMap là mask bool một nhãn.
- Test: tests/test_seg_post.py (gồm hồi quy K8R) + seg_runner + geom = 227 passed; portability OK; ast 3.9 OK.
- Benchmark 300x400x400: lọc đảo ~0.7 s, lấp lỗ 3D ~1.6 s (`scripts/bench_k8_seg_post.py`).
- Lead cần quyết: ngưỡng thể tích/khoảng kỳ vọng QC thật (chưa có dữ liệu); có bật lọc đảo mặc định hay không (hiện tắt).
- Ghi chú: BSP đánh số Universal, ImplantVN FDI -> bảng ánh xạ ở WP tách răng (xem K8.md §2).
- Docs: `docs/knowledge/K8.md`. Coverage BSR: 0x140d77720, 0x1407fa9e0 đã mark.
- Sửa K8R: structure_role bắt buộc (hazard cấm bớt voxel), cảnh báo mất thể tích, chặn theo tên + fail closed trong apply_island_filter (K8.md §8).
