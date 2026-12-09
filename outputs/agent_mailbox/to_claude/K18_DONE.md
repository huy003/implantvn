# K18 DONE (Sonnet Development) - nhánh wp/K18, chưa push
RESEARCH ONLY. Mức kiểm chứng: SYNTHETIC (Mac, Python 3.14 venv; cú pháp 3.9 kiểm bằng ast). Chưa Windows, chưa ca thật.
- Mới (opt-in, không module nào gọi): ivn/guide_body.py, ivn/guide_hug.py, ivn/mesh_decimate.py; mở rộng ivn/mesh_offset.py (bit-identical, 14 test cũ pass).
- Test: tests/test_guide_body.py 30 pass; test_mesh_offset 14 pass; toàn bộ pytest 2051 passed, 0 failed (15m40s).
- check_portability.py trên file đổi: 0 vi phạm.
- Tài liệu: docs/knowledge/K18.md (bảng GIỮ/CẢI TIẾN/THIẾU, 7 câu hỏi, benchmark Q5); THIRD_PARTY.md; DECISIONS.md +1 dòng.
- Hugging theo R-F; KHÁC BSR: làm trơn tiếp tuyến d-(d.n)n, dừng trì trệ max/max. Thickness đo lại sau hugging, fail closed.
- Benchmark: SDF chính xác sai số lớp 0.0002-0.0005 mm; voxel kiểu BSR 0.025-0.20 mm; SDF chậm hơn 10-25 lần (14 s vs 0.6 s ở s=0.2).
- DenCT CSG KHÔNG benchmark được (manifold-3d không có, không tải); so sánh bằng phân tích. Không port mã DenCT.
- CHƯA làm: cửa sổ kiểm tra, túi sleeve bậc thang, ống thứ hai, trọng số undercut theo đỉnh (0x140b107d0).
- Hạn chế: mesh hở (giải phẫu thật) bị từ chối; nêm nhọn ở mép không bị báo mỏng.
- Không sửa planner/adapter/sinus*/reg*/tests/contracts.
- K18R sửa (7d24c06): F1 axis_unit_tol bắt buộc + đo lỗ độc lập bằng số quấn; F2 max_grid_bound_fraction bắt buộc; F3 mẫu dày đặc; hugging converged/require_converged; F4 ghi giới hạn benchmark. Toàn bộ pytest: 2057 passed, 0 failed.
