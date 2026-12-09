# K20_DONE - đối chiếu tách/gán FDI (synthetic, chưa ca thật/Windows)
- Mới: `docs/knowledge/K20.md` (bảng BSR↔OSS↔ImplantVN 6 phần), `ivn/fdi_assign.py`, `tests/test_fdi_assign.py` (10 test), `scripts/bench_k20_fdi.py`; sửa `THIRD_PARTY.md` (ToothSeg b29d101 Apache-2.0), 1 dòng `DECISIONS.md`.
- Kết luận: GIỮ tiền xử lý (nnU-Net plans), `seg_post` (K8 vượt BSR), QC thể tích (50/1851.85 mm³ chỉ là giá trị quan sát). THIẾU: tách răng dính (cần GPU/weights ToothSeg, Owner quyết), implant cũ như instance.
- CẢI TIẾN opt-in: `assign_fdi_mincost` DP min-cost toàn cục slot 1..8 đơn điệu, chịu mất răng, loại instance thừa, nhận xác suất lớp nhiễu; mơ hồ (min-marginal < min_margin) -> `fdi=None`. Mọi ngưỡng bắt buộc, không mặc định.
- Nguồn: ý tưởng DP của ToothSeg (Apache-2.0), mã viết lại độc lập, không dùng weights; Dental-Segment (không LICENSE) chỉ tham khảo (không mirror).
- Benchmark (acc/false-conf %): mất 30%: pano_geom 72.9/27.1, k20 hình học 78.0/14.2, k20+xác suất 95.6/0.0; nhãn nhiễu 40%+jitter: 68.6/33.5 -> 75.7/16.2 -> 93.2/1.14.
- Mặc định không đổi: không sửa file hiện có; test xác nhận pano/seg_runner/seg_post không import module mới.
- Lưu ý: baseline pano là bản sao tầng gán slot (không qua mask, không tính cờ bất thường); nhiễu do ta đặt.
- Chưa nối vào pano/planner (không được sửa planner). Lead nên duyệt: chọn tham số benchmark, quy ước phải/trái s<mid.
- pytest toàn bộ: 2390 passed, 18 skipped, 0 failed (14m24s, Python 3.14 venv; code viết tương thích 3.9, chưa chạy 3.9). check_portability: 0 vi phạm.
