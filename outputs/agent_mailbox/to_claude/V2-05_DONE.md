# V2-05 · Nhãn implant, phiên phân đoạn và nhả kéo
TRACKER_IDS: R-19-04, R-20-05, R-25-04, R-25-06 (chờ Lead kiểm chéo độc lập).
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K8_segmentation_dossier.md và x/kb/exhaust/shards/R-{19_partA_FUN,20_partB_FUN,25_codex4_named_and_topFUN}.jsonl, x/tech/functions.sqlite?immutable=1 BlueSkyPlan.exe!140557390,140835920,140845040,140847b80.
Đối chiếu x/tools/output/inventory/unique_binaries.csv với PE 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe, SHA-256 7427c8405226b12e7497a5de3fdc93e7224be82659558def966b005d3df59a2a khớp, kiểm cả 4 RVA.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/implantGeometry.ts:96–130, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:243–249,379–393,508–516, ToothSeg/toothseg/toothseg/postprocess_predictions/assign_majority_tooth_labels.py:28–53 và ToothSeg/toothseg/datasets/toothfairy2/gt_instances.py:92–115.
BSR_VS_OSS: Giữ cờ và d<T của BSR. Bỏ ghi đè theo thứ tự cây, tách nhãn implant khỏi vote instance ToothSeg, dùng hai cung riêng. Planner lưu gợi ý và mọi ứng viên, giữ nguyên site_fdi.
Giảm tần suất cập nhật lát khi kéo, nhả đọc lại ma trận LPS, đồng bộ nền/trục, đo lại và báo thay đổi. Undo bỏ preview chưa ghi. Giữ ngưỡng G1–G3.
Hủy hợp tác trước/sau runner và trước công bố, không dừng cưỡng bức subprocess. Tách OOM/tensor theo lỗi cụ thể, không suy từ mã thoát BSR hay tiến độ 100/100.
Xác thực ID, hash volume gốc, tensor và mask. Bundle cũ chỉ nạp khi tái lập đúng từng mask từ cache khớp ID ca và hash tensor, không ghi lại ca mẫu.
GENERALIZATION: Synthetic 96/144/192 DPI, Undo trước/sau nhả, timer trễ, scale lỗi, hủy khi đọc cache/ghi tạm, đổi UID và voxel, cùng exit 2, 6 hoán vị, 32 răng × 2 hệ và ngoài miền.
| Probe | Giải tích | Đo |
|---|---|---|
| Dịch z −2 mm rồi Undo | clearance 4→2→4 mm | 4→2→4 mm |
| Lệch trục 5e−7 gần 0 và π | sai số nền/chóp 0 | tối đa 3,56e−15 mm |
| T=3 mm, d=1/2/3 | 2 trong ngưỡng, d=T loại | ambiguous, FDI None, cờ tắt disabled |
| Universal 16 và 17 | 15/14 và 18/19 | khớp, 0 trùng, 0 chéo hàm |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 real_lower và real_upper PASS kiểm mask, kéo/nhả 1 và 2 mm, Undo, hủy. Dùng cache mẫu tại chỗ, chưa chạy lại nnU-Net GPU.
.venv chung và PythonSlicer import ivn tại /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-05/ivn/__init__.py.
pytest -q nhóm 7 file theo thư việc — 181 passed in 16.94s. check_portability.py — 0 vi phạm cả mặc định và 7 file Python thay đổi.
Lượt full đầu lệch SHA-256 K24 do thêm metadata cho ca mặc định. Chỉ ghi thêm khi có ngưỡng gán nhãn. Golden K24 gốc + 64 test V2-05 — 65 passed in 2.48s.
Chưa nghiệm thu lâm sàng hay kiểm trên máy trạm Windows. Không dùng điều trị.
Slicer 5.8.1 Qt/MRML scripts/slicer_e2e_real_chain.py + probe sự kiện Begin/End và nút Undo, 4→7→6→7→9 PASS. real_lower 14.556 mặt STL và PDF 23.824 byte, real_upper 17.868 mặt và PDF 23.656 byte, đều nháp.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests — 3533 passed, 43 skipped, 5 xfailed, 54 warnings in 522.31s (0:08:42).
