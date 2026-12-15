# V2-47 · team/V2-47 từ 112f7aa · Chờ kiểm chéo, chưa chạy Windows hay nghiệm thu lâm sàng
BSR_READ: /Users/dinhphuhuy/Desktop/blue/ → x/kb/K3_guide_dossier.md, K4_multi_implant_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x140275540/0x140269860/0x14095bf80/0x140b2f340/0x140b2e640, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Surgical Guide Wizard).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ → Dental-CBCT-Viewer/src/core/implantGeometry.ts:98–129, guideValidate.ts:69–106 và SlicerAutomatedDentalTools/Visor/SADTCore/SADTCoreLib/worker.py:42–139.
BSR_VS_OSS: Giữ phiếu z > 0,1 và nhánh mô hình [0,3 đến 0,7] của R31. Theo quy ước nền → chóp của OSS, kiểm riêng từng trục với PCA, dấu hàm và hướng lắp đã chọn như V2-21. Giữ G1–G3 và mọi cận khoảng hở.
AUDIT-V204 P2-1 · BSP-M5-04. Đã tái hiện [XPASS(strict)] sau vá, chỉ bỏ decorator tương ứng trong tests/test_audit_v204.py, giữ nguyên phép kiểm.
AUDIT-V224 P2-1 · Event riêng từng yêu cầu như SADT, một worker dùng chung. dispose hủy việc đang chờ, bỏ kết quả ngay trên Qt. Lệnh native đang chạy phải trả về trước khi tác vụ mới bắt đầu.
Python 3.14.6, PythonSlicer 3.9.10 và Slicer nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-47/ivn/__init__.py.
pytest -q -n 1 (6 tệp yêu cầu) → 147 passed in 180.51s (0:03:00). Bổ sung A1121/22, A1129, guide_export_step, V2-33 → 62 passed, 2 skipped, 1 warning in 53.93s (thiếu VTK trong .venv, cảnh báo start_index). Chưa chạy toàn bộ repo.
OK: 0 portability violations found. Windows readiness: 255 files, 0 findings (advisory)
REAL_CASES: PythonSlicer 3.9.10 và Slicer 5.8.1 macOS UTF-8 scripts/slicer_multi_implant_check.py PASS real_lower và real_upper, cùng số đo, pose và kit mô phỏng.
[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2
[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2
[V2-24] real_lower Qt/MRML PASS drag, cancel, kit, case, ReviewGraph unchanged
[V2-24] real_upper Qt/MRML PASS drag, cancel, kit, step, ReviewGraph unchanged
GENERALIZATION: Synthetic 1/2/4/6 trụ, hai hàm, mặt nhai nghiêng, không PCA, z = 0 và +0,05, hướng cố định và tìm trong nón. Trên cả hai mẫu, đảo 1/1, 1/2 hoặc 1/4 trụ theo PCA đều WARNING, kể cả điểm 0,25 dưới và 0,75 trên.
| Phép thử | Đáp án | Đo |
|---|---|---|
| Trục · pháp tuyến nhai | −1 hợp lệ, +0,352 hoặc 0 chặn | CONSISTENT, WARNING, WARNING |
| Trục · hướng lắp | −0,28 chặn | Cả hai đường chặn trước CAD |
| Mô phỏng tác vụ phớt lờ Event, đóng mở liên tiếp | Tối đa 1 tác vụ, 0 kết quả cũ | dispose=101 queued_cancelled=100 peak=1 stale=0 max_dispose_ms=0.0175 |
