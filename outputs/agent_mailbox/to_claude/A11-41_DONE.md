# A11-41 · team/A11-41 từ main 04e940a · Chờ kiểm chéo độc lập
F3 · Kiểm voxel platform trên mặt nạ xương, kể cả khi tắt nâng, không khảo sát mào hoặc mô phỏng lỗi. Thiếu xương → cảnh báo khoảng rỗng, RBH UNKNOWN, bỏ cả hai cận. Tâm voxel ngoài ROI → yêu cầu mở rộng ROI.
F1 · max_outlet_width_mm trong sinus_bsr_observed.json áp dụng cả khi không có RidgeProbe. Mốc ESTIMATED 1 mm = 2 × 0,5 mm theo AUDIT-40, nhãn outlet_preset_source=bsr_observed theo WP, cần bác sĩ duyệt. Không tìm thấy ngưỡng này trong BSR.
F2 · Tìm lõi qua khí liên thông 6 hướng trong lớp sát vách. Không tới được lõi thì yêu cầu dời hạt. Giữ chặn mặt nạ chạm biên, hầm ra thẳng biên, khoang bị cắt rộng và trường hợp thiếu ngưỡng.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K5_sinus_graft_bone_dossier.md, K8_segmentation_dossier.md, x/tech/functions.sqlite RTTI/FTS sinus/antrum/graft và BlueSkyPlan.exe!0x141439020, !0x14144e590, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml} (2702 dòng).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py:195–224,385–401 và worker/cc_filter.py:157–185, ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:38–62.
BSR_VS_OSS: H03/K5 không có thuật toán riêng cho xoang. Dùng spacing từng trục như cách quy đổi kích thước của ToothSeg, kiểm tâm độc lập với vành dò, giữ khoang theo hạt vì khoang lớn nhất có thể là khí ngoài ảnh.
GENERALIZATION: 576/576 tổ hợp 6 hướng × 6 lưới đẳng/dị hướng × cổ/hầm × hai độ rộng × lệch/tâm × hạt vách/tâm. 54/54 ổ rộng, 20/20 pose xoay ±30° và đối chứng, GV 599/600/601 và voxel cắt ROI đạt. Giữ B2, K11h và G1–G3.
| Phantom | Đáp án giải tích | Đo được |
|---|---|---|
| Cổ 1 mm so với rộng hơn 1 voxel, lưới 0,2 / 0,25 / 0,5 mm | Cảnh báo rồi chặn, RBH UNKNOWN | PythonSlicer 24/24 kết hợp F1–F3 |
| Vòm cao 1 mm bán kính 1,5 mm | π × 1,5² / 2 ≈ 3,534 mm³ | 3,514 mm³ ESTIMATED |
| Ổ bán kính 3 mm, sâu 3 / 3,5 mm, sàn tại 5,25 mm | RBH tham khảo 2,5 / 2 mm | 2,5 / 2 mm, cảnh báo khoảng rỗng |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer run_sinus_step bật/tắt khớp số đo real_lower 5/5, real_upper 4/4 hốc thử. Cảnh báo đúng mặt nạ 7/7 vị trí trong ROI. Hai vị trí ngoài vùng đối chiếu. Không lượt nào nâng thành công.
Slicer 5.8.1 scripts/slicer_e2e_real_chain.py PASS real_lower (STL 14556 mặt, PDF 23820 byte), real_upper (17868 mặt, 23648 byte). Luồng Qt/MRML này không chạy bước xoang.
PYTHONPATH=$PWD:$PWD/slicer/ImplantVN · .venv chung và PythonSlicer import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-41/ivn/__init__.py
pytest -q nhóm 10 tệp sau sửa biên ROI → 425 passed in 58.30s. Gỡ 3 decorator tương ứng 5 ca F1–F3, giữ toàn bộ assertion.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 4024 passed, 43 skipped, 1 xfailed, 54 warnings in 652.48s. Xfail P3 AUDIT-39 xác nhận riêng bằng -rx. Đã chạy lại nhóm 10 tệp sau sửa ROI trong lúc chạy toàn bộ.
python scripts/check_portability.py và quét riêng sinus_step.py, test_audit_a1140.py → 0 vi phạm. python scripts/check_wp_gate.py --wp A11-41 --base main → OK.
Kiểm kỹ thuật trên macOS với pose thử. Chưa kiểm Windows, chưa nghiệm thu lâm sàng.
