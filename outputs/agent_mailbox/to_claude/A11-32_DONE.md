# A11-32 · AUDIT-2728 A1 và A4 · team/A11-32
- A1 · CanalSafetyConfig.from_mask lấy mẫu LabelMap gốc theo trạm ArchCurve hàm dưới hoặc chung. Cần cung, vị trí, window_mm và max_gap_mm từ caller, lấy mẫu lại khi đổi đầu vào. Caller cũ không có cấu hình này giữ hành vi cũ.
- centerline_from_mask kiểm canal_continuity trước EDT/Dijkstra khi được cấp. measure_safety trả None kèm lý do cho thân, khoan và min nếu bị đứt hoặc thiếu bằng chứng cùng bên. Planner và adapter đều loại ứng viên theo Constraint trên min.
- A4 · Khóa làm mới của audit chỉ theo ca và chế độ. Demo vẫn theo pose, FDI và đăng ký IOS. Đổi chế độ gỡ nháp và observer. Gỡ riêng hai xfail sau khi --runxfail đạt 2 passed.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/{R_C_seg_bone_L3,R_G_prosthetic_L3}.md, x/tech/functions.sqlite BlueSkyPlan 0x140730e80 và 0x140b2eb30, BSP_CAD 0x180cafcf0, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{CNNRuntime_models_models,wizard}.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{CNNRuntime/models/models.xml,wizard.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/{plan_safety.py:342-369,plan_metrics.py:335-411}, DentCraft/crates/dentcraft-design/src/inner.rs, Slicer-FSP/Modules/VirtualProsth/VirtualProsth.py:895-904,1062-1085.
BSR_VS_OSS: Giữ spline, cận dưới K7/K10 và phân bên như wizard BSR. Áp dụng phân biệt đứt trong từng bên với đầu tận của OSS trên voxel gốc, giữ phép đo cả đoạn giao cửa sổ của IVN. Tách phụ thuộc của kết quả tự động như removeGeneratedData, giữ node thủ công theo tham chiếu MRML.
GENERALIZATION: Synthetic 3 góc lưới dị hướng, đường giữa lệch gốc, hai bên, vị trí phân số, mask rỗng, trạm không đều, ngoài vùng đo, đổi ca, kiểm planner/adapter/filter_feasible. Không thay đổi G1–G3 hoặc ngưỡng lâm sàng.
| Phép thử | Đáp án | Đo được |
|---|---|---|
| Thiếu 3 trạm × 0,5 mm | 1,5 mm | 1,5 mm, chấp nhận đúng giới hạn, chặn tại 1,49 mm |
| Cửa sổ 0,25 → 0,24 mm | chạm → ngoài | None → thân 0,8 mm, min −2,2 mm, cặp độc lập 6 mm |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 macOS, PythonSlicer 5.8.1 trên mask mandibular_canal thật của real_lower và real_upper, cung ước lượng từ lower_teeth. Mỗi bên tại điểm thử gap 0 mm trong cửa sổ 12 mm. Bỏ 9 trạm trên bản sao, 4,201 và 4,521 mm đều bị chặn với giới hạn thử 3 mm.
- Slicer 5.8.1 Qt/MRML chạy scripts/slicer_e2e_real_chain.py PASS real_lower 14132 mặt STL, PDF 23889 byte và real_upper 17892 mặt, 23656 byte. PythonSlicer độc lập thiếu QGroupBox nên dùng Slicer --python-script cho UI.
- Hai ca trong Slicer thật, dùng trụ mài kiểm thử đặt theo mask răng và markups MRML, bấm vẽ margin và tạo đáy. Đổi trường FDI và pose 2 mm giữ nguyên hai node, presenter và kết quả. Đổi chế độ gỡ cả hai. Chưa nghiệm thu lâm sàng, cần kiểm chéo độc lập.
- PYTHONPATH=$PWD ../../implantvn/.venv/bin/python -c "import ivn; print(ivn.__file__)" → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-32/ivn/__init__.py
- pytest -q tests/test_a1132_canal_prosthetic.py tests/test_canal*.py → 67 passed. check_portability.py mặc định và trên 5 file Python đã sửa → OK.
- pytest -q tests/test_audit_a1127_28.py tests/test_a1132_canal_prosthetic.py tests/test_safety_link*.py slicer/ImplantVN/tests/ → 350 passed, 4 skipped, 0 failed, 0 xfailed in 152.28s.
- Kiểm tra riêng pytest -q -rx tests/test_audit_a1121_22.py → 23 passed, 3 xfailed (G1, G2, G3 có sẵn, ngoài phạm vi).
- python -m pytest -q -n 5 --dist loadfile → 3026 passed, 37 skipped, 3 xfailed, 44 warnings in 427.48s. Test planner/adapter bổ sung sau lúc thu thập đã qua ở cả hai lượt mục tiêu trên.
- python scripts/check_wp_gate.py --wp A11-32 --base main → OK.
