# V2-30 · BSP-M3-02 · team/V2-30 · Chờ codex2/gpro kiểm chéo
Bước 3 mở ToothSegPanel khi bung nhóm “Tách từng răng 3D · NHÁP”. Chọn FDI cùng hàm, mốc đầu là đích, các mốc sau cạnh tranh. Dùng ToothSegStep V2-22 và QTimer, chỉ luồng Qt chạm MRML.
Model, trục và mốc cổ tạm có SetSaveWithScene(False), ESTIMATED, draft_ai, requires_doctor_confirmation=True. Thiếu mốc cổ hiển thị chưa xác định. Không ghi ReviewGraph hoặc thay G1–G3.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_C_seg_bone_L3.md §A2, x/tech/functions.sqlite BlueSkyPlan.exe!0x140d77720 và !0x140d798e0 (click, hàm, trạng thái hủy), ma trận C05.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/CNNRuntime/models/models.xml (CT_tooth_seg_i_3d, ToothSegI3D).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py:1090–1125, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:177–253, ToothSeg/toothseg/toothseg/postprocess_predictions/{border_core_to_instances,assign_majority_tooth_labels}.py.
BSR_VS_OSS: Giữ mốc chọn và hủy như BSR, theo dõi thay đổi Markups như Slicer-FSP. V2-22 dùng nhãn DentalSegmentator kèm xương, không chạy CNN BSR hay suy FDI từ mask. Hủy không chờ luồng nền, gỡ observer và chỉ xóa node do panel tạo.
GENERALIZATION: Kiểm hai hàm, nhãn chồng lấn, sai lưới, mốc chưa đặt, trùng voxel, đổi bundle cùng ID, chế độ tư vấn, khóa đầu vào và kết quả xong trước khi Qt đọc. V2-22 kiểm đa pose và seed cạnh tranh.
| Phantom | Giải tích | Đo |
|---|---|---|
| Một mốc, 425 voxel 0,5 × 0,75 × 1,25 mm | 199,21875 mm³, không có eo | 199,21875 mm³, cổ null |
| V2-22, 345 voxel cùng bước, 4 pose × 2 hàm | 161,71875 mm³ | 161,71875 mm³ |
PYTHONPATH=$PWD · .venv chung và PythonSlicer 3.9.10 nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-30/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
pytest -q -n 1 test_v2_30_tooth_seg_ui.py test_v2_22_tooth_isolate.py test_v2_ux_chairside.py test_slicer_shell.py → 105 passed in 3.59s.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 · PythonSlicer bench_v2_22_tooth_isolate.py --real và Slicer 5.8.1 --no-main-window scripts/slicer_tooth_seg_check.py PASS real_lower và real_upper qua IMPLANTVN_DEMO_BUNDLE_DIR.
real_lower R46 · 465,880 mm³, khoang kín 0,256 mm³, 27.532 mặt. real_upper R24 · 482,215 mm³, khoang kín 0,000 mm³, 9.380 mặt. Cả hai lưới MRML kín 1 mảnh, Euler 2, 0 tự giao. Trục và cổ khớp V2-22.
Đối chứng PythonSlicer R24 · làm tròn float32 gây 2 tự giao, lệch tối đa 1,53×10⁻⁶ mm. Dùng _fast_model_node giữ float64, đọc lại đúng từng đỉnh và mặt trên cả hai ca.
Qt/MRML · đổi seed, FDI, danh sách, Hủy, rời bước, đổi real_lower → real_upper, Clear(0) khi worker đang chạy, gỡ preview và giữ mốc ngoài panel. ReviewGraph bất biến.
slicer_chairside_check.py nguyên bản PASS hai ca, four=6, nine-demo=7, audit khóa Bước 2 khi chưa duyệt Bước 1, đóng scene PASS.
Kiểm chứng kỹ thuật cục bộ với mask lưu sẵn và mốc mô phỏng cạnh khe. FDI chưa có nhãn chuẩn. Một mốc có thể giữ cả cụm răng dính. Chưa thử Windows hay nghiệm thu lâm sàng.
check_portability.py mặc định và 4 file Python → 0 vi phạm. check_wp_gate.py --wp V2-30 --base main → OK.
