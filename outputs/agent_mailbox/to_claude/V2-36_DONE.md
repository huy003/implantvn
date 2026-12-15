# V2-36 · Bước 4 · BSP-M4-02, BSP-M4-05 và AUDIT-V231 P2-2 · team/V2-36
Mỗi lần chỉnh tư thế tạo một QTimer riêng. Chỉ timer đang chờ được gọi lại QC và đồng bộ phiên. Undo, Open, rời bước, đổi ca và đóng cảnh hủy lượt cũ.
Trong reg_panel.py, bản xem trước tự động ở chế độ demo chưa có mốc FIT được lưu vào lịch sử Undo mà không tăng phiên bản ReviewGraph khi đăng ký và các mục phụ thuộc đều là draft_ai. Có FIT, đang xét duyệt hoặc dùng ca phòng khám vẫn theo luồng ghi phiên bản.
FIT dùng các cặp mốc IOS–CBCT để khớp. Kiểm tra trùng, thiếu và lệch số cặp trước khi chạy. Loại đỉnh trùng mốc HELD-OUT khỏi ICP và P2V. TRE là RMS sai số 3D trên các cặp giữ lại sau khi cố định tư thế.
Nhóm Khớp cắn / Scanbody mặc định thu gọn. QC gọi ivn.bite.align_bite hoặc ivn.reg_auto với SHOT đúng cặp. Kết quả chỉ là ESTIMATED, requires_doctor_confirmation=True, không ghi tư thế hay duyệt.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_B_registration_safety_L3.md §1.5 và x/tech/functions.sqlite, BlueSkyPlan.exe!0x140939380/0x1409399e0, BlueSkyLauncher.exe!0x1403c00a0 và BSPWorker.exe!0x140047b00.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml dòng 203–204, 227–228, 279–300, 394 với 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/registration.ts dòng 155–167 và src/hooks/useDebouncedValue.ts của cùng repo, SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py dòng 346–445, 1267–1272 và DentCraft/crates/dentcraft/src/history.rs.
BSR_VS_OSS: Giữ chọn hàm đối kháng có điều kiện và hoàn tác theo wizard. AREG kiểm số cặp và độ trải. Kabsch của Viewer báo RMS trên cặp khớp, nên giữ RMS FIT riêng và đo thêm TRE độc lập bằng ivn.reg, không đổi G1–G3. Hủy hẹn như Viewer và lưu lịch sử riêng như DentCraft.
GENERALIZATION: Phantom xoay (11°, −8°, 23°) và (11°, −8°, −61°), seed 36. Đổi sai số hai cặp HELD-OUT giữ nguyên ma trận từng phần tử. Kiểm thêm mốc trùng, thiếu, lưới đơn, SHOT lệch cặp, nghiệm gương cạnh tranh và phát lại timer cũ khi có lượt mới.

| Thử nghiệm | Đáp án giải tích | Đo được ở hai góc |
|---|---|---|
| HELD-OUT không nhiễu | 0 mm | 5,92 × 10⁻¹⁵ và 9,59 × 10⁻¹⁵ mm |
| Lệch 0,5 và 1,5 mm | √1,25 mm | 1,118034 mm ở cả hai, chặn TRE |

REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, Slicer 5.8.1 --no-main-window, scripts/slicer_reg_fit_bite_check.py, 4 cặp FIT và 2 cặp HELD-OUT mỗi ca. TRE kiểm định / RMS FIT / RMS bề mặt (mm) lần lượt là real_lower 0,451601 / 0,246102 / 0,417202 và real_upper 0,397134 / 0,497619 / 0,400046.
Mốc kỹ thuật chọn tự động từ đỉnh IOS và mặt răng CBCT theo đề xuất ban đầu, đặt qua nút Qt và MRML. Cả hai ca thiếu độ phủ và số răng tham chiếu. Hàm dưới phân tán dịch chuyển, hàm trên không hội tụ khi kiểm ổn định ICP. Cả hai vẫn bị chặn duyệt.
FIT và HELD-OUT trên Qt/MRML PASS cả hai ca, exit 0. Nhóm thu gọn và BLOCKED khi thiếu bite/SHOT. Phát lại callback sau Undo, Open, đổi bước, đổi ca và đóng cảnh không ảnh hưởng lượt mới, tư thế hay ReviewGraph.
scripts/slicer_reg_drag_check.py giữ nguyên, PASS cả hai ca và đóng cảnh, exit 0. ReviewGraph giữ nguyên đối tượng và nội dung sau kéo, P2V, rollback, tách transform cha và đặt lại tư thế (dòng 172, 179). TRE tương đối so với tư thế tự động ban đầu giảm từ 0,696112 xuống 0,049571 mm ở real_lower và từ 0,853818 xuống 0,093154 mm ở real_upper. RMS P2V lần lượt 0,345374 và 0,316796 mm.
PythonSlicer kiểm cả hai bundle, mỗi ca có 2 lưới, thiếu lưới cắn riêng và SHOT. Với IOS chính cố định, 9 tổ hợp Bite và 3 lựa chọn Scanbody mỗi ca đều BLOCKED, không trả RMS giả. Nhánh đủ dữ liệu chỉ kiểm trên phantom.
PYTHONPATH="$PWD", OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1. .venv dùng chung, PythonSlicer và Slicer đều nạp ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-36/ivn/__init__.py.
python -m pytest -q -n 1 trên 5 tệp V2-36, V2-27, reg_step, WP07c bite và V2-06 → 166 passed, 1 skipped in 88.41s. .venv thiếu vtk. PythonSlicer 3.9.10 + pytest 8.4.2 chạy riêng test_vtk_cbct_surface_preserves_ijk_to_lps_affine → 1 passed in 2.06s.
check_portability.py OK, check_windows_readiness.py 248 tệp và 0 phát hiện. Quét riêng 4 tệp Python cũng sạch. check_wp_gate.py --wp V2-36 --base main OK.
Chờ kiểm chéo độc lập và xác nhận trên máy trạm Windows. Chưa nghiệm thu lâm sàng.
