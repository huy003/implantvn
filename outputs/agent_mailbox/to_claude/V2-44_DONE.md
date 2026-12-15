# V2-44 · team/V2-44 · sửa P1-1, P1-2, P2-2, P2-3 sau AUDIT_V244 tại 35991d2
P1-1/P2-2 giữ ‖RᵀR−I‖F ≤ 1e-9, det > 0 cho SE(3). Khởi tạo P2V kiểm max(s,1/s)−1 ≤ 2,5% toàn cục và ≤ 3% từng cạnh. Loại mốc trùng ≤ 1e-6 mm ở một trong hai tập. Giữ G1–G3 và cách loại HELD-OUT.
P1-2 dùng NFKC, bỏ Cf, tách dấu và CamelCase trước casefold, kiểm từng từ trước và sau khi bỏ số cuối. Ngoại lệ đúng token Claudette vì _is_ai dùng tiền tố claude. Giữ kiểm các token còn lại. P2-1 ngoài phạm vi, giữ nguyên review.py và decision/model.py.
P2-3 gỡ cờ chỉ đọc tệp thường trước khi dọn .bak và hoàn tác. Khôi phục quyền gốc, giữ bản sao nếu hoàn tác lỗi, không chmod đích symlink. Mỗi lần đổi tên nguyên tử, không bảo đảm khi mất điện giữa hai lần ghi.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_B_verification.md mục 12 và R_D_bspcad_L3.md §3, x/tech/functions.sqlite BlueSkyPlan.exe!0x141a2cf60, 0x140b888c0, 0x140ed9ab0, 0x140e20a10. x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py L203–223,611–619 và /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/registration.ts L108–167.
BSR_VS_OSS: Giữ khớp cứng 6 bậc tự do và so cạnh như BSR. Với mốc đã ghép dùng tỷ lệ đối xứng V2-44 thay dung sai d² RANSAC. Giữ Kabsch/SVD và kiểm hạng, chiều quay theo AREG. Không dùng RMS FIT thay cho TRE.
GENERALIZATION: Phantom seed 44, 15% ngoại lai, nhiễu 1e-6 đến 1e-2 mm. So hai chiều, thử mốc lặp, phản chiếu, phi hữu hạn, lỗi ghi/hoàn tác và quyền 0o444 mô phỏng trên macOS.
| Phép thử | Đáp án | Đo được |
|---|---|---|
| Tỷ lệ 1,0249/1,0251 và cạnh 1,0299/1,0301, cả nghịch đảo | nhận / loại | đúng cả 4 trường hợp |
| 0,95/1,05 và diag(1.5, 0.5, 1.0) với s = 1 | loại | 3/3 bị chặn |
| 66 biến thể gồm 32 chuỗi lọt đã nêu và 27 tên bác sĩ | 66 bị chặn, 0 chặn nhầm | 66/66, 0/27 |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 PASS, real_lower / real_upper FIT 4 + HELD-OUT 2, s = 1,003110750 / 0,999043590. Lệch cạnh lớn nhất 0,922% / 2,758%. init_ios_mm + init_lps_mm, 4000 điểm/ca, RMS 0,340266 / 0,323995 mm, TRE 0,489732 / 0,358070 mm.
Slicer 5.8.1 Qt/MRML slicer_reg_fit_bite_check.py PASS, TRE 0,451601 / 0,397134 mm. Vẫn chặn duyệt vì độ phủ, số răng và ổn định. slicer_reg_drag_check.py PASS, P2V RMS 0,345374 / 0,316796 mm, ReviewGraph bất biến.
PYTHONPATH="$PWD", .venv và PythonSlicer nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-44/ivn/__init__.py. Các lượt nặng qua resource_guard.py, 1 luồng.
pytest -q -n 1 tests → 6116 passed, 42 skipped, 3 xfailed, 50 warnings in 2803.06s (0:46:43).
pytest -q -n 1 V2-44, V2-23, V2-16 và slicer/ImplantVN/tests → 942 passed, 4 skipped, 3 warnings in 202.27s. PythonSlicer pytest V2-44 + 4 bài VTK → 162 passed gồm 3/4 VTK, 2 ca chạy riêng, 1 failed ngoài WP (test_canal_step.py:115, ảnh VTK rỗng).
check_portability.py OK, check_windows_readiness.py 255 tệp 0 phát hiện. check_wp_gate.py --repo "$PWD" --wp V2-44 --base 112f7aa OK.
Tái hiện test_canal_step.py:115 trên bản tạm từ 112f7aa, extent (0,−1,0,−1,0,−1) làm điểm 1 ngoài FOV. Mốc kỹ thuật ESTIMATED. Chờ kiểm chéo độc lập, máy trạm Windows và nghiệm thu lâm sàng.
