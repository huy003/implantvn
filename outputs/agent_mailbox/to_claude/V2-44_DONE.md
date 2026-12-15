# V2-44 · team/V2-44 từ 112f7aa · 4 mục P2
V215 P2-3 dùng _is_ai trước mọi chuyển trạng thái của bác sĩ, kiểm thêm chữ hoa thường xen kẽ và hậu tố số. V216 P2-1 ghi tạm cùng thư mục, fsync, sao lưu và hoàn tác nếu lần thay thứ hai lỗi. Không bảo đảm cách ly người đọc đồng thời hay mất điện giữa hai lần đổi tên.
V223 P2-2 kiểm SE(3) với ‖RᵀR−I‖F ≤ 1e-9, det > 0 và scale cặp mốc trước Kabsch. Cần ≥7 mẫu phân biệt cho hệ dư 6 bậc tự do. V236 P2-1 loại HELD-OUT theo khoảng cách Euclid ≤1e-6 mm trước lấy mẫu, ICP và P2V. Giữ G1–G3.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_D_bspcad_L3.md §3 và x/tech/functions.sqlite BlueSkyPlan.exe!0x140ed9ab0, !0x140eda090, !0x140b6f860. Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml với 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py L218–223,611–619,756–764 và /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/registration.ts L108–151,242–263.
BSR_VS_OSS: Giữ tư thế cứng 6-DOF của BSR, kiểm định thức, đối chiếu cách AREG kiểm chiều quay qua SVD. Dùng cKDTree của SciPy như AREG để kiểm bán kính, không thay bộ giải hay ngưỡng QC.
GENERALIZATION: Phantom 15% ngoại lai, seed 41/44/51, 1000 → 1600 điểm gồm bản lặp, lệch 5e-7 mm và hoán vị. TRE (mm) 0.006507605905264267 / 0.003932779831405661 / 0.0036930314507946545.
| Phép thử | Đáp án giải tích | Đo được |
|---|---|---|
| max ΔT và Δ(JᵀWJ) sau khử trùng | 0 | 0.0 cả ba seed |
| 6×20 mẫu ở 0, 5e-7, 1e-6 mm | 6 mẫu, chặn | chặn trước _spread |
| scale 1.2, det −1, NaN, Inf | loại | RegistrationError tại _initial |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, Slicer 5.8.1 Qt/MRML và PythonSlicer scripts/slicer_reg_fit_bite_check.py PASS real_lower và real_upper, FIT 4/4, HELD-OUT 2/2. Cả hai vẫn chặn duyệt do thiếu độ phủ, số răng tham chiếu và ổn định.
real_lower TRE (RMS) 0.451601 mm, FIT RMS 0.246102 mm, surface RMS 0.417202 mm. real_upper TRE (RMS) 0.397134 mm, FIT RMS 0.497619 mm, surface RMS 0.400046 mm.
Slicer 5.8.1 scripts/slicer_reg_drag_check.py PASS, graph unchanged. real_lower Relative TRE 0.696112 -> 0.049571 mm, P2V RMS 0.345374 mm. real_upper Relative TRE 0.853818 -> 0.093154 mm, P2V RMS 0.316796 mm. Mốc tham chiếu ESTIMATED.
PythonSlicer 3.9.10 độc lập thiếu slicer.modules.implantvn cho script kéo Qt. Probe trực tiếp trên cả hai ca với JSON lệch 5e-7 mm → ICP leakage IOS/CBCT=[(0, 0)], P2V leakage=0 n=4000 identical_sample_and_pose=True.
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. .venv, PythonSlicer và Slicer nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-44/ivn/__init__.py.
pytest -q -n 1 trên 8 tệp yêu cầu → 576 passed, 1 skipped in 23.98s. .venv thiếu vtk, chạy bù test_vtk_cbct_surface_preserves_ijk_to_lps_affine bằng PythonSlicer → PYTHON_SLICER_VTK_TEST_PASS.
check_portability.py → OK: 0 portability violations found. check_windows_readiness.py ivn slicer scripts → Windows readiness: 255 files, 0 findings (advisory). check_wp_gate.py --wp V2-44 --base main OK.
Chờ kiểm chéo độc lập, máy trạm Windows và nghiệm thu lâm sàng.
