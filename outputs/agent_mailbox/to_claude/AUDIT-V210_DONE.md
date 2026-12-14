VERDICT: PASS
# AUDIT-V210 · thanh tra độc lập team/V2-10 (f98bdeb, gốc 087ab46) · 14/12/2026 · 0 P0, 0 P1, 0 P2
Báo cáo: docs/audit/AUDIT_V210.md. Probe: tests/test_audit_v210.py (35/35 passed). Không sửa code sản phẩm.
R11-CROWN-SIZE-GUARD: biên X-0.2∈[2.5,25], Y∈[1,20], Z∈[3,25] ±1 ULP, ||(9,0,12)||=15 vs nextafter(15,+inf) & ||(9,1,12)||, xoay SO(3), preset sai/bool/NaN/Inf/phản chiếu -> chặn hết, không co mão.
R15-AUTOPLAN-UI-BRANCH: đổi gain 0.47/1/2.6 với vỏ 0.5 mm -> K15 bất biến; hủy/kéo giữa lúc VNS đang tính -> xóa gợi ý cũ, giữ ESTIMATED/UNKNOWN tách khỏi báo cáo an toàn, không ghi đè L8/ReviewGraph.
BSR_READ: functions.sqlite EXE!1414444d0/1406d5470/14143b0e0/141439880/1414368c0/141435db0/141477ad0/141439020/14144eef0/14144e590; R_A_autoplacement_L3.md, R_A_verification.md.
OSS_READ: opensource/Dental-CBCT-Viewer/src/core/toothSetup.ts, opensource/dentistry-implant-planner/dentistry/plan_safety.py.
BSR_VS_OSS: khớp biên đo local R11 & cấu trúc VNS BSR; dùng độ dư maximin K15 (mm) thay phạt voxel phụ thuộc gain; giữ không co mão như toothSetup & tách giả định như plan_safety.
GENERALIZATION: tests/test_audit_v210.py (35 probes: ±1 ULP, SO(3), preset giả, phản chiếu, gain 0.47/1/2.6, hủy/kéo giữa VNS với thread thật, giữ V2-02/V2-12/G1-G3).
REAL_CASES: PythonSlicer 3.9.10 UTF-8 & Slicer 5.8.1 Qt/MRML PASS real_lower & real_upper (import ivn -> AUDIT-V210; Ti-base 133832/158938 mặt; gain 0.47/1/2.6 50 evals trùng; kéo giữa VNS xóa cũ, thoát 0).
pytest -q -n 1 (nhóm V2-10, V2-02, V2-12, audit_v202*, audit_v212, a1121_22, implant_edit, prosthetic_step, test_audit_v210): 375 passed, 2 skipped, 1 xfailed in 150.30s.
check_portability.py -> 0 lỗi; check_wp_gate.py --wp AUDIT-V210 --base team/V2-10 -> OK. Chưa chạy Windows/lâm sàng.
