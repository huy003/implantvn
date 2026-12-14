VERDICT: PASS
# AUDIT-V206R · team/AUDIT-V206R tái thanh tra team/V2-06 (016c39c, diff caf9193..016c39c)
P0: 0. P1: 0. P2: 0 chặn merge. P1-1 và 3 mục P2 trong AUDIT_V206 đều đã được sửa đúng và qua tái tấn công.
DIFF_TEST_AUDIT: git diff team/AUDIT-V206..HEAD -- tests/test_audit_v206.py xác nhận chỉ gỡ xfail ở P1 và đổi đúng 3 quan sát P2 (tooth_initial_pose phẳng, N=19 rank, 2 vỏ chung đỉnh) sang pytest.raises(reg.RegistrationError) với nguyên dữ liệu đầu vào.
PROBE_P1_1: _scanbody_consensus qua 120 hoán vị (14/20), hòa 4-4 & 14-14 theo d² nhỏ nhất (30/30 & 25/25), bắt Ambiguous khi đối thủ xa (20/20 & 15/15), không mơ hồ giả với đối thủ xa yếu hơn (14 vs 12), bỏ qua bộ ba cộng tuyến (25/25).
PROBE_P2: FDI phẳng nghiêng 55° (trục X/Y/[1,1,0], upper/lower, 3-4 điểm) cho qua yaw 180° và chặn phản chiếu (propose_ios_to_cbct -> STATUS_UNKNOWN); _scanbody_scores N=2..19 outlier âm/dương đều lỗi; 2 vỏ kín icosphere & tứ diện chung 1 đỉnh bị chặn ở cả A và B.
BSR_READ: Đối chiếu R-{12,14,17} và x/tech/functions.sqlite (BSPWorker!140046d60/140049420/140047b00/14003bbe0/140048c30, BlueSkyPlan!140b6bb90/140b6a810/140b6a910/140b6b760/140b6f660, BlueSkyLauncher!1403c00a0) trong diff caf9193..016c39c.
OSS_READ: Đối chiếu Dental-CBCT-Viewer/src/core/registration.ts, AREG_IOSCBCT.py, DentCraft/crates/dentcraft-design/src/margin.rs, dentcraft-mesh/src/adjacency.rs.
BSR_VS_OSS: _scanbody_consensus chọn nghiệm toàn cục (-n, sse) rồi mới kiểm mơ hồ (khớp B02); _pinch_vertices kiểm quạt mặt bù giới hạn đếm cạnh; giữ nguyên ngưỡng QC và G1-G3.
REAL_CASES: PythonSlicer UTF-8 (ivn.__file__=AUDIT-V206R/ivn/__init__.py) real_lower ESTIMATED pca_yaw RMS 0.375316 mm fitness 0.48125 stab 3/3; real_upper ESTIMATED pca_yaw RMS 0.386969 mm fitness 0.499565 stab 3/3.
TESTS: .venv pytest -q -n 1 nhóm 14 file -> 452 passed, 1 skipped (411.60s); PythonSlicer + pytest 8.4.2 test_reg_step.py -> 21 passed (10.02s, gồm VTK).
GATES: check_portability.py OK (0 vi phạm); check_wp_gate.py --wp AUDIT-V206R --base team/V2-06 OK.
ARTIFACT: docs/audit/AUDIT_V206R.md, outputs/agent_mailbox/to_claude/AUDIT-V206R_DONE.md.
