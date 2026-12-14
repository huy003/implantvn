VERDICT: PASS
# AUDIT-V211 · thanh tra độc lập team/V2-11 (cc006ac, gốc eaa8bfb) · 14/12/2026 · 0 P0, 0 P1, 0 P2
Báo cáo: docs/audit/AUDIT_V211.md. Probe: tests/test_audit_v211.py (29/29 passed in 2.37s). Không sửa mã sản phẩm.
Tracker: BSR_OSS_EXHAUSTION_TRACKER.json chỉ sửa đúng 8 ID V2-11 (R-13-06, R14-GUIDE-OPEN-TUBE, R-20-03, R-21-01, R-22-01, R-22-02, R-25-07, R31-01); giữ R31-01 source_status OPEN.
R-13-06 & R-25-07: chỉ thêm nearest_seed_labels_2d (opt-in) và pre_boolean_min_cosine=None (opt-in); giữ nguyên mặc định V2-02/V2-04/V2-07/V2-08, 0 tự giao, Euler=2, khóa biên, SDF có dấu.
BSR_READ: functions.sqlite SP!1403da610/1403e0490/1403e0c60/1403ee000/1405ea290/1405eb1c0, EXE!140eb10a0/140eae0c0/140eab240/140aa34c0/140aa2fc0, CAD!1801b7a50/180042f90/1801ddb90/1801e3f80/1801e3920.
OSS_READ: opensource/ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py, Dental-CBCT-Viewer/src/core/{guideBuilder.ts,archCurve.ts}, DentCraft/crates/{dentcraft-design/src/inner.rs,dentcraft-mesh/src/{path.rs,decimate.rs}}.
BSR_VS_OSS: đối chiếu 8 thuật toán CAD giữ nguyên toàn bộ đường chính IVN (SDF có dấu, block-out +w, không mặc định margin/Splint-guide, CanalPath alpha=0.5, decimate mặc định).
GENERALIZATION: tests/test_audit_v211.py (29 probes: vét cạn d²/xoay/lật/65537, C-tube mảnh rời fail-closed, 0.49h vs +w, HC R'=R(1-(1-k)²) phản ví dụ n=40, cắt đối & dexel 0.50/0.51, cos 0.1/0.2 & 0.999, canal 157x64=4.644e-6 mm).
REAL_CASES: PythonSlicer 3.9.10 UTF-8 PASS scripts.bench_v2_11_cad --real trên real_lower & real_upper (import ivn -> AUDIT-V211; HC/Jacobi/block-out/dexel 0.09368 & 0.22466 mm/antagonist_cut/canal khớp).
pytest -q -n 1 (nhóm test_audit_v211, v2_11, v2_08, v2_07, v2_04, v2_02, guide*, crown_tibase*, *canal*, seg_post*, bite*, mesh_*): 658 passed, 7 skipped in 1382.84s.
check_portability.py -> 0 vi phạm; check_wp_gate.py --wp AUDIT-V211 --base team/V2-11 -> OK. Chưa chạy Windows/lâm sàng.
