# AUDIT-V206: Thanh tra độc lập nhánh `team/V2-06` (`caf9193`, gốc `896f0a3`)

**VERDICT: FAIL** (0 P0, 1 P1, 3 P2 — chưa đủ điều kiện merge `team/V2-06` lên `main` cho tới khi sửa P1)

Thanh tra độc lập: Antigravity / Gemini (khác hãng với `codex4`), 14/12/2026. Chỉ đọc/kiểm chứng trong worktree `AUDIT-V206` (`team/AUDIT-V206`); không sửa `ivn/`, `slicer/`, `config/`, chỉ thêm `tests/test_audit_v206.py`, `docs/audit/AUDIT_V206.md` và `outputs/agent_mailbox/to_claude/AUDIT-V206_DONE.md`.

## 1. Phạm vi diff thật `896f0a3..caf9193`
- `ivn/bite.py` (+59/-?): bắt `_UnobservableStep` trong `_icp_kd_refine` và `_icp_tri_refine`, thêm `_plane_pair_probe` đối xứng (point-to-triangle + bisector pháp tuyến) cho cả hai hàm `"upper"` và `"lower"` tại nghiệm cuối của `align_bite`.
- `ivn/reg.py` (+176/-?): thêm `ToothCenters`, `tooth_initial_pose`, `rotation_penalty`, `_scanbody_scores`, `_scanbody_score_mask`, `_scanbody_geometry`, `_scanbody_target_scores`, `_scanbody_source_edges`, `_UnobservableStep` (bỏ Kabsch fallback trong `_point_to_plane_step` và `_icp_single_sign`), nối `tooth_ids_*` và `rotation_weight_{3,15}deg` vào `register_ios_to_cbct`.
- `ivn/reg_auto.py` (+263/-?): thêm `ScanbodyFeatures`, `_shot_rows`, `_neighbors`, `_box_translation`, `_scanbody_consensus`, `_consensus_masks`, `_scanbody_seed`, `_compose_delta` (`assert_rigid`), nhánh `teeth_ios`/`teeth_cbct`/`tooth_jaw` (crop BSR) và `scanbody` trong `propose_ios_to_cbct`, kiểm `tooth_landmark_drift`, `mo_ho: scanbody half-turn`, bỏ nhánh rỗng `[]` ở `check_mirror`, ghi `rotation_weight_{3,15}deg`.
- `ivn/reg_stability.py` (+7/-?): thêm `not conv` vào `failed` và ghi `rotation_weight_{3,15}deg` vào `StabilityRun`.
- `tests/test_v2_06_reg_bite_hardening.py` (266 dòng) và `outputs/agent_mailbox/to_claude/V2-06_DONE.md` (19 dòng).
- Không sửa `ivn/frames.py`, `ivn/review.py`, `ivn/report_guard.py`, `tests/contracts/`. Các ngưỡng QC (`_MIN_NORMAL_AGREEMENT == 0.5`, `_ICP_FINAL_MAX_DIST_MM == 1.0`, `G1–G3`) giữ nguyên.

## 2. Đối chiếu 3 tầng BSR và OSS
| Thành phần V2-06 | BSR (3 tầng: `functions.sqlite`, shards `R-{12,14,17}`, `BlueSkyPlan4_wizard.xml`) | OSS (`opensource/`) | Đánh giá |
|---|---|---|---|
| FDI `tooth_initial_pose` + crop | `BlueSkyPlan.exe!140b6bb90/140b6f660`: ghép theo mã răng, ≥3 cặp, crop ±25 mm XY, Z `[−7.5, +30]` (trên) / `[−30, +7.5]` (dưới) | `AREG_IOSCBCT.py:34–49, 203–223`: ghép theo nhãn, spread ratio, drift warning | Khớp BSR + chặt hơn về đủ tập FDI & Kabsch `det=+1`. |
| Phạt góc `rotation_penalty` | `BlueSkyPlan.exe!140b6a810/140b6a910/140b6b760/140b6b70c`: `smoothstep(π, 3°/15°, \|θ\|)` trả trọng số `[1, 2]` | `Dental-CBCT-Viewer/src/core/registration.ts:108–168`: Kabsch Horn/Jacobi thuần, không prior | Khớp đại số `2 - u²(3-2u) ≡ 1 + (1-u)²(3-2(1-u))`; chỉ ghi metric, không đảo cổng QC. |
| Scanbody curvature & edges | `BSPWorker.exe!140046d60/140049100/140048c30/14003bbe0/140049420`: `floor(0.05N)`/`floor(0.95N)`, `[0.60, 0.95]`, longest boundary zeroed, edge `>40°`, voxel `0.6f * mean_edge(B)`, box center | `DentCraft/src/margin.rs:80–114`: kiểm non-finite/degenerate trước khi tính độ cong | Khớp công thức Worker; phát hiện rủi ro P2 ở `N` nhỏ & đỉnh pinched trong lòng. |
| SHOT, `_neighbors`, SAC→ICP | `BSPWorker.exe!140047b00/140049700/14004a4c0/14004aa40/140239370/1400621e0`: 361 floats, `<` vs `<=` reciprocal, `0.85f`, `0.6f`, `ΔICP·TSAC·Tbox` | `registration.ts`: `kabschTransform` + trimmed ICP | Thứ tự nhân đúng; chặn fallback ICP khi SAC lỗi; **lỗi P1** ở `_scanbody_consensus`. |
| Bite 2 hàm | `BlueSkyLauncher.exe!1403c00a0` (`CPlanePlaneICP`, 200, cả 2 hàm), `BlueSkyPlan4_wizard.xml` | `AREG_IOSCBCT.py`: lọc normal agreement | `_plane_pair_probe` đối xứng point-to-triangle cả 2 hàm, không trả 0 giả khi thiếu hạng. |

## 3. Phát hiện từ thanh tra & probe phản ví dụ (`tests/test_audit_v206.py`)

### P1 (Merge-blocking)
- **P1-1 — `_scanbody_consensus` kiểm mơ hồ giữa vòng lặp gây phụ thuộc thứ tự điểm đầu vào (`ivn/reg_auto.py:553–559`):**
  - Trong vòng lặp `for keep in _consensus_masks(...)`, đoạn `if best is not None: ... if (min(best[0], n) >= max(best[0], n) * cfg.ambiguity_score_ratio and ...): raise AutoRegError("Ambiguous scanbody SAC")` so sánh trực tiếp ứng viên hiện tại với `best` *tạm thời* trước khi duyệt hết các bộ ba.
  - Probe `test_audit_scanbody_consensus_order_independence` (`@pytest.mark.xfail(strict=True)`): trên cùng một tập 20 cặp điểm (14 inlier đúng tại `T_true`, 6 outlier tạo hai bộ ba 3 điểm nhiễu ở hai tư thế khác nhau với `min_icp_fitness=0.1`), đặt 14 điểm đúng trước trả về `n=14` (`T_true`), nhưng đảo 6 outlier lên đầu mảng lại **abort ngay giữa vòng lặp** với `AutoRegError("Ambiguous scanbody SAC")`.
  - Khắc phục đề xuất: thu thập tập ứng viên hợp lệ (hoặc tìm `best` toàn cục trước rồi mới kiểm mơ hồ so với `best[0]` trên các tư thế phân biệt), đồng thời khi hòa `n == best[0]` nên phá hòa theo tổng `d²` nhỏ nhất (khớp `BSR B02`).

### P2 (Lưu ý kỹ thuật / không chặn an toàn đầu ra cuối)
- **P2-1 — Tâm răng FDI đồng phẳng dưới phản chiếu 2D (`ivn/reg.py:530–539, 652–653`):** Khi 4 tâm răng đồng phẳng (`z=0`) và CBCT phản chiếu 2D (`y -> -y`), `_analyze_landmarks` đặt `det_unc = 1.0` (`sv[2] <= 1e-10 * sv[0]`) nên `tooth_initial_pose` trả phép lật 180° `R = diag(1, -1, -1)` (`det=+1`, residual `0`). Trong đường chạy đầy đủ `propose_ios_to_cbct`, ICP bề mặt vẫn fail-closed (`STATUS_UNKNOWN`) khi cung răng bị lật ngược, tuy nhiên caller gọi riêng `tooth_initial_pose` không biết bộ điểm đồng phẳng vừa bị lật hàm.
- **P2-2 — Rank `int(0.05 * N)` ở `N` nhỏ (`ivn/reg.py:568`):** Với `N <= 19`, `int(0.05 * N) = 0` (`min(h)`), nên 1 ngoại lai âm (`-10.0`) đẩy toàn bộ 17 đỉnh phẳng `h = 0` vào dải `[0.60, 0.95]` (`s = 2/3`). Đây là tái hiện nguyên văn `BSPWorker.exe!140046d60` (đã cảnh báo trong `R-17` §1); nên cân nhắc chặn `N` tối thiểu hoặc kiểm `b > a` trên tập không phẳng.
- **P2-3 — Đỉnh pinched non-manifold trong lòng lưới scanbody (`ivn/reg.py:581–615`):** `_scanbody_geometry` kiểm cạnh `group_count <= 2` và `_trace_boundary_loops` kiểm đỉnh thắt trên biên, nhưng hai vỏ kín chạm tại 1 đỉnh chung trong lòng vẫn qua kiểm định và trộn độ cong hai vỏ tại đỉnh đó.

## 4. Kết quả kiểm thử thực tế
- **Xác minh môi trường cô lập:**
  - `.venv`: `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V206/ivn/__init__.py`
  - `PythonSlicer` (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`): `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V206/ivn/__init__.py`
- **`PythonSlicer` trên 2 ca mẫu thật (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  - `real_lower` (`idx=0`): `status=ESTIMATED`, `method=pca_yaw`, `reasons=()`, `surface_rms_mm=0.375316`, `fitness=0.48125`, `n_inliers=1925`, `target_points=42409`, `converged=True`, `rotation_weight_3deg=1.005019`, `rotation_weight_15deg=1.0`, `stability=3/3` (`max_translation_dev_mm=4.82e-10`, `max_rotation_dev_deg=1.45e-09`).
  - `real_upper` (`idx=1`): `status=ESTIMATED`, `method=pca_yaw`, `reasons=()`, `surface_rms_mm=0.386969`, `fitness=0.499565`, `n_inliers=1723`, `target_points=34955`, `converged=True`, `rotation_weight_3deg=1.0`, `rotation_weight_15deg=1.0`, `stability=3/3` (`max_translation_dev_mm=4.58e-09`, `max_rotation_dev_deg=1.63e-08`).
- **`pytest` nhóm 13 file liên quan trên `.venv`:** `436 passed, 1 skipped in 223.84s` (gồm `slicer/ImplantVN/tests/test_reg_step.py`: `20 passed, 1 skipped`; `tests/test_v2_06_reg_bite_hardening.py`, `test_reg_auto.py`, `test_reg_crown.py`, `test_reg_extra.py`, `test_reg_init_triplet.py`, `test_reg_init_triplet_bsr.py`, `test_reg_stability.py`, `test_bite_extra.py`, `test_wp07c_bite.py`, `test_reg_bite_hardening.py`, `test_a1128_safety_hardening.py`, `test_audit_a1127_28.py`).
- **`pytest -v tests/test_audit_v206.py` trên `.venv`:** `13 passed, 1 xfailed in 5.05s` (`xfail(strict=True)` cho lỗi P1-1).
- **Portability & WP Gate:** `check_portability.py` -> `OK: 0 portability violations found.`
