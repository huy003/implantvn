# AUDIT-V206R: Tái thanh tra độc lập nhánh `team/V2-06` (`016c39c`, đối chiếu `caf9193..016c39c`)

**VERDICT: PASS** (0 P0, 0 P1, 0 P2 chặn merge — P1-1 và 3 mục P2 từ `AUDIT-V206` đều đã được khắc phục và vượt qua tái tấn công độc lập)

Thanh tra độc lập: Antigravity / Gemini (khác hãng với `codex7`), 14/12/2026. Chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V206R` (nhánh `team/AUDIT-V206R`, không chạm `implantvn/` chính, không sửa `ivn/`, `slicer/`, `config/`).

## 1. Xác minh cô lập môi trường (`import ivn`)
- `.venv` (`/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python`, `PYTHONPATH=.`): `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V206R/ivn/__init__.py`.
- `PythonSlicer` (`/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH=.`): `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V206R/ivn/__init__.py` (Python 3.9.10, VTK 9.2.20230607).

## 2. Soi diff `caf9193..016c39c` và `team/AUDIT-V206..HEAD -- tests/test_audit_v206.py`
- **`git diff team/AUDIT-V206..HEAD -- tests/test_audit_v206.py` (`1 file changed, 14 insertions(+), 22 deletions(-)`):**
  - P1 (`test_audit_scanbody_consensus_order_independence`): chỉ gỡ decorator `@pytest.mark.xfail(strict=True, ...)`; giữ nguyên toàn bộ dữ liệu và assertion.
  - 3 quan sát P2: cập nhật đúng 3 đoạn sang `with pytest.raises(reg.RegistrationError):` và giữ nguyên nguyên văn đầu vào:
    1. `test_audit_coplanar_fdi_mirror_behavior_and_surface_fail_closed`: giữ nguyên `pts_planar` và `pts_mirror`, kiểm tra `tooth_initial_pose` nâng `RegistrationError`, giữ nguyên phần kiểm tra `propose_ios_to_cbct` fail-closed (`STATUS_UNKNOWN`, `transform_ios_to_cbct is None`).
    2. `test_audit_scanbody_small_n_and_degenerate_geometry`: giữ nguyên `h_small = np.array([-10.0] + [0.0] * 17 + [2.0])` (`N=19`), kiểm tra `reg._scanbody_scores` nâng `RegistrationError`.
    3. `test_audit_scanbody_pinched_interior_vertex_observation`: giữ nguyên `v_pinch, f_pinch`, kiểm tra `reg._scanbody_target_scores` nâng `RegistrationError`.
- **Sửa lỗi sản phẩm trong `caf9193..016c39c`:**
  - `ivn/reg_auto.py:429-470` (`_scanbody_consensus`): chuẩn hóa thứ tự cặp `(src, dst)` bằng `np.lexsort`, duyệt hết `combinations(range(len(src)), 3)` (bỏ giới hạn sớm và bỏ kiểm mơ hồ giữa vòng lặp), thu thập `(n, sum(residual**2), t)`, chọn nghiệm thắng toàn cục `min(candidates, key=lambda c: (-c[0], c[1]))` (ưu tiên `n` lớn nhất, hòa theo tổng `d²` nhỏ nhất), rồi mới kiểm tra mơ hồ (`n >= best_n * cfg.ambiguity_score_ratio` và tách biệt góc/dịch) so với `best_pose`.
  - `ivn/reg.py:49-50, 541-547` (`tooth_initial_pose`) + `ivn/reg_auto.py:630-631` (`propose_ios_to_cbct`): khi `_landmarks_chirality_degenerate(src, dst)` (phẳng hoặc `<4` cặp), kiểm `normal @ pose[:3, :3] @ normal <= 0` để chặn phép lật 180° từ phản chiếu phẳng bằng `_AmbiguousToothPose(RegistrationError)`; `propose_ios_to_cbct` bắt `_AmbiguousToothPose` và trả `STATUS_UNKNOWN`, `transform_ios_to_cbct=None`.
  - `ivn/reg.py:579-582` (`_scanbody_scores`): chặn `ranks[0] == 0` (`N <= 19`) bằng `RegistrationError`.
  - `ivn/reg.py:596-608` (`_scanbody_geometry`): gọi `_pinch_vertices(f, et, len(v)).any()` từ `ivn/mesh_ops.py:158-177`, chặn đỉnh non-manifold ở cả mặt đích A (`_scanbody_target_scores`) và mặt nguồn B (`_scanbody_source_edges`).
  - `tests/test_v2_06_reg_bite_hardening.py`: bổ sung 3 test cho FDI phẳng nghiêng 55°/yaw 180°, `N=2..19` và hòa `4-4` + đối thủ xa.

## 3. Tái tấn công phản ví dụ (Adversarial Probes)
- **P1-1 (`_scanbody_consensus`):**
  - 120 hoán vị ngẫu nhiên của bộ 20 cặp (14 inlier thật + 6 outlier tạo 2 bộ ba đối thủ): 120/120 lần trả đúng `n=14` và cùng `pose` (`atol=1e-12`).
  - Hòa `4-4` và `14-14` với khác `d²`: khi đối thủ gần (`shift = 2 mm < 8 mm`), 30/30 (cho `4-4`, cả hai chiều gán sai số) và 25/25 (cho `14-14`) hoán vị luôn chọn nghiệm có `d²` nhỏ hơn (`atol=1e-12`). Khi đối thủ xa (`shift >= 8 mm`), 20/20 (`4-4`) và 15/15 (`14-14`) hoán vị đều nâng `AutoRegError("Ambiguous scanbody SAC")`.
  - Đối thủ xa có support nhỏ hơn (`14` thắng vs `12` xa, `12 < 14 * 0.9`): 25/25 hoán vị trả `n=14`, không báo mơ hồ giả.
  - Trộn 6 cặp cộng tuyến sai pose cùng 14 inlier thật: 25/25 hoán vị bỏ qua bộ ba cộng tuyến và trả đúng `n=14` (`atol=1e-12`).
- **P2-1 (`tooth_initial_pose` & `propose_ios_to_cbct`):**
  - Mặt phẳng nghiêng `55°` quanh trục X, Y, và `[1, 1, 0]` cho cả hai hàm `"upper"`/`"lower"` và cả `3` lẫn `4` cặp FDI: `yaw 180°` quanh pháp tuyến mặt phẳng nghiêng vượt qua với sai số `<= 1e-12`; phản chiếu trong chính mặt phẳng nghiêng `55°` bị `tooth_initial_pose` bác bằng `RegistrationError` và `propose_ios_to_cbct` trả `STATUS_UNKNOWN`, `transform_ios_to_cbct is None`.
- **P2-2 (`_scanbody_scores`):**
  - `N = 2..19` với ngoại lai âm (`-10.0`), ngoại lai dương (`+10.0`), và `linspace(-1, 1, N)`: tất cả đều nâng `RegistrationError`.
  - `N = 20` với 1 ngoại lai âm (`[-10.0] + [0.0]*18 + [2.0]`) hoặc 1 ngoại lai dương (`[-2.0] + [0.0]*18 + [10.0]`): các đỉnh phẳng `0.0` nhận điểm `-1.0` (không lọt `[0.60, 0.95]`). Ghi chú kỹ thuật không chặn merge: tại `N = 20`, `int(0.95 * 20) = 19 = N - 1` (`max(h)`, khớp đúng công thức `BSPWorker!140046d60` và test `test_rank_indices_clipping_and_closed_score_interval`).
- **P2-3 (`_scanbody_target_scores` & `_scanbody_source_edges`):**
  - Hai vỏ kín icosphere chạm nhau tại 1 đỉnh chung và hai tứ diện kín (cạnh sắc `> 40°`) chạm nhau tại 1 đỉnh chung: cả A (`_scanbody_target_scores`) và B (`_scanbody_source_edges`) đều bác bằng `RegistrationError`.

## 4. Kết quả kiểm thử và cổng kiểm soát
- **`.venv` (`pytest -q -n 1` nhóm 14 file):** `452 passed, 1 skipped in 411.60s` (`test_reg_step.py`, `test_wp07c_bite.py`, `test_reg_bite_hardening.py`, `test_a1128_safety_hardening.py`, `test_audit_a1127_28.py`, `test_audit_v206.py`, `test_bite_extra.py`, `test_reg_auto.py`, `test_reg_crown.py`, `test_reg_extra.py`, `test_reg_init_triplet.py`, `test_reg_init_triplet_bsr.py`, `test_reg_stability.py`, `test_v2_06_reg_bite_hardening.py`; 1 skip là `test_vtk_cbct_surface_preserves_ijk_to_lps_affine` do `.venv` không có VTK).
- **`PythonSlicer` UTF-8 + `pytest 8.4.2` (`slicer/ImplantVN/tests/test_reg_step.py`):** `21 passed in 10.02s` (đã chạy cả VTK test `test_vtk_cbct_surface_preserves_ijk_to_lps_affine`).
- **`PythonSlicer` UTF-8 trên 2 ca mẫu thật (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, `reg_step.propose_auto_registration`):**
  - `real_lower` (`idx=0`): `status=ESTIMATED`, `method=pca_yaw`, `reasons=()`, `surface_rms_mm=0.375316`, `fitness=0.48125`, `n_inliers=1925`, `target_points=42409`, `converged=True`, `rotation_weight_3deg=1.005019`, `rotation_weight_15deg=1.0`, `stability=3/3` (`max_translation_dev_mm=4.82e-10`, `max_rotation_dev_deg=1.45e-09`).
  - `real_upper` (`idx=1`): `status=ESTIMATED`, `method=pca_yaw`, `reasons=()`, `surface_rms_mm=0.386969`, `fitness=0.499565`, `n_inliers=1723`, `target_points=34955`, `converged=True`, `rotation_weight_3deg=1.0`, `rotation_weight_15deg=1.0`, `stability=3/3` (`max_translation_dev_mm=4.58e-09`, `max_rotation_dev_deg=1.63e-08`).
- **Portability & WP Gate:** `check_portability.py` -> `OK: 0 portability violations found.`; `check_wp_gate.py --wp AUDIT-V206R --base team/V2-06` -> pass.
