VERDICT: PASS — P0: 0 · P1: 0 · P2: 2

# AUDIT-V221: kiểm chéo độc lập `team/V2-21` (`68b0037`, gốc `b3a5f13`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221` (nhánh `team/AUDIT-V221`, gốc `team/V2-21` `68b0037`), không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`, `scripts/`), không sửa `scripts/check_wp_gate.py` / `scripts/check_portability.py`, không push. Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6 + `PythonSlicer` 3.9.10 trên `real_lower` và `real_upper` cùng bộ phantom độc lập); **chưa** nghiệm thu lâm sàng hay chế tác thực tế.

## 1. Xác nhận môi trường, phạm vi diff và baseline

- **Worktree ban đầu sạch:** `git status --short` rỗng trước khi thêm tệp audit; `HEAD = 68b00375af03fbd324c5b681530b32b8b4c25275`, `git merge-base main HEAD = b3a5f13092932910b84e83d7a9830ad2d5004d54`.
- **Đường dẫn import `ivn`:**
  - `.venv` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/__init__.py`
  - `PythonSlicer` 3.9.10 (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/__init__.py`
- **Phạm vi `git diff b3a5f13..HEAD` (đúng 6 tệp của `V2-21`, 0 tệp UI hay `V2-10`/`V2-12`):**
  - [multi_implant.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/multi_implant.py) (+145/-1): chỉ bổ sung `ImplantSite`, `GuidePair`, `CommonPathCheck`, `_sleeve_solids`, `check_common_insertion_path`; giữ nguyên toàn bộ lõi GJK/EPA K4 (`ImplantSolid`, `implant_surface_distance_mm`, `inter_axis_angle_deg`, `check_implant_pairs`).
  - [planner.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/planner.py) (+156): bổ sung `MultiImplantLimits`, `SiteClearances`, `MultiImplantAssessment`, `_site_clearances`, `evaluate_multi_implant_plan`.
  - [bridge.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/bridge.py) (+338): vỏ ngoài cầu răng nghiên cứu `BridgeSupport`, `BridgeDesign`, `BridgeCollisionSettings`, `ConnectorSection`, `BridgeResult`, `build_bridge`.
  - [bench_v2_21_multi_implant.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/scripts/bench_v2_21_multi_implant.py) (+210)
  - [test_v2_21_multi_implant_bridge.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/tests/test_v2_21_multi_implant_bridge.py) (+318)
  - [V2-21_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/outputs/agent_mailbox/to_claude/V2-21_DONE.md) (+24)
- **Xác nhận hồi quy sẵn có ở baseline `b3a5f13`:** Chạy `pytest -q tests/test_audit_a1121_22.py -k test_preview_cleanup_and_no_promotion` tái hiện `2 failed` (`AttributeError: 'NoneType' object has no attribute 'SetSaveWithScene'` tại dòng 179). Nguyên nhân từ commit baseline `f6ad4f1` (`team/V2-14`, đã có trong `b3a5f13`): [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L737-L740) truy cập `result.metadata` trên mock thiếu thuộc tính này nên rơi vào `except Exception` và gọi `_clear_preview()` xóa `preview_node`. Không thuộc `V2-21`.

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2 (2 ghi chú kỹ thuật đúng phạm vi thiết kế):**
  1. **Kiểm hướng lắp máng tĩnh (không mô phỏng trượt qua undercut):** [multi_implant.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/multi_implant.py#L619-L667) kiểm tra tĩnh góc lệch từng trục so với `+Z` của `insertion_pose_lps`, góc phân kỳ mọi cặp, va chạm thân/lip sleeve và chiều dài mũi khoan theo kit; hàm chưa mô phỏng trượt động 3D thân máng qua vùng lẹm (undercut) mô mềm/răng — đúng giới hạn đã nêu rõ trong docstring `CommonPathCheck`.
  2. **Giới hạn ngữ cảnh lân cận của `build_bridge`:** [bridge.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/ivn/bridge.py#L301-L302) giới hạn `len(design.adjacent_meshes) <= 2` (tương thích `resolve_collisions_bsr`), tạo vỏ ngoài sáp chẩn đoán (`ESTIMATED`, chưa có rãnh vít/mặt dán nội bộ) với phần trăm xấp xỉ tiết diện connector theo lưới SDF `spacing_mm`.

## 3. Probe phản ví dụ độc lập (`tests/test_audit_v221.py`)

Đã viết [test_audit_v221.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V221/tests/test_audit_v221.py) (**13/13 passed in 12.50s**):
- **GJK K4 & đa trụ (`ivn/multi_implant.py`):** giữ nguyên `ImplantSolid`, `implant_surface_distance_mm` (cách, tiếp xúc trong `CONTACT_TOL_MM`, xuyên giải tích), `inter_axis_angle_deg` (có hướng/vô hướng), `check_implant_pairs`. Kiểm cặp xa (R11/R14 lệch 18° dù cặp kề nhỏ), cả nhóm đảo trục 180°, va chạm chỉ ở lip sleeve (`LipSpec(8.5, 1.0)`), từ chối fail-closed khi `det <= 0` (phản chiếu), scale != 1, `NaN`/`Inf`/âm/`bool`, thiếu kit/mũi khoan không đủ dài.
- **Tách xoang phantom & UNKNOWN (`ivn/planner.py`):** hàm trên có `maxillary_sinus` đo đúng `sinus_mm` trừ `error_budget_mm` & `conservative_clearance_bound_mm`; khi thiếu `maxillary_sinus` (`None`), mask toàn `False`, hoặc mask cắt biên FOV (`audit_sinus_fov().truncated`) đều giữ `sinus_mm = None`, gắn `sinus_unknown` và `blocked = True`; hàm dưới thiếu `maxillary_sinus` không bị lỗi giả nhưng thiếu `mandibular_canal` bị `canal_unknown` + `blocked = True`.
- **Cầu răng & kiểm va chạm (`ivn/bridge.py`):** bắt buộc đủ `BridgeCollisionSettings` và `CrownTiBaseParams` (`backend="sdf"`, từ chối `None`, `vtk_boolean`, `NaN`/`Inf`, khe âm, `gap_mm` làm mỏng thành), từ chối `BridgeSupport(confirmed=False)` và mão cũ lệch khỏi hướng lắp mới (`misses the confirmed support`), từ chối xuyên vào `gingival_mesh` / `opposing_mesh` / `adjacent_meshes` / mão trụ cũ mà không làm biến đổi `crown_mesh` gốc. Đầu ra qua nhiều phép quay/tịnh tiến `SO(3)` đều kín `1` mảnh, `Euler = 2`, `0` tự giao, bất biến tọa độ địa phương `< 1e-8` mm, connector đúng tiết diện elip, giữ nhãn `ESTIMATED` và `requires_doctor_confirmation=True`.

## 4. Kết quả thực thi bắt buộc

- **Pytest (`-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, không chạy full suite):**
  - Nhóm tệp chỉ định (`tests/test_audit_v221.py`, `tests/test_v2_21_multi_implant_bridge.py`, `tests/test_v2_02_*.py`, `tests/test_v2_03_*.py`, `tests/test_v2_04_*.py`, `tests/test_v2_10_*.py`, `tests/test_v2_12_*.py`, `tests/test_crown_eval.py`): **239 passed in 102.13s**.
  - Chạy riêng `tests/test_audit_v221.py`: **13 passed in 12.50s**.
- **`PythonSlicer` 3.9.10 UTF-8 (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  - `scripts/bench_v2_21_multi_implant.py`: exit 0 (1m48s), `ivn.__file__` trỏ đúng `AUDIT-V221/ivn/__init__.py`:
    - `real_lower` (R45–47): `status=ESTIMATED`, `blocked=true` (`bone_wall_mm=-0.2`), `canal_mm=[5.067, 6.169]`, `sinus_mm=null`, `platform_mm=14.0`, `center_mm=12.95328`, `surface_mm=9.45808`, `angle_deg=6.0`, `sleeve_mm=8.42691`, cầu `12520` mặt, `1` mảnh, `Euler=2`, `0` tự giao, `2` connector `8.165 mm²`, `sleeve_collision_blocked=true`, `antagonist_collision_blocked=true`.
    - `real_upper` (R14–16): `status=ESTIMATED`, `blocked=true` (`["sinus_unknown", "bone_wall_clearance"]`), `canal_mm=null`, `sinus_mm=null` (**không bịa xoang**), `bone_wall_mm=-0.2`, `angle_deg=6.0`, `sleeve_mm=8.42691`, cầu `9532` mặt, `1` mảnh, `Euler=2`, `0` tự giao, `2` connector `8.165 mm²`, `sleeve_collision_blocked=true`, `antagonist_collision_blocked=true`.
- **Portability & WP Gate:**
  - `scripts/check_portability.py`: `OK: 0 portability violations found.`
  - `scripts/check_wp_gate.py --wp AUDIT-V221 --base team/V2-21`: `OK: WP AUDIT-V221 passed anti-shortcut & anti-overfit gate.`
