VERDICT: PASS (0 P0, 0 P1, 0 P2)

# AUDIT-V210: kiểm chéo độc lập `team/V2-10` (`f98bdeb`, gốc `087ab46`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V210` (nhánh `team/AUDIT-V210`), không sửa code sản phẩm (`ivn/`, `slicer/`, `config/`). Đã thêm bộ probe phản ví dụ [test_audit_v210.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V210/tests/test_audit_v210.py). Mức kiểm chứng: kỹ thuật trên macOS (synthetic + 2 ca mẫu `real_lower`/`real_upper` trong `PythonSlicer` UTF-8 và `Slicer 5.8.1` Qt/MRML); **chưa** chạy Windows, **chưa** nghiệm thu lâm sàng.

## 1. Xác nhận môi trường và phạm vi diff

- `.venv` (Python 3.14.6): `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V210/ivn/__init__.py`.
- `PythonSlicer` (3.9.10, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`) & `Slicer 5.8.1` Qt/MRML: `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V210/ivn/__init__.py`.
- `git diff 087ab46..HEAD`: 12 file (`config/presets/crown_size_bsr_observed.json`, `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json`, `ivn/crown.py`, `ivn/crown_eval.py`, `ivn/plan_default.py`, `ivn/plan_refine.py`, `ivn/vns_refine.py`, `outputs/agent_mailbox/to_claude/V2-10_DONE.md`, `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py`, `slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py`, `slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py`, `tests/test_v2_10_crown_guard_autoplan.py`).

## 2. Kết quả đối chiếu BSR / OSS & Probe phản ví dụ

### R11-CROWN-SIZE-GUARD (`ivn/crown.py`, `ivn/crown_eval.py`, `logic/prosthetic_step.py`)

- **BSR & OSS:** Khớp `BlueSkyPlan.exe_7427C8405226!0x1414444d0` (trừ `0.2` chỉ ở trục local X trước khi kiểm `X - 0.2 ∈ [2.5, 25.0]`, `Y ∈ [1.0, 20.0]`, `Z ∈ [3.0, 25.0]`, dịch tâm `<= 15.0 mm`), `R_A_autoplacement_L3.md`, `R_A_verification.md`, và đối chiếu `opensource/Dental-CBCT-Viewer/src/core/toothSetup.ts` (`MAX_CROWN_EXTENT_MM = 25`, không co mão).
- **Biên & ±1 ULP (`nextafter`):** `X ∈ [2.7, 25.2]`, `Y ∈ [1.0, 20.0]`, `Z ∈ [3.0, 25.0]` nhận đúng biên và `-1/+1 ULP` phía trong; chặn ngay ở `1 ULP` phía ngoài (`CrownEvalError`), **không** tự động co mão (`np.ptp` giữ nguyên giá trị).
- **Dịch tâm 3D & xoay bất kỳ:** `||(9, 0, 12)|| == 15.0 mm` hợp lệ; `nextafter(15.0, +inf)` và `||(9, 1, 12)|| = 15.0333 mm` bị chặn. 4 phép xoay `SO(3)` ngẫu nhiên tại biên cực đại `(25.2, 20.0, 25.0)` bảo toàn kích thước local và không bị world-AABB làm sai lệch.
- **Đầu vào lỗi / phản chiếu / preset sai nguồn:** `bool`, `NaN`, `±Inf`, chuỗi, số phức, trục 0/không đơn vị/cùng phương, frame khác `CBCT_LPS`, ma trận phản chiếu (`det = -1` qua `assert_rigid` / `preview_pose_vns`), preset thiếu/sai `preset_source`/`preset_id`/`status_label`/`requires_doctor_confirmation` hoặc `x_correction_mm > 0` / `max_shift_mm < 0` đều fail closed.
- **`draft_tibase_inputs`:** Dùng `reference_center_lps` neo theo nền/trục implant; chặn `ProstheticStepError` khi chiều cao phục hình ngoài `[3.0, 25.0]` mm ở biên `±1 ULP` mà không co mão.

### R15-AUTOPLAN-UI-BRANCH (`ivn/plan_default.py`, `ivn/plan_refine.py`, `ivn/vns_refine.py`, `logic/implant_edit.py`, `ui/implant_edit.py`)

- **BSR & OSS:** Khớp chuỗi `EXE!1406d5470 → 14143b0e0(1) → 141439880 → 1414368c0` và VNS `141435db0 → 141477ad0`; loại hẳn phạt mật độ voxel `141439020 → 14144eef0 → 14144e590 → 141487840` khỏi chọn/kiểm/duyệt, đối chiếu `opensource/dentistry-implant-planner/dentistry/plan_safety.py`. R11 tách riêng qua `vns_refine.compare_r11`.
- **Bất biến theo gain (`0.47 / 1.0 / 2.6`) & voxel vỏ `0.5 mm`:** Trên cùng seed (mẫu BSR cho chi phí vỏ `0 / 37.5 / 37.5`), `plan_default` cho `refined` và `candidates` trùng khớp hoàn toàn, `density_penalty_applied=False`, `r11_comparison.status="skipped"`. `improves_seed` và `refine_candidates` từ chối mọi ứng viên giả mạo điểm tổng hợp hoặc `density_penalty`/`voxel_penalty` nếu vi phạm hình học/cổng an toàn.
- **Hủy / kéo giữa lúc VNS đang tính (synthetic + `Slicer 5.8.1` Qt/MRML):** Khi kéo/đổi pose (`set_platform` / transform MRML) hoặc đổi bước giữa lúc luồng VNS đang chạy (kể cả khi worker hoàn thành trước lúc kiểm tra cờ hủy), `_clear_autoplan` đặt `_autoplan_cancel`, xóa `_autoplan_key` và `autoplan_label`, còn `_finish_autoplan` loại bỏ gợi ý cũ. Gợi ý giữ nhãn `ESTIMATED` / `An toàn UNKNOWN` tách riêng khỏi báo cáo an toàn; `editor.current_pose`, `session.real_seed` (L8) và `ReviewGraph` không bị ghi đè.

### Ghi nhận nhỏ (không chặn)

- `load_crown_size_preset` khi `min_xyz_mm`/`max_xyz_mm` chứa `bool` hoặc sai kích thước ném `CrownError` (lớp cha của `CrownEvalError`) từ `_validate_vec3` trước khi vào nhánh `except` của `load_crown_size_preset`; vẫn fail closed.
- `autoplan_preview_key` kiểm theo `id()` của `bundle.masks[k]` (không băm lại mảng); với luồng UI bình thường mask không bị sửa tại chỗ.

## 3. Kiểm chứng thực thi

- **`.venv` (`pytest -q -n 1`, không chạy full suite):**
  - Nhóm `V2-10`, `V2-02`, `V2-12`, `audit_v202*`, `audit_v212`, `audit_a1121_22`, `implant_edit`, `prosthetic_step`, `test_audit_v210`: **375 passed, 2 skipped, 1 xfailed** in `150.30s` (gồm 35 probe mới trong `tests/test_audit_v210.py` và 1 xfail sẵn có `test_box_resting_on_groove_floor_measures_zero`).
- **`PythonSlicer` 3.9.10 UTF-8 trên `real_lower` & `real_upper`:**
  - `draft_tibase_inputs`: PASS cả hai ca (mão 258 đỉnh / 512 mặt, Ti-base 202 đỉnh / 400 mặt); chặn `shift > 15 mm` và chiều cao `< 3 mm` / `> 25 mm` không co mão.
  - Bước 7 `preview_autoplan`: khe tự nhiên trả `NO_MEASURABLE_SEED`, `safety="UNKNOWN"`; cột xương đủ chiều dài (D4 L10) chạy 50 lượt K15 cho gợi ý `ESTIMATED` trùng khớp tuyệt đối qua cả 3 gain `0.47 / 1.0 / 2.6`, `density_penalty_applied=False`, `ReviewGraph` và `L8` nguyên vẹn.
- **`Slicer 5.8.1` Qt/MRML (`real_lower` & `real_upper`):**
  - Bước 4 ghép tự động → Bước 7 xem gợi ý VNS (`1.75s` / `0.62s`), kéo transform MRML giữa lúc VNS đang chạy → hủy sạch, xóa nhãn cũ, L8 & `ReviewGraph` không đổi → Bước 6 Ti-base + mão kín (`133832` / `158938` mặt). 0 traceback, thoát `0`.
- **Portability & WP Gate:**
  - `check_portability.py`: `OK: 0 portability violations found.`
  - `check_wp_gate.py --wp AUDIT-V210 --base team/V2-10`: `OK`.
