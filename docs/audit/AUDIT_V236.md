VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V236: kiểm chéo độc lập `team/V2-36` (`f4b164b`, nền `main` `91b7118`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236` (nhánh `team/AUDIT-V236` từ `team/V2-36` `f4b164bc1f318d282aee443482271cdca9e2a5a3`, nền `main` `91b7118519b0d5f22b888093b105413d74dcbd43`), không sửa mã sản phẩm, chỉ kiểm tra diff, chạy kiểm thử hồi quy, probe giải tích & Qt/MRML trên `.venv` Python, `PythonSlicer` và `Slicer 5.8.1`, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR`, cùng các ca phantom tổng hợp); chưa chạy trên máy trạm Windows thật.

## 1. Phạm vi `git diff main...HEAD`

- **5 tệp (`+902 / -29` dòng):**
  - [reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py) (`+159`)
  - [reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py) (`+201`)
  - [slicer_reg_fit_bite_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/scripts/slicer_reg_fit_bite_check.py) (`+263`)
  - [test_v2_36_reg_fit_bite_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/tests/test_v2_36_reg_fit_bite_ui.py) (`+283`)
  - [V2-36_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/outputs/agent_mailbox/to_claude/V2-36_DONE.md) (`+25`)
- **Các tệp lõi được giữ nguyên (`git diff main...HEAD` rỗng):** `ivn/`, `slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py`, `slicer/ImplantVN/ImplantVNLib/ui/session_panel.py`, `slicer/ImplantVN/ImplantVNLib/logic/session_state.py`, `scripts/slicer_reg_drag_check.py`.

## 2. Xác minh checklist an toàn & kỹ thuật

1. **An toàn `ReviewGraph` / Undo trong [reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L473-L502) (`_record_demo_preview`):**
   - Chỉ gọi `adapter._live_edit("registration", values, automatic=True)` khi **đồng thời** thỏa: `s.demo_mode` là `True`, `not s.is_clinic_case()` (`data_kind != "LOCAL_CLINIC_CBCT"`), `self._enabled()` là `True`, `self._auto_pose is not None`, `self._preview_pose is not None`, `not s.gate.is_intake_blocked`, không có bất kỳ mốc FIT nào (`not any(values["registration_landmarks_lps"][:2])`), và **toàn bộ** `registration` cùng các artifact phụ thuộc (`graph.downstream("registration")`) đều đang ở trạng thái `"draft_ai"`.
   - Khi là ca phòng khám (`LOCAL_CLINIC_CBCT`, cả ở chế độ `demo` và `audit`), khi `registration` đang `"approved"` / `"under_review"` / `"edited_by_clinician"` / có artifact phụ thuộc đã chỉnh sửa, hoặc khi có mốc FIT, `_record_demo_preview` thoát sớm và `ReviewGraph` bắt buộc tăng phiên bản sang `"edited_by_clinician"` theo luồng chuẩn; `ShellSession.approval_blocker(4)` vẫn luôn chặn duyệt khi chưa có QC FIT + HELD-OUT + độ ổn định đạt chuẩn.
2. **`BSP-M4-02` — Tách biệt FIT và HELD-OUT ([reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L102-L155), [L375-L461](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L375-L461), [L578-L661](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L578-L661)):**
   - `_pairs`, `fit_landmark_pairs`, `heldout_pairs` chặn thiếu cặp, lệch số lượng, trùng điểm trong cùng tập hoặc trùng giữa FIT và HELD-OUT trước khi trích xuất bề mặt CBCT hay chạy P2V.
   - `_exclude_vertices` / `_unpicked` loại bỏ các đỉnh HELD-OUT và tam giác liên thuộc khỏi lưới IOS, bề mặt CBCT (`evaluate_registration`), vùng mẫu P2V (`refine_p2v`), và bề mặt răng AI (`propose_auto_registration`), đồng thời cắt đồng bộ `crown_vertex_mask` ở chế độ `crown`.
   - Trên phantom xoay `(11°, -8°, 23°)` và `(11°, -8°, -61°)`, thay đổi cặp `eval_cbct` giữ nguyên ma trận `transform_ios_to_cbct` từng bit (`zero leakage`) và `fit_rms_mm`; TRE đo đúng `5.925e-15` / `9.587e-15 mm` khi sạch và `1.118034 mm` ($\sqrt{1.25}$) với `heldout_tre_mm` chặn gate khi nhiễu `[0.3, 0.4, 0]` và `[0, 0, 1.5] mm`.
   - Cổng G1–G3 trong `ivn/` không thay đổi.
3. **`BSP-M4-05` — Ngăn gập Khớp cắn / Scanbody ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L188-L240), [reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L169-L255)):**
   - `self._bite_group` dùng `ctk.ctkCollapsibleButton` với `collapsed = True` mặc định (và khi đổi ca).
   - `bite_scan_qc` từ chối chọn trùng lưới/tên lưới, thiếu `meta.bite_config` hoặc `upper_to_cbct` (hàm dưới), thiếu `meta.scanbody` gắn đúng tên lưới nguồn/đích và SHOT hợp lệ. Trên `real_lower` và `real_upper` (chỉ có 2 lưới, thiếu lưới cắn riêng và SHOT), toàn bộ `9` tổ hợp Bite và `3` tổ hợp Scanbody mỗi ca đều trả `BLOCKED`, `requires_doctor_confirmation=True`, không bịa RMS và không ghi tư thế hay `ReviewGraph`. Trên dữ liệu phantom hợp lệ, kết quả là `ESTIMATED` với `requires_doctor_confirmation=True`.
4. **`AUDIT-V231 P2-2` — Bảo vệ thế hệ timer `_PoseTimer` ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L28-L67), [L858-L868](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L858-L868)):**
   - Mỗi lần `_PoseTimer.start()` tạo một `qt.QTimer` riêng gắn vào `self._pending`; `stop()` gán `self._pending = None`, dừng và gọi `deleteLater()` trên timer cũ; `_fire(timer)` bỏ qua nếu `timer is not self._pending`.
   - `_recheck_pose()` kiểm tra thêm `not self._enabled() or self._bundle is not self.session.demo_bundle`. Phát lại timeout cũ sau `Undo`, `Open`, đổi bước, đổi ca và `clear_scene()` / `mrmlScene.Clear(0)` không ghi đè tư thế mới và không xóa `_preview_pose`.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý nhỏ, không chặn merge)**
  1. **P2-1 ([reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L120-L155)):** `heldout_pairs` và `_unpicked` so khớp tọa độ bằng phép bằng tuyệt đối (`==`). Khi điểm đặt bám đúng đỉnh lưới, việc tách đỉnh và chặn trùng khớp chính xác từng bit; nếu điểm đặt nằm trên mặt tam giác hoặc lệch sai số dấu phẩy động rất nhỏ so với đỉnh lưới / mốc FIT, `_unpicked` không loại các đỉnh lân cận (không gây rò rỉ trong `ivn.reg` vì `eval_landmarks_*` vẫn chỉ được đo sau khi khóa cứng `T_total`).
  2. **P2-2 ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V236/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L473-L502)):** Sau khi `_record_demo_preview` ghi nhận một chỉnh sửa xem trước ở chế độ demo (giữ `ReviewGraph` ở `draft_ai`), nếu người dùng bấm `Undo` (`CADCommandStack.undo()`), `CADCommandStack._apply()` vẫn chuyển `registration` sang `edited_by_clinician` (an toàn vì không bao giờ duyệt và vẫn chịu `approval_blocker(4)`). (Kèm giới hạn phạm vi: kiểm chứng thực hiện trên macOS, chưa chạy trên máy trạm Windows thật.)

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`) & `PythonSlicer` VTK

- `slicer/ImplantVN/tests/test_v2_36_reg_fit_bite_ui.py`, `slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py`, `slicer/ImplantVN/tests/test_reg_step.py`, `tests/contracts/test_wp07c_bite.py`, `tests/test_v2_06_reg_bite_hardening.py`, `slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py`:
  → **179 passed, 1 skipped in 84.92s** (exit `0`; 1 skipped trong `.venv` do thiếu `vtk`).
- `PythonSlicer` 3.9.10 chạy riêng `test_vtk_cbct_surface_preserves_ijk_to_lps_affine` từ `test_reg_step.py`:
  → **PYTHON_SLICER_VTK_TEST_PASS** (exit `0`).

### 4.2. Probe giải tích & phản ví dụ độc lập

- **`.venv` Python (inline probes, không sửa mã nguồn):**
  - Phantom xoay `(11°, -8°, 23°)` và `(11°, -8°, -61°)` với `seed=36`: `clean_tre = 5.925e-15` và `9.587e-15 mm`; khi nhiễu `eval_cbct` thêm `[0.3, 0.4, 0]` và `[0, 0, 1.5] mm`, ma trận `transform_ios_to_cbct` giữ nguyên từng bit (`bit_identical=True`), `bad_tre = 1.118034 mm` (lý thuyết $\sqrt{1.25} = 1.118034\text{ mm}$), bị chặn bởi `heldout_tre_mm`.
  - Ca `LOCAL_CLINIC_CBCT` (cả `demo` và `audit` mode) và artifact `approved` (ở `demo` mode, không có FIT): `ReviewGraph` đều tăng `version` sang `edited_by_clinician`, không bị bỏ qua.
  - Mốc FIT thiếu (`2` điểm), lệch số lượng (`4` vs `3`), trùng trong IOS/CBCT, và thẳng hàng đều ném `reg.RegistrationError` (fail-closed).
- **`PythonSlicer` trên `real_lower` và `real_upper` (`IMPLANTVN_DEMO_BUNDLE_DIR`):**
  - `REAL_BITE_SCANBODY real_lower: meshes=2, bite_combos=9 BLOCKED, scanbody_combos=3 BLOCKED` (exit `0`).
  - `REAL_BITE_SCANBODY real_upper: meshes=2, bite_combos=9 BLOCKED, scanbody_combos=3 BLOCKED` (exit `0`).

### 4.3. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/slicer_reg_fit_bite_check.py`:** exit `0` (`2m44s`).
   - `real_lower`: `FIT 4/4, HELD-OUT 2/2, TRE (RMS) 0.451601 mm, FIT RMS 0.246102 mm, surface RMS 0.417202 mm, gates ('target_coverage_ratio', 'reference_tooth_count', 'translation_dispersion')`
   - `real_upper`: `FIT 4/4, HELD-OUT 2/2, TRE (RMS) 0.397134 mm, FIT RMS 0.497619 mm, surface RMS 0.400046 mm, gates ('target_coverage_ratio', 'reference_tooth_count', 'icp_run_failed', 'no_successful_run', 'stability_not_converged')`
2. **`Slicer 5.8.1 --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_reg_fit_bite_check.py --exit-after-startup`:** exit `0` (`4m42s`).
   - `[V2-36] real_lower PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph` (`TRE 0.451601 mm`, `FIT RMS 0.246102 mm`, `surface RMS 0.417202 mm`)
   - `[V2-36] real_upper PASS FIT, HELD-OUT, blocked bite/SHOT, stale Undo/Open/step, graph` (`TRE 0.397134 mm`, `FIT RMS 0.497619 mm`, `surface RMS 0.400046 mm`)
   - `[V2-36] PASS case switch and scene close`
3. **`Slicer 5.8.1` `scripts/slicer_reg_drag_check.py`:** exit `0` (`2m2s`).
   - `[V2-27] real_lower PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.696112 -> 0.049571 mm, P2V RMS 0.345374 mm`
   - `[V2-27] real_upper PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.853818 -> 0.093154 mm, P2V RMS 0.316796 mm`
   - `[V2-27] scene close PASS`
4. **`Slicer 5.8.1` `scripts/slicer_session_roundtrip_check.py`:** exit `0` (`3m12s`).
   - `[V2-31] real_lower PASS undo/redo x6, apex=0.000 mm, canal=3, landmarks=4 groups, window=1, graph+log exact`
   - `[V2-31] real_upper PASS undo/redo x5, apex=0.000 mm, canal=0, landmarks=4 groups, window=1, graph+log exact`
   - `[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths`
5. **`Slicer 5.8.1` `scripts/slicer_chairside_check.py`:** exit `0` (`8m18s`).
   - `[V2-UX] real_lower four PASS overlay=58.92s preview=90.89s drag=1 clicks=6 changes=[2, 3, 4] elapsed=124.85s`
   - `[V2-UX] real_lower nine-demo PASS overlay=59.93s preview=90.75s drag=1 clicks=7 changes=[4, 7, 9] elapsed=124.11s`
   - `[V2-UX] real_lower audit BLOCKED S2 requires S1 review clicks=2 changes=[] elapsed=23.69s`
   - `[V2-UX] real_upper four PASS overlay=35.31s preview=53.72s drag=1 clicks=6 changes=[2, 3, 4] elapsed=80.78s`
   - `[V2-UX] real_upper nine-demo PASS overlay=34.77s preview=54.00s drag=1 clicks=7 changes=[4, 7, 9] elapsed=81.17s`
   - `[V2-UX] real_upper audit BLOCKED S2 requires S1 review clicks=2 changes=[] elapsed=9.25s`
   - `[V2-UX] scene close PASS`

### 4.4. Portability, Windows Readiness & WP Gate

- `scripts/check_portability.py`: `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_windows_readiness.py`: `Windows readiness: 248 files, 0 findings (advisory)` (exit `0`).
- `scripts/check_wp_gate.py --wp V2-36 --base main`: `OK: WP V2-36 passed anti-shortcut & anti-overfit gate.` (exit `0`).
