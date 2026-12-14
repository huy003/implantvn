VERDICT: PASS (0 P0, 0 P1, 3 P2)

# AUDIT-V214: kiểm chéo độc lập `team/V2-14` (`f6ad4f1`, gốc `eaa8bfb`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214` (nhánh `team/AUDIT-V214`, gốc `team/V2-14` `f6ad4f1`), không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`) hay `scripts/check_wp_gate.py` / `scripts/check_portability.py`, không push. Mức kiểm chứng: kỹ thuật trên macOS (probe phản ví dụ độc lập + 9 tệp pytest + `Slicer 5.8.1` Qt/MRML trên cả `real_lower` và `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR`); **chưa** chạy Windows, **chưa** chạy full suite backend, **chưa** nghiệm thu lâm sàng (mốc nướu & pose kéo là mô phỏng kỹ thuật).

## 1. Xác nhận môi trường và phạm vi diff

- `.venv` (Python 3.14.6): `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/ivn/__init__.py`.
- `PythonSlicer`: `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/ivn/__init__.py`.
- Commit `f6ad4f1` (`git diff eaa8bfb..HEAD`, 5 tệp, `+737 / -39` dòng) so với [V2-14_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/outputs/agent_mailbox/to_claude/V2-14_DONE.md):
  - [chairside_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py)
  - [guide_export_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/logic/guide_export_step.py)
  - [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py)
  - [test_v2_14_guide_ui_options.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py)
  - [V2-14_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/outputs/agent_mailbox/to_claude/V2-14_DONE.md)
- Xác nhận phạm vi: `f6ad4f1` **không** sửa `ivn/`, `chairside_panel.py`, `main_shell.py`, `shell_logic.py`, `session_panel.py`. (Lưu ý kỹ thuật: `git diff main..HEAD` hiện khác biệt thêm các tệp của V2-11 vì `main` ở `031033d` đã merge V2-11 sau `eaa8bfb`.)

## 2. Probe phản ví dụ độc lập ([test_audit_v214.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/tests/test_audit_v214.py), 5/5 passed)

1. **Ngăn nâng cao S7 mặc định ĐÓNG & 3 tùy chọn mặc định TẮT:**
   - `test_s7_defaults_closed_and_options_off_keep_default_pose_path`: AST của `GuideExportPanel.__init__` xác nhận `self.advanced.collapsed = True` và 2 checkbox `Giảm mặt` / `Làm khít` mặc định tắt; `GuideOptions().active is False` và `GuideOptions().postprocess(...) == {}`; `GuideExportPanel._run_from_pose` gọi thẳng `run_guide_from_pose` (không rẽ sang `run_pose_with_options`) khi các tùy chọn đang tắt.
2. **Toggle `bật rồi tắt` trong 1 event loop & đổi ca giữ tách biệt, không tự duyệt:**
   - `test_toggle_on_off_same_loop_cancels_all_three_options_and_case_switch_isolates`: đảo `True -> False` với `decimate_check`, `hugging_check`, `margins`, mốc `gingival_marks`, và chọn/bỏ `rim` đều đổi `_export_key()`, tăng `_revision` thêm 2, hủy sạch `_preview_future`, `_suggestion_job`, `_package_job`, xóa `last_preview`, `preview_node` (gọi `RemoveNode`), `_preview_inputs` và `last_result`. Sau toggle, `start_package` vẫn bị chặn yêu cầu xem trước mới; đổi margin khi chưa sửa tay làm `_options()` fail-closed. Khi đổi `demo_bundle`, `_reset_case_options()` tách và ẩn đường gợi ý đã sửa tay (không xóa nút của bác sĩ), đưa các tùy chọn về mặc định ĐÓNG/TẮT, không lộ sang ca mới và `ReviewGraph` giữ nguyên chưa duyệt.
3. **Ưu tiên đường tay & fail-closed cho gợi ý nướu:**
   - `test_manual_rim_not_overwritten_by_gingival_button`: khi bác sĩ đã chọn đường viền thủ công hoặc đã kéo/sửa đường viền gợi ý (`_rim_edited()`), bấm `Gợi ý đường nướu` từ chối ghi đè (`"sửa tay"`) và không submit job worker.
   - `test_gingival_suggestion_fail_closed_counterexamples`: chặn fail-closed với thiếu cặp mốc (`< 4` điểm hoặc số lẻ), sai hàm / thiếu FDI / FDI không hợp lệ (`46` cho `upper`, `16` cho `lower`, `None`, `19`), mốc ngoài IOS quá ngưỡng roundoff `float32`, cặp mốc tự cắt, lỗ đã vá (`n_boundary_loops == 1`) hoặc lưới chưa đóng (`is_closed == False`) ở cả `gingival_suggestion`, `run_pose_with_options` và `GuideExportStep.export`. Khi `edited_rim` không hợp lệ nhưng `gingival_curve` hợp lệ, pipeline báo lỗi và **không** lùi về `gingival_curve`.
4. **Metadata/gói export & không nới cổng CAD:**
   - `test_package_metadata_rms_rejection_and_gates_not_relaxed`: xuất với `GuideOptions(True, True)` ghi `approval_implied=False`, `review_status="draft"`, `requires_doctor_confirmation=True`, `decimation.requested_fraction=0.975`, `hugging_parameters.target_gap_mm=0.4`, `reach_mm=0.405`, `initial_rms_gap_mm` / `rms_gap_mm` hữu hạn; `_option_lines` hiện RMS và cảnh báo `"chưa hội tụ"` khi `converged=False`. `validate_package` từ chối mọi gói lệch tùy chọn `(False, True)`, `(True, False)`, thiếu curve, lệch `edited_rim`, `approval_implied=True`, `review_status="approved"` hoặc lệch `target_gap_mm`. Xác nhận **không nới cổng**: hugging với `target_gap_mm` thấp hơn `offset_mm`, lưới thô vi phạm thành mỏng, và hugging gây tự giao đều bị chặn fail-closed.

## 3. Ghi nhận P2 (không chặn, 0 P0 / 0 P1)

- **P2-1** ([chairside_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py#L47-L62)): `validate_package` kiểm `bool(md.get("decimation"))`, `bool(md.get("hugging"))`, `target_gap_mm == offset_mm` và RMS hữu hạn, nhưng chưa kiểm lại giá trị `decimation.requested_fraction == 0.975`, `hugging_parameters.reach_mm == offset_mm + 0.005` và `isinstance(md["hugging"], dict)` trước khi truy cập khóa.
- **P2-2** ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L69), [L629](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L629)): phát hiện đổi ca dựa vào `id(self.session.demo_bundle) != self._option_case_id`, có rủi ro lý thuyết bị tái sử dụng địa chỉ bộ nhớ nếu bundle cũ bị giải phóng trước khi cấp phát bundle mới.
- **P2-3** ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L692), [L756](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L756)): `_on_preview()` và `start_package()` không gọi `self._place.setPlaceModeEnabled(False)` như `_suggest_gingival()` và `_on_export()`.

## 4. Kiểm chứng thực thi

- **Pytest (`.venv`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`, 9 tệp chỉ định):**
  - `tests/test_audit_v214.py` riêng lẻ: **5 passed in 20.09s**.
  - Tổ hợp 9 tệp (`tests/test_audit_v214.py`, `slicer/ImplantVN/tests/test_guide_export_step.py`, `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`, `slicer/ImplantVN/tests/test_v2_ux_chairside.py`, `slicer/ImplantVN/tests/test_slicer_shell.py`, `slicer/ImplantVN/tests/test_real_chain_e2e.py`, `tests/test_audit_v2ux.py`, `tests/test_audit_v204.py`, `tests/test_v2_08_guide_prep_margin.py`): **214 passed, 1 xfailed, 1 warning in 71.60s**.
- **`Slicer 5.8.1` Qt/MRML (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR`, `real_lower` & `real_upper`):**
  - `scripts/slicer_l5_widgets_check.py`: exit `0`, PASS cả hai ca (`M4-01`, `M2-04`, `M2-02`, `M7-02/03/04`, `M6-03 preview` `0.38 mm`, `M6-03 export` `0.23 mm`).
  - `scripts/slicer_chairside_check.py`: exit `0`, `width=350`, `scene close PASS`:
    - `real_lower`: `four` `PASS` (`clicks=6`, `changes=[2, 3, 4]`, `overlay=58.21s`, `preview=91.67s`, `elapsed=129.62s`); `nine-demo` `PASS` (`clicks=7`, `changes=[4, 7, 9]`, `overlay=57.86s`, `preview=107.00s`, `elapsed=152.83s`); `audit` `BLOCKED S2 requires S1 review` (`clicks=2`, `changes=[]`, `elapsed=30.63s`).
    - `real_upper`: `four` `PASS` (`clicks=6`, `changes=[2, 3, 4]`, `overlay=45.37s`, `preview=81.82s`, `elapsed=164.87s`); `nine-demo` `PASS` (`clicks=7`, `changes=[4, 7, 9]`, `overlay=54.96s`, `preview=109.74s`, `elapsed=155.72s`); `audit` `BLOCKED S2 requires S1 review` (`clicks=2`, `changes=[]`, `elapsed=12.34s`).
  - `scripts/slicer_e2e_real_chain.py`: exit `0`: `real_lower` `PASS (STL 14556 faces, PDF 23826 bytes)`, `real_upper` `PASS (STL 17868 faces, PDF 23655 bytes)`.
  - `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`: exit `0`, `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V214/ivn/__init__.py`:
    - `real_lower`: `suggestion PASS`, `preview PASS`, `STL {'faces': 41176, 'components': 1, 'volume_mm3': 930.7311652801678, 'self_intersections': 0, 'stl_self_intersections': 0}`, `RMS 0.1990594355742353 -> 0.19908380522602487 good_enough`, `immediate invalidation and manual edit PASS`.
    - `real_upper`: `suggestion PASS`, `preview PASS`, `STL {'faces': 54256, 'components': 1, 'volume_mm3': 1316.1062624387223, 'self_intersections': 0, 'stl_self_intersections': 0}`, `RMS 0.199648398178432 -> 0.19965047071168027 good_enough`, `immediate invalidation and manual edit PASS`.
- **Portability & WP Gate:**
  - `scripts/check_portability.py`: `OK: 0 portability violations found.`
  - `scripts/check_wp_gate.py --wp AUDIT-V214 --base team/V2-14`: `OK`.
