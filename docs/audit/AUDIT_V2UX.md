VERDICT: PASS (0 P0, 0 P1, 0 P2)

# AUDIT-V2UX: kiểm chéo độc lập `team/V2-UX` (`c45fb60`, gốc `main` `4a33133`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX` (nhánh `team/AUDIT-V2UX`), không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`) hay `scripts/check_wp_gate.py` / `scripts/check_portability.py`. Mức kiểm chứng: kỹ thuật trên macOS (probe phản ví dụ độc lập + bộ kiểm thử Slicer/UI + `Slicer 5.8.1` Qt/MRML trên cả `real_lower` và `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR` có sẵn cache phân đoạn); **chưa** chạy Windows, **chưa** chạy inference lạnh không cache, **chưa** nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và AST

- `.venv` (Python 3.14.6): `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/ivn/__init__.py`.
- `PythonSlicer` (`/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer`): `ivn.__file__` trỏ `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/ivn/__init__.py`.
- `git diff main..HEAD` (`team/V2-UX` `c45fb60` so với `4a33133`): 14 file (`+1443 / -43` dòng) — khớp [V2_UX_CHAIRSIDE_PLAN.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/docs/design/V2_UX_CHAIRSIDE_PLAN.md) và [V2-UX_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/outputs/agent_mailbox/to_claude/V2-UX_DONE.md).
- AST của [slicer_l5_widgets_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/scripts/slicer_l5_widgets_check.py) so với `main`: **trùng khớp hoàn toàn** (`ast.dump` bằng nhau; chỉ đổi chuỗi Unicode sang `\uXXXX`).

## 2. Xác minh phản hồi `AUDIT-V204 P2-2` và các bất biến

### Xác minh `tests/test_audit_v204.py::test_panel_key_follows_rim_control_points`

- Trước khi sửa test: chạy `tests/test_audit_v204.py` ghi nhận `XPASS(strict)` đúng như [V2-UX_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/outputs/agent_mailbox/to_claude/V2-UX_DONE.md) báo cáo (`1 failed [XPASS], 37 passed, 1 xfailed`).
- Đối chiếu mã nguồn [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py):
  - `_export_key()` đọc trực tiếp `GetNthControlPointPositionStatus(i)` và `GetNthControlPointPositionWorld(i, xyz)` cho mọi node markups (`rim`, `implant_axis`, `direction`, `window`) bên cạnh `GetMTime()`, `mesh.GetMTime()` và `registered_ios_key(node)`.
  - `_watch()` gắn observer cho `PointModifiedEvent`, `PointAddedEvent`, `PointRemovedEvent`, `MeshModifiedEvent`, `TransformModifiedEvent` trên `ios_provider()` và các picker; `_geometry_changed()` kích hoạt `_input_changed()` -> `refresh()` -> `cancel_package()`, `step.reset()`, `_clear_preview()`, tăng `_revision`.
  - Khi kéo điểm đường viền rồi `Undo` về đúng tọa độ cũ trong **cùng một event loop**, sự kiện `PointModifiedEvent` ở bước kéo đã xóa ngay `last_result`, `last_preview` và hủy `_package_job` trước khi `Undo` trả điểm về.
- Kết luận: Lỗi `AUDIT-V204 P2-2` đã được giải quyết thực chất, không lách. Đã gỡ `@pytest.mark.xfail` khỏi `test_panel_key_follows_rim_control_points` trong [test_audit_v204.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/tests/test_audit_v204.py) (lưu ý `P2-1` `test_one_reversed_implant_among_several_is_flagged` vẫn giữ `xfail` ngoài phạm vi V2-UX).

### Probe phản ví dụ độc lập ([test_audit_v2ux.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/tests/test_audit_v2ux.py), 21/21 passed)

1. **Tọa độ `CBCT_LPS` & kéo đường viền + Undo trong 1 event loop:**
   - `test_rim_drag_and_undo_same_event_loop_invalidates_package_and_preview`: node đường viền giữ nguyên `GetMTime() == 7`, kéo điểm rồi trả lại tọa độ ban đầu qua hai `PointModifiedEvent` liên tiếp -> `last_result is None`, `last_preview is None`, `_package_job is None`, `_revision` tăng và thư mục staging rỗng.
   - `test_cbct_lps_conversion_and_non_rigid_transform_rejected`: `points_from_markups_node` chuyển đúng RAS → LPS (`[-x, -y, z]` mm); `ivn.frames.assert_rigid` chặn ma trận co giãn/phản chiếu.
2. **Đổi ca / ngữ cảnh giữa lúc worker chạy:**
   - `test_context_switch_drops_in_flight_preview_and_package`: đổi bundle hoặc chuyển sang `audit` khi `_preview_future` / `_package_job` đang chạy khiến worker trả về muộn bị loại bỏ sạch (không gọi `publish_mesh`, không tạo thư mục đích).
   - `test_segmentation_worker_ignores_stale_case_on_finish`: `_finish_segmentation()` bỏ qua kết quả khi `session.demo_bundle` đã đổi sang ca khác.
   - `RegistrationPanel._auto_propose` kiểm lại `(bundle, _model, _mesh_index, workflow_mode, layers.mode)` sau `slicer.app.processEvents()`.
3. **Hủy VNS `V2-10` khi đổi step / kéo pose:**
   - `test_vns_autoplan_cancelled_on_step_change_and_pose_drag`: kéo pose (`_on_editor_change`) hoặc đổi `current_step` khỏi `7` (`refresh`) đặt `_autoplan_cancel`, xóa `_autoplan_key` và loại bỏ gợi ý muộn khi `_finish_autoplan()` chạy.
4. **Khóa `ReviewGraph` không tự duyệt / không duyệt hàng loạt:**
   - `test_review_graph_never_auto_approves_or_allows_ai_actor`: điều hướng 4 trang, `select_step`, `confirm_real_fdi`, `set_real_implant_seed`, `ChairsidePanel._approve` ở `demo` hoặc tại Bước 8 đều không tạo chuyển trạng thái `approved`; `WorkflowGate`, `require_export`, `set_real_implant_seed`, `confirm_real_fdi` đều từ chối actor AI (`agent`, `ai`, `system`, `claude`, `gemini`, `agent-1`, `""`).
5. **Chế độ Audit 9 bước và 4 trang ép fail-closed khi S1 chưa duyệt:**
   - `test_audit_mode_nine_steps_and_four_pages_fail_closed_without_s1_approval`: chuyển từ `demo` Bước 7 sang `audit` đưa `current_step` về `1`, xóa `current_real_pose()`, khóa mọi `select_step(2..9)`, `page_state(2..4)` và `page_state(1, tool=2..4)` (`repair == 1`), đồng thời chặn `require_export`.
6. **Export STL / PDF fail-closed khi thiếu / hỏng tệp (14 biến thể):**
   - `test_export_package_fails_closed_on_missing_or_corrupt_files`: `Package.publish` / `validate_package` từ chối và dọn sạch staging khi thiếu STL/metadata/PDF, STL symlink, sai header `RESEARCH ONLY`/`ESTIMATED` hoặc lẫn `PREVIEW`, `triangles_written == 0`, lệch 1 byte kích thước STL, JSON hỏng, `approval_implied=True`, sai `spacing_mm`, sai `frame`, PDF sai magic header / cụt `%%EOF` / nằm ngoài thư mục staging; giữ nguyên thư mục cha.

### Ghi nhận nhỏ (không chặn, 0 P0 / 0 P1 / 0 P2)

- Trên đường 4 bước (`slicer_chairside_check.py`), số lần bấm giảm (`7 -> 6`) nhưng thời gian đo trọn lượt (có chờ tính CAD và `processEvents`) dao động theo lượt chạy (`real_lower`: `125.80s` vs `130.65s`; `real_upper`: `83.31s` vs `78.51s`), đúng như đã nêu ở [V2-UX_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2UX/outputs/agent_mailbox/to_claude/V2-UX_DONE.md).
- Phạm vi còn lại theo thiết kế: chưa mở rộng cho nhập DICOM/IOS ngoài bundle mẫu, chưa có chọn kit thật hay xem trước máng trong Audit, VNS vẫn chỉ xem thử.

## 3. Kiểm chứng thực thi

- **Pytest (`.venv`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`, 13 tệp chỉ định):**
  - `tests/test_audit_v2ux.py`, `tests/test_audit_v204.py`, `slicer/ImplantVN/tests/{test_workflow_modes,test_slicer_shell,test_real_unlock,test_reslice_measure_step,test_session_adapter,test_u1_u4_lifecycle,test_real_chain_e2e,test_decision_panel,test_prosthetic_step,test_implant_edit,test_v2_ux_chairside}.py`: **241 passed, 1 skipped, 1 xfailed in 75.89s**.
- **`Slicer 5.8.1` Qt/MRML (`--no-splash --no-main-window --additional-module-paths slicer/ImplantVN`, `real_lower` & `real_upper`):**
  - `scripts/slicer_chairside_check.py` (ngăn nâng cao ĐÓNG hoàn toàn ở nhánh 4 bước + so 9 bước demo & audit): exit `0`, 0 traceback, `width=350`, `scene close PASS`:
    - `real_lower` `four`: `PASS`, `clicks=6`, `changes=[2, 3, 4]`, `overlay=58.21s`, `preview=91.61s`, `elapsed=125.80s`
    - `real_lower` `nine-demo`: `PASS`, `clicks=7`, `changes=[4, 7, 9]`, `overlay=58.64s`, `preview=93.25s`, `elapsed=130.65s`
    - `real_lower` `audit`: `BLOCKED S2 requires S1 review`, `clicks=2`, `changes=[]`, `elapsed=25.87s`
    - `real_upper` `four`: `PASS`, `clicks=6`, `changes=[2, 3, 4]`, `overlay=35.86s`, `preview=54.90s`, `elapsed=83.31s`
    - `real_upper` `nine-demo`: `PASS`, `clicks=7`, `changes=[4, 7, 9]`, `overlay=34.10s`, `preview=52.83s`, `elapsed=78.51s`
    - `real_upper` `audit`: `BLOCKED S2 requires S1 review`, `clicks=2`, `changes=[]`, `elapsed=8.50s`
  - `scripts/slicer_l5_widgets_check.py`: exit `0`, 0 traceback cả `real_lower` và `real_upper` (`M4-01`, `M2-04`, `M2-02`, `M7-02/03/04`, `M6-03 preview` 0.38 mm & `export` 0.23 mm).
  - `scripts/slicer_e2e_real_chain.py`: exit `0`, 0 traceback: `real_lower` `PASS (STL 14556 faces, PDF 23825 bytes)`, `real_upper` `PASS (STL 17868 faces, PDF 23653 bytes)`.
- **Portability & WP Gate:**
  - `scripts/check_portability.py`: `OK: 0 portability violations found.`
  - `scripts/check_wp_gate.py --wp AUDIT-V2UX --base team/V2-UX`: `OK`.
