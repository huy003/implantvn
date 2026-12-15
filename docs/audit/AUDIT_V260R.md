VERDICT: PASS

# AUDIT-V260R · Kiểm toán phẫu thuật vòng 2 Wave 7 (`V2-60`, `b41cfaa..ed91f3c`)

Ngày 16/12/2026 · Nhánh `team/AUDIT-V260R` · Diff vòng 2 `b41cfaa..ed91f3c` (8 tệp, +489/−42 dòng; toàn WP `d714fa6..ed91f3c` 14 tệp).
Đối chiếu trực tiếp 3 P1 (`P1-A`, `P1-B`, `P1-C`) và 2 P2 của [`docs/audit/AUDIT_V260.md`](AUDIT_V260.md): **0 P0, 0 P1** còn tồn tại. Đủ điều kiện mở khóa tích hợp.

## 1. Xác minh đóng 3 P1 + tấn công tìm đường lách mới

### P1-A · CS-2 · Ràng buộc phương án CAD khớp `real_decision_pose` — ĐÃ ĐÓNG
- **Cơ chế vá:** `logic/chairside_export.py:31–74` (`approval_required`, `require_plan_matches_approved`, `require_export(..., plan=...)`) đối chiếu `EditPose.same_as` (`platform_lps`, `axis_lps`, `diameter_mm`, `length_mm`, `catalog_ref`) giữa `real_decision_pose`, `current_real_pose()` và đúng `ImplantPlan` đưa vào CAD; gắn trước hộp thoại và ngay trước khi dựng/công bố tại `ui/guide_export_panel.py:768,780,1007,1105,1134,1188,1214–1215`.
- **Tái hiện nguyên bản `AUDIT_V260.md:14–55`:** Bỏ mock, gọi `GuideExportStep.export` thật với pose A đạt `+2,847 mm` (`PASS`) và trục thủ công B lệch 9 mm (`-3,000 mm`, `collision_canal=True`, `FAIL`) → `p._on_export()` ném `WorkflowGateError`, `p.step.last_result is None`, **0 tệp** `guide.stl` / `metadata.json` được ghi.
- **Tấn công mở rộng (40/40 tổ hợp):** `(LOCAL_CLINIC_CBCT + demo, REAL_ANONYMIZED_CBCT + audit)` × 5 biến thể lệch (`shifted_axis` 9 mm, đổi `diameter` 4→5 mm, đổi `length` 10→12 mm, đổi `catalog_ref`, dịch vi mô `2 µm > _POS_TOL_MM = 1e-6 mm`) × 4 cửa (`_on_export`, `_export_from_pose`, `start_package`, `_finish_package` với `Package` + `Future` hoàn tất thật) → **40/40 bị chặn** (`WorkflowGateError` / `Package.discard()`), **0 tệp** trên đĩa.

### P1-B · CS-2 · Chặn xem trước ghi STL tạm khi ca phòng khám chưa duyệt — ĐÃ ĐÓNG
- **Cơ chế vá:** `ui/guide_export_panel.py:882–895,900` khóa `_preview_key() -> None` và ẩn/vô hiệu `preview_button` khi `is_clinic_case` chưa đạt `can_export_report()`; `_on_preview` (`1000–1008,1020–1023`) gọi `require_export` + `require_plan_matches_approved` **trước** khi tạo `TemporaryDirectory(prefix="guide-preview-draft-")` hay nạp worker; `_finish_preview` (`1040–1046`) kiểm lại `require_export` và hủy kết quả trễ.
- **Kiểm thực chứng trên `real_lower` & `real_upper` (`PythonSlicer` 3.9.10 + `.venv` 3.14.6):**
  - Bản sao RAM `LOCAL_CLINIC_CBCT` (qua `load_real_bundle` + `validate_clinic_identity`, 0/9 bước duyệt, 13/13 `draft_ai`, `demo_mode=True`, ghép IOS tự động + mốc L8 thật): `_preview_key() is None`; `_on_preview()` ném `WorkflowGateError` ngay lập tức, **0 thư mục** `guide-preview-draft-*`, **0 lệnh gọi** `export_guide_preview`, **0 tệp** `.stl` / `metadata.json`. Tiêm `Future` hoàn tất vào `_finish_preview()` (cả với `_preview_inputs = _export_key()` lẫn `_preview_inputs = None`) đều bị chặn, `publish_mesh` không gọi, `preview_node` / `last_preview` giữ `None`.
  - **Đối chứng `REAL_ANONYMIZED_CBCT` (`demo_mode=True`, 0 bước duyệt):** Cả 2 ca mẫu giữ nguyên xuất PDF nháp (`11.688 B` / `11.508 B` trên `PythonSlicer`; `67.057 B` / `66.925 B` trên `.venv`) và xem trước 1-click VTK C++ (`real_lower`: `727.884 B`, `real_upper`: `893.484 B`), tự dọn sạch thư mục tạm khi `_clear_preview()`.

### P1-C · V2-54 · Lỗi khởi tạo `SlicerCanalScene` không còn rơi về mask AI — ĐÃ ĐÓNG
- **Cơ chế vá:** `ui/canal_panel.py:232–238,429–436,502` giữ `_startup_error`, đồng bộ Bước 7 ngay khi lỗi/phục hồi, trả chuỗi lỗi từ `clinician_canal()` cho đúng bundle hàm dưới đang mở và xóa sạch khi `dispose()`/`refresh()`; `logic/implant_edit.py:733–746` đánh dấu `is_fault=True`.
- **Kiểm thực chứng & lách cổng:** Tiêm `CanalStepError("MRML failed")` vào `SlicerCanalScene` trong `_toggle_placement(True)`:
  - `panel.clinician_canal()` trả chuỗi `"không khởi tạo được trình vẽ ống thần kinh: MRML failed"` (không trả `None`); `_read_clinician_canal` trả `(None, err, True)`; `sync_clinician_canal_checked` trả `fault != None`.
  - **Single-implant** (kể cả kịch bản đối kháng: đã duyệt đủ Bước 1–9 bằng mask AI rồi quay lại Bước 3 mở vẽ ống bị `MRML failed` → `require_export` bị chặn ngay bằng `WorkflowGateError`, và trên ca mẫu `real_lower`) + **Multi-implant** (`_multi_implant_fixture(step_mm=14.0)` R41/R43, cả nhánh **implants-only** lẫn **`WaxUp` bridge** `height=5.0`) đều fail-closed: `canal_mm=None`, `canal_unknown`, `blocked=True`. Ca `real_upper` (hàm trên) giữ `(None, None)`.
  - Khi `SlicerCanalScene` khởi tạo thành công (0 điểm), `_startup_error` xóa về `""`, `WaxUp` bridge phục hồi (`canal_mm = 7,998 mm`, `blocked=False`); đổi bundle hoặc `dispose()` không rò lỗi sang ca khác.

## 2. Xác minh đóng 2 P2 & ghi chú P3 không chặn tích hợp

- **P2 `ivn/review.py:64–66,140–144,175–183` (ĐÃ ĐÓNG):** `_strip_invisible` loại bỏ ký tự Unicode `Cf` sau NFKC trước `.strip()`; 9/9 mẫu `new_version(..., state="draft_ai", by=...)` vô hình/rỗng (`"\u200d"`, `"\u200b"`, `"\ufeff"`, `"\u2060"`, `"\u00ad"`, khoảng trắng+`Cf`, `""`, `None`, `123`) bị chặn `ReviewError`, giữ nguyên `version=1` và `log`. `can_render` fail-closed trả `False` khi thiếu nút.
- **P2 `logic/workflow_gate.py:259–323,417–424,452–474` (ĐÃ ĐÓNG):** Xóa `anatomy_canal`, `anatomy_sinus`, `fdi_site`, `case_intake` hoặc `registration` trên 7 kịch bản (`mandible`/`maxilla`/`both`) **không gây `KeyError`** ở `can_open_step(1..9)`, `step_status(1..9)`, `all_step_statuses()`, `can_enter_patient_mode()`, `can_export_report()`. Khi xóa `anatomy_canal` hoặc `fdi_site` sau duyệt Bước 1–2: `can_open_step(3) == False`, `can_open_step(4) == False`, `approve_step(3|4)` ném `WorkflowGateError` nguyên tử (không đổi trạng thái hay `log`).
- **Ghi chú P3 (phòng thủ thêm, không phải lỗ hổng runtime):** (1) `guide_export_panel.py:1133` kiểm `if submitted_plan is not None:` trong `_finish_package` (an toàn trên runtime vì chỉ `start_package` tạo `_package_job` sau khi đã kiểm và gán `_package_plan`, nhưng có thể fallback sang `self._implant_plan()` và xóa `_package_plan = None` ở `finally` để chặn cả test tiêm trực tiếp biến private); (2) `chairside_panel.py:413–414` báo thông điệp gợi ý ghép IOS Bước 4 chung khi `_preview_key() is None` trên ca clinic chưa duyệt ở chế độ demo (vẫn khóa cứng, 0 tệp ghi).

## 3. Cổng kỹ thuật, đối chiếu BSR/OSS & mức kiểm chứng

- **Import worktree:** Cả `.venv` (`3.14.6`) và `PythonSlicer` (`3.9.10`, `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`) đều nạp đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V260R/ivn/__init__.py` (bọc qua `resource_guard.py --kind python --wait`, giới hạn 1 luồng, không mở Slicer GUI).
- **Pytest đích (7 tệp, `-q -rs -n 1`):** **546 passed in 91.38s**.
- **Cổng tĩnh & tích hợp:** `AST_39_OK` (12 tệp `.py` của V2-60); `check_portability.py` → `OK: 0 portability violations found`; `check_windows_readiness.py` → `258 files, 0 findings`; `check_wp_gate.py --repo "$PWD" --wp V2-60 --base main` → `OK`; `git merge-tree --write-tree main HEAD` → `rc=0` (`1aade2a2e28fda36009b406872cdcbc1c9d77a3f`, sạch xung đột).
- **Đối chiếu BSR & OSS:** Đã kiểm chứng trực tiếp `/Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md` §1–2.3 (`CNerveData`/`CCurve3D`, `BSP!0x1405eb930`, `BSP!0x1406d5470`, `Splint!0x140481770`) và `/Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/plan_safety.py:262–315` (từ chối tường minh + ngân sách sai số bảo thủ cho ống chỉnh tay hàm dưới, miễn hàm trên). Không sửa ngưỡng lâm sàng hay `G1–G3`.
- **Mức kiểm chứng:** **Synthetic** (546 pytest + ma trận probe đối kháng) + **chạy headless bằng `PythonSlicer` 3.9.10 & `.venv` 3.14.6 trên 2 ca mẫu nội bộ `real_lower` và `real_upper`** (không mở Slicer GUI); **chưa chạy trên máy trạm Windows phòng khám và chưa nghiệm thu lâm sàng**.
