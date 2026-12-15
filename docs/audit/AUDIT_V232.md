VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V232: kiểm chéo độc lập `team/V2-32` (`74d0aef`, nền `main` `7e5a0c2`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232` (nhánh `team/AUDIT-V232` từ `team/V2-32` `74d0aef9841e3202f2e9e2c09c536180c07573be`, nền `main` `7e5a0c2597c674b257e41adc65dc2985c0221ef7`), không sửa mã sản phẩm, chỉ kiểm tra diff, chạy kiểm thử độc lập, probe phản ví dụ Python và Qt/MRML `Slicer 5.8.1`, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR`); chưa chạy trên Windows thật và chưa chạy toàn bộ `tests/` ngoài nhóm targeted.

## 1. Phạm vi `git diff main...HEAD`

- **6 tệp (`+782/-16`):**
  - [pano_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/logic/pano_step.py) (`+100/-16` trong diff stat tổng hợp)
  - [pano_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/ui/pano_panel.py) (`+295`)
  - [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py) (`+40`)
  - [slicer_pano_cpr_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/scripts/slicer_pano_cpr_check.py) (`+207`)
  - [test_v2_32_pano_cpr_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/tests/test_v2_32_pano_cpr_ui.py) (`+135`)
  - [V2-32_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/outputs/agent_mailbox/to_claude/V2-32_DONE.md) (`+21`)

## 2. Xác minh checklist kiểm định

1. **Bước 2 gập mặc định & bảo toàn số lượt bấm tại ghế:**
   - Trong [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L374-L378), `self.pano_box = self._collapsible("Cung hàm & Pano / CPR · NHÁP", collapsed=True)` gập mặc định và `self.pano_panel` giữ `None` cho tới khi bật `Nâng cao`, mở Bước 2, mở bung `pano_box`, và `PanoPanel.available(self.session)` trả về `True`.
   - `scripts/slicer_chairside_check.py` chạy nguyên bản giữ nguyên số lần bấm: `four` `clicks=6`, `nine-demo` `clicks=7` trên cả `real_lower` và `real_upper`; chế độ `audit` vẫn chặn Bước 2 trước khi duyệt Bước 1 (`BLOCKED S2 requires S1 review`).
2. **Dùng đúng `display_node`, `SetSaveWithScene(False)`, trạng thái nháp, không nhân đôi toán CPR, bất biến `ReviewGraph`:**
   - [pano_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/ui/pano_panel.py#L46-L97) gắn trực tiếp `self.display_node = self.volume_node.GetDisplayNode()`, truyền vào `PanoStepWidget(self.presenter, display_node=self.display_node, preview_only=True)` và quan sát `ModifiedEvent` trên `display_node` để cập nhật cửa sổ hiển thị mà không đổi voxel hay ảnh gốc.
   - Node cung tự tạo `_owned_curve` và display node `_owned_display` đều gọi `SetSaveWithScene(False)` ([pano_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/ui/pano_panel.py#L160-L168)) và gắn thuộc tính `ImplantVN.Status = "ESTIMATED"`, `ImplantVN.ReviewStatus = "draft_ai"`, `ImplantVN.RequiresDoctorConfirmation = "True"`.
   - `PanoStepPresenter.preview_from_markups` ([pano_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/logic/pano_step.py#L570-L580)) luôn giữ `review_status="draft_ai"`, `pano_metadata["label"] == "ESTIMATED"`, `pano_metadata["requires_doctor_confirmation"] is True`, `requires_manual_selection=True`, `can_proceed=False`, `step_confirmed=False`, `suggested_target_fdi=selected_target_fdi=confirmed_target_fdi=None`.
   - `cpr_section` ([pano_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/logic/pano_step.py#L316-L335)) dùng lại trực tiếp `_check_points_in_volume_fov`, `volume.lps_to_index`, và `_trilinear_sample` từ `ivn.pano`; không nhân đôi thuật toán spline/nội suy/FOV.
   - `ReviewGraph` (`session.gate.graph`) không bị ghi hoặc sửa ở bất kỳ nhánh nào (`vars(graph)` bất biến qua mọi thao tác chỉnh cung, đổi bước, đổi ca, và `Clear(0)`).
3. **Debounce, vô hiệu hóa tức thì & vòng đời observer/node:**
   - Trong [pano_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/ui/pano_panel.py#L201-L210), mọi thay đổi điểm cung/transform/bề dày MIP gọi `_changed()`, ngay lập tức gọi `_clear()` (dừng `timer`, `presenter.reset()`, xóa `cpr_image`, tắt `slider`, xóa `pano_preview` và `cpr_preview`) trước khi đặt lại hẹn giờ 220 ms khi `_live` bật.
   - Rời Bước 2, tắt `Nâng cao`, gập `pano_box`, chuyển sang chế độ `audit` hoặc `patient_consultation`, đổi ca, hoặc `mrmlScene.Clear(0)` khi `timer` đang chờ đều gọi `_drop_pano()` → `panel.dispose()`, dừng timer, tháo sạch `_observers` và `_curve_observers`, giải phóng `step_widget`, và chỉ xóa `_owned_curve`/`_owned_display` (bảo toàn cung ngoài do người dùng chọn).

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú nhỏ, không chặn merge)**
  1. **P2-1 ([pano_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V232/slicer/ImplantVN/ImplantVNLib/logic/pano_step.py#L297-L313)):** `_preview_config` tính giới hạn `z_min_mm`/`z_max_mm` theo hộp bao Z toàn cục của 8 góc volume (`origin + np.minimum(extent, 0).sum()` .. `maximum`), nên với stack nghiêng góc lớn, phần mép cung vẫn có thể bị `_check_points_in_volume_fov` từ chối (fail-closed, không ngoại suy sai).
  2. **P2-2 (phạm vi kiểm chứng):** Kiểm chứng thực hiện trên macOS (`.venv`, `Slicer 5.8.1` headless trên `real_lower` và `real_upper`), chưa chạy trên máy trạm Windows và chưa chạy toàn bộ `tests/` ngoài nhóm targeted.

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-n 1`)

- `slicer/ImplantVN/tests/test_v2_32_pano_cpr_ui.py tests/contracts/test_wp02_pano.py slicer/ImplantVN/tests/test_v2_ux_chairside.py slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_pano_step.py`:
  → **90 passed in 17.23s** (exit `0`).

### 4.2. Probe giải tích & phản ví dụ độc lập (`.venv` Python & `Slicer 5.8.1` Qt/MRML)

1. **Probe giải tích trường tuyến tính dị hướng & xoay 3D (`.venv` Python, exit `0`):**
   - Lưới dị hướng `spacing=(0.8, 1.15, 1.35)`, `91x91x91`, trường chính xác `GV = 500 + x + 2y + 3z` (LPS), các tư thế xoay `0°`, `30°` (trục Y), `180°` (trục Y), `30°` đảo thứ tự mốc, `180°` đảo thứ tự mốc, và xoay Euler 3D đảo thứ tự mốc: tất cả khớp oracle `500 + x + 2y + 3z + (nx + 2ny)*d` trên các chỉ số `0, 31, 64, 128, 192, 255` với sai số tối đa **`3.049108e-05` GV** (sau ép `float32`).
   - Phản ví dụ fail-closed: từ chối mốc chưa đặt (`defined < total`), `< 3` điểm, `NaN`/`Inf`/`-Inf`, mốc ngoài FOV, mốc trùng, lát slab vượt FOV trước khi hạ bề dày MIP (và dựng thành công khi thu hẹp về `2.0 mm`), chỉ số `cpr_section` sai (`-1`, `256`, `1.5`, `True`, `False`), và `slab_mm <= 0` / `NaN`; đồng thời xóa sạch `presenter.state.panoramic` / `pano_image` khi chỉnh sửa lỗi.
2. **`Slicer 5.8.1` `scripts/slicer_pano_cpr_check.py` (exit `0`, `1m59s`):**
   - `real_lower`: `slab=16.0 mm`, chỉnh cửa sổ giữ nguyên hash, trượt `slider` đổi hash CPR, sửa điểm mốc đổi cả hai hash (Pano + CPR), CBCT voxel và FDI không đổi; kiểm chứng cung ngoài panel, rời Bước 2, tắt `Nâng cao`, đổi ca sang `real_upper` khi timer đang chờ, `ReviewGraph` bất biến.
   - `real_upper`: `16 mm` vượt FOV bị chặn (không giữ ảnh cắt xén), hạ `slab=6.0 mm` dựng thành công, `Clear(0)` khi timer đang chờ dọn sạch panel và `ReviewGraph` bất biến.
3. **`Slicer 5.8.1` `scripts/slicer_chairside_check.py` (exit `0`, `8m33s`):**
   - `real_lower`: `four` (`clicks=6`, `changes=[2, 3, 4]`, `elapsed=131.78s`), `nine-demo` (`clicks=7`, `changes=[4, 7, 9]`, `elapsed=130.31s`), `audit` (`BLOCKED S2 requires S1 review`, `clicks=2`, `elapsed=22.37s`).
   - `real_upper`: `four` (`clicks=6`, `changes=[2, 3, 4]`, `elapsed=82.68s`), `nine-demo` (`clicks=7`, `changes=[4, 7, 9]`, `elapsed=82.97s`), `audit` (`BLOCKED S2 requires S1 review`, `clicks=2`, `elapsed=9.10s`).
   - `[V2-UX] scene close PASS`.
4. **Probe Qt/MRML phản ví dụ độc lập trong `Slicer 5.8.1` (exit `0`, `1m21s`):**
   - Xác nhận mặc định `pano_box.collapsed is True` và `pano_panel is None` khi vào Bước 2; `< 3` điểm giữ `build_button` tắt; điểm chưa đặt (`UnsetNthControlPointPosition`) trên `vtkMRMLMarkupsCurveNode` thật bị `preview_from_markups` từ chối; parent transform phi tuyến (`vtkMRMLGridTransformNode`) trên node cung bị từ chối và xóa preview; chuyển sang `audit` hoặc `patient_consultation` khi `timer` đang chạy đều dọn sạch `pano_panel`, gập `pano_box`, tháo sạch observer, và xóa node cung tạm thuộc panel.

### 4.3. Portability, Windows Readiness & WP Gate

- `scripts/check_portability.py` (toàn repo & 5 tệp Python `V2-32`): `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_windows_readiness.py`: `Windows readiness: 244 files, 0 findings (advisory)` (exit `0`).
- `scripts/check_wp_gate.py --wp V2-32 --base main`: `OK: WP V2-32 passed anti-shortcut & anti-overfit gate.` (exit `0`).
