VERDICT: PASS

# AUDIT-V242 · Kiểm toán đối kháng độc lập `V2-42` (`d2c5bde`, nền `112f7aa`)

- **Thanh tra viên:** Antigravity (`Gemini 4 Carbon High`) — độc lập khác dòng model với builder (`Neon Extra`).
- **Ngày / Nhánh:** `2026-12-16` · `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V242` (`team/AUDIT-V242` tại `d2c5bde`, gốc `112f7aa`). Không sửa `ivn/`, `slicer/`, `tests/`, `scripts/`; không mở Slicer GUI; không chạy full suite; không merge/push.
- **Tổng hợp:** **P0: 0 · P1: 0 · P2: 2** (ghi chú kỹ thuật không chặn merge).
- **Mức kiểm chứng:** Kỹ thuật trên macOS ARM64 — phantom giải tích đa pose `SE(3)` (`.venv` Python `3.14.6` + `PythonSlicer` `3.9.10`) và chạy thực tế `PythonSlicer` + VTK C++ trên cả hai ca mẫu `real_lower`, `real_upper` (`IMPLANTVN_DEMO_BUNDLE_DIR`, nhãn `ESTIMATED`, `review_status="draft"`). Slicer 5.8.1 GUI đã kiểm ở bước build; **chưa** kiểm trên máy trạm Windows thật; **chưa** nghiệm thu lâm sàng.

## 1. Phạm vi diff, đường dẫn `ivn` & tương thích `main` (`713d37b`)

- **`ivn.__file__`:** Cả `.venv` và `PythonSlicer 3.9.10` nạp đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V242/ivn/__init__.py`.
- **`git diff --stat 112f7aa..d2c5bde` (6 tệp, `+933 / -30` dòng):** `ivn/guide_window.py` (`+156/-6`), `slicer/ImplantVN/ImplantVNLib/logic/guide_window_step.py` (`+114/-15`), `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py` (`+111/-9`), `scripts/slicer_window_drillstop_check.py` (`+305`), `tests/test_v2_42_window_insertion_drillstop.py` (`+258`), `outputs/agent_mailbox/to_claude/V2-42_DONE.md` (`+19`). Không đụng `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, `tests/contracts/`.
- **Kiểm xung đột với `main` hiện tại (`713d37b`):** `git merge-tree --write-tree main HEAD` sạch (`0bf76de9bf0078eff46b70c19d2a4cfa2d527ad3`, exit `0`). Đối chiếu ngữ nghĩa các nhánh đã lên `main` sau `112f7aa` (`ivn/drill_protocol.py` ở `V2-52` thêm `_dec_frac` & kiểm `chord_wall_mm`; `ivn/guide_pipeline.py` ở `V2-47`; `guide_export_panel.py` ở `V2-43`; `main_shell.py` ở `V2-46`/`V2-55`): `simulated_window_stop` (`Ø3.0 / Ø7.5`, `wall=2.25 mm`, `64` đoạn → `chord_wall=2.24853 mm` thỏa dung sai `0.5% / 0.01 mm`) tương thích hoàn toàn.

## 2. Kết quả tấn công đối kháng 4 hạng mục `V2-42`

1. **BSP-M6-01 (Hướng lắp thủ công nhánh cửa sổ):**
   - Probe chặn fail-closed `100%` vector `0`, subnormal `1e-310`, `1e-13`, `NaN`, `±Inf`, ngược dấu `z` theo hàm, `d_z = 0`, `jaw=None`, vector có `d_z > 0` đúng dấu hàm trên nhưng vuông góc đúng `90°` (`d · axis = 0`) hoặc tù `90.01°` so với trục implant nghiêng `20°`, vector thỏa cả dấu hàm lẫn `d · axis > 0` nhưng đi ngược mặt phẳng nhai nghiêng (`dot(d, occlusal_up) >= 0`), và góc nghiêng cực đoan `88°` trên cả `real_lower`/`real_upper` (không fallback ngầm về `open_rim`).
   - Vector phi chuẩn hóa (`1e-3×..999×`) được chuẩn hóa đơn vị chính xác (`< 1e-15`); tỷ lệ `undercut` bất biến `< 1e-12` qua phép dời cứng `SE(3)` (`4` góc Euler 3D + tịnh tiến `(137.4, -89.2, 42.7)` mm).
   - Trên `real_lower` (`14 303` tam giác nắp) và `real_upper` (`21 409` tam giác nắp), `inspection_support(..., fixed=True)` ghi `plane_normal_source="selected_direction"`, `up_lps == -direction` (`atol=1e-12`), và pháp tuyến nắp cắt `strict_cut` đạt `min(|n · d|) = 1.000000000000`.
2. **BSP-M6-05 (`WindowDrillStop` / `drill_stop_pocket` / `check_drill_stop` / đa sleeve):**
   - Không suy diễn trường `+400h` `[CXM]` của `BSP!0x140b595d0`; tái dùng kích thước `ivn/drill_protocol.py` + `check_catalog_guide`.
   - Probe chặn fail-closed: thiếu kit/`None`/`{}`/`bool`, `step_index=True` (`bool`), biên chính xác `base.height_mm <= axial` (`0.005575 mm` ở `spacing=0.3 mm`), `drill_stop` `NaN`/âm/`opening_angle_deg >= 360°`, `stop.outer <= seat.channel_diameter_mm` (dù `> sleeve.inner`), `wall < stop.min_wall_mm`, `stop.min_wall_mm > thickness_mm` thân máng (`2.25 > 2.10 mm`), có `LipSpec`, lưới thô `collar_height < 2*spacing`, `radial_relief_mm` âm/`NaN`/`bool`/quá lớn, và cửa sổ lấn ống cữ.
   - Bóp méo đỉnh mesh kiểm chứng độc lập cả 3 cổng `check_drill_stop`: hẹp hốc bán kính (`gap <= 0`), hẹp kênh khoan (`channel <= max_drill_d/2`), và mất mặt phẳng vai tựa tại `h = shoulder`.
   - **Đa sleeve trong `GuideWindowStep.build`:** vòng lặp `for sp in ctx.sleeves` và `check_window_clearance` kiểm đủ mọi sleeve — probe xác nhận sleeve #2 vuông góc `90°`/ngược chiều/góc tù, sleeve #2 chạm cửa sổ, hoặc truyền `2` sleeve kèm `WindowDrillStop` đơn trụ đều bị chặn fail-closed, không bỏ sót sleeve thứ 2.
3. **AUDIT-V220 P2-2 (`_clip_aperture_z`):**
   - Qua `25` tư thế `SE(3)` ngẫu nhiên (`SO(3)` × `[-150, 150]³` mm): thành đối diện toàn hàm sát ngoài lát cắt (`|q_z| = half[2] + 1e-4` và `40 mm`) cùng cầu chéo chỉ cắt hình chiếu XY ngoài `|q_z| > half[2]` cho `0/25` va chạm giả (`width=4.0, height=3.0 mm`); thanh chéo mảnh có cả 3 đỉnh nằm hoàn toàn ngoài hộp cửa sổ nhưng xuyên góc `(-inner, inner)` bên trong `|q_z| <= half[2]` bị bắt `25/25` (`100%`).
4. **AUDIT-V225 P2-1 (`_watch_inputs`):**
   - Kiểm đủ `16` nguồn tín hiệu/observer trực tiếp (`transform_node`, sửa điểm `reference_line`/`direction`/`gingival_marks`, các ô `fields`/`direction_spins`/`margins`/`insertion_mode`/`opening_side`/`decimate`/`hugging`/pickers của `GuideExportPanel`, `_mode_combo`, `_workflow_combo`) và `3` sự kiện `_check_preview` (`ios_model` mesh/transform, `implant_model` khi khóa đổi): mọi trường hợp đều gỡ `preview_node` khỏi scene, tắt `export_btn`, xóa `_draft`/`_preview_key` và ngắt sạch `100%` `_observers` & `_signals` ngay lập tức (kể cả khi worker đang chạy); `box.destroyed(QObject*)` gọi `_unwatch`.

## 3. Phát hiện thanh tra (Findings — 0 P0, 0 P1, 2 P2)

- **P2-1 (`ivn/guide_window.py:449-450, 483` — biên phẳng tuyệt đối `|q_z| == half[2]` trong `_opening_profile` đơn lẻ):** `_clip_aperture_z` dùng bất đẳng thức không dung sai `abs(z) <= depth` / `z.max >= -depth`. Trên mesh giả lập có đáy túi mù phẳng nằm **đúng trên mặt biên toán học** `local_z = -half[2]`, ở `I_4` hàm chặn đúng, nhưng qua `50` phép dời cứng `SE(3)` ngẫu nhiên có `3/50` lượt sai số làm tròn `float64` (`~1e-14 mm`) đẩy `q_z = -half[2] - O(1e-14)` làm đáy mù bị cắt bỏ. Không ảnh hưởng đường xuất thật vì `build_guide_with_windows` + `measure_window_stl` vẫn chặn túi mù fail-closed qua hai cổng độc lập `min_wall_thickness` và `topology.genus == len(windows) + len(sleeves)`.
- **P2-2 (`slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py:169, 366`, `main_shell.py:1098-1135` — thiếu hook `dispose()` tường minh trong `dispose_panels()`):** `GuideWindowPanel` dọn observer qua `_discard_preview()` và `box.destroyed(QObject*)`, nhưng chưa có phương thức `dispose()` đăng ký trong `ImplantVNShellView.dispose_panels()` / `scene_closing()`. Nếu gọi `shell.dispose_panels()` trước khi Qt hủy `QGroupBox`, còn `22` VTK observers, `19` Qt signals và `preview_node` cho tới khi widget bị hủy hoặc đầu vào đổi (mọi đường `_poll()`/`on_export()` sau đó vẫn fail-closed). Ngoài ra `scene.model_node` `MeshModifiedEvent` gọi `_check_preview` (vốn không băm trực tiếp `scene.model_node`), nên khi sửa kích thước trụ trong Slicer sự kiện dọn tức thì thực chất đến từ `TransformModifiedEvent` của `scene.transform_node` ngay dòng kế tiếp.

## 4. Bằng chứng thực thi nguyên văn

- **`PythonSlicer 3.9.10` AST & đường dẫn (qua `resource_guard.py`):**
  `PY: 3.9.10 IVN: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V242/ivn/__init__.py AST_39_OK 5`
- **Pytest đích (`-q -n 1`, qua `resource_guard.py`):**
  `tests/test_v2_42_window_insertion_drillstop.py tests/test_guide_window.py slicer/ImplantVN/tests/test_guide_window_step.py` → **`70 passed, 4 warnings in 141.55s (0:02:21)`** (4 `DeprecationWarning` của test `start_index` cũ).
- **Probe đối kháng độc lập (`PythonSlicer 3.9.10` + VTK C++, qua `resource_guard.py`):**
  - `probe_audit_v242.py`: `PROBE 1 PASS` · `PROBE 2 PASS` · `PROBE 3 DONE` · `PROBE 4 DONE` · `ALL PROBES COMPLETED` (exit `0`).
  - `probe_pyslicer_real_v242.py` (`real_lower` & `real_upper`, dựng VTK + xuất & đọc lại STL nhị phân):
    - `[V2-42] real_lower tilt=5.00002 undercut=0.426866% wall=2.604255 required=2.601168 clearance=3.698925 pocket_depth=6.628719 radial_gap=0.292000 triangles=68120 Euler=-2 components=1 boundary=0 self=0 collar_Euler=2`
    - `[AUDIT-V242] real_lower PythonSlicer real-case cap_tris=14303 min_dot=1.000000000000 PASS`
    - `[V2-42] real_upper tilt=5.00000 undercut=0.000000% wall=2.610715 required=2.601168 clearance=3.531001 pocket_depth=4.320075 radial_gap=0.371918 triangles=85232 Euler=-2 components=1 boundary=0 self=0 collar_Euler=2`
    - `[AUDIT-V242] real_upper PythonSlicer real-case cap_tris=21409 min_dot=1.000000000000 PASS`
- **Static Gates:**
  - `check_portability.py` → `OK: 0 portability violations found.`
  - `check_windows_readiness.py ivn slicer scripts` → `Windows readiness: 256 files, 0 findings (advisory)`
  - `check_wp_gate.py --repo "$PWD" --wp V2-42 --base main` → `OK: WP V2-42 passed anti-shortcut & anti-overfit gate.`
