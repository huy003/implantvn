VERDICT: FAIL

# AUDIT-V258R · Tái kiểm chéo độc lập khác họ `V2-58` (`013e444..b5d60c9`, `ivn/guide_pipeline.py`)

**Chưa ghép. Còn 1 P0 (G-1), 0 P1 (G-3 đã đóng) và 1 P2 (G-6b ở đường pose).** `Carbon High` kiểm độc lập bản vá `b5d60c9` của `Neon Extra` ngày 16/12/2026 trên `team/AUDIT-V258R` (`CBCT_LPS`, mm). `ivn.__file__` trỏ đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V258R/ivn/__init__.py` ở cả `.venv` (Python 3.14.6) và `PythonSlicer` (Python 3.9.10, NumPy 1.26.4, VTK 9.2.20230607). Không sửa `ivn/`, `slicer/`, `tests/`.

## 1. P0 · G-1 — Đóng mẫu đặc cũ nhưng hở 3 phản ví dụ mới cho `CONSISTENT` giả & xuất được `guide.stl` sai

- **Đối chứng mẫu cũ của `AUDIT_V258.md` (đạt):** Đám mây đặc `30×7.5×22 mm` (2000 điểm, `100` seed `0..99`) với `bad = (0, −√(1−0.15²), 0.15)`: khi thiếu `reference_up_lps`, `32°` trả `WARNING 100/100` (seed 42 lệch `3.529296°`), còn `45°/48°/60°/75°` đều fail-closed `UNKNOWN 100/100` (`0/100` `CONSISTENT` giả ở cả `strict_per_implant=False/True`). Khi truyền `reference_up_lps=up_true`, cả 5 góc khôi phục `3.529296°`, `bad -> WARNING 100/100`, `-up_true -> CONSISTENT 100/100`. Bốn khối răng `7×7.5×22 mm` mở đáy đồng phẳng đạt `0.00000000°` (`32°..75°`), đảo `F[:, ::-1]` trả `UNKNOWN/UNKNOWN` (thiếu/có `reference_up_lps`), lưới kín `60°/75°` trả `UNKNOWN` khi thiếu ref và `WARNING/CONSISTENT` khi có ref. `run_guide_pipeline` & `run_guide_from_pose` đã truyền `teeth_faces` & `reference_up_lps`. Hoán vị đỉnh + xáo mặt qua 64 phép `SE(3)` (`‖t‖ = 1000 mm`) đạt `max ‖n′−Rn‖ = 9.088e-16 / 6.207e-15 / 8.922e-15`.
- **Phản ví dụ P0-1a — Phá `_is_hollow_dental_arch` ([L931–945](../../ivn/guide_pipeline.py#L931), [L1035–1041](../../ivn/guide_pipeline.py#L1035)) bằng ROI mất răng cửa (đúng bài toán implant một răng):** Khi đám mây/lưới răng quanh vị trí mất răng cửa có khoảng trống ở tâm và thiếu `reference_up_lps` (đúng cách `GuideExportPanel._run_from_pose` L715 và `guide_export_step.prepare_pose` L71 đang gọi), hình chiếu lên mặt phẳng vành `(v[:,1], v[:,2]) = (up, MD)` rỗng tại khe mất răng (`p05/rmed ≥ 0.45`, `in45 = 0 ≤ 0.02`, hai trụ răng hai bên phủ `18/24 ≥ 10` bin góc). Hàm nhận nhầm khe mất răng đứng thành lòng móng ngựa toàn cung và chọn cứng `n = v[:,0]` (trục ngoài–trong, sai `~90°`) với mọi góc nghiêng `θ ≥ 30°` (`|sin θ| ≥ 0.5`):

| Mẫu ROI khuyết răng cửa (thiếu `reference_up_lps`) | Góc `θ` | Sai góc `n` vs `up` | `bad·up` thật | `bad` (`strict=True`) | `-up` đúng |
|---|---|---:|---:|---|---|
| Đám mây 2000 điểm, khe `8.4 mm` (`\|x\|∈[4.2,12]`, `BL=7`, `H=17`) | `32°..75°` | `90.0630°` | `+0.397..+0.916` | **`CONSISTENT 100/100` seed** | `WARNING 54/100` |
| Lưới kín watertight (`validate_closed_mesh`), khe `11 mm` (`\|x\|∈[5.5,13.5]`) | `32°..75°` | `89.9598°` | `+0.397..+0.916` | **`CONSISTENT` cả 5 góc** | `CONSISTENT` |

- **Xuất thật `guide.stl` với trục implant chĩa ngược ra miệng:** Trong `PythonSlicer 3.9.10` (`iso=flying_edges`), gọi `run_guide_pipeline(..., teeth_points_lps=pts_gap60, prepare_only=False)` với `bad` (`bad·up60 = +0.781227`) trên hộp chuẩn `guide_inputs` vượt qua mọi cổng hướng/lắp/thân và **ghi thành công `guide.stl` ra đĩa** (`895,884 B`, `17,916` tam giác, `jaw_orientation.status = "CONSISTENT"`).
- **Phản ví dụ P0-1b — Phá `_open_mesh_outward_check` ([L894–929](../../ivn/guide_pipeline.py#L894), [L1000–1005](../../ivn/guide_pipeline.py#L1000)):**
  1. *Lưới hở 1 mảnh liên thông, đa tạp, tôpô đĩa đảo winding `F[:, ::-1]` lọt kiểm:* Trên mặt mở đơn liên (`V=709, E=1876, F=1168, χ=1`, 1 vòng biên, nghiêng `32°`) gồm bàn răng sau `20×20 mm` ở `z_local=0..1.8 mm` nối với 5 dải răng trước bậc thang ở `z_local=20 mm`, `c_rim` (trọng số chu vi) cao hơn `c_surf` (trọng số diện tích) làm nón từ `c_rim` có `v_cap6 < 0` và `h_offset < 0` ở chiều quấn đúng (`UNKNOWN`), nên **bản đảo `F[:, ::-1]` có `v_cap6 > 0` VÀ `h_offset > 0`**, lọt qua `_open_mesh_outward_check`, trả pháp tuyến ngược `172.1998°`, báo **`bad = CONSISTENT`** và `-up = WARNING`.
  2. *Lưới răng chiều quấn ngoài chuẩn bị cắt FOV ở mặt nhai (`open_occlusal=True`):* Bốn khối răng `32°` đóng kín chóp nhưng hở mặt nhai (mô phỏng FOV CBCT cắt cụt đỉnh múi răng hàm trên) cho tổng Stokes `n = -up_true` (ngược `180.000000°`, `n_z = +0.848 > 0`), đạt cả `v_cap6 > 0` lẫn `h_offset > 0`, và L1003 bỏ qua kiểm `n·ref` khi `reference_up_lps is None` → **`bad = CONSISTENT`**, `-up = WARNING`.
- **Cần sửa:** Không dùng tiêu chí rỗng tâm 2D thuần túy trên `(v[:,1], v[:,2])` để mở khóa `v[:,0]` khi chưa loại trừ khe mất răng trong mặt phẳng vành; truyền `reference_up_lps` giải phẫu độc lập từ bundle/toàn hàm xuống các điểm gọi Slicer; ở nhánh lưới hở L1000–1005 phải kiểm dấu theo `ref` (kể cả khi thiếu `reference_up_lps`) và kiểm chiều quấn theo từng vòng biên thay vì một tâm `c_rim` toàn cục.

## 2. P1 · G-3 — ĐÃ ĐÓNG (`0 P1`)

Tứ diện đóng kín (`validate_closed_mesh`, `up=(0,−1,0)`, `n=(0,−cos 20°,sin 20°)`, `depth=2`, footprint `[-5,5]²`) qua `_point_in_closed_polygon` trên cả `crop_cap_height` lẫn `footprint_with_levels` đạt bất biến tuyệt đối `24/24` phép quay trục có dấu và `64` phép `SE(3)` (`‖t‖ = 1000 mm`):
- `x = 4.99999999`: `24/24` đạt `1.4558809370648094 mm`; `64` `SE(3)` `max_err = 5.707e-14 mm` (cả hai hàm).
- `x = 5.0`: **`24/24` nhất quán `1.4558809370648094 mm`** (đóng lỗi chia đôi `12/12` của `AUDIT_V258`); `64` `SE(3)` `max_err = 5.040e-14 mm`.
- `x = 5.00000001`: `24/24` đạt `0.0 mm`; `64` `SE(3)` `max_err = 4.727e-14 mm` (`crop_cap_height`) và `0.000e+00` (`footprint_with_levels`).

## 3. P2 · G-6 — Đóng ở đường tìm khe, còn lọt `DecisionError` & `bool` ở đường pose (`1 P2`)

- **Đã đóng mục cũ:** Trên cung `R=21 mm` khuyết `49°–62°` (`gap_width = 4.0912 mm`), `find_arch_site`, `site_from_pose` và `research_sleeve_input` với đường kính/chiều dài `{-1, 0, NaN, +Inf, -Inf, True}` đều ném `GuidePipelineError` (`0` `DecisionError`).
- **Tồn đọng P2 · G-6b ([L1408–1414](../../ivn/guide_pipeline.py#L1408), [L1690–1695](../../ivn/guide_pipeline.py#L1690)):** `sleeve_input_for_pose` truyền thẳng `float(diameter_mm), float(length_mm)` vào `ImplantPlan` không qua `_finite_scalar`, và `run_guide_from_pose` không bắt `DecisionError`. Với `diameter_mm` hoặc `length_mm` ∈ `{-1, 0, NaN, +Inf, -Inf}`, **cả hai hàm để lọt `DecisionError`** (`20/20` trường hợp); riêng `sleeve_input_for_pose(..., diameter_mm=True)` ép `float(True) -> 1.0 mm` và trả `SleeveInput` hợp lệ giả.

## 4. Kiểm thử đích, 2 ca mẫu BlueSky và cổng tĩnh

Mọi lệnh chạy qua `resource_guard.py --kind python --wait` với 7 biến giới hạn luồng `= 1`, UTF-8 `en_US`, không mở Slicer GUI, không chạy full 6150 test:
- **Pytest đích (7 tệp):** `tests/test_v2_58_guide_pipeline_p0_p1.py`, `test_guide.py`, `test_guide_pipeline.py`, `test_v2_04_sleeve_collision_jaw_axis.py`, `test_audit_v204.py`, `test_v2_47_safety_flipped_axis_and_dispose.py`, `slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py` → **`163 passed in 35.84s`**.
- **2 ca mẫu (`PythonSlicer 3.9.10`):** `scripts/slicer_insertion_and_drill_check.py` → `real_lower PASS 0.106190% -> 0.024128% backend=vtk steps=3 Euler=2` · `real_upper PASS 0.000000% -> 0.277219% backend=vtk steps=3 Euler=2`. Đo trực tiếp `real_lower` / `real_upper`: lệch đoạn trước `P25(y)` `15.5017° / 21.8307°`; lưới IOS hở `ok/inv/flip/flip_ref = CONSISTENT/WARNING/UNKNOWN/UNKNOWN`.
- **Cổng tĩnh & Git:** `diff 013e444..b5d60c9` đúng 3 tệp (`+313/−36`, không đụng `config/`, `tests/contracts/`, G1–G3); `AST_39_OK`; `check_portability.py`: `0 violations`; `check_windows_readiness.py`: `257 files, 0 findings`; `check_wp_gate.py --repo "$PWD" --wp V2-58 --base main`: `OK`; `git merge-tree --write-tree main HEAD`: `exit 0`, cây `d7a600222f10b426ea896038c44267f59eecbf4a` (`main` tại `713d37b`). Đối chiếu BSR (`x/kb/K3_guide_dossier.md`, `BSP!0x140275540`) & OSS (`Dental-CBCT-Viewer/src/core/guideGeom.ts`, `dentistry-implant-planner/dentistry/plan_geometry.py`).
- **Mức kiểm chứng:** **synthetic có đáp án giải tích + chạy trên 2 ca mẫu `real_lower`/`real_upper` trong `PythonSlicer` thật (macOS)**; chưa chạy máy trạm Windows, chưa nghiệm thu lâm sàng.
