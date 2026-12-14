# AUDIT-V212: Thanh tra độc lập `team/V2-12` (`e0bd53c`, gốc `fefbab5`)

VERDICT: PASS

Đủ điều kiện merge `team/V2-12` lên `main`. Không phát hiện lỗi P0/P1/P2; ghi nhận 3 quan sát P3 không chặn merge.

## 1. Phạm vi và kiểm tra môi trường

- Worktree thanh tra: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V212` (nhánh `team/AUDIT-V212`). Không sửa code sản phẩm (`ivn/`, `slicer/`, `config/`); chỉ thêm bộ probe [test_audit_v212.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V212/tests/test_audit_v212.py), báo cáo này và phiếu `outputs/agent_mailbox/to_claude/AUDIT-V212_DONE.md`.
- Kiểm `import ivn` (`ivn.__file__`) trỏ đúng worktree ở cả hai môi trường:
  - `.venv` (Python 3.14.6): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V212/ivn/__init__.py`
  - `PythonSlicer` (3.9.10, UTF-8) & `Slicer 5.8.1`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V212/ivn/__init__.py`
- `git diff --stat fefbab5..e0bd53c` (13 file): `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json`, `ivn/fdi_assign.py`, `ivn/geom/dicom_io.py`, `ivn/guide_hug.py`, `ivn/mesh_ops.py`, `ivn/pano.py`, `ivn/plan_default.py`, `ivn/planner.py`, `ivn/vns_refine.py`, `outputs/agent_mailbox/to_claude/V2-12_DONE.md`, `slicer/ImplantVN/ImplantVNLib/logic/layers.py`, `slicer/ImplantVN/ImplantVNLib/logic/pano_step.py`, `tests/test_v2_12_autoplan_interaction.py`.
- `git merge-tree --write-tree main team/V2-12`: sạch (`7fa46252c34e78ffb5a9d1f4ac7d30c03d269d93`, 0 xung đột với `main @ 85ac4be` đã có `V2-02`).

## 2. Đối chiếu 3 tầng BSR và mã nguồn OSS

- **BSR (`/Users/dinhphuhuy/Desktop/blue`):**
  - Tầng KB: `x/kb/findings/R_A_autoplacement_L3.md`, `x/kb/findings/R_A_verification.md`, `x/kb/exhaust/shards/{R-11_hidden_FUN.jsonl,R-13_hidden_FUN.jsonl}`.
  - Tầng SQLite (`x/tech/functions.sqlite?immutable=1`):
    - `BlueSkyPlan.exe!141438510` & `141458510`: nhánh tất định bone limits -> position -> inclination. `suggest_ridge_center` đo hai tia BL trong `[0.5, 10.0) mm` ở độ sâu `1.5..2.5 mm`, giữ riêng ở `r11_comparison` (`applied=False`).
    - `BlueSkyPlan.exe!14145ca80` & `14145d160`: đĩa Gauss `exp(-0.1*(ox^2+oy^2))`, cửa sổ `10 mm` từ mẫu đạt `>=1`, làm trơn Nadaraya-Watson `exp(-|dx|)` (tổng `(-0.5)+(-0.5)`), chi phí `|slope| + 0.5*sum(max(0, -diff))`. Tách biệt khỏi K15 và gắn nhãn nhạy gain.
    - `BlueSkyPlan.exe!14143d420`: kiểm tra slot `2..8` (`<2` hoặc `>8` bỏ qua), ngưỡng `1.4 * width` (`DAT_14279f6c0`), hai bảng chưa gán hàm nên `estimate_missing_teeth` trả `None` khi bất đồng.
    - `BlueSkyPlan.exe!14084fc10`: xác định điểm CT từ răng kề; `ct_gap_neighbors` & `suggest_ct_site` yêu cầu đúng thứ tự cung CT (đảo chiều hàm dưới), cùng hàm, không trùng, không mơ hồ.
    - `BlueSkyPlan.exe!1402f15f0` & `Splint.exe!1406c6b20`: BFS nửa cạnh từ mặt chọn với lọc mặt sau và bán kính `t<1`; trọng số `sin^2(pi*t/2 - pi/2) = cos^2(pi*t/2)` và độ dịch mm tường minh trong `brush_region` / `local_brush_deform` / `preview_guide_brush`.
    - `BlueSkyPlan.exe!140d4e2d0`: đường quét nửa mở `int16`, ngưỡng `>527` (`0x20f`) khi `|dx| > |dy|` và `>749` (`0x2ed`) còn lại, `mu = int(mean)`, `sigma >= 30`, giữ `>= mu + 0.1*sigma`.
    - `BlueSkyPlan.exe!1409e05b0` & `1409e0a60`: kẹp tâm `[-1500, 7000]`, co đối xứng độ rộng theo hai biên `2*(c+1500)` và `2*(7000-c)`; dải suy biến giữ nguyên hiển thị.
  - Tầng archive: `01_Original_Archive-004.7z` (`BlueSkyPlan.exe`, `Splint.exe`).
- **OSS (`/Users/dinhphuhuy/Desktop/implant/opensource/`):**
  - `dentistry-implant-planner/dentistry/{ridge.py,arch.py}`: đối chiếu đặt implant tại trung điểm hai bản xương và thứ tự cung FDI/Universal (cấm đảo ngầm).
  - `DentCraft/crates/{dentcraft-mesh/src/region.rs,dentcraft-design/src/contacts.rs}`: đối chiếu BFS theo vùng liên thông, khóa đỉnh biên và kiểm định độ dày/tự giao sau biến dạng cục bộ.
  - `Dental-CBCT-Viewer/src/core/{archDetect.ts,volume3DPreset.ts}`: đối chiếu MIP slab (`>400`) và áp dụng window/level chỉ cho hiển thị.

## 3. Kết quả probe phản ví dụ độc lập (`tests/test_audit_v212.py`)

| Nhóm kiểm | Nội dung phản ví dụ | Kết quả |
|---|---|---|
| Autoplan (`R11-AUTOPLAN-*`, `R11-MISSING-TEETH-COUNT`, `R11-AUTO-IMPLANT-FROM-CT-TEETH`) | Sống hàm xoay + bất đẳng hướng, thiếu một giao tia, khe không nhất quán theo độ sâu (`inconsistent_limits`), lệch affine/det<0; oracle Nadaraya-Watson + OLS tại `step=0.5`, gain `0.47`/`2.6` đổi chi phí nhưng `plan_default` bất biến (`applied=False`); `slot=1` (`11/21/31/41`), bảng A/B bất đồng, thiếu nguồn rộng; nội suy khe bề rộng không đều, từ chối răng khôn/trùng/rỗng/đảo/khác hàm/tin cậy thấp; `PanoStepPresenter.run_from_detections` giữ `needs_manual_selection` | 3/3 PASS |
| CAD local edit (`R-21-04`, `R-22-03`) | Hai lá song song cách `0.05 mm` không lan xuyên sang lá kia; khóa chặt đỉnh ngoài `R` và `locked_ids`; trọng số `cos^2(pi*t/2)` khớp giải tích; chặn cạnh phi đa tạp, đỉnh thắt giữa hai lá, tự giao khi đẩy `-0.1 mm`; `preview_guide_brush` kiểm W-1..4, chặn mỏng dưới `min_wall_mm` và giữ nguyên lưới gốc; định thức hữu tỉ `Fraction` phân biệt `1e-12` tách vs cắt | 2/2 PASS |
| Pano & Display (`R31-02`, `R32-01`) | 6 tiêu chuẩn tại đường chéo `|dx|==|dy|` (`>749` vs `>527`), `sigma=29` loại vs `sigma=30` giữ, `mu` cắt nguyên, đường rỗng; kẹp `[-1500, 7000]`, `width=0`/sát biên giữ nguyên display node, từ chối `bool`/node sai; **SHA-256 voxel, `compare_arch_control`, `plan_default` bất biến 100%** | 2/2 PASS |
| Bất biến hệ thống (`assert_rigid`, `ReviewGraph`, `G1–G3`) | `assert_rigid` chặn phản xạ & scale; `ReviewGraph` chặn `ai`/`agent-audit` duyệt và lan truyền `superseded`; `safety_link` fail-closed khi thiếu `Constraint` hoặc `PairSafetyConfig` âm/rỗng | 1/1 PASS |

## 4. Quan sát P3 (không chặn merge)

- **P3-1 (`slicer/ImplantVN/ImplantVN.py`):** `ImplantVNWidget.setup()` chưa truyền `display_node` vào `PanoStepWidget` và `cleanup()` chưa gọi `self.pano_step_widget.dispose()` (đúng phạm vi đã nêu ở `V2-12_DONE.md`; kiểm Slicer 5.8.1 Qt riêng trên `PanoStepWidget` + `dispose()` PASS sạch).
- **P3-2 (`ivn/vns_refine.py:compare_inclinations`):** Đĩa ngang `coords` cộng trực tiếp theo tọa độ voxel `[i, j, 0]` giống BSR `14145ca80` thay vì xoay vuông góc trục với volume nghiêng/bất đẳng hướng (`unsupported_grid` chặn `step > 5`). Chấp nhận được vì chỉ là chỉ số `ESTIMATED / draft_ai` ngoài K15.
- **P3-3 (`ivn/mesh_ops.py:local_brush_deform`):** Chạy `self_intersections(..., query=affected)` trên toàn bộ mặt lưới `f` (chỉ kiểm vùng `affected` nhưng yêu cầu các mặt có định dạng hợp lệ) trước khi `preview_guide_brush` kiểm lại toàn thân kín.

## 5. Tổng hợp thực thi

- `.venv` `pytest -q -n 1` (11 file: `test_plan_default`, `test_planner`, `test_vns_refine`, `test_fdi_assign`, `test_mesh_ops`, `test_guide_hug`, `test_wp02_pano`, `test_pano_extra`, `test_pano_step`, `test_v2_12_autoplan_interaction`, `test_audit_v212`): **199 passed in 111.85s (0:01:51)** (0 failed, 0 skipped).
- `PythonSlicer` 3.9.10 UTF-8 (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`) trên `real_lower` & `real_upper` (`auto_mesh_index`, `assert_rigid`, `brush_region`, `local_brush_deform`, `compare_arch_control`, `density_window`, `PanoStepPresenter`):
  - `real_lower`: `idx=0`, `brush_moved=284`, `sha_invar=True`, `median_to_manual_mm=2.0761`, `mip_to_manual_mm=31.0248`, `pano_status=needs_manual_selection`.
  - `real_upper`: `idx=1`, `brush_moved=334`, `sha_invar=True`, `median_to_manual_mm=0.5546`, `mip_to_manual_mm=65.7423`, `pano_status=needs_manual_selection`.
- `Slicer 5.8.1` (`--no-splash --no-main-window`, UTF-8): `PanoStepWidget(PanoStepPresenter(), display_node=disp)` + `vtkMRMLScalarVolumeDisplayNode` + `apply_density_window` (`width=0`, `center=-1500/7000`, `(300, 1200)`) + `dispose()` -> `SLICER_QT_PANO_WIDGET: PASS` (exit 0).
- `scripts/check_portability.py` (mặc định và `tests/test_audit_v212.py`): **OK (0 portability violations)**.
- `scripts/check_wp_gate.py --wp AUDIT-V212 --base team/V2-12`: **OK**.
