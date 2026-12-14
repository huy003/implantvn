# AUDIT-V205: Thanh tra độc lập `team/V2-05` (`8992520`, gốc `896f0a3`)

VERDICT: PASS

Thanh tra độc lập (Antigravity / Gemini) tại worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V205` (nhánh `team/AUDIT-V205`). Không sửa code sản phẩm (`ivn/`, `slicer/`, `config/`); chỉ bổ sung bộ probe phản ví dụ [test_audit_v205.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V205/tests/test_audit_v205.py), báo cáo này và phiếu `AUDIT-V205_DONE.md`.

## 1. Phạm vi và kiểm tra hợp nhất
- Diff thật `git diff 896f0a3..8992520`: 8 file (`ivn/fdi_assign.py`, `ivn/frames.py`, `ivn/planner.py`, `ivn/seg_runner.py`, `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py`, `slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py`, `tests/test_v2_05_labels_state_cancel.py`, `outputs/agent_mailbox/to_claude/V2-05_DONE.md`).
- `git merge-tree --write-tree main team/V2-05`: không xung đột (`92809273a2e61f221e3d91199bd8f0ab9623d5e5`).
- Đường dẫn import `ivn.__file__` đã kiểm chứng ở cả `.venv` và `PythonSlicer` trỏ đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V205/ivn/__init__.py`.

## 2. Đối chiếu BSR (3 tầng) và OSS

| Hạng mục | Nguồn BSR & OSS đối chiếu | Kết quả thanh tra |
|---|---|---|
| `R-19-04` kéo/nhả & LPS | `BlueSkyPlan.exe!140557390`, `R-19_blueskyplan_partA_l3.md`, `opensource/Dental-CBCT-Viewer/src/core/implantGeometry.ts:96-130` | `SlicerImplantScene` chỉ giảm tần suất `_follow_platform` (60 Hz) trong khi kéo; `end_drag` đọc trực tiếp ma trận world LPS từ MRML transform khi nhả (độc lập DPI 96/144/192). `rotation_between` bỏ làm tròn ngưỡng `1 - 1e-12` và tránh chia `1 + c` gần `pi`; `frames.assert_rigid` chặn `NaN`/`Inf` ở cột tịnh tiến. |
| `R-20-05` phiên & hủy seg | `BlueSkyPlan.exe!140835920`, `K8_segmentation_dossier.md`, `R-20_blueskyplan_partB_l3.md`, `opensource/SlicerDentalSegmentator/.../SegmentationWidget.py:241-253,379-396` | Hủy hợp tác kiểm tra ở mọi biên (trước runner, sau `subprocess.run` kể cả exit 0, đọc/ghi cache atomic, lọc đảo, staging `save_segmentation`, `load_segmentation`). Tách riêng `SegmentationOutOfMemory` và `SegmentationTensorError` theo thông điệp lỗi tường minh (không suy từ exit code 2 hay tiến độ 100/100). Cache khóa chặt `series_sha256`, `input_sha256`, `volume_sha256`, `meta_sha256` và tái kiểm từng voxel mask đối với legacy bundle (`_legacy_cache`). |
| `R-25-04` nhãn implant | `BlueSkyPlan.exe!140845040`, `EXHAUST_GAP_BACKLOG.md`, `opensource/ToothSeg/.../assign_majority_tooth_labels.py:28-53` | `assign_implant_label` giữ nguyên mọi ứng viên (sắp xếp tất định theo `(distance_mm, system, number)`), loại trừ `d == T` (`d < T`), trả `"ambiguous"` + `fdi=None` khi `len(hits) > 1` hoặc trùng/xung đột FDI–Universal, trả `"disabled"` khi tắt. `PlannerInput` & `plan_with_diagnostics` giữ nguyên `site_fdi` tường minh, không ghi đè im lặng. |
| `R-25-06` láng giềng 16/17 | `BlueSkyPlan.exe!140847b80`, `EXHAUST_GAP_BACKLOG.md`, `opensource/ToothSeg/toothseg/datasets/toothfairy2/gt_instances.py:92-115` | `tooth_neighbors` dùng `_ARCH_FDI` (tách 2 cung theo `j // 16 == i // 16`), tách khỏi `FDI_ORDER`. Universal `16` -> `((15,), (14,))`, Universal `17` -> `((18,), (19,))`, không trùng lặp, không chéo hàm, fail-closed cho mọi số ngoài miền hoặc `bool`/float/chuỗi. |

## 3. Probe phản ví dụ độc lập (`tests/test_audit_v205.py`)
- **Nhãn & Planner (19 cases):** hoán vị toàn phần bộ ứng viên xung đột FDI/Universal (`46` vs `30` cùng khoảng cách, `45`, `47` tại biên `d == T`, `T = 0`), kiểm tra đối xứng 32 răng qua `nav_export.fdi_to_universal`, 13 ca ngoài miền/sai kiểu, giữ nguyên `site_fdi=46` và `site_neighbors_fdi` khi gợi ý lệch hoặc mơ hồ.
- **Kéo/nhả/Undo & G1–G3 (15 cases):** 50 sự kiện kéo nhanh ở 96/144/192 DPI (chỉ 1 lần redraw khi kéo, `approval_blocker()` chặn duyệt, `last_report` không rò preview chưa commit), Undo trước khi nhả hủy preview không tăng version gate, Undo sau khi nhả khôi phục pose cũ và cập nhật gate, timer trễ sau Undo không ghi đè, góc `5e-7 rad` gần `0` và `pi` đạt `assert_rigid` với sai số `< 1e-12 mm`, chặn `NaN`/`±Inf`/phản chiếu/scale, và kiểm `min_bone_wall_effective_mm` dưới ngưỡng G1–G3 vẫn `FAIL`.
- **Phân đoạn & cache (10 cases):** hủy ở `CancelledError`, subprocess exit 0 khi đã hủy, trước `os.replace` cache, sau `apply_island_filter`, trước thay thế `manifest.json` của `save_segmentation`; phân loại lỗi tensor (`list`, `bool`, `float32`, sai shape/ndim); đổi `series_uid` / voxel spacing từ chối cache cũ; sửa `case_id` hoặc voxel `arrays.npz` trên legacy bundle (kể cả khi cập nhật checksum `manifest.json`) đều bị `RealSampleError` từ chối.
- **Golden K24 (1 case):** `GOLDEN_SHA256` (`473b25b0a79c3fdf56684f737756b4e51b88530243b3128aa5504179191f09b4`) bit-identical khi không bật metadata nhãn; khi bật vẫn giữ nguyên `site_fdi=46`.

## 4. Lưu ý không chặn (P2 / quan sát kỹ thuật)
- **P2-1:** `Debouncer._fire()` kiểm tra `self.pending` mà không có thế hệ bộ đếm; nếu hủy debounce bằng `undo()` rồi chỉnh ngay spinbox mới trước khi tín hiệu timeout cũ rút khỏi hàng đợi Qt, timeout cũ sẽ bắn sớm trên `current_pose` mới (vẫn commit đúng pose mới nhất, không rò pose đã hủy).
- **P2-2:** `SlicerImplantScene.attach` gắn observer `LeftButtonPressEvent`/`LeftButtonReleaseEvent` theo danh sách view hiện tại của `layoutManager()`; nếu đổi bố cục layout sau khi `attach` trong phiên Slicer, view mới tạo sẽ chỉ nhận `Start/EndInteractionEvent` từ transform node chứ chưa có observer pointer trừ khi panel gắn lại scene.
- **P2-3:** `_legacy_cache` truy cập `meta["model_version"]` trực tiếp; nếu tệp `seg_meta.json` cũ bị hỏng thiếu khóa này sẽ ném `KeyError` thay vì `RealSampleError` (vẫn fail-closed).

## 5. Kết quả thực thi xác minh
- `.venv` `pytest -q tests/test_audit_v205.py`: **44 passed in 1.15s**.
- `.venv` `pytest -q` nhóm 9 file (`test_fdi_assign.py`, `test_planner.py`, `test_seg_runner.py`, `test_k24_crown_axis.py`, `test_implant_edit.py`, `test_real_sample.py`, `test_u1_u4_lifecycle.py`, `test_v2_05_labels_state_cancel.py`, `test_audit_v205.py`): **236 passed in 20.11s**.
- `PythonSlicer` (3.9.10, numpy 1.26.4, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`): `real_segmentation.load_segmentation` PASS trên cả `real_lower` `(450, 550, 550)` và `real_upper` `(262, 394, 394)` (đủ 5 mask `draft_ai`), smoke `tooth_neighbors` + `transform_between(5e-7 rad)` PASS.
- Slicer 5.8.1 headless Qt/MRML (`--no-splash --no-main-window`):
  - `scripts/slicer_e2e_real_chain.py`: `real_lower` **PASS** (STL 14556 faces, PDF 23821 bytes), `real_upper` **PASS** (STL 17868 faces, PDF 23653 bytes).
  - Probe Qt/MRML trực tiếp (`StartInteractionEvent`, `LeftButtonPress/ReleaseEvent`, nghiêng `5e-7 rad`, Undo trước và sau khi nhả, đọc lại 5 mask cache/LPS): `real_lower` **PASS**, `real_upper` **PASS**.
- `scripts/check_portability.py`: **0 violations**.

Đủ điều kiện merge `team/V2-05` (`8992520`) lên `main`. Chưa kiểm tra trên máy trạm Windows thật hay nghiệm thu lâm sàng.
