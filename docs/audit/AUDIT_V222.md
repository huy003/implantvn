VERDICT: PASS — P0: 0 · P1: 0 · P2: 2

# AUDIT-V222: kiểm chéo độc lập `team/V2-22` (`687ec59`)

Ngày 14/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222` (nhánh `team/AUDIT-V222`, gốc `team/V2-22` `687ec59b33d62d0b0b388668e3ae1dfb0b2ecf20`, so với `main` `e93c1d568e16bd47b9af44a7aa13a757453edd17`). Không chỉnh sửa mã sản phẩm hay test; mọi probe độc lập chạy từ thư mục scratch ngoài repo. Mức kiểm chứng: kỹ thuật trên macOS (`.venv` + `PythonSlicer` 3.9.10 trên `real_lower` và `real_upper`, cùng bộ probe giải tích và phản ví dụ); **chưa** kiểm chứng ToothSeg GPU, widget UI Slicer, Windows hay nghiệm thu lâm sàng.

## 1. Xác nhận phạm vi diff & bảo mật biên đầu vào

- **Phạm vi `git diff main...HEAD` (5 tệp, +992 dòng, 0 tệp ngoài phạm vi):**
  - [tooth_isolate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222/ivn/tooth_isolate.py) (+376)
  - [tooth_seg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222/slicer/ImplantVN/ImplantVNLib/logic/tooth_seg_step.py) (+123)
  - [bench_v2_22_tooth_isolate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222/scripts/bench_v2_22_tooth_isolate.py) (+199)
  - [test_v2_22_tooth_isolate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222/tests/test_v2_22_tooth_isolate.py) (+271)
  - [V2-22_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222/outputs/agent_mailbox/to_claude/V2-22_DONE.md) (+23)
- **Đánh giá code & an toàn:**
  - `ivn/tooth_isolate.py` thuần tính toán mảng `CBCT_LPS` (không I/O tệp/shell, không chuyển hệ tọa độ ngoài `ivn.frames`). Khóa fail-closed với `validate_voxel_affine`, `frames.assert_rigid` (chặn phản chiếu `det <= 0`, shear/scale), `NaN`/`Inf`, `target_fdi` không hợp lệ hoặc lệch `jaw`, `seed_lps` trên biên nửa voxel (trong sai số làm tròn `uncertainty` của phép nghịch đảo affine), seed nền/đối hàm, chạm biên FOV, hoặc `runner_fn` trả sai `LabelMap`/affine/mất seed/lấn ra ngoài `source`.
  - Mảng `mask` đầu vào cho `runner_fn` và các mảng kết quả (`mask.data`, `vertices_lps`, `faces`) đều được khóa `write=False`.
  - Mọi đầu ra gắn `status="ESTIMATED"`, `review_status="draft_ai"`, `requires_doctor_confirmation=True`, và cảnh báo tiếng Việt rõ ràng trong `tooth_measurements()`.
  - `ToothSegStep` cô lập thực thi nền trên `ThreadPoolExecutor(max_workers=1)`, sao chép bản chụp `labels`/`instances`/`instance_fdi`/`affine_lps_mm`/`seed_lps`/`occlusal_direction_lps` trong `submit()`, giữ `Event` hủy riêng cho từng tác vụ, xóa `_result` ngay khi `cancel()`/`set_context()`/`submit()` mới, và kiểm tra `check_cancelled(stop.is_set)` dưới `_lock` trước khi công bố kết quả — chặn triệt để race condition `A -> B -> A` và `close()` giữa chừng. Không chạm MRML hay `ReviewGraph`.

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2 (2 ghi chú kỹ thuật đúng thiết kế):**
  1. **Giới hạn ước lượng cổ răng & một điểm chọn trên nhãn dính:** Mốc `neck_lps` dùng chuyển tiếp tiếp xúc xương (`bone_contact_transition`, kiểm tra suy giảm tiếp xúc từ phía chân răng sang thân răng trên vỏ 6-lân cận) hoặc điểm thắt biểu đồ diện tích trục (`axial_profile_waist`), trả `None` nếu không có bằng chứng chuyển tiếp (đều được đánh dấu `ESTIMATED` / `draft_ai`, không thay thế đo CEJ). Trên mask ngữ nghĩa không tách sẵn răng, một click duy nhất giữ toàn bộ thành phần 6-liên thông (cần thêm điểm chọn răng lân cận hoặc `runner_fn` để tách).
  2. **Khác biệt giữa `marching_tets` và `vtkFlyingEdges3D` trên khe hở 26-liên thông 1 voxel:** Trong `fill_holes(..., background_connectivity=26)`, một chuỗi rỗng nối ra ngoài chỉ qua đỉnh chéo 26-liên thông được giữ lại (không lấp như khoang kín). Trên trường hợp biên này, `marching_tets` (phân hoạch tứ diện Kuhn) nối thông thành kênh mở với `Euler=2`, trong khi `vtkFlyingEdges3D` tách thành các khoang nội bộ rời và bị `_surface` từ chối fail-closed (`ToothIsolationError: Invalid tooth mesh: components=4, Euler=8`). Cả hai backend đều bảo toàn bất biến: chỉ chấp nhận mesh kín đa tạp 1 mảnh, `Euler=2`, 0 tự giao.

## 3. Probe phản ví dụ & oracle giải tích độc lập

Chạy kịch bản probe độc lập (ngoài workspace, cả `.venv` và `PythonSlicer` đều vượt qua `ALL INDEPENDENT PROBES PASSED`):
- **Phân tách khoảng cách 3D & parity `d²` nguyên + `nearest_seed_labels_2d`:** Kiểm tra trên 30 phép thử (lưới đẳng hướng `(3,3,3)`, bán đẳng hướng `(3,3,5)`, dị hướng `(2,5,7)`) kèm xoay `SO(3)` ngẫu nhiên, tịnh tiến và hoán vị thứ tự click cạnh tranh — kết quả `_partition` khớp chính xác 100% với oracle khoảng cách bình phương nguyên và quy ước hòa `(i nhỏ hơn, j lớn hơn, k nhỏ hơn)`. Kiểm tra thêm thành phần chữ U không lồi nơi Voronoi của điểm cạnh tranh cắt rời bán đảo của `seed0` (giữ đúng mảnh 6-liên thông chứa `seed0`), và kiểm tra seed ở thành phần rời không tham gia cạnh tranh.
- **Bảo toàn khoang kín & mặt ngoài `Euler=2`:** Xác nhận nhiều khoang kín rời nhau được giữ nguyên trong `mask.data`, trừ khỏi `volume_mm3`, tính đúng `enclosed_void_mm3`, giữ vỏ ngoài `n_components=1`, `euler_characteristic=2`, `self_intersections=0`. Xác nhận hốc lõm mở ra biên hộp bao ROI (`k=2`) không bị `fill_holes` lấp nhầm thành khoang kín (`enclosed_void_mm3=0.0`).
- **Bất biến `SO(3)` (`<= 1e-10 mm`) & oracle `bone_contact_transition`:** Kiểm trên cả hai hàm (`jaw="lower"`, `target_fdi=46` và `jaw="upper"`, `target_fdi=24`) với spacing dị hướng `(0.3, 0.45, 0.9)` qua 6 phép xoay/tịnh tiến `SO(3)` ngẫu nhiên mỗi hàm: `mask.data` và `faces` trùng khít từng phần tử, `vertices_lps` / `apex_lps` / `crown_tip_lps` / `neck_lps` sai lệch `<= 1e-10 mm`, `axis_lps <= 1e-12`, `volume_mm3` và `mesh_volume_mm3 <= 1e-10`. Xác nhận xương đặt ngược phía thân răng (`drop < 0`) hoặc xương sai hàm (`bone_id=1` ở hàm dưới) không tạo `bone_contact_transition` giả.
- **Race condition bất đồng bộ `ToothSegStep` (`A -> B -> A`):** Kiểm chứng kịch bản `submit(A, slow)` -> `submit(B)` -> `submit(A)` liên tiếp: tác vụ `A` đầu tiên bị hủy (`SegmentationCancelled`), tác vụ `B` bị hủy/không chạy `runner_fn`, chỉ kết quả `A` cuối cùng được công bố. Nộp input lỗi sau một kết quả hợp lệ xóa sạch `step.result` và `step.measurements()` về `None`; `close()` khi worker đang chạy hủy sạch và ngăn công bố kết quả muộn.

## 4. Lệnh thực thi bắt buộc & kết quả nguyên văn

1. **Pytest nhóm mục tiêu (`-n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):**
   ```
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/test_v2_22_tooth_isolate.py tests/test_v2_05_labels_state_cancel.py tests/test_v2_11_cad_algorithms.py tests/test_seg_post*.py tests/test_fdi*.py
   ```
   Kết quả: **`223 passed in 14.22s`** (exit 0).

2. **`PythonSlicer` 3.9.10 benchmark dữ liệu thật (`--real`):**
   ```
   LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer scripts/bench_v2_22_tooth_isolate.py --real
   ```
   Import: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V222/ivn/__init__.py` (exit 0, wall 30s):
   - `real_lower`: `suggested_gap_fdi=47`, `gap_mm=5.555954598329482`, `target_fdi=46`, `status="ESTIMATED"`, `volume_mm3=465.8800000000027`, `mesh_volume_mm3=465.44266666666937`, `enclosed_void_mm3=0.2560000000000015`, `axis_lps=[0.001332437579513612, -0.17025933291429438, 0.9853983885544345]`, `axial_extent_mm=22.52926175022144`, `neck_method="bone_contact_transition"`, `apex_to_neck_mm=13.557431849690774`, `mesh="flying_edges"`, `faces=27532`, `components=1`, `euler=2`, `intersections=0`, `stencil_match=true`, `seconds=1.696896125000002`, `background_blocked=true`, `wrong_jaw_blocked=true`, `pose_match=true`, `late_runner_blocked=true`.
   - `real_upper`: `suggested_gap_fdi=25`, `gap_mm=6.729715496077789`, `target_fdi=24`, `status="ESTIMATED"`, `volume_mm3=482.2151250000007`, `mesh_volume_mm3=480.3661406250005`, `enclosed_void_mm3=0.0`, `axis_lps=[0.06026832096960719, 0.03233702587002507, -0.9976582812994566]`, `axial_extent_mm=19.037352780098825`, `neck_method="bone_contact_transition"`, `apex_to_neck_mm=9.518676390049412`, `mesh="flying_edges"`, `faces=9380`, `components=1`, `euler=2`, `intersections=0`, `stencil_match=true`, `seconds=0.5857181669999996`, `background_blocked=true`, `wrong_jaw_blocked=true`, `pose_match=true`, `late_runner_blocked=true`.

3. **Kiểm tra khả chuyển (portability) & WP gate:**
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` -> `OK: 0 portability violations found.`
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py ivn/tooth_isolate.py slicer/ImplantVN/ImplantVNLib/logic/tooth_seg_step.py scripts/bench_v2_22_tooth_isolate.py tests/test_v2_22_tooth_isolate.py` -> `OK: 0 portability violations found.`
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-22 --base main` -> `OK: WP V2-22 passed anti-shortcut & anti-overfit gate.`

4. **Probe độc lập ngoài workspace:**
   - `.venv`: `ALL INDEPENDENT PROBES PASSED` (exit 0, 2.47s)
   - `PythonSlicer`: `ALL INDEPENDENT PROBES PASSED` (exit 0, 2.62s)
