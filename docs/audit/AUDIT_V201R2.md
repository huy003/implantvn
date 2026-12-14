# AUDIT-V201R2: tái thanh tra độc lập `team/V2-01` tại `1199cac`

Ngày 14/12/2026. Người kiểm: Antigravity (Gemini), độc lập với thợ viết (`codex5`). KHÔNG sửa `ivn/`, `slicer/`, `config/`.
`import ivn` trỏ đúng worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V201R2/ivn/__init__.py` trên cả `.venv` và `PythonSlicer`.

## VERDICT: PASS

Lỗi còn lại **F3R** từ `AUDIT-V201R` (`e9aeff9`) đã được sửa triệt để ở `1199cac`, đạt kiểm tra đối kháng ở khoảng dời xa tới 5000 mm, nhiễu tọa độ 1e-12..1e-9 mm, làm tròn `float32`, thành biên xoắn và giữ nguyên `F1/F2/F4` cùng `G1–G3`.

## 1. Kiểm diff `e9aeff9..1199cac` và `team/AUDIT-V201R..HEAD`
- `git diff team/AUDIT-V201R..HEAD -- tests/test_audit_v201r.py`: chỉ gỡ 2 decorator `@pytest.mark.xfail` cho 3 ca `F3R` (`test_f3r_translated_collinear_rim[100.0]`, `[500.0]`, `test_f3r_rim_off_by_1e12`), giữ nguyên 100% assertion.
- `ivn/ios_close.py`:
  - `_fill_small_loops`: bỏ phép thử lồi cục bộ `turns >= -tol`, dùng tiêu chuẩn quạt trọng tâm chiếu `np.all(fan_normals @ normal > 0)` (kèm `length > 0` và `_polygon_crossings(xy) == 0`), phần còn lại chuyển cắt tai `triangulate_polygon(xy)`. Không còn lệ thuộc sai số tịnh tiến trên cạnh chia nhỏ.
  - `close_open_scan`: mở rộng `ids` kiểm tự cắt cục bộ thành `np.flatnonzero(patch_vertices[f].any(axis=1))` (gồm cả mặt gốc sát biên), chặn các cặp thành cắt nhau do làm tròn `float32` hoặc thành xoắn mà mặt nắp riêng lẻ không chạm.
- `tests/test_v2_01_mesh_distance_topology.py`: bổ sung `test_float32_crossing_walls_at_simple_rims_are_rejected`.

## 2. Tấn công độc lập lại F3R (`.venv` & `PythonSlicer`, NumPy)
Mọi ca đóng được đều kiểm kín đa tạp (`mesh_topology_report`), thể tích đúng dấu và `self_intersections(..., check_patch=True) == 0`.

| Probe | Tham số / kịch bản | `.venv` | `PythonSlicer` | Ghi chú |
|---|---|---:|---:|---|
| Dời xa gốc 100..5000 mm | `RIM` (1×0,5 chia 10 & chia 4), `RECT` (4×2 chia 6) × 5 mức dời | 900/900 PASS | 900/900 PASS | 60 tư thế/mức |
| Lệch 1e-12..1e-10 mm | `4×2` chia 6, dời 0 / 500 / 5000 mm | 540/540 PASS | 540/540 PASS | 0 từ chối |
| Lệch 1e-9 mm | `4×2` chia 6, dời 0 / 500 / 5000 mm | 161/180 ok, 19 chặn | 161/180 ok, 19 chặn | 19/19 ca chặn đều có tự cắt mặt thành đầu vào (`ref_clean=0`) |
| `float32` chia 10 | `RIM` dời 0 / 10 / 50 / 100 / 500 / 1000 / 5000 mm | 0 lưới tự cắt lọt | 0 lưới tự cắt lọt | Tại gốc nhận 21/60 (chặn 39), dời 10 mm 59/60, 50..5000 mm 300/300 |
| Ngũ giác xoắn & sao vênh | Thành xoắn (`float32`/`float64`); sao vênh trục Z ±0,3 mm | Chặn 2/2; sao 40/40 | Chặn 2/2; sao 40/40 | 0 tự cắt lọt |
| `F1/F2/F4` & `L/U` dời 500 mm | `u_narrow`, `l_thin` (NumPy + DP); `F1` dời 1e5 mm | 40/40; max err 8,88e-16 | 40/40; max err 8,88e-16 | Không hồi quy |

## 3. Bộ test xác nhận và ca thật (`-n 1`, `PythonSlicer` UTF-8)
- `.venv`: `pytest -q -n 1` 10 file (`test_v2_01_mesh_distance_topology.py`, `test_mesh_offset.py`, `test_mesh_offset_iso.py`, `test_ios_close.py`, `test_mesh_ops.py`, `test_mesh_qc_extra.py`, `test_mesh_io.py`, `test_audit_v201.py`, `test_audit_v201r.py`, `test_audit_a1121_22.py`) → **204 passed, 5 skipped in 58.03s** (`0 xfailed`).
- `PythonSlicer` UTF-8 (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`), `scripts/bench_a11_21_guide_speed.py --spacing 0.23` (`ESTIMATED / RESEARCH ONLY`):

| Ca | Đường chạy | Tam giác | Kín / 1 mảnh / tự cắt | Dày tối thiểu | Giây |
|---|---|---:|---|---:|---:|
| `real_lower` | Mặc định (VTK) | 38.496 | kín, 1 thành phần, 0 | 2,6383 mm | 30,0 s |
| `real_lower` | Ép NumPy (`ios_close` & `mesh_selfint`) | 38.496 | kín, 1 thành phần, 0 | 2,6383 mm | 29,0 s |
| `real_upper` | Mặc định (VTK) | 49.036 | kín, 1 thành phần, 0 | 2,6221 mm | 24,4 s |
| `real_upper` | Ép NumPy (`ios_close` & `mesh_selfint`) | 49.036 | kín, 1 thành phần, 0 | 2,6221 mm | 24,1 s |

- `scripts/check_portability.py`: `OK: 0 portability violations found.`
- `scripts/check_wp_gate.py --wp AUDIT-V201R2 --base team/V2-01`: `OK`.
- Phạm vi chưa chạy trong lượt tái thanh tra này: full suite (theo chỉ dẫn tránh tải CPU), Windows, UI tay Slicer, kiểm nghiệm lâm sàng.
