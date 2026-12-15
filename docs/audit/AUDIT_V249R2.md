# AUDIT-V249R2 — Tái kiểm chéo độc lập vòng 2 V2-49 (diff `3875e23..55d4870`)

VERDICT: PASS

**P0 = 0 · P1 = 0 · P2 = 0.** Cả hai mục P2-A và P2-B của [AUDIT_V249R.md](AUDIT_V249R.md) đều đã đóng. Các phép thử đối kháng không tìm ra phản ví dụ mới trong miền đã công bố. Còn ba ghi chú (N-1..N-3), không chặn merge.

Ngày 16/12/2026, Antigravity (Claude Opus 5.5 High) kiểm khác hãng bản vá của Gemini 4 Carbon High (`55d4870b65b5a13e4e5298b4e23181a809f91a02`), chạy trên `team/AUDIT-V249R2`. Đối chứng trước vá là `3875e23` (mã cũ lấy bằng `git archive` ra thư mục scratch ngoài repo), nền `112f7aa`. Đơn vị mm, tọa độ CBCT_LPS. Mã thử và log nằm ngoài repo.

## 1. Phạm vi và khả năng ghép

- `git diff --stat 3875e23..55d4870` có đúng 4 tệp, +148/−41: `ivn/crown_bottom.py` (40), `ivn/margin_line.py` (30), `tests/test_v2_49_geodesic_and_se3_invariance.py` (+99), `outputs/agent_mailbox/to_claude/V2-49_DONE.md` (20). `git diff --check` sạch.
- `git diff --name-only` cho cả `3875e23..55d4870` và `112f7aa..HEAD` trên `config/`, `tests/contracts/`, `ivn/geom/`, `ivn/frames.py`, `ivn/crown.py`, `ivn/crown_eval.py` đều trả **0 tệp**. Không đụng G1–G3.
- `git merge-tree --write-tree main HEAD` với `main = 1b2c33a9f3a3bf192788ef840adbf760912178da` trả mã 0, cây `5080baf1e944ca7bf81aaf81850dcb65982c0ce0`. Bước này chỉ kiểm khả năng ghép cây. Các phép thử chạy trên `55d4870`.
- Bản vá test chỉ thêm 2 test mới (`test_audit_v249r_p2_a_*`, `test_audit_v249r_p2_b_*`) và đổi spy `tracked_expand` sang `*args, **kwargs` cho khớp chữ ký mới. Không có assert cũ nào bị nới.

## 2. P2-A — `ivn/margin_line.py:1460–1471, 1491–1502` — ĐÃ ĐÓNG

Bản vá đổi `tol = 4096·u·r` thành `tol = u·(16384 + 64·r + 16·|centroid|)`, với u = 2⁻⁵³. Hằng 16384·u = 1.82e-12 mm là sàn cho sai số khứ hồi khi ‖t‖ ≤ 1000. Mẫu chọn vẫn là "nhỏ nhất đầu tiên" (CAD 1800cab60).

**2a. Chạy lại đúng script của AUDIT_V249R** (32 đỉnh, `default_rng(249)` khởi tạo lại cho từng hàng, `T[:3,3] = 999·Q[:,2]`, qua API `waxup_opposites`, 3000 khứ hồi). Đếm cả lượt đi (`axis = Q[:,2]`) và lượt khứ hồi (`axis = +Z`):

| R, z tâm | .venv Py 3.14.6 / NumPy 2.5.5: đi / khứ hồi sai | max(H₀−min H) khứ hồi / tol | PythonSlicer 3.9.10 / NumPy 1.26.4: đi / khứ hồi sai | max(H₀−min H) / tol |
|---|---|---|---|---|
| 1.01, 0 | 0 / 0 | 4.547473508864641e-13 / 1.8261658851770342e-12 (0.249) | 0 / 0 | 4.547473508864641e-13 (0.249) |
| 1.01, 100 | 0 / 0 | 6.821210263296962e-13 / 2.0038015691170585e-12 (0.340) | 0 / 0 | 9.094947017729282e-13 (0.454) |
| 1.01, 250 | 0 / 0 | 6.821210263296962e-13 / 2.2702550950270964e-12 (0.300) | 0 / 0 | 9.094947017729282e-13 (0.401) |
| 0.25, 0 | 0 / 0 | 4.547473508864641e-13 / 1.820765760385257e-12 (0.250) | 0 / 0 | 4.547473508864641e-13 (0.250) |
| 0.25, 250 | 0 / 0 | 7.958078640513122e-13 / 2.2648549702353197e-12 (0.351) | 0 / 0 | 9.094947017729282e-13 (0.402) |
| 3, 250 | 0 / 0 | 7.958078640513122e-13 / 2.2843948954687225e-12 (0.348) | 0 / 0 | 9.094947017729282e-13 (0.398) |

Trước vá (`23cccf2`) các hàng (1.01, 100) và (1.01, 250) sai 34/29 và 72/80. Sau vá cả 6 hàng đều 0/3000 ở cả hai runtime. Sai số khứ hồi lớn nhất đo được chiếm ≤ 0.454·tol.

**2b. Đối chứng nhiễu thật 1e-11 mm** (hạ `z[1]`, kỳ vọng ID 1, 3000 khứ hồi `t = 999·Q[:,2]`):

- R=3, z=250, n ∈ {3, 4, 5, 7, 8, 16, 31, 32}: tĩnh = 1, lượt đi trượt 0/3000, khứ hồi trượt 0/3000, ở cả .venv và PythonSlicer.
- R=22, z=0, n=8: tĩnh `t=0` cho 1, tol = 1.9753088054130805e-12. Với 3000 khứ hồi trục, đi 0/3000 và khứ hồi 0/3000 trượt. Trước vá vòng này trả 0, tol = 1.000444171950221e-11.

**2c. Thử thêm ở góc miền** (`_opposite_pairs` nội bộ, cùng hàm API gọi sau kiểm hợp lệ). R ∈ {0.16, 1.01, 3, 7.2}, n ∈ {3, 5, 8, 31, 32}, tâm |c| = 300 dọc trục hoặc hướng ngẫu nhiên, ‖t‖ = 1000 dọc trục hoặc ngẫu nhiên. Có 80 cấu hình × 400 lượt, `default_rng(2492)`:

- Hòa trượt / tách trượt (đi, khứ hồi) = `[0, 0, 0, 0]` ở cả hai runtime.
- Độ trải hòa lớn nhất / tol: lượt đi 0.14435 (.venv) và 0.12286 (Slicer), khứ hồi 0.43372 (.venv) và 0.47309 (Slicer).
- Khoảng dư tách nhỏ nhất (min H khác − H₁ − tol) là `6.234124327875216e-13` (PythonSlicer, R=7.2, n=5, tâm dọc trục, t dọc trục). Xem N-1.

**2d. Docstring khớp preset.** `config/presets/prosthetic_bsr_observed.json:36–37` ghi `min_perimeter_mm = 1.0`, `max_perimeter_mm = 45.0`. Docstring ghi đúng 1.0..45.0 và R = 0.16..7.2, tức 1/(2π) = 0.159 và 45/(2π) = 7.162. Câu "≥ 6.0" sai của vòng trước đã bị xóa. Docstring cũng nói rõ chênh lệch nằm trong `[0, tol]` được coi là hòa, đúng như vòng trước yêu cầu. Xem N-2 về hai cận |centroid| và ‖t‖.

## 3. P2-B — `ivn/crown_bottom.py` — ĐÃ ĐÓNG

Bản vá thêm tham số `already_queued` cho `_expand_he_transitions` (`:449, 459, 463`). Tham số này cộng dồn `queued_next` theo nhánh, cho cả dải (`:548, 596, 660, 663`) và nón (`:850, 895, 908, 912`). Kiểm ngân sách nón ban đầu được dời lên trước `S0` (`:693`). Thêm `tri_all_seed_edges` để bỏ nửa cạnh và góc nằm trong tam giác có cả 3 cạnh là cạnh nguồn (`:688–689, 942–950`).

Dùng lưới 301×301 như AUDIT_V249R (h = 0.03125, 180.000 mặt, xếp toàn bộ `(a,a+1,a+n+1)` rồi `(a,a+n+1,a+n)`), `dijkstra_ks`, cutoff 1.5. Spy trên `_check_window_budget` đọc biến cục bộ của bên gọi.

**3a. 22.500 nguồn điểm** (`arange(n*n).reshape(n,n)[1::2,1::2]`). Có 4 lần gọi kiểm, theo thứ tự:

```text
{'n': 135000, 'fn': '_propagate_intrinsic_cones', 'line': 693}
{'n': 134400, 'fn': '_expand_he_transitions', 'line': 459, 'already_queued': 0}
{'n': 133802, 'fn': '_expand_he_transitions', 'line': 459, 'lists_rows': 0, 'cur_he': 134400, 'outer': '_propagate_intrinsic_cones', 'already_queued': 0}
{'n': 267604, 'fn': '_expand_he_transitions', 'line': 459, 'lists_rows': 133802, 'cur_he': 134400, 'outer': '_propagate_intrinsic_cones', 'already_queued': 133802}
22500 seeds error: số cửa sổ trắc địa (267604) vượt ngân sách an toàn (250000) 0.601s
```

Lỗi được ném ở `:459`, trong lần gọi `_expand_he_transitions` của **nhánh 2**. Thời điểm này là trước `tr_idx` / `repeat` và trước mọi `append` của nhánh 2. Các danh sách `next_*` lúc đó chỉ giữ 133.802 hàng của nhánh 1. Max hàng trong danh sách ở mọi lần kiểm là **133802 ≤ 250000**. Mảng 267.604 hàng của vòng trước không còn được tạo. Con số 267604 trong thông báo lỗi là tổng dự kiến, không phải số hàng đã cấp phát. RSS đỉnh tiến trình là 456933376 byte, so với 502808576 byte ở vòng trước (vòng trước đo trên 4 hàng).

**3b. Scalar đặc `selection_scalars = i − 150`.** Nửa cạnh khởi tạo dải là `[300]`, trước vá là 270.300 và bị từ chối ngay. Tập hữu hạn khớp đáp án `max(0, (i−150)·h)` cắt 1.5. Có 59.899 đỉnh hữu hạn, `max|w−exact| = 4.440892098500626e-16`, 0.581 s. Lần kiểm cửa sổ lớn nhất là 900.

**3c. Thử phá bộ lọc `tri_all_seed_edges`.** Hướng lọc đúng. Dải từ nửa cạnh h quét vào tam giác `he_t[h]` (`he_min` chỉ vào trong, `:481`). Bỏ nửa cạnh nằm trong tam giác toàn nguồn chỉ bỏ các dải quét vào miền đã bằng 0. Nửa cạnh đôi phía ngoài vẫn được giữ. Mọi đường thẳng từ ngoài vào miền nguồn đều cắt một cạnh nguồn biên trước, nên các dải và nón bị bỏ luôn bị lấn át. Kiểm thực nghiệm trên lưới phẳng lồi 61×61, h=0.1 (7.200 mặt). Oracle là khoảng cách Euclid tới hợp các đỉnh nguồn và cạnh nguồn. "old" là `3875e23`.

| Mẫu nguồn (cutoff 2.5 / 10) | Nửa cạnh dải | Sai phân loại | max\|new−oracle\| | max\|new−old\|, tập hữu hạn |
|---|---:|---:|---:|---|
| Đĩa rỗng r=1 (âm ngoài, dương trong lỗ) | 70 | 0 / 0 | 1.887e-15 | 0.000e+00, bằng |
| Vành 1..1.6 | 176 | 0 / 0 | 6.661e-15 | 0, bằng |
| Toàn âm (3721 nguồn) | 0 | 0 / 0 | 0 | 0, bằng |
| Toàn dương | — | — | `CrownBottomError đỉnh nguồn rỗng hoặc ngoài phạm vi` | — |
| 2 khối + 1 đỉnh lẻ + 1 cạnh lẻ + sọc ngang + sọc chéo | 132 | 0 / 0 | 4.663e-15 | 0, bằng |
| Ngẫu nhiên 30% / 5% | 1438 / 47 | 0 / 0 | 3.331e-16 / 3.886e-16 | 0, bằng |
| 4 tam giác đặc cô lập | 12 | 7 / 0 | 8.882e-15 (c=10) | 0, bằng |
| Chữ L chạm biên lưới | 115 | 0 / 0 | 1.066e-14 | 0, bằng |
| Bàn cờ 2×2 | 2700 | 0 / 0 | 6.384e-16 | 0, bằng |
| Scalar = 0 đúng trên vòng | 156 | 0 / 0 | 7.994e-15 | 0, bằng |
| ID vòng 3 đỉnh = 1 mặt (xuôi / ngược) | — | 2 | — | 0, bằng |
| Khối 7×7 truyền ID xáo trộn (không vòng) | — | 19 | — | 0 |

- Các sai phân loại ở cutoff 2.5 đều nằm đúng trên ngưỡng. Oracle thô tại các đỉnh đó là `[2.5, 2.500000000000001]`, `max|oracle−2.5| ≤ 8.881784197001252e-16`, còn `w` là `2.4999999999999982..2.5` hoặc inf. Đây là hòa làm tròn đúng tại cutoff. Bản mới cho kết quả trùng bit với `3875e23`, nên đây không phải hồi quy.
- Mặt không phẳng (gấp 90° tại y=3, và mặt gợn `0.3·sin(1.3x)·cos(0.9y)`) với 4 mẫu nguồn: `fin_eq=True`, `max|new−old| = 0.000e+00`. Vi phạm cạnh lớn nhất là 6.384e-16.

**3d. Hai ca BlueSky** (PythonSlicer 3.9.10, IOS `auto_mesh_index`, bỏ mặt diện tích 0, cutoff 1.5, so với `3875e23`):

| Ca, nguồn | Hữu hạn mới/cũ | max\|new−old\| | Vi phạm cạnh lớn nhất | Giây mới / cũ |
|---|---|---:|---:|---|
| real_lower (466785 mặt, bỏ 4 mặt diện tích 0), vòng 3 ID mặt giữa | 596 / 596 | 0.000e+00 | 0.000e+00 | 3.081 / 2.746 |
| real_lower, scalar đĩa r=1.0 (248 nguồn) | 1381 / 1381 | 0.000e+00 | 1.110e-16 | 2.629 / 2.554 |
| real_lower, scalar vành 0.6..1.2 có lỗ (275 nguồn) | 1612 / 1612 | 0.000e+00 | 2.776e-17 | 2.774 / 3.067 |
| real_upper (347801 mặt), vòng 3 ID mặt giữa | 407 / 407 | 0.000e+00 | 0.000e+00 | 2.163 / 1.830 |
| real_upper, scalar đĩa r=1.0 (194 nguồn) | 954 / 954 | 0.000e+00 | 1.110e-16 | 1.790 / 1.837 |
| real_upper, scalar vành có lỗ (196 nguồn) | 1104 / 1104 | 0.000e+00 | 2.776e-17 | 1.773 / 1.767 |

Số đỉnh hữu hạn 596 / 407 khớp AUDIT_V249R.

## 4. Ghi chú, không chặn

- **N-1, khoảng dư tách với n lẻ.** Khi n lẻ, cặp đối diện là trung điểm hai mẫu. Hạ `z[1]` đi δ thì H₁ giảm δ nhưng hai cặp lân cận cũng giảm δ/2, nên khoảng tách thực chỉ là δ/2 = 5e-12. Tol tại tâm sau tư thế M là u·(16384 + 64R + 16M). Khoảng tách δ/2 bị nuốt khi M ≳ (5e-12/u − 16384 − 64R)/16 ≈ 1779 mm, nằm ngoài miền |c| + ‖t‖ ≤ 1300. Trong miền, khoảng dư nhỏ nhất đo được là 6.23e-13. Docstring đã phát biểu đúng "tách chênh lệch > tol".
- **N-2.** Docstring ghi "matching `prosthetic_bsr_observed.json`". Preset chỉ chứa dải chu vi 1..45. Hai cận |centroid| ≤ 300 mm và ‖t‖ ≤ 1000 mm là giả định của V2-49, không có trong preset. Nên ghi rõ đây là giả định khi chạm lại tệp này.
- **N-3.** Ngân sách chỉ đếm thế hệ kế (`queued_next`). Thế hệ hiện tại (`cur_he`, 134.400 hàng ở 3a) vẫn sống song song. Số hàng sống đồng thời bị chặn trên khoảng 2 × 250000 cộng phần tạm. Yêu cầu "chặn trước khi cấp phát nhánh 2" đã đạt. Đây chỉ là lưu ý về ngữ nghĩa tên `_MAX_ACTIVE_WINDOWS`.

## 5. Môi trường, test và cổng

`.venv` Python 3.14.6 và PythonSlicer 3.9.10 (NumPy 1.26.4, VTK 9.2.20230607) đều in `ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V249R2/ivn/__init__.py`. Mọi lượt pytest, PythonSlicer và probe đều chạy qua `python3 /Users/dinhphuhuy/Desktop/implant/orchestrator-poc/ivn_team/resource_guard.py --kind python --wait -- env PYTHONPATH=<worktree> LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, kèm bảy biến luồng = 1 và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Không chạy Slicer GUI, không chạy toàn bộ 6150 test.

- `.venv pytest -q -n 1 -rs` trên 7 tệp đích (`test_v2_49_geodesic_and_se3_invariance.py`, `test_audit_v207.py`, `test_v2_07_margin_crown_bottom.py`, `test_crown_bottom.py`, `test_margin_line.py`, `test_v2_02_crown_post_collision.py`, `slicer/ImplantVN/tests/test_prosthetic_step.py`) trả **`224 passed, 3 skipped in 242.31s (0:04:02)`**. 3 test bỏ qua do .venv thiếu `vtk` / `vtkmodules`.
- PythonSlicer, pytest 8.4.2 lấy từ `/private/tmp/ivn-v201-testdeps`: 3 test VTK bị bỏ qua ở trên cùng toàn bộ `test_v2_49_geodesic_and_se3_invariance.py` trả **`44 passed in 116.72s`**.
- `PythonSlicer scripts/slicer_prosthetic_print_check.py`: `real_lower F=125126 Euler=2 components=1 hits=0 … PASS` · `real_upper F=133640 Euler=2 components=1 hits=0 … PASS`. Dòng khởi động `No module named 'logic'` như vòng trước, thoát 0.
- `check_portability.py` trả `OK: 0 portability violations found.` · `check_windows_readiness.py ivn slicer scripts` trả `Windows readiness: 255 files, 0 findings (advisory)` · `check_wp_gate.py --repo "$PWD" --wp V2-49 --base 112f7aa` trả `OK: WP V2-49 passed anti-shortcut & anti-overfit gate.`

## 6. Ranh giới kiểm chứng

- **Đã kiểm:** diff `3875e23..55d4870` từng dòng. Merge-tree với `main 1b2c33a`. Tái hiện đúng hai phản ví dụ P2-A/P2-B, chạy được trên cả hai runtime với P2-A. Thử đối kháng thêm ở góc miền SE(3), 10 mẫu scalar trên lưới phẳng có oracle giải tích, 2 mặt không phẳng, nguồn ID vòng 3 đỉnh và khối ID xáo trộn. So khớp trực tiếp trên IOS `real_lower` / `real_upper`. 7 tệp test đích, 3 test VTK trong PythonSlicer, script in và 3 cổng.
- **Chưa kiểm:** chưa chạy lại `run_prosthetic_pipeline` K21+K23 trên ROI ca thật. Số `k21_V` / `k23_F` / `gap_err` trong `V2-49_DONE.md` chưa được tái hiện ở vòng này. Thay vào đó đã so trực tiếp `geodesic_from_margin` mới và cũ trên IOS thật, kết quả trùng bit. Chưa chạy toàn repo, Qt/MRML GUI, máy trạm Windows. Chưa đo trên binary BSR. Không đọc lại nguồn BSR/OSS vì vòng AUDIT_V249R đã đối chiếu, và diff này không đổi thuật toán gốc.
- **Mức kiểm chứng:** synthetic có đáp án giải tích, cộng chạy trên 2 ca mẫu `real_lower` / `real_upper` trong PythonSlicer thật (backend, `ESTIMATED`). Chưa nghiệm thu lâm sàng. Chỉ dùng nghiên cứu nội bộ.
