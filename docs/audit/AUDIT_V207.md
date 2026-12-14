# AUDIT-V207 — thanh tra độc lập V2-07 (`7cc3d1f`, gốc `85ac4be`)

**VERDICT: FAIL** — chưa merge `team/V2-07` lên `main`. P0: 0. P1: 2 (`R-12-02`). P2: 1 (`R-17-07`).
Ngày 14/12/2026, Antigravity (Gemini — khác hãng với `codex3`), macOS. Không sửa code sản phẩm (`ivn/`, `slicer/`, `config/`, `BSR_OSS_EXHAUSTION_TRACKER.json`).
`import ivn` xác nhận trỏ đúng worktree `AUDIT-V207`:
- `.venv`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V207/ivn/__init__.py`
- `PythonSlicer` (3.9.10, VTK 9.2.20230607): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V207/ivn/__init__.py`

## 1. P1 (chặn merge) — `R-12-02` (`ivn/crown_bottom.py`)
1. **P1-1: `_selection_distance2` trong `geodesic_from_margin` chặn nhầm cập nhật KS hợp lệ trên cạnh margin dài / mẫu không đều (`ivn/crown_bottom.py:312, 385-390`).**
   - Khi truyền `seed_vertex_ids` tạo vòng kín, `geodesic_from_margin(..., method="dijkstra_ks")` tính `local_distance = np.sqrt(_selection_distance2(v, v[ordered]))`, tức chỉ lấy khoảng cách tới **2 đoạn kề đỉnh mẫu gần nhất** (`CAD!1800badc0`, vốn dùng cho trọng số chọn vòng, không phải cận dưới khoảng cách tới toàn bộ đường biên).
   - Trên vòng kín hợp lệ có cạnh margin `(0, 1)` dài 0,8 mm (hoặc 4,0 mm) với đỉnh `5` cách cạnh `(0, 1)` chỉ 0,04 mm (0,20 mm), nhưng một đỉnh margin khác `3` ở đối diện cách `5` khoảng 0,26 mm (1,50 mm) — gần hơn hai đầu mút `0, 1` (0,402 mm / 2,01 mm): `cKDTree` chọn `near = 3`, khiến `local_distance[5] = 0,26` (1,50) mm và **loại bỏ cập nhật KS đúng** (`0,04 < 0,26` / `0,20 < 1,50`).
   - Kết quả đo thực: `geodesic_from_margin` trả `0,26 mm` thay vì `0,04 mm` (sai 6,5×) và `1,50 mm` thay vì `0,20 mm` (sai 7,5×). Trên lăng trụ kín qua mọi cổng `_input_gates` (mọi cạnh ≤ 0,8 mm ≤ L = 1,0 mm), `build_crown_bottom` **từ chối sai** (`CrownBottomError: sai số trắc địa ước lượng 0.22 mm ... > gap_tol_mm 0.02`) vì `_check_geodesic_independent` dùng `_euclid_to_margin` (mọi đoạn = 0,04 mm) trong khi `w_vertex[5]` bị kẹt ở 0,26 mm; với `gap_tol_mm` lớn hơn (như preset `0,05`), lỗi trắc địa lọt qua cổng và sinh khe sai.
   - Probe (`xfail strict`): `tests/test_audit_v207.py::test_r12_02_nonuniform_margin_edge_not_blocked_by_selection_distance2`.

2. **P1-2: Gấp 3D vẫn lọt đường tắt dây cung góc lõm qua `local_distance` (`ivn/crown_bottom.py:312, 385-390`).**
   - Vì `local_distance` là khoảng cách Euclid 3D, trên lưới gấp 3D nơi một đoạn khác của vòng margin nằm phía trên đỉnh `39` ở khoảng cách Euclid 3D `0,50 mm` (cách > 2,0 mm theo mặt), `local_distance[39] = 0,50 mm < 1/√2 ≈ 0,7071 mm`.
   - Phép kiểm `cand >= local_distance[c_i] - _KS_TOL` cho qua và KS vẫn nội suy dọc dây cung `30-40` (hai đầu đều là seed `d=0` nhưng không phải cạnh margin), trả `0,70710678 mm` thay vì đáp án giải tích `1,00000000 mm`.
   - Hướng sửa cho cả P1-1 và P1-2: thay vì lọc KS bằng khoảng cách Euclid 3D 2 đoạn `_selection_distance2`, ở tam giác có `da == 0` và `db == 0`, kiểm trực tiếp cặp `(a_i, b_i)` có phải là cạnh của vòng margin truyền vào hay không (và/hoặc dùng `_euclid_to_margin` trên mọi đoạn).
   - Probe (`xfail strict`): `tests/test_audit_v207.py::test_r12_02_concave_corner_chord_blocked_even_under_3d_fold`.

## 2. P2 (không chặn) — `R-17-07` (`ivn/margin_line.py`)
- **`waxup_opposites` / `_opposite_pairs` bỏ qua cận sai số làm tròn khi `np.count_nonzero(axis) == 1` (`ivn/margin_line.py:1430`).**
  - Với các điểm đồng phẳng lệch gốc (vd `[100, -200, 50]`), sau phép quay cứng khứ hồi `M⁻¹(M p)` về trục tọa độ `Z = [0, 0, 1]` (hoặc quay 90° sang trục X/Y), sai số làm tròn `~10⁻¹⁴` phá thế hòa vì nhánh `if np.count_nonzero(axis) > 1:` bị tắt, làm `low` nhảy từ `0` sang `3` (`n=7`) hoặc `7` (`n=11`).
  - Probe (`xfail strict`): `tests/test_audit_v207.py::test_r17_07_waxup_tie_preserved_on_coordinate_axis_after_rigid_roundtrip`.

## 3. Đã kiểm và xác nhận đạt
- **Không phá `V2-02`:** `git diff --stat main..HEAD -- ivn/crown.py ivn/crown_eval.py config/` rỗng (0 thay đổi); giữ nguyên P1-2, P1-3 trong `ivn/crown_bottom.py` và các cổng `V2-02`.
- **`R-12-01` (`ivn/margin_line.py`):** Hai lá sát `1e-7 mm` (cả tách rời lẫn nối gấp tại biên `i=8`) giữ đúng 24 đỉnh lá 0 (`max_z = 0,0`, Hausdorff `0/0 mm`, khớp `vtkSelectPolyData`); vòng lõm chữ U (`28` đỉnh), lặp mốc bị từ chối, greedy kẹt ở rãnh quay về đầu đoạn (`5 + √2 mm`), `_route_bsr` qua mốc thứ ba thử Gaussian giữ vòng kín hợp lệ.
- **`R-12-02` phần đạt:** Tam giác tù quay (`height ∈ {0.25, 1e-6, 1e-9}`) đạt tại `cutoff_mm` và trả `inf` dưới 1 ULP (`np.nextafter`); `selection_scalars <= 0` khớp `seed_vertex_ids` trên lưới xoay; NaN/Inf/bool/tam giác suy biến bị chặn bằng `CrownBottomError`.
- **`R-17-07` phần đạt:** `n` chẵn/lẻ (`5, 7, 8, 11, 12, 32`), trục đối song song `-Z`, quay chung với trục nghiêng giữ đúng cặp đầu `low = 0`.
- **`R-17-08`:** Hòa khoảng cách nhiều mặt giữ ID đỉnh cuối (`CAD!1800d3180`); ID âm dù khoảng cách hữu hạn bị chặn (`MarginLineError`); thay đổi topology/SHA-256 sau `vtkCleanPolyData` bị `crown_bottom_from_margin` chặn (`CrownBottomError`).
- **`R-17-10` & `R-25-02`:** `compare_gw_seeds` tái hiện đúng việc bỏ sót seed cuối ở `n = 9, 10, 10001` dưới ngân sách `floor(n/10)` trong khi K23 dùng hết mọi seed và chặn tập rỗng; `inside_cell_ids` xét đúng `-0.0`, `+0.0`, `nextafter(0, +inf)` qua ranh bit `31/32` và `63/64`; `intersection_loop` chặn riêng rỗng, hở, phân nhánh, nhiều thành phần, tự cắt 2D.

## 4. Đối chiếu 3 tầng BSR + OSS
- **BSR:** `R_G2_crown_bottom_L3.md` §2; `x/tech/functions.sqlite?immutable=1` xác nhận đủ 11 địa chỉ `BSP_CAD.dll_0A36E0CD3BAC` (`1800bc070`, `1800badc0`, `180167720`, `1800fc800`, `1800e1550`, `1800caf10`, `1800cab60`, `1800d3180`, `18009d850`, `18009fe10`, `18004c3e0`); `x/tools/output/inventory/unique_binaries.csv` khớp SHA-256 `0A36E0CD3BAC0CBF591FACEC64462AA901A8254A66710AB2977C2E8813149412`.
- **OSS (`DentCraft/crates/`):** `dentcraft-mesh/src/path.rs`, `dentcraft-mesh/src/region.rs`, `dentcraft-design/src/inner.rs`, `dentcraft-design/src/margin.rs`, `dentcraft-design/src/crown.rs`.

## 5. Ca thật (`PythonSlicer` UTF-8 trên `real_lower` & `real_upper` ROI răng)
`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, ROI trích từ mask răng DentalSegmentator (`mask__lower_teeth` / `mask__upper_teeth`), 12 mốc, `run_prosthetic_pipeline` khe `0,2 mm`:
- `real_lower`: `roi_faces=6528`, `g_r_match=True`, `h_gr=0.000000mm`, `h_gvtk=0.000000mm`, `k21_verts=422`, `perim=24.055mm`, `k23_faces=124162`, `comp=1`, `chi=2`, `max_gap_err=0.011985mm`, `status=ESTIMATED`, `101.39s`.
- `real_upper`: `roi_faces=6528`, `g_r_match=True`, `h_gr=0.000000mm`, `h_gvtk=0.000000mm`, `k21_verts=370`, `perim=21.503mm`, `k23_faces=91246`, `comp=1`, `chi=2`, `max_gap_err=0.010653mm`, `status=ESTIMATED`, `51.16s`.
(Kiểm chứng kỹ thuật; chưa có bờ chuẩn bác sĩ trên ROI này, không dùng lâm sàng.)

## 6. Kết quả chạy kiểm thử & cổng
- **`.venv` (`pytest -q -n 1`, nhóm mục tiêu):**
  - Nhóm V2-07 / margin / crown_bottom / e2e prosthetic / V2-02 (`test_v2_07_margin_crown_bottom.py`, `test_margin_line.py`, `test_crown_bottom.py`, `tests/e2e/test_e2e_prosthetic.py`, `test_a1132_canal_prosthetic.py`, `test_crown_tibase_prosthetic.py`, `test_v2_02_crown_post_collision.py`, `test_audit_v202.py`, `test_audit_v202r.py`, `test_audit_v202r2.py`): `317 passed, 2 skipped, 1 xfailed in 278.57s`.
  - `slicer/ImplantVN/tests/test_prosthetic_step.py`: `12 passed, 1 skipped in 65.26s`.
  - `tests/test_audit_v207.py`: `24 passed, 1 skipped, 4 xfailed in 1.00s`.
- **`PythonSlicer` UTF-8 (`pytest 8.4.2`, `test_v2_07_margin_crown_bottom.py` + `tests/test_audit_v207.py`):** `58 passed, 4 xfailed in 4.22s`.
- **`check_portability.py`:** `OK: 0 portability violations found.`
- **`check_wp_gate.py --wp AUDIT-V207 --base team/V2-07`:** `OK`.
