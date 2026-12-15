# AUDIT-V253 — Kiểm chéo độc lập khác hãng (Cross-Brand Adversarial Audit) cho Wave 6 · V2-53

- **VERDICT: FAIL** — 1 lỗi **P1 mới (hồi quy)** do chính bản vá `P-3` gây ra trên ca bắt buộc `real_lower`; 0 P0; 6 P2 (3 mới / làm rộng, 3 có sẵn từ nền).
- **Đối tượng:** commit `1533c8b` (Google Gemini 4 Carbon High, nhánh `team/V2-53`), nền `main 74129d4`, kiểm trên `team/AUDIT-V253`; `main` hiện tại `3e55b01`.
- **Người kiểm:** Claude Opus (khác hãng với người viết code). Không sửa code nguồn, không merge/push; commit duy nhất là tệp này.
- **Mức kiểm chứng:** synthetic giải tích + `PythonSlicer 3.9.10` (VTK, `vtkFlyingEdges3D`) + `.venv` Python 3.14.6 (`marching_tets`) trên macOS ARM64 M1 16 GB; **chạy trên 2 ca mẫu `real_lower`/`real_upper`** (backend PythonSlicer). **Chưa** chạy máy trạm Windows, **chưa** chạy Slicer GUI Qt/MRML, **chưa** nghiệm thu lâm sàng.
- **`import ivn`:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V253/ivn/__init__.py` (cả `.venv` 3.14.6 và `PythonSlicer` 3.9.10).
- **Tài nguyên:** mọi lệnh `pytest`/`PythonSlicer` bọc `resource_guard.py --kind python --wait` + env 1 luồng (`OPENBLAS/OMP/MKL/VECLIB/NUMEXPR/VTK_SMP/ITK = 1`), `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. (Ngoại lệ đã biết: 1 lệnh `PythonSlicer -c ast.parse` vài trăm ms chạy không qua guard; đã chạy lại có guard — mục 6.)

---

## 1. Phạm vi & merge

| Kiểm | Kết quả |
|---|---|
| `git diff --stat 74129d4..HEAD` | đúng 4 tệp: `ivn/print_model.py` (+162/−), `ivn/tooth_isolate.py` (+34/−), `outputs/agent_mailbox/to_claude/V2-53_DONE.md` (+16), `tests/test_v2_53_tooth_and_print_model_p1.py` (+319); `4 files changed, 480 insertions(+), 51 deletions(-)` |
| Đường dẫn cấm (`config/`, `tests/contracts/`, `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, G1–G3) | `no protected paths touched` |
| `git merge-tree --write-tree main HEAD` (main `3e55b01`) | sạch, tree `cb6385c322f6a4e486c3fb9405489701b09881b4`, rc=0 (main chỉ thêm V2-43/AUDIT-V243: chairside UI, không giao tệp) |

## 2. Lỗi P1 MỚI (hồi quy do bản vá P-3)

### [P1] P3-R: trục X của `_frame` (DCT theo thứ tự chỉ số đỉnh) không bất biến với việc đánh lại chỉ số đỉnh → mẫu in `real_lower` phụ thuộc tư thế máy quét tới **0.83 mm**

- **Vị trí:** `ivn/print_model.py` `_dct_direction` + `_frame` (`x = _dct_direction(projected, r_max)`), kết hợp với đường chạy sản xuất `draft_print_model(...) → hollow_print_model(prepare_open_ios=True)` → `ios_close._weld_exact` (`np.unique(v, axis=0)` sắp xếp đỉnh theo **tọa độ LPS tuyệt đối** khi lưới có đỉnh trùng).
- **Cơ chế:** DCT bậc 1 là tổ hợp tuyến tính *theo thứ tự chỉ số* — chỉ đẳng biến SO(3) khi thứ tự đỉnh giữ nguyên. `_weld_exact` sắp xếp lại đỉnh theo tọa độ, nên chỉ cần xoay ca quét là thứ tự đổi → X đổi → lưới chiếu `_envelope` xoay → toàn bộ vỏ đổi. `real_lower` có đỉnh trùng (đi nhánh sắp xếp); `real_upper` không (giữ nguyên thứ tự) nên không lộ lỗi.
- **Phản ví dụ độc lập (`probe_diag2.py`, PythonSlicer, prepare y hệt `hollow_print_model`):** `real_lower`, 5 tư thế (3 có tịnh tiến `(1000,−1000,1000)` mm, 2 chỉ xoay thuần):

| real_lower | bộ mặt bị bỏ (removed) | lưới sau prepare giống nhau? | **new** Z lệch | **new X lệch** | old Z lệch | old X lệch |
|---|---|---|---|---|---|---|
| pose 0 (SE3) | 27/27, `removed_sets_equal: true` | `prep_equal: false` | 0.0° | **40.747624°** | 0.0° | 0.0° |
| pose 1 (SO3) | 27/27, true | false | 1e-06° | **166.090148°** | 0.0° | 0.0° |
| pose 2 (SE3) | 27/27, true | false | 0.0° | **121.995052°** | 0.0° | 0.0° |
| pose 3 (SO3) | 27/27, true | false | 0.0° | **155.456869°** | 0.0° | 0.0° |
| pose 4 (SE3) | 27/27, true | false | 0.0° | **71.692975°** | 0.0° | 0.0° |
| `real_upper` pose 0–4 | 127/127, true | **true** | 0.0° | 0.0° | 0.0° | 0.0° |

  Riêng `_frame` trên cùng một lưới đã xoay (cùng thứ tự đỉnh) vẫn đẳng biến hoàn hảo (`new_pure_equiv_dev` 4.8e-15…1.1e-14) — lỗi nằm ở chỗ phụ thuộc thứ tự đỉnh.
- **Tác động trên đầu ra (`probe_diag.py`, `real_lower`, tư thế SE3 `seed 263`, tịnh tiến 1000 mm):**

| real_lower (sm, dec) | `frame_dev` | F (I / T) | **surface Hausdorff** | p99.9 lệch | đỉnh lệch > 0.1 mm | min_wall (I / T) |
|---|---|---|---|---|---|---|
| (1, 0.05) mặc định UI | 0.6828 | 131496 / 133422 | **0.8330 mm** | 0.4254 mm | 28570 | 1.4692 / 1.4584 |
| (0, 0.0) không mịn/không giảm | 0.6828 | 138416 / 140444 | **0.8129 mm** | 0.4556 mm | 31235 | 1.4832 / 1.4762 |
| (1, 0.0) | 0.6828 | 138416 / 140444 | 0.8330 mm | 0.4448 mm | 31095 | 1.4679 / 1.4730 |
| (0, 0.05) | 0.6828 | 131496 / 133422 | 0.8129 mm | 0.4276 mm | 28734 | 1.4832 / 1.4762 |
| **Nền 74129d4** (1, 0.05) cùng tư thế | — | 125126 / 125126 | **0.0902 mm** | — | — | 1.3584978807578334 / 1.3584978807577437 |

  ⇒ Nền đẳng biến ở mức 0.09 mm trên `real_lower`; V2-53 làm hỏng xuống còn 0.81–0.83 mm ngay cả khi tắt mịn/giảm lưới (`sm=0, dec=0`) → **hồi quy**, đúng tính chất mà P-3 phải bảo đảm ("không lật X dưới SO(3)").
- **Phản ví dụ tối giản (`probe_p3_relabel.py`):** mesa 15×19 chỉ hoán vị chỉ số đỉnh (cùng hình học): `RELABEL new z_deg 0.0 x_deg 1.5261`, `hollow F 11040 11040 surf_hausdorff_mm 0.4674 min_wall 1.4857 1.4863`; nền: `x_deg 0.0`, `surf_hausdorff_mm 0.0`. Thêm 1 đỉnh trùng rồi `_weld_exact` dưới 5 phép quay: new X lệch `36.368 / 62.4787 / 93.3982 / 17.9133 / 102.3469°` (5/5); nền `104.1199 / 104.1199 / 0 / 0 / 0°` (nền cũng lật 2/5 ở ca hòa góc lưới chữ nhật — đó là lỗi P-3 gốc ở dạng hòa; bản vá đổi lấy phụ thuộc thứ tự đỉnh **luôn luôn**).
- **Vì sao pytest không bắt:** mọi bài P-3 trong `test_v2_53` gọi `_frame`/`hollow_print_model` với `prepare_open_ios=False` và giữ nguyên thứ tự đỉnh khi xoay; `real_*` chỉ chạy ở tư thế gốc.
- **Đề xuất sửa (Lead/Huy quyết):** dùng mô tả không phụ thuộc thứ tự cho X, ví dụ trục chính của tensor moment bậc 2 có trọng số diện tích mặt trong mặt phẳng ⟂ Z, dấu chốt bằng moment bậc 3 (skewness), ca hòa trị riêng (tròn/đối xứng) → dự phòng bằng điểm xa nhất có dung sai tương đối + tie-break theo hình học (không theo chỉ số); hoặc giữ X cũ (đỉnh xa nhất) và chỉ thay Z. Thêm bài: hoán vị chỉ số đỉnh + `prepare_open_ios=True` + SE3 trên `real_lower`.

## 3. Kết quả đối kháng từng bản vá

### T-1 (`ivn/tooth_isolate.py`, `fill_holes(background_connectivity=6)`) — **PASS**
`probe_t1.py` + `probe_t1b.py`, PythonSlicer ép từng backend bằng `functools.partial(iso_surface, method=...)`:

| Bộ phản ví dụ (độc lập, khác bộ đặt-ở-góc của pytest) | marching_tets new | flying_edges new | nền (mt / FE) |
|---|---|---|---|
| 48 lỗ mở đặt giữa 6 mặt khối 17×9×9: 24 chéo góc (26) + 24 chéo cạnh (18), hốc sâu 1 voxel | **48/48** (comp=1, Euler=2, SI=0, void=1.0) | **48/48** | 18/48 / **0/48** |
| +6 lỗ mở mặt (6-kết nối, phải KHÔNG lấp) | void=0.0 đúng | đúng | — |
| 10 đường hầm xuyên chéo (4 chéo chính + 6 chéo mặt cả 2 dấu), khối 17×9×9 | **10/10** (void = 7 hoặc 3 đúng giải tích) | **10/10** | 0/10 (`components=8, Euler=16`, `components=1, Euler=0`, `components=4, Euler=8`) / 0/10 |
| hốc 2×2×2 qua 1 góc chéo; hốc chữ L 3 voxel qua cạnh chéo; hốc kín 3×3×3; kín + góc chéo | void 8 / 3 / 27 / 28, comp=1, Euler=2, SI=0 | giống hệt | — |
| 8 góc chéo dưới SO(3)+SE(3) `(1000,−1000,1000)` mm | đỉnh lệch < 1e-8, faces bằng nhau | đạt | — |
| Biên: mask rỗng / cầu chạm biên / 2 khối rời / 2 khối chạm nhau chỉ bằng cạnh-góc (18/26) | `Seed outside tooth mask` / `Tooth touches the volume boundary` / chỉ lấy khối chứa seed (vol 288) / chỉ lấy 1 khối (vol 324) | giống hệt | — |

### T-2 (`ivn/tooth_isolate.py`, lưới con vật lý) — **độ chính xác PASS; tài nguyên P2**
`probe_t2.py` (mỗi ca nặng 1 tiến trình con riêng; `tracemalloc` peak + `ru_maxrss`):

| Chân răng | new apex sai | new độ dài sai | nền apex sai | nền độ dài sai |
|---|---|---|---|---|
| 2×2×17, sp (0.2, 0.2, 2.0), I / SE3 1000 mm | 0.0 / 1.1e-13 | 0.0 / 7.1e-15 | +0.8181818723678589 | −1.6363619565963745 |
| 2×2×17 dọc trục x, sp (2.0, 0.2, 0.2) | 0.0 / −2.3e-13 | 0.0 / 2.8e-14 | +0.8181818723678589 | −1.6363619565963745 |
| 2×2×17 dọc trục y, sp (0.2, 2.0, 0.2) | 0.0 / −2.3e-13 | 0.0 / −5.7e-14 | +0.8181818723678589 | −1.6363619565963745 |
| 2×2×17, sp (0.1, 0.1, 2.0) (1:20) | 0.0 / 1.1e-13 | 0.0 / 2.1e-14 | +0.9047619104385376 | −1.8095241785049438 |
| 3×3×17, sp (0.2, 0.2, 2.0) | 0.0 / 1.1e-13 | 0.0 | +0.6666666269302368 | −1.3333345651626587 |
| 2×2×17, sp (0.2, 0.3, 1.7) | 4.4e-16 | −3.6e-15 | +0.671052604913712 | −1.342105919122698 |
| 2×2×17, sp đẳng hướng 0.3 | 1.0e-15 (sub=1, y hệt nền) | — | 1.0e-15 | — |

Tài nguyên (elipsoid răng 8×8×22 mm, FE, M1):

| spacing (mm) | sub | sub-voxel thực | F new / nền | giây new / nền | tracemalloc peak new / nền | maxrss new |
|---|---|---|---|---|---|---|
| 0.2 đẳng hướng | [1,1,1] | 197568 | 32796 / 32796 | 1.022 / 1.047 | 132.3 / 132.3 MB | 463 MB |
| (0.2, 0.2, 0.25) | [2,2,3] | 1905120 | 153084 / 27196 | 3.806 / 0.888 | 315.8 / 109.7 MB | 987 MB |
| (0.1, 0.1, 1.0) | [2,2,14] | 9037056 | 390396 / 31164 | 10.687 / 0.852 | 805.4 / 119.3 MB | 1292 MB |
| (0.1, 0.1, 2.5) (1:25) | [2,2,33] | 9763248 | 378172 / 24604 | 11.103 / 0.728 | 784.3 / 93.6 MB | 1235 MB |
| (0.08, 0.08, 2.0) | [2,2,27] | 14607216 | 502460 / 38412 | 15.496 / 1.094 | 1181.1 / 144.1 MB | 1789 MB |
| (0.0797, 0.0548, 0.0795) (ca xấu nhất quét thực tế) | [2,1,2] | 17012304 | 695148 / 260288 | 18.362 / 6.809 | 1328.7 / 528.8 MB | 1940 MB |

Ca thật hạ mẫu dị hướng: `real_lower` ×5 trục k (sp 0.2,0.2,1.0) F 109020 vs 9572, 3.179 s vs 0.54 s, 300.4 vs 68.7 MB, vol_ratio 1.00028 vs 0.99124, len 22.6788 vs 22.2357 (gốc đẳng hướng 22.5293); `real_upper` ×3 F 36988 vs 4260; `real_upper` ×5 cả new lẫn nền `Invalid tooth mesh: components=1, Euler=-4` (có sẵn, fail-closed).
⇒ **Không bùng nổ** (đỉnh ≈1.33 GB numpy / 1.94 GB RSS, ≤ 18.4 s) nhưng nắp `_MAX_SURFACE_SUBVOXELS = 4_000_000` **không phải nắp cứng** (xem P2-2).

### P-1 (`ivn/print_model.py`, loại `bore <= s` khỏi `outside`) — **PASS về con số; P2 vùng mù**
- Hộp phẳng 9×9 (FE): `min_wall` new = 0.8999996 / 1.1999999 / 1.4999999699 / 1.9999999999999998 / 2.5 cho wall 0.9/1.2/1.5/2.0/2.5; nền 0.8265 / *crash `Lưới tự giao (2 cặp)`* / 1.4085 / 1.8200 / 2.3295. Mesa wall 1.5: new 1.4872, nền 1.3463.
- **Ca thật** (`probe_p_real.py`, `draft_print_model` wall 1.5, sm=1, dec=0.05): `real_lower` new **1.4692** (nền **1.3585**), `real_upper` new **1.4613** (nền **1.3585**). Phân rã: đo lại bằng `outside` cũ trên lưới mới → 1.3178 (argmin bore 0.515 ≈ s, đúng lối tắt thành lỗ) / 1.358 (bore 0.564); min new nằm xa lỗ (bore 4.534 / 23.458), trùng min khi chỉ lấy đỉnh bore > 3s.
- **Thử phá "thành mỏng thật sát lỗ"** (`probe_p.py`, vá `_finish` đẩy đáy ngoài lên 0.8s và sàn khoang xuống 0.8s → bề dày thật 0.7 mm với wall 1.5):
  - vành `(radius, radius+s)`: `true_thin 0.7` → báo **1.4999999699 → HIDDEN**; wall 2.0 (`true_thin 1.2`) → báo 2.0 → HIDDEN.
  - vành `(radius+s, radius+3s)` và `(radius+4s, radius+8s)`: báo **0.6999999999999997** / 1.1999999999999997 → phát hiện đúng.
  - Ca thật, đỉnh sàn trong vành đo tới mặt đáy (pháp tuyến·(−z) > 0.9): `real_lower` 37 đỉnh, **min 1.1282 mm**; `real_upper` 38 đỉnh, **min 1.1264 mm** — không được báo (mép lỗ bị Taubin bo tròn). → **P2-1**.

### P-2 (`ivn/print_model.py`, `_clean_iso_field`, khung cục bộ gốc 0, vòng bảo vệ decimate) — **PASS (0 tự giao); P2 lệch tư thế nhỏ**
- 20 tư thế SO(3)+SE(3) (tịnh tiến `(1000,−1000,1000)` mm), FE: flat9 & mesa15 × {(sm0,dec0.3),(sm2,dec0.3),(sm0,dec0),(sm1,dec0.05)}: **crash 0, SI 0, face_diff 0**, đỉnh lệch ≤ 5.68e-13 (trừ flat9 sm2 dec0.3: **1.88e-02 mm**), wall spread ≤ 1.93e-13; mỗi lần decimate chỉ 1 lần thử (`dec_calls [1]`).
- Decimate thật sự có hiệu lực (không thoát sớm âm thầm): flat9 3728→2610 (kept 0.7001), mesa15 14484→10138 (0.6999); `real_lower` 138416→131496, `real_upper` 139656→132674 (dec 0.05).
- Mesa C¹: base 0.15 / 0.20 / 0.50 / 4.0 với wall 1.2 → new đều `ok`, SI=0, Euler=2 (ptp_xy 14.074 / 14.133 / 14.26 / 14.328); nền: `Khoang quá nhỏ…` / `marching_tets không kín/không đa tạp` / ok / ok. Wall 1.5: base 0.15/0.20 ok (s=0.25), **base 0.5 bị từ chối** cả new lẫn nền (`Khoang quá nhỏ cho lỗ thoát nhựa`), base 4.0 ok. SE3 tại base 0.15/4.0: ok, SI=0.
- Ca thật SE3 1000 mm: `real_upper` (prepare giống hệt) **0.06339908690658087 mm**, p99.9 0.0018 mm, 0 đỉnh > 0.1 mm, min_wall lệch 5.6e-14 — do tư thế T cần 3 lần thử decimate (`[[132674, 6411], [132674, 6459], [132674, 6516]]`) còn I chỉ 1 lần → P2-3. `real_lower` lệch 0.83 mm → do **P3-R** (mục 2), không phải do P-2.
- `sm=2, dec=0.3` ca thật: `real_lower` 96892 F, SI 0, min_wall **1.3587**; `real_upper` 97760 F, min_wall **1.2367** (mỏng do Taubin — P-5 có sẵn, ngoài phạm vi).

### P-3 (`ivn/print_model.py`, Z = tổng pháp tuyến diện tích) — **Z PASS; X FAIL trên real_lower (P3-R)**
25 tư thế SO(3)+1000 mm, cả FE (PythonSlicer) và `.venv`: yên ngựa bậc 2/3/4 (đĩa cực 8×48), đĩa phẳng, vòm, yên ngựa lưới 8×8, ống hở (tổng pháp tuyến = 0), bát diện kín (hòa diện tích + triệt tiêu), hộp kín 8×8×6: **mismatches 0, nan 0, det ∈ [1.000000000000000, 1.000000000000001]**, lệch trục ≤ 8.63e-14. Yên ngựa 8×8: new Z `[0,0,1]` (nền `[0,−1,0]` — đúng lỗi gốc). Ca thật: Z lệch so với nền 6.16° (`real_lower`) / 0.46° (`real_upper`), đẳng biến 0.0° dưới SE3. Không chia 0/NaN; ca suy biến rơi về `_dct_direction` (xem P2-5).

## 4. Danh sách P2

| ID | Mô tả | Bằng chứng | Mới/có sẵn |
|---|---|---|---|
| P2-1 | Vành mù rộng `s` quanh lỗ thoát: đỉnh sàn `bore ≤ s` bị loại khỏi `inside` (có sẵn) và nay mặt đáy ngoài `bore ≤ s` cũng bị loại khỏi `outside` (mới) → thành mỏng thật trong vành không được báo | inject 0.7 mm → báo 1.4999999699 (HIDDEN); ca thật min trong vành 1.1282 / 1.1264 mm không báo | làm rộng |
| P2-2 | Nắp sub-voxel không cứng (làm tròn trần mỗi trục) + vách hiệu năng khi spacing gần đẳng hướng (`rtol=1e-6`) | quét số học: 4.28× nắp (17127252); thực đo 17012304 sub-voxel, 1328.7 MB, 18.362 s, F 695148; `real_lower` sp z×(1+2e-6) → F 27532→154636, 1.648→5.185 s, 275.9→462.0 MB; `real_upper` 9380→52684 | mới |
| P2-3 | Chấp nhận decimate phụ thuộc tư thế (kiểm tự giao trong CBCT_LPS) và rollback Taubin trong LPS → hình học lệch nhỏ theo tư thế | `real_upper` Hausdorff 0.0634 mm (3 vs 1 lần thử); flat9 sm2 dec0.3 đỉnh lệch 1.88e-02 mm; vẫn SI=0, faces bằng nhau ở synthetic | mới |
| P2-4 | Lưới mặt răng dị hướng nặng hơn 5–12× số mặt (ảnh hưởng hiển thị/xuất) | xem bảng T-2 | mới |
| P2-5 | Lưới kín có mặt lớn nhất hòa và pháp tuyến triệt tiêu → Z là tổ hợp DCT, không phải pháp tuyến mặt đỡ (bát diện Z `[0,−0.3827,−0.9239]`); ống hở Z ⟂ trục ống | P-3 probe | mới (bệnh lý) |
| P2-6 | Có sẵn, không đổi so với nền: vòng chữ C chạm chéo 18 → `marching_tets` nhận 2/4 hướng, FE từ chối 4/4 (`Euler=0`, giống hệt nền); `real_upper` hạ mẫu ×5 `Euler=-4` cả hai; mesa wall 1.5 base 0.5 bị từ chối trong khi base 0.15/0.20 đạt (không đơn điệu theo base) | probe_t1b / probe_t2 / probe_p | có sẵn |

## 5. Kiểm thử bắt buộc

- **pytest (5 tệp, .venv 3.14.6, qua resource_guard):** `150 passed, 1 skipped in 380.47s (0:06:20)` — `tests/test_v2_53_tooth_and_print_model_p1.py tests/test_v2_22_tooth_isolate.py tests/test_v2_37_print_model_prosthetic.py slicer/ImplantVN/tests/test_v2_30_tooth_seg_ui.py slicer/ImplantVN/tests/test_prosthetic_step.py`.
- **`PythonSlicer scripts/slicer_prosthetic_print_check.py`:**
  - `[V2-37] real_lower F=131496 Euler=2 components=1 hits=0 area=13084.82 volume=9994.87 sampled_min=1.469 removed=109` → `PythonSlicer real_lower PASS`
  - `[V2-37] real_upper F=132674 Euler=2 components=1 hits=0 area=13163.05 volume=10057.88 sampled_min=1.461 removed=157` → `PythonSlicer real_upper PASS`
- **`PythonSlicer scripts/bench_v2_22_tooth_isolate.py --real`:** `real_lower` target 46, volume 465.88, mesh_volume 465.44266666666937, void 0.256, axial 22.52926175022144, flying_edges, F 27532, Euler 2, intersections 0, stencil_match true, pose_match true; `real_upper` target 24, volume 482.2151250000007, mesh_volume 480.3661406250005, void 0.0, axial 19.037352780098825, F 9380, Euler 2, stencil_match true. (Khớp DONE; giống hệt nền vì spacing đẳng hướng → sub=1.)
- `check_portability.py` → `OK: 0 portability violations found.`; `check_windows_readiness.py` → `256 files, 0 findings (advisory)`; `check_wp_gate.py --repo "$PWD" --wp V2-53 --base main` → `OK: WP V2-53 passed anti-shortcut & anti-overfit gate.`
- **AST Python 3.9** (PythonSlicer 3.9.10, `feature_version=(3,9)` + `compile`): `AST39 OK` cho `ivn/tooth_isolate.py`, `ivn/print_model.py`, `tests/test_v2_53_tooth_and_print_model_p1.py`.

## 6. Đối chiếu 3 tầng BSR + OSS

- `x/tech/functions.sqlite`: 8 địa chỉ DONE trích dẫn đều tồn tại — `BlueSkyPlan.exe_7427C8405226` 140d65f80 (4069 B pseudocode), 140d77720 (29495), 140bc4840 (2632); `Splint.exe_8B5BB9FCAD06` 1403da610 (4002); `BSP_CAD.dll_0A36E0CD3BAC` 18027dd50 (691), 18027f6f0 (1878), 1806eb920 (487), 1801e3920 (4990).
- `x/kb/K8_segmentation_dossier.md`: BSP không lộ marching cubes / connectivity (nhãn **U**) → không có sàn BSR cho lựa chọn 6-kết nối (T-1) hay lưới con (T-2); `K9_prosthetic_mesh_dossier.md` chỉ ghi `alg::MarchingCubesFunctor`. `x/tools/output/.../BlueSkyPlan4_ChangeLog.txt`: "Support for Hollow models added", "Added base flattening for Close/Hollow model in Model Master" — không có chi tiết đo thành/lỗ thoát (P-1) hay định hướng khung (P-3).
- `01_Original_Archive-004.7z`: máy kiểm không có `7z/7zz` → **chưa liệt kê trực tiếp**; dùng bản trích `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/{BlueSkyPlan4_wizard.xml, BlueSkyPlan4_CNNRuntime_models_models.xml, BlueSkyPlan4_ChangeLog.txt}` (tồn tại).
- OSS (mã thật, cả 8 tệp DONE trích đều tồn tại): `DentCraft/crates/dentcraft-design/src/inner.rs` `fill_holes` lan 4-kết nối trên lưới chiều cao (tương ứng nền chiếu `_roof`); `dentistry-implant-planner/dentistry/metrics.py` dùng `generate_binary_structure(g.ndim, 1)` (6-kết nối) + `distance_transform_edt(sampling=spacing)` — ủng hộ hướng T-1/T-2. Không repo nào định hướng khung bằng DCT theo thứ tự chỉ số; quy ước chuẩn là PCA/moment (bất biến thứ tự) — củng cố đề xuất sửa P3-R.

## 7. Ranh giới đã kiểm / chưa kiểm

- **Đã kiểm:** 4 tệp/merge-tree; T-1 (48 lỗ mở + 10 hầm + hốc nhiều voxel + biên, 2 backend, SE3); T-2 (hoán vị trục, 1:20/1:25, RAM/thời gian tới 17M sub-voxel, ca thật hạ mẫu và nhiễu spacing 2 ppm); P-1 (5 wall, inject thành mỏng 3 vành, 2 ca thật + phân rã); P-2 (20 tư thế × 8 cấu hình, base 0.15/0.20/0.50/4.0, hiệu lực decimate, 2 ca thật SE3); P-3 (9 họ hình, 25 tư thế, tổng pháp tuyến = 0, 2 ca thật, hoán vị chỉ số đỉnh).
- **Chưa kiểm:** máy trạm Windows; Slicer GUI Qt/MRML đầy đủ (chỉ backend PythonSlicer của `slicer_prosthetic_print_check.py`); nghiệm thu lâm sàng; liệt kê trực tiếp `.7z`; probe P-2 trên `marching_tets` (`.venv`) bị dừng trước khi xong (P-2 chỉ kết luận trên FE/PythonSlicer — đường chạy thật); nguyên nhân gốc của độ lệch tư thế trong `prepare_open_ios` ngoài `_weld_exact` (bộ mặt bị bỏ đã xác nhận giống nhau).
- **Đã kiểm thêm trên `.venv` (`marching_tets`):** P-3 đủ 9 họ hình (0 mismatch, det = 1); P-1 hộp phẳng `0.8999999595000028 / 1.1999999460000021 / 1.4999999325000042 / 1.9999999999999998 / 2.5`; inject vành `(radius+s, radius+3s)` phát hiện `0.6999999999999997`; các inject còn lại trên lưới marching_tets làm gập mặt chéo → `MeshError: Lưới tự giao` (fail-closed, là hiện vật của probe, không kết luận được vành mù trên backend này).

## 8. Kết luận

T-1, T-2 (độ chính xác), P-1 (con số trên 2 ca thật 1.358 → 1.469 / 1.461 mm) và P-2 (0 tự giao/0 crash) đứng vững trước phản ví dụ độc lập. **Nhưng bản vá P-3 tạo hồi quy P1**: X lật 40.7°–166.1° ở 5/5 tư thế trên `real_lower` (nền 0°), làm mẫu in lệch tới 0.83 mm theo tư thế máy quét, trong khi nền chỉ 0.09 mm. → **VERDICT: FAIL**, yêu cầu trả V2-53 (hoặc WP vá tiếp) sửa `_frame` X không phụ thuộc thứ tự đỉnh + bài kiểm `prepare_open_ios=True`/hoán vị đỉnh/SE3 trên `real_lower`; P2-1…P2-5 ghi backlog.

Probe (không commit, scratch của người kiểm): `probe_t1.py`, `probe_t1b.py`, `probe_t2.py`, `probe_p.py`, `probe_p_real.py`, `probe_diag.py`, `probe_diag2.py`, `probe_p3_relabel.py`, `probe_ast.py`.
