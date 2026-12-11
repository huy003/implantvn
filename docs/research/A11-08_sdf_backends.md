# A11-08 - Backend SDF (khoảng cách có dấu trên lưới): đo, chọn, nối

Mức kiểm chứng: SYNTHETIC + 2 scan thật chỉ ĐỌC (nhãn scan1/scan2, không lưu tên/đường dẫn/dữ liệu trong repo), Slicer 5.8.1 (VTK 9.2.20230607, TBB 10 luồng), Mac M1 Pro 10 nhân, Python 3.9. RESEARCH ONLY.
Máy dùng chung với job khác (load average 7-40 trong lúc đo): mọi bảng ghi cả giây tường (wall) và giây CPU; CPU > wall = đa luồng. Số wall dao động ±20%.

## 1. BSR làm gì ở bước này
- K17 §2 (dossier R_D, L3 cấu trúc): offset `CAD!0x18003dc70` -> `xDistanceMap` **kế thừa `vtkImplicitModeller`** (`RequestData` `CAD!0x18016a650`, lõi `0x180169460`/`0x180169670`): khoảng cách Euclid tới tam giác gần nhất trong bán kính tối đa (bounds d+2s); dấu bằng đếm giao tia +x (`CAD!0x180280b20` -> `0x18027cf40`), voxel trong nhân -1; iso bằng `vtkFlyingEdges3D` (`0x1806eb920`). ImplantVN đã tái hiện đúng khung này (numpy: Ericson + số quấn 3 trục) và giữ w = |d| + 2s (K17 §3).
- K18 §BSR: thân máng BSR dựng từ volume/cubes (`BSP!0x140b0f150`), không phải SDF mesh; SDF của ImplantVN là phương án thay thế có cận sai số chứng minh được (K18 bảng benchmark, "SDF chậm hơn voxel 10-25 lần").
- Kết luận: BSR dùng một lớp VTK C++ (`vtkImplicitModeller`). Ta đã đo lớp đó (mục 3) - `PerCell` chính xác nhưng chậm như `vtkImplicitPolyDataDistance` (67 s/1M nút), `PerVoxel` nhanh (3.4 s/1M nút, 3.6 s CPU) nhưng KHÔNG chính xác (sai tới 1.87 mm so với khoảng cách đúng, 109 nút trong dải không được điền) nên không đạt cổng "chính xác trong dải".

## 2. OSS (đọc mã thực tế)
| repo | nơi | làm gì | dùng được? |
|---|---|---|---|
| `Dental-CBCT-Viewer` (DenCT, MIT) | `src/core/guideBuilder.ts:1-9, 170-238` | Máng = (thanh nền ∪ housing) − quét − kênh bằng **manifold-3d (WASM) Boolean mesh**; không có SDF/khoảng cách; quét không kín bị bỏ qua có cảnh báo | Không (không có SDF; ImplantVN fail closed thay vì bỏ qua) |
| `CrownBench` (không license: chỉ tham khảo) | `utils.py:39-119` (`HybridSDF`), `config.py:4`, `evaluators.py:41-42,120` | `pysdf.SDF(vertices, faces)` (BVH C++, dấu bằng ray/winding) lấy mẫu lưới **256³** cả khối + `pymeshfix` làm kín; nội suy tam tuyến khi truy vấn; không có dải hẹp, không chính xác tới tam giác | Không (xấp xỉ lưới thô; ImplantVN chính xác hơn - INDEX.md đã ghi) |
| `dentistry-implant-planner` | `dentistry/metrics.py:94-95`, `quality.py:263-264,382`, `worker/planning_pack.py:216,241` (`ndimage.distance_transform_edt` trên mặt nạ voxel, `sampling=spacing`); `plan_safety.py:222` ("distance field stops at this range"), `ridge.py:230` (trường khoảng cách để tìm nóc ống) | EDT scipy trên **voxel nhị phân** (sai số lượng tử hóa cỡ nửa voxel, không có mesh/tam giác); dải bị cắt và được khai báo là cận dưới | Ý tưởng EDT dùng làm **mặt nạ dải** (`sdf_vtk.near_mask`), không dùng làm khoảng cách |
| `DentCraft` (Rust) | `crates/dentcraft-design/src/contacts.rs:62-77` (`distance`: `bvh.closest_point` + dấu theo pháp tuyến mặt gần nhất), `:83-104` (`par_iter` rayon), `:3-8` (doc: dấu cục bộ, không phải winding), `dentcraft-mesh/src/bvh.rs:147`; `inner.rs:781-851` (Newton trên khoảng cách có dấu chính xác) | BVH + closest-point chính xác + song song từng truy vấn (cỡ µs/điểm). Đây là cấu trúc đúng cho bài toán, nhưng là Rust, không gọi được từ runtime Slicer | Mô hình tham chiếu: lý do ta cần locator + đa luồng; dấu theo pháp tuyến cục bộ KHÔNG dùng vì ta cần fail-closed theo winding |
Không tái dùng mã OSS nào nên `THIRD_PARTY.md` không đổi.

## 3. Ứng viên và số đo
Cấu hình đo: `scripts/bench_a11_08_sdf.py` (Slicer `--python-script`, biến môi trường). scan1 = hàm dưới 466 789 mặt, scan2 = hàm trên 582 090 mặt. "Đóng" = `ivn.ios_close.close_open_scan` + `config/presets/ios_close_ivn.json` (numpy).
Backend: **numpy** (baseline, Ericson + số quấn); **vtk_full** (một `vtkSampleFunction` + `vtkImplicitPolyDataDistance` cả lưới, đa luồng vtkSMPTools = đường 89 s của A11-05); **vtk_band** (mới: chia nhỏ tam giác dài -> mặt nạ dải bằng EDT -> `vtkSampleFunction` đa luồng chỉ trên khối 8³ nút giao mặt nạ; nút ngoài mặt nạ = ±w chứng minh được); dấu LUÔN là số quấn 3 trục `_inside_by_winding` (cùng kiểm fail-closed). Ứng viên loại: `vtkImplicitModeller` (mục 1), `FunctionValue` hàng loạt (không đa luồng: CPU = wall, luồng Python không giúp vì GIL), cKDTree + chứng chỉ (không chứng nhận được: 18.6 µs/nút/luồng, 0% nút được chứng nhận), `vtkPolyDataToImageStencil` (đã code `sdf_vtk.stencil_inside`, KHÔNG dùng: không có kiểm số quấn/tự cắt nên mất fail-closed).

### H1 - |d| thân máng trên hàm thật (hở, s = 0.3 mm, band 3.0 mm, 4.95 M nút scan1 / 5.74 M scan2)
| ca | numpy | vtk_full (baseline A11-05) | **vtk_band** | max abs(Δphi) band vs vtk_full |
|---|---|---|---|---|
| scan1 (4 952 820 nút, 805 072 nút dải) | FAIL: 3.9e9 cặp > 6e8 | 82.0 s wall / 601 s CPU | **18.2 s / 79.5 s CPU** (4.5x) | 0 |
| scan2 (5 741 120 nút, 967 867 nút dải) | FAIL: 4.9e9 cặp > 6e8 | 78.4 s / 664 s CPU | **22.7 s / 98.8 s CPU** (3.5x) | 9.1e-13 |
Trường CÓ DẤU trên mesh đã đóng, s = 0.3: scan1 bị từ chối bởi kiểm số quấn (min=-1, max=2: mảnh vá đóng lỗ chồng lấn; vtk_band và numpy cùng fail closed, numpy còn chặn sớm bởi ngân sách cặp), scan2 chạy được: vtk_band 48.5 s wall / 246 s CPU (numpy không chạy nổi).

### H2 - `offset_mesh` trên mesh IOS đã đóng (s = 1.5, offset 1.0; lưới ~90k nút, 19.9k/22.4k nút dải)
| ca | SDF numpy | SDF vtk_band | SDF vtk_full | `offset_mesh` numpy | `offset_mesh` auto (=vtk_full) | max abs(Δphi) vs numpy | sai dấu |
|---|---|---|---|---|---|---|---|
| scan1 (472 800 mặt) | 23.5 s | 4.2 s | 4.0 s | 23.7 s | **3.6 s** (6.6x) | 2.4e-7 | 0 |
| scan2 (586 952 mặt) | 28.2 s | 3.5 s | 2.3 s | 28.6 s | **2.5 s** (11x) | 2.4e-7 | 0 |
Mặt offset: 12 584 / 13 430 mặt, kín, giống hệt giữa backend (cùng phi). Lưới nhỏ: mặt nạ không đáng chi phí nên "auto" chọn vtk_full khi n_nút <= 400 000 (`VTK_FULL_MAX_NODES`).

### H3 - SDF mão 300k mặt (UV-sphere 299 208 mặt, s = 0.1, 1.37 M nút) và `build_crown_on_tibase` (A11-06)
| | numpy | vtk_full | **vtk_band** | max abs(Δphi) vs numpy |
|---|---|---|---|---|
| SDF mão | 22.9 s | 13.3 s (122 s CPU) | **5.0 s** (4.6x) | 3.0e-8 |
| `build_crown_on_tibase` (kênh vít, 117 664 mặt, kín, V = 447.102 mm³ cả hai) | 30.0 s | - | **7.5 s** (4.0x) | - |
Ca nhỏ (19 880 mặt): numpy 2.8 s ~ vtk_band 3.1 s ~ hòa; lợi ích tăng theo số mặt.

## 4. Chọn
`backend="auto"` = (VTK import được) `vtk_full` nếu lưới <= 400 000 nút, ngược lại `vtk_band`; (không VTK) `numpy` + log WARNING; nhãn backend thực sự đã dùng ở `SignedDistanceGrid.backend`, `MeshOffsetResult.sdf_backend`, `checks["sdf_backend"]` (guide_body, guide_window metadata), `verification["sdf_backend"]` (crown_tibase). Backend VTK tường minh khi thiếu VTK -> `MeshOffsetError`. Lý do chọn bằng đo: chính xác (<= 3e-7 mm so với numpy, float32; <= 1e-6 so với giải tích hộp), cùng dấu/ngoại lệ (dấu vẫn là số quấn), nhanh 3.5-11x, và là cách duy nhất chạy được trường 0.3 mm trên hàm thật (numpy vượt ngân sách cặp). Không "viết sát BSR" bằng `vtkImplicitModeller` vì `PerVoxel` sai (>1 mm) và `PerCell` chậm bằng đường IPD.
Điểm nghẽn còn lại: IPD ~ 25-100 µs CPU/nút (locator VTK không nhận bán kính); `FunctionValue` hàng loạt không đa luồng; BVH Rust của DentCraft (~1 µs/nút) sẽ là bước kế tiếp nếu Owner cho phép thêm thành phần native.
