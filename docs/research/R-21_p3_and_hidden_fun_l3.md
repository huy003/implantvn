# R-21 — Đọc sâu nhóm P3 và hàm `FUN_*` 1-hop của BSP_CAD/Splint/BlueSkyPlan

RESEARCH ONLY. Đọc tĩnh, không chạy binary, không sửa `ivn/`, `slicer/`, tracker. Không chép pseudocode thô vào repo.

## 0. Nguồn và cách đọc

- Pseudocode: `/Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite` (`immutable=1`).
- Hằng `.rdata`: đọc byte từ `BlueSkyPlan.exe`, `BSP_CAD.dll`, `Splint.exe` trích từ `01_Original_Archive-004.7z` vào thư mục tạm; SHA-256 khớp `x/tools/output/inventory/unique_binaries.csv`.
- Shard: `R-21_1hop_FUN_CAD_Splint.jsonl` (1.561 hàm), `R-21_P3_app.jsonl` (1.660 mục). Không trùng khóa với `R-19_partA_*`, `R-20_partB_*`.
- Thân hàm được đọc qua bộ lọc bỏ dòng khóa mutex/refcount/hủy chuỗi. Nhiều hàm chỉ đọc các nhánh đầu sau lọc; ghi chú manifest ghi "đọc lướt" ở những chỗ đó. Tên đối số và thứ tự đối số ảo của Ghidra không đáng tin, chỗ nào suy từ offset stack được ghi "suy luận".

## 1. Độ phủ thực (không phải toàn bộ shard)

| Phạm vi | Tổng | R-21 đã đọc và mark | L2 | L3 |
|---|---:|---:|---:|---:|
| Shard 1-hop | 1.561 | 91 | 79 | 12 |
| — trong đó `size >= 2500 B` | 15 | 15 đã mở (6 kernel Eigen chỉ đọc lướt nhánh đầu) | | |
| Shard P3 | 1.660 | 35 lớp (0 mục `function` của shard) | 33 | 2 |
| Ngoài shard (helper theo call graph, phương thức lớp P3) | — | 26 | | |
| Tổng khóa `wp=R-21` trong manifest | — | 152 | 132 | 20 |

**Còn lại:** khoảng 1.470 hàm 1-hop, 383 lớp và 1.242 mục `function` của P3 chưa được R-21 đọc. Một phần đã được R-11/R-12/R-13 đánh "đã khảo sát" nông, R-21 không nâng cấp nếu chưa mở lại. Các codec `gdcm::*`, `zlib`, template OpenMesh/KNN/Qt trong P3 **không** được kiểm mẫu trong đợt này. Không được kết luận đã vét hết hai shard.

Một số hàm lõi offset (`18027e490`, `1800fcd60`, `1800fc3a0`, `180100f40`, `180169670`, `1800fc800`) đã ở L3 do `R-G2-verify`, `1801ddb90` do `R-12`; R-21 đọc lại nhưng không ghi đè.

## 2. Kết quả L3

Địa chỉ `CAD!` = `BSP_CAD.dll`, `SP!` = `Splint.exe`, `BP!` = `BlueSkyPlan.exe`.

### 2.1. `xMeshLibrary::HCSmoothPoints` — làm mượt đường khép kín, chống co, bám mặt (mới so với docs hiện có)

`CAD!0x1801b7a50` + worker `1801b5f80`, `1801b6290`, `1801b6fc0`, chép đệm `180194db0`.

Điều kiện: `n >= 2r + 2`. Mỗi vòng:

1. Chép điểm sang đệm `b`.
2. `p_i = Σ_k w_k b_{(i+k) mod n} / Σ_k w_k`, `k = -r..r`, `w_k = exp(-0.5 ((k - mu)/sigma)^2)`. Bỏ qua điểm nếu `Σw < 1/128` hoặc `|Σ w b| < 1/128`.
3. `p_i += Σ_k w_k (b_j - p_j) / Σ_k w_k` (đẩy ngược kiểu HC), cùng ngưỡng 1/128.
4. Nếu có mặt đích: chiếu từng điểm về điểm gần nhất trên mặt (cell locator).

**Khiếm khuyết không nên chép:** bước 3 ghi **tại chỗ** vào chính mảng `p` mà láng giềng đang đọc, lại chạy bằng `vtkSMPTools`. Kết quả phụ thuộc thứ tự và số luồng (suy từ mã; chưa chạy để đo).

**Đáp án giải tích** (bản Jacobi, không chiếu): trên đường tròn đều n điểm, `k = Σ w_k cos(2πk/n)/Σw`; sau một vòng `R' = R (1 - (1-k)^2)`. Probe số (R = 5, r = 5, mu = 0, sigma = 6, 10 vòng) khớp công thức tới 6 chữ số:

| n | k | HC 10 vòng | Gauss thuần 10 vòng | 1-2-1 10 vòng (không chiếu) |
|---:|---:|---:|---:|---:|
| 40 | 0.893297 | 4.459023 | 1.617817 | 4.700596 |
| 80 | 0.972615 | 4.962630 | 3.787740 | 4.923466 |
| 200 | 0.995586 | 4.999026 | 4.783639 | 4.987678 |

Cột 1-2-1 dùng nhân hẹp hơn nên không so trực tiếp được về độ mượt. Ý nghĩa: sai số co của HC là bậc hai theo `1-k`.

Người gọi: `xCustomAbutmentWidget::SeparateAndDeformAbutment` (`180134d10`), `180141d80`, `180267760`. Ở `180134d10`, bộ `(10, 5, 6.0)` = (số vòng, r, sigma) là **suy luận** từ thứ tự biến stack.

### 2.2. Đường offset bằng trường khoảng cách (xác nhận độc lập, bổ sung tham số gọi)

- `CAD!0x18027f1e0`: xoay lưới cho hướng cho trước trùng trục (±90/180 độ, ngưỡng góc 0.00029367 rad), offset truyền vào bằng 0 thì thay bằng **0.2**, gọi `18027e490`, xoay ngược.
- `CAD!0x18027e490`: `vtkPolyDataNormals` + mảng `Weights` → `xDistanceMap`; `N` ô dọc cạnh dài nhất; bán kính tối đa = `(offset + 2h)/cạnh dài nhất`.
- `N` theo người gọi: `CutCrownIntersection` 300; `xCrownCutIntersectionsWidget` 300; đường giao (`1801dafe0`) 75 với offset 0.25; `xCrownBottom` 150 (ctor `0x96`).
- `xUndercut` (`18025e630`): trước offset có thể chạy `vtkSmoothPolyDataFilter` với các giá trị 0.1, 0.001, 179, 179, boundary bật, `n` vòng. Gán giá trị vào setter nào là suy luận (chưa đối chiếu offset vtable).

### 2.3. Đáy mão `xCrownBottom` — khớp K23 (không phải phát hiện mới)

`1800fc3a0` mặc định: `b=0.5`, `N=150`, `a=1.0`, 60°, 0.3, 0.1, 0.5. `1800fcd60`: trọng số `d<0 → 0`; `0..a → 1`; `>a → 1-(d-a)/b`. `180169670`: `giá trị = d + D·S(2w-1)`, `S` rational-bias `c = -0.28`. Trùng `ivn/crown_bottom.py` và `docs/knowledge/K23.md`. Chi tiết truyền dữ liệu: `D` được nối vào cuối mảng `Weights`.

### 2.4. Chọn đỉnh cho cọ (Brush)

`BP!0x1402f15f0` (`CBrushAddRemove`): BFS trên half-edge từ mặt được pick; nhận đỉnh có `d² < r²`; tùy chọn bỏ khi `dot(pháp tuyến mặt, hướng nhìn) > 0`. `SP!0x1406c3330` (`CVertexBrush`, L2) cùng khung, có hằng 0.2 trong vòng lan. `ivn/` không có chức năng cọ (grep `brush|sculpt|front.?facing` rỗng).

### 2.5. Scanbody lệch catalog khi mở lại dự án

`BP!0x140d477b0` (`data::CScanbody` load): so **bằng tuyệt đối** (`!=`, double) đường kính, chiều dài, offset lưu trong dự án với catalog hiện hành; lệch thì ghi log cảnh báo "has changed in catalog since the project was saved" kèm hai giá trị, không dừng ở thân đã đọc.

`ivn/multi_implant.py:155-162` raise khi lệch > 1e-6 mm, nhưng chỉ khi người gọi truyền `catalog_item`. Grep `catalog_ref` trong `ivn/`, `slicer/` không thấy đường nạp lại ca nào làm việc này.

### 2.6. Tham số khác

| Nơi | Giá trị đọc được | Giới hạn |
|---|---|---|
| `SP!0x1400dee50` dialog `spinBoxThickness` | 0.1–10, step 0.1, mặc định 1.5; ghi vào map theo model | `K18` ghi `splintMinimalThickness` 3.0 [0.5, 10] ở nơi khác; hai giá trị khác nhau, liên kết chưa chứng minh |
| `SP!0x14036e520` `MinimalThicknessObserver` | +0xa4 = 1.5f, +0xc0 = 2 | không chứng minh là cùng tham số với dialog |
| `SP!0x1403826d0` `computeJawsFeatures` | > 499.999 → decimate về 500.000 (`140388730`, tham số 2.0) | nghĩa 2.0 chưa rõ |
| `SP!0x14069b880` cọ làm mượt | cuộn chuột ±0.01 cường độ | UI |
| `CAD!0x1801cc190` Mesh Clean | `vtkCleanPolyData`, dung sai 1e-5 | setter tuyệt đối hay tương đối chưa phân biệt |
| `CAD!0x180100360`, `180119010`, `180043990` | decimate ratio 0.5; `1800fcd60` 0.25 | |

### 2.7. Định dạng lưu cầu răng (L2)

XML: `bridge` > `bridge_mesh`, `middle_spline_contour_points[idx]`, `unit_bridge[idx]`; `bridge_contour` > `locations/origin/normal`; `poly_line_interpolation` > `points` (base64), `lenghts` (nguyên văn, base64 `(n-1)*4` byte), `array_size`, `render`.

## 3. Đối chiếu OSS và ImplantVN

| Việc | BSR | OSS đã đọc | ImplantVN | Đề xuất |
|---|---|---|---|---|
| Làm mượt đường trên mặt | Gauss + đẩy ngược HC + chiếu | `DentCraft/crates/dentcraft-mesh/src/path.rs:177-206` (`smooth_polyline_on_surface`: 1-2-1 + chiếu, không chống co). `dentistry-implant-planner/worker/meshes.py:68-90` (Taubin λ=0.5, μ=-0.53, cho mặt, không chiếu) | `margin_line.py:611` làm mượt Laplacian đồng nhất trên đỉnh (để khử nhiễu mặt), không thấy làm mượt polyline kiểu này | Sàn BSR cộng bản Jacobi (không chép ghi tại chỗ); benchmark trên margin thật trước khi nối |
| Lệch catalog khi nạp lại | so `!=` rồi cảnh báo | không thấy bằng grep `catalog_version|library_version|catalog.*mismatch` trong 13 repo | chỉ kiểm khi truyền `catalog_item` | kiểm ở đường nạp ca, cảnh báo và chặn `approved` |

## 4. Trả lời câu hỏi của WP

Trong phần **đã đọc**, không thấy bộ giải boolean hay ICP ẩn mới ngoài class. Có một thuật toán chưa có trong `docs/` (HCSmoothPoints), một quy tắc an toàn dữ liệu (lệch catalog scanbody), cách chọn đỉnh cho cọ. Đường offset và đáy mão là xác nhận lại. Kết luận này không áp cho phần chưa đọc ở mục 1.
