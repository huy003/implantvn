# R-22 — Đọc tiếp P3 và FUN 1-hop `BSP_CAD`/`Splint` (RESEARCH ONLY)

Chỉ tài liệu: không sửa `ivn/`, `slicer/`, tracker. Mọi kết luận BSR dưới đây là **phân tích tĩnh** mã giả Ghidra, chưa chạy binary.

## 0. Nguồn

- `/Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite` (`immutable=1`): `functions`, `meta_functions`, `meta_calls`, `class_methods`.
- Hằng số đọc từ `.rdata` của `Splint.exe` (SHA-256 `8b5bb9fcad06…`), `BlueSkyPlan.exe` (`7427c8405226…`), `BSP_CAD.dll` (`0a36e0cd3bac…`) trong `01_Original_Archive-004.7z`, giải nén ra thư mục tạm ngoài repo.
- Shard: `x/kb/exhaust/shards/R-22_P3_app_remaining.jsonl`, `R-22_1hop_FUN_remaining.jsonl`.

Ký hiệu: `SP` = Splint.exe, `BP` = BlueSkyPlan.exe, `CAD` = BSP_CAD.dll.

## 1. Độ phủ thật — CHƯA vét hết

Manifest `wp=R-22`: **273 khóa** (244 `[L2]`, 29 `[L3]`; 134 lớp, 139 hàm), đã gồm 2 mẫu codec.

| Shard | Tổng | R-22 đọc | Còn chỉ có `[L1]` máy của R-11/12/13 | Không có khóa trong manifest (chưa đọc) |
|---|---:|---:|---:|---:|
| P3 lớp | 383 | 134 | 249 | 0 |
| P3 hàm có tên | 1.242 | 9 | 1.233 | 0 |
| 1-hop `FUN_*` | 1.470 | 85 | 522 | 863 |

- 1-hop theo cỡ: 1000–2499 B có 677 hàm, R-22 đọc 79, 149 chỉ `[L1]` cũ, còn lại chưa đọc. 300–999 B có 793 hàm, đọc 6. Shard không có hàm < 300 B.
- Số còn lại trong 273 khóa là hàm/phương thức ngoài shard, đọc khi lần theo lời gọi.
- Nhiều lớp chỉ được đọc lướt theo bản lọc tín hiệu (bỏ dòng quản lý bộ nhớ/khóa), nên ghi `[L2]`, không phải đã hiểu hết mọi phương thức.
- Hàm có tên trong P3: theo cỡ chỉ khoảng 34 hàm > 12 B (21 hàm > 100 B), phần còn lại là stub/thunk; điều này không thay cho việc đọc.
- Lớp bên thứ ba (gdcm, HDF5, Ceres, OAuth, STL, libtorch/c10) không đọc, trừ mẫu codec.
- Số lượng mỗi lô `mark-batch` từ 2 đến 125 (đề bài yêu cầu 30–50; có lô vượt).
- Các khóa `[L1]` của R-11/12/13 được nâng cấp **chỉ khi đã đọc**. Không chạm khóa `wp=R-19/R-20/R-21`.

Mẫu codec: `gdcm::RLECodec` `SP!1409b3e50` (phần đầu là giải RLE GDCM với `SequenceOfFragments`) và zlib `send_tree` `CAD!180c998b0` (cấu trúc Huffman chuẩn). Không thấy dấu hiệu tùy biến trong phần đã đọc.

## 2. Kết quả chính (L3)

### 2.1 `Splint.exe`: giãn/co trên biểu diễn dexel

R-13 đã nêu các bước; dưới đây là công thức chưa có. `res` = `f32(model+100h)` (voxel/mm).

- **Phần tử cấu trúc** `SP!1405eb1c0(R, H, res)`: nhân cạnh `2·lround(R·res)+1`, `c = lround(R·res)`,
  `h(i,j) = H·res·sqrt(1 − ((i−c)² + (j−c)²)/(R·res)²)`; ô ngoài bán kính hoặc `h < FLT_MIN` bị bỏ.
- **Giãn** `SP!1405ea290(D)`: log `"Dilate with SE: …, tighten: …"`. Nếu `lround(D·res)==0` chỉ dịch khoảng dọc tia (`1405e0610`); ngược lại `R = D + 0.51/res` (`0x1418836d8`), `H = D`.
- **Co** `SP!1405eac20`: đảo cờ `startsInside`, rồi offset 1D hoặc SE `R = D + 0.5/res` (`0x1418836c8`), `H = D`, hợp qua `1405ead70` (De Morgan: đảo, hợp, đảo lại, cắt gọn `1405d9a20`).
- **Gián một cột** `1405ebc90` + **quét** `1405ec7f0`: mỗi mẫu SE mở khoảng `[z_vào − h, z_ra + h]`; biên vào lấy min theo bucket (+1), biên ra lấy max (−1); quét, bộ đếm 0→dương phát biên vào, dương→0 phát biên ra. Khe hẹp hơn một bucket bị nuốt. Cách đặt tỉ lệ bucket (`1405ea6e0`) mới ở `[L2]`.
- **Offset 1D** `1405e0610`: vào `−d`, ra `+d`, gộp chồng; quét ngược bỏ khoảng đảo chiều. Ô dexel 0x68 byte: `+0` cờ `startsInside`, `+8/+10h` vector mức 8 byte.
- **SE nhẹ cố định** `1405ec9d0` (3×3, đơn vị voxel): `0.5 1.5 0.5 / 1.5 2.5 1.5 / 0.5 1.5 0.5`.

Hệ quả suy từ công thức (chưa đo trên binary): phần tử là **ellipsoid**, bán trục ngang `D+0.51/res`, bán trục dọc `D`. Với thành đứng, tầm với ngang tính theo ô là `floor(D·res+0.51)`, tức bị lượng tử hóa theo voxel, sai số trong khoảng (−0.49, +0.51] voxel so với `D`.

### 2.2 Mặt đối kháng, lọc vùng, gai

- `SP!1403ee000`: raster hàm đối diện thành dexel, mặt phẳng quay về +Z, giãn `D=f64(+768h)`, dịch thêm `z=+768h`, offset mặt `+770h`, rồi **trừ** khỏi máng qua `1403d3cd0`.
- `SP!1405e1ed0` + `1405e2510`: giữ vùng lớn nhất (và vùng có cờ giữ `+4`), xóa phần còn lại; dưới 2 vùng thì bỏ qua.
- `SP!1405e4200` (`[L2]`): khử gai theo lát Z dày `0.49·f32(+40h)`, theo dõi thành phần liên thông 2D giữa các lát, tối đa 2 vòng.

### 2.3 Cọ biến dạng và tiện ích

- `CBrushLocalDeform` (`SP`, thân `1406c6b20`, khóa đó thuộc R-21 nên không ghi đè): `w = sin²(t·π/2 − π/2) = cos²(πt/2)`, `t = d²/R²`, `w=0` khi `t≥1`; một hướng chung = chuẩn hóa `Σ w·n`; `v += hướng·w·strength(+18h)·f32(+1a0h)`; cập nhật pháp tuyến 1-ring.
- `CatmullRomSolver` (`BP!140a6f6b0`, `140a6fa60`, `140a6c1d0`): bảng cung dài 8 mẫu/đoạn (hở: `8(n−1)+1`), hở cần ≥2 điểm, kín ≥3; lấy mẫu `u_i = i/(n−1)`.
- `SP!1402475b0`: tia trên BVH 8 nhánh (nút 0xe4 B), slab test `tmax ≤ tmin+FLT_EPSILON`, duyệt con theo `t`.
- `SP!14064c9b0`: mã răng theo regex `^[UL]$`, `^(UR|UL|LL|LR)$`, `^(UR|UL|LL|LR)[1-8]$`, hoặc số 1–32 (trừ 1).
- `SP!141052e10` (`CAvg7Filter`): **không** phải trung bình hộp; nhân tách được `[1,2,3,4,3,2,1]ᵀ[1,2,3,4,3,2,1]/256` (bảng `0x14185aee0`, hệ số `0x141883604`).

### 2.4 `BlueSkyPlan.exe`

- `14065a650` (`CMaxLikelihoodByEM`, `140660690` `[L2]`): GMM 1D, số lớp chọn bằng `MDL = (3K−1)·ln N − 2·logL` (hệ số 2 ở `0x14279f710`), sàn mật độ `1e-6`, dừng khi MDL tăng. Đường dùng lâm sàng của lớp này chưa lần tới.
- `140eda990` (`SimpleStepsOptimizer`): tìm theo tọa độ không đạo hàm, mỗi bước thử ±step trên 3 trục, chỉ nhận khi cost giảm hẳn, tối đa `+8h` lượt.
- `1404c3410` (`data::CMarkerCutXZ`): vòng 16 đỉnh, `r = sqrt(R² − dy²)`, `R = 0.5·D`.

### 2.5 `BSP_CAD.dll`

- `1801a5480` `EstimateNumberOfClusters` (gọi từ `1801a4f90` "CutInsideSplineLoop"): `k = clamp(maxLoop/20, 1, 4)`; `n = max(1.5·N1, k·N2, 2·target)`; `clusters = min(n/2, 50000)`; trả `pointCount < 100000` (hằng ở `180e30fd8`/`180e23048`/`180e37678`).
- `1801d2190`: chọn polyline dài nhất (`param_2=0`) hoặc ngắn nhất. `1801d12b0`: polyline chứa đỉnh gần điểm cho trước, bỏ điểm lặp khép vòng.
- `1801ca470`: lấy mẫu lại `h = tổng/N`, chèn `floor(d/h)−1` điểm mỗi đoạn khi > 1.
- `BSPWorker` `140051000` `CorrespondenceRejectorPoly`: PCL chuẩn.

## 3. Đối chiếu OSS và `ivn/`

Đã mở thân: `DentCraft/crates/dentcraft-design/src/inner.rs:325-353`, `.../contacts.rs:150-197`, `Dental-CBCT-Viewer/src/core/archCurve.ts:1-36`. Các repo khác chỉ grep, không thấy dexel/heightmap liên quan máng trong kết quả xem được.

| Mảng | BSR | OSS | `ivn/` |
|---|---|---|---|
| Offset/block-out | dexel đa khoảng, SE ellipsoid, lượng tử voxel | DentCraft `inner.rs`: chỉ bao trên, bán kính biến thiên, cầu đúng `sqrt(g²−d²)`, rồi sửa theo điểm gần nhất (docstring) | SDF (`mesh_offset.py`, VTK/numpy); block-out quét theo hướng lắp, EDT (`guide_body.py:411-460`) |
| Trọng số cọ | `cos²(πt/2)`, `t=(d/R)²`, một hướng chung | DentCraft `contacts.rs`: `1−smoothstep(d/R)`, lấy max các nhân | không thấy cọ tương tác trong module đã grep |
| Catmull-Rom | 8 mẫu/đoạn | Viewer: uniform, 50 mẫu/đoạn | `pano.py`: `CubicSpline` + Gauss-Legendre 16 điểm (chính xác hơn; không cần port) |
| Đảo rời | giữ vùng lớn nhất | — | `guide_body.py:492-530`: bỏ đảo/lấp khoang theo bán kính nội tiếp, cổng "một mảnh"; chặt hơn, giữ nguyên |
| Đối kháng | giãn + trừ (`1403ee000`) | — | `bite.py` đo khe khớp; không thấy bước trừ hàm đối trong `guide*.py` (grep) |

Gap đề xuất: `docs/research/R-22_new_gaps.json`.

## 4. Còn mở

863 hàm 1-hop chưa đọc và 522 chỉ có `[L1]` cũ; 249 lớp P3 và 1.233 hàm có tên chưa đọc sâu. Không được coi BSR đã vét hết.
