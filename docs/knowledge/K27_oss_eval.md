# K27 / A11-19 — Kiểm định mão và phân đoạn xương

**Mức xác minh dự án: synthetic · RESEARCH ONLY.** Các tham số là `THAM_SO_MO` do chương trình gọi truyền vào. Số đo hỗ trợ nghiên cứu trước khi bác sĩ đánh giá ca.

## Cơ sở và cách triển khai

- `ivn/crown.py` đã đo khoảng cách có dấu, diện tích tiếp xúc và xuyên thấu hai chiều. `ivn/crown_tibase.py` tạo biên vật liệu từ các trường SDF và đã có phép dò tia đo thành gần lòng Ti-base. BSR R-G2 ghi nhận dựng bao bề dày tối thiểu bằng offset có trọng số (`BSP_CAD.dll!0x180100f40`, L3) và bố trí các nhánh xử lý va chạm (`!0x180108510`, `!0x180106b10`, L2) với tham số cấu hình đã xác minh ở `!0x180105200` (L3). Preset Ti-base của repo truy nguồn dựng vật liệu tới `!0x18013ec50` và `!0x18027fca0`. A11-19 đo trên mặt lưới đầu ra của quy trình tạo mão.
- CrownBench không có `LICENSE` ở commit `442dfb2`. Đọc [`evaluators.py:20–73`](https://github.com/JiaminWoo/CrownBench/blob/442dfb217af9747a2a14fc4803c304a52602b126/evaluators.py#L20-L73) (dải khoảng cách và phân hai bên), [`evaluators.py:75–102`](https://github.com/JiaminWoo/CrownBench/blob/442dfb217af9747a2a14fc4803c304a52602b126/evaluators.py#L75-L102) (bờ tới mặt) và [`evaluators.py:111–151`](https://github.com/JiaminWoo/CrownBench/blob/442dfb217af9747a2a14fc4803c304a52602b126/evaluators.py#L111-L151) (tỷ lệ vùng tiếp xúc và mật độ cụm). `ivn/crown_eval.py` viết độc lập. Mẫu ngẫu nhiên xác định bằng seed, xác suất chọn mặt theo diện tích. Tử số là số mẫu có khoảng cách nằm trong dải hai phía, mẫu số là số mẫu trong vùng nhai theo ngưỡng khoảng cách. Lõi của mỗi cụm phải có đủ hàng xóm trong bán kính cấu hình. BFS mở rộng qua điểm lõi, gồm điểm biên, giữ điểm nhiễu riêng. Caller cung cấp từng răng bên cạnh theo tên để khỏi chia theo trục X cố định. Độ xuyên là độ sâu lớn nhất có nhân chứng từ hai chiều, dùng branch-and-bound của `ivn.crown`. Lòng Ti-base kín giữ pháp tuyến hướng vào khoang để phép thử có dấu xác định đúng phần vật liệu.
- `margin_seal_gap_mm` lấy trung bình và max khoảng cách từ các điểm bờ tham chiếu tới tam giác của vùng cổ do caller chọn. Cờ giới hạn dùng max. `audit_wall_thickness` lấy min khoảng cách từ các mẫu mặt trong đến bao ngoài kín và từ chối điểm nằm ngoài bao. Chọn cặp vùng tương ứng và bỏ vành lỗ mở trước khi đo. Benchmark Ti-base cũng in `builder_wall_mm` đo từ trường SDF của bộ dựng, có thể dùng công thức hình học khác phép đo khoảng cách thấp nhất này.
- `ivn/geom/geometry.py` đã từ chối đo bề rộng khi dải xương cắt biên FOV. `ivn/sinus.py` kiểm đường đo theo trục. Hồ sơ BSR R-C mô tả phát hiện thô 1,4 mm và phân đoạn răng cục bộ 0,3 mm. Transfer matrix H03 ghi RBH/xoang ở L0. Phần rà soát BSR này chưa xác lập quy tắc kiểm mặt vỏ ổ nhổ, chạm biên toàn mask hay p95 có hướng để áp vào A11-19.
- dentistry-implant-planner `4934dc0` (MIT) quy đổi xám sang tỷ lệ mô và ghi nhận mào có thể thiếu nắp vỏ. Mã nguồn dò mào từ phía thân răng, phân biệt bề mặt xương với crossing vỏ và từ chối bề rộng khi thiếu hai bản vỏ. [`dentistry/ridge.py:11–25, 92–145, 165–224, 261–282, 385–422`](https://github.com/gomesgustavoo/dentistry-implant-planner/blob/4934dc0fb615d4d3c7416fb01dbc3719d5a8d963/dentistry/ridge.py#L92-L145). `audit_extraction_socket` dùng mask vỏ độc lập cùng lưới. Từ phía thân răng, mỗi cột phải gặp một dải xương đủ dài. Chỉ tìm bằng chứng vỏ quanh điểm vào dải xương, và so độ sâu tâm với trung vị các cột ở vành ngoài. Cờ nghi ngờ dựa trên độ phủ, vỏ vùng tâm và độ lõm. `audit_sinus_fov` kiểm sáu mặt lưới thu nhận. Kết quả chạm biên khiến `require_untruncated` từ chối đo chiều cao/RBH từ mask ấy.
- Dùng đúng chiều sai số mà nguồn OSS mô tả. Với mỗi voxel bề mặt tham chiếu, vị trí nằm trong prediction có sai số 0. Vị trí lọt khỏi prediction đo tới voxel foreground gần nhất trong mm. Tính p95 và max riêng cho mỗi cấu trúc; không chép prior lâm sàng hoặc ước lượng sai số từ một mask đơn. Các mặt bị FOV cắt không đủ điều kiện làm sai số biên. [`dentistry/metrics.py:178–216`](https://github.com/gomesgustavoo/dentistry-implant-planner/blob/4934dc0fb615d4d3c7416fb01dbc3719d5a8d963/dentistry/metrics.py#L178-L216), [`dentistry/plan_safety.py:44–83, 130–174`](https://github.com/gomesgustavoo/dentistry-implant-planner/blob/4934dc0fb615d4d3c7416fb01dbc3719d5a8d963/dentistry/plan_safety.py#L44-L83).

## Phantom đối chiếu giải tích

| Phép đo | Đáp án giải tích | Kết quả kiểm thử |
|---|---:|---:|
| Tỷ lệ tiếp xúc, 3/5 mẫu nằm trong dải | 0,6 | 0,6 |
| Ba đám mẫu, một đám chỉ có một điểm | 2 cụm, 1 điểm nhiễu | 2 cụm, 1 điểm nhiễu |
| Hộp lân cận nằm gọn trong hộp mão | sâu nhất 0,5 mm | 0,5 mm |
| Bờ tới mặt phẳng đáy hộp | TB 0,3 mm, max 0,4 mm | TB 0,3 mm, max 0,4 mm |
| Hai lớp cầu bán kính 3,0 và 2,4 mm | 0,6 mm | trong khoảng 0,600 ± 0,006 mm với lưới tam giác |
| Lõm hình hộp, mất 9 trong 29 cột có nắp vỏ | phủ 20/29, tâm lõm 3 mm | phủ 20/29, tâm lõm 3 mm |
| Mask xoang cắt hai mặt lưới | `k_min`, `i_max` | `k_min`, `i_max`; từ chối chiều cao |
| Mất lớp biên rộng 1 voxel dọc k, khoảng cách k = 2,5 mm | inward p95 2,5 mm, chiều ngược 0 mm | 2,5 mm và 0 mm |
| Một góc bị hụt, chiếm dưới 5% bề mặt | inward p95 0 mm, max 1 mm | 0 mm và 1 mm |

Trong benchmark synthetic, bộ dựng SDF sinh 355.046 mặt và đo thành 1,30 mm. Với seed 19, tỷ lệ khớp cắn là 4/25, mỗi vùng đối kháng và kế cận có 1 cụm. Khe bờ TB/max là 0,0325/0,0389 mm. Xoang chạm `k_min`, p95 kênh bị hụt là 1,0 mm và ổ mô phỏng thiếu vỏ có độ lõm tâm 2,5 mm. Những trị số này dùng để kiểm đường chạy, còn bảng trên đối chiếu với đáp án giải tích.

## Chạy benchmark

```text
.venv/bin/python -m pytest -q -n 2 tests/test_crown_eval.py tests/test_bone_audit.py tests/test_crown_tibase.py
.venv/bin/python scripts/check_portability.py
.venv/bin/python scripts/bench_a11_19_oss_eval.py --research-only --synthetic
.venv/bin/python scripts/bench_a11_19_oss_eval.py --research-only
```

Lệnh cuối đọc `real_lower` và `real_upper` từ `outputs/demo_bundles/`. Có thể chỉ định một thư mục bundle tương ứng bằng `--bundle-root` hoặc `IMPLANTVN_DEMO_BUNDLE_DIR`. Script xác minh manifest và dùng `volume_affine_lps` với `seg.npz`. Để đo đủ, cần các mảng bổ sung trong `a11_19_inputs.npz` của từng bundle:

- `frame` là chuỗi scalar `CBCT_LPS` và `volume_affine_lps` phải khớp lưới thu nhận. `crown_*` và `tibase_*` gồm `*_vertices_lps`, `*_faces`, cùng `tibase_axis_lps` và `tibase_origin_lps` để dựng mão. Benchmark dùng bộ dựng SDF với khe nghiên cứu 0,05 mm và kênh vít tắt.
- Cặp mảng `opposing_*` và ít nhất một cặp `mesial_*`/`distal_*` là các lưới kín hướng ngoài, lấy từ bối cảnh IOS đã đăng ký ở cùng tư thế khớp cắn. `reference_margin_lps` là bờ tham chiếu trong cùng tư thế, dùng để chọn dải cổ từ lưới mão vừa dựng.
- `mask__cortical_bone`, `socket_site_lps`, `socket_apical_axis_lps` cung cấp mask vỏ và trục site. `mask__sinus_left`/`mask__sinus_right` dùng khi seg chưa có nhãn xoang. `ref__<structure>` là mask tham chiếu độc lập tương ứng với nhãn `mask__<structure>`. Các mask bool dùng thứ tự `[k, j, i]`. Đầu ra chỉ gồm số tổng hợp theo bí danh ca.

Chưa xác nhận `real_lower` và `real_upper` trùng với mẫu công khai. Repo đánh dấu chúng là mẫu ẩn danh dùng nội bộ. Không có số đo trên hai bundle trong lần bàn giao này. DentalSegmentator hiện xuất xương, răng và ống thần kinh. Nhãn xoang, mask vỏ mào, mốc site, tham chiếu độc lập và bối cảnh cắn cần có từ nguồn riêng để có phép đo tương ứng. [Danh mục mẫu của Blue Sky Bio](https://www.blueskybio.digital/sampledata).

Độ phủ lấy mẫu chi phối tỷ lệ, cụm và giá trị thành thấp nhất quan sát được. Cờ ổ nhổ dựa trên bằng chứng mask và phụ thuộc vị trí/trục, độ phân giải và cửa sổ thăm dò. Nhãn xoang nằm lọt trong FOV vẫn có thể thiếu phân đoạn ở biên giải phẫu. p95 là thống kê theo cấu trúc, có thể bỏ qua một sai số cục bộ hiếm. Phép thử chưa đo độ đúng lâm sàng, đối chiếu tốc độ BSR hoặc chạy Slicer/Windows.
