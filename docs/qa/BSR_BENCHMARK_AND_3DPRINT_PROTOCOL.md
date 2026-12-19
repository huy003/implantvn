# Quy trình Đối chiếu Song song Blue Sky Plan & Kiểm định Máng In 3D Thực nghiệm
## Side-by-Side Blue Sky Plan (BSR) Technical Benchmark & Physical 3D-Print Verification Protocol (`S3-BENCH-1` · DoD #11 & DoD #12)

> **Head-to-head technical benchmark on paired dataset — NOT regulatory clinical equivalence certification.**
>
> **RESEARCH ONLY — NOT FOR CLINICAL USE.** Mọi phép đo mang nhãn `evidence_tier: ESTIMATED` · `draft_ai` · **cần bác sĩ xác nhận**. Tuyệt đối không đưa dữ liệu định danh bệnh nhân (PHI) hoặc đường dẫn máy trạm vào báo cáo JSON/Markdown, git, hay hội thoại AI.

---

## 1. Phạm vi & Lộ trình Thực thi (Scope & Stage Schedule)

| Giai đoạn (Stage) | Hạng mục nghiệm thu (DoD) | Mục tiêu kiểm chứng khách quan (Objective Verification Goal) | Công cụ chuẩn (Tooling) |
|---|---|---|---|
| **Stage 3** (`22–25/12/2026`) | **DoD #11** — Digital Head-to-Head Benchmark | Đo đối đầu **DIBIX Implant** với **Blue Sky Plan (BSR)** trên **cùng một cặp dữ liệu CBCT + IOS**: sai lệch tư thế implant 3D, sai lệch bề mặt lưới STL máng hướng dẫn, thời gian từng bước (báo cáo trung thực cả bước chậm hơn `ratio < 1.0`), cảnh báo QC và độ rõ báo cáo PDF. | `scripts/benchmark_vs_bsr.py` (`--dibix-stl`, `--bsr-stl`, `--dibix-plan`, `--bsr-plan`, `--timings`) |
| **Stage 5** (`01/2027`) | **DoD #12** — Physical 3D-Print & Dental Cast Fit | In nhựa sinh học máng hướng dẫn từ STL xuất ra, đo thước kẹp điện tử / dưỡng trụ (`pin gauge`) / quét quang học và thử độ khít thụ động trên mẫu hàm thạch cao / mẫu in của labo nha khoa Việt Nam. | `scripts/benchmark_vs_bsr.py` (`--physical-log`) |

---

## 2. Quy tắc Cặp Dữ liệu & Kiểm tra Hệ Tọa độ Mù (Paired Dataset & Blinded `LPS`/`RAS` Frame Gate — DoD #11)

Không bao giờ tuyên bố tương đương hay vượt trội so với Blue Sky Plan nếu không có số đo định lượng trên **chính xác cùng một bộ dữ liệu đầu vào**.

### 2.1 Luật khóa cặp dữ liệu đầu vào (Exact Same-Case Pairing Rules)
1. **Cùng chuỗi CBCT DICOM & cùng tệp IOS STL gốc:**
   - Cả DIBIX Implant và Blue Sky Plan phải nạp **cùng một thư mục DICOM CBCT** (khớp kích thước lưới voxel, `PixelSpacing`, `SliceThickness`, `SHA-256`) và **cùng một tệp `.stl` quét trong miệng (IOS)** chưa qua cắt tỉa hay dời gốc tọa độ bên ngoài.
   - Bắt buộc chạy trên 2 bộ ca mẫu kỹ thuật nội bộ (`real_lower`, `real_upper` tại chỗ qua biến môi trường máy trạm) và các ca đơn răng đại diện đã ẩn danh hoàn toàn tại máy phòng khám (`R46` ống thần kinh hàm dưới, `R16` xoang hàm trên).
2. **Mã định danh giả danh sạch PHI (`Pseudonymous ID`) & Khóa cặp nguồn độc lập:**
   - Đặt nhãn ca theo mẫu `BENCH-LOWER-01`, `BENCH-UPPER-01`, `BENCH-R46-01`, `BENCH-R16-01`.
   - Công cụ `scripts/benchmark_vs_bsr.py` tự động chạy `ivn.phi_f06_guard` đệ quy trên toàn bộ dữ liệu đầu vào (kể cả cột phụ CSV và metadata lồng trong JSON), từ chối symlink trên cả đầu vào lẫn đầu ra, ghi mã băm `SHA-256` của tệp từ cùng một bản chụp (`snapshot`) đã đọc, và chặn ghi đè lên bất kỳ tệp đầu vào nào (xuất cặp JSON/Markdown có sao lưu và rollback nguyên tử).
   - **Tách biệt định danh nguồn vs hash tệp xuất:** `dataset_pairing` đối chiếu riêng `image.volume_sha256` (CBCT), `ios_sha256` (IOS), `dataset_id`, `case_id` và hình học ảnh giữa hai kế hoạch (hai tệp JSON xuất có thể khác byte hợp lệ), đồng thời từ chối tự so sánh cùng một tệp. Trạng thái ghép cặp được ghi rõ: `INDEPENDENTLY_VERIFIED` (khớp cả CBCT + IOS `SHA-256`), `OPERATOR_ATTESTED` (cờ `--pairing-attestation operator_attested` khi không có mâu thuẫn), hoặc `UNAVAILABLE`. Các lượt chạy tổng hợp (`--synthetic`) hoặc thiếu mục DoD #11 được phân tách rõ trong `evidence_classification` và dòng disclaimer riêng (không gắn nhãn "paired dataset" cho báo cáo chỉ có kiểm định in 3D `--physical-log`).

### 2.2 Kiểm chứng hệ tọa độ mù `CBCT_LPS` vs `RAS` trước khi so sánh (Blinded Coordinate Frame Check)
- **Khung tọa độ chuẩn của DIBIX Implant:** `CBCT_LPS` (đơn vị `mm`, hệ tay phải `det(R) = +1`). Trong khi đó, 3D Slicer dùng `RAS` bên trong (`x_LPS = -x_RAS`, `y_LPS = -y_RAS`, `z_LPS = +z_RAS` qua `ivn.frames`), và Blue Sky Plan chỉ xuất STL khớp khung CT khi xuất theo hệ tọa độ CT gốc (cùng khung DICOM `LPS`; cần xác nhận lại tùy chọn xuất cụ thể trên phiên bản Blue Sky Plan đang chạy).
- **3 bước kiểm tra bắt buộc trước khi chạy đối chiếu:**
  1. **3 điểm mốc giải phẫu bất đối xứng (3 Asymmetric Fiducials):** Chọn 3 đỉnh múi răng không đối xứng qua đường giữa (ví dụ: đỉnh múi ngoài gần răng cối lớn phải, rìa cắn răng cửa giữa, đỉnh múi răng nanh trái). Kiểm tra khoảng cách từng điểm giữa khung xuất DIBIX và khung xuất BSR `< 0.05 mm`. Nếu lệch dấu trục `X, Y` (xoay `180°` quanh `Z`), dữ liệu đang lệch `LPS ↔ RAS` — phải khai báo rõ `"coordinate_frame": "RAS"` trong JSON kế hoạch (để chuyển đổi chuẩn qua `ivn.frames.ras_to_lps_points`) hoặc xuất lại đúng khung `CBCT_LPS`.
  2. **Chống lật gương trái/phải (`det(R) = +1`):** Kiểm tra ma trận biến đổi cứng bằng `ivn.frames.assert_rigid`; tuyệt đối từ chối mọi phép biến đổi phản chiếu `det(R) = -1`.
  3. **Cấm dùng ICP hậu kỳ để che sai số đăng ký (No Post-Hoc ICP Realignment):** `compare_guide_meshes` và `compare_implant_poses` đo trực tiếp trong khung `CBCT_LPS` chung mà **không** chạy ICP khớp lại hai máng STL, nhằm phản ánh trung thực cả sai lệch từ bước đăng ký `CBCT–IOS`.

---

## 3. Bảng Chỉ số Đo lường Đối đầu Kỹ thuật số (Stage 3 Digital Benchmark Metrics — DoD #11)

Ghi nhận đầy đủ bảng dưới đây cho từng ca đối chiếu (không bỏ trống bước chậm hơn):

| Nhóm đánh giá (Category) | Chỉ số đo lường cụ thể (Exact Metric) | Đơn vị (Unit) | DIBIX Implant | Blue Sky Plan (BSR) | Chênh lệch / Tỷ số (`Delta` / `Ratio`) | Nguồn đo (Source) |
|---|---|---|---:|---:|---:|---|
| **1. Đăng ký CBCT–IOS** (`CBCT-IOS Registration`) | Thời gian thực thi bước đăng ký (`Wall time`) | `s` | | | `t_BSR / t_DIBIX` | `timings.csv` |
| | Số thao tác nhấp chuột / chấm điểm mốc (`UX clicks`) | `clicks` | | | `clicks_DIBIX - clicks_BSR` | Nhật ký thao tác |
| | Sai số khớp bề mặt vùng thân răng (`Crown-ROI RMS`) | `mm` | | | `RMS_DIBIX - RMS_BSR` | Panel Đăng ký / QC |
| **2. Đặt Implant & UX** (`Implant Placement & UX`) | Thời gian đặt & tinh chỉnh tư thế implant (`Wall time`) | `s` | | | `t_BSR / t_DIBIX` | `timings.csv` |
| | Số lần nhấp chuột / kéo trục (`Placement UX clicks`) | `clicks` | | | `clicks_DIBIX - clicks_BSR` | Nhật ký thao tác |
| | Độ lệch tâm cổ implant 3D (`3D Platform Entry Delta`) | `mm` | — | Tham chiếu | `entry_deviation_mm` | `compare_implant_poses` |
| | Độ lệch tâm chóp implant 3D (`3D Apex Delta`) | `mm` | — | Tham chiếu | `apex_deviation_mm` | `compare_implant_poses` |
| | Độ lệch góc trục 3D (`Angular Axis Deviation`) | `deg` | — | Tham chiếu | `angular_deviation_deg` | `compare_implant_poses` |
| | Độ lệch chiều sâu dọc trục (`Axial Depth Delta`) | `mm` | — | Tham chiếu | `depth_delta_mm` | `compare_implant_poses` |
| | Khớp kích thước danh mục (`Diameter Ø & Length L Match`) | `PASS/MISMATCH` | | | `diameter_match`, `length_match` (tách riêng `catalog_length_mm` và `geometric_length_mm`, ghi `length_match_basis`) | `compare_implant_poses` |
| **3. Dựng Máng CAD & Hình học STL** (`Guide CAD & STL Geometry`) | Thời gian dựng máng & đục lỗ / cửa sổ (`Guide CAD time`) | `s` | | | `t_BSR / t_DIBIX` | `timings.csv` |
| | Tính đa tạp kín & tự giao (`Closed Manifold & Self-Int`) | `bool / count` | | | `is_closed_manifold`, `si == 0` | `ivn.mesh_qc` |
| | Số lượng tam giác lưới (`STL Face Count`) | `faces` | | | `face_count_delta` | `compare_guide_meshes` |
| | Khoảng cách bề mặt đối xứng (`Mean` / `RMS` — `ESTIMATED`) | `mm` | — | Tham chiếu | `mean_mm`, `rms_mm` | Exact AABB BVH (`0.20 mm` source) |
| | Phân vị cao & cực đại lấy mẫu (`P95` / `P99` / `Hausdorff Max sampled` + cận trên sai số) | `mm` | — | Tham chiếu | `p95_mm`, `p99_mm`, `hausdorff_max_mm`, `hausdorff_exact_upper_bound_mm` (`subdivision_cap=256`, báo cáo `actual_max_subedge_mm`) | `compare_guide_meshes` |
| | Sai lệch trục & bán kính lỗ ống dẫn (`Sleeve Bore Axis / R`) | `deg / mm` | | | `axis_angle_deg`, `radius_delta_mm` | `compare_guide_meshes` |
| **4. Cảnh báo An toàn & QC** (`Safety & QC Warnings`) | Cảnh báo ống thần kinh / xoang / chân răng kề / vách xương | `status` | | | So sánh tính bảo thủ & `UNKNOWN` | Bảng QC ghế nha |
| | Kiểm tra va chạm mũi khoan – tay khoan – độ rơ ống dẫn | `status` | | | Đối chiếu cảnh báo cơ học | `DrillProtocolPanel` |
| **5. Báo cáo PDF Lâm sàng** (`Chairside PDF Report`) | Thời gian xuất PDF & độ rõ thuật ngữ tiếng Việt, bảng khoan, tuân thủ nhãn `ESTIMATED` + F06 giá trị xám định tính (không HU/D1–D4) | `s` / `1–5` | | | Đánh giá mù của bác sĩ | Báo cáo PDF xuất ra |

### Lệnh chạy chuẩn Stage 3 (CLI Example — Zero Host Paths)

```bash
python scripts/benchmark_vs_bsr.py \
  --case-label BENCH-R46-01 \
  --dibix-stl outputs/bench/r46/dibix_guide.stl \
  --bsr-stl outputs/bench/r46/bsr_guide.stl \
  --dibix-plan outputs/bench/r46/dibix_plan.json \
  --bsr-plan outputs/bench/r46/bsr_plan.json \
  --timings outputs/bench/r46/timings.csv \
  --out-json outputs/bench/r46/benchmark_report.json \
  --out-md outputs/bench/r46/benchmark_report.md
```

---

## 4. Quy trình In 3D Thực nghiệm & Thử Khít Mẫu Hàm (Stage 5 Physical 3D-Print Protocol — DoD #12)

### 4.1 Thông số máy in Resin & định hướng cắt lớp (Slicing & Build Orientation)
1. **Vật liệu & Chiều dày lớp in (`Layer Height`):**
   - Dùng nhựa in máng phẫu thuật tương hợp sinh học (SLA / DLP / MSLA Class I/IIa theo IFU hãng nhựa).
   - Chiều dày lớp in tiêu chuẩn: **`50 µm` (`0.05 mm`)** (cho phép `25–50 µm` khi kiểm định độ chính xác cao; ghi rõ mã máy in, lô nhựa và `layer_height_um` vào sổ labo).
2. **Góc nghiêng đặt máng & Chân chống (`Support Placement Rules`):**
   - Đặt nghiêng máng **`30°–45°`**, hướng **mặt lòng máng (`intaglio` tựa răng/niêm mạc) quay ra xa bàn in / ngược hướng gắn chân chống** (tránh đọng nhựa thừa trên mặt tựa; xác minh chiều trục `+Z` trong phần mềm cắt lớp máy in đang dùng) và tuyệt đối **CẤM đặt chân chống (`support`) bên trong mặt lòng máng, lòng lỗ ống dẫn (`sleeve bore`) hoặc mép cửa sổ kiểm tra (`inspection window`)**.
   - Không xếp máng chồng lên rãnh xước FEP/vat cũ; giữ khoảng cách tối thiểu `>= 5 mm` từ mép bàn in.

### 4.2 Rửa cồn, Chiếu đèn UV Hậu xử lý & Kiểm soát Co ngót (Wash, Post-Cure & Shrinkage Control)
1. **Rửa IPA (`IPA Wash`):** Tuân thủ đúng thời gian ngâm/rửa siêu âm hoặc khuấy từ theo IFU của hãng nhựa (thường `2 × 3–5 phút` IPA `>= 96%`). **Không ngâm cồn quá thời gian IFU** vì nhựa trương nở làm sai lệch đường kính lòng lỗ sleeve và gây cong vênh nhịp cung hàm.
2. **Sấy khô & Chiếu UV nhiệt (`Thermal UV Post-Cure`):** Thổi khô hoàn toàn cồn IPA trong lòng lỗ sleeve trước khi đưa vào buồng UV đúng bước sóng (`385 nm` hoặc `405 nm`) và nhiệt độ/thời gian theo IFU.
3. **Ổn định nhiệt trước khi đo (`Thermal Stabilization`):** Để máng nguội tự nhiên về nhiệt độ phòng tối thiểu **`30 phút`** sau chiếu UV trước khi đo thước kẹp hoặc ép ống sleeve kim loại.

### 4.3 Đo Thước kẹp / Dưỡng trụ Lỗ Sleeve & Thử Ép Sleeve (`Sleeve Bore Caliper & Press-Fit Test`)
1. **Đo đường kính trong lỗ in (`Printed Bore Inner Diameter — ID`) TRƯỚC khi gắn sleeve kim loại:**
   - Dùng thước kẹp điện tử độ chia `0.01 mm` đã hiệu chuẩn (hoặc bộ dưỡng trụ chuẩn `pin gauge` bước `0.02 mm`) đo đường kính lòng lỗ theo **2 phương vuông góc `ID_X` và `ID_Y`** tại vùng giữa chiều cao cổ máng:
     - Đường kính đo trung bình: `measured_bore_id_mm = 0.5 * (ID_X + ID_Y)` (cả `nominal_bore_id_mm` lẫn `measured_bore_id_mm` phải dương `> 0` và đi theo cặp đầy đủ khi khai báo).
     - Sai số đường kính lỗ in: `bore_id_error_mm = measured_bore_id_mm - nominal_bore_id_mm`. Khi cung cấp đồng thời cả `bore_id_error_mm` trực tiếp lẫn cặp `(nominal, measured)`, hệ thống kiểm tra tính nhất quán và áp dụng ngưỡng cho **cả hai** giá trị (báo cáo độ lớn bảo thủ lớn hơn; ngưỡng tạm thời `ESTIMATED`, chưa xác minh lâm sàng/IFU: **`|bore_id_error_mm| <= 0.10 mm`** theo đường kính, tức `±0.05 mm` theo bán kính — chặt hơn `max_sleeve_bore_radial_error_mm = 0.06 mm` trong `config/presets/guide_shrinkage_qc_ivn.json`).
     - Độ méo bầu dục (`bore_ovality_mm = |ID_X - ID_Y|`): ngưỡng kiểm định kỹ thuật tạm thời `ESTIMATED` **`<= 0.05 mm`** (khớp `config/presets/guide_shrinkage_qc_ivn.json`).
2. **Thử lắp ống dẫn kim loại (`Metal Sleeve Press-Fit & Retention`):**
   - Ấn ống sleeve kim loại chính hãng vào lỗ cổ máng: ống phải xuống hết gờ chặn (`lip`) êm, **không nứt trắng thành cổ nhựa**, **không rơ dọc trục**, và **không xoay trơn tự do** khi tác dụng lực xoắn ngón tay / chìa dẫn khoan (`sleeve_press_fit: PASS`, hoặc mô-men giữ `sleeve_torque_ncm >= 5.0 N·cm` — ngưỡng QA tạm thời `ESTIMATED`, không phải chuẩn BSR/lâm sàng).

### 4.4 Thử Khít Thụ động, Cửa sổ Kiểm tra & Độ Bập bênh trên Mẫu Hàm (`Cast Seating, Window & Rocking Check`)
1. **Độ lắp thụ động (`Passive Seating`):** Đặt máng lên mẫu hàm thạch cao chuẩn (hoặc mẫu hàm in đã hiệu chuẩn kích thước) chỉ bằng lực ấn nhẹ đầu ngón tay — **cấm mài chỉnh lòng máng** trước khi chấm điểm nghiệm thu (`passive_seating: PASS / FAIL`).
2. **Kiểm tra qua cửa sổ quan sát (`Inspection Window Check`):** Quan sát toàn bộ các cửa sổ kiểm tra đỉnh múi răng bằng mắt lúp và đầu thám trâm nha khoa; khe hở giữa lòng máng và đỉnh múi răng phải **`< 0.10 mm`** (thám trâm không lọt khe hở — `inspection_window: PASS / FAIL`).
3. **Thử bập bênh đa điểm (`Multi-Point Rocking Test`):** Ấn luân phiên ngón tay lên đầu gần nhất (`mesial`), đầu xa nhất (`distal`) và răng tựa bên đối diện (`contralateral`); máng phải đứng vững tuyệt đối, **không bập bênh quanh điểm tựa** (`rocking: PASS / FAIL`).
4. **Quét quang học đối chiếu ngược (Tùy chọn khuyến nghị — `Optical Scan Back-Comparison`):** Quét máng đã in bằng máy scan bàn labo / IOS và chồng khớp về STL thiết kế CAD: ghi `optical_scan_rms_mm` (**`<= 0.15 mm`**) và `optical_scan_p95_mm` (**`<= 0.25 mm`**).

### 4.5 Vòng lặp Hiệu chuẩn Độ bù cho Labo Nha khoa Việt Nam (`VN Dental Lab Calibration Offset Loop`)

Mỗi tổ hợp `(Máy in 3D, Lô nhựa Guide Resin, Chiều dày lớp in)` tại các labo Việt Nam có độ co ngót quang học và độ nở biên chiếu sáng (`XY cure bleed`) khác nhau. Thực hiện hiệu chuẩn khép kín theo 3 bước (tuân thủ Luật cứng #6 — cấu hình minh bạch tại `config/presets/`, không sửa số cứng trong mã nguồn):

| Hiện tượng đo được trên mẫu thử (Observed Physical Symptom) | Tham số Preset cần tinh chỉnh (`config/presets/`) | Giá trị gốc quan sát từ BSR (`bsr_observed` Baseline) | Hướng điều chỉnh mỗi bước lặp (`Step Adjustment`) | Điều kiện khóa hồ sơ Labo (`Lock-In Gate`) |
|---|---|---|---|---|
| Lỗ gắn sleeve quá chật / nứt cổ nhựa (`bore_id_error_mm < -0.05 mm`) | `guide.tube_gap_g_mm` (khe hở đường kính lỗ sleeve) | `0.20 mm` (`GuideTubeDistance`, L3 giá trị / `+0x578` `[S]`) | Tăng `+0.02` đến `+0.04 mm` (`ESTIMATED`) | In thanh coupon 3 lỗ (`-0.04`, `0.00`, `+0.04 mm` quanh mốc hiện tại); chọn mức có `|bore_id_error_mm| <= 0.04 mm` & sleeve giữ chặt không nứt. |
| Lỗ gắn sleeve lỏng / sleeve xoay trơn (`bore_id_error_mm > +0.05 mm`) | `guide.tube_gap_g_mm` | `0.20 mm` (`GuideTubeDistance`, L3 giá trị / `+0x578` `[S]`) | Giảm `-0.02` đến `-0.04 mm` (`ESTIMATED`) | Như trên; xác nhận lại trên `3` máng in liên tiếp đạt `PASS`. |
| Máng kích cứng, không xuống hết đỉnh múi ở cửa sổ kiểm tra (`passive_seating = FAIL`) | `guide.offset_mm` (khe hở lòng máng tựa răng) | `0.20 mm` (`SurgicalGuideOffset`, L3, chế độ máng implant `+0x199 == 0`) | Tăng `+0.02` đến `+0.05 mm` (miền thử gợi ý `ESTIMATED`: `0.18–0.28 mm`) | Thử trên cả mẫu hàm dưới (`real_lower`) và hàm trên (`real_upper`): xuống khít thụ động `100%` cửa sổ, `0` bập bênh. |
| Máng xuống dễ nhưng bập bênh nhẹ / rơ ngang (`rocking = FAIL` dù cửa sổ sát) | `guide.offset_mm` + kiểm tra vùng lẹm `guide.hug.undercut_weight` (L3 tham số, công thức L2) | `0.20 mm` (`SurgicalGuideOffset`, L3) | Giảm `-0.02` đến `-0.04 mm` (`ESTIMATED`, kèm kiểm tra độ vênh sấy UV) | Đạt `3` lần in liên tiếp `passive_seating = PASS` và `rocking = PASS`. |

---

## 5. Mẫu Tệp CSV Đầu vào cho `scripts/benchmark_vs_bsr.py` (Ready-to-Use CSV Templates)

### 5.1 Mẫu `timings.csv` (DoD #11 — Số liệu minh họa định dạng, KHÔNG phải kết quả đo thực tế; không bao giờ ẩn bước chậm hơn)

```csv
step,dibix_seconds,bsr_seconds,notes
cbct_ios_registration,14.2,22.5,auto_init_plus_icp
implant_placement_r46,18.0,16.5,manual_fine_tilt
surgical_guide_cad,24.8,19.0,boolean_window_and_bore
chairside_pdf_export,3.1,8.4,vietnamese_drill_sheet
```

### 5.2 Mẫu `physical_fit_log.csv` (DoD #12 — Số liệu minh họa định dạng, KHÔNG phải kết quả đo thực tế; Fail-Closed Verification)

```csv
sample_id,passive_seating,rocking,inspection_window,sleeve_press_fit,sleeve_torque_ncm,nominal_bore_id_mm,measured_bore_id_mm,bore_ovality_mm,optical_scan_rms_mm,optical_scan_p95_mm
GUIDE-R46-PRINT01,PASS,PASS,PASS,PASS,6.5,5.00,5.03,0.02,0.08,0.16
GUIDE-R16-PRINT01,PASS,PASS,PASS,PASS,6.2,5.00,4.97,0.03,0.09,0.18
```

### Lệnh chạy nghiệm thu trọn bộ DoD #11 + DoD #12

```bash
python scripts/benchmark_vs_bsr.py \
  --case-label BENCH-STAGE5-R46 \
  --dibix-stl outputs/bench/r46/dibix_guide.stl \
  --bsr-stl outputs/bench/r46/bsr_guide.stl \
  --dibix-plan outputs/bench/r46/dibix_plan.json \
  --bsr-plan outputs/bench/r46/bsr_plan.json \
  --timings outputs/bench/r46/timings.csv \
  --physical-log outputs/bench/r46/physical_fit_log.csv \
  --out-json outputs/bench/r46/full_verification.json \
  --out-md outputs/bench/r46/full_verification.md
```
