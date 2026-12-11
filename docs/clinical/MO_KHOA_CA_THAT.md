# Mở khóa ca thật (real_lower, real_upper) ở Bước 4–9: danh sách cần bác sĩ cung cấp

Phiên bản: A11-11, 11/12/2026. Nhãn: NỘI BỘ, NGHIÊN CỨU, KHÔNG DÙNG LÂM SÀNG. Mọi giá trị ở cột "Đề xuất" là
**ĐỀ XUẤT — cần bác sĩ duyệt**, không phải sự thật lâm sàng. Bản máy đọc: `config/presets/real_case_unlock_TEMPLATE.json`
(không loader nào nạp file này).

## 0a. Cập nhật A11-14 (11/12/2026): khóa theo dữ liệu

Khóa cứng Bước 4–9 đã được thay bằng danh sách THIẾU tính từ dữ liệu (`logic/real_unlock.py`). Bác sĩ sao chép TEMPLATE thành
`config/real_case_unlock.local.json` (gitignored; đổi đường dẫn bằng `IVN_REAL_UNLOCK_FILE`), đổi `preset_source` thành
`REAL_CASE_UNLOCK_APPROVED`, rồi điền cho từng ngưỡng `approved_value` + `approved_at` (`approved_by` không bắt buộc, mặc định `BAC-SI-TAI-MAY` — Huy 11/12 bỏ yêu cầu mã bác sĩ)
(ISO). Thiếu một trong ba, hoặc chỉ có `proposed`, thì ngưỡng KHÔNG tính. Catalog implant thật: `config/catalogs/real_catalog.local.json`
(`IVN_REAL_CATALOG_FILE`); bảng giá: `config/real_price_list.local.json` (`IVN_REAL_PRICE_FILE`). Mốc L8 (nền/trục implant) nhập ở Bước 5.
Các mục §0.1 và §1 bên dưới mô tả trạng thái TRƯỚC A11-14.

## 0. Kết luận trước cho người chuyển tài liệu

1. Chỉ có cấu hình thì **chưa mở được** Bước 5–9 của ca thật. Khóa Bước 5–9 là chuỗi cố định trong
   `real_sample.py:148-154` và được trả về nguyên văn bởi `shell_logic.py:116`; không có cờ nào gỡ khóa. Ngoài ra Bước 7
   của ca thật bị tắt trong UI (`ui/implant_edit.py:149`), tạo ứng viên cho ca thật chưa được nối, Bước 9 chặn xuất PDF
   (`shell_logic.py:216`). Đây là việc code (WP sau), cần các giá trị dưới đây làm đầu vào.
2. **Bước 4 đã có thể chạy ngay trên ca thật**: khi panel đăng ký gắn vào, khóa Bước 4 được bỏ qua
   (`shell_logic.py:112-115`), bộ ngưỡng nạp từ `config/presets/registration_bsr_observed.json` (`reg_step.py:35-54`).
   Chữ "8 ngưỡng cổng ... chưa có" trong `real_sample.py:145-147` đã lỗi thời. Bác sĩ cần đặt mốc và **duyệt/sửa 8 ngưỡng** đó,
   vì phần `ivn_parameters` của preset ghi rõ "chưa kiểm chứng lâm sàng".
3. Con số "khoảng 8": 8 là đúng cho cổng đăng ký (Bước 4). Toàn đường Bước 3–9 cần **29 giá trị** (xem §3), trong đó
   **23 có đề xuất kèm nguồn** (nhiều giá trị chỉ là "giữ preset/test hiện tại"), **6 bác sĩ/hãng phải tự cho** (T12, T13, T17, T18, T24, T26); T12-T14 và T27 chỉ cần cho hàm trên, T21-T22 chỉ khi >1 implant.
4. Cổng tuân thủ: ca thật không có chữ ký bác sĩ nào trong `config/reviewers.json` (chỉ `SYNTHETIC-REVIEWER-1`);
   cần danh sách mã bác sĩ thật trên máy trạm trước khi duyệt bước (`WorkflowGate`, `assert_human_clinician`).

## 1. Từng bước: cái gì khóa, cái gì mở

| Bước | Đang chặn bởi (file:dòng) | Điều kiện mở |
|---|---|---|
| 2 FDI | `real_sample.py:157` nếu chưa có phân đoạn; `shell_logic.py:131` (`step_precondition_message`) bắt xác nhận FDI | Chạy `python scripts/run_real_segmentation.py --case <key>`; bác sĩ chọn FDI và bấm "Xác nhận vị trí mất răng (ca thật)" (`ui/main_shell.py:368`) |
| 3 Giải phẫu | `real_sample.py:159` nếu thiếu phân đoạn | Có mask AI (`attach_segmentation`, `real_sample.py:119`); bác sĩ rà/sửa ống thần kinh (hàm dưới) hoặc xoang (hàm trên) rồi duyệt |
| 4 Đăng ký IOS-CBCT | `real_sample.py:145` (chuỗi, bị bỏ qua khi `registration_enabled`); chặn duyệt tại `shell_logic.py:65-67` nếu QC TRE/RMS/ổn định rớt | Đặt mốc (§2), chạy "Chạy khớp IOS ↔ CBCT", QC đạt, bác sĩ duyệt ngưỡng (§3 T01-T10) |
| 5 Đo xương | `real_sample.py:148`; cũng cần vị trí/trục implant (`reslice_measure_step.py:237-246` `pose()` raise "Chưa có vị trí và trục implant") | Bước 4 duyệt; `error_budget_mm`, `min_wall_mm` (T15-T16); vị trí implant; bác sĩ ký form chất lượng xương định tính (`reslice_measure_panel.py:116`); không có HU/D1-D4 |
| 6 Mão ảo | `real_sample.py:150` | Bước 2 và 4 duyệt; mốc margin + trục + mesh trụ (§2); khe xi măng, đường kính kênh vít (T17-T19) |
| 7 Ứng viên implant | `real_sample.py:151`; `ui/implant_edit.py:149,251` tắt editor ca thật; `logic/implant_edit.py:356-371` ca thật không có `error_budget/min_wall/constraints` nên số an toàn = UNKNOWN | Catalog implant thật (`config/catalogs/` chỉ có SYNTHETIC.json), SearchGrid, ngưỡng an toàn (T20-T25); cần WP nối planner |
| 8 Quyết định | `real_sample.py:152`; `ivn/decision/model.py:383` `DecisionConfig` bắt buộc `approved_by` người thật | Ràng buộc/mục tiêu đã duyệt (T26-T27), `PlanTolerance` (T28-T29); RBH hàm trên vẫn UNKNOWN (`sinus_step.py:17`, bác sĩ đo tay) |
| 9 Báo cáo | `real_sample.py:154`; `shell_logic.py:216` raise cho ca thật | Bảng giá thật còn hạn (`ivn/cost.py:90 load_price_catalog`), plan đã chốt ở Bước 8; cần WP bỏ chặn xuất PDF ca thật |

## 2. Mốc (landmark) bác sĩ phải đặt: tối thiểu

Hai ca đều cần 1 xác nhận FDI (không phải mốc). Số mốc dưới đây là **tối thiểu theo mã**, ngoài ra có chỗ ghi
"gợi ý" là khuyến nghị của tài liệu này (chưa phải yêu cầu mã).

| # | Cấu trúc | Số lượng | Nơi đặt (bước, panel, nút) | Căn cứ |
|---|---|---|---|---|
| L1 | Ống thần kinh hàm dưới (đường điểm có thứ tự, hàm dưới) | tối thiểu 2 (gợi ý 8-12, từ lỗ cằm tới lỗ hàm dưới) | Bước 3, panel "Vẽ / Sửa ống thần kinh hàm dưới", nút "Đặt điểm trên lát cắt" (`ui/canal_panel.py:60`); bán kính ống T11 | `ui/canal_panel.py:46-87`; đường cong cần >= 2 điểm (`ivn/canal.py`, `n_points`) |
| L2 | Hạt giống xoang (trong khoang khí) | 1 (chỉ real_upper) | Bước 3, panel xoang, "Đặt hạt giống trong khoang khí" (`ui/sinus_panel.py:42`) | `sinus_step.py` `_seeded_segmentation`: thiếu seed thì báo lỗi |
| L3 | Điểm mào xương để đo RBH | 1 (real_upper) | Bước 3, "Đặt điểm mào xương" (`ui/sinus_panel.py:45`) | RBH chứng nhận vẫn UNKNOWN (K11h) |
| L4 | Mốc khớp IOS | >= `min_landmark_pairs` (đề xuất 4), cách nhau (spread >= 0,1), nên trên men răng/đỉnh múi | Bước 4, "Đặt mốc khớp trên IOS" (`ui/reg_panel.py:66-70`) | `reg_step.py:fit_landmark_pairs` |
| L5 | Mốc khớp CBCT, cùng thứ tự và cùng số lượng với L4 | bằng L4 | Bước 4, "Đặt mốc khớp trên CBCT" | như trên, `_pairs` bắt cùng số điểm, không trùng |
| L6 | Mốc kiểm định IOS + CBCT (độc lập với L4/L5, để đo TRE) | >= 1 cặp (gợi ý 2-3 cặp) | Bước 4, "Đặt mốc kiểm định trên IOS/CBCT" | không có thì `heldout_tre_mm` = None và QC rớt (`reg_step.py` thêm "heldout_tre_mm") |
| L7 | Số răng tham chiếu trên cung | 1 số | Bước 4, ô "Số răng tham chiếu" (`ui/reg_panel.py:57-61`) | để trống thì QC rớt "reference_tooth_count" |
| L8 | Nền implant (platform) và trục implant | 2 điểm | Bước 5/7: **chưa có UI cho ca thật** (editor tắt, `ui/implant_edit.py:149`); với ca demo lấy từ `selected_implant` | `reslice_measure_step.py` `pose()` |
| L9 | Điểm margin quanh trụ mài (vòng) | tối thiểu 1 theo mã (`min_points=1`), gợi ý >= 6-8 quanh vòng theo thứ tự | Bước 6, panel Phục hình, combo "Điểm margin", nút "Vẽ đường viền (margin)" (`ui/prosthetic_panel.py:94,124`) | `prosthetic_step.py:270` |
| L10 | Trục trụ mài (đường 2 điểm: gốc -> hướng) | 2 | Bước 6, combo "Trục", dùng chung cho "Tạo đáy mão" và "Tạo mão trên Ti-base" (`prosthetic_panel.py:95,157`) | `axis_from_points` |
| L11 | Mesh trụ mài, mão ngoài, Ti-base (model kín) | 3 mesh, không phải mốc | Bước 6, các combo model | `prosthetic_panel.py:93,97,98` |

Tổng cho **real_lower**: L1 + L4/L5 + L6 + L7 + L8 + L9 + L10 = 2 + 8 + 2 + 1 số + 2 + 6 + 2 = 22 điểm theo mức gợi ý
(tối thiểu thuần theo mã nhỏ hơn: margin chỉ 1 điểm, tương ứng 17 điểm). **real_upper**: thay L1 bằng L2 + L3 (2 điểm) = 22 điểm.
Số bộ mốc khác loại: 10 (L1-L10), không tính L11.

Lưu ý lâm sàng cần bác sĩ trả lời: hai ca mẫu là khung hàm mất răng, nên "trụ mài" ở Bước 6 phải là răng nào hay thân scanbody/abutment nào? Mã Bước 6 giả định có mesh trụ mài; nếu không có, Bước 6 không chạy.

## 3. Ngưỡng/tham số mở (THAM_SO_MO) cần bác sĩ duyệt

Quy ước cột: **Hiện dùng** = giá trị trong test synthetic hoặc preset; **Đề xuất** = ĐỀ XUẤT — cần bác sĩ duyệt.
Đơn vị mm trừ khi ghi khác. "—" nghĩa là không có nguồn để đề xuất.

### Nhóm A. Cổng đăng ký Bước 4 (`RegistrationConfig`, `ivn/reg.py:52-84`; nạp từ `registration_bsr_observed.json` khối `ivn_parameters.registration`)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn đề xuất |
|---|---|---|---|---|---|
| T01 | `max_heldout_tre_mm` (reg.py:77) | mm | 0,5 | 0,5 | Giữ preset (ivn_parameters, chưa kiểm chứng); voxel ca thật 0,2 (lower) / 0,35 (upper) |
| T02 | `max_surface_rms_mm` (:78) | mm | 0,5 | 0,5 | Như trên |
| T03 | `min_icp_fitness` (:79) | tỉ lệ | 0,4 | 0,4 | Như trên |
| T04 | `max_landmark_drift_mm` (:80) | mm | 2,5 | 2,5 | Như trên |
| T05 | `min_landmark_pairs` (:81) | cặp | 3 | 4 | Docstring reg.py:65: khuyến nghị >= 4 khi lọc ngoại lai |
| T06 | `min_landmark_spread_ratio` (:82) | σ2/σ1 | 0,1 | 0,1 | OSS AREG_IOSCBCT.py:49 `MIN_LANDMARK_SPREAD_RATIO=0.10` |
| T07 | `max_scale_deviation` (:83) | tỉ lệ | 0,08 | 0,08 | Preset; chỉ chặn sai đơn vị/méo tỉ lệ |
| T08 | `min_reference_teeth` (:84) | răng | 4 | 4 | Preset |

BSR đã quan sát: tolerance ghép bộ ba 30 mm, góc pháp tuyến 45 độ (khối `bsr_observations.triplet`) là hằng thuật toán, không cần bác sĩ duyệt.

### Nhóm B. Ổn định đăng ký (`StabilityConfig`, `ivn/reg_stability.py:55-85`; preset khối `stability`)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn |
|---|---|---|---|---|---|
| T09 | `max_dispersion_translation_mm` (:80) | mm | 0,1 | 0,1 | Preset ivn_parameters |
| T10 | `max_dispersion_rotation_deg` (:81) | độ | 0,3 | 0,3 | Preset ivn_parameters |

Các khóa còn lại của khối này (`n_starts`, `max_perturb_*`, `competing_*`, `max_points`) là tham số thuật toán, để nguyên.

### Nhóm C. Giải phẫu (Bước 3, điều kiện thượng nguồn)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn |
|---|---|---|---|---|---|
| T11 | `radius_mm` ống thần kinh (`canal_bsr_observed.json`, `canal_step.py:30-39`) | mm | 1,25 | 1,25 | BSR User Manual BS-LS-0161 Rev 3 tr. 76: ví dụ ống rộng 2,5 mm. Chỉ là ví dụ quan sát; nên đo trên ca |
| T12 | `air_threshold` xoang (`sinus_step.py:25`) | giá trị xám | -400 | — | K5 chưa xác minh ngưỡng xoang; real_upper khai báo HU, p1/p50/p99 = -1000/-50/1678 (chưa hiệu chuẩn độc lập) |
| T13 | `bone_threshold` xoang | giá trị xám | 600 | — | Như trên |
| T14 | `error_budget_mm` xoang (`SinusPreset`) | mm | 0,5 | 0,5 | Preset; >= 1 voxel hàm trên (0,35) |

Chú ý dữ liệu: `real_lower` có `intensity_unit=unknown` (RescaleType=US, không phải HU), nên mọi ngưỡng xám tuyệt đối vô nghĩa trên ca này. Hàm dưới không cần T12-T13.

### Nhóm D. Đo xương (Bước 5): `MeasurementConfig` (`ivn/planner.py:547-556`) / `AdapterMeasurementConfig` (`ivn/decision/adapter.py:166-188`)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn |
|---|---|---|---|---|---|
| T15 | `error_budget_mm` | mm | 0,20 (e2e `test_e2e_r46_r16.py:136`), 1,0 (test planner) | 0,5 | ~1,5 voxel hàm trên; OSS dentistry-implant-planner `plan_safety.py:30` đo lệch trong p95 ống IAC = 0,46 mm trên mô hình của họ (không phải của ta) |
| T16 | `min_wall_mm` | mm | 1,0 (e2e :135) / 1,5 (planner tests) | 1,5 (miền 1,0-2,0) | Tổng quan: thành xương má khoảng 1,8-2 mm giúp hạn chế tiêu xương, chưa có ngưỡng chứng minh (dentalcare.com/en-us/ce-courses/ce626/evaluation-edentulous-site). Lưu ý `MIN_WALL_MM=1.0` của OSS Dental-CBCT-Viewer là bề dày vách máng, không phải thành xương |

Cũng cần `bl_dir_lps` (hướng má-lưỡi, lấy từ bác sĩ hoặc ProstheticTarget) và `depths_mm`; đây là hình học, không phải ngưỡng lâm sàng.
Chất lượng xương: chỉ form định tính do bác sĩ ký; không có ngưỡng mật độ (cấm theo `ivn/bone_quality.py`).

### Nhóm E. Phục hình (Bước 6)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn |
|---|---|---|---|---|---|
| T17 | `cement_spacer_mm` (bắt buộc > 0; `prosthetic_step.py:160`, `prosthetic_panel.py:83`) | mm | không có | — | BSR đọc từ cấu hình ca, không có mặc định (R_G2_verification); theo hệ thống xi măng/labo |
| T18 | Đường kính kênh vít D (`prosthetic_panel.py:88`) | mm | không có | — | Theo catalog Ti-base thật |
| T19 | `min_thickness_mm` (`crown_tibase_bsr_observed.json`) | mm | 0,5 | 0,5 | BSR CAD!0x18013ab60, miền 0,05-2,5; K23 xác nhận a = 0,5 |

Nếu có phân tích tiếp xúc với hàm đối: `contact_tolerance_mm`, `min_size_mm`, `max_size_mm` (`ivn/crown.py:1572`) và 11 trường `BiteConfig` (`ivn/bite.py:215-262`), chỉ khi có mesh hàm đối/bite; bộ ca mẫu hiện chỉ có IOS của một hàm, chưa cần.

### Nhóm F. An toàn và ứng viên (Bước 7-8)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn |
|---|---|---|---|---|---|
| T20 | Khoảng cách tối thiểu implant-ống thần kinh (ràng buộc `clearance_canal_effective_mm`, `ivn/decision/model.py:324`) | mm | 2,0 (`SYNTH_MIN_CANAL_CLR_EFF_MM`, e2e :137) | 2,0 | BSR CImplantValidator `0x140b2ade0` +0x18 = 2,0 mm bề mặt-tới-bề mặt (R_B_registration_safety_L3.md §2.2); OSS `plan_safety.py:24` `SAFETY_MARGIN_MM=2.00`. Ta áp lên giá trị đã trừ sai số nên thận trọng hơn |
| T21 | Khoảng cách tối thiểu implant-implant (`PairSafetyConfig.min_surface_distance_mm`, `ivn/safety_link.py:123`) | mm | không có | 3,0 | BSR +0x08 = 3,0; OSS `plan_metrics.py:38` = 3,00. Chỉ khi >1 implant |
| T22 | Góc trục tối đa giữa 2 implant (`max_axis_angle_deg`, safety_link.py:123) | độ | không có | 15 | BSR +0x0c = 15 (cùng file). Chỉ khi >1 implant |
| T23 | Khoảng cách tối thiểu tới răng kề (`clearance_root_effective_mm`) | mm | chỉ cờ va chạm | 1,5 | OSS `plan_metrics.py:37` `ADJACENT_MIN_MM=1.50`; BSR có kiểm chân răng nhưng chưa giải mã ngưỡng |
| T24 | `drill_tip_length_mm` (`ivn/guide.py:109`) | mm | 3,0 (test) | — | Theo kit khoan thật. Tham khảo OSS Dental-CBCT-Viewer `guideValidate.ts:26` `DRILL_OVERSHOOT_MM=2` |
| T25 | `safety_margin_mm` (vùng an toàn hiển thị, `layers.py:208`, ctor `shell_logic.py:27-28`) | mm | không (None, ẩn) | 2,0 | Đồng bộ với T20 |

Khối `SearchGridConfig` (`ivn/planner.py:483`: dịch/nghiêng/`max_candidates`) bắt buộc nhưng là tham số tìm kiếm; giá trị test e2e: dịch chóp (0, 4) mm, nghiêng (0, 10) độ, 200 ứng viên. Bác sĩ cần xác nhận **dải nghiêng tối đa** chấp nhận được: không có nguồn BSR để đề xuất.
Catalog implant thật (hãng, đường kính, chiều dài, nền) thay `config/catalogs/SYNTHETIC.json`: là dữ liệu, không phải ngưỡng.

### Nhóm G. Quyết định và báo cáo (Bước 8-9)

| ID | Khóa | Đơn vị | Hiện dùng | Đề xuất | Nguồn |
|---|---|---|---|---|---|
| T26 | Ràng buộc `min_bone_wall_effective_mm` >= (C-WALL-EFF) | mm | 0,25 (e2e :138) | — | Chỉ synthetic. Bác sĩ chọn; gợi ý ngầm: T16 trừ T15 |
| T27 | `bone_containment_ratio` >= (C-CONTAINMENT, hàm trên) | tỉ lệ | 0,95 (e2e :139) | 0,95 | Chỉ synthetic |
| T28 | `PlanTolerance.position_mm` (`ivn/knowledge/corrections.py:24`) | mm | 0,5 (`demo_case.py:591`) | 0,5 | Giá trị demo |
| T29 | `PlanTolerance.angle_deg` | độ | 3,0 (demo_case.py:592) | 3,0 | Giá trị demo |

Ngoài ra: `DecisionConfig.approved_by` (mã bác sĩ thật), bảng giá có ngày hiệu lực (`ivn/cost.py:90`), mục tiêu tối ưu (min chi phí, min mức can thiệp...) là lựa chọn của bác sĩ.

Đếm: A 8 + B 2 + C 4 + D 2 + E 3 + F 6 + G 4 = 29. Có đề xuất: 23 (T01-T11, T14-T16, T19-T23, T25, T27-T29). Không có đề xuất: T12, T13, T17, T18, T24, T26. Trong 23 đề xuất, T01-T04, T07-T10, T14, T27-T29 chỉ là "giữ giá trị preset/test hiện tại", không có nguồn độc lập; nguồn BSR/OSS thật chỉ có cho T05, T06, T11, T19, T20-T23.

## 4. Câu hỏi cần bác sĩ trả lời (ngoài số liệu)

1. Bước 6 dùng trụ mài hay scanbody nào trên ca mất răng? 2. Hệ implant/catalog nào được phép? 3. Ca nào có hơn 1 implant? 4. Dải nghiêng chấp nhận được. 5. Mã định danh bác sĩ thật dùng để duyệt. 6. Có hàm đối/bite scan không.

## 5. Điền giá trị đã duyệt ở đâu và chạy lại thế nào

1. Bác sĩ điền `approved_value`, `approved_at` (`approved_by` tùy chọn) trong bản sao của `config/presets/real_case_unlock_TEMPLATE.json` (đặt ngoài git, ví dụ `config/real_case_unlock.local.json`, không được commit). Không sửa giá trị trong file mẫu.
2. Chuyển giá trị đã duyệt vào các file thật theo bảng:
   - T01-T08, T09-T10: `config/presets/registration_bsr_observed.json`, khối `ivn_parameters.registration` / `ivn_parameters.stability`. Giữ `preset_source: "bsr_observed"` và `requires_doctor_confirmation: true` (loader từ chối nếu khác, `reg_step.py:37-40`). Hoặc truyền `path` mới vào `load_registration_preset`.
   - T11: `config/presets/canal_bsr_observed.json` khóa `radius_mm`. T12-T14: `config/presets/sinus_bsr_observed.json` (`SinusPreset`, `sinus_step.py:21`; đổi `preset_source` thành `bsr_observed` hoặc `ivn_synthetic_check`).
   - T17-T19: `config/presets/prosthetic_bsr_observed.json` (`case_parameters`), `crown_tibase_bsr_observed.json`; khe xi măng và D kênh nhập tay trong panel Bước 6.
   - T15-T16, T20-T29: **chưa có file cấu hình thật được loader nào đọc cho ca thật.** Hiện chúng chỉ tồn tại như tham số mã (`MeasurementConfig`, `DecisionConfig`, `PlanTolerance`) và `case JSON config` của ca demo (`demo_case.py:391`). WP kế tiếp phải thêm loader (ví dụ `config/real_case.local.json`) và nối vào `logic/implant_edit.py:356` và Bước 7-9. Cho đến lúc đó giá trị đã duyệt chỉ được lưu trong bản sao của TEMPLATE.
3. Chạy lại sau khi có giá trị (Slicer): (a) `python scripts/build_real_sample_bundles.py` nếu chưa có bundle; `python scripts/run_real_segmentation.py --case real_lower|real_upper`; (b) mở ImplantVN, chọn ca "Ca mẫu thật", chế độ Bác sĩ, nhập mã bác sĩ; (c) Bước 1 duyệt; Bước 2 chọn FDI, "Xác nhận vị trí mất răng", duyệt; (d) Bước 3 vẽ canal (hoặc seed xoang), duyệt; (e) Bước 4 chọn lưới IOS, đặt L4-L7, "Chạy khớp IOS ↔ CBCT", đọc TRE/RMS, "Duyệt bước này"; (f) Bước 5-9 chỉ chạy được sau WP mở khóa code ở mục 0.1.
4. Sau khi nối loader, kiểm: `slicer/ImplantVN/tests` và `scripts/slicer_real_sample_check.py`.

## 6. Nguồn

- Mã: các file:dòng ở trên (đã đối chiếu trên commit 1b76478).
- BSR: `~/Desktop/blue/x/kb/findings/R_B_registration_safety_L3.md` §2.2; `R_G2_verification.md`; BSR User Manual BS-LS-0161 Rev 3 tr. 76.
- OSS: `opensource/dentistry-implant-planner/dentistry/plan_safety.py:24,30`, `plan_metrics.py:37-38`; `opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts:22-26`; `opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:49`.
- Tài liệu: https://www.dentalcare.com/en-us/ce-courses/ce626/evaluation-edentulous-site (thành xương má, khoảng cách 2 mm tới ống thần kinh). Ngưỡng RBH 10 mm cho cấy ghép không nâng xoang: không tìm được văn bản đồng thuận, không đưa vào đề xuất.
