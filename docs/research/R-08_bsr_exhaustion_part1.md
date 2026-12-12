# R-08 — Vắt cạn BlueSky + đối chiếu OSS, phần 1 (RESEARCH ONLY)

Ngày: 2026-12-12. Phạm vi: `BSR-SINUS-GRAFT`, `BSR-BONE-MEASURE`, `BSR-COLLISION`, `BSR-GUIDE-CURVE-DS`, `BSR-REPORT-DRILL`.

Ký hiệu: `BSP` = BlueSkyPlan.exe, `CAD` = BSP_CAD.dll, `Splint` = Splint.exe; địa chỉ dạng `module!0x…`. Mức theo `RESEARCH_STANDARD.md`: L2 = đọc cấu trúc pseudocode; L3 = công thức/hằng số đối chiếu với `.rdata` hoặc literal. **[S]** = suy luận. Chỉ mô tả bằng lời/công thức, không chép mã. Không chạy test/Slicer trong WP này (chỉ đọc mã); không có tuyên bố an toàn lâm sàng. Mọi giá trị của BSR là giá trị quan sát, chưa được bác sĩ duyệt.

## 1. BSR-SINUS-GRAFT — BSR không có thuật toán xoang / ghép xương (L3, bằng chứng phủ định)

### Truy vấn đã chạy
- RTTI của BSP + CAD theo tên lớp: Sinus, Maxill, Antrum, Lift, Graft, Defect, Augment, Floor, Membrane, Schneider, BoneLevel đều **0**. Socket: 4 (socket mạng Qt). Ridge: 15 (hình học VTK và `xBridge*` = cầu răng). Bone: 3 (`BoneLimitsDetectionOperator`, `CBoneSnapshot`, `CBoneDummyVisualizer`).
- Chuỗi trong `functions.sqlite`: sinus/antrum/graft/membrane = 0; "maxillary" chỉ là tên răng (`BSP!0x14001e870`); "augmentation" chỉ là "Gingiva Augmentation" (`0x14024a0d0`, `0x1403a6160`, `0x14045acc0`); "defect" là lỗi header PLY; "floor" là mặt phẳng shader.
- Quét ASCII + UTF-16 nguyên tệp (sinus, antrum, schneider, graft, socket preservation, ridge/bone augment, residual bone, bone height/volume) trên `BlueSkyPlan.exe`, `BSP_CAD.dll`, `Splint.exe`, `BSPWorker.exe` trích từ `01_Original_Archive-004.7z`: 0 kết quả mỗi tệp.
- Sổ tay (246 trang): 0 lần "sinus"; chỉ một câu giới thiệu về "đánh giá kết quả ghép xương trước đó". `ChangeLog.txt`, `wizard.xml`: 0. `models.xml` (29 mô hình CNN): không có mô hình xoang/ghép (gần nhất là phân đoạn đường thở [S]). `x/tools/output/`: không có kết quả.

### Những thứ dễ nhầm
- "Extract Tooth" (`0x1403611e0`, `0x14087c1a0`, `0x140883e90`, `0x1408b0ab0`): xóa răng ảo trên lưới bề mặt kèm biến dạng nướu kiểu ovate pontic ("Ovate Pontic Depth" −5..10 mm, "Radial Deformation"), không phải ghép ổ răng.
- `BoneLimitsDetectionOperator` (`0x141453bf0`, L2): trên thể tích mật độ, lấy profile theo tia cực trong một dải z, khớp tứ giác 4 góc và hai giới hạn z (hằng 7 mm / 14 mm). Đây là tự động tìm ROI/cung hàm cho auto-plan, không đo chiều cao xương tồn dư.

### So với ImplantVN và OSS
- ImplantVN đã đi xa hơn BSR: `ivn/sinus.py` đo RBH (mào xương → sàn xoang) chỉ trên mask xương, fail-closed; `ivn/sinus_lift.py` mô phỏng nâng xoang; `ivn/graft_region.py` dựng vùng ghép từ lưới; `ivn/planner.py` đã gọi `residual_bone_height`.
- `dentistry-implant-planner/dentistry/ridge.py`: chiều cao hàm trên = từ mào tới nửa cực đại đi xuống của đỉnh vỏ kế tiếp phía trên, theo đơn vị tỉ lệ (giá trị − air)/(cancellous − air); hằng: cortical ratio 1.35, đo bề rộng 1 mm dưới mào, tìm tối đa 25 mm, bước 0.1 mm, dò mào ±3 mm bước 0.25; không dùng nhãn xoang bị cắt bởi FOV; từ chối kèm lý do. Hàm dưới: tới trần ống, quét ±3 mm.

**Quyết định:** REJECT port từ BSR (không có gì để port). Giữ thiết kế ImplantVN. Ý tưởng tùy chọn (từ OSS, không phải BSR): bảng chiều cao/bề rộng sống hàm theo từng vị trí trước khi chọn implant; chỉ mở WP nếu Owner muốn.

## 2. BSR-BONE-MEASURE — thước, góc, mật độ (L3)

Các lớp `CMeasurements{,XY,XZ,YZ,3D}EH`, `CNormalPlane…`, `CCurved…`, `CImplantSlice…` chỉ đặt điểm; số được tính ở `overlay::COIDistance / COIAngle / COIDensity`.

| Phép đo | Công thức | Địa chỉ BSP |
|---|---|---|
| Khoảng cách | chuẩn Euclid float32 của hai điểm 3D (mm), 2 chữ số, không bám, không làm trơn | `0x140ee6930` → `0x140ee7d50` |
| Góc | a = P0 − P1, b = P2 − P1 (đỉnh = điểm thứ hai), chuẩn hóa; θ = atan2(\|a×b\|, a·b); nếu (a×b)·pháp tuyến mặt nhìn < 1e-4 thì θ = 2π − θ; ở chế độ 0x200/0x800 lật thêm lần nữa. Dải 0..360°, 2 chữ số | `0x140ee0bc0`, `0x140ee1480` |
| Mật độ | một voxel int16 tại điểm, chỉ số = cắt phần nguyên(tọa độ / spacing) (tức voxel chứa điểm), không nội suy, không trung bình; ngoài thể tích = −1000; hậu tố "Hu" | `0x140ee9100` → `0x140ee9b30` |
| Đo trên pano | x màn hình → chiều dài cung → tham số đường cong → (x,y); z lượng tử theo voxel; khoảng cách là **dây cung 3D**, không phải chiều dài cung | `0x140ce76d0`, `0x140eea6a0` |
| Đo trên lát implant | nhân điểm với ma trận lát rồi dùng công thức trên | `0x140cfc7c0` |

- `CBDRulerWidget` (`0x140dc7410`, `0x140dc7490`) và `COIScaleMeasure/AO` (`0x140edc5e0`, `0x140ec7ad0`) là bố trí thước tỉ lệ trên màn hình, không phải phép đo.
- **Đính chính tracker:** `CAD!xDistanceMap` là lớp con của `vtkImplicitModeller` dùng cho offset/làm mịn lưới (caller: `0x1801295b0`, `0x18025f2e0`, `0x18027de40/e490/eda0`), **không** liên quan mật độ/HU. Không thấy chuỗi UI đo thể tích xương (chỉ Distance / Angle / Density / Clear).
- Sổ tay nói giá trị mật độ lấy từ ảnh, thay đổi theo lần chụp.

So sánh: `reslice_measure_step.py` có khoảng cách Euclid trong CBCT_LPS, góc atan2 0..180°, lấy mẫu voxel gần nhất 11 độ sâu, từ chối ngoài thể tích, nhãn "raw intensity"; `bone_quality.py` cấm HU/Misch (F06). `Dental-CBCT-Viewer/src/core/measureStats.ts`: góc acos 0..180°, profile HU trilinear 64 mẫu, thống kê ROI; `boneQuality.ts` lấy trung bình + vòng bán kính, nhãn GV.

**Quyết định:** ImplantVN đã phủ khoảng cách/góc; giữ góc 0..180° (không phụ thuộc hướng nhìn). Tùy chọn nhỏ (WP UI, Owner quyết): đọc mật độ tại một điểm bằng click, nhãn "raw intensity, không phải HU".

## 3. BSR-COLLISION — giải va chạm mão (L3 cho lõi, L2/L3 cho điều phối)

### Chuỗi gọi
`CAD!0x18004b690` → mặc định `0x180105200` → điều phối `0x180108510` (cũng được gọi từ `0x18011d3d0`, `0x1801349a0`, `0x180141a20`) → lõi `0x180106b10`.
Mặc định: bước co 0.005, bước dời 0.005 mm, tối đa 1000 vòng, kèm vector hướng.

### Lõi
- Bullet: GImpact + broadphase DBVT. Vật 0 = bản sao mão di chuyển; tiếp theo là các lưới răng kề; đối diện (nếu bật) đặt cuối. Hướng riêng mỗi răng kề d_i = chuẩn hóa(trọng tâm_i − trọng tâm mão).
- Lặp khi còn va chạm và < 1000 vòng; lấy cặp va chạm duy nhất từ manifold. Mỗi vòng áp đúng **một** biến đổi cứng/co quanh trọng tâm mão, tích lũy vào ma trận kết quả:
  - có va chạm đối diện: dời −0.005·dir (ưu tiên cao nhất);
  - chế độ 1 (một bên): dời −0.005·d_j (rời răng đang chạm);
  - chế độ 2 (kẹp hai bên): co **chỉ trục X** hệ số (1 − 0.005);
  - chế độ 0: dời −0.005·dir.
- Bắt trường hợp bị nuốt trọn (GImpact bỏ sót): với mỗi đỉnh của răng kề, bắn đoạn từ (v − 100·dir) tới v vào mão; nếu mọi đỉnh trúng, tính là một bên "bao trọn".
- Chọn chế độ theo số cặp chạm mão (k) và số bên bao trọn (n): k=0,n=1 → 1; k=0,n=2 → 2; k=1,n=0 → 1; k=1,n=1 → 2; k=2,n=0 → 2; k=0,n=0 → dừng; trường hợp khác giữ chế độ cũ.
- Hệ quả: **không biến dạng theo đỉnh, không boolean, không chặn độ dày tối thiểu**; dịch tối đa cỡ 5 mm.

### Điều phối `0x180108510`
1. Tách đường bờ/đáy mão thành cụm (ngưỡng ClosestDistance 5.0).
2. Ghép răng cần phục hình với ứng viên theo "Situation 1/2/3"; chọn lưới kề theo tình huống A..E (một so sánh dùng khoảng cách **bình phương** với 5.0, tức hiệu dụng ≈ 2.24 mm).
3. Khi có 1–2 vùng brush tiếp xúc: xoay theo vector hướng (lật nếu > 90°); với hai vùng, Scale(1.25·r, r, r), r = khoảng cách giữa hai vùng / min(kích thước x, y) của mão.
4. Đối diện: cắt hàm đối trong bbox nới ±5 mm.
5. Giải va chạm; rồi nhánh răng cửa (dời lên trên đáy mão, co X = 1.05·(t₂+w)/w) hoặc nhánh chung (co X = 1.05·(w+t)/w), rồi giải va chạm lần nữa. w = bề rộng theo trục tương ứng; t, t₂ = hai tham số cài đặt tại +0x14/+0x18 (ý nghĩa [S]: lượng tiếp xúc cho phép).

### Boolean sau đó
- `CutCrownIntersection` `0x180049e00` → `0x180043990` / `0x180042f90`: tạo vỏ offset 0.05 mm (xDistanceMap + flying edges, giảm lưới 0.5, làm sạch), rồi boolean qua `0x1801c9a80` (xCarve): mão − vỏ đối diện, hợp với đối diện để xử lý tiếp, và tùy cờ trừ thêm lưới kề. Vai trò từng đầu vào [S].
- `MergeCrownWithCrownBottom` `0x18004ae70` → `0x180043ff0`: trộn FMM (tham số 0.5/0.05, trọng số hữu tỉ c = −0.2, dải 4.0) rồi carve (đã ghi ở dossier R-G2 §7.2).
- Sổ tay tr.199–202: hai tùy chọn "Adapt Interproximal Contacts" và "Cut Occlusal Intersection"; người dùng tô vùng tiếp xúc để phần mềm co giãn mão.

### So với OSS / ImplantVN
`DentCraft/crates/dentcraft-design/src/contacts.rs` (`adapt_to_neighbours`, được `crown.rs` khai báo làm module; MIT hoặc Apache-2.0): biến dạng cục bộ falloff smoothstep; mục tiêu tiếp xúc bên −0.02 mm, khe cắn 0.0, bán kính ảnh hưởng 1.5 mm, dịch tối đa 1.0 mm, dung sai 0.001, 8 lượt, tìm bước bằng chia đôi giữ độ dày tối thiểu, khóa đường hoàn tất, kiểm tự cắt, signed distance BVH, fail-closed, báo `thickness_ok`.
`ivn/crown.py` hiện **chỉ phân tích** tiếp xúc (signed distance, diện tích, dung sai bắt buộc), không giải.

**So sánh:** BSR rẻ, giữ hình thể giải phẫu, nhưng không bảo vệ độ dày và co một trục theo tọa độ thế giới; DentCraft chính xác cục bộ và có cổng độ dày.
**Quyết định:** PORT theo hai tầng — (1) WP mới `crown_contacts`: vòng lặp dời/co của BSR làm sàn, dùng signed distance VTK thay GImpact, sửa hướng co theo trục gần–xa của răng (cải tiến, cần đo A/B); (2) sau đó biến dạng cục bộ kiểu DentCraft + cổng độ dày. Nhãn `ESTIMATED`, chạy thật trên `real_lower`/`real_upper`.
Đáp án giải tích đề xuất: mão hộp lấn một răng 0.1 mm → dời 0.1 ± 0.005 mm; kẹp hai bên mỗi bên lấn 0.1 mm trên bề rộng 10 mm → rộng còn ≈ 9.8 mm; răng kề nằm trọn trong mão → vẫn phát hiện; va chạm không giải được → báo thất bại, không trả mão "đạt".

## 4. BSR-GUIDE-CURVE-DS

### 4.1 Đường cong viền máng (L3 cho lớp dữ liệu; L2 cho cụm Splint)
- **Đính chính tracker:** `0x1402f7820` (`CBSPModelCurve`) thuộc **Splint.exe**, không phải BlueSkyPlan.exe. Cụm `Splint!0x1402f7820/7b90/7e30/82b0/86f0/95d0` là dựng/lấy điểm/đạo hàm/điểm gần nhất/độ dài/bắt điểm của một đường cong bọc lớp cơ sở (L2). BSP dùng `data::CModelCurve`, `CGuideCurvesManager`, `CCurveOnModelFit`.
- `CModelCurve`: điểm điều khiển bản ghi 0x24 byte, cờ đóng; hợp lệ khi ≥2 điểm (mở) hoặc ≥3 (đóng). Tham số: mở kẹp [0,1], đóng lấy modulo 1 (`0x140b25900`). Đoạn i = floor(n_đoạn·t), dùng 4 điểm i−1..i+2 (kẹp hoặc vòng) (`0x140b22e00`). Bảng độ dài: dây cung cộng dồn, 16 mẫu/đoạn (`0x140b23a10`, `0x140a81230`).
- Nội suy `CatmullRomSolver` (`0x140a6c110`, `0x140a6c1d0`, `0x140a6fa60` → `0x140a73690`): Catmull-Rom; khi alpha ≈ 0 dùng dạng đều (hệ số 0.5 chuẩn), ngược lại dạng nút không đều. Mặc định trong ctor (`0x140a67790`): alpha = 0 (đều), chế độ biên = 0 (kẹp đầu; chế độ 1 ngoại suy điểm ảo 2·p0 − p1).
- Bám mô hình: `CCurveOnModelFit` tìm đường A* trên lưới (heuristic Euclid, giá = độ dài cạnh, `0x140c893b0`), khớp `0x140c891c0`, dựng lại khi phiên bản mô hình đổi (`0x140c89460`). Sổ tay: SHIFT+click để vẽ, kéo nút, có "Automatic Guide Curve", cửa sổ kiểm tra thêm tự động.

So sánh: `ivn/guide_pipeline.py` + `ivn/guide_body.py` nhận **đa giác** điểm 3D, chiếu dọc hướng lắp thành (u,v) và nối đoạn thẳng — không spline, không bám mặt. OSS `Dental-CBCT-Viewer/src/core/archCurve.ts` cũng dùng Catmull-Rom đều kẹp đầu (50 mẫu/đoạn) và lấy mẫu lại theo chiều dài cung; `guideBuilder.ts` không cho người dùng vẽ viền (thanh quét theo cung).
**Quyết định:** PORT vào WP guide UI: Catmull-Rom đều, đóng, giữa các điểm người dùng click, rồi chiếu điểm mẫu lên lưới (tối thiểu) hoặc đường trắc địa/A* (sát BSR), sau đó đưa đa giác dày vào `FootprintSpec`. Đáp án giải tích: đường đi qua đúng điểm điều khiển; 4 điểm hình vuông đóng → đối xứng bậc 4; 3 điểm thẳng hàng → đoạn giữa thẳng.

### 4.2 Trường +0x400 của `CGuideWithDrillStopsGenerator` (L3)
Ctor `0x140250bd0` ghi 0; nơi đọc duy nhất là slot 16 `0x140b595d0`; vtable `0x142645190` chỉ được ctor tham chiếu; type descriptor `0x142d091f8` không có xref (không dynamic_cast); factory `0x14025bde0` và 23 hàm ảo không ghi khác. Vậy giá trị luôn 0: có drill stop → đường kính trừ cứng = d1 (không cộng khe g); không có → d1 + g. Đóng mục [CXM] tương ứng của dossier R-02.

### 4.3 Khối phụ Ti-base `CAD!0x1802582e0` (caller `0x18013ec50`, L3)
Hằng: 0.5 (`0x180e23030`, đường kính → bán kính), 1.5 (`0x180e30fd8`), 0.01 (`0x180e2e940`), 4.0 (`0x180e2fae0`); hai giá trị lúc chạy: h = 0.3 (chép từ đối tượng cài đặt +0x5c bởi `0x180001f60`, nguồn `0x180e3628c`) và độ phân giải quay 200.
r0 = 0.5 × (tham số Ti-base +8), R = r0 + 1.5h. Biên dạng kín (r, z) quay quanh z, không nắp, rồi tam giác hóa/làm sạch:
(0; 0.01) → (r0; 0.01) → (R; 0.01 − 1.5h) → (4R; 0.01 − 1.5h) → (4R; 4R + 0.01) → (r0; 4R + 0.01) → (0; 4R + 0.01).
Đây là **dụng cụ cắt** (phép A − B trên vỏ độ dày tối thiểu): bỏ mọi thứ phía trên mặt bờ z = +0.01, vát 45° cao 0.45 mm ra ngoài từ r0.
Tham số +8 đến từ export `SetTibaseImplantProperties` (`CAD!0x18003e740` → `0x180179a00`); BSP phân giải con trỏ hàm ở `0x1408ca190` nhưng không thấy điểm gọi qua 81 nơi dùng getter `0x1408ca0f0`; [S] là đường kính Ti-base/implant.

Hộp thoại `CAD!0x18013ab60` (`xCustomCrownConnectionParams`): Crown margin 1.0 (−3..3, bước 0.25, +0x158); Titanium base margin 0.5 (0.05..2.5, bước 0.005); "Minimal thickness" tại +0x3f0 (mặc định số [S] 0.3); screw channel bật sẵn. **Lưu ý:** `config/presets/crown_tibase_bsr_observed.json` ghi +0x3f0 "cùng nguồn với cement_spacer" — trái với nhãn hộp thoại; cần WP cấu hình kiểm lại (R-08 không sửa config).

**Quyết định:** hằng số sẵn sàng cho WP `crown_tibase` (dựng dụng cụ cắt bằng `vtkRotationalExtrusionFilter`); đáp án giải tích: z đáy vát = 0.01 − 0.45, bán kính tại z = 0.01 bằng r0, tại đáy vát bằng r0 + 0.45.

## 5. BSR-REPORT-DRILL (L3 cho công thức độ sâu và cột; L2 cho nguồn cài đặt)

### 5.1 Cảnh báo `BSP!0x1405eb930`
Danh sách theo từng implant, mã bit: 2 khoảng cách implant, 4 góc implant, 6 cả hai, 8 thần kinh, 0x10 độ sâu khoan dài hơn mũi, 0x20 cảnh báo bộ khoan (lời lấy từ dữ liệu kit), 0x40 ống guide va mô hình; mã khác hiện "Unknown reason." Hàm chỉ **hiển thị**, không tính ngưỡng.

### 5.2 Bảng (`0x1407c15d0`, `0x1407c4190`, điền bởi `0x1407c16e0`, gọi từ `0x1407bebe0`)
- Implant: Implant, Catalog, Ø, Height, Abutment Height, **Implant–Abutment Angle (°)** (literal `0x14275df70` — cột K14 để trống nay đã rõ), Drill Depth, Longest Drill Length.
- Khoan: Implant/Tooth Number, Implant Part Number, Ø, Height, Drill Type, Metal Cylinder Part Number, Drill Depth, Longest Drill Length.
- `CExportDataDialog` (`0x140043bc0`, `0x1402261c0`…): vtable hộp thoại Qt xuất dữ liệu, không chứa công thức. Sổ tay tr.68–70: Drill Report = ảnh chụp (3D, pano, pháp tuyến + tiếp tuyến mỗi implant) xuất PDF kèm thông tin bệnh nhân và bảng implant.

### 5.3 Công thức
- Độ sâu khoan cơ sở (`0x140973210`): **L = offset + chiều dài implant + T + H**.
  - offset (`0x140975630`): giá trị người dùng ghi đè nếu có; pin dùng trường riêng; ngược lại tra thuộc tính "&lt;mã implant&gt;-offset" / bản ghi implant–kit (+0xc0), cộng thêm (đáy guide − chiều dài implant) ở chế độ tương ứng.
  - T: "guide drill tip length" (mặc định cài đặt +0x508, kit ghi đè); bằng 0 nếu cờ +0x79 của đối tượng guide được chọn tắt. Với pin không cộng T.
  - H (`0x140971570` → `0x140971750` + `0x140971c90`): chiều cao ống/lip; mặc định cài đặt +0x510, ghi đè theo thứ tự "guide metal cylinder lip height" (cờ "lip for all") → bản ghi ống kim loại +0x84 → +0x70.
- Có drill stop (`0x140973ae0`): L_ds = L + max(chiều cao stop, 0) − H; chiều cao stop = "guide drillstops height" của kit, mặc định +0x6b8. `0x1407c1430` hiển thị max(L_ds, L).
- Ô "Drill Depth" (`0x1407c1320`): hai cờ chế độ chọn L, biến thể `0x140972930`, hoặc "N/A"; thêm "*" khi giá trị điều chỉnh khác 0 và cờ hiển thị bật.
- **"Longest Drill Length"** (`0x140974d90`): max chiều dài mũi (+0x70) trong mọi trình tự khoan của kit implant; không có dữ liệu = −1. Không có kit (hoặc kit đặt cờ): chọn độ dài A (cài đặt +0x4e8) nếu L < A, ngược lại B (+0x4f0). Pin: chiều dài mũi của pin hoặc −1.
- **Đính chính K14:** `0x140974d90` là mũi khoan dài nhất, không phải độ sâu; dấu "*" thuộc cột độ sâu; cột thứ 6 bảng implant là góc implant–abutment.

### 5.4 So sánh
- `ivn/guide.py::drill_depth_mm` = chiều dài + offset + cao sleeve + cao lip + tip — **cùng cấu trúc** với L của BSR; thiếu biến thể drill-stop (L + stop − H). ImplantVN không có mặc định ngầm và báo dư mũi.
- `ivn/report_data.py` (`build_implant_table`, `build_drilling_table`, `build_warnings`): thiếu so với BSR các cột Height/Ø tách riêng ở bảng khoan, Drill Type, mã ống, góc implant–abutment; hơn BSR ở cột "Dư", mức "KHÔNG TÍNH ĐƯỢC" và ngưỡng có nguồn. BSR dùng −1 làm "không biết" — không sao chép.
- `Dental-CBCT-Viewer/src/core/guideValidate.ts`: thành mỏng < 1.0 mm, lỗ khoan < 1.8 mm, hai lỗ gần nhau (khoảng cách đoạn trừ bán kính ngoài), đường khoan vượt chóp 2 mm so với thần kinh 2 mm / xoang 1 mm, lỗi xếp trước. BSR chỉ có cờ va ống guide; không kiểm thành giữa hai lỗ. `pdfExport.ts` in sleeve/offset/drill mỗi implant.

**Quyết định:** PORT vào WP báo cáo: cột Drill Type, mã ống kim loại, góc implant–abutment (trường tùy chọn, thiếu = "không đo được"); WP guide: thêm độ sâu theo chế độ drill-stop. Ý tưởng từ OSS (WP riêng): kiểm thành giữa hai lỗ khoan. Đáp án giải tích: L = 10 + 2 + 1 + 5 = 18 mm; có stop 4 mm: 18 + 4 − 5 = 17 mm.

## 6. Phần còn là suy luận sau khi đã tra đủ 3 tầng
Ý nghĩa cài đặt +0x14/+0x18 (điều phối va chạm); vai trò từng lưới đầu vào của CutCrownIntersection; bên gọi cấp tham số Ti-base +8; mặc định số của "Minimal thickness"; giá trị mặc định các cài đặt khoan +0x4e8/+0x4f0/+0x508/+0x510/+0x6b8. Đã tra `functions.sqlite` (pseudocode, xref, RTTI), chuỗi/`.rdata` nhị phân trích từ archive, sổ tay và `x/tools/output/`; OSS không định nghĩa các trường nội bộ này. Không mục nào chặn WP đích: ImplantVN yêu cầu người dùng khai báo tham số.
