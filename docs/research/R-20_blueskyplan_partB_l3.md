# R-20 — BlueSkyPlan.exe, phần B

**Đính chính R16-GUIDE-METAL-LIP.** Bốn số tại `+0x5a8..+0x5c0` là chiều dài **driver** theo hai cỡ và hai độ dài. Phần mềm trừ GT Offset để suy ra chiều cao chặn. Dùng bảng này làm kích thước vành kim loại sẽ thay đổi sai hình học. Giữ riêng chiều rộng vành, chiều cao vành, chiều dài mũi khoan và chiều dài driver.

## Phạm vi và cách kiểm lại

Ngày 13/12/2026, nghiên cứu tĩnh. [JSON bằng chứng](R-20_new_gaps.json) lưu SHA-256 hai shard, số dòng gốc từ 1, khóa manifest, ghi chú từng mục và năm vấn đề để kiểm độc lập. Mức của lớp chỉ áp dụng cho phương thức ghi trong từng dòng. Nhiều lớp dùng chung một thân hàm, kể cả destructor, metacall và observer. L2 ghi nhánh đã đọc, L3 giới hạn ở công thức, hằng hoặc cấu trúc đã giải mã.

| Tập | Số mục đọc / tổng | L2 | L3 |
|---|---:|---:|---:|
| R-20_partB_cls.jsonl, 285 lớp và 2 hàm có tên, 212 VA phân biệt | 287 / 287 | 254 | 33 |
| R-20_partB_FUN.jsonl, một bước và ≥2.500 byte | 176 / 176 | 164 | 12 |
| Tổng đã đánh dấu | 463 | 418 | 45 |

- Một bước nếu `hop_from_imp == 1` hoặc `hop_to_imp == 1`. Trong 176 hàm, 73 chỉ chiều từ lõi, 81 chỉ chiều tới lõi và 22 cả hai. Còn 1.557/1.733 hàm ngoài bộ lọc, gồm 1.283 hàm một bước nhỏ hơn và 274 hàm lớn xa hơn.
- Gốc BSR tại `/Users/dinhphuhuy/Desktop/blue/`. Đọc `x/kb/K3_guide_dossier.md`, `x/kb/exhaust/shards/`, `x/kb/exhaust/inspect_db.py` qua class-dump và fn-dump với `x/tech/functions.sqlite?immutable=1`. Khi đọc theo lô, dùng cùng hàm dump, tra filename chính xác theo VA, xem các đoạn thân hàm rút gọn và mở lại nhánh cần đối chiếu. Đã ghi 7 lô × 41 và 4 lô × 44 bằng `coverage.py mark-batch`. Đọc lại từng khóa, wp, status và note trong `x/kb/coverage_manifest.json`. Các VA bổ trợ ngoài shard giữ nguyên quyền sở hữu, kể cả `0x140b5ab40` của R-16.
- `x/tools/output/BlueSkyPlan_Anatomy/report.json` ghi 49.035.448 byte. `x/tools/output/inventory/unique_binaries.csv` ghi 5.1.1.1. SHA-256 của `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe` khớp `7427c8405226b12e7497a5de3fdc93e7224be82659558def966b005d3df59a2a`. Dùng objdump và đọc little-endian tại file offset của section cộng độ lệch RVA trong section. Địa chỉ bên dưới là VA.
- Hai dòng đầu FUN chỉ có metadata trong DB. Đọc trực tiếp assembly. Ở `0x1406e8660`, khi mode 2, mã 5/7 rẽ sang `0x1406ea8ca`, nhánh kia tra entry và chuỗi menu răng tại `0x142757ed8`. Ở `0x140bad9d0`, hai vùng nhận kích thước 3N, N=0 bỏ qua vòng tọa độ. Chỉ ghi L2 cho hai nhánh này.

## 1. Từ cấu hình driver đến hình học chặn [L3]

### Ánh xạ bốn trường

`0x1406cc530` và `0x1406fbc80` đọc cùng bốn khóa QSettings. Setter `0x14095f1d0` và getter `0x14095f290` khóa mutex tại +0x20, chuyển bốn số 64 bit rồi mở khóa. Ở nơi gọi, decompiler bỏ sót đối số thứ năm. Assembly `0x1406fc678..0x1406fc7b2` giữ ShortThin trong XMM9 rồi ghi vào [RSP+0x20], ba số còn lại qua XMM1/2/3. `0x140b5ada6..0x140b5adca` truyền đủ bốn địa chỉ đích.

| Khóa | Entry 0x4e2 | Generator | Mặc định quan sát (mm) |
|---|---|---|---:|
| LongThickDriverLength | +0x5a8 | +0x400 | 21,607 |
| ShortThickDriverLength | +0x5b0 | +0x408 | 12,641 |
| LongThinDriverLength | +0x5b8 | +0x410 | 21,107 |
| ShortThinDriverLength | +0x5c0 | +0x418 | 12,141 |

Hai double `0x14279f868` và `0x14279f8c8` là 12,141 và 21,107. Mặc định Thick cộng 0,5 từ `0x14279f4e0` vào **hằng mặc định** tương ứng. Mỗi khóa có thể bị ghi đè độc lập. Cùng địa chỉ 0,5 còn làm mặc định cho khóa riêng `DrillLipWidth` ở `0x1406fbc80`. Việc dùng chung hằng không tạo liên kết giữa hai tham số.

### Dữ liệu và các điều kiện biên

1. `class_methods` gắn `0x140b5ab40` vào slot 16 của `guide::CGuideWithHolesGenerator`. Hàm kiểm dữ liệu đầu vào, duyệt 32 entry từ 0x4b1, bỏ id +0xc bằng −1 hoặc cờ +0x6de tắt. `0x140968eb0 → 0x140099870 → 0x1400a5f30` sao trường float +0x110+0xb4. `0x140ca31d0` hiển thị trường +0x1c4 dưới nhãn D(O), còn D(A) dùng +0x1c8.
2. `0x140977160` trả vùng SW guide tube tại +0x540. Khi +0x558 tắt, các getter `0x140975630/0x140976000/0x140976550/0x140976b00` cung cấp offset O và đường kính trong, ngoài, chiều cao. Khóa `-offset` và cột GT Offset ở `0x1407ecf80` xác nhận O tại +0x548. O có thể đã gồm hiệu chỉnh theo catalog.
3. Với dữ liệu hữu hạn, `0x140b5af04..0x140b5af69` mở rộng D(O) từ float sang double rồi so với **double 4,3** tại `0x14279f7c8`. Lệnh jbe chọn Thin khi D≤4,3, còn lại Thick. Gọi S và L là chiều dài ngắn và dài của cặp đã chọn. Tính H = float32(S−O) nếu S−O>0 trong double, ngược lại H = float32(L−O). Không có lần thử thứ ba. Lưu H và O+H vào bản sao tại +0x6b8 và +0x6c0. Cổng một voxel chạy **sau** lựa chọn, nên H dương rất nhỏ vẫn dùng S.
4. Trục sau biến đổi theo generator +0x380 được trừ thành phần tịnh tiến rồi chuẩn hóa nếu chuẩn dương. Nhánh nhận khi (z>0) trùng cờ +0x19a hoặc +0x710 bật. Đó là z trong khung generator. `0x140b5b25f..0x140b5b289` cần +0x420 bật và H > float32(1/res), với res tại +0x1a0, hằng 1f tại `0x14279f278`. Bằng ngưỡng thì tắt. Phép so chỉ có nghĩa với res hữu hạn dương.
5. Khi bật, `0x140df7ed0` thêm phần tử chặn vào danh sách +0x518. Đặt w = float +0x338, g = float +0x358 của generator, d₁/d₂ là hai đường kính SW. Sau khi `0x140df7d20` thành công, `0x140df85f0` nhận D = d₁+2w với cờ 1 và d₂+g với cờ 0. Khi tắt, nhánh cờ 1 dùng D = d₁+2w+g. Entry 0x78c còn có tùy chọn trụ phụ. Không mặc định w là chiều cao vành. Giá trị âm từ `0x1409771e0` hoặc thất bại ở `0x140df7d20` đều đưa id vào danh sách +0x340 với hai bộ đếm riêng. Hàm có thể trả 1 sau vòng lặp dù đã ghi lỗi từng id.
6. Slot 3 `guide::CModifiedDSModelModifier` ở `0x140b5c350` cũng lấy bốn số, chọn cặp và tính H giống trên. Tại đây, cờ +0x120 và H > 0,01f (`0x14279eff0`) điều khiển việc lấy max với đường kính chặn. Không dùng ngưỡng này thay 1/res cho generator.

### Kiểm tra số học riêng

Tái tính bằng float32/float64 tại chỗ, chưa chạy BlueSkyPlan. Hai cờ coi là bật. Hai dòng cuối dùng cặp giả định S=12, L=20 và res=8 để biểu diễn chính xác biên nhị phân.

| D lưu / O | Dự đoán | H tính lại (mm) | Generator / modifier |
|---|---|---:|---|
| 4,299999714 / 12,5 | Thin dài, H=8,607 | 8,60700035 | bật / bật, res=9 |
| 4,300000191 / 12,5 | Thick ngắn, H=0,141 | 0,141000003 | bật / bật, res=9 |
| 4,300000191 / 12,640999794 | Thick ngắn với dư nhỏ | 0,000000206 | tắt / tắt, res=9 |
| 4,300000191 / 22 | Thick dài, H=−0,393 | −0,393000007 | tắt / tắt, res=9 |
| bất kỳ / 11,875 | H=1/8 | 0,125 | tắt / bật |
| bất kỳ / 12 | S−O=0 nên chọn L | 8 | bật / bật |

Hai giá trị D đầu là hai float32 kề nhau. Nhập 4,3 rồi lưu float32 cho giá trị thứ hai. Gộp bằng epsilon hoặc ép hằng về float trước so sánh sẽ thay đổi nhánh.

### Quyết định chuyển giao

`ivn/guide.py:51–120,189–219` tách LipSpec, SleeveSpec và DrillKitSpec. `ivn/guide_body.py:369–382` theo đường `0x140b13140` dựng hốc d₁+g+2·lip và kênh d₂+g. Giữ công thức đó cho đường hiện có. Chỉ bổ sung mô phỏng driver như một đặc tính kit riêng sau khi đối chiếu cờ và hình học. Không tự thêm bốn mặc định vào preset. Cần kiểm độc lập đường ghi +0x338, +0x358 và cấu hình nào thực sự gọi từng slot.

## 2. Cờ va chạm và liên kết [L3 cho phép tổng hợp]

- `0x140b2d340` duyệt 32 slot id hợp lệ với +0x710 tắt. `0x140b2e2c0` lọc bản ghi cũ bằng mask 6 và đối tác bất kỳ. Sau xét cặp, với mỗi id cần cập nhật, hàm OR từ đầu mỗi bản ghi 8 byte vào +0x70c rồi báo storage. Không có bản ghi thì trường cờ bằng 0. Đây chỉ là trạng thái danh sách.
- `0x140b2e640` đòi hai id khác nhau trong [0x4b1,0x4d0], dùng bán kính max(D(A),D(O))/2 và hai đầu t, t+L·u rồi gọi `0x140e18670`. Khi mask cho phép, bit 2 theo giá trị d < ngưỡng +8. Bit 4 cần d < ngưỡng +0x10, z₁z₂>0 và acos(u₁·u₂)·180/π > ngưỡng +0xc. Hằng tại `0x14279fa20/0x14279f780`. Chưa thấy clamp đối số acosf trong nhánh này. `0x140d0e6f0` kiểm riêng 0x40 và +0x710 trước hẹn Qt. Không đồng nhất bit icon với cờ cặp.
- `osg::CCollisionLabelsVisualizer` tại `0x140c18980` chỉ nhả tham chiếu. `0x140a7d380` cộng byte +0x51 của từng mục stride 0x58 để quyết định gọi callback. `0x14095c6f0` xóa liên kết một phía khi răng và implant trỏ ngược không khớp.
- Giữ quyết định [K16](../knowledge/K16.md) và `ivn/multi_implant.py:526–550` kiểm góc mọi cặp. Cờ bằng 0 không chứng minh đã đo được khoảng cách. Tìm trong ivn/ và slicer/ chỉ thấy định nghĩa `ivn/guide.py:287` của sleeve_clearance_to_mesh. Gap R16-GUIDE-SLEEVE-MODEL-COLLISION vẫn độc lập với kiểm cặp này.

## 3. Các kết quả khác của phần B

**Guide và lưới.** `guide::CCSGGenerator` và `CModelGeneratorBase` dùng chung `0x140b58dd0`. Hai cặp id/trọng số 30/350 và 40/100 tương ứng cubes và smoothing. Đây là tiến độ. `CPostBuildStepsProgressProvider` và `CRasterizedModel` dùng `0x140a011f0`, ánh xạ phần việc vào khoảng [start,end] nếu mẫu số không âm. Không thấy chặn mẫu số 0 tại đây.

- `0x140eae0c0` tạo mask bool theo từng cột begin khác end và trả số cột có dữ liệu. `0x140eadf20` có đường tạo tên ảnh chẩn đoán. Phép chia lớp nằm ở `0x140eab240`. Nếu mask rỗng thì kết thúc. Với h=+0x40 dương, lấy min/max trường float đầu mỗi mục stride 8. Khi span <1, tăng max và giảm min mỗi phía 1. Số lớp lấy phần nguyên của (4h+span đã điều chỉnh)/float32(0,49h)+1. Tham số đếm truyền vào `0x140ed7530` là max(1,min(floor(a/s²+1),floor(N/10))) với a=+0x44, s=model+0xb0, N là số cột không rỗng, giả định các đại lượng hợp lệ không âm và s>0. Hằng `0x14279f4d0` là 0,49 double, `0x14279f278/fdb0` là +1/−1 float. Không suy ra thao tác xóa gai đầy đủ từ riêng bước này.
- `0x140307db0` lập quadric khi có ít nhất ba đỉnh. Với q=(b−a)×(c−a), nếu ‖q‖ lớn hơn 1,17549435·10⁻³⁸ (`0x14279efb0`), dùng n=q/‖q‖, p=(n,−n·a), cộng (‖q‖/2)ppᵀ vào 10 double đối xứng mỗi bản ghi 80 byte. Mặt rất nhỏ bỏ qua nhánh chuẩn hóa. Với tam giác vuông trên XY có hai cạnh góc vuông cùng dài 1 rồi 2 mm, Qzz dự đoán theo BSR là 0,5 rồi 2. Gọi trực tiếp `ivn/mesh_decimate.py:_plane_quadrics` đo Qzz=1 ở cả hai, nhân riêng diện tích trả về cho 0,5 và 2. Trọng số diện tích làm đổi đơn vị chi phí. Không thay thẳng vào cận sai số mm.
- `0x140701470` dùng mặc định ModelHoleWidth 2,3 cho GRS. `0x140269e10` cảnh báo khi model ẩn và sau emboss nếu đầu ra không kín. `0x1402e0a60` phân biệt model đã kín, có bước closing/hugging và truyền 1/6, −0,7 vào `0x140bc4610`. Các giá trị này chỉ thuộc đường gọi đã quan sát.

**Lát cắt và phân đoạn.** Các handler chọn mặt phẳng XY/XZ/YZ tại `0x140e622a0/0x140e62550/0x140e627a0` kẹp chỉ số i, dùng (i+0,5)/n khi n>1, còn lại dùng 0, rồi trừ mốc +0x200. `data::CImplantSlice` gọi `0x140de6140` trước cập nhật. Hàm này xử lý dải 32 id, có phép so độ lệch tuyệt đối ≥0,0001 và phép quay theo π. Không dùng chúng làm dung sai đăng ký. `0x1402e3e70/0x14049bf30` lấy min kích thước hai volume theo trục, chỉ bật song song khi tích >1.024.

- `0x140835920` tách mã 3 thiếu bộ nhớ, 4 hủy, và loại 2 cho nhánh hoàn tất airway. Hủy vẫn có thể phát tiến độ 100/100. `0x140d78d60` còn kiểm trường hợp ghi tensor lỗi. Trong archive, `CNNRuntime/models/models.xml` có các id CT_airways_seg_2d, CT_airways_seg_2d_lateral và CT_airways_interpolation_2d. Chưa gắn từng id với từng lần gọi inference.
- `0x140d66240` dùng kích thước (96,96,H) với H=96 hoặc 192 theo cờ. Gốc từng trục là max(0,round((p5ᵢ/k)·p6ᵢ−sizeᵢ/2)), k=0,30000001192092896 tại `0x14279f458`. Chiều lấy bị giới hạn bởi phần còn lại. `0x140dea520` có vòng lấy mẫu riêng 48³, hai mẫu mỗi bước x, nội suy về int16. Chưa có căn cứ quy hai hàm này cho riêng airway.
- Hai hàm có tên `c10::ivalue::Future` ở `0x140d7cc00` và `markCompleted` ở `0x140d7d0f0` khởi tạo/sắp thiết bị, chặn hoàn tất hai lần, tách callback trước mở khóa và broadcast. Không suy ra quy tắc duyệt kết quả từ trạng thái Future.

**Đăng ký, wizard và khớp cắn.** `0x14029b3a0` chặn accept khi một danh sách điểm <3. `0x140c658c0` dừng khi một bên <3 marker. `0x14066c010` tra tham số hãng, loại implant và custom abutment của wizard. `0x1409aefc0` duyệt teeth.xml, đọc valid_occlusion và xử lý trường hợp thiếu occlusion_matrix. Quan sát ở loader không xác lập một thuật toán khớp cắn. Nhóm chưa phân loại không cung cấp căn cứ đổi VNS.

## 4. Đối chiếu mã OSS và quyết định

Đường dẫn tương đối từ `/Users/dinhphuhuy/Desktop/implant/opensource/`. Không có benchmark chứng minh cải thiện tốc độ ở đợt này.

| Mã đã đọc | Hệ quả đối với ImplantVN |
|---|---|
| Dental-CBCT-Viewer/src/core/guideGeom.ts:233–258, guideValidate.ts:90–128 | Seat radius = working/2 + wall + clearance. Kênh cộng dung sai đường kính rồi chia hai. Kiểm vách trừ hai bán kính từ khoảng cách đoạn có overshoot. Không suy ra driver từ seat hay overshoot. |
| dentistry-implant-planner/dentistry/implants.py:33–37 | Cỡ 4,3 thuộc nhóm regular của lưới kích thước chung. Chỉ lấy mapping driver từ khóa và nhánh BSR. |
| DentCraft/crates/dentcraft-mesh/src/decimate.rs:87–102,221–245 | Quadric phẳng, sau giảm lưới đo từ từng đỉnh gốc đến lưới mới bằng BVH. Có thể kiểm bổ sung sai số một chiều, chưa bao phủ Hausdorff liên tục. |
| Slicer-FSP/Modules/RegisterModule/RegisterModule.py:503–528, SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:216–223,440–449 | Kiểm bằng số lượng trước vtkLandmarkTransform rigid và kiểm độ trải theo SVD bổ sung cho điều kiện ≥3. Giữ kiểm suy biến của ivn/reg.py. |
| SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:241–253,379–396, ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:46–52 | Khi đang dừng thì bỏ nạp kết quả. ToothSeg dùng thể tích voxel từ spacing. Giữ kiểm timeout, returncode và dữ liệu của ivn/seg_runner.py, không dùng % thay trạng thái. |

Đối chiếu bổ trợ theo phạm vi. `CrownBench/evaluators.py:91,160–173` và `CrownFusion/dataset.py:15–36` đo khoảng cách và lấy mẫu đám điểm mão. `mouthtwin/src/features/pipeline/model/segModel.ts:12–26` định nghĩa raster 384×768, `Dental-Segment/code/nnUNetTrainer_noMirror.py:21–28` tắt lật. `DENTEX/HierarchialDet-InitialPhase-Docker/detectron2/tracking/iou_weighted_hungarian_bbox_iou_tracker.py:89–102` dùng chi phí −IoU, `HierarchicalDet/detectron2/layers/nms.py:9–20` lọc hộp theo IoU. Không có cơ sở chuyển các phép đo mẫu hoặc hộp ảnh này thành ngưỡng va chạm hình học 3D.

## 5. Giới hạn bàn giao

Chỉ tài liệu nghiên cứu. Chưa chạy hai ca Slicer, chưa kiểm trên Windows, chưa kiểm chéo độc lập hay nghiệm thu lâm sàng. Không thay đổi G1–G3, code, preset, contract, trạng thái duyệt hoặc tracker. Ưu tiên đối chứng trên bản chạy bằng hai đường kính ở hai phía 4,3, đổi từng khóa driver độc lập, kiểm pin và phân biệt lỗi từng implant với kết quả trả về của generator.
