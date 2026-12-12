# R-13 · Splint, xuất navigation và 57 lớp backlog

**Kết quả ngày 13/12/2026.** Đã đối chiếu 4.763/4.763 khóa chính với SQLite và đọc lại manifest sau ghi. Số còn `chưa khảo sát` trong shard bằng 0. Phát hiện có thể kiểm lại ngay là **encoder protobuf thử nghiệm ghi sai kích thước** khi ép chạy. Đường xuất JSON nghiên cứu hiện tại không gọi encoder đó. Ở Splint, khoảng đệm hai voxel chỉ xuất hiện ở bước dựng miền giới hạn. Chuyển số này sang khe lắp guide sẽ làm sai hình học.

Đây là nghiên cứu tĩnh và phép thử toán trên dữ liệu tự tạo. Chưa chạy phần mềm hãng, thiết bị định vị, ca mẫu hoặc nghiệm thu lâm sàng. Không thay code, preset, tracker hay trạng thái duyệt. [Sổ đối chiếu và đề xuất kiểm tra](R-13_new_gaps.json) đi kèm có từng VA ẩn và từng lớp backlog.

## 1. Phạm vi và cách kiểm lại

| Ký hiệu và binary | Lớp | Hàm có tên | L1 | L3 | FUN riêng | Trong đó L3 |
|---|---:|---:|---:|---:|---:|---:|
| SP · Splint.exe | 1.348 | 2.423 | 3.696 | 75 | 2.256 | 19 |
| XN · XNavExport.exe | 340 | 191 | 435 | 96 | 213 | 10 |
| NV · NavidentExport.exe | 69 | 155 | 223 | 1 | 121 | 4 |
| MN · MininavidentExport.exe | 81 | 156 | 235 | 2 | 147 | 6 |
| Tổng | 1.838 | 2.925 | 4.589 | 174 | 2.737 | 39 |

P1/P2/P3/P4 lần lượt 303/537/922/3.001. BP chỉ BlueSkyPlan.exe, CAD chỉ BSP_CAD.dll. VA là số hex trong đúng PE, có thể trùng giữa các binary. Đường dẫn dưới đây tính từ `/Users/dinhphuhuy/Desktop/blue`.

1. Đọc `x/kb/RESEARCH_STANDARD.md`, `coverage.py`, `findings/R_E_splint_guide_L3.md`, `R_H_insertion_nav_L3.md` và hai bản verification cùng thư mục. Tái kiểm nguồn thay vì kế thừa mức L.
2. Dùng Python chung với `-I x/kb/exhaust/inspect_db.py`, chạy `batch-profile x/kb/exhaust/shards/R-13_Splint_Exports.jsonl --limit 4763 --pseudo-ge 9999999` cho danh sách, lấy mẫu thân hàm với ngưỡng thường, `class-dump Splint.exe DefaultDeprogrammerGenerator` và `fn-dump` tại SP 14048bc90, XN 140127b10, NV 1401118b0, MN 140112e80. Bước đọc đủ dùng trực tiếp `file:…/x/tech/functions.sqlite?immutable=1`, không giới hạn ba phương thức đầu của helper.
3. Ghép theo module và VA chuẩn hóa. Đối chiếu `rtti_classes.data_json` với `class_methods`, thêm symbol cùng lớp, lấy kích thước từ `meta_functions`, hai chiều `meta_calls`, `meta_xrefs` và thân `functions`. Số VA phương thức phân biệt theo thứ tự bảng là 14.118/2.829/1.314/1.495. Đếm cạnh theo đích phân biệt. Caller rỗng chỉ nói về cạnh trực tiếp. Bốn lớp SP không có slot được kiểm cả RVA trỏ về type descriptor, ví dụ CPatientTranslator::CException 141b85fd0, 24 B, có tham chiếu tại 141a35f2c.
4. Khớp SHA-256 đầy đủ với `x/tools/output/inventory/unique_binaries.csv` cho bốn file trong `01_Original_Archive-004.7z` dưới `BlueSkyPlan/Launcher/Splint.exe` và `BlueSkyPlan/BlueSkyPlan4/*Export.exe`. Dùng bảng section PE để chuyển VA thành file offset, đọc hằng little-endian, giải descriptor và dùng objdump cho các hàm thiếu thân. `BlueSkyPlan4/wizard.xml` có bốn biến thể Surgical Guide Wizard, kể cả Impression CT With Markers. `CNNRuntime/models/models.xml` có implant_placement. Hai dấu vết cấu hình này không chứng minh exporter hiệu chuẩn marker. `Launcher/ChangeLogSplint.txt` ghi thay đổi offset và bước điều chỉnh.
5. Quét cấu trúc tự động trên toàn bộ thân có sẵn, đọc sâu luồng chuyên biệt. L1 chỉ ghi nhận quan hệ thực, kể cả Qt/OpenMesh/CryptoPP/protobuf. L3 giới hạn ở cấu trúc, hằng hoặc phép tính nêu trong từng note. Không suy diễn mọi phương thức trong lớp đều đã giải. Ví dụ XN 140165340 là serializer riêng dù base thuộc protobuf. SP 1405604f0 là slot thoát chỉnh sửa chung của các wizard, chưa chứng minh thuật toán của từng bước.

**Hàm ẩn.** Kiểm cả các hàm lớn ở xa. 1.504 chỉ gần luồng theo shard, 1.093 chỉ lớn, 140 thỏa cả hai. 2.729 có thân. Tám ngoại lệ được đối chiếu assembly. SP 140c25350 có caller 140c225a0 thuộc HDF5 scale-offset. SP 1400cb0e0 đi từ 140d8fd7c, có 496 lệnh gọi và 218 đích, gồm khởi tạo đối tượng Splint. XN và MN 1400680a0/1400ba940, NV 140067ae0/1400ba380 đều có 7.292 lệnh VAESENC và 9.605 VPCLMULQDQ mỗi thân, không có cạnh gọi ra. Chỉ phân loại vai trò, không thu khóa.

`coverage.py mark-batch` dưới flock ghi 4.859 note gồm shard chính, 57 backlog và 39 FUN L3 mới. Kiểm lại đúng từng key, wp, status, note. 2.698 FUN khác chỉ lưu bằng chứng trong JSON vì `_apply_mark` tự gán scope implant khi tạo khóa mới. Các số if/while trong sổ là chỉ dấu của decompiler, không phải độ phức tạp hay bằng chứng về mục đích hàm.

## 2. Splint và đường guide implant

### Từ wizard đến biến đổi hình học

- **Điều phối.** MainWindow 1400e35a0 đăng ký các bước và video cho đường cong NTI/occlusal, articulator, buccal bite, undercut, vùng nâng, anterior deprogrammer và export. Bản ghi thêm vào vector dài 16 B, end/capacity ở +248h/+250h. 1400e1e90 chọn wizard. 140565ba0/140565c50 chỉ nhận diện kiểu Nti/Michigan. 14010aaf0 phân biệt primary, single/dual và maxilla/mandible. 1404a8b90 dừng khi thiếu cả hai mẫu hàm. Không lấy tên wizard để gán thuật toán đăng ký.
- **Sự kiện.** RModelEventHandler 14048bc90, nhánh +49h bằng 0, đòi đối tượng tồn tại, hai int đầu bằng 1 và 4 bit thấp tại byte +14h khác 0. Sau đó lấy tọa độ từ int thứ 6 và 7 tính từ 0. ModelViewAdapter 14052e3e0 cập nhật đối tượng +268h, xóa cờ +278h/+279h và thu dãy tạm +230h/+238h. MinimalThicknessObserver 14036fb90 kiểm mask 1 hoặc 0x102000000000 theo loại node. Đây là điều kiện cập nhật hiển thị, không phải ngưỡng độ dày.
- **Khớp cắn.** 140549110 nhận mã 12 hoặc 13. 140555370 dựng hình articulator với chiều cao √(r²−d²/4) và góc asin(d/(2r)), hai hằng double 141883848 và 141883898. Miền thực đòi r dương và |d|≤2r. Cần kiểm dữ liệu trước khi tái hiện. Không suy ra góc bệnh nhân từ hằng hình học.
- **Ghép hình.** CPlanePlaneICP 14081cda0 nhận ứng viên với q < r², r ở +b8h. Bản ghi 80 B, chuẩn hóa trọng số +40h theo tổng khác 0. 14081d740 cho k=1/(1+s) và d=√q. Giá trị thứ hai tại +48h là 1,001−d/r ở mode 0/1 hoặc k/(k+d) ở mode 2. 141883930 là double 1,001. Chưa gán ý nghĩa vật lý cho s. Cần đo độ nhạy với ngoại lai và đổi pose trước khi dùng trong bite.

### Deprogrammer, đường cong và vỏ

**DefaultDeprogrammerGenerator**, SP 14137f3d8 slot 1 → 1403b9710, 12.841 B. Nếu 140346d50 trả false thì đầu ra rỗng. Đọc tham số float ở +58h. Gọi La/Lp và Wa/Wp là chiều dài và rộng phía trước/sau, w/h là rộng/cao gối đỡ. Với θ = guidanceAngle·π/180, đặt u = w cosθ/2, v = w sinθ/2. Tại hai biên gối có tọa độ dọc ±u, cao h±v và nửa rộng [Wp+(Wa−Wp)(Lp±u)/(La+Lp)]/2. Mép ngoài dùng nửa rộng tương ứng và mặt dưới −thickness. Duyệt sáu điểm, khép vòng, kiểm hướng qua tích vô hướng và hiệu chỉnh biên. Số chia khởi đầu max(1,2·trunc(refinementLevel)), refinementType riêng. Các float 141883ad8, 141883c60, 1418836c8 lần lượt bằng π, 180 và 0,5. Hai hệ số 1418836f0 và 1418835fc bằng 0,6 và 0,001. Không thấy chặn La+Lp bằng 0 ngay tại phép chia. Preview 1400fd030 đọc cùng góc, có dịch hiển thị 0,1 riêng. Không chuyển gối đỡ này sang sleeve.

**Path.** 140342e60/140343c50/1403451f0 lưu hoặc đọc vị trí, pháp tuyến, ID điểm, liên kết điểm/đường, trạng thái đóng và chiều dài đoạn tối đa. 1402f7820 tìm ID ở +30h, bước record 96 B. 1406ed6e0 tách N=1, chia miền theo N khi đóng hoặc N−1 khi mở. 1402f82b0 xét hình chiếu lên đoạn, chọn bình phương khoảng cách nhỏ nhất với so sánh nghiêm và nội suy tham số. Điều đó chưa xác lập chính sách lấy mẫu footprint BP.

**Chọn chế độ.** 1403d36c0 chỉ đăng ký stage khi dãy rỗng. 1403cf050 đọc +8c0h. Mode 1 theo múi đối kháng và 2 theo mặt phẳng cùng dùng 1403d2010 với callback khác nhau. Mode 3 gọi 1403d1740, xét tám đỉnh và trung bình nhóm 2/3/6/7, đổi hướng plane theo dấu. Mode 5 gọi 1403d0800 với cờ cuối bằng 1. Mode 6 gọi 1403d0d50, lấy mesh deprogrammer 140371de0, raster hóa 1403da920, giãn đầu vào nếu +15ch dương rồi trừ khỏi shape. Các mode khác đi thẳng tới kiểm kết quả, không tự suy ra mode 6. Nếu một trong hai trường +10h/+18h của kết quả thiếu thì xóa cặp +8f0h/+8f8h.

**Offset và vỏ.** 1403d0800 tái dùng cache khi +720h bật, các sai khác kiểm được nhỏ hơn nghiêm ngặt 0,001 (double 141883730, mask 1418851c0), cùng cờ và định danh. Đây là điều kiện cache. Khi tính mới, 1403cf460 dùng D = float(+158h)+float(+15ch)+double(+780h). Miền giới hạn 14040af70 nhận D+2/res, còn giãn 1405ea290 nhận D. Trừ giới hạn trước và sau giãn, có kiểm kết quả và hủy theo progress, thêm deprogrammer nếu có. Nhánh undercut dương so với 0,5/res rồi mới xét mức một voxel. Không gán tên lâm sàng cho thành phần double chưa định danh. 1403d2430 gọi cả 1403d4940 (cos π/4, cos π/16, hệ số 0,637681 và −0,362319) và 1403d3230 (huggableVertices, 3·float(+190h)). Không thấy builder relief riêng được gọi trong chuỗi này.

**Truyền thuộc tính.** 1403da610 kiểm hai kích thước vào/ra bằng nhau và không vượt mask. 1403e0490 quét cột thuận/ngược, seed có d=0, đầu rỗng d=W+H kiểu uint16, truyền nhãn 4 B. Lượt ngược so d kế tiếp < d hiện tại trước khi cộng 1 nên nhãn có thể đổi khi hai nguồn cách đều. 1403e0c60 dùng bao dưới của (x−i)²+dᵢ² theo hàng, điểm chuyển lấy thương nguyên [(j²+dⱼ²)−(i²+dᵢ²)]/[2(j−i)] rồi cộng 1. Cần probe tie, mask rỗng và tràn uint16. Đây là phép truyền giá trị gần nhất, không cung cấp dấu trong/ngoài cho SDF.

**Dữ liệu.** Descriptor proto3 SP 1418299ea lưu plane, numVoxelsPerMM float và position. CDexelPlane 141829f2d chứa width/height uint64, dãy dexel, map thuộc tính và cờ sử dụng. CDexel 14182a643 có startsInsideFlag, minimalThickness float và dãy level. SLevel 14182a77a gồm height float và handle int64. 1403c5920/1403c6b90 cho thấy cả dạng lưu mảng rời có counts, sizes, orientations, origin và voxel size. 1405dbf50 phân biệt properties, dummy và usedFlags. Không lấy trường minimalThickness để suy ra ngưỡng phẫu thuật.

### Đối chiếu BP và ImplantVN

| Thành phần | Dấu vết kiểm được | Quyết định |
|---|---|---|
| Undercut | SP 14087bf80 → 14087d400 → worker 14105bfd0, tia dọc hướng lắp, dịch 0,001, hai cờ undercut và trên giới hạn. 14034d6f0 kiểm dấu z theo cung, z=0 không đạt. BP 140b10ac0 sửa ba raster và gọi 140df5a30. | Giữ kiểm hướng và bản đồ riêng, chưa đồng nhất độ sâu ngang với tia. |
| Hugging | SP 140826120/14082a550 cho residual B+(A−B)x, x trong [0,1]. BP 140b0f150 → 140b0ff80 dùng reach max(1,5/res, 0,45·T), khe theo mode scan appliance. | Không dùng hệ số Ceres của máng nhai để đổi `ivn/guide_hug.py`. |
| Vỏ, sleeve | BP 140b0e960, 140b13140 có hình học theo implant, đường kính ngoài d+g+2h với h là lip. `ivn/guide_body.py:1085–1110` lấy Dsh bằng min tích lũy theo cột khi block, vỏ max(off−Dsh,Dsh−off−T), khoét bore theo bán kính vuông góc. | Không cộng 2/res vào khe. Giữ riêng cơ chế giới hạn miền, vỏ và lỗ. Chưa có benchmark tốc độ ngang đầu vào. |

## 3. Xuất dẫn hướng động

### Dữ liệu chung và lỗi

| Điểm kiểm | XN | NV | MN |
|---|---|---|---|
| CLI và bảng subject | 140136660, 14010e0e0 | 1401193d0, 14010d900 | 14012cff0, 14010d910 |
| Receiver, callback | 140174870, 140175b30 | 14012c910, 14012e620 | 140141ab0, 1401437c0 |
| CT và implant XML | 1401679f0, 140168a50 | 14011e470, 14011f590 | 140132610, 140133f00 |
| Bộ ghi | 140127b10 | 1401118b0 | 140112e80 |

- CLI nhận token và đường dẫn. Ba bảng cùng 14 subject NATS gồm CT DICOM/raw, ba STL (bone, intraoral, nerve), implant/virtual tooth và bảy XML (case, CT, curve, nerve, patient, plan, product). Bảng chung lớn hơn tập được gọi trong từng bộ ghi. Receiver kết nối, đăng ký, phát request rồi đợi. Khi hết hạn mà cờ tiến triển +a8h tắt thì thoát, nếu bật thì xóa để đợi tiếp. Callback đọc JSON action, nhận keep_alive, đặt +a9h và +abh khi cancel và đánh thức luồng đợi. Nhánh payload kiểm trường và địa chỉ trả lời trước ACK. Không coi lỗi parse hay hết thời gian là gói rỗng hợp lệ.
- CT gồm arraysize ba số nguyên, voxelsize, volumesize, imageposition, inversevolumetransform, window/level và boneisosurfacehu. Implant gồm tooth, position có origin/yaxis/zaxis, kích thước, tệp STL và thông tin sản phẩm. Thấy kiểm mở file, root, phần tử điểm thiếu và lỗi chuyển đổi stoi/stod. Ở XN 140168a50, lệnh đọc ba double không kiểm trực tiếp số phần tử trả về. Chưa thấy đủ kiểm giá trị hữu hạn, trực chuẩn hai trục hay w khác 0 trước chia. Khi tái hiện phải kiểm các điều kiện này ở biên dữ liệu.
- XN 14016c440 và NV 1401208c0 lấy x=y×z, M có các cột x,y,z,o+p và hàng cuối (0,0,0,1). Không chuẩn hóa ngầm. XN dùng p=imageposition. NV dùng p=0 trước biến đổi thể tích. Không có bằng chứng p tương đương trực tiếp gốc CBCT_LPS của ImplantVN.

### XNav

140127b10 điều phối CT 14011bc60, DICOM 14011c980, IOS 14011df00, implant 14011d0f0, virtual tooth 1401206b0, nerve 14011f090, thông tin case/patient/plan/product, 14012f720, tên tệp 140124a50, ghi 140125330 và kết thúc zip 140166280. Cờ +a18h phân nhánh sao chép hoặc bọc đầu ra 140127810. Khi không mở được zip tạm có exception. Không trích dữ liệu mật.

1. Implant và răng ảo có stride lần lượt 0x150 và 0x110. 140119920 nhân phải M với B đọc từ 140787000 (16 double), được C=[x,−z,y,o+p]. 140129cb0 đặt hai chiều 4 và 16 giá trị theo hàng. IOS cũng đi qua hàm ghi ma trận nhưng không suy diễn cùng B. FDI thực sự bắt đầu tại **1405d8420**, kết thúc 1405d851f kể cả byte cuối. Hai cặp trước tại 1405d8410 không thuộc 32 cặp. Tra cứu thất bại tới out_of_range. Các dải Universal 1–8, 9–16, 17–24, 25–32 lần lượt khớp 18→11, 21→28, 38→31, 41→48.
2. 140169ae0 đọc hai phía dây thần kinh. 14011f090 cộng p vào từng tọa độ, giữ đường kính, nối UUID cha/con. Descriptor 1405db443 xác nhận trường 1 là điểm CT double, 2 là đường kính double, 3–5 là chuỗi định danh.
3. Đọc FileDescriptorProto nhúng bằng độ dài varint, lấy từng DescriptorProto rồi số trường, label, type, type_name và FieldOptions. Khớp 96/96 lớp xnav trong shard. Không có khai báo syntax trong Transform.proto ở 1405e3940, áp dụng mặc định proto2. **RowMajorMatrixPB 1405e3959** có row và col bắt buộc, field 1/2 đều sint32 (type 17). Field 3 repeated double có option số 2 bằng 1, đóng gói tường minh. 140165240 tính độ dài ZigZag và 140165340 thực hiện dịch, XOR dấu, ghi tag 0x1a và số byte 8N. Đây là hai bằng chứng độc lập trong cùng file cho kích thước và cách đóng gói.
4. ImplantPB 1405daadd có 23 trường. Field 1 sint32, 2 ma trận, 3–5 length/apicalDiam/occlusalDiam đều double, 10 UUID, 14 deepestDrilledDepth double, 15 isLocked bool, 16 offset double, 17 liên kết răng ảo, 19 góc xoay double. PlanPB 1405e2192 có **47 trường**, số lớn nhất 49, khuyết 21 và 27. Field 5/6/8/9 lần lượt là dãy implant/răng/nerve/fiducial, 12 protoVersion bắt buộc sint32. SurgeryPB 1405e2ce9 yêu cầu protoVersion field 1, có planFileName 2, calibrations 4, attachments 27, tracked tools 28. 14012f720 ghi cùng literal 0x5c0e6d tại +9b8h và +83ch, không dùng literal này làm phiên bản schema ImplantVN.

**Fiducial và calibration.** FiducialsDataPB 1405db7f4 chứa điểm, jaw, thiết lập CT/optical, clip, transform, khoảng cách và cờ excluded/confirmed/overlap. 1405db73c lưu vị trí, UUID, transform và hai khoảng cách đầu mũi. 1405e1e23 lưu chỉ số constellation/clip cùng dãy điểm 3D. 1405e399a TransformPB có ma trận bắt buộc, timestamp, frame nguồn/đích và validity. 1405d8d95 lưu validity, transform tương đối, số ước lượng/inlier, độ lệch chuẩn và cực đại. 1405d977a có RMS pivot, 1405d95dc có cặp trục và chỉ số inlier, 1405d8f1f là thông số mũi. Đây là khả năng biểu diễn. Chỉ thấy ba caller trực tiếp của 140129cb0 là implant, IOS và răng ảo. Không có yêu cầu riêng lấy calibration trong 14 subject. Chưa xác nhận bộ ghi thực hiện fit fiducial, xác thực calibration hay điền mọi trường. Không suy ra tính sẵn sàng định vị.

### Navident

1401118b0 lấy CT, case và implant qua 140115cf0/140115e50/140115fb0. 140110bc0 nhân R=A·M với A=inversevolumetransform. Đặt π chia ba thành phần đầu cho w. Collar=π(R·(0,0,0,1)), P₁=π(R·(0,1,0,1)), Apex=Collar−Length·(P₁−Collar). Với R rigid, hướng tới chóp là −y sau biến đổi. Chia w hai lần, không dùng hiệu của hai điểm chưa chia.

Ghi implants.xml trong zip, Patient có SeriesUID, Implant có name, ToothNum giữ số nguồn, Manufacturer, Type, Length, OcclusalDiameter, ApicalDiameter, Collar và Apex có con x/y/z. Xác minh các tên ngắn ở 1403982f8, 140398320, 140398360–36c. Nhánh đọc đầu vào và mở zip tạm có lỗi riêng. Không thấy chuỗi fiducial/calibrat trong PE ASCII hoặc UTF-16LE, cũng không thấy nhánh xử lý tương ứng tại bộ ghi. Không kết luận về phần mềm nhận.

### Mininavident

140112e80 lấy ảnh raw qua 140121470, header buffer 512 B ghi kích thước, voxel size, ngày nếu tm_year dương và mốc IMAGEDATA. Chỉ ghi số byte thực của header trước dữ liệu. Nhánh giá trị +8 bằng 2 lấy bone.stl qua 14011ef40. 140124930 nhận implant, 1401253d0/140125780 nhận thông tin và lưới nerve, 14011f930 lấy curve.

- planning.xml phiên bản 1.0 theo 1403ae2dc. Có phần mềm, ngày giờ UTC, định danh ca, nerveR/L, các controlpoint và treatment gồm CT level/window, đường tái tạo và implant. Mỗi implant có articleid/tooth, hãng, tên, đường kính, dài và ba bộ ba origin/yaxis/zaxis từ vị trí 0/3/6 của dãy double, định dạng %f. Tên STL đánh số từ 1. Không thấy phép nhân B hoặc A tại chỗ ghi.
- **content.xml riêng** chứa contents, creationdate UTC, files và checksum. 1401316c0 ghi ustar với số bát phân. 140112680 dựng tar. Cờ +18h tắt thì chuyển tar, bật thì đi qua tar.gz và 140112130, đầu ra có dấu Salted__ và xử lý khối 1.024 B. Cả MN 1403af988 và XN 1405d8850 đều có tùy chọn no-encryption. Không tái tạo đóng gói của hãng. Không có chuỗi fiducial/calibrat theo phép quét như NV.

## 4. Kiểm định 57 lớp backlog

Tái dựng hai chiều tới seed scope implant với 0–2 cạnh, đối chiếu cả base và địa chỉ dùng chung. Khoảng cách 0 có thể chỉ là cùng hàm hủy hoặc thunk. Xem `backlog` trong JSON cho từng lớp theo thứ tự nguồn. Sửa note bằng mark-batch, giữ scope do coverage.py phân loại.

| Bằng chứng | Kết luận kỹ thuật |
|---|---|
| BP CScanbodyOrthoPlaneDraggerHolder chung 140e897e0/140e89960 với CScanbodyImplantPlaneDraggerHolder. COrthoPlaneDraggerHolder kế thừa CImplantDraggerHolder và chung 140e85360 với CImplantPlaneDraggerHolder. | Dùng chung thao tác trên mặt phẳng. Không loại khỏi nghiên cứu tương tác implant. |
| Các COrthoSlice đi qua 140c77bb0 → 140c7aad0 tạo texture RGBA. 1409104c0 khởi tạo GL chung CVolumeRendererWindow. 140558dc0 chung CImplantSliceModelVisualizer. 140e74c60 → 140e73170 cập nhật hiển thị nerve. | Dùng chung lớp xem lát cắt. Ở CImplantsOrthoView/CScanbodiesOrthoView chỉ riêng 140cc6a90 là hàm hủy, cần đọc thêm base trước khi gán vai trò. |
| COrthoGuideGeneratorBase cùng CImplantGuideGenerator dùng 140b0e960/140b0f150. 140c64e50 và 140c649b0 qua 140df5a30 → 140eaa9e0 sửa spike. COrthoModelCut 140e60930 → 140eb47b0. | Dùng chung bộ dựng, sửa raster và cắt. Phần tử bracket/button vẫn riêng. 14099fb90 của snapshot nút dùng chung CGuideWindowsSnapshot, không chứng minh hình học hai loại giống nhau. |
| CApprovePlanOrtho 14003ca50 → 14003c7b0 case 1 → 1400de9c0 dùng QPrinter/PDFPrintDir. | Hạ tầng PDF dùng chung, không có bằng chứng đây là cổng duyệt implant. |
| COrthodoncyReport 140062c60 → 1407c87e0 báo cáo chỉnh nha → CBracketsManager 1409fc200 duyệt cây tìm node có con trỏ tại +30h khác 0. | Từ khóa report tạo seed. Giữ nghiệp vụ bracket ở backlog. |
| CAD IxNightGuardsEvent 180d226f0 trùng slot 6 B với IxMeshLabelEvent. Các scene chọn bracket chia sẻ nhiều base OSG. | Chỉ có bằng chứng hạ tầng sự kiện hoặc hiển thị, không gán công thức guide. |

## 5. OSS, mã hiện tại và kiểm tra độc lập cần làm

Quét 1.601 file .rs/.py/.ts thuộc cả 13 repo ở `~/Desktop/implant/opensource`, bỏ .git, node_modules, .venv và target. Không khớp XNav, Navident, RowMajorMatrixPB hoặc DefaultDeprogrammerGenerator. Đọc sâu các đối chiếu sau.

- `DentCraft/crates/dentcraft-design/src/axis.rs:114–166` tính độ sâu ngang theo đỉnh và diện tích tam giác bị che tại trọng tâm, xếp trục theo diện tích, phân vị góc và độ nghiêng. `ivn/insertion.py` có tìm hướng và đo undercut. Cần so cùng mesh, cả vùng hẹp, pose nghiêng và đảo cung. Không đồng nhất độ sâu ngang với nhãn đỉnh của SP.
- `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:506–535` kiểm số cặp rồi dùng vtkLandmarkTransform rigid source→target. `Dental-CBCT-Viewer/src/core/registrationError.ts:81–184` đo phân bố điểm, trả vô cực khi trục suy biến mà đích lệch trục. Có thể dùng cho phantom điểm trùng, thẳng hàng và lệch tâm. Không dùng FRE thay chứng cứ calibration thiết bị.
- `ivn/nav_export.py:547–611` có M, hoán trục và FDI. Quy ước y BSP bằng đối hướng trục platform→apex là giả định của adapter. `ivn/xnav_case_export.py:43–76` ghi JSON và tar nghiên cứu, dùng chuẩn các cột affine cho spacing. `config/presets/nav_export_research.json` đánh dấu p=0 là ESTIMATED. Chưa chứng minh tương đương frame với hãng. Giữ ràng buộc rigid và không tạo bản xuất điều trị.

| Probe nội bộ | Đáp án suy ra | Đo được |
|---|---|---|
| 32 cặp ở 1405d8420 so với fdi_to_universal | 32 trùng | 32/32 |
| o=(1,2,3), p=(4,5,6), y=e₂, z=e₃, so với B đọc từ PE | C=[e₁,−e₃,e₂,(5,7,9)] | max sai số tuyệt đối 0 |
| encode_row_major_matrix_pb mặc định, I₄ | chặn khi chưa khai báo | XNavUndecodedError |
| Ép packed_doubles=True và row_col_as_varint=True | 135 B, ZigZag(4)=8, tiền tố 08 08 10 08 1a 80 01 | 135 B, 08 04 10 04 1a 80 01, giải sint32 ra 2×2 |

Ưu tiên kiểm chéo bằng decoder protobuf độc lập với 16 double và kích thước sai. Kiểm thêm A có quay và tịnh tiến không giao hoán, w=0, trục song song, FDI ngoài bảng, lỗi timeout/cancel và các biên cache, mask đã nêu. Không có phép thử tương thích thiết bị. Không thay đổi G1–G3.

**Kiểm hồi quy chọn lọc.** Python chung chạy test_nav_export, test_insertion, test_guide_window, test_guide_body với 136 passed, 2 skipped. Chạy lại đúng hai test VTK bị bỏ qua bằng PythonSlicer 3.9 và pytest 8.4.2 có sẵn cho Slicer, 2 passed, 28 deselected. Đây là test synthetic. Chưa chạy toàn bộ bộ test hoặc thực hiện kiểm chéo khác hãng.
