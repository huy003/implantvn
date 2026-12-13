# R-18 — Splint và ba bộ xuất điều hướng

**Kết luận.** Tìm thấy nơi BlueSkyPlan tạo cả hai trường CT và trục implant trước khi gửi qua NATS. XNav cộng vị trí ảnh vào gốc implant. Navident áp dụng cả ma trận nghịch đảo. Hai cách này cho vị trí khác nhau khi phần quay tác động lên gốc implant. Mininavident còn dịch nửa voxel trên một số loại dữ liệu. Chưa có căn cứ gán chung một phép đổi LPS/RAS, thay preset của ImplantVN hoặc xác nhận hiệu chuẩn thiết bị.

## Phạm vi và cách kiểm lại

Nghiên cứu tĩnh ngày 13/12/2026. Không sửa runtime, preset, contract hay tracker. [Hồ sơ JSON](R-18_new_gaps.json) lưu checksum shard, khóa manifest, số dòng gốc tính từ 1, địa chỉ, mức và ghi chú từng mục. Mức của lớp phản ánh thân phương thức đã đọc, không bảo đảm mọi slot ảo đã được giải mã. L2 ghi đường rẽ, thao tác dữ liệu hoặc điều phối đã thấy. L3 ghi chi tiết công thức, layout hoặc hằng đã kiểm. Không suy diễn mức L3 cho cả module.

| Shard hoặc tập con | Đã đọc / tổng | L2 | L3 |
|---|---:|---:|---:|
| R-18_Splint_Exports_L23, toàn bộ là lớp SP | 184 / 184 | 173 | 11 |
| R-18_hidden_FUN_L23 | 169 / 2.257 | 159 | 10 |
| Trong số hàm đã đọc, SP | 96 | 93 | 3 |
| MN | 31 | 27 | 4 |
| NV | 18 | 17 | 1 |
| XN | 24 | 22 | 2 |

- Đã đối chiếu 10 lô 38, 38, 37, 34, 37, 35, 30, 33, 40, 31 với `x/kb/coverage_manifest.json` sau `coverage.py mark-batch`, cùng `wp=R-18`. Không gán mức theo tên hoặc kích thước.
- Một bước gọi nếu `hop_from_imp=1` **hoặc** `hop_to_imp=1`. Đã đọc 132/1.107, gồm đủ 54/54 của ba bộ xuất và 15/15 SP có cả hai chiều bằng 1. Sắp giảm dần theo `size`, giữ thứ tự shard khi bằng nhau, đã phủ 40 mục đầu của hợp trên, 35 mục đầu theo chiều từ lõi và 41 mục đầu toàn shard. Các nhóm giao nhau. Còn 2.088 hàm ngoài đợt này, trong đó 975 hàm một bước.
- Đọc `/Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/inspect_db.py` qua `class-dump` và `fn-dump` trên `x/tech/functions.sqlite?immutable=1`, tra thêm `class_methods`, `meta_xrefs`. Khi đọc nhiều mục, gọi cùng hai hàm dump với truy vấn khóa module chính xác và filename theo VA. Đối chiếu tám VA không có pseudocode bằng assembly PE. Chỉ ghi L2 cho nhánh đã đọc ở SP 140c25350/1400cb0e0, MN và XN 1400680a0/1400ba940, NV 140067ae0/1400ba380.
- Kiểm SHA-256 sáu PE trong `01_Original_Archive-004.7z` khớp `x/tools/output/inventory/unique_binaries.csv`. SP là `BlueSkyPlan/Launcher/Splint.exe`. Trong `BlueSkyPlan/BlueSkyPlan4/`, BP là BlueSkyPlan.exe, CAD là BSP_CAD.dll, XN/NV/MN lần lượt là XNavExport.exe, NavidentExport.exe và MininavidentExport.exe. Đọc lệnh bằng objdump, tra section chứa RVA rồi lấy byte tại PointerToRawData + RVA − VirtualAddress, little-endian theo độ rộng toán hạng. `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/Launcher_ChangeLogSplint.txt` ghi thay đổi offset và step, không đủ để đặt giá trị mặc định.
- Địa chỉ rút gọn sáu chữ số trong từng module EXE có tiền tố 140. Offset có hậu tố h là hex. Mã và tài sản gốc chỉ đọc tại chỗ.

## 1. Splint từ đối tượng lưu trữ tới lưới

| Lớp SP | Bằng chứng | Ý nghĩa khi kiểm lại |
|---|---|---|
| data::CModelCurvesManager | 313f10 duyệt weak reference từng cặp 16 B, dừng thử giữ khi strong bằng 0, cast CModelCurveNode. 28ea80 kiểm tiền tố và cảnh báo undo. | Mục hết hạn không cung cấp điểm đường cong. |
| data::CRasterizedModelsManager | 3be6b0 giữ owner +50h nếu có, cấp creator 28h cho CRasterizedModelNode qua 3c0900 → 7b2180. | Tách đăng ký node khỏi thao tác raster 3da920. |
| data::CrownManager | 3a27a0 dựng creator 38h, hai bộ đếm ban đầu 1, chuyển 7b2180. 28fb90 duyệt cặp tại +288h..+290h. | Creator không chứa thuật toán tạo hình mão. |
| data::MeasurementManager | 3a6070 → 3a8750 → 7b2180. 290910 dịch dãy và lùi end 10h. 3ac520 tính giá trị. | Tách vòng đời phép đo khỏi phép đo góc. |
| data::ModelManager | 26dca0 thử giữ weak reference rồi cast ModelStorageEntry. Chỉ sau thành công mới cấp 130h cho ModelCutEntry và nối ChangeInterpreter. 26e1a0 tạo creator. | Kiểm trường hợp sai kiểu và owner hết hạn trước khi cắt. |

**Đo và đăng ký.** 3ac520 chọn theo +4a8h. Mode 0 lấy chuẩn hiệu hai điểm, mode 1 dùng acos((u·v)/(|u||v|))·180/π qua 0a8110, 0f8d80 và double 141883b58/1418839f0. Giá trị khác +568h mới cập nhật và OR 20h. Không thấy chặn mẫu số 0 hay kẹp miền acos tại phép tính. 382e10 đọc nguồn +2c8h cho buccal bite, 383d90 thêm +2f0h cho dual. Cả hai kiểm chỉ số âm và dãy +350h/+358h. 819d90 gọi 81a8f0 ở mode 1, 81b158 nhân hai det3 từ 1a4bf0, 81b16a chọn −1 khi tích âm. Dấu này riêng lẻ không chứng minh đăng ký hợp lệ. Giữ kiểm chirality và độ mơ hồ trong `ivn/bite.py`.

**Deprogrammer.** Slot 1 tại 14137f3d8 → 3b9710. Nếu 346d50 thất bại thì kết quả rỗng. Gọi La,Lp và Wa,Wp là chiều dài và rộng phía trước, phía sau. Với gối rộng w, cao h, θ = float(+58h)/180·π, u = w cosθ/2 và v = w sinθ/2. Biên gối tại ±u có cao h±v và nửa rộng (Wp+(Wa−Wp)(Lp±u)/(La+Lp))/2. Kiểm hướng và khép vòng qua sáu điểm, mặt dưới ở −thickness. Các hằng 141883c60/141883ad8/1418836c8 là f32 180, π và 0,5. Trường hợp La+Lp bằng 0 cần kiểm riêng trước khi tái sử dụng.

**Hình dạng và relief.** SP 09e010 chuyển dữ liệu +440h qua 3cf380 → 3cf230. Hàm sau lấy nghịch đảo float +100h, trả đầu ra rỗng khi kết quả trung gian thiếu hoặc 4019d0 thất bại. 3cf050 điều phối qua +8c0h. Mode 5 đi 3d0800, mode 6 đi 3d0d50 → 371de0 → 3da920, chỉ gọi giãn 5ea290 trên nhánh +15ch dương trước phép trừ. Không hoán đổi hai mode.

- 3d0800 kiểm cache +720h, định danh, cờ và |Δ| < 0,001. 3d08a6 nhảy khi bằng biên hoặc vượt biên, mask 1418851c0 và double 141883730. Đây là điều kiện tái sử dụng kết quả.
- 3cf460 cộng hai float +158h và +15ch trước khi cộng double +780h thành D. 40af70 nhận D+2/res để lập miền giới hạn, 5ea290 nhận D để giãn. 404590 giữ dãy chỉ số dài nhất, so sánh nghiêm ngặt nên không thay khi bằng nhau. Chưa định danh lâm sàng thành phần +780h.
- 5e3020 ở CMCVolume dùng i+0,5 rồi cộng shift ở X, Y và Z có nhân bước +28h/+30h (ASM 5e303a..73). Chỉ kết luận cho slot này. 5e3870 kiểm +98h và chỉ số, z=k−1+float(+a8h), truyền khoảng [z−FLT_MIN,z+1−FLT_MIN] tới 5d9640, 5e38fd dùng so sánh nghiêm ngặt >0,5. FLT_MIN là số chuẩn hóa dương nhỏ nhất, khác epsilon.
- 3d7e30 tạo mesh từ rmodel. 3e3080 xen hai hệ số f32 0,5 và −0,4 trong 4 rồi 10 vòng, giữa hai lượt gọi 3dc770 với f64 0,0001 và 1. 3ec360 nhận max(4,trunc(0,1f·N)). Xem 3d7ec3..3d7fa5 và 1418836c8/141883cf0/141883700/141883920/141883658.

**Phân biệt với guide.** BP CGuideGenerator b0ff80 gọi b10290, tra 78ch và chuẩn bị bbe0d0. Với h lấy từ float +1ch của record và res tại +1a0h, tầm tác động là max(1,5/res, 0,45h). Một đối số riêng là 0,3h. Các double tương ứng ở 14279f6d0/14279f4c0/14279f450. `ivn/guide_hug.py:103–108` khớp công thức tầm tác động. Không thay bằng D, nửa voxel hoặc ngưỡng cache của Splint.

## 2. R-13-03 — nơi tạo frame CT và implant

### BP phát dữ liệu

1. Xref 14275c030 (`imageposition`) từ 14077e74a và 14275c000 (`inversevolumetransform`) từ 14077e871 dẫn tới `bsp::nats::NavigationDataProvider` slot 13, 14077e180. Đây là thân tạo XML `ctscaninforoot`. Dispatch ảo, bảng caller trực tiếp trống. Chưa quan sát runtime định tuyến từng yêu cầu.
2. 907440 tra id 65h, 09fb70 lấy holder CDensityData, đọc ma trận OSG G tại +358h. ad1cd0 kiểm lệch gantry ≥0,001 (14279f208), cờ +354h. Với id 776h, 1d2760 lấy CVolumeTransformation, 577f50 chép V từ 16 qword +8h..+80h. Có đường ghi V sau căn chỉnh ở 786190/787a40 qua a7ea80, và đường d60680/d61520 chuyển vị ma trận tại +400h qua 1bdb00 hoặc ngay trong thân. Cần biết trạng thái project khi xuất.
3. Tại 77e6e4..77e6fb, toán hạng trái là G, phải là V. 77e70c lấy nghịch đảo. 77e713..77e727 tạo Vec3f toàn 0 và 77e744 gọi preMult. Kết quả p ghi bằng ba %f. Sau khi nhả và lấy lại 776h, 77e842/77e859 nhân và đảo lần nữa. 0c90a0 chép theo thứ tự 0,4,8,12 rồi các hàng tiếp theo để ghi XML.
4. Theo quy ước vector hàng OSG, Q=(G·V)⁻¹. Dùng vector cột cho bộ nhận thì **A=Qᵀ**. Với e₄=(0,0,0,1)ᵀ và π chia xyz cho w, **p≈π(Ae₄)** khi hai lượt đọc cùng trạng thái và w khác 0. Sai khác có thể do Vec3f và định dạng %f. Không đồng nhất p với DICOM ImagePositionPatient. Không giả định G luôn rigid khi có hiệu chỉnh gantry.
5. Slot 6 tại 781c40 tra id 4b1h+i, 09f7b0 lấy holder CImplant +8h, ma trận local H tại +10h. 78291b..782926 đặt bản sao ở stack +500h. Ký hiệu r₀..r₃ là ba thành phần đầu từng hàng H đánh số từ 0.

| Trường | Chuỗi BP | Đọc stack và lệnh | Kết quả |
|---|---|---|---|
| origin | 142722210 | +560h/+568h | o=r₃ |
| yaxis | 142722218 | +540h/+548h, XORPD 7829b1/7829c1 | y=−r₂ |
| zaxis | 1427221ec | +500h/+508h, XORPD 782a19/782a29 | z=−r₀ |

781f78 nạp xmm9 từ 1427a1820, cả hai qword là 8000000000000000h. Đây là đổi dấu các trục local. Nếu cơ sở trực chuẩn thuận thì x=y×z=r₁. Chưa có cặp landmark cùng project để xác lập H trong CBCT_LPS.

### Ba bộ nhận

**XN.** 127b10 → 11bc60 → 1679f0. Mười sáu double đầu của CT vào +570h, ba phần tử 16h..18h vào +620h/+628h/+630h. 11d0f0 → 16c440 dùng p ở +620h dựng M(p)=[y×z, y, z, o+p] với hàng cuối (0,0,0,1), không chuẩn hóa. 119920 nhân phải B (16 double tại 140787000). 129cb0 ghi 4×4 theo hàng. **C=M(p)B=[r₁, r₀, −r₂, o+p]** theo giả thiết trực chuẩn trên. ImplantPB 1405daadd dùng trường 2 cho ma trận. Ba caller trực tiếp của 129cb0 là implant, virtual tooth và IOS. Không áp B cho IOS chỉ dựa vào hàm ghi chung.

**NV.** 1118b0 gọi 115e50, 115cf0 và 115fb0 để lấy case, CT và implant. 11e470 → 120430 đặt I₄ trước khi đọc bốn hàng %lf. Chưa chứng minh mọi lần parse kiểm đủ số phần tử. 1208c0 dùng p=0. Tại 110bc0, R=A·M(0), Collar=π(Re₄), Apex=Collar−L·(π(R·(0,1,0,1)ᵀ)−Collar). Hai phép chia w độc lập. Ghi Collar và Apex dạng x,y,z trong implants.xml. Với A rigid, cùng p và bỏ qua sai số làm tròn, **Collar−C[:3,3]=(Arot−I)o**. Chỉ kiểm tịnh tiến sẽ bỏ lọt sai thứ tự nhân.

**MN.** 112e80 → 124930 dùng cache +58h, 134b80/133f00 đọc origin, yaxis, zaxis. planning.xml ghi nhóm double 0/3/6 bằng %f, không thấy bù tại chỗ ghi. 11ff60 lấy tên STL tại +68h trong record bước 150h, chuyển stream trực tiếp. Phân biệt đường này với BP 2298c0 xuất genxa, nơi gốc có cộng dịch từ 1ec4b0 → 0cc540, ô 3/7/11. Ba spacing +58h/+60h/+68h được đảo dấu bằng 1427a1820 rồi nhân **+0,5** tại 14279f4e0.

| Đối tượng MN | Bằng chứng tại bộ nhận |
|---|---|
| CT | 124450, cache +1e0h → 132550 → 132610. +120h/+128h/+130h lấy voxelsize tại chỉ số 10h..12h. Kích thước volume và imageposition lần lượt ở 13h..15h và 16h..18h. |
| Curve | 11f930 khi +20h=0 trừ voxelsize/2 trên xyz, bước 32 B, giữ double thứ tư. Hằng 1403af798=0,5. |
| Nerve | 120b60 → 1253d0 chọn bản ghi 64 B theo bên, thiếu trả mã 2. Trừ cùng dịch tại nguồn trước memmove. 1253d0 hạ cờ +99h khi nạp. Gọi lại cùng bên trên cùng cache có nguy cơ dịch hai lần. Luồng chính duyệt hai bên, chưa quan sát lỗi lặp. |
| Mesh | 11ef40 (bone), 1200b0 (IOS), 125780 (nerve STL) gọi 122dc0, dùng mask 1403af7e0 và hệ số nửa tại 1403af7d0. 136320 cộng delta float vào đỉnh bước 12 B. Không suy rộng sang implant STL. |

**Hệ quả cho ImplantVN.** `ivn/nav_export.py:547–596` khớp M và B. Adapter chọn y=−axis_lps và z=cột thứ hai của matrix_4x4. Nếu các cột local ImplantVN lần lượt tương ứng r₀,r₁,r₂ thì lựa chọn z khác BP, làm đổi góc xoay quanh trục dù cùng hướng chóp. Giả thiết tương ứng cột chưa được chứng minh. Giữ `config/presets/nav_export_research.json` p=0 ở mức ESTIMATED và `ivn/xnav_case_export.py` chỉ xuất nghiên cứu. Mọi đổi LPS/RAS phải qua `ivn.frames`, kiểm rigid trước khi dùng pose.

## 3. R-13-04 — điều kiện để ghi dữ liệu hiệu chuẩn

| XN | Descriptor PE | Điều kiện trong serializer | Vị trí tính từ đối tượng exporter |
|---|---|---|---|
| PlanPB | 1405e2192, fiducialData lặp, tag 9, FiducialsDataPB | 15f760 cần bit 10h ở +10h và count +88h khác 0. Đọc danh sách +80h, gọi 4fa300 với tag 9. | base +6b0h, mask +6c0h, danh sách +730h, count +738h |
| SurgeryPB | 1405e2ce9, calibrations tùy chọn, tag 4, Calibrations | 1638e0 cần bit 1000h ở +10h rồi dùng con trỏ +88h gọi 4fa300 với tag 4. | base +920h, mask +930h, con trỏ +9a8h |

Theo 127b10, các lần OR quan sát trên Plan gồm 1, 2, 8 ở 11d0f0/1206b0/11f090, 8000000h ở 11bc60, 2000000h ở nhánh 11df00/12b250, 800h và 40000000h ở 12f720. Tại 12f720, 10h và 4000h ghi vào **Surgery**. Bit 10h này không bật fiducialData của Plan. Chưa thấy bằng chứng dương tính cho cả điều kiện và payload tương ứng. Không loại trừ đối tượng nạp sẵn hoặc đường gián tiếp. Cần đối chứng độc lập bằng gói thử có và không có điểm chuẩn, kiểm tag, frame, validity, số điểm và dữ liệu thực tế. Giữ trạng thái chưa xác định về hiệu chuẩn.

## 4. Đối chiếu OSS và kiểm toán số

Tìm trong .py/.ts/.rs của 13 repo tại `/Users/dinhphuhuy/Desktop/implant/opensource/` theo XNav, Navident, FiducialsDataPB, RowMajorMatrixPB và DefaultDeprogrammerGenerator không thấy triển khai trùng tên. Đọc trực tiếp các cách xử lý liên quan.

- `dentistry-implant-planner/worker/rtstruct.py:89–98,168–171` dùng origin và direction·diag(spacing). Đây là đối chứng voxel → tọa độ vật lý. Không xác nhận trạng thái V của project.
- `Dental-CBCT-Viewer/src/core/dicomLoader.ts:67–82,184` xử lý thứ tự lát theo Z. Chỉ kiểm thứ tự lát không phân biệt được quay local và dịch nửa voxel.
- `DentCraft/crates/dentcraft-design/src/axis.rs:114–156,440–469` lấy mẫu diện tích undercut và loại ứng viên theo dung sai. Không có căn cứ chuyển dung sai đó thành relief hoặc ngưỡng cache. Dùng BSR làm chuẩn mô tả. Chưa có so tốc độ trên đầu vào đồng nhất.

**Kiểm mẫu R-11..R-15.** Dùng Random(18) chọn lần lượt từ cặp BP 14279f208/14279f4e0, bộ CAD 180e2c4b8/180e23040/180e231ac và cặp SP 141883700/141883730. Giải thêm literal R-14 và quét 256 mã R-15. Không thấy sai lệch hằng trong mẫu này.

| Hồ sơ | Kiểm lại | Giá trị |
|---|---|---|
| R-11 | BP ad1cd0, f64 14279f208 | 0,001, nhánh gantry ≥ |
| R-12 | CAD 1800bb10d..1800bb126, f32 180e2c4b8 | 0,002500000176951289, hệ số lân cận 1 và 10 |
| R-13 | SP 3d0800, f64 141883730 | 0,001, cache cần < |
| R-14 | BP 2001d0, 4010000000000000h, 3fe0000000000000h, bfe051eb851eb852h | 4, 0,5 và −0,51. Khác lượt làm mượt SP 3d7e30. |
| R-15 | BP f08570, bit (m−9) của 800000000001841h khi 0≤m−9<60, thêm 54h | {9,15,20,21,68,84} |

**Probe tổng hợp.** Dùng o=(2,3,5), p=(7,11,13), cơ sở implant đơn vị. Tính C bằng `bsp_matrix` và `xnav_matrix`, R bằng tích NumPy, kiểm `frames.assert_rigid` cho A, M, C và R. Các hàng MN và cache chỉ kiểm biểu thức số. Không chạy PE để đo.

| Phép thử | Đáp án giải tích | Đo được |
|---|---|---|
| A chỉ tịnh tiến p | C và Collar cùng (9,14,18) | (9,14,18) cho cả hai |
| A quay +90° quanh Z rồi dịch p | Collar (4,13,18), lệch XN (−5,−1,0) | (4,13,18), lệch (−5,−1,0) |
| C với H có phần quay đơn vị | ba cột e₂, e₁, −e₃ | e₂, e₁, −e₃ |
| MN trừ nửa spacing (0.2,0.4,0.8) từ o | (1.9,2.8,4.6) | (1.9,2.8,4.6) |
| Cache, nextafter ngay dưới, đúng và ngay trên 0,001 | nhận, loại, loại | nhận, loại, loại |

Không thay G1–G3. Kiểm thử hồi quy Python và đọc tĩnh không xác nhận tương thích thiết bị. Không chạy ca mẫu Slicer trong WP chỉ ghi tài liệu này. Chưa kiểm chéo độc lập, chưa nghiệm thu lâm sàng.
