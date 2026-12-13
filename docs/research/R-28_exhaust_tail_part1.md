# R-28 · Đọc phần cuối manifest BSR, phần 1

Nghiên cứu tĩnh ngày 13/12/2026. Các số dòng dưới đây tính từ 1 trong `x/kb/exhaust/shards/R-28_codex1.jsonl`. BP là BlueSkyPlan.exe, CAD là BSP_CAD.dll, SP là Splint.exe. Mỗi địa chỉ là VA trong đúng binary. Các số sau dấu + ở trường dữ liệu là offset hex.

## Những điểm có thể ảnh hưởng đến chuyển giao

### Hình học mặt và lưới

- Dòng 3, BP UniformRemesherT, slot 4 và 5 tại `14093f710`, `14093f630`. Cộng ba bình phương hiệu tọa độ float rồi so **nghiêm ngặt** với trường +44 (dài nếu lớn hơn), +4c (ngắn nếu nhỏ hơn). Bằng ngưỡng thì cả phép so tương ứng trả sai. Slot 3 `14093f060` dùng trọng số dự phòng 1/3 từ `14279f10c` khi không lấy được trọng số tam giác, thiếu đối tượng tra cứu thì ném ngoại lệ. Dòng 6 `140c41bb0` đặt điểm giữa cạnh bằng nửa tổng từng tọa độ (`14279f4e0`). Không suy ngưỡng chiều dài tuyến tính từ các trường bình phương. Slicer-FSP `Modules/RegisterModule/RegisterModule.py:684–712` ước số điểm bằng diện tích chia 0,433 lần bình phương độ phân giải, phân cụm pyacvd rồi đo trung bình cạnh. Trung bình không bảo đảm hai cận từng cạnh. Giữ kiểm tra riêng của `ivn/mesh_ops.py`, chưa có benchmark thay thế.
- Dòng 207, BP `1404096c0`, nhận cả cạnh tam giác khi kiểm tra tọa độ barycentric u,v không âm và u+v ≤ 1. Nếu dùng để đếm giao tia cần kiểm tra riêng cạnh chung và đỉnh chung. Dòng 336, CAD `1801a4f90`, CutInsideSplineLoop cần trên hai điểm, số điểm lấy từ (maxId+1)/components. Một nhánh remesh gọi `1801abf20` với float 0,05 tại `180e23018`. Chưa gán đại lượng này cho sai số hay kích thước cạnh.
- Dòng 310, CAD `1801a8690 → 1801a27e0`. Với d là giá trị mảng, T và A là hai tham số vô hướng, đặt x = 2 clamp(1−d/T,0,1)−1. Hệ số tại đây là A(1+1,5x/(0,5+|x|))/2. Hằng c = −0,5 tại `180e2cdb8`, 1/2 tại `180e23030`. Nhánh kiểm hướng chỉ ghi điểm dịch khi atan2(độ dài tích có hướng, tích vô hướng) < π/2 (`180e249e8`). Hệ số đạt A, A/2, 0 ở d/T bằng 0, 1/2, 1. Cần xác định chính xác nơi khởi tạo mảng trước khi gán nghĩa lâm sàng. `ivn/crown_bottom.py:216–219,678–682` có hàm hữu tỉ tổng quát và dùng chung bias cho hai thành phần. DentCraft `crates/dentcraft-design/src/crown.rs:59–72` dùng smoothstep theo hướng pháp tuyến và khoảng cách đường viền. Không thay bias −0,28 của khe xi măng dựa trên hàm này.

### Máng và giao diện

- Dòng 453, BP `140278aa0`, kiểm +c khác −1 và cờ +6de, cảnh báo ống ẩn có thể làm thiếu lỗ. Hộp thoại có lựa chọn hiện tất cả, mặc định Yes và lưu tùy chọn cảnh báo `SWGuideTubeVisibilityWarning`. Đây là bằng chứng từ nhánh cảnh báo. Chưa chứng minh bằng mesh đầu ra. Dental-CBCT-Viewer `src/core/guideBuilder.ts:167–215` từ chối danh sách rỗng rồi tạo kênh cho từng implant được truyền. `ivn/guide_body.py:369–387` xác định tiết diện bậc bằng thông số sleeve. Nên đối chiếu danh sách implant được chọn với các kênh thực sự sinh, độc lập với trạng thái hiển thị.
- Dòng 14 và 269, BP `14008fda0`, `140097db0`, GuideTubeDistance mặc định 0,2 (`14279f428`), cộng vào +7c ở nhánh Basic pin. Ô tiếp theo nhận +78 trừ +84, ô +338 nhận +128. Dòng 30 `1401f9210` giới hạn sbDSOpeningAngle tối đa 359, đặt 150 (`14279fa70`, `14279fa10`), khớp preset `config/presets/guide_bsr_observed.json`. Chưa chứng minh góc này truyền tới phép cắt CAD.
- Dòng 249, SP `1403d2b60`, nhánh deprogrammer dùng cặp 0 và 3h, sau kiểm tiến độ 60 nhánh huggableVertices dùng b và b+3h với b lấy ở +15c và h ở +190, hệ số 3 tại `141883ab0`. Không gán hệ số SP cho generator BP.

### Đường cong, DICOM và định danh

- Dòng 1, BP CCardinalSpline, `140a4b200 → 140a4caf0`. Trong biến thể hai thành phần có cờ +60, 2 hoặc 3 điểm đệm thành ABBB hoặc ABCC. Với bốn điểm ABCD, hai đầu phụ tương ứng A+(B−A) và D+(C−D). Dòng 466 `140a94a20` chiếu vào đường, tích phân 64 bước đến t nếu 0 ≤ t ≤ 0,9999. Ngoài đầu trái dùng khoảng cách âm, ngoài đầu phải dùng tổng chiều dài cộng khoảng cách đến cuối. Tham số dùng tiếp là 0,001 hoặc 0,999. Khác mục tiêu lấy mẫu giới hạn [0,0001,0,9999] của `ivn/canal.py:238`. Dental-CBCT-Viewer `src/core/archCurve.ts:20–34,87–105` nội suy theo đoạn rồi lấy mẫu theo chiều dài. Cần kiểm tra chiếu ngoài đầu riêng với `ivn/pano.py`.
- Dòng 431, BP `1412ded50` tìm DICM ở byte 128 rồi tua lại. Nếu thiếu, đọc tám byte đầu và kiểm tra kiểu VR, thứ tự byte. Slicer-FSP `Modules/OralSurgModuleHome/OralSurgModuleHome.py:105` đọc ép header. `ivn/geom/dicom_io.py:228–305` đã có nhánh đọc ép kèm kiểm tra trường DICOM. Giữ kiểm tra đó. Dòng 4 `1412b93a0` từ chối ROI, trên ba coding pass hoặc trên 30 bitplane trong bộ giải mã HT. Đây là giới hạn nhánh codec, không áp dụng cho mọi DICOM.
- Dòng 300, BP `1410dedb0`. Với chữ số d từ 1 đến 8, chỉ số theo góc phần tư lần lượt là 8−d, 7+d, 24−d, 23+d. Cộng một khớp `ivn/nav_export.py::fdi_to_universal`. Dòng 2, NavigationDataProvider `14077c100` chọn nerveL.stl nếu thành phần đầu của điểm đầu ≥ 0,5×[+58]×[+10], ngược lại nerveR.stl. Đây là cách đặt tên theo dữ liệu nội bộ, không dùng để suy bên giải phẫu khi đổi frame.

## Kết quả và cách kiểm lại

Đã ghi **1.503 khóa khác nhau** của R-28 bằng 31 lô (40, 23×50, 6×45, 43). Ghi lại lô cuối sau khi nối được đường tính bình phương khoảng cách. Đọc lại từ manifest chung sau lần ghi cuối, so khớp từng khóa, `wp`, `status` và `note` với các dòng đã gửi. Có 1.503 ghi chú khác nhau, 0 sai khác, 0 L1 hoặc auto-profile trong phạm vi này. Các shard khác do nhóm khác phụ trách.

| Phân loại theo size trong shard | L2 | L3 |
|---|---:|---:|
| Lớp | 0 | 3 |
| Hàm ≥500 byte | 477 | 322 |
| 150–499 byte | 418 | 38 |
| 1–149 byte | 239 | 4 |
| 0 byte theo metadata, có thân trong SQLite | 0 | 2 |
| Tổng | 1.134 | 369 |

Đã đọc trực tiếp từ `x/kb/exhaust/inspect_db.py` qua `class-dump` và `fn-dump` trên `x/tech/functions.sqlite?immutable=1`. Với truy vấn hàng loạt dùng chính hàm lệnh của công cụ, so địa chỉ hex chữ thường trực tiếp trên cột đã chuẩn hóa. Đã xem nhánh, chuỗi, toán hạng, nơi gọi và các đoạn thân hàm liên quan theo từng mục. Đọc thêm hàm con và mã máy tại các điểm quyết định. L2 ghi điều kiện hoặc thao tác quan sát được. Các hàm lớn chỉ xác định được luồng UI, quản lý tài nguyên, chuyển tiếp hay một phần logic vẫn ở L2. L3 ghi công thức, trường dữ liệu, thứ tự xử lý hoặc bất biến đã giải được. Mức lớp áp dụng cho các slot đã nêu. Ví dụ, dòng 370–426 cùng cấu trúc Ceres, cấp 208 byte và chọn min((end−begin)/p6,4p4) nhưng khác địa chỉ dispatch. Dòng 741–777 ghi ID và chữ ký tín hiệu riêng, với đối tượng 120 byte, destroyer 32 byte và node 24 byte, ưu tiên 2048. Không tính các bản thể thư viện thành từng khoảng thiếu sản phẩm.

Nguồn đối chiếu nằm dưới `/Users/dinhphuhuy/Desktop/blue`. Đã kiểm tra `x/kb/findings/R_H_verification.md` K12, `x/kb/findings/R_E_splint_guide_L3.md` §4.1 và `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml`. Đọc PE trong `01_Original_Archive-004.7z` tại `BlueSkyPlan/BlueSkyPlan4/{BlueSkyPlan.exe,BSP_CAD.dll}` và `BlueSkyPlan/Launcher/Splint.exe` để kiểm hằng, vtable và thanh ghi truyền đối số. Không đưa binary hay văn bản dịch ngược vào repo. Dòng 1502 MininavidentExport.exe `140112130` có 220 dòng trong dump, đọc khối 1024 byte và ghi luồng có header, salt, bước kết thúc. Giữ định dạng trung lập của `ivn/nav_export.py`, không chuyển định dạng riêng hoặc vật liệu bí mật.

### Splint so bình phương khoảng cách trên mặt phẳng chiếu

Dòng 1503 có 915 dòng trong dump. SP `14054b3f0` truyền giá trị +260 qua `14087d400` tới `14087d8c0`. Điểm mới so với K12 là truy được từ kết quả tìm kiếm đến phép cộng bình phương. Không suy đơn vị của tham số cấu hình từ tên trường.

1. Sau worker `14105bfd0`, duyệt liên thông theo nửa cạnh và bit đã thăm. Bỏ các đỉnh có bit trạng thái thấp bật. Tạo mặt nạ tạm, xóa bit khi thiếu liên kết hoặc gặp láng giềng không thuộc vùng. Ở bước tìm kiếm, bit tạm 0 chọn điểm tham chiếu, bit 1 chọn điểm hỏi trong cùng nhóm. Không đồng nhất bit tạm với cờ ban đầu `p_isUndercutVertex`.
2. Lưu q = p − d(p·d) bằng float. Đây là phép chiếu vuông góc nếu d đơn vị. Hàm này không chuẩn hóa d. Trên tập tham chiếu, `1403dcf40` khởi tâm c tại điểm đầu với R=0. Nếu h=‖q−c‖ > R thì Δ=(h−R)/2, c tăng (q−c)Δ/h và R tăng Δ. Hệ số 0,5 tại `1418836c8`. Chỉ R>0 mới đi vào truy vấn. Trường hợp rỗng hoặc đồng vị trí không có kết quả đo từ nhánh này.
3. `1407eceb0` đặt mã 4, leaf_max_size=10. `14082f070 → 14082f270` nhánh 4 dựng KDTreeSingleIndex L2 double, vtable `1413a4348`. Lệnh `14087ede6` đặt giới hạn 50 phần tử. `14082e850 → 14082ed50` chuyển ngưỡng tìm kiếm (0,1+k)R sang float, k bắt đầu 0 và tăng 1 khi danh sách trống. Hằng tại `1418837f8`, `141883920`, min khởi DBL_MAX tại `141883cb0`. Không thấy chặn số lần thử ở vòng này.
4. Hai worker `141059e60` và `14105a1e0` đều gọi slot +78 (15) tới `140833c50`. Cả hai nhánh lá `1408372d0` và `140837030` gọi `140836100`, tính D = Σ(qᵢ−q′ᵢ)². Tại `1408373d1..140837405`, D nhỏ hơn cận hiện tại mới chuyển đến slot +10. Hai vtable kết quả `1413a4790`, `1413a47b8` dẫn tới `14082fc80`, `14082fb10` lưu cặp (D, chỉ số). Worker chép D vào mảng khoảng cách. Không có căn bậc hai trên đường này.
5. `14087ee34` lấy min D trong danh sách đầu tiên có kết quả. `14087ee8b` hạ xuống float để ghi `p_undercutVertexDistance`. `14087eeaa` vẫn so **double** với +260. Với số hữu hạn, chỉ D > giới hạn mới bật `p_isUndercutAboveLimitVertex`, bằng thì tắt. Ngưỡng tìm ứng viên dùng R tuyến tính trong khi đại lượng so là bình phương. Không tự bình phương +260 hoặc hiểu nó là mm. Cần kiểm riêng nơi ghi cấu hình.

`ivn/insertion.py:305–360` đã có bản đồ. Độ sâu là dịch chuyển theo pháp tuyến chiếu đến khi hết che, có bước dò, chia đôi và NaN khi vô định. `Slicer-FSP/Modules/RegisterModule/RegisterModule.py:874–900` so góc arccos của tích vô hướng đã kẹp với ngưỡng. Ba phép đo có thể phân loại khác nhau. Giữ nguyên kiểm hướng và tỉ lệ diện tích của ImplantVN. Nếu bổ sung phép đối chiếu SP, lưu riêng D, cờ hợp lệ và quy ước đơn vị, kiểm cả nhóm chỉ có một điểm tham chiếu.

### Trạng thái chặn khoan và kiểm tra lỗ

- BP dòng 902 `140276740` đọc ImplantManager 4e2 qua `14009f990`. Trường +5c8 bằng 1 ép bật, 2 ép tắt, khác hai giá trị này mới lấy QSettings `UseDrillStops` dự phòng true. `140251330` và `140265340` chuyển kết quả vào setChecked của nút +60, `1400454e0` case 54h trả byte. Dòng 556 `140271260` ghi tùy chọn chung theo state=2 chỉ khi nút hiển thị. Byte +708 của mỗi record qua `14009f7b0` là state=2 **và** nút được phép dùng. Chỉ ghi khi +c khác −1 và giá trị thay đổi. Không gộp +708 với +5c8.
- Dòng 1231 `14095f660` đếm ID hợp lệ trên 32 vị trí 4b1h+i. Dòng 1047 `14095f4d0` chỉ đếm các ID hợp lệ có |[+6c8]−[+6b8]| > 10⁻⁵ (`14279f150`), trả −1 khi không có ID hợp lệ. Chưa gán ý nghĩa hình học cho hiệu này. Dòng 1490 `1401fb3d0` cung cấp 3,0 cho DefaultGuideThickness tại `1406fbc80`. Dòng 1467 `14024b4f0` kẹp dưới 0,5 ở setter. Khớp preset hiện tại.
- `ivn/guide_window.py:317` từ chối drill_stop khi chưa biết đủ kích thước. Cần giữ chặn đó. Bậc tựa sleeve của Dental-CBCT-Viewer không xác định kích thước hốc riêng. Đối với cảnh báo dòng 453, `slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py:418` truyền một SleeveInput. `ivn/guide_pipeline.py:241–248,336,383` dùng danh sách đầu vào. `ivn/guide_body.py:1389–1423,1570–1591,1635–1645` đã kiểm giải phẫu, bán kính, winding và báo số sleeve. Chưa thấy mất lỗ vì ẩn trên luồng một răng này. Có thể kiểm hồi quy bằng thay đổi hiển thị, giữ nguyên plan và so danh sách lỗ đầu ra.

### Công thức khác cần giữ đúng phạm vi

- Dòng 516 CAD `1801af4b0`, một caller `180275290` có chuỗi Unit bridge. Từng trục đặt riêng giá trị min, max và mốc lên trục đó, biến đổi qua +d8. Lấy r=max(1,5, căn của cực đại sáu bình phương khoảng cách tới mốc tương ứng). Hai đầu ra là `p3=max(0.5,5.1007−33.1444 ln(r)/r²)` và `p2=max(r+0.1,r+5.0269−69.5411 ln(r)/r^2.6)`. Xem `180e30fd8`, `180e37640..180e37660`, `180e23190`, `180e23048`, `180e231b0`. Chưa có cơ sở gán hai đầu ra cho mão đơn. Dòng 1203 CAD `18010d640` bỏ góc θ≤10⁻⁵, dùng trục thứ ba và 180° khi θ>π−10⁻⁵, còn lại lấy tích có hướng qua `180044560` và đổi radian ra độ. Điểm đúng cận trên vẫn thuộc nhánh tích có hướng.
- Dòng 617 BP `140dcdd10` thuộc CBilateralFilter ảnh short. `140dc9c94..140dc9cb1` nạp s=0,2 từ `14279f428` vào XMM2. Với s dương, n là floor(5s)+1, tăng thêm 1 nếu chẵn. Với tᵢ=max(spacing)/spacingᵢ, mᵢ=trunc(n/tᵢ), xᵢ=(mᵢ/2−i)tᵢ theo từng trục. Trong vùng m₁×m₂ của bộ đệm n² đã xóa, trọng số là a exp(−a‖x‖²/2), a=1/(2πs²). Đã kiểm `140dcde8c..140dcdf2d` và `14279fec0/f3e8/fe30/f4e0`. Đây là một phần của bộ lọc. Không suy ra toàn bộ đáp ứng hoặc mặc định xử lý DICOM.
- Dòng 687 BP `140b8a590` lấy hiệu hai mặt phẳng y+1 và y−1 của dữ liệu int16, trọng số theo x,z là tích ngoài [1,2,1] chia 16 (`14279fa98/f084`), chưa chia spacing. `ivn/reg.py:1085–1098` làm mượt Gaussian theo spacing rồi np.gradient. `dentistry-implant-planner/worker/smooth.py:40–52` chia sigma vật lý cho spacing và đệm hằng. Không chuyển biên độ gradient giữa hai đường nếu chưa hiệu chuẩn.
- Dòng 709 BP `140a893a0` nghịch đảo độ dài có dấu so với mốc. Bão hòa nếu ngoài khoảng. Điểm thử cách đầu có sai số nhỏ hơn 1/4 khoảng tham số, hòa chọn đầu thấp. Nếu đích nhỏ hơn kết quả thì hạ cận trên, ngược lại nâng cận dưới. Dừng khi bề rộng khoảng độ dài ≤0,01 hoặc đủ 25 lượt, trả trung điểm tham số. Dòng 529 `140a94dc0` truyền 64 và có ngoại suy hai đầu. Dòng 894 `140aa4300` đạo hàm spline có hệ số `[4u−3u²−1,9u²−10u,8u−9u²+1,3u²−2u]/2`. `ivn/pano.py:919–971` dùng Gauss–Legendre 16 điểm và Newton có cận, 20 lượt. Nên so tại cùng tọa độ độ dài cung, đặc biệt gần hai đầu, trước khi cân nhắc thay bộ giải.
- Dòng 868 BP `140dcc3b0` nhận cả biên u,v, chia hướng cho spacing rồi chuẩn hóa qua `140283690`, xuất origin+spacing⊙(uA+vB). Dental-CBCT-Viewer `src/core/cprEngine.ts:39–56` giả thiết hướng đơn vị, trong khi `dentistry-implant-planner/worker/panoramic.py:57–79` dùng ma trận nghịch đảo và đổi thứ tự chỉ số. Giữ frame của ImplantVN cho dữ liệu xiên. Dòng 1072 `14143d220` yêu cầu i+1 hợp lệ và độ lệch từng trục x,y ≤1, sau đó so chênh z với +3 hoặc −3 theo hướng, bằng ngưỡng trả sai. Caller `14143c750` nói đến chỉ số răng. Không diễn giải thành ngưỡng mm.
- Dòng 1211 BP `14121c390` loại e trả 0, loại d tính ceil(width/8)×height và nhân số mặt nếu có chiều thứ ba. Một nhánh ByteValue làm tròn xuống bội của tích kích thước. `ivn/geom/dicom_io.py:508` chỉ hỗ trợ BitsAllocated 8 hoặc 16. Đây là khác biệt phạm vi codec, chưa có yêu cầu mở thêm định dạng.

## Đối chiếu bổ sung trong 13 kho OSS

Đường dẫn OSS tính từ `/Users/dinhphuhuy/Desktop/implant/opensource/`. Bảng này bổ sung chín kho ngoài Slicer-FSP, Dental-CBCT-Viewer, DentCraft và dentistry-implant-planner đã dẫn ở trên. Mỗi đối chiếu chỉ áp dụng cho nhánh đã đọc.

| Nguồn đọc thêm | Phạm vi kết luận |
|---|---|
| `CrownBench/evaluators.py:75–86`, `CrownFusion/create_omages_dataset.py:64–80` | Thiếu đường viền trả None ở đánh giá margin. Tham số hóa harmonic sau chuẩn hóa vị trí và tỉ lệ không chứng minh hai đầu ra của công thức bridge là kích thước mm. |
| `mouthtwin/scripts/build_reference_anatomy.py:42–60` | Đệm mask và đổi zyx về xyz sau marching cubes. Đóng mặt bằng padding tạo hình học mới ở mép ảnh, cần kiểm topology riêng. |
| `SlicerAutomatedDentalTools/ALI_CBCT/ALI_CBCT.py:193–210`, `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:495–501` | Hiệu chỉnh histogram trước resample đa tỉ lệ. Ngưỡng thể tích đảo được chia cho tích spacing rồi làm tròn lên số voxel. |
| `ToothSeg/toothseg/baselines/baselines/data/transforms.py:714–726` | Gaussian trên ba trục của nhãn instance, chuẩn hóa lại theo miền giá trị. Khác đầu vào ảnh short ở dòng 617. |
| `Dental-Segment/code/nnUNetTrainer_noMirror.py:20–29` | Tắt lật gương khi huấn luyện và suy luận để giữ mã FDI. Không suy bên từ chỉ số ảnh chưa định hướng. |
| `DENTEX/HierarchialDet-InitialPhase-Docker/detectron2/structures/boxes.py:235–258` và `HierarchicalDet/detectron2/structures/boxes.py:235–258` | Cận phải và dưới của hộp ảnh dùng dấu <. Không áp dụng điều kiện này cho biên miền tham số u,v của BP. |

## Kiểm số cục bộ

Dùng Python của venv chung với worktree hiện tại đứng đầu PYTHONPATH. Hai hàng đầu gọi trực tiếp ImplantVN. Các hàng sau chỉ tính lại công thức bằng NumPy và math, không chạy binary BSR.

| Phép thử | Đáp án giải tích | Đo được |
|---|---|---|
| `ivn.nav_export.fdi_to_universal`, 4 góc phần tư × 8 răng | Chỉ số BP cộng 1 | Khớp 32/32 |
| `ivn.pano._invert_spline_arc_length`, C(t)=(3t,4t,0), t trong [0,2], s=−1,0,2.5,5,10,11 | clamp(s/5,0,2) | 0,0,0.5,1,2,2 |
| SP, d là ba trục đơn vị, gốc (0,0,0) và (8,−4,2), lệch dọc 3 và ngang 1/4 | D=1/16, so với số double liền trước, bằng và liền sau cho bật/tắt/tắt | 18/18 khớp |
| Nhân Y dòng 687, ramp x,y,z và trường hằng | 0,2,0,0 | 0,2,0,0 |
| CAD dòng 516, r=1.5 và 2 | Chạm cận dưới p3=0.5, p2=r+0.1 | (0.5,1.6), (0.5,2.1) |
| CAD dòng 516, r=5 | Cả hai nhánh trên cận dưới | p3=2.96694584, p2=8.32241269 |

Chỉ thay tài liệu và cập nhật bằng chứng. G1–G3, preset, UI và code chạy giữ nguyên. Không chạy full pytest theo giao việc, không chạy Slicer hay ca mẫu trong WP nghiên cứu tĩnh. Cần kiểm chéo độc lập. Chưa nghiệm thu lâm sàng.

## Tái kiểm dấu vết

SHA-256 trong `R-28_new_gaps.json` áp dụng cho file shard nguyên gốc và 1.503 dòng ghi cuối cùng. Dùng Python với hai đối số lần lượt là đường dẫn shard và manifest. Chạy trong lúc các shard khác thay đổi vẫn chỉ kiểm khóa R-28.

```python
import hashlib, json, sys
from collections import Counter
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
manifest = json.loads(Path(sys.argv[2]).read_bytes())
stats = json.loads(Path("docs/research/R-28_new_gaps.json").read_bytes())["coverage"]
assert hashlib.sha256(raw).hexdigest() == stats["shard_sha256"]
digest = hashlib.sha256()
counts = Counter()
keys = set()
for line in raw.splitlines():
    row = json.loads(line)
    key = row["key"]
    assert key not in keys
    keys.add(key)
    entry = manifest["classes" if row["kind"] == "class" else "functions"][key]
    level = entry["note"][:4]
    assert entry["wp"] == "R-28"
    assert entry["status"] == {"[L2]": "đã khảo sát", "[L3]": "đã phân tích"}[level]
    counts[level] += 1
    record = dict(key=key, wp=entry["wp"], status=entry["status"], note=entry["note"])
    digest.update((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
assert counts == {"[L2]": 1134, "[L3]": 369}
assert digest.hexdigest() == stats["notes_sha256"]
print(len(keys), counts)
```
