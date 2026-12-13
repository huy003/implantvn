# R-33 | Kiểm lại 347 ghi chú R-29

## Cách đọc và phạm vi

Nguồn là `x/kb/exhaust/shards/R-33_verify_R29_347.jsonl` dưới kho BlueSkyResearch. Trước khi ghi, cả 347 khóa đều thuộc R-29 và khớp `prev_note`. Shard có 302 L2 và 45 L3. Cả 347 là hàm, gồm 321 BlueSkyPlan.exe, 25 BSP_CAD.dll và 1 BSPWorker.exe. Ký hiệu BP dưới đây chỉ BlueSkyPlan.exe. L2/L3 theo `x/kb/RESEARCH_STANDARD.md` đo độ sâu đọc tĩnh, tách khỏi mức triển khai ở PARITY_BACKLOG.

Đã xuất 347 thân hàm bằng `cmd_fn_dump` của `x/kb/exhaust/inspect_db.py` với giới hạn 1.000.000 dòng. Truy vấn `x/tech/functions.sqlite?immutable=1` qua bảng tạm lọc theo module và tên file, giữ cả các cạnh gọi đi và đến. Kiểm từng dòng phần mã giả của mỗi bản xuất với SQLite, tổng 151.756 dòng và 5.852.713 ký tự. Khi đọc, thu gọn khoảng trắng, tên biến, lời gọi lặp và khai báo cục bộ, giữ luồng lệnh. Đối chiếu lại bản gốc khi cần kiểu hay chữ ký. Xuất đủ và đọc đủ là hai phép kiểm riêng. Ghi chú viết riêng từng hàm theo số dòng shard từ cuối về đầu. Chỉ dùng script để đóng gói, đếm và so khớp.

Giải nén ba PE từ `01_Original_Archive-004.7z`, thư mục `BlueSkyPlan/BlueSkyPlan4`. SHA-256 khớp `x/tools/output/inventory/unique_binaries.csv` với tiền tố lần lượt 7427C8405226, 0A36E0CD3BAC, C0CF729C7B3A. Đọc little-endian bằng cách trừ ImageBase, tra section rồi cộng độ lệch trong section vào PointerToRawData. Để tái kiểm một hàm, dùng `python3 -I x/kb/exhaust/inspect_db.py fn-dump BlueSkyPlan.exe 140d511e0 --max-lines 1000000` từ kho BSR. Các địa chỉ và offset dưới đây ở hệ hex, ngoại trừ tham số số học. Không đưa PE hoặc mã giả vào git.

## Những kết luận cần sửa

| Hàm | Diễn giải sau khi đọc thân hàm | Hệ quả cho kiểm chéo |
|---|---|---|
| BP 140d511e0 | CJawTemplate tạo tám điểm phẳng trên parabol. Đặt m=(x₀+x₁)/2, b=y₀+Δy/5. Với i từ 0 đến 7, x=x₀+iΔx/7 và y=b+(x−m)²(y₁−b)/(x₁−m)² khi mẫu số hợp lệ. Các hằng 0.5, 5, 7 ở 14279f160, 14279f7f8, 14279f828. | Bỏ nhãn thước đo. Kiểm cả Δx=0 và Δy=0 vì biểu thức trung gian có phép chia trước khi rút gọn. |
| BP 140a8a4b0 | Tám cặp XY có sẵn trong PE (1427a14e0, 1400, 1940, 1960, 1950, 1930, 1410, 14f0 cùng tiền tố 1427a). Từ ngoài vào, tung độ xấp xỉ 0.4499991, 0.0091832, −0.2846940 và −0.4316327. Scale theo 0.4W, 0.3H rồi dịch 0.5W, 0.35H với W,H đã nhân spacing. | Lưu điểm vào cấu trúc đường cong, chưa có căn cứ gọi là nhãn ảnh. Phân biệt bảng tĩnh này với công thức CJawTemplate. |
| BP 140308e60 và 14102f820 | Hàm đầu trả bốn tích vô hướng double độ dài 4. Hàm sau chỉ biến đổi hai bộ ba tọa độ đồng nhất rồi lấy min/max từng trục qua float. | Không suy ra giảm lưới từ phép nhân. Hai góc đối diện không đủ để bao một hộp xoay. |
| BP 1404997d0 | FiltrationPreviewDialog ghép số thứ tự từ 0 vào param1-, param2-, param3- (142738d30, 142738d28, 142738d38). Giá trị dự phòng theo thứ tự ghi là 100, 100, 5. | Ghi chú cũ gộp thành 5 và mô tả khóa theo tên bộ lọc. |
| BP 140ea05c0 | Trong đĩa d²≤0.9R² (14279f5b0), tính δ=x−μ cũ rồi cộng δ/n vào μ và δ² vào S. Khi n≥2 trả μ và S/(n−1). Thiếu mẫu trả 0 mà không ghi kết quả. | Không diễn giải là phương sai mẫu chuẩn hoặc chỉ số mật độ xương. |
| BP 140dcf080 → 1410fb280 | Đầu vào 1410f61e0 gồm 1024 và 4096, 1410f6ca0 nhận 32. Hàm gọi lấy ID đầu ra thứ hai. Hàm con lấy max và argmax vô hướng, dùng kích thước trục 2,3,4 cho 1410fc120. Nếu tọa độ đầu âm hoặc max thấp hơn ngưỡng thì trả bộ −1 và mã 15. Chỉ cộng gốc ROI khi x>0. | Phát hiện một điểm. Không suy ra số lớp hoặc tương đương DentalSegmentator. Chữ ký hàm con có năm tham số nhưng chỗ gọi khôi phục được bốn, nên chưa gán 2.0 cho ngưỡng tin cậy. |
| BP 140843100 | Duyệt vector ID bước 4 byte. Khi 140847130 trả 1, hàm thoát mã 4. Hết dãy trả 1. | Không có giới hạn hai ID tại đây. Cần phân biệt nơi chọn lân cận với nơi duyệt. |
| BP 140a8c0f0 | ID 2500..2699 mới được tra. Nếu model_orientation có giá trị, mandible trả 1 và mọi chuỗi khác trả 2. Chỉ thiếu mới xét jaw, lúc đó mandible/maxilla trả 1/2, khác trả 0. | Không dùng quy tắc mặc định này để tự xác nhận hàm khi thiếu nhãn tin cậy. |
| BP 1408a5310 và 1407c0e60 | Wizard chỉ tự bật cờ khi mode 9 và tính năng cho phép. Mode 5,9,10 cùng tên Model STL. Kit thiếu trả dấu gạch. Với kit hợp lệ, ngoài mask cờ, nhánh sai khác phải vượt 0.001 ở cả hai mốc (14279f208). | Phân biệt tên hiển thị với trạng thái tự động, không biến quy tắc đặt tên Custom thành dung sai CAD. |
| BP 14022d800 và 140047340 | Bỏ mục +c bằng −1, xét tối đa 32 mục, trả nhãn đầu tiên không khớp mẫu FDI ở 142722430. Chuyển implant, abutment hoặc pin sang custom cần OK. Với guide tube, cảnh báo độ sâu rồi bật chỉnh sửa. | Mẫu chấp nhận cả răng sữa. Giữ phạm vi răng vĩnh viễn của ivn/guide_window.py và cổng duyệt riêng. |
| CAD 180147ad0 | Duyệt cây hộp 40 byte/nút, kiểm giao khoảng gần≤xa. Dùng 1/(D+10⁻¹²) và hệ số xa 1.0000002384 (180e328b8/c0). Chỉ ghi kết quả khi t<tmax. | Đây là duyệt tia. Các hệ số số học không xác định khoảng hở implant. |
| CAD 1801d3f50 | ExtractMeshInsideCurve đưa z các điểm đường về 0, tạo Scalars, cắt bằng vtkClipPolyData rồi vtkCleanPolyData. Xác nhận bằng vtable ở 1806eda40 và 1805b8ed0. Giá trị truyền 10⁻⁵ tại 180e23028. | Chưa xác định chế độ tuyệt đối hay tương đối từ lời gọi ảo. Giữ gộp đỉnh trùng chính xác trong ivn/mesh_io.py. |
| BP 140e0e4f0 | Raster guide yêu cầu trị tuyệt đối hệ số c ít nhất DBL_MIN (14279ef90). Tính z=−(ax+by+d)/c. Lấy mẫu đầu hoặc áp cuối theo +b4, thay z chỉ khi độ lệch nhỏ hơn nghiêm ngặt tham số 5. Sau đó có CAvg7Filter. | Điểm không khớp giữ cao độ mặt phẳng. Không dùng như bộ lọc loại voxel. |

## Đối chiếu mã nguồn và biên

- Trong Dental-CBCT-Viewer, `src/core/archDetect.ts:63–130` dùng ảnh chiếu và cực đại theo tia, có thể trả null khi thiếu điểm. Đó là phép phát hiện từ dữ liệu, riêng với hai mẫu khởi tạo BP. `src/core/dicomLoader.ts:78–98,180–189` sắp theo IPP Z rồi SliceLocation và InstanceNumber, cảnh báo spacing lệch quá max(0.01, 5% trung bình). BP 1412d1e00 xử lý GDCM SequenceOfItems, loại ByteValue rỗng và SequenceOfFragments. Chưa suy được quy tắc sắp lát từ hàm này.
- `Dental-CBCT-Viewer/src/core/guideGeom.ts:65–95,179–194` chặn số đoạn dưới 3, hai vòng trụ cùng pha và kiểm nửa cạnh đối. BP 141469950 dùng hai tâm và hai vòng lệch π/N, ghép 4N tam giác khi N hợp lệ. `guideBuilder.ts:188–209` tách bậc sleeve khỏi lỗ xuyên. `DentCraft/crates/dentcraft-mesh/src/fill.rs:46–99` giới hạn chiều dài vòng biên theo số cạnh, kiểm pháp tuyến trước vá. Tách vá lỗ khỏi bước làm sạch sau cắt của CAD.
- `Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:1005–1036` chuẩn hóa trục, RotateWXYZ theo độ rồi nhân bên trái SliceToRAS. BP 1409746c0 dùng góc vô hướng +6b0, điều kiện +6b8>0 và tùy chọn dịch X +6c0. BP 140968eb0 đặt SDrillStopInfo tại +690. Khi kiểm pose phải đối chiếu đơn vị, thứ tự nhân và frame.
- `dentistry-implant-planner/dentistry/plan_safety.py:393–419` trả no_verdict nếu thiếu khoảng cách và chia riêng trường hợp giao nhau. BP 140ce7aa0 lọc giao pick theo hai nhóm điều kiện rồi lấy phần tử nhỏ nhất. CAD 18017cd70 gộp cờ giao bằng OR. Cả hai chưa thay thế được số đo khoảng hở. Không đề xuất đổi runtime hay ngưỡng khi chưa có benchmark.

Kiểm số học độc lập bằng Python, không chạy PE. Hình vuông đơn vị quay quanh Z ở 0°,45°,90°,135° có bề rộng X giải tích 1, √2, 1, √2. Tính từ hai góc (0,0) và (1,1) cho 1, 0, 1, √2 sau làm tròn 8 chữ số. Với cặp mẫu (1,1), (0,2), (2,0), công thức tích lũy tại 140ea05c0 cho 1, 4, 8, còn phương sai mẫu lần lượt 0, 2, 2. Các phép kiểm phân biệt công thức, không chứng minh có lỗi trong miền gọi thực tế. Không thay đổi G1–G3 hoặc xác nhận lâm sàng.

## Chuỗi gọi và điều kiện dễ bỏ sót

- BP 140efeb50 duyệt Per-frame Functional Groups Sequence (5200,9230), Plane Position Sequence (0020,9113) và Image Position (Patient) (0020,0032) qua 1412d1e00. 140f01580 cần ít nhất ba token phân cách bằng ký tự 0x5c rồi gọi atof trên tất cả token. Thành công ở hàm ngoài chỉ chứng tỏ số phần tử đã tăng. Khi đối chiếu với dicomLoader.ts cần kiểm số frame có vị trí, đúng ba thành phần, giá trị hợp lệ và thứ tự lát ở bên gọi.
- BP 140d50af0 gọi cả 140d511e0 và 140aa6110. Hai đường đầu vào được lấy 64 mẫu mỗi đường, bước 1/63 (14279f2c0). Mỗi mẫu của đường tham chiếu cho tối đa hai điểm ứng viên. Chỉ lấy điểm trong biên mở XY và có khoảng cách nhỏ hơn max(W,H)/5. Bình quân XY trước khi xử lý tiếp. 140aa6110 trả tham số đường gần nhất và ghi điểm, sửa nhận định SLERP của R-29. Mốc 0.0005 và 0.9995 (14279f1e8, 14279f608) thuộc phép thử bổ sung khi bật cờ ở hai đầu. Với i>0, kể cả i=n−1, thử hai phía năm lần với bước giảm một nửa. Cần kiểm cách hàm ảo xử lý t>1. Chữ ký ở hàm gọi chưa phục hồi rõ cờ thứ tư.
- BP 140296970 ghi từ các ô nhập riêng, bảo toàn hiệu hai mốc khi đổi offset. Với nhánh +6f, chỉ một trong bốn sai khác tuyệt đối vượt 0.001 đã đủ để bật bit 0x20. 1409685c0 lấy tiền tố theo +710 rồi ghi bốn khóa -height, -offset, -innerDiameter và -outerDiameter (14276ea40, 14276ea38, 14276ea58, 14276ea48) từ +14, +8, +c và +10 của bản ghi 140977160. Không thấy so catalog ở đây. Giữ riêng offset, đường kính trong và ngoài khi kiểm dữ liệu sleeve với guideBuilder.ts.
- BP 140c8ba90 so tổng độ dời hai đầu đoạn với 0.01, cập nhật cờ đoạn theo cặp ID. Đây là kiểm thay đổi hình học, không loại đoạn ngắn. CAD 1801d5600 chọn đoạn chứa z nhỏ nhất hoặc lớn nhất sau biến đổi, so nghiêm với giá trị đầu xấp xỉ 10³⁸ (180e2ca60, 180e2cb6c). Dựng lại n−1 điểm rồi nối chỉ số 0. Cần kiểm giả định điểm cuối lặp đầu tại nguồn. BP 140df5a30 và 140df5f60 chạy lần lượt hai bước sửa spike hở và spike, khác nguồn callback tiến độ.
- BP 140ce3790 giải chiếu chuột tại hai độ sâu 0 và 1, chia w trước khi chuẩn hóa hướng từ gần tới xa. 140d5b900 bắt đầu từ z=−1,+1, dùng t=d₁/(d₁−d₂) và dự phòng điểm p4 khi kiểm mặt phẳng thất bại. Cần xác định quy ước độ sâu của từng nơi gọi. BP 1410fdf20 trả độ dài ba trục, đảo dấu độ dài Z khi Z·(X×Y)<0. Đã đối chiếu thêm thân 140138ce0, 14014ecf0 và 140152180. BP 140eda090 dùng Rodrigues từ θ≥10⁻⁹ (14279f0a8), bên dưới dùng I+K.

## Kết quả sau khi tiếp nối ngày 13/12/2026

**347/347 khóa thuộc R-33. Toàn manifest có 18.736 L2 và 2.258 L3, tức 20.994/20.994 đạt ít nhất L2 (100,00%). Còn 0 khóa dưới L2.** Đây là số khóa có ghi chú ở độ sâu tương ứng. Việc kiểm chéo độc lập vẫn đang chờ.

| Dòng shard từ 1 | Trạng thái khi tiếp nối | L2 cuối | L3 cuối | L2 chuyển L3 |
|---|---|---:|---:|---:|
| 1–206 | 206 khóa R-29 khớp ghi chú gốc | 61 | 145 | 117 |
| 207–347 | Giữ nguyên 141 khóa R-33 của codex4 | 37 | 104 | 87 |
| Tổng | 347 hàm khác nhau | 98 | 249 | 204 |

Khi tiếp nối đã xuất lại 206 thân hàm bằng `cmd_fn_dump` trên kết nối immutable, đối chiếu đủ 120.889 dòng, 4.786.716 ký tự với trường pseudocode và khớp bản xuất trước. Đọc qua biểu diễn thu gọn nhánh, phép tính, lời gọi, hằng và chuỗi của từng hàm, tra lại bản gốc để kiểm kiểu, phép đếm và địa chỉ. Đã kiểm lại SHA-256 ba PE giải nén trước với `x/tools/output/inventory/unique_binaries.csv`. Ghi chú soạn riêng theo số dòng rồi đóng gói đúng 206 khóa trong một lần `coverage.py mark-batch`. Khi đọc lại, cả 206 bộ key/wp/status/note đều khớp lô ghi. Băm các bản ghi còn lại theo khóa và giá trị trước và sau cho cùng kết quả, kể cả 141 khóa đã hoàn thành.

Trong shard, BP có 95 L2 và 226 L3, CAD có 3 L2 và 22 L3, Worker có 1 L3. Giữ đủ 45 L3 ban đầu. Hàm `status_summary` bỏ 68 mục backlog (55 L2, 13 L3), nên tổng in sau mark-batch là 20.926. Thống kê ở đây tính cả classes và functions, gồm backlog và 125 ghi chú cũ có nội dung bổ sung trong ngoặc mức L. Lệnh `coverage.py report` gắn hậu tố v theo chuỗi con “verif”, vì thế BP 140f907d0 có tên verifyaccount hiện thành L2v. Ghi chú thực tế mang thẻ L2 và chưa qua kiểm chéo.

## Phát hiện từ 206 hàm

### R33-01 · Đường kính và nguồn tham số ống dẫn

Ba đường ghi cần phân biệt trước khi lập bản đồ dữ liệu vào `ivn/guide.py`.

| Hàm BP | Đầu vào và điều kiện | Kết quả |
|---|---|---|
| 140099980, dòng 179 | P từ ô +308, g từ GuideTubeDistance qua float, h từ DrillGuideWallThickness qua double. Dự phòng 0.2 và 2.7 tại 14279f428/758 | +3cc=P−g, +3d0=P−g+2h. +3d4 và +3c8 lấy từ hai ô +310 và +338 riêng biệt |
| 1405db110, dòng 146 | Duyệt 32 slot từ 0x4b1, bỏ ID −1. Khi có bản ghi, D=giá trị +7c, H=(+78)−(+84). Chỉ khi +710 tắt và +2b0 bật mới cộng chênh (+368)−(+1c0) vào kết quả 14096a090 | Các setter 140975ca0, 140975e50, 1409763a0, 140976950 lần lượt ghi offset, D, D+2h, H tại +548,+54c,+550,+554. Khi thiếu bản ghi và +558 tắt, các đối số lần lượt là 9,4.95,4.95+2h,4. Hàm đọc g nhưng không dùng kết quả đó trong tổng đường kính |
| 14094bd80, dòng 201 và phần cuối 1405db110 | Sau khối kiểm +4da ở hàm đầu. Ở hàm sau, xét đối tượng chung khi không tìm được bản ghi và +358 tắt | Bốn float ở +348..354 là 9,4.95,6.95,4. Với h=2.7, đường kính ngoài dự phòng theo slot là 10.35, chênh 3.40 so với bộ này |

Hai bộ chỉ trùng về số học khi h=1. Chưa kết luận bộ nào thực sự tới khâu dựng máng trong từng wizard. `ivn/guide_body.py:1245–1261` cộng gap vào đường kính trong trước chia đôi và kiểm riêng seat. Nếu dùng P làm đường kính trong rồi cộng g lần nữa, đường kính lỗ sẽ tăng thêm g. Giữ hai trường và nguồn giá trị riêng, chưa đổi preset.

### R33-02 · Chọn điểm giữa và răng kề

- BP 140d749e0, dòng 100, kiểm vector kích thước có ít nhất bốn số trước trích lát. Vòng đầu lấy hàng cực đại nghiêm theo 140d74620. Vòng sau gọi 140d74840 trên các chỉ số từ 0 đến n−2. Mẫu ≤0.1f ngắt dãy. Chỉ cập nhật đầu ra khi dãy mới dài hơn. Tọa độ là chỉ số cuối trừ phần nguyên của nửa chiều dài. Hàm trả 1 khi ghi bộ ba, 7 khi không tìm thấy dãy, 2/3/4 theo nhánh lỗi, thiếu bộ nhớ hoặc hủy. Chưa suy ra tín hiệu này có đơn vị HU.
- BP 140843600, dòng 114, có nhánh đúng một ID và hai dãy mỗi dãy hai ID. Quy đổi qua 14083eeb0, xét hai nửa 16 vị trí rồi thử ứng viên còn lại. Khi ở tận cùng cung có thông báo thiếu láng giềng thứ hai. BP 140843100, dòng 290, chỉ duyệt danh sách đã chọn. Cả hai có đường trả 4 khi 140847130 trả 1.
- BP 140ea1560, dòng 180, đọc bán kính double tại +18 rồi cộng 0.3 (14279f450). N đếm các mẫu qua kiểm cầu trong vòng quét theo spacing. Trong đó M đếm mẫu ngoài ảnh hoặc short >599. Với mỗi mẫu được chọn, cộng vector từ vị trí mẫu tới tâm nhân max(0,1−d²/R²). Nhân tổng với 3M/N, ghi ba thành phần và trả chuẩn khi N dương. Có đường trả 0 khi không có mẫu. Cần phân biệt điều kiện ngoài ảnh với việc đo được cường độ cao. Không dùng số 0 này làm kết luận an toàn.

### R33-03 · Mặt vá, trọng số và kiểm topo

- BP 1404e5510 có kiểm chiều dài dãy, hiệu lực chỉ số và kết quả đóng vòng răng. CAD 1801f73b0 là hàm xử lý đa giác riêng. Nhánh giữ mặt trả 1. Nhánh thêm tâm trung bình tạo n tam giác với chỉ số kế tiếp theo modulo n. Đường qua 180209f20 và 18021b650 trả n−2. Chưa xác nhận chúng nằm trong cùng chuỗi gọi. Với vòng lõm cần kiểm tâm có nhìn được toàn bộ biên và có mặt tự giao hay không.
- CAD 1804d8300, dòng 116, cho mỗi tam giác dùng θᵢ=2 asin(lᵢ/2), h=Σθᵢ/2. Khi π−h<10⁻⁹ (180e23060 và 180e247b0), chuẩn hóa ba tích sin(θᵢ)dⱼdₖ. Nhánh tổng quát tính cᵢ=2 sin(h)sin(h−θᵢ)/(sin(θⱼ)sin(θₖ))−1 và chặn độ lớn vượt 1. Đây là bước tính trọng số. BP 140c610c0 dùng cách khác, với nhánh giới hạn d²≤R² lấy R−d và chỉ chuẩn hóa khi tổng lớn hơn DBL_MIN.
- CAD 1805283f0, dòng 118, so cạnh theo cả hai thứ tự, kiểm số cạnh của map so với cell và số mặt kề từng cạnh bằng 2. `ivn/mesh_qc.py:59–75` đếm riêng cạnh có trên hai mặt. `ivn/mesh_ops.py:336–343` tách cạnh hở, hướng và đỉnh thắt. Giữ phép kiểm đầy đủ khi cần lưới kín.

### Những nhãn khác cần sửa

| Dòng | Bằng chứng | Giới hạn diễn giải |
|---|---|---|
| 8, 13, 29, 40 | 141796740 và 1411bc920 đọc header PLY. 1411b89b0 yêu cầu đỉnh ba chiều, xử lý EOF và mặt bị từ chối. 14178c590 ghi OM, ký tự P hoặc T rồi B | Nhận diện định dạng qua byte ghi và loại dữ liệu trước khi gán cho OSG |
| 63, 81 | 140990340 đọc bốn float mỗi nhóm, ngoài [0,1] phục hồi (1,0,0,1) hoặc (1,1,1,1) tại 1427a10b0/13e0. 141415ff0 tinh chỉnh rsqrt với 0.5f và 1.5f | 0.0078125 và 1/32768 xuất phát từ cách đọc ghép float thành double. Hai so sánh khoảng ở nhóm đầu chưa loại được NaN |
| 77, 78, 130 | CAD 1807a8930 nhận float, 1807a72a0 nhận int. Cả hai chặn (x+p4)·p5 trong 0..255 và nhân bản kênh xám. BP 140236570 lấy một short, cộng 1500 rồi tra LUT | Chưa thấy tổ hợp bốn mẫu của nội suy song tuyến |
| 91, 127 | CAD 18010e260 và 1808de790 cập nhật simplex tối đa bốn điểm, dùng 1e−4f tại 180e2e630 và trạng thái 2 khi đếm >127 | Phân biệt với đường duyệt tia 180147ad0 của lô đầu |
| 137, 168 | BP 140170570 nhân các kênh màu với 255 để tạo QColor. 140f01f80 đọc (0020,0037), (0020,0032) và đi qua nhóm per-frame tới 140f01580, có kiểm 24 byte | Sai chiều nhân màu ở ghi chú cũ. Cần kiểm từng frame như `ivn/geom/dicom_io.py:580–609` |
| 195, 206 | 1402e8250 chép Matrixd từ +58 vào biến cục bộ trước preMult. 1402bdca0 kiểm byte +80 sau 16 ô 8 byte trả bởi 140b6bb90. Byte đích +98 biểu thị thành công | Không ghi ngược ma trận ở lệnh set đầu. Hai nhãn Automatic và Optimizing chưa chứng minh dùng ICP |

## Đối chiếu bổ sung trong 13 kho OSS

Các đường dẫn dưới đây tương đối với `~/Desktop/implant/opensource/`. Các đối chiếu về giao diện, phân loại và biểu diễn đầu ra chỉ kiểm ý nghĩa dữ liệu. Không có kết quả đo tốc độ để chọn một triển khai thay thế.

| Mã nguồn thực đọc | Phép đối chiếu |
|---|---|
| `Dental-CBCT-Viewer/src/core/guideBuilder.ts:188–212` | Nhánh không bậc dùng D/2+wall cho vỏ và (D+tol)/2 cho lỗ. Phải xác định D đã trừ gap chưa trước khi so với dòng 179 |
| `Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py:600–640` | Áp phép logic từng segment và tạo labelmap để gia cố vòng. Tham số margin thuộc phép gia cố, không thay h của BP |
| `DentCraft/crates/dentcraft-mesh/src/fill.rs:13,50–108` | Loại vòng dưới ba đỉnh và vòng thiếu pháp tuyến biên. Chọn quy hoạch động tới 150 cạnh, sau đó cắt tai, tinh chỉnh và làm trơn. Có thể so với hai nhánh tại dòng 132 |
| `CrownBench/evaluators.py:75–91` | Đo từ đám điểm margin tới mesh, bổ sung phép đo sau vá khi có đường chuẩn, không thay kiểm topo |
| `CrownFusion/create_omages_dataset.py:63–96` | Tính pháp tuyến từng đỉnh, tham số hóa UV và kẹp sát biên hình vuông. Giới hạn UV không dùng làm ngưỡng góc hay độ dài CAD |
| `SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py:1238–1279` | Cắt riêng hai vùng đích, gọi ICP point-to-plane, báo trôi landmark, từ chối ghi nếu fitness thấp. BP dòng 206 chỉ xác nhận có kết quả. Giữ kiểm rigid và fitness của `ivn/reg.py` |
| `dentistry-implant-planner/dentistry/ridge.py:110–133` | Tính tỷ số theo mô tham chiếu, từ chối tỷ số ngoài (0,1), xét dãy qua mức. Không đồng nhất với short >599 ở dòng 180 |
| `ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py:42–60` | Chia thể tích tối thiểu cho tích spacing để lọc số voxel. Khác đại lượng với độ dài dãy theo cột ở dòng 100 |
| `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:47–63` | Nối thay đổi segmentation node vào editor và cho phép tạo mới. Việc có node chưa đảm bảo tìm được điểm giữa |
| `Dental-Segment/code/nnUNetTrainer_noMirror.py:19–29` | Trục mirror trống cả khi huấn luyện và suy luận, bảo toàn nhãn trái/phải. Dòng 114 cần kiểm quy ước đánh số trước phản chiếu chỉ số |
| `DENTEX/HierarchialDet-InitialPhase-Docker/process.py:85–113,160–162` | Xuất điểm tin cậy theo instance. Không thể dùng làm bằng chứng cho ngưỡng voxel hoặc argmax của BP |
| `HierarchicalDet/demo.py:36–39,67–70` | Đưa ngưỡng người dùng vào ba cấu hình phát hiện. Chưa chứng minh liên hệ với tham số thứ năm ở BP 1410fb280 |
| `mouthtwin/src/features/visualization/reliefAnalysis.ts:161–187` | Chuẩn hóa theo phân vị, nội suy song tuyến trường foreground nhưng làm tròn chỉ số nhãn. Phép tra một mẫu ở dòng 130 không tương đương |

## Kiểm biên tổng hợp

Đã tính bằng Python/NumPy. Ba hàng về lưới gọi trực tiếp `ivn.mesh_ops.mesh_topology_report` và bộ đếm trong `ivn.mesh_qc`. Những hàng còn lại kiểm công thức rút ra từ mã tĩnh. Không chạy binary BSR.

| Dữ liệu | Đáp án giải tích | Đo được |
|---|---|---|
| P=5.15, g=0.2, h=1 rồi 2.7 | D=4.95, ngoài 6.95 rồi 10.35 | 4.95, 6.95 và 10.35 sau chuyển float32. Bộ chung vẫn là 6.95 |
| t=float32(0.1), a và b sát dưới và trên t qua nextafter. Các dãy đã vào vòng quét là [a,t,b], [b,b,t,b,b], b lặp 4 và t lặp 3 | Chỉ số 2, 0, 1 và không có dãy | 2, 0, 1 và không có dãy |
| Tâm tam giác (0,0,0), (1,0,0), (0,1,0) | h=π, mỗi trọng số 1/3 | Sai lệch tuyệt đối của h tối đa 8.89×10⁻¹⁶, mỗi hệ số 0.33333333 |
| Tứ diện gồm gốc và ba vector đơn vị | 0 cạnh biên, 0 đỉnh thắt | 0 và 0, kín và đa tạp |
| Bỏ một mặt của tứ diện | 3 cạnh biên, 0 cạnh hơn hai mặt | 3 và 0, hở |
| Thêm tứ diện đối xứng qua gốc, chỉ chung đỉnh gốc | 0 cạnh biên, 1 đỉnh thắt | 0 và 1, is_watertight đúng và is_closed_manifold sai |

Các phép thử tam giác và tứ diện dùng bốn góc quay quanh Z là 0°, 45°, 90°, 135° và tịnh tiến (1,−2,4). Ba trường hợp lưới đều cho 0 cạnh trên hai mặt. Không thay điều kiện G1–G3. Ba mục R33-01 đến R33-03 trong `R-33_new_gaps.json` chờ kiểm chéo ở trạng thái REVIEW. Phạm vi chỉ gồm tài liệu và manifest. Không chạy ca mẫu hay nghiệm thu lâm sàng.

## Tái kiểm manifest và hai SHA-256

Chạy từ worktree với kho BSR tại vị trí đã nêu. Băm shard theo byte gốc và băm ghi chú theo thứ tự dòng shard, kể cả LF cuối. So riêng hai phần để phát hiện việc ghi đè ghi chú cũ. Tổng toàn kho là ảnh chụp tại lúc bàn giao và có thể đổi nếu WP khác nâng mức sau đó.

```python
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

root = Path.home() / "Desktop" / "blue"
c = json.loads(Path("docs/research/R-33_new_gaps.json").read_bytes())["coverage"]
s = (root / c["shard"]).read_bytes()
assert sha256(s).hexdigest() == c["shard_sha256"]
items = [json.loads(line) for line in s.splitlines()]
keys = [r["key"] for r in items]
m = json.loads((root / "x/kb/coverage_manifest.json").read_bytes())
all_items = {**m["classes"], **m["functions"]}
assert len(keys) == len(set(keys)) == c["marked"] == 347
assert set(keys) == {k for k, e in all_items.items() if e.get("wp") == "R-33"}
rows = []
levels = Counter()
for key in keys:
    e = m["functions"][key]
    tag = e["note"][:4]
    assert e["status"] == {"[L2]": "đã khảo sát", "[L3]": "đã phân tích"}[tag]
    levels[tag] += 1
    row = dict(key=key, wp=e["wp"], status=e["status"], note=e["note"])
    rows.append((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
assert levels == {"[L2]": c["l2"], "[L3]": c["l3"]}
assert sha256(b"".join(rows)).hexdigest() == c["notes_sha256"]
for batch in c["batches"]:
    start, end = batch["shard_lines"]
    assert sha256(b"".join(rows[start-1:end])).hexdigest() == batch["notes_sha256"]
total = Counter(e["note"][:3] for e in all_items.values())
assert total == {"[L2": c["manifest_l2"], "[L3": c["manifest_l3_plus"]}
assert sum(total.values()) == c["manifest_l2_plus"] == c["manifest_total"] == 20994
print(levels, total, c["notes_sha256"])
```
