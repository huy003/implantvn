# IMPLANTVN — KẾ HOẠCH TỔNG THỂ DỰ ÁN VÀ TRIỂN KHAI DEMO V1 TÍCH HỢP

> **Tài liệu bàn giao cho Claude / nhóm phát triển**  
> Ngôn ngữ: tiếng Việt  
> Ngày tổng hợp: 01/12/2026 (giờ Việt Nam)  
> Trạng thái: **đặc tả định hướng + kế hoạch thực hiện, chưa phải bằng chứng hệ thống đã chạy**  
> Phạm vi: **mất một răng đơn lẻ, lập kế hoạch implant theo phục hình (prosthetically driven)**.

---

## 0. ĐỌC TRƯỚC: NHỮNG QUYẾT ĐỊNH KHÔNG ĐƯỢC HIỂU SAI

1. **Tên dự án:** ImplantVN.
2. **Yêu cầu quan trọng nhất của người sáng lập:** **DEMO ĐẦU TIÊN PHẢI TÍCH HỢP ĐẦY ĐỦ CÁC NHÓM CHỨC NĂNG NÊU TRONG TÀI LIỆU NÀY TRONG MỘT QUY TRÌNH VÀ MỘT LẦN BÀN GIAO**. Không được đề xuất phát hành V0.1 chỉ xem phim, V0.2 phân đoạn, V0.3 ghép xương, V0.4 phục hình rồi gọi từng cái là demo đầu tiên. Có thể có các bước triển khai và mốc kiểm thử *nội bộ* nhưng chỉ có **một demo V1 tích hợp** để trình bày.
3. **Dữ liệu người sáng lập xác nhận hiện có:** CBCT **DICOM gốc: CÓ**; IOS **hai hàm: CÓ**; **bite scan: CÓ**. Người sáng lập cũng muốn hỗ trợ pano; chưa xác nhận chắc chắn pano, dữ liệu lâm sàng và toàn bộ bộ tệp có đồng bộ cho từng bệnh nhân. Không được tự khẳng định đã có dữ liệu gán nhãn AI hoặc đã được bệnh nhân đồng ý sử dụng.
4. **Nguồn hợp tác:** một phòng khám nha khoa của bạn người sáng lập chuyên cấy ghép implant, **có dữ liệu**. Số ca, chất lượng dữ liệu, quyền khai thác/đào tạo AI và nguồn lực bác sĩ chưa được kiểm chứng.
5. **Mục tiêu demo:** đưa dữ liệu bệnh nhân thật đã ẩn danh và được phép sử dụng vào, xem được 2D/3D, xác định vị trí mất răng, đo và kiểm tra xương/giải phẫu, dựng mão phục hình theo khớp cắn, đặt implant ảo, mô phỏng ghép xương/nâng xoang khi bác sĩ chỉ định, tạo ảnh trước/sau, so sánh phương án và chi phí, xuất báo cáo chi tiết.
6. **Cách thể hiện:** AI có thể tự phân tích, thuật toán có thể tính toán, bác sĩ có thể sửa và duyệt. **Không được viết rằng AI đã độc lập quyết định điều trị**, rằng demo đủ an toàn để phẫu thuật thật, hay rằng giả lập 3D là dự đoán chắc chắn kết quả sinh học.
7. **Giới hạn nguồn lực đã biết:** người sáng lập dùng MacBook Pro M1, RAM 16 GB; từng hỏi về Colab Pro+/GPU đám mây. GPU NVIDIA là phương án triển khai nặng về AI, nhưng **không tải hồ sơ bệnh nhân lên dịch vụ bên thứ ba khi chưa có quyền và quy trình bảo mật**.
8. **Đối tượng đọc:** Claude/AI kỹ thuật, kỹ sư AI, kỹ sư 3D, full-stack và bác sĩ implant cộng tác. Đọc toàn bộ tài liệu trước khi đề xuất lộ trình hoặc viết mã.

### Phân loại mức độ chắc chắn trong tài liệu

- **[ĐÃ XÁC NHẬN TỪ NGƯỜI DÙNG]**: thông tin người sáng lập đã nói, không đồng nghĩa đã kiểm tra dữ liệu thực tế.
- **[ĐÃ CÓ MÃ NGUỒN THAM KHẢO]**: repo công bố chức năng liên quan, không đồng nghĩa đã kiểm chứng chạy trên ca của ImplantVN.
- **[ĐỀ XUẤT KỸ THUẬT]**: giải pháp có thể triển khai nhưng cần thử nghiệm.
- **[ƯỚC LƯỢNG]**: thời gian, ngân sách, cỡ mẫu chưa có hợp đồng, thống kê thực nghiệm hoặc báo giá thực.
- **[CHƯA CHỨNG MINH]**: các tuyên bố về độ chính xác, kết quả lâm sàng, hiệu quả điều trị.

---

## 1. BỐI CẢNH VÀ TẦM NHÌN SẢN PHẨM

### 1.1. Vấn đề

Lập kế hoạch implant đơn lẻ cần phối hợp nhiều dữ liệu và quyết định:

- Pano/CBCT cho hình thái xương, răng còn lại, mốc giải phẫu, cấu trúc nguy cơ.
- IOS hàm trên, IOS hàm dưới và bite scan cho hình thái bề mặt, khoảng phục hình và quan hệ khớp cắn tĩnh.
- Kế hoạch phục hình quyết định vị trí và hướng trục implant mong muốn; phải kiểm tra liệu xương thực tế có hỗ trợ được phương án đó hay không.
- Khi xương thiếu, bác sĩ cân nhắc nhiều phương án: thay đổi thiết kế implant nếu hợp lý, ghép xương, nâng xoang trong ca phù hợp, hoặc phương án khác.
- Khách hàng muốn nhìn thấy mô hình giải thích dễ hiểu, thời gian dự kiến, giá và lựa chọn theo khả năng tài chính.
- Thông tin hiện thường nằm rải rác ở viewer DICOM, CAD nha khoa, bảng giá, giấy báo và lời giải thích của bác sĩ.

### 1.2. Mục tiêu của ImplantVN

Xây dựng một **trợ lý lập kế hoạch implant có mô hình 3D và bác sĩ kiểm soát**, với trải nghiệm:

> **Bộ ảnh bệnh nhân → tái tạo giải phẫu → đánh giá xương → dựng mão mục tiêu → thử implant → mô phỏng bổ sung xương nếu cần → so sánh phương án/chi phí → xuất hình ảnh + báo cáo đã duyệt.**

### 1.3. Không nằm trong tuyên bố của demo

- Không thay bác sĩ ra chỉ định phẫu thuật hoặc quyết định ghép xương.
- Không suy ra độ ổn định sơ khởi của implant hoặc xác suất tích hợp xương chỉ từ CBCT.
- Không khẳng định mật độ xương HU hay D1–D4 chính xác từ giá trị xám CBCT không hiệu chuẩn.
- Không dự đoán hình dạng xương sẽ tái tạo sau ghép chính xác bằng thể tích dựng ảo.
- Không lấy bite scan tĩnh làm bằng chứng mô phỏng được vận động hàm/khớp cắn động.
- Không đưa ra một ngưỡng “đủ xương” duy nhất cho mọi hãng trụ và mọi bệnh nhân.
- Không xuất máng hướng dẫn phẫu thuật để sử dụng điều trị thật khi chưa kiểm định chính xác và quy trình pháp lý.

### 1.4. Khách hàng/đối tác tiềm năng

- Phòng khám implant: công cụ giải thích, hỗ trợ chuẩn bị phương án và lưu vết quyết định.
- Bác sĩ implant/phục hình: xem 3D, đo và hiệu chỉnh kế hoạch.
- Bệnh nhân: xem trực quan tình trạng và hiểu các phương án chi phí đã được bác sĩ duyệt.
- Nhà đầu tư/quỹ nghiên cứu: xem end-to-end demo trên dữ liệu bệnh nhân thật đã ẩn danh và bộ tiêu chí đo chất lượng, thay vì chỉ xem video AI sinh ảnh.

---

## 2. PHẠM VI DEMO V1: MỘT SẢN PHẨM TÍCH HỢP, ĐỦ 14 NHÓM TÍNH NĂNG

| Mã | Tính năng bắt buộc | Đầu ra trong demo | Cơ chế ban đầu |
|---|---|---|---|
| F01 | Nhập DICOM CBCT gốc, pano, IOS hai hàm, bite | Một hồ sơ ca, kiểm tra định dạng và tính toàn vẹn | Phần mềm |
| F02 | Phân tích pano | Vị trí mất răng, đánh số FDI, răng lân cận | AI + bác sĩ sửa |
| F03 | Xem CBCT | MPR axial/coronal/sagittal, mặt cắt theo cung hàm, thể tích 3D | Viewer 3D |
| F04 | Tách giải phẫu | Xương hàm, răng, ống thần kinh hàm dưới, xoang hàm trên và đáy xoang liên quan | Mô hình AI + sửa |
| F05 | Đo số lượng xương | Chiều cao/chiều rộng sống hàm, diện tích mặt cắt, khoảng cách mốc nguy cơ | Hình học 3D |
| F06 | Đánh giá hình thái/chất lượng xương | Quan sát cortical/trabecular và đặc điểm hình thái; ghi nhận đánh giá bác sĩ | Định tính có giới hạn |
| F07 | Đồng bộ CBCT–IOS–bite | Hình ảnh bề mặt răng nằm đúng vị trí tương đối với xương, khớp cắn tĩnh | Registration + QC |
| F08 | Tạo phục hình dự kiến | Mão răng ảo 3D, hình thể, tiếp xúc răng bên cạnh/đối kháng, hướng trục phục hình | CAD + bác sĩ duyệt |
| F09 | Đề xuất implant | Đường kính, chiều dài, hãng/model, vị trí/hướng trục và khoảng cách nguy cơ | Rule/geometry + bác sĩ duyệt |
| F10 | Phát hiện xương thiếu so với kế hoạch | Map chỗ thiếu xương theo kích thước implant và mục tiêu phục hình | Hình học + bác sĩ kết luận |
| F11 | Mô phỏng ghép xương/nâng xoang | Vùng xương bổ sung 3D, thể tích **dự kiến**, before/after | Vẽ mục tiêu + Boolean 3D |
| F12 | So sánh phương án | Ví dụ có/không ghép xương, thay đổi trụ phù hợp nếu bác sĩ đưa vào | So sánh có điều kiện |
| F13 | Tư vấn tài chính | Chi phí cấu phần, tổng dự kiến, biến số, phù hợp ngân sách | Bảng giá phòng khám + agent |
| F14 | Xuất kết quả | Viewer 3D, ảnh PNG, tóm tắt bệnh nhân, PDF chi tiết, file đo lường JSON, mesh mô phỏng | Export service |

**Điều kiện:** cả 14 nhóm F01–F14 phải được kiểm tra trong lần bàn giao V1. Có thể có bước bác sĩ sửa thủ công, nhưng không được giả làm tự động hoặc che giấu bước sửa.

### 2.1. Kịch bản demo A: hàm dưới — ca đơn lẻ R46

Đây là **ví dụ chọn ca**, chưa khẳng định phòng khám đã có đúng ca R46 phù hợp.

1. Nhập CBCT DICOM, pano nếu có, IOS hai hàm và bite cùng bệnh nhân.
2. Xác nhận mất R46, gắn nhãn FDI, đánh giá R45/R47 và cung răng.
3. AI segment xương hàm dưới, răng, ống thần kinh răng dưới.
4. Đo chiều cao từ sống hàm đến mốc ống thần kinh **theo mặt cắt và trục dự kiến**; đo chiều rộng ngoài–trong tại nhiều độ sâu.
5. Xây dựng mão R46 mục tiêu theo khoảng mất răng, răng bên cạnh và răng đối diện.
6. Đặt trụ giả lập theo mục tiêu phục hình; thay đổi đường kính/chiều dài và thấy khoảng cách tới ống thần kinh, chân răng lân cận, bề mặt xương.
7. Nếu bác sĩ xác nhận thiếu xương: đánh dấu mục tiêu tăng thể tích sống hàm, mô phỏng GBR/tăng xương ngang (hoặc hình thức khác theo chỉ định), tính thể tích dự kiến và hiển thị before/after.
8. So sánh phương án, chi phí, rủi ro và xuất PDF.

### 2.2. Kịch bản demo B: hàm trên — ca đơn lẻ R16

Đây là ví dụ chọn ca thứ hai để kiểm thử cấu trúc xoang.

1. Nhập bộ dữ liệu đủ đồng bộ bệnh nhân.
2. Xác định mất R16, dựng xương hàm trên, nhận diện/điều chỉnh đáy xoang hàm liên quan.
3. Đo chiều cao xương còn lại bên dưới đáy xoang, độ rộng sống hàm, mối quan hệ với răng kế cận.
4. Thiết kế mão R16 và mô phỏng implant.
5. Nếu bác sĩ chỉ định nâng xoang: biểu diễn phương án nâng xoang dự kiến ở 3D; vẽ giới hạn vùng can thiệp và thể tích không gian dự kiến.
6. Tạo hình before/after, đo đạc, lựa chọn phục hình và tư vấn chi phí.

**Vì sao cần 2 ca:** một ca R46 không chứng minh được thuật toán nhận diện đáy xoang hoặc tính năng nâng xoang; ca R16 không chứng minh được nhận diện ống thần kinh dưới. Chọn 2 ca đáp ứng tiêu chí rõ ràng; nếu phòng khám thiếu ca phù hợp thì không được nói đã nghiệm thu đủ cả hai đường lâm sàng.

### 2.3. Giao diện cần có

- Sidebar bệnh nhân/ca, bộ dữ liệu đầu vào, trạng thái QC.
- Khu chính MPR nhiều mặt cắt liên kết, dựng cung hàm 3D và mặt cắt vuông góc trục implant.
- Lớp bật/tắt: xương thật, mão, implant, ống thần kinh, xoang, xương bổ sung.
- Nút “Đo lại”, “Sửa phân đoạn”, “Ghép IOS”, “Xem khớp cắn”, “Tạo implant”, “Mô phỏng ghép”, “So sánh”, “Xuất báo cáo”.
- Bảng bên phải gồm các số đo và mức độ tin cậy/quy trình hiệu chỉnh.
- Chế độ bác sĩ (đầy đủ số đo và chỉnh sửa) và chế độ bệnh nhân (giải thích dễ hiểu, phương án đã duyệt, giá).
- Lịch sử phiên bản: dữ liệu gốc, kết quả AI, phần bác sĩ sửa, kế hoạch cuối, ai duyệt và khi nào.

---

## 3. DỮ LIỆU ĐẦU VÀO — NHỮNG GÌ ĐÃ CÓ, CÒN THIẾU VÀ CẦN KIỂM TRA

| Loại dữ liệu | Trạng thái qua trao đổi | Yêu cầu kỹ thuật |
|---|---|---|
| CBCT DICOM gốc | **Đã nói là có** | Chuỗi DICOM đầy đủ, spacing, orientation, số slice, field-of-view, metadata máy |
| IOS hàm trên | **Đã nói là có** | STL/PLY/OBJ hoặc định dạng export được; xác nhận đơn vị mm |
| IOS hàm dưới | **Đã nói là có** | Như trên |
| Bite scan | **Đã nói là có** | Tương quan với 2 hàm, transform từ phần mềm scan nếu xuất được |
| Phim pano | Người dùng muốn tích hợp | Xác nhận có phim pano thật hay chỉ pano tái tạo từ CBCT; DICOM/JPEG/PNG và metadata |
| Vị trí mất răng | Chưa có danh sách ca cụ thể | FDI, mất từ bao giờ, nhổ gần đây hay lành thương, tiền sử điều trị |
| Thư viện implant | **Chưa xác nhận hãng** | Hãng, dòng, đường kính/chiều dài, hình học thực, platform, thư viện CAD được phép dùng |
| Dữ liệu bác sĩ | Có nguồn phòng khám, chưa mô tả cấu trúc | Kết luận về xương, chỉ định, kích thước trụ, lý do chọn, cấu trúc nguy cơ, chỉnh sửa |
| Thông tin phục hình | Chưa xác nhận | Mão dự kiến, chiều cao phục hình, khoảng phục hình, loại vật liệu/abutment |
| Giá phòng khám | Chưa có | Trụ, abutment, mão, ghép xương, màng, nâng xoang, xét nghiệm, tái khám... |
| Kết quả phẫu thuật / theo dõi | Chưa xác nhận | Nếu muốn huấn luyện dự đoán kết quả lâu dài cần dữ liệu riêng và theo dõi thực tế |

### 3.1. Kiểm tra chất lượng đầu vào (bắt buộc)

1. Kiểm tra CBCT là thể tích đúng thứ tự slice và đúng định hướng; mọi phép đo dùng hệ tọa độ vật lý mm.
2. Kiểm tra spacing anisotropic, tọa độ LPS/RAS, offset khi convert DICOM → NIfTI/NRRD.
3. Kiểm tra hiện vật kim loại, chuyển động, vùng quan tâm bị cắt khỏi FOV, nhiễu, đỉnh/đáy xương không nhìn rõ.
4. Kiểm tra IOS có lỗ, mesh tự giao, đảo normal, sai tỉ lệ, răng tương ứng bị thiếu hoặc các restoration gây khó registration.
5. Kiểm tra bite chứa đầy đủ quan hệ tương đối hai hàm; đảm bảo không bị lộn hàm/phía trái–phải.
6. Kiểm tra pano thật và pano tái tạo là hai loại nguồn khác nhau, không gán nhãn nhầm.
7. Mỗi bệnh nhân phải có ID ẩn danh, các tệp được liên kết cùng một ca.
8. Nếu thiếu trường trọng yếu, chuyển sang “chưa đủ dữ liệu”; không tạo kết luận quyết đoán.

### 3.2. Chuẩn hồ sơ đầu vào gợi ý

```text
case_<ID_AN_DANH>/
  cbct_dicom/                 # DICOM gốc, không sửa dữ liệu hình ảnh
  pano/                       # pano thật (nếu có)
  ios_upper/                  # STL/PLY/OBJ
  ios_lower/
  bite/
  clinical_info.json          # thông tin lâm sàng và chỉ định
  price_catalog.json          # phiên bản bảng giá phòng khám
  implant_catalog.json        # thư viện kích thước thực tế
  consent_and_rights.json     # trạng thái quyền sử dụng, không chứa thông tin thừa
```

### 3.3. Ẩn danh và quyền dữ liệu

- Phải xác định **phòng khám/bệnh nhân đã cho phép mục đích gì**: demo nội bộ, nghiên cứu, huấn luyện AI, demo gọi vốn hay thương mại hóa. Các mục đích này không thể tự coi là một.
- Gỡ định danh DICOM và ảnh/file scan, tên file, metadata scanner, tên bệnh nhân, địa chỉ, ngày sinh đầy đủ, text overlay, screenshot nhận diện được.
- Kiểm tra nguy cơ tái nhận diện qua hình ảnh 3D/đặc điểm lạ, dữ liệu lâm sàng và metadata.
- Tách môi trường dữ liệu thật khỏi dữ liệu public/test, phân quyền, mã hóa, audit, chính sách xóa.
- Việc có DICOM từ phòng khám **không mặc nhiên cho phép upload lên Colab, Hugging Face, chatbot API hoặc gửi cho bên thứ ba**.
- Quy trình tuân thủ quy định Việt Nam về dữ liệu cá nhân và yêu cầu thiết bị y tế phải được luật sư/đơn vị pháp chế xác minh trước khi thương mại hóa; tài liệu này không phải tư vấn pháp lý.

---

## 4. PIPELINE CHI TIẾT VÀ CÁCH TÍNH

### 4.1. Pano: vùng mất răng và đánh số FDI

**Đầu vào:** pano thật hoặc pano tái tạo từ CBCT có ghi rõ nguồn.

**Đầu ra:** từng răng detect/segment, FDI, vị trí nghi mất răng, răng kế cận và mức tự tin.

**Thiết kế:** sử dụng pretrained model phù hợp, xác định cung răng và vị trí theo FDI; vùng mất răng được bác sĩ xác nhận. Pano không đủ để đo chiều ngoài–trong hoặc khẳng định số lượng xương cho implant; các số đo đó lấy từ CBCT.

**Điểm cần chú ý:** implant sẵn có, cầu răng, răng ngầm, răng xoay và vùng mất nhiều răng có thể làm nhầm FDI.

### 4.2. CBCT: tái tạo xương và cấu trúc nguy cơ

**Đầu ra hình học cần có:**

- Hàm trên/hàm dưới liên quan, sống hàm vùng mất răng.
- Răng kế cận (chân răng ở vùng can thiệp).
- Ống thần kinh răng dưới bên liên quan; phân đoạn và/hoặc đường tâm ống thần kinh.
- Xoang hàm và đáy xoang bên liên quan, **không được nhầm vùng xương hàm trên với phân đoạn xoang độc lập**.
- Mô hình surface/segmentation có thể chỉnh, lưu lại và xuất.

**Cơ chế:** model CBCT-trained → hậu xử lý hình học → hiển thị MPR/3D → bác sĩ xác nhận hoặc vẽ lại vùng nguy cơ. Với cấu trúc mà model hiện có không hỗ trợ (đặc biệt phân đoạn xoang độc lập), phải tích hợp mô hình khác hoặc thao tác thủ công có kiểm soát.

**Nguy cơ:** model cho Dice cao toàn ảnh nhưng thiếu vài mm ở đoạn ống thần kinh sát vị trí implant vẫn là lỗi nghiêm trọng. Phải đo sai số tại **site implant**, không chỉ Dice toàn thể tích.

### 4.3. Đo chiều cao xương và chiều rộng xương

**Nguyên tắc:** đặt hệ tọa độ theo từng vị trí mất răng; tính mặt cắt dọc implant và mặt cắt trực giao trục dự kiến.

- **Hàm dưới:** chiều cao xương khả dụng được biểu diễn từ đỉnh sống hàm tới vùng ống thần kinh liên quan theo đường/khối hình học xác định; báo cáo min-distance từ mặt ngoài implant tới phân đoạn ống thần kinh.
- **Hàm trên:** đo từ sống hàm tới đáy xoang và khoảng cách giữa implant với xoang ở hình học đã duyệt.
- **Chiều rộng:** đo ngoài–trong ở nhiều mức độ sâu hoặc chiều cao dọc theo trục dự kiến, không chỉ một lát cắt đẹp nhất.
- **Giá trị bổ sung:** độ dày bản xương ngoài/trong theo kế hoạch, mặt cắt tại các vị trí quan trọng, khoảng cách đến răng kế cận.
- **Trình bày:** ghi dấu tọa độ và định nghĩa phép đo, đơn vị mm, phiên bản segmentation, người xác nhận, độ phân giải ảnh và cảnh báo khi bất định.

**Không hardcode một số mm duy nhất thành “an toàn cho tất cả”.** Mốc dự phòng cần cấu hình theo chuyên môn, giải phẫu, mức sai số đo, hãng trụ và tiêu chí được bác sĩ duyệt. Tối thiểu phải **phân biệt khoảng cách đo được và khoảng cách sau khi trừ ngân sách sai số**.

### 4.4. Chất lượng xương và “xương ổn định”

Phân thành ba khái niệm:

1. **Số lượng và hình thái xương:** chiều cao, rộng, hình dạng sống hàm, bản xương vỏ, các khuyết hổng nhìn thấy được trên ảnh — có thể hỗ trợ bằng CBCT.
2. **Chất lượng xương:** CBCT gray value không phải HU chuẩn của CT y khoa; không được suy trực tiếp ra D1–D4 như kết quả chính xác. Có thể trình bày mô tả hình ảnh có điều kiện và trường để bác sĩ nhập đánh giá lâm sàng.
3. **Độ ổn định implant:** primary stability liên quan giải phẫu, thiết kế implant, kỹ thuật khoan, đặc tính xương thật...; không thể xác nhận chỉ qua ảnh tiền phẫu. “Ổn định lâu dài” càng cần dữ liệu theo dõi, không suy từ một CBCT.

V1 nên có chỉ báo **“hình thái xương đánh giá được / mật độ định lượng chưa xác thực / độ ổn định không thể khẳng định từ hình ảnh”**. Không giả số liệu mà hệ thống không đo được.

### 4.5. Registration CBCT–IOS–bite

**Đầu vào:** mô hình răng/khớp cắn từ IOS và thể tích CBCT.

**Các bước:**

1. Đổi coordinate/units đúng; tiền xử lý IOS, tách vùng răng ổn định để registration.
2. Xác định landmarks/cặp bề mặt răng tương ứng hoặc sử dụng transform do scanner cung cấp.
3. Alignment ban đầu bằng landmark, sau đó đăng ký bề mặt (ví dụ ICP hoặc biến thể robust) với kiểm soát outliers.
4. Kiểm tra sự khớp tại các răng tham chiếu theo nhiều mặt cắt; ghi RMS/percentile residual và QC thị giác; không dùng residual thấp đơn độc làm chứng minh chính xác ở vùng mất răng.
5. Gắn quan hệ khớp cắn tĩnh từ bite, không tự suy ra chuyển động hàm.

**Điều kiện fail:** registration đảo trái/phải, sai tỉ lệ, thiếu răng tham chiếu, sai khớp cắn hoặc sai vị trí vượt ngưỡng đã hiệu chỉnh trên phantom/dữ liệu thật thì không tiếp tục sizing implant tự động.

### 4.6. Mão răng dự kiến và lập kế hoạch theo phục hình

Phải **thiết kế phục hình trước khi chốt implant**, phù hợp nguyên tắc lập kế hoạch theo phục hình của ITI.

- Mão răng ảo: kích thước cung răng, mặt nhai, đường gần–xa, ngoài–trong, khoảng cho vật liệu, tương quan với antagonist; có thể dùng tooth library/wax-up và điều chỉnh thủ công.
- Kiểm tra tiếp xúc tĩnh trên bite: diện tiếp xúc/penetration hình học và nguy cơ chạm không hợp lý; không thay thế phân tích chức năng động.
- Tạo mục tiêu hướng phục hình và emergence profile sơ bộ. Khả năng thiết kế emergence profile chính xác còn tùy thông tin mô mềm và thực trạng IOS.
- Cho phép bác sĩ chỉnh vị trí mão, trục phục hình, loại abutment; thay đổi mục tiêu phục hình khiến phương án implant cần tính lại.

### 4.7. Đề xuất implant và không gian an toàn

**Input:** geometry đã duyệt, mô hình mão, catalog implant (hãng, chiều dài, đường kính, hình dạng, platform), mốc giải phẫu.

**Logic gợi ý:**

1. Tạo các ứng viên nằm trong dải kích thước của **catalog thật**.
2. Tìm vị trí/hướng theo mục tiêu phục hình, không đơn thuần đặt trụ vào chỗ xương rộng nhất.
3. Với từng ứng viên, tính clearance tới bề mặt ống thần kinh/xoang/khối rễ kế cận và bản xương.
4. Kiểm tra hình học implant xuyên ra ngoài xương, không gian phục hình, trục và khả năng tiếp cận.
5. Xếp hạng ứng viên theo các tiêu chí đã bác sĩ cấu hình; không đề xuất một trụ “tốt nhất” nếu chưa có cơ sở chọn.
6. Ghi rõ tại sao ứng viên bị loại hoặc cần đánh giá bổ sung.

**Output:** ít nhất 1–3 phương án có điều kiện, mỗi phương án có hãng/dòng, đường kính, chiều dài, trục, hướng, ảnh 3D, mặt cắt, clearance và cảnh báo.

**Ranh giới:** số đo hình học không cho phép hệ thống tự kết luận chỉ định cấy ghép, lựa chọn vật liệu, thời điểm đặt hay có cần điều trị bệnh toàn thân trước hay không.

### 4.8. Phát hiện thiếu xương và giả lập ghép xương 3D

**Kích hoạt:** (i) thuật toán cho thấy xương hiện có không đáp ứng yêu cầu hình học của một phương án cụ thể; (ii) bác sĩ xác nhận hoặc đưa chỉ định “thiếu xương cần ghép”, chọn loại và phạm vi dự kiến. Chỉ nhận dữ liệu bác sĩ **không đồng nghĩa AI đã học được chỉ định ghép xương**.

**Định nghĩa mô hình:**

- `CurrentBone`: mesh/voxel của xương hiện hữu ở thời điểm CBCT.
- `ImplantPlan`: trụ, trục và mặt cắt dự kiến.
- `TargetBone`: hình học mục tiêu do bác sĩ/thuật toán tương tác thiết kế, có thể vẽ/chỉnh sửa trong 3D.
- `PlannedAugmentation = TargetBone \ CurrentBone` trong vùng quan tâm, sau khi đồng nhất units, hệ tọa độ, voxel size và xử lý đối tượng không kín.
- `V_planned_mm3 = voxel_count * voxel_spacing_x * voxel_spacing_y * voxel_spacing_z` (nếu dùng binary voxel mask). `V_planned_cm3 = V_planned_mm3 / 1000`.

**Trình bày:**

- Xương hiện hữu màu trung tính; trụ/mão màu khác; thể tích xương bổ sung tô màu tương phản và có nút opacity.
- Trượt so sánh before/after, xem từng mặt cắt, tính lại số đo theo hình học mục tiêu, ghi thể tích *dự kiến*.
- Đối với xoang: mô phỏng hình học vùng nâng xoang có điều kiện, liên hệ với đáy xoang và vị trí implant; thể tích ảo không thay cho khảo sát màng Schneider, nguy cơ thủng hay quyết định kỹ thuật/phẫu thuật.
- Cho bác sĩ chỉnh/duyệt đường viền và lưu lịch sử.

**Cực kỳ quan trọng:** `PlannedAugmentation` là thể tích hình học trong mô hình. Nó **không** bằng chính xác lượng vật liệu cần dùng, không dự đoán tỷ lệ tiêu xương, không bảo đảm tốc độ lành thương hay kết quả sau ghép. Những vấn đề đó cần nghiên cứu và dữ liệu theo dõi riêng.

### 4.9. So sánh phương án và tư vấn tài chính

Các phương án xuất hiện **khi bác sĩ đưa vào danh sách hợp lệ**; không tự ép một ca thiếu xương phải ghép. Có thể có:

- Phương án 1: một loại implant/độ dài nhất định trong xương hiện hữu nếu đáp ứng điều kiện.
- Phương án 2: implant và ghép xương tăng bề rộng/thể tích, nếu bác sĩ chỉ định.
- Phương án 3: ca hàm trên với nâng xoang, nếu bác sĩ chỉ định.
- Phương án khác bác sĩ cân nhắc (đổi đường kính/chiều dài/vị trí, phục hình thay thế) và ghi lý do.

**Bảng chi phí phải tách cấu phần:** thăm khám/phim nếu tính riêng; trụ implant; abutment; mão; vật liệu ghép; màng; nâng xoang; thuốc/vật tư theo bảng giá; các phí phát sinh và khoảng chi phí chưa chắc chắn. Tạo các mốc thanh toán nếu phòng khám cung cấp.

**Tuyệt đối:** ngân sách không được làm phần mềm đề nghị phương án lâm sàng không phù hợp. Agent chỉ giải thích tương quan *phương án đã được bác sĩ duyệt – chi phí dự kiến – các điểm chưa chắc chắn*.

### 4.10. Agent tổng hợp và tạo báo cáo

**Agent không được “nhìn ảnh rồi đo mm bằng mắt”.** Số đo đến từ pipeline hình học có dấu vết, còn agent chỉ truy xuất/giải thích.

**Nguồn agent được phép sử dụng:**

1. Structured case JSON có provenance, confidence/QC và segmentation version.
2. Thư viện implant đã xác nhận.
3. Thông tin bác sĩ đánh giá và các thay đổi được duyệt.
4. Bảng giá phòng khám phiên bản hiện hành.
5. Nội dung giải thích chuẩn hóa đã được chuyên gia duyệt.

**Báo cáo PDF gồm:** ID ẩn danh, vị trí FDI, dữ liệu dùng, chất lượng dữ liệu, vùng mất răng, số đo có mặt cắt/đơn vị, mô hình răng–xương–thần kinh/xoang, phục hình, phương án implant, before/after giả lập, đánh giá ghép xương có điều kiện, bảng giá/tổng dự kiến, các giới hạn, người duyệt và thời gian.

**Các định dạng xuất:** PNG/JPEG snapshot, PDF, JSON machine-readable, segmentation NRRD/NIfTI/DICOM SEG khi được hỗ trợ, STL/OBJ mesh dùng để xem/nghiên cứu. Không lẫn STL nghiên cứu với máng phẫu thuật được phép dùng trên bệnh nhân.

---

## 5. AI TRAINING: DỮ LIỆU, NGUỒN PUBLIC, PHƯƠNG PHÁP VÀ CÁI GÌ CHƯA CẦN TRAIN

### 5.1. Không phải chức năng nào cũng là một bài toán train model

| Bài toán | Bản chất đúng | Hướng V1 |
|---|---|---|
| Phân đoạn răng/xương/canal từ CBCT | Computer vision 3D | Pretrained + tinh chỉnh thủ công; fine-tune khi đủ dữ liệu |
| Nhận diện FDI/mất răng trên pano | Detection/instance segmentation + ràng buộc nha khoa | Pretrained + hậu xử lý + bác sĩ duyệt |
| Xoang hàm/đáy xoang | Segmentation 3D chuyên biệt | Mô hình phù hợp hoặc contour thủ công |
| Đo mm trên CBCT | Computational geometry + ảnh DICOM | **Không cần LLM train**, cần hiệu chuẩn/kiểm thử |
| Ghép IOS–CBCT | Registration 3D | Thuật toán bề mặt/mốc + QA; có thể thêm ML về sau |
| Mão răng dự kiến | 3D CAD, tooth library; generative 3D là hướng nghiên cứu | Template + CAD chỉnh sửa trước; không khẳng định sinh mão tự động hoàn hảo |
| Chọn implant tối ưu | Constraint optimization + quyết định lâm sàng | Thuật toán ứng viên + bác sĩ duyệt; không train end-to-end tùy tiện |
| Giả lập ghép xương | Phép toán hình học + vẽ mục tiêu | **Không cần huấn luyện model để dựng volume** nếu mục tiêu do bác sĩ chỉ định |
| Dự đoán có cần ghép xương | Bài toán quyết định lâm sàng nhiều biến | **Không gắn nhãn tự động là chỉ định**, đòi hỏi dữ liệu chuyên gia và validation |
| Tư vấn giá | Tính toán business rules | Không cần train; dùng bảng giá thực |
| Viết báo cáo và giải thích | LLM + dữ liệu cấu trúc + template | Dùng API/local LLM; không cần fine-tune ban đầu |

### 5.2. Các nguồn công khai cần kiểm tra

1. **DENTEX / HierarchicalDet** — ảnh pano, đánh số răng và các nhiệm vụ nhận diện trên phim toàn cảnh.  
   - GitHub: <https://github.com/ibrahimethemhamamci/DENTEX>  
   - GitHub: <https://github.com/ibrahimethemhamamci/HierarchicalDet>  
   - Dataset challenge: <https://github.com/dentexmiccai/DENTEX-1>  
   - **Phải kiểm tra license chính xác của từng bản tải xuống, checkpoint và tệp dữ liệu tại thời điểm sử dụng**; không suy luận rằng giấy phép code bao gồm quyền thương mại với dữ liệu.
2. **ToothSeg** — AI instance segmentation và đánh số răng trên CBCT.  
   - GitHub: <https://github.com/MIC-DKFZ/ToothSeg>  
   - Code Apache-2.0 theo repo. Kiểm tra riêng quyền và provenance của các trọng số/model trước khi phân phối thương mại.
3. **ToothFairy2** — CBCT multi-structure segmentation với cấu trúc giải phẫu liên quan; hữu ích cho nghiên cứu/benchmark.  
   - <https://toothfairy2.grand-challenge.org/dataset/>  
   - Trang dataset ghi **CC BY-NC-SA 4.0, chỉ phi thương mại** cho tập training. Không dùng để train model rồi tự gọi là được khai thác thương mại.
4. **SlicerDentalSegmentator** — mã nguồn + pipeline pretrained để thử phân đoạn ống thần kinh/hàm/răng trên CBCT thật.  
   - <https://github.com/gaudot/SlicerDentalSegmentator>  
   - Tài liệu module nêu các output gồm Maxilla & Upper Skull, Mandible, Upper Teeth, Lower Teeth, Mandibular Canal; **không suy ra đã có phân đoạn riêng xoang hàm từ module này**.
5. **Nguồn dữ liệu từ phòng khám đối tác** — giá trị nhất về khác biệt máy chụp, bệnh nhân Việt Nam, bệnh cảnh mất răng đơn lẻ, loại implant/phục hình tại phòng khám; quyền truy cập **chưa được chứng minh** và phải kiểm tra hồ sơ theo từng ca.

### 5.3. Lộ trình dữ liệu và gán nhãn

**Pha data audit, chưa gọi là train:**

- Thống kê số ca, loại máy, voxel size, FOV, tỷ lệ pano/IOS/bite đồng bộ, tỷ lệ đầy đủ metadata, có implant hay chưa, tỷ lệ mất răng đơn lẻ, hàm trên/dưới.
- Chọn 2 ca showcase (R46 & R16 hoặc tương đương) đã đủ quyền dùng, không dùng làm tuyên bố độ chính xác.
- Xây dựng protocol annotation bác sĩ ký xác nhận.

**Bộ nhãn gợi ý:**

- Pano: tooth box/instance, FDI, vùng mất răng, tình trạng không thể kết luận.
- CBCT: xương hàm, răng/chân răng, canal, sinus floor/region, sống hàm site; lưu người làm và revision.
- Site metrics: lựa chọn mặt cắt, chiều cao/rộng đo tay, các cấu trúc nguy cơ, chất lượng ảnh.
- Kế hoạch: mão mục tiêu, vị trí/trục implant, kích thước/hãng, phương án bác sĩ chấp nhận/từ chối và lý do.
- Augmentation: loại can thiệp bác sĩ chỉ định, đường viền target bone, vùng xương dự kiến cần bổ sung, lưu câu trả lời “không có chỉ định”.
- Phục hình: đánh giá occlusion tĩnh, các sửa đổi do bác sĩ/phục hình viên thực hiện.

**Nguyên tắc nhãn:** tối thiểu hai chuyên gia chấm một phần mẫu để tính mức đồng thuận; bất đồng phải adjudicate. Ground truth phải là phiên bản nhất quán, ghi rõ phương pháp và người phê duyệt. Không đưa bộ ảnh test vào training.

### 5.4. Cỡ dữ liệu ước lượng cho phát triển

Các con số sau chỉ để **lập nguồn lực ban đầu**, **không phải ngưỡng khoa học chứng minh độ chính xác**:

| Quy mô | Công dụng | Điều không được kết luận |
|---|---|---|
| 2 ca đủ dữ liệu | Demo tích hợp hoàn chỉnh 2 đường giải phẫu | Không thể đánh giá tổng quát model |
| Khoảng 20–50 ca chọn lọc | Thử tương thích máy, phát hiện lỗi, viết annotation SOP, pilot | Không chứng minh an toàn lâm sàng |
| Khoảng 100–300 ca có nhãn nhất quán | Thử fine-tune/so sánh baseline cho một nhiệm vụ cụ thể tùy khó khăn | Không đảm bảo mọi nhiệm vụ đều đạt chất lượng |
| Nhiều trăm ca đa máy/đa cơ sở, gồm hold-out | Xây dựng benchmark tốt hơn, đo tổng quát hóa | Cỡ mẫu phải tính theo endpoint; không mặc định đủ để xin phép thương mại |

### 5.5. Chiến lược model thực tế

- **V1:** ưu tiên **khai thác pretrained models** + chỉnh tay để có demo tích hợp; không train một nền tảng đa nhiệm từ đầu.
- Tối ưu dữ liệu/công cụ trước: AI inference chuẩn, ảnh 3D đúng tọa độ, workflow review dễ dùng, có thể lặp lại.
- Khi có data: fine-tune từng nhiệm vụ khó được xác định rõ trên ảnh phòng khám. Đừng trộn mục tiêu pano detection, canal segmentation, sinus, implant sizing và mô phỏng xương vào một “super-model” chưa có ground truth.
- Agent LLM chỉ tiêu thụ structured outputs, hoạt động theo whitelist/tool-calling; không suy đoán số đo hoặc mức chắc chắn.
- Nếu dùng model weights phi thương mại trong một demo gọi vốn, phải xác minh việc trình diễn/phân phối đó có được giấy phép cho phép không; mặc định tách demo nghiên cứu với triển khai có doanh thu.

---

## 6. GITHUB: REPO NÀO CÓ GÌ, THIẾU GÌ SO VỚI IMPLANTVN

### 6.1. Danh sách các repo liên quan

| Repo / link | Thành phần công bố | Mức phù hợp với ImplantVN | Điều còn thiếu / phải kiểm chứng |
|---|---|---|---|
| **DenCT** — <https://github.com/ZoliQua/Dental-CBCT-Viewer> | React/Cornerstone3D, DICOM, MPR, pano tái tạo, đo đạc, guided implant, IOS, PDF/STL | **Rất phù hợp làm viewer web** | Chưa chứng minh toàn bộ AI segment và mô phỏng graft/prosthetic cá thể hóa đủ chuẩn; repo tự tuyên bố chỉ nghiên cứu/demo, không dùng đo đạc/lập kế hoạch lâm sàng |
| **Slicer-FSP** — <https://github.com/dnt102/Slicer-FSP> | Trên 3D Slicer: CBCT–IOS, AI segmentation, registration, implant, virtual prosthetic, export, surgical guide | **Rất phù hợp làm PoC tích hợp 3D** | Chưa chứng minh workflow graft số hóa + agent + phí + validation trên ca phòng khám; cần kiểm tra phiên bản chạy và thư viện |
| **DentalSegmentator** — <https://github.com/gaudot/SlicerDentalSegmentator> | Hàm, răng, mandibular canal | **Model khởi đầu phân đoạn** | Không tự kết luận có segment sinus riêng; lỗi trên máy/dữ liệu mới cần bác sĩ sửa |
| **ToothSeg** — <https://github.com/MIC-DKFZ/ToothSeg> | Segmentation từng răng, numbering CBCT | **Hỗ trợ FDI/teeth** | Không thay thế hoàn toàn nerve/sinus/augmentation |
| **DENTEX** — <https://github.com/ibrahimethemhamamci/DENTEX> | Pano detection/nhãn răng | **Tập trung pano** | Không có 3D CBCT/IOS/implant/graft |
| **SlicerAutomatedDentalTools** — <https://github.com/DCBIA-OrthoLab/SlicerAutomatedDentalTools> | Orientation, landmarks, registration CBCT/IOS, segmentation | **Hỗ trợ registration/AI** | Cần xác nhận dữ liệu đầu vào, phiên bản và lỗi tại site |
| **DentCraft** — <https://github.com/elnajar1/DentCraft> | Dental CAD, thiết kế mão, STL/tooth library, chỉnh tiếp xúc/hình học | **Tư liệu CAD** | Đang phát triển; không thể coi là engine tự động phục hình trên implant đã được chứng minh |
| **CrownFusion** — <https://github.com/JohanYe/CrownFusion> | Nghiên cứu sinh hình mão từ dữ liệu phục hình | **Nghiên cứu tham khảo** | Không mặc định tương thích implant đơn lẻ từ một khoảng mất răng; kiểm tra phạm vi và giấy phép dataset |
| **CrownBench** — <https://github.com/JiaminWoo/CrownBench> | Metrics/benchmark cho hình thể mão | **Đánh giá CAD** | Không tạo thành hệ thống kế hoạch implant |
| **dentistry-implant-planner** — <https://github.com/gomesgustavoo/dentistry-implant-planner> | Viewer + 3D, measurement, clearance risk, audit/test, CBCT-specific workflow | **Tham khảo safety gate rất hữu ích** | Code MIT nhưng weights bên thứ nhất không phát hành, weights liên quan dữ liệu phi thương mại; không thể clone rồi mặc định inference đầy đủ |
| **3D Slicer** — <https://github.com/Slicer/Slicer> | Segment Editor, Boolean, surface, transform, volume export | **Engine giải phẫu/hình học** | Chỉ là công cụ, phải làm logic ImplantVN và UX thống nhất |

**Phải clone, pin commit/version, chạy thử trên dữ liệu công khai, đọc license và kiểm tra khả năng cài đặt thực tế** trước khi quyết định dependency. README không phải bằng chứng hệ thống chính xác.

### 6.2. Chọn nền tảng: hai con đường kỹ thuật

**A. Web-first:** DenCT làm viewer React/TypeScript; Python/FastAPI + image worker cho segmentation/mesh; Slicer headless hoặc module hình học riêng; PDF/agent ở backend.

- Mạnh: trình diễn dễ, chia sẻ demo qua web/localhost, UX phù hợp giới thiệu nhà đầu tư.
- Khó: import DICOM lớn, truyền dữ liệu/mesh giữa nhiều subsystem, coordinate transforms, GPU worker, bảo vệ dữ liệu bệnh nhân, đồng nhất các thao tác chỉnh 3D.

**B. Desktop-first:** 3D Slicer/Slicer-FSP là môi trường 3D thống nhất; viết extension ImplantVN với các màn hình/panel riêng, API agent/PDF/giá tích hợp.

- Mạnh: tái sử dụng sẵn segmentation, transform, Slicer Python, CAD/mesh; phù hợp prototype khoa học cần chỉnh tay.
- Khó: trải nghiệm bệnh nhân/nhà đầu tư chưa đẹp bằng sản phẩm web; build/package và tương thích máy phức tạp.

**Đề xuất thực dụng cho V1:** ưu tiên *Slicer-FSP/Slicer làm engine PoC hình học*, song song dùng *DenCT/React làm một UI demo duy nhất* **nếu** kiểm thử tích hợp trong 1–2 tuần đầu chứng minh chi phí kết nối chấp nhận được. Nếu không, chọn một giao diện 3D Slicer tùy biến để kịp **đủ 14 nhóm chức năng**, không bắt buộc phải có website. **Chọn một phương án UI chính tại checkpoint kiến trúc, không cam kết cả desktop lẫn web như hai sản phẩm.**

### 6.3. Phần mã nguồn mở đã bổ sung được so với ý tưởng ban đầu

- Viewer DICOM/MPR/3D, pano tái tạo, implant drawing không cần viết từ số không.
- Pipeline segment CBCT răng/hàm/canal đã có những mô hình khởi đầu.
- Registration và mô hình IOS/CBCT có công cụ 3D Slicer hỗ trợ.
- CAD 3D, phép toán mesh, Boolean và tính thể tích đã có API.
- Có các cách làm reporting/export, test geometry, error budget để học hỏi.

### 6.4. Phần ImplantVN vẫn phải tự phát triển hoặc tích hợp sâu

1. Workflow **một hồ sơ** và UX Việt hóa từ nhập liệu đến kết quả.
2. QC chất lượng dữ liệu/registration/segmentation theo site và safety gates.
3. Mapping pano–FDI–CBCT–IOS–vị trí implant và provenance.
4. Hình học target bone và **giả lập graft/nâng xoang theo chỉ định bác sĩ**, before/after, volume.
5. Mão răng thật sự phục vụ implant đơn lẻ, kiểm tra khớp cắn tĩnh và tương quan abutment/implant.
6. Quy tắc so sánh phương án không thiên lệch vì giá.
7. Bảng giá thực, agent giải thích tiếng Việt, báo cáo hai cấp bác sĩ/bệnh nhân.
8. Validation và số liệu sai số đủ tin cậy; phiên bản dữ liệu và bác sĩ duyệt.
9. Kiểm tra các giấy phép code, weights, data, assets để sản phẩm có đường thương mại hóa.

---

## 7. KIẾN TRÚC ĐỀ XUẤT

```mermaid
flowchart TD
  A["Một giao diện ImplantVN"] --> B["Quản lý hồ sơ / nhập liệu / QC"]
  B --> C["Image Engine: DICOM / MPR / 3D"]
  C --> D["AI Worker: pano / CBCT segmentation"]
  D --> E["Geometry Engine: registration / đo / implant / graft / crown"]
  E --> F["Bác sĩ sửa và phê duyệt"]
  F --> G["Agent + Catalog + Bảng giá"]
  G --> H["Ảnh 3D / Báo cáo / JSON / PDF"]
```

### 7.1. Tách trách nhiệm

| Thành phần | Công việc | Không được làm |
|---|---|---|
| Ingestion/QC | Parse DICOM, convert có provenance, kiểm tra units/FOV | Không tự đo trên tọa độ chưa xác minh |
| Vision services | Pano/CBCT inference; mask + confidence | Không chốt chỉ định điều trị |
| Geometry service | Registration, mesh operations, mm distances, volumes | Không tự khẳng định kết quả là lâm sàng chính xác |
| Prosthetic CAD | Wax-up, mặt nhai, vị trí dự kiến, transform | Không khẳng định khớp cắn động chỉ từ bite tĩnh |
| Implant planner | Tạo/đánh giá ứng viên từ catalog | Không cho ngân sách override rủi ro y khoa |
| Clinician review | Chỉnh mặt cắt, cấu trúc, trục, target graft, duyệt phương án | Không che sửa tay dưới nhãn AI tự động |
| Agent/report | Giải thích số liệu có provenance, chi phí, tạo PDF | Không bịa HU, mm, giá, chẩn đoán hoặc ca bệnh |
| Storage & audit | Lưu gốc, biến đổi, masks, revisions, consent, permissions | Không log dữ liệu định danh vào prompt/chat |

### 7.2. Stack gợi ý (cần kiểm chứng phiên bản thực)

- Frontend (nếu web): React + TypeScript + DenCT/Cornerstone3D, 3D rendering tương thích.
- API: Python FastAPI + Pydantic/JSON schemas.
- Segmentation: PyTorch / MONAI / nnU-Net hoặc công cụ riêng của repo đã kiểm thử.
- 3D geometry: Slicer Python/VTK/ITK, Mesh processing, voxel Boolean; chọn theo hiệu quả thử nghiệm.
- Persistence: local encrypted storage cho dữ liệu imaging, database cho case metadata, price version, audit; PostgreSQL khi cần đa người dùng.
- Background jobs: hàng đợi tác vụ có trạng thái và hủy được, logs không chứa PHI.
- LLM: API hoặc local; prompt tiếng Việt, function/tool calling có schema, đầu ra JSON rồi render template.
- Report: HTML-to-PDF hoặc công cụ PDF có layout kiểm thử.
- Machine: Mac M1 16 GB phù hợp viết UI/test nhẹ; inference CBCT 3D tốc độ chấp nhận được có thể cần workstation/GPU NVIDIA; benchmark thực tế trước khi mua.

### 7.3. Dữ liệu nội bộ chuẩn hóa

```json
{
  "case_id": "IVN-DEMO-ANON-001",
  "site_fdi": 46,
  "source": {
    "cbct": "original_dicom_series_id",
    "pano": "optional_pano_id",
    "ios_upper": "mesh_id",
    "ios_lower": "mesh_id",
    "bite": "mesh_or_transform_id"
  },
  "qc": {
    "input_ok": null,
    "registration_ok": null,
    "risk_structures_reviewed": null
  },
  "anatomy": {
    "bone_segmentation_version": null,
    "canal_version": null,
    "sinus_version": null
  },
  "measurements": [
    {
      "type": "ridge_width",
      "value_mm": null,
      "site_plane_id": "plane-1",
      "source_segmentation_version": null,
      "review_status": "pending"
    }
  ],
  "prosthetic_plan": {
    "crown_mesh_id": null,
    "static_occlusion_reviewed": false
  },
  "implant_candidates": [],
  "augmentation": {
    "clinician_indicated": null,
    "type": null,
    "target_bone_version": null,
    "planned_volume_mm3": null,
    "not_a_biological_prediction": true
  },
  "clinician_approval": {
    "status": "pending",
    "approved_by": null,
    "approved_at": null
  },
  "price_catalog_version": null,
  "report_id": null
}
```

**Lưu ý:** `null` có nghĩa là chưa đo/chưa biết, không bao giờ được thay bằng 0. Cần kiểm tra schema version, datetime, đơn vị và linkage giữa các nguồn ảnh.

---

## 8. BÀI TOÁN KHÓ NHẤT, HƯỚNG GIẢI QUYẾT CỤ THỂ, TRẠNG THÁI HIỆN TẠI

| Bài toán | Vì sao khó | Hướng làm có thể kiểm thử | Hiện đã giải quyết? |
|---|---|---|---|
| **A. Nhận diện canal/sinus chính xác gần site** | Ranh giới mờ, artefacts, lỗ hổng mask, sai số nhỏ có hậu quả lớn | CBCT-trained pretrained + ROI + chuyên gia chỉnh + đo Hausdorff/surface distance/site error | **Chưa; có repo nền nhưng chưa chạy trên ca của m** |
| **B. Registration IOS–CBCT** | CBCT ít chi tiết men, mesh IOS cục bộ, đồ kim loại, transform sai | Landmark + robust ICP + quality gates + bác sĩ duyệt | **Chưa; có công cụ mở** |
| **C. Dựng mão theo khớp cắn** | Thiếu răng gốc và wax-up, mặt nhai/cusp, tiếp xúc tĩnh, implant axis/prosthetics | Tooth library + CAD chỉnh tay + collision/contact tests | **Chưa; demo bán tự động có hướng khả thi** |
| **D. Kết nối quyết định phục hình–trụ–xương** | Nhiều mục tiêu xung đột, không có công thức tối ưu chung | Catalog thật, constraint engine, hiển thị nhiều ứng viên, bác sĩ duyệt | **Chưa; cần code logic riêng** |
| **E. Mô phỏng ghép/nâng xoang cá thể hóa** | Target bone mang quyết định bác sĩ; volume không phản ánh lành thương | Clinician-authored target + Boolean/voxel geometry + before/after + confidence | **Chưa; phép toán nền khả thi** |
| **F. Chất lượng xương** | CBCT GV/HU không chuẩn, thiếu nhãn chất lượng độc lập | Mô tả hình thái + bác sĩ nhập; nghiên cứu calibration riêng nếu đủ dữ liệu | **Không nên tuyên bố đã giải quyết định lượng** |
| **G. Đảm bảo an toàn và provenance** | Sai đơn vị/registration/segmentation gây báo cáo sai trầm trọng | Typed schemas, audit, fail-closed, tests phantoms, doctor confirmation | **Chưa; phải thiết kế từ đầu** |
| **H. Kết quả AI giải thích bằng tiếng Việt** | LLM có thể ảo giác số mm/giá/chỉ định | RAG từ case JSON/bảng giá + function contracts + PDF templates + review | **Có công nghệ nền, chưa chạy thực nghiệm** |

**Trả lời thẳng câu hỏi trước đó “các bài toán khó m đã giải quyết chưa?”:** **Chưa.** Hiện mới có thiết kế khả thi và repo tham khảo; chưa có source code ImplantVN, dữ liệu ca được chạy, kết quả kiểm thử hay số liệu sai số trong cuộc trao đổi để chứng minh đã giải quyết.

---

## 9. KẾ HOẠCH XÂY DỰNG NỘI BỘ — CHỈ MỘT LẦN BÀN GIAO DEMO V1

**Dự kiến 3–5 tháng**, phụ thuộc người làm, độ đầy đủ của dữ liệu, khả năng chạy repo và số lần bác sĩ phải sửa. Đây là kế hoạch triển khai **nội bộ**, không chia sản phẩm thành nhiều demo lẻ.

| Giai đoạn triển khai | Trọng tâm công việc | Bằng chứng nội bộ cần có |
|---|---|---|
| Tuần 1–2 | Data audit 2 ca thật; quyền dùng/ẩn danh; clone, pin phiên bản, chạy thử DenCT/Slicer-FSP/DentalSegmentator; lựa chọn kiến trúc UI chính | Biên bản data QC, compatibility matrix, demo smoke test các repo trên ca được phép |
| Tuần 3–5 | DICOM MPR, pano/FDI, 3D anatomy, segmentation, canal/sinus, tools chỉnh sửa, đo mm | Hai ca có masks bác sĩ rà, số đo đối chiếu, overlay rõ |
| Tuần 5–8 | IOS/bite registration, mẫu mão, static occlusion, catalog implant và planner hình học | Hai ca có mão + trụ 3D, transform QC, clearance table |
| Tuần 8–11 | Graft volume/target bone, nâng xoang hình học, before/after, clinic review | Bác sĩ vẽ/duyệt graft, volume ổn định qua reload/export |
| Tuần 11–13 | Agent tiếng Việt, bảng giá, so sánh phương án, PDF/JSON/ảnh | Báo cáo thật trên 2 ca, không bịa số/chi phí |
| Tuần 13–16+ | Tích hợp UX, unit/geometry/integration/clinical QA, sửa lỗi, thử demo offline, package | Demo **đủ F01–F14**, test report, video walkthrough, tài liệu chạy |

**Mốc kiểm thử trong bảng không phải V0.1–V0.4; chưa được tuyên bố hoàn thành demo V1 trước khi đạt checklist cuối.**

### 9.1. Thứ tự ưu tiên kỹ thuật khi nguồn lực hạn chế

Thứ tự thực thi có thể tập trung phần nhiều rủi ro trước: **(1) geometry/registration đúng, (2) nerve/sinus, (3) implant + crown, (4) graft 3D, (5) agent và giá, (6) UI đẹp**. Nhưng không cắt bỏ mục nào khỏi phạm vi nghiệm thu V1. Nếu không kịp, lùi ngày bàn giao hoặc điều chỉnh ngân sách; không đổi tên một demo thiếu chức năng thành demo đầy đủ.

### 9.2. Tổ chức nhóm tối thiểu

1. Một người lead kỹ thuật sở hữu hệ tọa độ, kiến trúc, tích hợp end-to-end và tests.
2. Một kỹ sư medical imaging/AI hiểu DICOM, segment CBCT, inference, metrics.
3. Một kỹ sư 3D CAD/geometry hoặc kỹ sư imaging đảm nhiệm luôn volume/mesh/registration/implant.
4. Một full-stack/UI nếu chọn web; có thể gộp vai trò với lead trong đội nhỏ.
5. Ít nhất một bác sĩ implant chịu trách nhiệm rà nhãn, chọn ca, mô tả hướng điều trị và duyệt kế hoạch; lý tưởng có thêm bác sĩ phục hình và reviewer thứ hai theo khả năng.

**Bất cập nhân lực:** nếu chỉ có một người lập trình chưa có kinh nghiệm medical imaging, 3–5 tháng cho đủ F01–F14 có thể không đạt. Phải xác định tài nguyên thật trước khi chốt lịch.

---

## 10. DỰ TOÁN CHI PHÍ CHI TIẾT

### 10.1. Dự toán cơ sở để có V1 demo tích hợp

**Tổng ước lượng đã trao đổi: khoảng 200–500 triệu VND**, với giả định tận dụng repo mở, dữ liệu từ phòng khám và người sáng lập hỗ trợ tổ chức/kiểm thử, chưa làm training lớn từ số 0.

| Hạng mục | Khoảng ước lượng (triệu VND) | Giả định và lưu ý |
|---|---:|---|
| Kỹ thuật AI/medical imaging/CBCT | 60–135 | Tích hợp model, masks, ROI, tests, hai ca showcase; có thể là part-time/contract theo đầu việc |
| Kỹ thuật 3D CAD/registration/graft/implant | 50–125 | IOS–CBCT, 3D tools, virtual crown, implant catalog, Boolean volume |
| Full-stack/UI và kết nối workflow | 45–105 | Một UI, case management, report/export, tương tác 3D |
| Bác sĩ cộng tác/gán nhãn/đối chiếu | 10–35 | Số giờ phụ thuộc độ khó và số lượt review |
| Hạ tầng GPU/storage/tooling | 5–25 | Thử với workload thật, local hoặc thuê GPU; không gồm training lớn |
| QA, bảo mật cơ bản, test/report/triển khai | 10–35 | Unit/integration tests, privacy review cơ bản, đóng gói |
| Dự phòng lỗi tích hợp/điều chỉnh | 20–40 | Buffer khoảng 10–15% trên một số cấu hình |
| **Cộng dải số học** | **200–500** | Các mức là kịch bản ước lượng; chưa có báo giá/tender |

Các mục **có thể chồng lấp vai trò nhân sự**, đặc biệt AI imaging với 3D geometry. Bảng dùng để lập kế hoạch phạm vi chi phí, **không có cơ sở gọi đây là giá thị trường đã khảo sát**. Nếu thuê đầy đủ nhiều chuyên gia full-time hoặc phải xây toàn bộ từ đầu, chi phí có thể cao hơn 500 triệu đáng kể.

### 10.2. Chi phí đào tạo model về sau (không mặc định đưa vào demo V1)

- Thu thập/quản trị dữ liệu và quyền dùng: phụ thuộc phòng khám, số ca và điều kiện pháp lý.
- Gán nhãn 3D canal/sinus/bone có bác sĩ kiểm soát: thường tốn **thời gian chuyên gia** hơn thao tác GPU; phải pilot đo số giờ cho 10 ca đầu.
- GPU training/tuning và model evaluation: cần đo thực tế VRAM, thời gian/epoch, kích thước CBCT và mô hình; không phát con số cố định khi chưa chọn model.
- Đa trung tâm, bảo mật, chứng nhận/tuân thủ và nghiên cứu tiền cứu là chương trình chi phí khác; chưa nằm trong ngân sách V1.

### 10.3. Kiểm soát chi phí

1. Không mua máy GPU trước khi benchmark pipeline trên 1–2 ca.
2. Không huấn luyện model khi pretrained chưa được thử/đánh giá trên data địa phương.
3. Không tự tạo thiết kế mão AI generative từ đầu nếu CAD bán tự động đã đủ chứng minh concept.
4. Không dùng license dataset phi thương mại rồi xem như miễn phí quyền kinh doanh.
5. Mọi hạng mục thuê ngoài phải có deliverables cụ thể, mã nguồn, tài liệu chạy và quyền sử dụng IP rõ ràng.

---

## 11. KIỂM THỬ KỸ THUẬT VÀ LÂM SÀNG: CÁI GÌ PHẢI CÓ SỐ LIỆU

### 11.1. Nhóm phép đo cần đối chiếu

| Chỉ số | Phương pháp đối chiếu | Báo cáo yêu cầu |
|---|---|---|
| Vị trí mất răng/FDI | Bác sĩ gán nhãn độc lập | Confusion matrix, lỗi cụ thể từng ca |
| Canal segmentation | Nhãn bác sĩ; ưu tiên ROI quanh implant | Dice + surface/Hausdorff 95% + lỗi khoảng cách tới implant |
| Sinus floor | Nhãn/chỉ điểm bác sĩ ở vùng R16 | Surface distance/độ lệch mốc liên quan |
| CBCT–IOS registration | Landmarks/surface chuẩn và bác sĩ đối chiếu | Sai số theo mm, RMS/percentile, trường hợp thất bại |
| Chiều cao/rộng xương | Hai bác sĩ đo cùng định nghĩa trên MPR | MAE/bias/95% limits of agreement, từng vùng |
| Implant clearance | Phép toán hình học kiểm thử bằng phantom đã biết | Sai số tuyệt đối mm, sai lệch do transforms và voxel |
| Graft planned volume | Synthetic volume đã biết + phép đo thủ công | mm³, sai số %, độ ổn định khi lưu/đọc lại |
| Static occlusion | Phục hình viên/bác sĩ đánh giá | Số tiếp xúc/collision bất hợp lý, lý do phải sửa |
| Agent report | So sánh từng câu/số với JSON và kế hoạch đã duyệt | Tỷ lệ bịa số liệu: mục tiêu **0 trong các test nghiệm thu** |

**Không tự đặt “mô hình đạt 95% chính xác” nếu chưa đo.** Cần thống nhất endpoint ưu tiên an toàn, ngưỡng chấp nhận và cỡ mẫu với bác sĩ trước khi chạy benchmark.

### 11.2. Kiểm thử phải có ca lỗi

- Canal mất đoạn hoặc phân đoạn lệch đúng vùng implant.
- Sinus floor khó đọc hoặc vùng quan tâm ngoài FOV.
- CBCT nhiều artifact kim loại.
- IOS quá ít răng tham chiếu hoặc bị đảo hệ tọa độ.
- Pano thiếu hoặc nhận diện nhầm FDI.
- Bite không phù hợp với upper/lower IOS.
- Implant size không có trong catalog.
- Graft target bone vẽ không kín, thể tích âm/vô lý, đơn vị nhầm mm/cm.
- Agent nhận `null`, dữ liệu bác sĩ chưa duyệt, bảng giá cũ.
- Mất mạng hoặc GPU không chạy; phần mềm lưu và báo lỗi minh bạch.

### 11.3. Checklist nghiệm thu DEMO V1

- [ ] Có **một giao diện/phần mềm** chạy hết F01–F14, trên máy trình diễn đã chuẩn bị.
- [ ] Đọc được CBCT DICOM, IOS upper, IOS lower, bite; pano thật nếu có hoặc có giải thích rõ nguồn pano tái tạo.
- [ ] Hoàn thành ca hàm dưới có ống thần kinh và ca hàm trên có xoang.
- [ ] Phân đoạn/mặt cắt/bác sĩ sửa và xác nhận, có audit.
- [ ] Đo mm bằng geometry và lưu provenance; đối chiếu bác sĩ có bảng sai số.
- [ ] Registration IOS–CBCT–bite được QC, không đảo hàm hoặc sai unit.
- [ ] Mão và implant 3D hiện đúng tương quan, chỉnh được kích thước/trục, dùng catalog thật.
- [ ] Có **mô phỏng tăng xương 3D và/hoặc nâng xoang đúng kịch bản bác sĩ**; xem trước/sau và thể tích dự kiến.
- [ ] Có ít nhất hai phương án được bác sĩ duyệt để so sánh hoặc có ghi rõ chỉ có một phương án khả thi.
- [ ] Báo cáo tiếng Việt có số đo, ảnh, bảng giá cấu phần, giới hạn và chữ ký/trạng thái duyệt.
- [ ] Có đường xuất ảnh, PDF, JSON và mesh nghiên cứu.
- [ ] Agent không tự bịa con số/chỉ định khi dữ liệu thiếu, **fail closed**.
- [ ] Tệp dữ liệu dùng trình diễn đã được ẩn danh và có quyền sử dụng đúng mục đích.
- [ ] Demo lặp lại được trên máy khác/cấu hình được mô tả, có ghi phiên bản model/repos.

**Định nghĩa thành công:** *prototype end-to-end chạy được trên ca chọn lọc và đo được sai số kỹ thuật*. Không đồng nghĩa công cụ y tế được thẩm định để dùng điều trị bệnh nhân.

---

## 12. RỦI RO, ĐIỀU KIỆN DỪNG VÀ CÁCH QUẢN TRỊ

| Rủi ro | Tác hại | Kiểm soát |
|---|---|---|
| DICOM sai spacing/coordinate | Mọi mm sai, implant lệch | Unit tests, physical-space validation, overlay phantom |
| Canal/sinus segmentation sai | Sai đánh giá khoảng cách nguy cơ | Site-level QA, clinician correction, reject khi bất định |
| Registration không đạt | Mão và implant lệch xương thực | Registration gates, landmarks, bác sĩ duyệt |
| Quá tin gray value CBCT | Tuyên bố mật độ/chất lượng xương sai | Không xuất D1–D4/HU như định lượng đã chứng minh |
| Coi graft simulation là kết quả điều trị | Tư vấn sai kỳ vọng | Watermark “mô phỏng hình học dự kiến”; giải thích giới hạn sinh học |
| Chỉ có dữ liệu 2 ca | Overfit demo, không biết lỗi hiếm | Không tuyên bố generalization; audit thêm ca khó |
| Repo/weights không đủ license | Nguy cơ vi phạm khi thương mại hóa | Inventory SPDX + data/model provenance + legal review |
| LLM bịa số/giá | Gây hiểu nhầm bệnh nhân | LLM truy xuất JSON, báo cáo template, test strict |
| GPU không đủ / Mac 16GB | Không chạy được live demo | Benchmark, cache kết quả có nhãn; GPU phù hợp có quyền dùng dữ liệu |
| Chi phí phát triển vượt dự toán | Không có V1 hoàn chỉnh | Milestone nội bộ, risk burn-down, hợp đồng theo deliverable |
| Demo đẹp nhưng không có bác sĩ xác nhận | Không thể tạo uy tín chuyên môn | Người duyệt bắt buộc, bảng đối chiếu và kết quả thực nghiệm |

**Stop conditions:** không có quyền dùng dữ liệu; không kiểm chứng hệ tọa độ/mm; canal/sinus không xác nhận được; import/register sai; không có bác sĩ chịu trách nhiệm nhận xét ca. Phần mềm vẫn có thể xem ảnh, nhưng **không được tự xuất nhận định implant phù hợp**.

---

## 13. KHẢ NĂNG THỰC TẾ, NHỮNG GÌ THỊ TRƯỜNG ĐÃ CÓ VÀ PHẦN KHÁC BIỆT

### 13.1. Dự án “đã có ai làm chưa?”

**Có các sản phẩm và repo đã giải quyết nhiều mảnh quan trọng** như CBCT viewer, implant planning, segmentation, registration, virtual prosthesis, surgical guide. Ví dụ rõ nhất là DenCT và Slicer-FSP. Vì vậy không được gọi ImplantVN là ý tưởng chưa từng tồn tại.

**Điểm có thể khác biệt** nếu thực sự làm được và kiểm thử:

1. Hợp nhất pano + CBCT + IOS + bite + prosthetic-first planning.
2. **Bác sĩ chỉ định ghép/nâng xoang → hệ thống dựng vùng bổ sung xương 3D cá thể hóa → hiển thị trước/sau và lượng ảo dự kiến**.
3. Giải thích tiếng Việt cho bệnh nhân, nhiều phương án có điều kiện và tài chính theo bảng giá phòng khám.
4. Giao diện quy trình có audit, biết không chắc chắn và chặn khẳng định quá mức.
5. Bộ dữ liệu/validation phù hợp quy trình nha khoa Việt Nam (nếu có đủ quyền, số lượng, phân phối và đánh giá).

Đây là **lợi thế sản phẩm được kỳ vọng**, **chưa phải ưu thế đã chứng minh** hoặc độc quyền sở hữu trí tuệ. Cần khảo sát thêm sản phẩm thương mại và bằng sáng chế trước khi nêu tuyên bố cạnh tranh.

### 13.2. Mức khả thi theo từng nhóm

- **Khả thi cao để demo về mặt phần mềm:** nhập DICOM/IOS, MPR/3D, phép đo hình học khi có mask đúng, placement ảo, price calculator, PDF/JSON.
- **Khả thi có điều kiện và cần hiệu chỉnh:** CBCT segmentation, pano FDI, IOS registration, crown wax-up/occlusion, graft geometry.
- **Khó hoặc chưa có bằng chứng để tự động hóa đầy đủ:** chỉ định ghép xương độc lập, chất lượng xương định lượng CBCT không chuẩn, dự đoán ổn định implant/kết quả ghép xương thật, kế hoạch điều trị không bác sĩ.

### 13.3. Định vị nên nói với nhà tài trợ

> “ImplantVN là nguyên mẫu hỗ trợ lập kế hoạch implant đơn lẻ, tích hợp hình ảnh CBCT và scan trong miệng, đánh giá xương và nguy cơ giải phẫu, thiết kế phục hình và mô phỏng thể tích ghép xương 3D do bác sĩ kiểm soát. Hệ thống xuất báo cáo và bảng phương án chi phí bằng tiếng Việt. Giai đoạn demo chứng minh quy trình kỹ thuật trên ca đã ẩn danh; các tuyên bố về độ chính xác lâm sàng sẽ được đánh giá riêng.”

Không nói “AI tự chẩn đoán, tự chỉ định, chắc chắn chính xác 100%” hoặc “thay bác sĩ” khi chưa có bằng chứng.

---

## 14. GÓI BÀN GIAO CHO NHÀ TÀI TRỢ VÀ CHO CLAUDE

### 14.1. Gói trình diễn kỹ thuật

- Bản cài chạy được hoặc website localhost/private dùng một UI tích hợp.
- Hai ca dữ liệu ẩn danh đủ dùng (hàm dưới và hàm trên), được phép chia sẻ với đúng đối tượng xem demo.
- Video walkthrough từ nhập tệp đến báo cáo (không thay thế demo live).
- Bộ ảnh 3D trước/sau, số đo, target graft, implant/crown ảo.
- Biểu đồ/sổ đo sai số so với bác sĩ; nêu dữ liệu chưa đủ.
- Báo cáo PDF bệnh nhân và báo cáo kỹ thuật bác sĩ.
- Danh sách repo/library/weights với version, giấy phép và giới hạn.
- Hướng dẫn cài đặt và chạy offline/reproducible.

### 14.2. Gói thuyết phục nhà tài trợ

1. Vấn đề phòng khám đang gặp, thời gian làm tay và quy trình hiện tại (phải đo thực tế).
2. Một câu chuyện ca hàm dưới ống thần kinh và một ca hàm trên xoang với mô hình trước/sau.
3. Chứng minh kỹ thuật chạy trên dữ liệu thật, có bác sĩ xác nhận.
4. Khác biệt tích hợp từ imaging đến phục hình/ghép xương và tài chính.
5. Kế hoạch lấy thêm data, đánh giá sai số, tránh dữ liệu rò rỉ và vi phạm license.
6. Ngân sách và mốc cần tài trợ, trình bày rõ giả định.
7. Chưa tuyên bố đã đủ điều kiện bán dưới dạng phần mềm chẩn đoán/điều trị.

### 14.3. Câu hỏi chưa được trả lời và phải thu thập từ phòng khám

| ID | Câu hỏi | Tại sao quan trọng |
|---|---|---|
| Q01 | Có chính xác bao nhiêu ca mất răng đơn lẻ với **CBCT+IOS upper/lower+bite cùng ngày hoặc tương thích**? | Khả năng làm demo và training |
| Q02 | Có một ca hàm dưới nhìn rõ canal và một ca hàm trên liên quan xoang, có bác sĩ xác nhận thiếu xương/nâng xoang nếu cần? | Test cả hai kịch bản bắt buộc |
| Q03 | IOS là STL, PLY, OBJ hay định dạng độc quyền? Có transform bite không? | Import/registration |
| Q04 | Có pano thật tương ứng từng ca hay không? | Test F02; phân biệt pano và pano tái tạo |
| Q05 | Hãng/dòng implant, kích thước thực tế, thư viện trụ/crown/abutment? | Planner không thể dùng catalog giả |
| Q06 | Giá thực tại phòng khám theo các phương án, thời gian hiệu lực, cấu phần phí? | Tư vấn tài chính không bịa |
| Q07 | Bác sĩ implant nào review segmentation, mốc, chỉ định và mô phỏng? | Ground truth và phê duyệt |
| Q08 | Quyền dùng dữ liệu cho nội bộ/demo gọi vốn/train model/thương mại được ghi cụ thể thế nào? | Quyền dữ liệu |
| Q09 | Số ca và phân phối máy CBCT/voxel, độ tuổi, hàm trên/dưới, độ khó? | Khả năng tổng quát |
| Q10 | Chọn desktop-first hay web-first cho **một demo V1**? | Quyết định nền tảng và chi phí |
| Q11 | Ngân sách tiền mặt và số người làm thực tế? | Chốt timeline khả thi |
| Q12 | Có hồ sơ bác sĩ chốt phương án cuối/kết quả sau mổ để đối chiếu không? | Validation và nghiên cứu sau demo |

---

## 15. CHỈ DẪN CHO CLAUDE KHI NHẬN TÀI LIỆU NÀY

**Vai trò được yêu cầu:** Lead Engineer/Medical Imaging Architect và người phản biện tính khả thi dự án ImplantVN.

**Đầu bài:**

> Hãy đọc toàn bộ Markdown này như **single source of truth** cho kế hoạch ImplantVN. Người sáng lập có CBCT DICOM gốc, IOS hai hàm và bite scan, có nguồn dữ liệu qua phòng khám implant của bạn. Yêu cầu không thể thay đổi: **DEMO ĐẦU TIÊN PHẢI CÓ ĐỦ F01–F14 TÍCH HỢP VÀ CHỈ BÀN GIAO MỘT DEMO V1**. Có thể chia task nội bộ nhưng không chia sản phẩm thành V0.1–V0.4. Đây là prototype hỗ trợ bác sĩ, không phải phần mềm đã được xác thực dùng phẫu thuật thật.
>
> **Việc Claude phải làm theo thứ tự:**
>
> 1. Phân tích từng repo GitHub trong phần 6 từ code thực tế, README, license, issue, version và khả năng cài; không đánh đồng README với kết quả đã kiểm chứng.
> 2. Đề xuất **một architecture cụ thể** khả thi cho demo V1, giải thích lựa chọn DenCT/React hoặc Slicer-FSP/Slicer, chỉ rõ một giao diện dùng chung.
> 3. Lập dependency graph các tác vụ: DICOM → masks/measurements → registration → crown/implant → graft → cost/agent/report.
> 4. Thiết kế data schemas, coordinate system, transforms, APIs, module interfaces, job boundaries, doctor-review states và fail-closed conditions.
> 5. Tạo proof-of-execution **trên dữ liệu công khai trước**, ghi lệnh cài, versions, environment, test outputs; **không tự nhận đã chạy trên dữ liệu bệnh nhân khi chưa có file**.
> 6. Viết issue backlog cực cụ thể cho toàn bộ F01–F14, ước tính giờ và thứ tự triển khai nội bộ; một bản phát hành demo V1 duy nhất.
> 7. Chỉ ra phần cần tích hợp thư viện có sẵn và phần bắt buộc code riêng; tính rủi ro kỹ thuật và pháp lý của weights/data.
> 8. Tạo test plan với clinical review và geometry phantom, đặc biệt canal/sinus/registration/mm/graft volume.
> 9. Tạo màn hình demo tiếng Việt, quy trình R46 và R16 và report schema mẫu; mọi chỉ số bệnh nhân trong mẫu phải ghi rõ là **synthetic/giả định** nếu không có dữ liệu thật.
> 10. Đưa ra timeline và ngân sách **điều chỉnh theo số người, kỹ năng, phần đã chạy**, nêu độ tin cậy; không tự hứa chắc chắn.
> 11. Khi gặp câu hỏi về kích thước trụ, ngưỡng khoảng cách hay chỉ định ghép/nâng xoang, chỉ triển khai cấu hình theo bác sĩ được cấp quyền và nguồn lâm sàng đã kiểm tra; không tự chọn ngưỡng universal.
> 12. Hỏi người sáng lập **chỉ những dữ kiện bắt buộc chưa có**; không hỏi lại việc DICOM/IOS hai hàm/bite đã có.

**Các kết quả Claude nên trả về đầu tiên:**

1. `REPO_AUDIT.md`: bằng chứng repo/giấy phép/version/giới hạn.
2. `ARCHITECTURE.md`: lựa chọn công nghệ cùng thiết kế hệ tọa độ và API.
3. `IMPLEMENTATION_BACKLOG.md`: toàn bộ F01–F14 thành issue có acceptance criteria, **không chia phiên bản demo**.
4. `DATA_AND_ANNOTATION_SOP.md`: intake/ẩn danh/annotation/QA.
5. `CLINICAL_VALIDATION_PLAN.md`: metrics và safety/failure rules.
6. `COST_AND_STAFFING.md`: nhân sự, lịch và dự toán có căn cứ/giả định.

**Claude được phép phản biện mạnh**: chỉ ra điều không thực tế, thiếu bằng chứng, sai logic y khoa, rủi ro giấy phép và rủi ro privacy. Không được lược bỏ tính năng F01–F14 khỏi phạm vi **bàn giao V1** nếu chưa được người sáng lập đồng ý; có thể đề nghị phương án bán tự động để đạt chức năng thật, và bắt buộc nói rõ nơi có bác sĩ can thiệp.

---

## 16. NGUỒN THAM KHẢO CÓ THỂ KIỂM TRA

Danh sách dưới đây là nguồn công khai tham khảo, không có nghĩa đã chạy các repo trên hệ thống của ImplantVN. Truy cập/đối chiếu thông tin trong quá trình tổng hợp ngày 01/12/2026; tính năng và license có thể đổi theo commit.

### 16.1. Mã nguồn và tài liệu công cụ

1. DenCT — <https://github.com/ZoliQua/Dental-CBCT-Viewer> — viewer CBCT, pano tái tạo, 3D implant planning và disclaimer nghiên cứu/demo; repo ghi MIT.
2. Slicer-FSP — <https://github.com/dnt102/Slicer-FSP> — suite trên 3D Slicer gồm registration, prosthetic, implant và xuất dữ liệu; repo ghi Apache-2.0.
3. DentalSegmentator — <https://github.com/gaudot/SlicerDentalSegmentator> — segmentation CBCT/hàm/răng/canal.
4. ToothSeg — <https://github.com/MIC-DKFZ/ToothSeg> — instance segmentation/numbering răng CBCT; repo ghi Apache-2.0.
5. DENTEX — <https://github.com/ibrahimethemhamamci/DENTEX> — pano/dental enumeration.
6. HierarchicalDet — <https://github.com/ibrahimethemhamamci/HierarchicalDet> — pano multi-label detection.
7. SlicerAutomatedDentalTools — <https://github.com/DCBIA-OrthoLab/SlicerAutomatedDentalTools> — CBCT/IOS orientation và registration.
8. DentCraft — <https://github.com/elnajar1/DentCraft> — CAD phục hình, repo ghi đang phát triển, chưa đủ để dùng lâm sàng.
9. CrownFusion — <https://github.com/JohanYe/CrownFusion> — nghiên cứu crown modeling.
10. CrownBench — <https://github.com/JiaminWoo/CrownBench> — đánh giá hình thái mão.
11. dentistry-implant-planner — <https://github.com/gomesgustavoo/dentistry-implant-planner> — CBCT planning, geometry clearance/error budgeting; lưu ý model weights không phát hành/điều kiện phi thương mại theo repo.
12. 3D Slicer Segment Editor — <https://slicer.readthedocs.io/en/latest/user_guide/modules/segmenteditor.html> — segmentation và Logical Operators/mesh.

### 16.2. Dữ liệu và nguyên tắc khoa học

13. ToothFairy2 dataset — <https://toothfairy2.grand-challenge.org/dataset/> — trang ghi CC BY-NC-SA 4.0 cho dữ liệu training.
14. Tổng quan hệ thống về chuyển gray values CBCT sang HU — <https://pubmed.ncbi.nlm.nih.gov/34148350/> — không có cơ sở dùng chuyển đổi trực tiếp không hiệu chuẩn để khẳng định HU lâm sàng.
15. Khuyến cáo/đồng thuận ITI về tăng xương sống hàm theo kế hoạch phục hình — <https://academy.iti.org/academy/consensus-database/consensus-statement/-/consensus/bone-augmentation-procedures-in-extended-alveolar-ridge-defects/1211>.
16. Tổng quan/đồng thuận ITI về implant ngắn là phương án có điều kiện trong tình huống giảm chiều cao xương — <https://onlinelibrary.wiley.com/doi/10.1111/clr.13342>.

**Khuyến cáo khi Claude dùng nguồn:** mỗi claim về khả năng phần mềm phải đối chiếu README + mã nguồn/kiểm thử thật; mỗi claim về điều trị cần nguồn lâm sàng thích hợp, kiểm tra ngày và phạm vi áp dụng. Không dùng license của repo thay cho license weights/dataset.

---

## 17. TÓM TẮT CUỐI CÙNG — QUYẾT ĐỊNH HIỆN TẠI

**ImplantVN = một nền tảng demo implant đơn lẻ, kết nối: Pano + CBCT DICOM gốc + IOS hai hàm + bite → AI giải phẫu/đo xương → phục hình 3D/khớp cắn tĩnh → implant theo phục hình → mô phỏng xương ghép/nâng xoang do bác sĩ duyệt → phương án chi phí và báo cáo tiếng Việt.**

**Demo đầu tiên là một DEMO V1 tích hợp, không chia phát hành V0.1–V0.4.**

**Đã xác nhận qua trao đổi:** có DICOM CBCT gốc, IOS hai hàm, bite scan, nguồn dữ liệu phòng khám implant; muốn demo ca đơn giản để có cơ sở tìm tài trợ.

**Chưa xác nhận:** đúng 2 ca hàm trên/dưới đủ tệp, quyền sử dụng dữ liệu, pano riêng, hãng trụ/bảng giá, bác sĩ review, nhãn ground truth, khả năng chạy repo thực trên các ca đó, tiêu chí chính xác đã đạt.

**Tính khả thi:** đầy đủ trải nghiệm dưới dạng *prototype có người chuyên môn kiểm soát* là một mục tiêu kỹ thuật có cơ sở; việc tự động hóa hoàn toàn mọi quyết định và đạt độ tin cậy lâm sàng ngay demo đầu **chưa có bằng chứng**.

**Thời gian/chi phí định hướng:** khoảng **3–5 tháng**, **200–500 triệu VND** với đội 2–3 kỹ sư kết hợp bác sĩ và mã nguồn mở, chưa được báo giá xác minh, có thể tăng theo độ phức tạp dữ liệu và scope thật.

**Bước tiếp theo bắt buộc:** audit 2 hồ sơ mẫu (hàm dưới + hàm trên), quyền dữ liệu, repo chạy thực, chọn một nền tảng UI và đo baseline geometry/segmentation. Sau đó thực hiện toàn bộ backlog F01–F14 cho **một lần bàn giao demo tích hợp**.

