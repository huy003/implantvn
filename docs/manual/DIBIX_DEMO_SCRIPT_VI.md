# Kịch Bản Trình Diễn Trực Tiếp 10 Phút — DIBIX Studio — Implant
### *(Dành Cho Buổi Giới Thiệu Với Bác Sĩ Cấy Ghép & Nhà Đầu Tư Trước Dịp Giáng Sinh)*

**Người trình bày:** Huy (Product Owner / AI Lead)  
**Ứng dụng trình diễn:** `DIBIX Studio — Implant` (`DITHABI` · Lõi kỹ thuật: `ImplantVN`) · **Runtime chuẩn:** **3D Slicer `5.8.1`**  
**Thời lượng chuẩn:** Đúng **10 phút 00 giây** (+ phần Hỏi–Đáp chuyên sâu với bác sĩ/nhà đầu tư)  
**Dữ liệu trình diễn bắt buộc:** Chỉ sử dụng 2 bộ ca mẫu kỹ thuật đã ẩn danh hoàn toàn (**`real_lower`** và **`real_upper`**) — **tuyệt đối không mở dữ liệu bệnh nhân phòng khám thật (PHI)**.

---

## 0. Cam Kết Trung Thực & Nguyên Tắc Pháp Lý Xuyên Suốt Buổi Demo (Bắt Buộc Nêu Rõ)

> [!IMPORTANT]
> **3 NGUYÊN TẮC TRUNG THỰC TẠO UY TÍN VỚI BÁC SĨ CHUYÊN GIA & NHÀ ĐẦU TƯ**
> 1. **Đúng vị thế pháp lý hiện tại:** Luôn giới thiệu rõ ngay từ phút đầu tiên: `DIBIX Studio — Implant` hiện là **nguyên mẫu nghiên cứu & đào tạo nội bộ (`DITHABI · Nguyên mẫu nghiên cứu (ESTIMATED)` / `RESEARCH / EDUCATIONAL USE ONLY`)**, **chưa đăng ký lưu hành trang thiết bị y tế**, không bao giờ tự động duyệt kế hoạch điều trị và bác sĩ lâm sàng luôn là người chịu trách nhiệm xác nhận cuối cùng.
> 2. **Đúng chuẩn vật lý hình ảnh F06:** Tuyệt đối **không tuyên bố đo được mật độ xương định lượng (`HU` hay phân loại `Misch D1–D4`)** từ ảnh CBCT. Giải thích rõ CBCT chỉ đo **giá trị xám chưa hiệu chuẩn (`GV`)** và không đo được lực siết (`Ncm`) hay chỉ số `ISQ` — chính sự trung thực khoa học này sẽ chinh phục các bác sĩ phẫu thuật giàu kinh nghiệm.
> 3. **Không phóng đại so với Blue Sky Plan:** Tuyệt đối **không tuyên bố vượt trội hay tương đương lâm sàng với Blue Sky Plan** khi chưa hoàn tất đo đạc thực địa. Nêu rõ hai hạng mục kiểm chứng độc lập gồm **DoD #11** (benchmark đối đầu trực tiếp trên cùng bộ dữ liệu với Blue Sky Plan) và **DoD #12** (in 3D vật lý kiểm tra độ khít trên mẫu hàm thực kèm đo thước kẹp & quét quang học) đã có bộ công cụ đo đạc tự động và **đang chờ xác nhận thực tế**.

### Checklist 5 phút trước giờ lên hình ("Zero-Surprise Setup")
- [ ] Khởi động ứng dụng bằng lối tắt **`DIBIX Studio (Demo)`** (`DIBIXStudio.exe --mode demo` trên bản cài Windows Path A — *khác với lối tắt mặc định **`DIBIX Studio`** vốn chạy `--mode clinic` ở trạng thái trống kèm biểu ngữ nghiên cứu*; trong môi trường dev/repo dùng `scripts\Launch_DIBIX_Studio.bat --mode demo` — lưu ý file `.bat` hiện nhận `--mode demo` hoặc `--mode audit`, chưa nhận `--mode clinic`) để mở sẵn tại màn hình chào mừng **`DIBIX Studio — DIBIX Implant`** (`Chưa mở ca`), giao diện tối **Dark-Slate**, runtime **3D Slicer `5.8.1`**, độ phân giải màn hình `1920×1080` (tỷ lệ phóng chữ Windows `100%–125%`).
- [ ] Kiểm tra 2 nút **`Mở ca mẫu Hàm dưới (real_lower)`** và **`Mở ca mẫu Hàm trên (real_upper)`** đều sáng sẵn sàng.
- [ ] Chuẩn bị sẵn vị trí lưu tệp phiên `.ivnsess.json` nằm **trong thư mục bundle ca mẫu hoặc thư mục cha của bundle** *(yêu cầu `bundle_reference` của `SESSION_VERSION = 1`)* và thư mục mở nhanh tệp PDF nháp (`ImplantVN_demo_reports`).
- [ ] Tắt mọi thông báo tin nhắn cá nhân và đóng các phần mềm chiếm dụng VRAM nền.

---

## 1. Bảng Phân Bổ Thời Lượng 10 Phút (Timeline Tổng Quan)

| Mốc thời gian | Thời lượng | Phần trình diễn | Điểm nhấn thị giác & Giá trị cốt lõi |
| :---: | :---: | :--- | :--- |
| **`00:00 – 01:15`** | `1p 15s` | **Mở màn:** Hệ sinh thái `DIBIX Studio` & Triết lý An toàn | Giao diện Dark-Slate, bộ chuyển `DIBIX Implant` \| `DIBIX Ortho`, huy hiệu `Nguyên mẫu nghiên cứu (ESTIMATED)`. |
| **`01:15 – 02:30`** | `1p 15s` | **Chặng 1:** Nạp ca thật ẩn danh 1-chạm & Khung nhìn 3D/MPR | Bấm `Mở ca mẫu Hàm dưới (real_lower)`, phím tắt `Ctrl+1/2/3`, thẻ sẵn sàng hồ sơ & giao diện 4 bước tinh gọn. |
| **`02:30 – 04:00`** | `1p 30s` | **Chặng 2:** Mở 9 bước chuyên sâu — Pano, Ống thần kinh, Khớp IOS & Chuẩn F06 | Chuyển `Chế độ: Đầy đủ (9 bước)`, xem ống thần kinh trong xương bán trong suốt (Bước 3), khớp tự động IOS–CBCT (Bước 4) & bảng 11×3 vòng xám `GV` chuẩn F06 (Bước 5). |
| **`04:00 – 06:15`** | `2p 15s` | **Chặng 3:** Đặt trụ thời gian thực, Đa trụ All-on-X (8 trụ) & Nhật ký Kiểm định | Kéo trụ trực tiếp trên 3D+MPR (Bước 7), mở `Đa-Implant & All-on-X` (`All-on-X Bar + MUA`), mở tab `Kiểm định / Audit` (giới thiệu động cơ QC 7 phân hệ). |
| **`06:15 – 08:00`** | `1p 45s` | **Chặng 4:** Máng phẫu thuật, Vùng lẹm 3D, Bảng khoan `Ctrl+D` & Phiên `.ivnsess.json` | Bản đồ màu góc lẹm 3D, `Cửa sổ kiểm tra máng`, `Bảng khoan` xem cữ 3D, lưu phiên `Ctrl+S` & mở lại bằng nút `Mở phiên`. |
| **`08:00 – 09:15`** | `1p 15s` | **Chặng 5:** Hai tầng quản trị — PDF Nháp vs Khóa `CS-2` & Tư vấn Bệnh nhân | `Ctrl+P` xuất `Xuất PDF nháp`, đổi sang `Kiểm định chặt (Clinical Audit)` xem khóa `CS-2` & cơ chế `Chế độ Tư vấn Bệnh nhân` chỉ đọc. |
| **`09:15 – 10:00`** | `0p 45s` | **Kết thúc:** Minh bạch lộ trình kiểm chứng thực địa | Chốt DoD #2 (AI RTX offline), DoD #8 (catalog từ PDF chính hãng) và 2 mốc thực nghiệm đang triển khai DoD #11 & DoD #12. |

---

## 2. Kịch Bản Chi Tiết Từng Cú Nhấp Chuột, Thời Gian Phản Hồi & Lời Thoại

### Mở màn (`00:00 – 01:15`) — Định vị sản phẩm & Tuyên bố minh bạch
- **Trạng thái màn hình:** Màn hình chào mừng **`DIBIX Studio — DIBIX Implant`** đang mở, chưa nạp ca.
- **Thao tác chuột (chậm, rõ ràng):**
  1. Di chuột chỉ vào nhãn thương hiệu góc trên bên trái **`DIBIX Studio · Implant`** và huy hiệu màu hổ phách góc trên bên phải **`DITHABI · Nguyên mẫu nghiên cứu (ESTIMATED)`**.
  2. Nhấp thử nút **`DIBIX Ortho`** trên thanh trên cùng *(phản hồi tức thì `< 0.1 giây` — hiện thẻ thông báo phân hệ mở rộng giai đoạn sau)*, rồi nhấp **`Quay lại DIBIX Implant`**.
- **Lời thoại gợi ý:**
  > *"Xin chào các anh chị bác sĩ và quý đối tác. Trước mắt chúng ta là **DIBIX Studio — Implant** thuộc bộ giải pháp nha khoa số DITHABI, vận hành hoàn toàn cục bộ trên máy trạm Windows tại phòng khám. Ngay từ đầu, tôi xin minh bạch ba điểm cốt lõi: Thứ nhất, đây là **nguyên mẫu nghiên cứu nội bộ (`ESTIMATED`)**, chưa đăng ký thiết bị y tế và không dùng cho điều trị thật khi chưa qua nghiệm thu lâm sàng. Thứ hai, đây không phải công cụ vẽ CAD tự động thay bác sĩ, mà là **hệ thống hỗ trợ ra quyết định có cổng kiểm định an toàn fail-closed**: AI tính toán và gợi ý minh bạch, còn quyền sửa và ký duyệt 100% thuộc về bác sĩ."*

---

### Chặng 1 (`01:15 – 02:30`) — Nạp ca thật ẩn danh 1-chạm & Giao diện Cơ bản 4 Bước
- **Thao tác chuột & bàn phím:**
  1. Tại màn hình chào mừng, nhấp nút **`Mở ca mẫu Hàm dưới (real_lower)`**.
     - *Thời gian chờ dự kiến:* **Đo thực tế trên máy demo khi tổng duyệt** (có thể dao động `~10 – 60 giây` ở lần nạp lạnh đầu tiên trên CPU khi dựng thể tích CBCT thật đã khử định danh, mặt nạ phân đoạn AI cục bộ và lưới quét trong miệng IOS). Trong lúc chờ nạp ca, giới thiệu ngắn gọn cơ chế chạy AI offline trên GPU RTX tại phòng khám.
  2. Khi cảnh 3D và 3 lát cắt MPR hiện lên (màn hình chào mừng tự động biến mất, nhường `> 70%` diện tích cho hình ảnh): nhấn lần lượt **`Ctrl+2`** (*`3D lớn` — phản hồi `< 0.1 giây`*), xoay nhẹ khối xương 3D, nhấn **`Ctrl+3`** (*`3D + MPR ngang`*), rồi nhấn **`Ctrl+1`** quay về **`4-ô MPR+3D`**.
  3. Chỉ vào cột bên trái đang ở **`Chế độ: Cơ bản (4 bước)`** gồm 4 nút trang **`1` (`Chuẩn bị ca`)**, **`2` (`Đặt implant`)**, **`3` (`Tạo máng`)**, **`4` (`Xuất STL và phiếu ca`)** và **Thẻ sẵn sàng hồ sơ** (hiển thị kích thước CBCT, số lưới IOS, số lớp phân đoạn nháp AI — hoàn toàn không có tên hay đường dẫn bệnh nhân).
- **Lời thoại gợi ý:**
  > *"Chỉ với một cú nhấp, ca CBCT hàm dưới kèm mẫu quét IOS đã nạp xong. Các bác sĩ thấy trên thanh tiêu đề và thẻ sẵn sàng không hiển thị tên bệnh nhân hay đường dẫn ổ đĩa — hệ thống áp dụng sàng lọc theo mẫu đối với các thẻ định danh DICOM và giữ toàn bộ dữ liệu cục bộ tại máy trạm. Ở chế độ ghế nha hàng ngày, chúng tôi rút gọn toàn bộ quy trình thành **4 trang thao tác cơ bản** để không gian 3D và 3 lát cắt MPR chiếm trọn hơn 70% màn hình, kết hợp phím tắt `Ctrl+1, 2, 3` chuyển góc nhìn tức thì."*

---

### Chặng 2 (`02:30 – 04:00`) — Chuyển sang Đầy đủ 9 Bước: Giải phẫu 3D, Khớp IOS–CBCT & Chuẩn vật lý F06
- **Thao tác chuột:**
  1. Trên thanh công cụ trên cùng, nhấp nút **`Chế độ: Cơ bản (4 bước)`** để chuyển sang **`Chế độ: Đầy đủ (9 bước)`** *(phản hồi tức thì `< 0.1 giây`)*.
  2. Nhấp **`2. Pano & Vị trí mất răng FDI`**: chỉ vào dòng cảnh báo *"Không dùng pano để đo chiều rộng ngoài–trong"* và ô xác nhận **`Răng mất`** theo mã FDI.
  3. Nhấp **`3. Phân đoạn giải phẫu 3D`**:
     - *Điểm nhấn thị giác:* Lớp xương hàm 3D hiển thị bán trong suốt (mặc định `45%` theo `layers.py`), làm lộ rõ đường **ống thần kinh hàm dưới (IAN)** màu cam đỏ chạy bên trong xương!
     - Chỉ vào hộp **`Vẽ / Sửa ống thần kinh hàm dưới`** (nút **`Đặt điểm trên lát cắt`**, **`Bán kính ống`**).
     - *(Nhánh linh hoạt 20 giây nếu có bác sĩ chuyên hàm trên hỏi về xoang)*: Chỉ nút **`Mở Ca Mẫu Thật: Hàm trên`** và giải thích ở ca hàm trên Bước 3 sẽ hiển thị hộp **`Vùng xoang hàm và chiều cao xương (RBH)`** cùng mô phỏng vòm nâng xoang và cửa sổ bên Caldwell-Luc.
  4. Nhấp **`4. Ghép IOS – CBCT – Bite`**:
     - Nhấp **`Ghép tự động IOS–CBCT (đề xuất)`**.
     - *Thời gian chờ dự kiến:* **`~2 – 5 giây`** chạy bất đồng bộ ở luồng nền (giao diện vẫn mượt, có nút **`Hủy ghép tự động`**). Chỉ vào đường viền lưới IOS khớp sát lên rìa men răng CBCT trên cả 3 lát cắt MPR kèm thông số sai số RMS (`ESTIMATED`), và chỉ hộp **`Đóng lưới IOS hở cho CAD (offset/SDF/thân máng)`**.
  5. Nhấp **`5. Đo xương & Chất lượng xương định tính`**:
     - Tích chọn **`Bám theo implant (gần–xa, ngoài–trong, ngang trục)`**, rồi nhấp **`Lấy mẫu GV dọc trục và quanh chóp implant`** *(phản hồi `< 0.3 giây`)*.
     - Chỉ vào bảng **11 mức độ sâu × 3 lớp đồng tâm (`Tâm r=0 (GV)`, `Giữa 0.6R (GV)`, `Vỏ 1.0R (GV)`)** và hộp **`Chất lượng xương định tính`**.
- **Lời thoại gợi ý:**
  > *"Khi cần kiểm soát chuyên sâu, một cú nhấp mở ra đầy đủ **9 bước kỹ thuật**. Tại Bước 3, xương 3D tự chuyển bán trong suốt để bác sĩ kiểm tra và chỉnh trực tiếp từng điểm của ống thần kinh hàm dưới. Tại Bước 4, thuật toán tự trích bề mặt răng từ AI và ghép cứng IOS vào CBCT ở luồng nền chỉ trong vài giây nhưng vẫn giữ trạng thái nháp để bác sĩ rà trên 3 lát cắt. Đặc biệt ở Bước 5, xin các bác sĩ lưu ý **chuẩn trung thực F06** của chúng tôi: máy CBCT không phải CT đa dãy đã hiệu chuẩn, nên phần mềm tuyệt đối không bịa ra con số `HU` hay phán xương `D1–D4`. Thay vào đó, chúng tôi đo **11 tầng sâu × 3 vòng đồng tâm giá trị xám chưa hiệu chuẩn (`GV`)** kết hợp biểu mẫu để bác sĩ đánh giá trực tiếp độ dày vỏ xương và mật độ bè xương."*

---

### Chặng 3 (`04:00 – 06:15`) — Trái tim Bước 7: Kéo trụ Thời gian thực, Đa trụ All-on-X (8 Trụ) & Nhật Ký Kiểm Định (`ivn.review`)
- **Thao tác chuột:**
  1. Nhấp **`7. Ứng viên Implant, Thiếu xương & Mô phỏng ghép`**.
  2. Trong hộp **`Chỉnh tay implant`** (đang tích sẵn **`Hiện tay kéo/xoay 3D và MPR`**):
     - Nắm tay kéo trên lát cắt MPR hoặc tăng/giảm nhẹ ô tọa độ `Z` của **`Nền implant LPS (X / Y / Z)`** khoảng `0.5 – 1.0 mm` về phía ống thần kinh *(phản hồi `< 0.1 giây`)*.
     - Cho khán giả thấy hình chiếu trụ di chuyển đồng bộ trên cả 3 lát cắt MPR và bảng khoảng cách tới ống thần kinh / chân răng kề / tỷ lệ ngập trong xương tính lại ngay lập tức. Nhấp **`Hoàn tác chỉnh sửa`** (hoặc `Ctrl+Z`) để đưa trụ về vị trí an toàn.
     - Chỉ nhanh vào hộp **`QC độ ổn định sơ khởi và tải lực tức thì · NHÁP`** (ô nhập `Lực siết trong mổ (Ncm)` và `Chỉ số RFA ISQ (1-100)` chỉ mở cho số đo cơ học thực tế).
  3. Cuộn xuống mở ngăn gập **`Đa-Implant & All-on-X`**:
     - Mở danh sách **`Chế độ phục hình đa trụ`**, chọn **`All-on-X Bar + MUA`** *(lập tức hiện hai ô `Cantilever T (mm)` và `Cantilever P (mm)`)*.
     - Chọn một vị trí răng FDI khác trên cung hàm, nhấp **`Thêm từ trụ chính`**, rồi nhấp **`Đánh giá các trụ`** *(chạy nền `< 1 giây` — kiểm tra độ song song, bù góc Multi-Unit Abutment, Passive-Fit & nhú lợi)*.
  4. Chuyển sang tab **`Kiểm định / Audit`** ở đầu cột trái *(phản hồi tức thì `< 0.1 giây`)*:
     - Chỉ vào biểu ngữ **`NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT`** và khung nhật ký bất biến **`Lịch sử phiên bản & Audit (ivn.review)`**; giới thiệu mô-đun **Bảng kiểm tra QC 7 phân hệ** (`case_qc_dashboard.py` — hiện đã kiểm thử độc lập ở lớp logic/widget, chưa gắn nút riêng lên thanh TopBar) bao quát từ *Hình ảnh DICOM & Chuẩn F06*, *Giải phẫu Ống thần kinh & Xoang hàm*, *Đăng ký CBCT–IOS*, *Đặt Implant & Động học khoan*, *Máng phẫu thuật*, *Phục hình Mão – Cầu – Ti-base* đến *Quản trị Xuất hồ sơ & Khóa duyệt CS-2*. Sau đó quay lại tab **`Quy trình`** → Bước 7.
- **Lời thoại gợi ý:**
  > *"Tại Bước 7, khi bác sĩ kéo hoặc nghiêng trụ trên bất kỳ lát cắt MPR nào, khoảng cách thực tới ống thần kinh và vách xương được tính lại tức thì. Với các ca mất nhiều răng hoặc toàn hàm, ngăn **Đa-Implant & All-on-X** hỗ trợ tối đa **8 trụ**, đánh giá song song, độ khít thụ động Passive-Fit, hướng lắp Multi-Unit Abutment và nhịp vói thanh Bar ngay ở luồng nền. Bên cạnh đó, tab **Kiểm định / Audit** ghi lại nhật ký phiên bản bất biến (`ivn.review`), và chúng tôi đã xây dựng xong mô-đun **bảng kiểm tra QC 7 phân hệ** chỉ đọc (đang lên lịch gắn thẳng lên thanh công cụ) để kiểm soát không bỏ sót khâu nào."*

---

### Chặng 4 (`06:15 – 08:00`) — Thiết kế Máng Phẫu Thuật, Cửa Sổ Kiểm Tra, Bảng Khoan `Ctrl+D` & Phiên `.ivnsess.json`
- **Thao tác chuột & bàn phím:**
  1. Vẫn tại Bước 7, chỉ vào hộp **`Cửa sổ kiểm tra máng · NHÁP`** (nút **`Thêm cửa sổ`**, **`Tự sinh theo FDI`** mỗi 3 răng để kiểm tra độ ấn khít máng lên múi răng thật).
  2. Trong hộp **`Máng hướng dẫn`**:
     - Mở ngăn **`Hướng lắp máng & vùng lẹm (Undercut · NHÁP)`**, nhấp **`Kiểm hướng lắp & vùng lẹm`** *(phản hồi `~1 – 3 giây` — hiển thị tỷ lệ diện tích vùng lẹm cần block-out và bản đồ màu góc lẹm 3D trực tiếp trên mẫu hàm)*.
     - Nhấp nút **`Xem trước nhanh (nháp)`** *(thời gian chờ dự kiến `~3 – 7 giây` ở luồng nền — dựng thân máng 3D ôm sát cung răng kèm ống dẫn sleeve và báo kết quả QC độ khít lỗ sleeve)*.
  3. Nhấn phím tắt **`Ctrl+D`** (hoặc nhấp nút **`Bảng khoan`** trên thanh công cụ trên cùng):
     - Ngăn **`Trình tự mũi khoan & Cữ 3D · NHÁP`** mở ra với bộ minh họa `Mô phỏng V2-03 (sim-K)` (chỉ có trên ca mẫu ở chế độ Trải nghiệm).
     - **Nhấp chuột vào dòng bước khoan số 1 rồi dòng số 2 trong bảng** *(phản hồi `< 0.2 giây`)*: trên khung 3D xuất hiện ngay khối **cữ chặn mũi khoan (`C-collar`) màu cam** tương ứng với chiều cao bù trừ của từng mũi! *(Lưu ý: ngăn này chỉ hiển thị `sim-K` trên ca mẫu ở chế độ Trải nghiệm; trên ca phòng khám, bộ kit khoan hãng thật được kiểm soát tại cổng xuất PDF `CS-2` / `MISSING_KIT`.)*
  4. Nhấn **`Ctrl+S`** để lưu tệp phiên làm việc vào thư mục bundle hoặc thư mục cha của bundle (ví dụ `ca_trinh_dien.ivnsess.json`, *phản hồi `< 0.5 giây`; yêu cầu `bundle_reference` của `SESSION_VERSION = 1`*), và giới thiệu nút **`Mở phiên`** (nằm trong ngăn gập **`Phiên ca: Lưu / Mở / Hoàn tác`** ở giao diện Đầy đủ 9 bước — hiện chưa gắn phím tắt `Ctrl+O`) bảo toàn tọa độ trụ đơn, đường ống thần kinh, ma trận đăng ký, cửa sổ máng và lịch sử duyệt kèm mã băm SHA-256 chống sai lệch dữ liệu *(danh sách đa trụ All-on-X hiện chỉ giữ trong bộ nhớ phiên mở, chưa ghi vào `.ivnsess.json`)*.
- **Lời thoại gợi ý:**
  > *"Từ vị trí trụ vừa đặt, phần mềm đo ngay bản đồ vùng lẹm 3D theo hướng lắp, bố trí cửa sổ kiểm tra độ khít và dựng bản xem trước thân máng phẫu thuật. Khi tôi nhấn `Ctrl+D` mở **Bảng khoan** và chọn từng bước mũi khoan, cữ chặn độ sâu 3D hiện lên trực tiếp trên cảnh. Một điểm rất quan trọng về an toàn: bộ `sim-K` này chỉ được phép chạy minh họa trên ca mẫu; khi mở ca bệnh nhân thật tại phòng khám, hệ thống tự động khóa bộ mô phỏng và bắt buộc đối chiếu catalog hãng thật đã ký duyệt từ tài liệu PDF của nhà sản xuất. Toàn bộ phiên làm việc được lưu gọn bằng `Ctrl+S` ra tệp `.ivnsess.json` có sàng lọc PHI và đường dẫn theo mẫu (best-effort — không bảo đảm loại bỏ hoàn toàn PHI, vì vậy vẫn bắt buộc lưu cục bộ và rà soát thủ công trước khi chia sẻ), và mở lại qua nút **Mở phiên** sẽ khôi phục chính xác tới từng phân số milimét."*

---

### Chặng 5 (`08:00 – 09:15`) — Hai Tầng Quản Trị An Toàn: PDF Nháp vs Khóa `CS-2` & Chế Độ Tư Vấn Bệnh Nhân
- **Thao tác chuột & bàn phím:**
  1. Đang ở chế độ `Trải nghiệm / Demo nội bộ` trên ca mẫu `real_lower`, nhấn **`Ctrl+P`** (hoặc nhấp nút **`Xuất PDF nháp`** trên thanh công cụ trên cùng).
     - *Thời gian phản hồi:* **`~1 – 2 giây`**. Thanh trạng thái báo `Đã xuất PDF Nháp (Trải nghiệm): ...pdf` (bản PDF có dấu đóng rõ **`BẢN NHÁP TRẢI NGHIỆM — CHƯA DUYỆT`**, chạy sàng lọc PHI theo mẫu best-effort qua `_reject_phi_in_sections` và chặn thuật ngữ F06 trong `_render_draft_pdf` — không đi qua `ivn.report_guard`).
  2. Bây giờ, tại ô **`Chế độ:`** ở đầu cột trái, chuyển từ `Trải nghiệm / Demo nội bộ` sang **`Kiểm định chặt (Clinical Audit)`** *(phản hồi `< 0.1 giây`)*:
     - **Chỉ ngay vào 3 thay đổi tức thì trên màn hình:**
       1. Huy hiệu đổi sang màu xanh đậm **`KIỂM ĐỊNH CHẶT · chỉ là gợi ý, bác sĩ quyết định · KHÔNG DÙNG LÂM SÀNG`**.
       2. Các bước `2 → 9` lập tức hiện biểu tượng ổ khóa **`🔒`** và nút **`Xuất PDF`** trên TopBar chuyển sang trạng thái **khóa (`PDF: Khóa (CS-2)`)**!
       3. Ở Bước 1 hiện ra hộp **`Rà soát & duyệt bước (Kiểm định chặt)`**. Nhấp thử **`Duyệt bước này`** tại Bước 1 *(Bước 1 chuyển sang `[Đã duyệt]` và Bước 2 mở khóa `🔓`)*; đồng thời mở nhanh tab **`Kiểm định / Audit`** để cho khán giả thấy dòng nhật ký vừa được ghi vào **`Lịch sử phiên bản & Audit (ivn.review)`** và ô chọn **`Chế độ Tư vấn Bệnh nhân`** (chế độ chỉ đọc dùng khi xoay màn hình giải thích cho bệnh nhân sau khi đã duyệt xong Bước 8).
- **Lời thoại gợi ý:**
  > *"Cuối cùng là điểm tạo nên sự khác biệt về quản trị rủi ro y khoa của DIBIX Studio. Ở chế độ Trải nghiệm trên ca mẫu (`DIBIX Studio (Demo)`), tôi nhấn `Ctrl+P` để xuất nhanh tờ PDF nháp có đóng dấu rõ 'Chưa duyệt'. Nhưng ngay khoảnh khắc chuyển sang **Kiểm định chặt (Clinical Audit)** — cũng là chế độ mặc định khi mở lối tắt **`DIBIX Studio`** (`--mode clinic`, trạng thái trống) tại phòng khám — cổng an toàn **CS-2** lập tức khóa nút xuất PDF và khóa tuần tự từng bước. AI không bao giờ có quyền bấm nút Duyệt; bác sĩ phải tự duyệt từng khâu, và nếu bất kỳ ai quay lại sửa đường ống thần kinh hay dịch khớp IOS ở bước trước, toàn bộ các bước phía sau tự động chuyển sang trạng thái **Lỗi thời (`superseded`)**, buộc phải rà soát lại trước khi xuất máng hay mở **Chế độ Tư vấn Bệnh nhân** chỉ đọc."*

---

### Kết thúc (`09:15 – 10:00`) — Chốt Thông Điệp & Lộ Trình Kiểm Chứng Thực Địa
- **Lời thoại kết thúc (45 giây, dứt khoát, rõ ràng):**
  > *"Tóm lại trong 10 phút, chúng ta vừa đi trọn quy trình từ CBCT + IOS cục bộ, đặt trụ đơn & đa trụ All-on-X 8 trụ, nhật ký kiểm định bất biến `ivn.review`, thiết kế máng phẫu thuật, cữ khoan 3D đến cổng kiểm định CS-2 và báo cáo tiếng Việt có sàng lọc PHI theo mẫu (best-effort). Về bước tiếp theo, chúng tôi giữ nguyên kỷ luật kỹ thuật: hoàn tất nghiệm thu thực địa trên Windows RTX 3060/4070 cho bộ cài độc lập **Path A** + AI phân đoạn offline (**DoD #2 & #10**), nạp catalog hãng từ PDF gốc qua quy trình kiểm chứng kép (**DoD #8**), tiến hành đo benchmark đối đầu trực tiếp trên cùng bộ ca với Blue Sky Plan (**DoD #11**) và in resin 3D kiểm chứng độ khít vật lý trên mẫu hàm thực (**DoD #12**) trước khi bước vào giai đoạn thẩm định lâm sàng tiếp theo. Xin cảm ơn và rất mong nhận được các câu hỏi thẳng thắn nhất từ các bác sĩ và quý vị!"*

---

## 3. Cẩm Nang Trả Lời Trung Thực 8 Câu Hỏi "Khó" Của Bác Sĩ & Nhà Đầu Tư

### Câu hỏi 1 (Bác sĩ phẫu thuật): *"Phần mềm có đo được mật độ xương HU và phân loại xương D1–D4 theo Misch để tôi quyết định tải lực tức thì không?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Dạ không — và chúng tôi chủ động chặn tính năng đó theo chuẩn vật lý F06. Trên máy CBCT nha khoa chùm tia hình nón, tán xạ tia X và kích thước trường chụp (FOV) làm giá trị voxel dao động rất lớn giữa các máy, nên việc quy đổi trực tiếp ra đơn vị `HU` hay kết luận cứng xương `D1–D4` trên CBCT là thiếu cơ sở vật lý và dễ gây ngộ nhận nguy hiểm. Tương tự, ảnh X-quang không thể đo được lực siết cơ học hay độ ổn định cộng hưởng từ. Thay vào đó, ở Bước 5 phần mềm cung cấp **biểu đồ 11 tầng sâu × 3 vòng đồng tâm giá trị xám chưa hiệu chuẩn (`GV`)** để bác sĩ quan sát tương quan vỏ–tủy tương đối tại đúng vị trí đặt trụ, kết hợp biểu mẫu đánh giá hình thái vỏ/bè xương; còn ở Bước 7 có ô riêng để bác sĩ nhập **lực siết `Ncm` và chỉ số `ISQ` thực đo tại ghế mổ** trước khi đánh giá tải lực tức thì."*

### Câu hỏi 2 (Bác sĩ đang dùng phần mềm ngoại): *"Phòng khám tôi đang dùng Blue Sky Plan rất quen rồi, DIBIX Implant tốt hơn Blue Sky Plan ở chỗ nào?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Chúng tôi tuyệt đối không tuyên bố vượt trội hay thay thế lâm sàng Blue Sky Plan khi chưa có số liệu đo kiểm thực địa độc lập. Blue Sky Plan là một phần mềm thương mại rất mạnh và lâu đời. Hướng đi riêng của DIBIX Studio tập trung vào 3 bài toán thực tế tại phòng khám Việt Nam: (1) Giao diện tiếng Việt hai tầng (4 bước tinh gọn tại ghế nha và 9 bước kiểm định chặt) hướng tới mô hình **QC 7 phân hệ** (mô-đun độc lập chờ gắn lên giao diện chính) và so sánh phương án Pareto không trọng số ẩn; (2) Quản trị rủi ro chặt chẽ — tách bạch `[AI tạo]` với `[Bác sĩ đã sửa]`, tự động đánh dấu lỗi thời khi sửa bước trước và lưu biên bản hiệu chỉnh chuyên gia (EKB); (3) Chạy 100% offline tại máy trạm phòng khám kèm sàng lọc PHI theo mẫu (best-effort; vẫn bắt buộc giữ cục bộ và rà soát thủ công). Hiện chúng tôi đã xây dựng xong bộ công cụ đo đối đầu khách quan (**DoD #11**) và quy trình in 3D đo độ khít thực tế trên mẫu hàm (**DoD #12**), và sẽ công bố minh bạch cả những bước nhanh hơn lẫn những bước còn chậm hơn sau đợt kiểm chứng thực tế."*

### Câu hỏi 3 (Bác sĩ lo ngại an toàn giải phẫu): *"AI tự vẽ ống thần kinh hàm dưới có đáng tin không? Nếu AI bắt sót đoạn lỗ cằm làm tê môi bệnh nhân thì ai chịu trách nhiệm?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Đó chính là lý do mọi kết quả từ mô hình AI (`DentalSegmentator` / `nnUNetv2`) trong hệ thống chỉ mang trạng thái **bản nháp `draft_ai` (`ESTIMATED`)** và bị khóa cứng trong mã nguồn `ivn.review` không bao giờ tự chuyển sang `Đã duyệt` được. Về mặt thuật toán, chúng tôi còn tắt bộ lọc xóa đảo nhỏ trên nhãn ống thần kinh để không vô tình xóa mất đoạn ống mảnh quanh lỗ cằm, đồng thời giữ cố định bước trượt `-step_size 0.5` không hạ chất lượng khi thiếu VRAM. Nhưng chốt chặn quyết định vẫn là bác sĩ ở Bước 3: xương 3D hiển thị bán trong suốt (`45%`) và bác sĩ có công cụ chấm/sửa trực tiếp tâm ống cùng bán kính ống trên lát cắt MPR, kèm trừ ngân sách sai số rời rạc hóa voxel khi cảnh báo khoảng cách ở Bước 7."*

### Câu hỏi 4 (Chủ phòng khám): *"Phòng khám tôi cấy trụ Osstem, Dentium và Straumann. Phần mềm có sẵn thư viện trụ và bộ kit khoan của các hãng này chưa?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Trong kho mã nguồn mặc định, chúng tôi **không nhúng thông số thương mại chép tay chưa kiểm chứng** (`config/catalogs/SYNTHETIC.json` chỉ chứa dữ liệu tổng hợp gắn `catalog_kind: "SYNTHETIC_DEMO"` và `not_real_clinical_products: true`, bị cổng ca thật từ chối) để tránh rủi ro sai lệch kích thước ống sleeve hoặc chiều dài mũi khoan giữa các đời bộ kit. Trên bản nhánh hiện tại, phòng khám sinh **2 biểu mẫu JSON trống** bằng `scripts/check_l6_data_readiness.py --generate-catalog-template` (gọi `ivn.catalog.generate_commercial_catalog_template()`, gắn `TEMPLATE_PLACEHOLDER_NOT_CLINICAL` / `UNVERIFIED_EXAMPLE`, `is_template: true`, `not_real_clinical_products: true`), nhập thông số từ tài liệu PDF/IFU chính hãng, chạy `check_l6_data_readiness.py --catalog ...` kiểm đạt `READY_FOR_L6` và kết hợp **nhập kép độc lập chiều dài chóp mũi khoan (`T24` trong `real_case_unlock.local.json`)**. *(Lưu ý minh bạch: công cụ băm đối chiếu PDF gốc `pdf_sha256` / nhập CSV `scripts/import_vendor_catalog.py` và cờ ký duyệt `human_verified` chưa có trong checkout hiện tại; bác sĩ vẫn bắt buộc tự đối chiếu trang-đối-trang với tài liệu hãng.)*"

### Câu hỏi 5 (Quản trị / Bảo mật): *"Dữ liệu CBCT của bệnh nhân có phải tải lên máy chủ đám mây để chạy AI không? Tên tuổi, số điện thoại bệnh nhân được bảo vệ thế nào?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"100% không lên đám mây. Mô hình phân đoạn AI chạy hoàn toàn offline ngay trên card đồ họa NVIDIA RTX 3060/4070 của máy trạm phòng khám với các khóa chặn kết nối mạng (`HF_HUB_OFFLINE=1`). Ngay cả trên máy tính Windows dùng tên tài khoản tiếng Việt có dấu, trình khởi chạy cũng tự tạo vùng dữ liệu riêng được khóa quyền truy cập NTFS ACL theo mã bảo mật SID của từng người dùng (`C:\DIBIXData\u_<12hex>` — tuyệt đối không dùng chung `C:\DIBIXStudio`). Giao diện, tệp phiên `.ivnsess.json`, báo cáo PDF và công cụ thu thập log hỗ trợ kỹ thuật (`collect_logs.py`) áp dụng **sàng lọc thông tin định danh theo mẫu (best-effort)** — không bảo đảm khử định danh tuyệt đối và không thay thế việc rà soát thủ công hay quy định giữ dữ liệu cục bộ; riêng `collect_logs.py` loại trừ thư mục `cases/`, tệp DICOM/STL/ảnh, chỉ đọc đuôi văn bản và quét chặn byte `DICM` (offset `128..131`) *(lưu ý quản trị viên hiện không đưa thủ công `seg_tmp/` hay `Slicer_*.log`/`SlicerQT*.log` vào `--extra` vì quy tắc chặn theo tên đó chưa có trên `main`)*."*

### Câu hỏi 6 (Bác sĩ muốn dùng ngay): *"Tuần sau phòng khám tôi có ca cấy răng 46, tôi cài bản này rồi in máng mổ luôn cho bệnh nhân được chưa?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Dạ tuyệt đối **chưa dùng cho phẫu thuật trên bệnh nhân thật** ở thời điểm này. Hiện tại phần mềm đang ở giai đoạn **nguyên mẫu nghiên cứu nội bộ (`RESEARCH ONLY · ESTIMATED`)** và chưa đăng ký lưu hành trang thiết bị y tế. Bước hợp tác phù hợp nhất ngay sau buổi hôm nay là chạy đánh giá song song trên các ca dữ liệu đã ẩn danh tại máy trạm phòng khám và in 3D thử nghiệm lắp trên **mẫu hàm thạch cao / mẫu hàm nhựa (DoD #12)** để bác sĩ trực tiếp đo kiểm độ khít cơ học và góp ý chuyên môn cùng nhóm phát triển."*

### Câu hỏi 7 (Nhà đầu tư): *"Hệ thống có 'Kho tri thức chuyên gia (Expert Knowledge Base — EKB)', nghĩa là AI sẽ tự học trực tiếp sau mỗi ca bác sĩ sửa phải không?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Ở phiên bản V1, chúng tôi tách bạch rất rõ: **lưu trữ tri thức có cấu trúc khác với tự động huấn luyện lại mô hình**. Trong lĩnh vực thiết bị y tế, một mô hình tự biến đổi trọng số ngầm sau mỗi ca sẽ phá vỡ tính tất định và không thể kiểm định an toàn. Vì vậy, ở V1, mỗi khi chuyên gia hiệu chỉnh phương án đề xuất của AI tại Bước 8, EKB ghi lại chính xác vector độ lệch (`mm`, `°`), thay đổi kích thước/ghép xương và mã lý do lâm sàng có kiểm soát. Đây là tài sản dữ liệu chuẩn hóa chất lượng cao để đội ngũ nghiên cứu phân tích thống kê và huấn luyện có kiểm định ở các thế hệ sau, chứ phần mềm không tự ý thay đổi thuật toán ngay tại máy phòng khám."*

### Câu hỏi 8 (Nhà đầu tư / Giám đốc CNTT): *"Việc cài đặt cho các phòng khám tại Việt Nam có phức tạp không khi máy tính phòng khám thường cài Windows tiếng Việt và không có đội ngũ IT chuyên sâu?"*
- **Câu trả lời chuẩn & trung thực:**
  > *"Chúng tôi đã đóng gói theo kiến trúc bộ cài độc lập **Path A (`Inno Setup` + trình khởi chạy Win32 `DIBIXStudio.exe`)** tích hợp sẵn runtime **3D Slicer `5.8.1`** portable, không bắt phòng khám tự cài Python hay cấu hình Slicer thủ công. Tài khoản ASCII cài vào `%LOCALAPPDATA%\Programs\DIBIXStudio` (dữ liệu tại `%LOCALAPPDATA%\DIBIXStudio`); nếu tài khoản Windows có dấu tiếng Việt, bộ cài tự chuyển sang cài cấp máy tại `%ProgramFiles%\DIBIXStudio` kèm vùng dữ liệu khóa ACL riêng `C:\DIBIXData\u_<12hex>` (không bao giờ dùng thư mục chung `C:\DIBIXStudio`). Đi kèm là kịch bản `scripts/setup_windows_nnunet_gpu.ps1` dựng môi trường AI CUDA *(hỗ trợ `-WheelDir` cài offline hoàn toàn trên nhánh `S3-AI-1` chờ hợp nhất)* và lệnh kiểm định 1-chạm `scripts/verify_win_rtx_ai_seg.py` xuất biên bản nghiệm thu phần cứng rõ ràng."*
