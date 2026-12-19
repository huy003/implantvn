# Sổ Tay Lâm Sàng DIBIX Studio — Implant (Tài Liệu Hướng Dẫn Bác Sĩ)

**Sản phẩm hiển thị:** `DIBIX Studio — Implant` (`DIBIX Implant`)  
**Nhà phát hành:** `DITHABI` · **Hệ sinh thái:** `DIBIX Studio — Digital Dentistry Suite` · **Lõi kỹ thuật:** `ImplantVN`  
**Phiên bản tài liệu:** Stage 3 (12/2026) · **Hệ tọa độ chuẩn duy nhất:** `CBCT_LPS` (đơn vị `mm`) · **Runtime chuẩn:** **3D Slicer `5.8.1`**

---

## 1. Tuyên Bố Pháp Lý, Phạm Vi Nghiên Cứu & Giới Hạn Lâm Sàng (Bắt Buộc Đọc Trước Khi Sử Dụng)

> [!CAUTION]
> **NGUYÊN MẪU NGHIÊN CỨU & ĐÀO TẠO (`RESEARCH / EDUCATIONAL USE ONLY · ESTIMATED`) — KHÔNG DÙNG CHO PHẪU THUẬT THẬT**
> - **`DIBIX Studio — Implant`** là **nguyên mẫu nghiên cứu nội bộ**, luôn hiển thị huy hiệu thường trực **`DITHABI · Nguyên mẫu nghiên cứu (ESTIMATED)`** và biểu ngữ **`NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT`** *(chỉ phục vụ nghiên cứu / đào tạo, không thay thế điều trị lâm sàng)*.
> - Phần mềm **chưa đăng ký lưu hành trang thiết bị y tế**, không thay thế chẩn đoán hình ảnh, chỉ định phẫu thuật hay phán quyết chuyên môn của bác sĩ.
> - Phần mềm **tuyệt đối không tự động phê duyệt kế hoạch điều trị**. Tuy nhiên, kiểm soát tác nhân hiện tại (`ivn.review`, `workflow_gate.assert_human_clinician`, `real_plan._require_export`) **chỉ là bộ lọc nhãn tác nhân (`is_ai_actor`)** nhằm chặn chuỗi rỗng, sai kiểu hoặc giống danh tính tự động (`AI`, `system`, `agent`) — **phần mềm không xác thực danh tính người dùng thực tế đang ngồi trước máy trạm** (mã người duyệt mặc định trên giao diện là `BAC-SI-TAI-MAY`; `assert_human_clinician` và `_require_export` không tra cứu danh sách người duyệt, riêng một số thao tác như xác nhận FDI, ngưỡng mở khóa và `ivn.decision` có kiểm thêm allowlist `config/reviewers.json` nhưng vẫn không có đăng nhập/chữ ký định danh). Phòng khám chịu trách nhiệm kiểm soát truy cập máy trạm để bảo đảm đúng bác sĩ lâm sàng rà soát, ký nhận từng bước và chịu trách nhiệm chuyên môn.

### 1.1. Quy tắc vật lý hình ảnh F06 (Giá trị xám CBCT & Độ ổn định cơ học)
1. **Không quy đổi mật độ xương định lượng từ CBCT:** Máy chụp cắt lớp chùm tia hình nón (CBCT) nha khoa chỉ ghi nhận **giá trị xám chưa hiệu chuẩn (`GV` — Uncalibrated Gray Values)** do hiện tượng tán xạ tia X góc rộng, cứng hóa chùm tia, nhiễu kim loại và sự phụ thuộc vào trường chụp (FOV) của từng thiết bị. Do đó, phần mềm **tuyệt đối không tính toán, không hiển thị và không tuyên bố mật độ xương định lượng** (cấm gán đơn vị `HU` hay phân loại mật độ xương định lượng `Misch D1–D4` / `Lekholm & Zarb` từ ảnh CBCT).
2. **Không suy diễn lực siết đặt trụ và chỉ số ISQ từ ảnh X-quang:** Ảnh CBCT không đo được đặc tính cơ sinh học trong mổ. Phần mềm không bao giờ dự đoán **lực siết đặt trụ (`Insertion Torque`, `Ncm`)** hay **chỉ số ổn định cộng hưởng từ (`ISQ` / RFA)** từ dữ liệu hình ảnh. Tại Bước 7, ô đánh giá ổn định sơ khởi chỉ tiếp nhận số đo cơ học thực tế do bác sĩ trực tiếp đo tại ghế nha trong quá trình phẫu thuật.

### 1.2. Minh bạch trạng thái đối chiếu kỹ thuật & kiểm chứng thực nghiệm
- Phần mềm **không tuyên bố vượt trội hay tương đương lâm sàng** so với **Blue Sky Plan** hoặc các phần mềm thương mại đã có giấy phép lưu hành.
- Hai hạng mục kiểm chứng độc lập trên thế giới thực hiện đang ở trạng thái **chờ thực hiện và xác nhận thực tế** (*pending real-world verification*):
  - **DoD #11 (Đối chiếu song song đầu–cuối với Blue Sky Plan):** đo sai lệch vị trí trụ (`mm`, `°`), độ lệch bề mặt lưới STL máng phẫu thuật (`RMS`, `P95`, `Hausdorff`) và thời gian thao tác trên cùng bộ dữ liệu CBCT + IOS.
  - **DoD #12 (Kiểm chứng in 3D vật lý trên mẫu hàm):** in nhựa resin thực tế, kiểm tra độ khít thụ động (passive seating), độ bập bênh (rocking) qua cửa sổ kiểm tra và đo dung sai lỗ gắn ống dẫn hướng (`sleeve bore`) bằng thước kẹp / máy quét quang học.

### 1.3. Bảo mật dữ liệu bệnh nhân & Sàng lọc PHI (xử lý cục bộ)
- Toàn bộ quá trình phân đoạn AI, ghép lưới và dựng CAD diễn ra **100% cục bộ tại máy trạm**, không truyền dữ liệu lên đám mây. Dữ liệu bệnh nhân thật chỉ được lưu giữ và xử lý nội bộ tại phòng khám theo quy định bảo mật y tế.
- Các lớp bảo vệ trong mã nguồn (`ivn/phi_f06_guard.py`, `ivn/report_pdf.py`) chỉ thực hiện **sàng lọc theo mẫu (pattern-based, best-effort)** đối với các thẻ định danh DICOM PS3.15, email, số điện thoại, dãy 9–12 chữ số kiểu CCCD/CMND và một số mẫu đường dẫn máy trạm — **không bảo đảm khử định danh đầy đủ (full de-identification) và không thay thế việc bác sĩ / người vận hành rà soát thủ công** trước khi lưu trữ, in ấn hoặc chia sẻ. Giao diện tiêu đề, thanh trạng thái HUD và tệp phiên `.ivnsess.json` được thiết kế tránh hiển thị tên bệnh nhân và đường dẫn tuyệt đối (với ca phòng khám chỉ lưu mã cục bộ ẩn danh), nhưng vẫn bắt buộc quản lý nghiêm ngặt tại máy trạm cục bộ.

---

## 2. Tổng Quan Giao Diện `DIBIX Studio — Implant` & Bảng Phím Tắt

Giao diện sử dụng tông màu tối lâm sàng (**Dark-Slate**) độ tương phản cao cho ảnh CBCT, trong đó khung điều khiển bên trái chỉ chiếm `~26%–30%` chiều rộng để nhường `≥ 70%` diện tích màn hình cho không gian 3D và 3 lát cắt MPR trực giao (`Red` — Axial, `Yellow` — Sagittal/Gần–Xa, `Green` — Coronal/Ngoài–Trong).

### 2.1. Thanh công cụ phía trên (`StudioTopBar`)
Từ trái sang phải, thanh công cụ gồm các thành phần:
- **Nhận diện & chuyển phân hệ:** Nhãn **`DIBIX Studio · Implant`**, nút **`DIBIX Implant`** (đang hoạt động) và nút **`DIBIX Ortho`** (phân hệ chỉnh nha mở rộng giai đoạn sau — khi nhấp sẽ hiển thị thẻ trạng thái tích hợp mà vẫn giữ nguyên 100% ca Implant đang mở; bấm **`Quay lại DIBIX Implant`** để trở về ngay).
- **Nhãn trạng thái ca (ẩn tên bệnh nhân, chỉ mã ca):** Hiển thị **`Chưa mở ca`**, **`real_lower · Hàm dưới`**, **`real_upper · Hàm trên`**, hoặc **`Ca phòng khám · Hàm dưới`** / **`Ca phòng khám · Hàm trên`**.
- **Cụm nút bố cục khung nhìn 1-chạm:**
  - **`4-ô MPR+3D`**: Hiển thị đồng thời khung 3D và 3 lát cắt MPR.
  - **`3D lớn`**: Phóng toàn bộ không gian 3D để quan sát hướng trụ, cầu phục hình và máng phẫu thuật.
  - **`3D + MPR ngang`**: Khung 3D lớn phía trên kèm 3 lát cắt MPR xếp ngang phía dưới.
- **Cụm tác vụ lâm sàng nhanh:**
  - **`Bảng khoan`**: Chuyển nhanh tới bảng trình tự mũi khoan và cữ khoan 3D tại Bước 7.
  - **`Xuất PDF`** (hoặc **`Xuất PDF nháp`** trong chế độ Trải nghiệm trên ca mẫu): Xuất báo cáo tiếng Việt qua cổng an toàn `CS-2`.
  - **`Chế độ: Cơ bản (4 bước)`** ↔ **`Chế độ: Đầy đủ (9 bước)`**: Chuyển đổi giữa giao diện tinh gọn 4 trang và giao diện đầy đủ 9 bước kỹ thuật.
  - **`Mở ca / Đổi ca`**: Quay về khu vực chọn ca mẫu hoặc nạp thư mục DICOM + IOS mới.
  *(Ghi chú: nút **`Mở phiên`** `.ivnsess.json` nằm trong ngăn gập **`Phiên ca: Lưu / Mở / Hoàn tác`** của giao diện Đầy đủ 9 bước; mô-đun **Bảng kiểm tra QC 7 phân hệ** `case_qc_dashboard.py` đã có widget độc lập và chưa gắn nút lên thanh công cụ TopBar.)*
- **Huy hiệu giới hạn pháp lý:** **`DITHABI · Nguyên mẫu nghiên cứu (ESTIMATED)`**.

### 2.2. Màn hình chào mừng (`StudioWelcomeBanner`) & Thanh HUD chân trang (`StudioFooter`)
- Khi chưa mở ca, dải chào mừng hiển thị 3 nút khởi động nhanh (tự động ẩn ngay sau khi nạp ca):
  - **`Mở ca mẫu Hàm dưới (real_lower)`**
  - **`Mở ca mẫu Hàm trên (real_upper)`**
  - **`Mở thư mục ca DICOM + IOS...`**
- Thanh chân trang hiển thị dòng nhận diện **`DITHABI · DIBIX Studio — Digital Dentistry Suite (Engine: ImplantVN)`** bên trái, bố cục hiện hành bên phải, và **thanh HUD trung tâm** cập nhật trực tiếp: chế độ vận hành, bước hiện tại (`Bước X/9`), số bước đã duyệt (`Duyệt Y/9`) và trạng thái khóa xuất báo cáo (`PDF: Khóa (CS-2)` / `PDF: Nháp sẵn sàng` / `PDF: Sẵn sàng`).

### 2.3. Bảng tổ hợp phím tắt lâm sàng

| Tổ hợp phím | Tên tác vụ trên giao diện | Chức năng & Cơ chế bảo vệ |
| :--- | :--- | :--- |
| `Ctrl+1` | **Bố cục 4-ô MPR+3D** | Chuyển sang khung nhìn 4 ô tiêu chuẩn (`FourUp`). |
| `Ctrl+2` | **Bố cục 3D lớn** | Phóng lớn khung nhìn 3D toàn vùng hiển thị (`OneUp3D`). |
| `Ctrl+3` | **Bố cục 3D + MPR ngang** | Khung 3D lớn phía trên + 3 lát cắt MPR xếp ngang phía dưới (`Conventional`). |
| `Ctrl+Z` | **Hoàn tác** | Hoàn tác thao tác chỉnh sửa CAD gần nhất (tự động tạo phiên bản mới trên `ReviewGraph` nếu bước đó từng được duyệt). |
| `Ctrl+Y` | **Làm lại** | Khôi phục thao tác CAD vừa hoàn tác qua ngăn xếp lệnh phiên. |
| `Ctrl+S` | **Lưu phiên (.ivnsess.json)** | Lưu trạng thái phiên làm việc (`.ivnsess.json`) khi đang ở Chế độ Bác sĩ và hồ sơ không bị khóa QC. |
| `Ctrl+D` | **Mở nhanh Bảng khoan** | Nhảy thẳng tới Bước 7 và mở ngăn trình tự mũi khoan & cữ khoan 3D (khóa trong Chế độ Tư vấn). |
| `Ctrl+P` | **Xuất báo cáo PDF** | Gọi cổng xuất PDF `CS-2` fail-closed (nếu chưa đủ điều kiện duyệt hoặc thiếu kit khoan hãng, hệ thống chặn xuất và không ghi tệp). |

*(Hiện có đúng **8 tổ hợp phím tắt** đăng ký trong `STUDIO_SHORTCUTS`. Để mở lại phiên làm việc `.ivnsess.json`, dùng nút **`Mở phiên`** trong ngăn gập **`Phiên ca: Lưu / Mở / Hoàn tác`** ở giao diện Đầy đủ 9 bước.)*

---

## 3. Chế Độ Giao Diện (4 Bước vs 9 Bước) & Ba Chế Độ Vận Hành

### 3.1. Chế độ giao diện: Cơ bản (4 trang Chairside) vs Đầy đủ (9 bước kỹ thuật)

1. **Giao diện Cơ bản (`Chế độ: Cơ bản (4 bước)`) — Mặc định khi khởi động:**
   - Thanh tác vụ nhanh trên đỉnh khung trái: **`Lùi`**, **`Hoàn tác`**, **`Làm lại`**, **`Lưu phiên`**, **`Đổi ca`**, cùng nút chuyển **`Nâng cao / Kiểm định`** *(nút **`Mở phiên`** nằm trong ngăn **`Phiên ca: Lưu / Mở / Hoàn tác`** khi bật Đầy đủ 9 bước)*.
   - Gom 9 bước kỹ thuật thành **4 trang lâm sàng tại ghế nha** (cùng dùng chung một nguồn trạng thái `ShellSession` phía sau):
     - **Trang `1` — `Chuẩn bị ca`** *(Bước 1–4)*: Nạp CBCT + IOS, chạy phân đoạn AI cục bộ, xem thẻ sẵn sàng hồ sơ và khớp tự động IOS–CBCT.
     - **Trang `2` — `Đặt implant`** *(Bước 5–8)*: Chỉnh cỡ trụ/catalog, kéo trụ trên 3D/MPR, bật **`Bám trục`**, **`Về ban đầu`**, chốt **`Dùng vị trí này làm mốc L8`**, hoặc bấm dải nút công cụ chuyên sâu (**`Chọn răng`**, **`Giải phẫu`**, **`Kiểm khớp`**, **`Đo / L8`**, **`Mão`**, **`Tọa độ`** — mở mục **`Đa-Implant & All-on-X`** ở cuối Bước 7, **`So sánh`**).
     - **Trang `3` — `Tạo máng`** *(Bước 7 — Máng phẫu thuật)*: Xem trước thân máng, mở **`Công cụ nhanh`** (**`Trình tự mũi khoan`**, **`Cửa sổ kiểm tra`**, **`Mẫu in 3D`**).
     - **Trang `4` — `Xuất STL và phiếu ca`** *(Bước 9)*: Kiểm tra điều kiện cổng duyệt và xuất gói STL nghiên cứu / phiếu PDF tiếng Việt.

2. **Giao diện Đầy đủ (`Chế độ: Đầy đủ (9 bước)` / bật `Nâng cao / Kiểm định`):**
   - Hiển thị 2 thẻ (tab) chính:
     - **Tab `Quy trình`:** Danh sách 9 bước `1 → 9`, khung điều khiển chi tiết của từng bước, ngăn gập **`Phiên ca: Lưu / Mở / Hoàn tác`** (chứa **`Mở phiên`**, **`Lưu phiên`**, **`Kit và ngưỡng…`**) và ngăn gập **`Lớp hiển thị 3D/MPR & Trước/Sau ghép xương`** (quản lý bật/tắt và độ mờ của **10 lớp hiển thị**: *Ảnh CBCT gốc*, *Xương hàm (CurrentBone)*, *Ống thần kinh hàm dưới (IAN)*, *Xoang hàm & Đáy xoang*, *Răng & Chân răng kế cận*, *Scan trong miệng (IOS trên/dưới)*, *Bite scan (Khớp cắn tĩnh)*, *Mão phục hình ảo*, *Hình bao Implant & Vùng an toàn*, *Vùng ghép xương / Nâng xoang dự kiến*).
     - **Tab `Kiểm định / Audit`:** Ô chọn **`Chế độ xem:`** (`Chế độ Bác sĩ` / `Chế độ Tư vấn Bệnh nhân`), các biểu ngữ cảnh báo nghiên cứu và ô nhật ký bất biến **`Lịch sử phiên bản & Audit (ivn.review)`** *(mô-đun **`Bảng kiểm tra QC 7 phân hệ`** `case_qc_dashboard.py` hiện là widget độc lập chờ gắn trực tiếp vào giao diện)*.

### 3.2. Ba chế độ vận hành & kiểm soát phê duyệt

*(Khi mở lối tắt **`DIBIX Studio`** mặc định trên Windows, tham số **`--mode clinic`** tự khởi chạy ở trạng thái trống trong chế độ **`Kiểm định chặt (audit)`** kèm biểu ngữ nghiên cứu; lối tắt **`DIBIX Studio (Demo)`** mới truyền **`--mode demo`** để vào chế độ Trải nghiệm.)*

| Chế độ | Nơi chuyển đổi | Biểu ngữ / Huy hiệu nhận diện | Quy tắc mở bước, chỉnh sửa & xuất hồ sơ |
| :--- | :--- | :--- | :--- |
| **1. Trải nghiệm / Demo nội bộ** (`demo`) | Ô **`Chế độ:`** ở đầu khung nâng cao | Nền cam sẫm: **`NHÁP / NGHIÊN CỨU — CHƯA DUYỆT · KHÔNG DÙNG LÂM SÀNG`** | Mở tự do các bước `1 → 9` để khảo sát nhanh; **ẩn toàn bộ nút duyệt bước**; mọi thao tác kéo trụ chỉ là bản xem thử (`preview_only`), không ghi vào đồ thị duyệt. Chỉ cho phép **`Xuất PDF nháp`** trên 2 ca mẫu ẩn danh; **khóa xuất chính thức trên mọi ca phòng khám**. |
| **2. Kiểm định chặt (Clinical Audit)** (`audit`) | Ô **`Chế độ:`** ở đầu khung nâng cao | Nền xanh đậm: **`KIỂM ĐỊNH CHẶT · chỉ là gợi ý, bác sĩ quyết định · KHÔNG DÙNG LÂM SÀNG`** | Khóa tuần tự nghiêm ngặt (`🔓` đã mở / `🔒` đang khóa), gắn nhãn nguồn gốc **`[AI tạo]`** hoặc **`[Bác sĩ đã sửa]`**. Bác sĩ phải tự bấm duyệt từng bước `1 → 9`. Nếu quay lại sửa bước trước, mọi bước phụ thuộc phía sau tự động chuyển sang **`Lỗi thời` (`superseded`)** và buộc duyệt lại. |
| **3. Chế độ Tư vấn Bệnh nhân** (`patient_consultation`) | Ô **`Chế độ xem:`** trong tab **`Kiểm định / Audit`** | Thanh HUD: **`HUD: Tư vấn chỉ đọc · Bước X/9 · PDF: Khóa`** | **Chỉ đọc hoàn toàn (`read-only`).** Cổng an toàn **chặn không cho vào chế độ này** nếu kế hoạch Bước 8 (`approved_plan`) và toàn bộ dữ liệu thượng nguồn chưa được bác sĩ duyệt (`approved`). Tự động ẩn mọi lớp chưa duyệt và khóa mọi nút chỉnh sửa / xuất tệp. |

---

## 4. Hướng Dẫn Thao Tác Chi Tiết Từng Bước (Bước 1 → Bước 9)

> [!TIP]
> Trong chế độ **`Kiểm định chặt (Clinical Audit)`**, ở cuối mỗi trang bước `1 → 9` đều có hộp **`Rà soát & duyệt bước (Kiểm định chặt)`** gồm 4 nút:
> - **`Bắt đầu rà soát`**: Chuyển trạng thái sang `Đang rà soát` (`under_review`).
> - **`Đánh dấu đã sửa`**: Ghi nhận bác sĩ đã can thiệp thủ công (`[Bác sĩ đã sửa]`) và đánh dấu `Lỗi thời` các bước phía sau.
> - **`Duyệt bước này`**: Xác nhận hoàn tất bước hiện tại để mở khóa bước kế tiếp (hệ thống tự động kiểm tra điều kiện tiên quyết trước khi cho phép duyệt).
> - **`Từ chối`**: Đánh dấu bước không đạt yêu cầu lâm sàng (`Từ chối`), chặn toàn bộ các bước phụ thuộc phía sau.

---

### Bước 1: Nhập hồ sơ ca & QC đầu vào (`F01`)

**Mục tiêu:** Nạp thể tích CBCT DICOM cùng lưới quét trong miệng IOS (`.stl`, `.ply`, `.obj`), kiểm định chất lượng dữ liệu đầu vào và chạy phân đoạn giải phẫu AI cục bộ.

1. **Mở ca mẫu chuẩn tại máy (phục vụ làm quen & kiểm thử kỹ thuật):**
   - Nhấp trực tiếp **`Mở ca mẫu Hàm dưới (real_lower)`** hoặc **`Mở ca mẫu Hàm trên (real_upper)`** trên màn hình chào mừng (hoặc dùng hai nút **`Mở Ca Mẫu Thật: Hàm dưới`** / **`Mở Ca Mẫu Thật: Hàm trên`** hay chọn trong danh sách thả xuống rồi bấm **`Nạp ca đã chọn`**).
2. **Nhập ca lâm sàng từ phòng khám:**
   - Nhấp **`Mở thư mục ca DICOM + IOS...`** (trên màn hình chào mừng) hoặc **`Mở ca DICOM + IOS mới...`** (ở Bước 1).
   - **Chọn DICOM:** Chọn **`Thư mục chứa một series DICOM CBCT`** (thư mục chứa đúng một chuỗi lát cắt liên tục, khoảng cách lát đồng nhất).
   - **Chọn lưới IOS:** Chọn tệp **`Lưới IOS cùng ca (mm)`** định dạng `.stl` hoặc `.ply` trên hộp thoại nhập ca *(kích thước tính theo đơn vị milimét; backend `clinic_case_import.py` và ngăn nhập lưới ở Bước 4 chấp nhận thêm `.obj`, nhưng hộp thoại chọn tệp Bước 1 hiện lọc `*.stl *.ply`)*.
   - **Hộp thoại `Xác định hàm của IOS`:**
     - Chọn **`Hàm của IOS`**: **`Hàm dưới`** hoặc **`Hàm trên`** (nút `OK` chỉ sáng sau khi chọn rõ hàm; hãy kiểm tra kỹ chiều trái/phải của ca).
     - Chọn **`FDI (tùy chọn, chưa xác nhận)`**: chỉ là ghi chú ban đầu, bác sĩ vẫn phải xác nhận chính thức ở Bước 2.
     - *(Ghi chú kỹ thuật)* Hộp thoại Bước 1 hiện **chưa có nút đính kèm thư mục phân đoạn sẵn trên giao diện**; việc gắn cặp tệp `seg.npz` + `seg_meta.json` đã chạy sẵn từ máy trạm GPU RTX nội bộ (khớp mã băm SHA-256 của chính thể tích CBCT đó) hiện thực hiện qua API backend `clinic_case_import.attach_precomputed_segmentation`.
3. **Cổng QC đầu vào & Thẻ sẵn sàng hồ sơ:**
   - Phần mềm tự động kiểm tra tính liên tục hình học DICOM, kiểm tra lưới IOS và áp dụng sàng lọc PHI theo mẫu (best-effort) để tránh đưa thẻ định danh lên giao diện *(không thay thế quy trình khử định danh đầy đủ hay rà soát thủ công)*. Nếu tệp đầu vào lỗi hoặc người dùng hủy hộp thoại, hệ thống **fail-closed** (báo lý do và giữ nguyên ca cũ đang mở).
   - Xem tóm tắt trực quan trên thẻ sẵn sàng: trạng thái CBCT (kích thước lưới voxel), số lưới IOS, trạng thái phân đoạn và trạng thái ghép IOS–CBCT.
4. **Phân đoạn giải phẫu AI cục bộ (`DentalSegmentator` / `nnUNetv2`):**
   - Với ca phòng khám chưa có mặt nạ phân đoạn, bấm **`Chạy lại phân đoạn`** (hoặc nút hành động gợi ý trên thẻ sẵn sàng) để chạy phân đoạn ngay trên GPU tại máy (không hiện cửa sổ dòng lệnh đen; có thể bấm **`Hủy tác vụ`** bất cứ lúc nào để dừng cây tiến trình an toàn).
   - **Lưu ý quan trọng:** Mặt nạ AI sinh ra (xương hàm, răng, ống thần kinh hàm dưới) luôn mang trạng thái **`Nháp` (`draft_ai` · `ESTIMATED`)** và **chưa phân đoạn tự động xoang hàm** (`sinus_segmented = false`). Bác sĩ bắt buộc kiểm tra và hiệu chỉnh ở Bước 3.

---

### Bước 2: Pano & Vị trí mất răng FDI (`F02`, `F03`)

**Mục tiêu:** Dựng đường cong cung hàm để xem toàn cảnh Panoramic / CPR nháp từ CBCT và xác nhận mã vị trí răng mất theo hệ FDI.

> [!WARNING]
> **Nguyên tắc đo đạc:** Tuyệt đối **không dùng ảnh Pano tái tạo để đo chiều rộng xương ngoài–trong** do biến dạng hình chiếu cong. Mọi phép đo kích thước xương bắt buộc thực hiện trên lát cắt MPR trực giao ở Bước 5 và Bước 7.

1. **Tái tạo ảnh toàn cảnh & lát cắt cong (`Cung hàm & Pano / CPR · NHÁP`):**
   - Mở ngăn gập **`Cung hàm & Pano / CPR · NHÁP`** (yêu cầu đang ở giao diện Đầy đủ / Nâng cao và Chế độ Bác sĩ).
   - Nhấp **`Đặt điểm cung`**, sau đó chấm tối thiểu **3 điểm** dọc giữa sống hàm trên lát cắt ngang (Axial), đi từ vùng răng cối bên này qua vùng răng cửa sang vùng răng cối bên đối diện; nhấp chuột phải để kết thúc đặt điểm (dùng **`Bỏ điểm cuối`** nếu chấm lệch, hoặc kéo trực tiếp các điểm điều khiển trên lát cắt).
   - Điều chỉnh **`Bề dày MIP`** (`1–40 mm`, mặc định `16 mm`) và nhấp **`Dựng Pano & CPR (nháp)`**.
   - Kéo thanh trượt ngang để lướt qua từng lát cắt vuông góc cung hàm (CPR) nhằm khảo sát sơ bộ vùng mất răng.
2. **Xác nhận vị trí mất răng FDI (bắt buộc trên ca thật):**
   - Tại mục **`Răng mất`**, mở danh sách **`-- Chọn mã FDI --`** (từ `FDI 11` đến `FDI 48` theo đúng hàm của ca).
   - Nhấp **`Xác nhận vị trí mất răng (ca thật)`**. Mọi gợi ý FDI tự động của AI không bao giờ tự có hiệu lực pháp lý nội bộ nếu bác sĩ chưa bấm nút xác nhận này.

---

### Bước 3: Phân đoạn giải phẫu 3D (`F04`)

**Mục tiêu:** Kiểm tra mặt nạ xương và chân răng kế cận; vẽ hoặc tinh chỉnh đường đi ống thần kinh hàm dưới (ca hàm dưới) hoặc phân đoạn khoang khí xoang hàm & đo chiều cao xương còn lại RBH (ca hàm trên).

- Lớp xương hàm 3D có độ mờ mặc định bán trong suốt (`45%`, cấu hình `default_opacity=0.45` trong `layers.py`) để bác sĩ quan sát rõ cấu trúc giải phẫu bên trong xương (có thể tùy chỉnh thêm tại ngăn **`Lớp hiển thị 3D/MPR & Trước/Sau ghép xương`**; phần mềm không tự đổi lại độ mờ xương khi bấm chuyển sang Bước 3).

#### A. Đường hàm dưới — `Vẽ / Sửa ống thần kinh hàm dưới`
1. Nhấp **`Đặt điểm trên lát cắt`** (nút chuyển sang trạng thái **`Dừng đặt điểm`**). Chấm tuần tự các điểm tâm dọc theo lòng ống thần kinh răng dưới (IAN) và lỗ cằm trên các lát cắt MPR.
2. Nhấp lại **`Dừng đặt điểm`** khi hoàn tất.
3. Tinh chỉnh chi tiết:
   - Chọn một điểm trong danh sách để chỉnh chính xác tọa độ **`L (mm)`**, **`P (mm)`**, **`S (mm)`**, hoặc kéo trực tiếp điểm đó trên lát cắt MPR.
   - Bấm **`Chèn giữa điểm chọn và điểm sau`** để tăng mật độ điểm ở đoạn cong (như vùng quai trước lỗ cằm — *anterior loop*), hoặc bấm **`Xóa điểm đã chọn`**.
   - Điều chỉnh **`Bán kính ống`** (`mm`) khớp với khẩu kính ống thần kinh thực tế trên lát cắt.
4. Đường ống do bác sĩ vẽ/chỉnh tại đây sẽ được ưu tiên sử dụng trực tiếp để tính khoảng cách an toàn khi đặt trụ ở Bước 7.

#### B. Đường hàm trên — `Vùng xoang hàm và chiều cao xương (RBH)`
1. Nhấp **`Đặt hạt giống trong khoang khí`**, sau đó chấm 1 điểm nằm rõ trong lòng khoang khí xoang hàm trên ở vùng mất răng.
2. Nhấp **`Đặt điểm mào xương (đo về phía hạt giống)`**, chấm 1 điểm tại đỉnh mào xương ổ răng ngay vị trí dự kiến cấy trụ.
3. Kiểm tra các tham số **`Hộp ROI X × Y × Z (mm)`**, **`Ngưỡng khí (giá trị xám ≤)`**, **`Ngưỡng xương (giá trị xám ≥)`** và **`Sai số RBH (mm)`** (được nạp từ tệp `config/presets/sinus_bsr_observed.json` — **lưu ý nguồn thật ghi trong tệp là `preset_source: "ivn_synthetic_check"` / `ESTIMATED`, KHÔNG phải ngưỡng quan sát từ BSR**, vì hồ sơ BSR K5 không cung cấp các ngưỡng xoang hàm này; bác sĩ cần xác nhận và chỉnh theo độ tương phản CBCT thực tế).
4. Nhấp **`Phân đoạn xoang và đo RBH`** để tách vùng khí xoang hàm trong hộp ROI và nhận kết quả chiều cao xương còn lại dưới đáy xoang (`RBH`, gắn nhãn `ESTIMATED`). Mặt nạ xoang được giữ lại xuyên suốt phiên để Bước 7/8/9 kiểm tra an toàn đáy xoang.
5. *(Tùy chọn nâng cao sau khi đã có trục trụ nháp)* Mở ngăn **`Mô phỏng nâng màng xoang & vùng ghép xương · NHÁP`**:
   - **`Nâng xoang theo trục implant`**: Nhập **`Chiều cao nâng (mm)`**, **`Bán kính vòm (mm)`**, **`Dày màng tại đỉnh (mm)`**, chọn **`Đường tiếp cận`** (**`Qua mào xương`** hoặc **`Cửa sổ bên`**) và bấm **`Đo lại RBH và xem vòm nâng`**.
   - **`Ghép sống hàm quanh trụ`**: Bấm **`Đặt mốc hướng ghép`**, nhập chiều cao / bề dày / góc mở và bấm **`Xem vùng ghép sống hàm`**.
   - **`QC cửa sổ mở xoang bên (Caldwell-Luc · NHÁP)`**: Bấm **`Đặt tâm cửa sổ bên`**, nhập kích thước rộng / cao / bán kính bo góc / bề dày thành xương ngoài do bác sĩ đo trực tiếp, rồi bấm **`Kiểm tra QC cửa sổ bên`** (lưu ý: công cụ chỉ kiểm hình học nháp, chưa tự đánh giá động mạch ổ răng trên sau PSAA hay vách ngăn xoang).
   - Bấm **`Xóa xem trước`** nếu muốn dọn sạch các khối mô phỏng nháp.

#### C. Công cụ bổ trợ — `Tách từng răng 3D · NHÁP`
- Mở ngăn **`Tách từng răng 3D · NHÁP`**, bấm **`Đặt mốc đích`** lên thân răng cần tách (dùng **`Bỏ mốc cuối`** nếu nhầm), rồi bấm **`Tách răng 3D (nháp)`** để khảo sát riêng hình thể chân răng kế cận (bấm **`Hủy / xóa bản nháp`** để đóng).

---

### Bước 4: Ghép IOS – CBCT – Bite (`F07`)

**Mục tiêu:** Chồng khớp cứng (`rigid transform`, không co giãn tỷ lệ, kiểm định qua `ivn.frames.assert_rigid`) giữa lưới quét bề mặt răng-nướu trong miệng (IOS) và thể tích xương/răng trên CBCT, đồng thời xử lý làm kín lưới IOS phục vụ dựng máng CAD.

1. **Cách 1 — Ghép tự động 1-chạm ở luồng nền (Khuyến nghị chạy trước):**
   - Trong hộp **`Khớp hàm IOS ↔ CBCT`**, chọn **`Lưới IOS`** cần ghép rồi nhấp **`Ghép tự động IOS–CBCT (đề xuất)`** (có nút **`Hủy ghép tự động`** nếu muốn dừng giữa chừng).
   - Hệ thống tự trích xuất mặt men răng từ phân đoạn AI, tìm tư thế khởi tạo và chạy tinh chỉnh ICP ở nền mà không làm đơ giao diện.
   - Kết quả hiển thị sai số bề mặt (`RMS`, `mm`) và tỷ lệ chồng phủ (`overlap`), gắn nhãn **`ESTIMATED` (nháp AI, không tự duyệt)**. Bác sĩ bắt buộc lướt kiểm tra đường viền múi răng IOS chồng lên rìa men răng CBCT tại **ít nhất 3 vùng** (răng trước, răng cối trái, răng cối phải) trên cả 3 lát cắt MPR.

2. **Cách 2 — Ghép theo cặp mốc giải phẫu & Kiểm định độc lập TRE (`FIT` + `HELD-OUT`):**
   - Chọn **`Cách khớp`**: **`Bộ ba BSR + ICP`**, **`Landmark + ICP`**, hoặc **`Thân răng + ICP`**, và nhập **`Số răng tham chiếu`**.
   - Đặt các cặp mốc dùng để tính phép biến đổi (`FIT`) theo **đúng cùng thứ tự đỉnh múi răng** bằng hai nút **`Đặt mốc khớp trên ios`** và **`Đặt mốc khớp trên cbct`** (dùng **`Xóa cặp khớp cuối`** nếu chấm sai).
   - Đặt các cặp mốc kiểm định độc lập không tham gia phép khớp (`HELD-OUT`) bằng **`Đặt mốc kiểm định trên ios`** và **`Đặt mốc kiểm định trên cbct`** (dùng **`Xóa cặp kiểm định cuối`** nếu cần) để đo sai số mục tiêu thực (`TRE`, `mm`).
   - Nhấp **`Chạy khớp IOS ↔ CBCT`**. Nếu sai số vượt ngưỡng an toàn, cổng kiểm định sẽ chặn không cho duyệt Bước 4.

3. **Tinh chỉnh vi sai 6 bậc tự do (`Tinh chỉnh theo trục LPS`):**
   - Điều chỉnh tịnh tiến `dx (mm)`, `dy (mm)`, `dz (mm)` và góc xoay `rx (°)`, `ry (°)`, `rz (°)`, hoặc tích **`Hiện tay kéo 3D/2D đăng ký`** để kéo trực tiếp trên khung nhìn.
   - Có thể bấm **`Tinh chỉnh 6-DOF điểm-thể-tích (P2V)`** để tối ưu khớp theo gradient cường độ CBCT, hoặc bấm **`Đặt lại tinh chỉnh`** để quay về tư thế trước đó.
   - *(Tùy chọn)* Mở ngăn **`Khớp cắn / Scanbody nháp · ESTIMATED`** để kiểm tra tương quan hàm đối diện / bite scan.

4. **Làm kín lưới IOS hở & Kiểm tra lưới đa định dạng:**
   - Lưới quét IOS thực tế từ máy quét trong miệng luôn có biên hở ở đáy hành lang. Trong hộp **`Đóng lưới IOS hở cho CAD (offset/SDF/thân máng)`**, nhấp **`Đóng lưới IOS hở (ESTIMATED)`** để kiểm tra và đóng kín lưới trước khi dựng thân máng phẫu thuật.
   - *(Tùy chọn)* Mở ngăn **`Nhập / Xuất & QC lưới (STL / PLY / OBJ · NHÁP)`** để dùng các công cụ **`Chọn tệp…`**, **`Nhập lưới`**, **`Lưu tới…`**, **`Xuất & Kiểm Roundtrip`** và **`Kiểm QC lưới đang chọn`**.

---

### Bước 5: Đo xương & Chất lượng xương định tính (`F05`, `F06`)

**Mục tiêu:** Thiết lập mốc đặt trụ khởi đầu (`L8`), khảo sát lát cắt MPR vuông góc trục trụ, đo kích thước sống hàm bằng thước đo thủ công và ký nhận hình thái xương định tính tuân thủ chuẩn F06.

1. **Đặt mốc vị trí implant ban đầu (`Vị trí implant ban đầu (L8)` — trên ca thật):**
   - Kiểm tra hoặc nhập tọa độ **`Nền implant CBCT_LPS (X / Y / Z, mm)`**, vector **`Hướng từ nền đến chóp (X / Y / Z)`**, **`Đường kính / chiều dài (mm)`** và nhấp **`Xác nhận vị trí ban đầu (L8)`** (hoặc từ Trang 2 giao diện Cơ bản bấm **`Dùng vị trí này làm mốc L8`**). Việc đặt mốc L8 mở khóa công cụ kéo/xoay trụ tương tác ở Bước 7.

2. **Đồng bộ MPR theo trục trụ & Đo xương thủ công (`MPR implant và đo xương`):**
   - Tích chọn **`Bám theo implant (gần–xa, ngoài–trong, ngang trục)`** (tương ứng nút **`Bám trục`** ở giao diện Cơ bản). Ba khung MPR lập tức căn thẳng theo mặt phẳng dọc gần–xa (`Yellow`), dọc ngoài–trong (`Green`) và cắt ngang vuông góc trục trụ (`Red`).
   - Thay đổi **`Góc xoay quanh trục`** (`-180° .. +180°`) và **`Độ sâu lát ngang từ platform`** (`mm`) để rà soát toàn bộ chu vi xương từ cổ tới chóp trụ.
   - Sử dụng 3 thước đo chuyên dụng trên lát cắt:
     - **`Đo khoảng cách thẳng giữa 2 điểm bề mặt (mm)`**: Đo bề rộng mào xương ngoài–trong và chiều cao xương khả dụng.
     - **`Đặt 4 điểm theo thứ tự hai đoạn 1→2 và 3→4`**: Đo góc nghiêng sống hàm hoặc góc lệch trục chân răng.
     - **`Đọc giá trị xám tại 1 điểm (GV)`**: Đọc giá trị xám thô chưa hiệu chuẩn tại điểm chấm.
     - Bấm **`Xóa điểm đo`** để dọn các thước đo tạm trên màn hình.

3. **Khảo sát hồ sơ xám đồng tâm tuân thủ F06:**
   - Nhấp **`Lấy mẫu GV dọc trục và quanh chóp implant`**.
   - Phần mềm trích xuất bảng **11 mức độ sâu × 3 lớp bán kính đồng tâm** quanh trụ: **`Độ sâu (mm)`**, **`Tâm r=0 (GV)`**, **`Giữa 0.6R (GV)`**, **`Vỏ 1.0R (GV)`** và thanh biểu diễn **`Tương đối (GV chưa hiệu chuẩn)`** tính nội bộ trong dải min–max của chính vùng lấy mẫu — giúp bác sĩ quan sát tương quan vỏ/lõi tương đối mà không vi phạm chuẩn F06.

4. **Ký nhận biểu mẫu `Chất lượng xương định tính`:**
   - Bác sĩ trực tiếp chọn đánh giá quan sát hình thái cho 3 mục:
     - **`Vỏ xương`**: `Dày` | `Vừa` | `Mỏng` | `Chưa đánh giá được`.
     - **`Bè xương (quan sát)`**: `Dày` | `Vừa` | `Thưa` | `Chưa đánh giá được`.
     - **`Hình thái khuyết xương`**: `Chưa thấy` | `Lõm mặt ngoài` | `Hẹp mào xương` | `Nghi khuyết cửa sổ` | `Nghi hở xương` | `Khác (ghi chú)`.
   - Điền **`Ghi chú`** lâm sàng (nếu có) và nhấp **`Ký và ghi đánh giá định tính`**.

---

### Bước 6: Thiết kế mão ảo & Khớp cắn tĩnh (`F08`)

**Mục tiêu:** Dựng mão phục hình nháp định hướng cấy ghép (*prosthetically driven implant planning*), kiểm tra đường hoàn tất, kênh vít thoát mặt nhai/gót răng và khoảng hở khớp cắn tĩnh.

> [!NOTE]
> Mọi phân tích khớp cắn trên lưới IOS / Bite scan là **tiếp xúc tĩnh tại tư thế lồng múi tối đa**, không đại diện cho vận động trượt hàm sang bên hay ra trước (khớp cắn động).

Trong hộp **`Phục hình (NHÁP nghiên cứu): margin → đáy mão → mão trên Ti-base + kênh vít`**:
1. **Chế độ tự động hoặc chọn Node thủ công:** Nếu để trống các ô chọn model/trục, chế độ Trải nghiệm sẽ tự dùng lưới IOS đã ghép ở Bước 4 và trục trụ ở Bước 7 kèm hình dạng mão/Ti-base minh họa. Khi thiết kế chi tiết, chọn rõ **`Mesh trụ mài (model)`**, **`Điểm margin (markups, theo thứ tự quanh vòng)`**, **`Trục (đường 2 điểm: gốc → hướng +)`**, **`Mão ngoài (model kín)`** và **`Ti-base (model kín)`**.
2. **Nhập thông số kỹ thuật bắt buộc (không ẩn mặc định lâm sàng):**
   - **`Khe xi măng (bắt buộc, > 0)`** (`mm`): Bắt buộc bác sĩ/kỹ thuật viên nhập giá trị dương cụ thể.
   - **`Min thickness`** (`mm`): Độ dày vách chụp tối thiểu (nhãn giao diện hiện ghi **`Min thickness (BSR quan sát 0.5; miền 0.05–2.5)`**; *đính chính theo R-08 §4.3 & `crown_tibase_bsr_observed.json`:* giá trị `0.5 [0.05–2.5]` thực tế quan sát từ mục **Titanium base margin** `+0x2a0..+0x2b0`, còn **`Minimal thickness`** `+0x3f0` ghi nhận `0.3 mm [S]` — giữ `0.5` để tương thích ngược và bắt buộc bác sĩ xác nhận).
   - Tích **`Tạo kênh vít (mặc định bật theo BSR)`** và nhập **`Đường kính kênh vít D (bắt buộc khi bật)`** (`mm`).
   - Tùy chọn bật **`Vát thoát cổ 45° Ti-base`**, chọn giới hạn chiều cao **`Ống khói`** và **`Backend CSG`** (`SDF + FlyingEdges (mặc định)`).
3. **Thực thi chuỗi 4 nút CAD phục hình nháp:**
   - **`Xem trước vòng margin (K21 bám IOS)`** → **`Vẽ đường viền (margin)`** → **`Tạo đáy mão`** → **`Tạo mão trên Ti-base`**.

---

### Bước 7: Đặt trụ đơn, Đa trụ All-on-X (Tối đa 8 Trụ), Thiết kế Máng Phẫu Thuật & Trình Tự Mũi Khoan (`F09`, `F10`, `F11`)

Bước 7 là trung tâm điều phối hình học của toàn bộ ca cấy ghép, tích hợp 4 khu vực công cụ chuyên sâu:

#### 7.1. Đặt & Tinh chỉnh trụ Implant đơn (`Chỉnh tay implant`)
1. **Kéo/xoay trực tiếp trên 3D & 3 lát cắt MPR:**
   - Giữ tích chọn **`Hiện tay kéo/xoay 3D và MPR`**. Đường viền cắt của trụ Implant được chiếu trực tiếp lên cả 3 cửa sổ MPR 2D và khung 3D.
   - Dùng tay cầm tương tác để kéo dịch chuyển hoặc xoay nghiêng trục trụ, hoặc nhập số chính xác vào các ô **`Nền implant LPS (X / Y / Z)`**, **`Chóp implant LPS (X / Y / Z)`** và **`Góc nghiêng / hướng (so với vị trí ban đầu)`** (`°`).
2. **Chọn kích thước & mã trụ hãng (`Cỡ trụ`):**
   - Điều chỉnh **`Đường kính / chiều dài`** (`mm`) hoặc chọn mã trụ thực tế tại danh sách **`Chọn hàng catalog`** (được nạp từ tệp catalog hãng tại máy; có thể kiểm tra cấu hình qua nút **`Kit và ngưỡng…`** ở thanh phiên).
   - Dùng **`Hoàn tác chỉnh sửa`** để lùi từng bước kéo trụ, hoặc bấm **`Khôi phục đề xuất AI`** *(trên ca phòng khám nhãn nút đổi thành **`Về vị trí ban đầu`**, tương ứng nút **`Về ban đầu`** ở giao diện Cơ bản)* để quay về vị trí xuất phát.
3. **Đọc phản hồi an toàn giải phẫu thời gian thực:**
   - Ngay sau mỗi thao tác dịch chuyển, nhãn kết luận cập nhật màu sắc và số đo thực:
     - **`PASS` (Xanh lá):** Đạt các ngưỡng khoảng cách an toàn đã cấu hình.
     - **`FAIL` (Đỏ):** Vi phạm khoảng cách an toàn tới ống thần kinh / đáy xoang / chân răng kề hoặc thủng vách xương — kèm dòng chỉ rõ cấu trúc vi phạm.
     - **`UNKNOWN` (Cam sẫm):** Bản xem thử nháp chưa chứng nhận đầy đủ mặt nạ/ngưỡng (`Ước lượng, chưa duyệt`).
   - Ô **`Lịch sử chỉnh tay (phiên bản)`** lưu vết từng phiên bản tọa độ để đối chiếu.
4. **Đánh giá ổn định sơ khởi trong mổ (`QC độ ổn định sơ khởi và tải lực tức thì · NHÁP`):**
   - Nhắc lại quy tắc F06 ngay trên hộp: *"CBCT không đo được lực siết và ISQ; không suy luận cơ học từ ảnh."*
   - Chỉ khi đã đo thực tế trong mổ, bác sĩ mới nhập **`Lực siết trong mổ (Ncm)`** và/hoặc **`Chỉ số RFA ISQ (1-100)`** (để trống nếu chưa đo), tích chọn **`Có cận chức năng chưa kiểm soát (nghiến răng)`** hoặc **`Cần ghép xương lớn đồng thời`** nếu có, rồi bấm **`Đánh giá QC ổn định sơ khởi và tải lực`**.

#### 7.2. Đặt Đa trụ & Phục hình Toàn hàm All-on-X Tối đa 8 Trụ (`Đa-Implant & All-on-X`)
- Mở ngăn gập **`Đa-Implant & All-on-X`** ở cuối hộp `Chỉnh tay implant` (từ giao diện Cơ bản Trang 2, bấm **`Tọa độ`** để mở Bước 7 rồi cuộn xuống ngăn gập này).
- Hỗ trợ lập kế hoạch đồng thời **tối đa 8 trụ (`MAX_MULTI_SITES = 8`)** trên cùng cung hàm. Danh sách trụ nháp được bảo toàn trong bộ nhớ (`session.multi_implant_drafts`) khi bác sĩ chuyển sang Bước 6/8 rồi quay lại Bước 7 trong cùng ca (tự xóa khi đổi ca để chống rò dữ liệu chéo), **nhưng hiện chưa được lưu vào tệp phiên `.ivnsess.json` (`SESSION_VERSION = 1`)**.
1. **Chọn bộ kit & chế độ phục hình đa trụ:**
   - Chọn nguồn kit (**`Catalog tại máy`**; riêng chế độ Demo trên ca mẫu có thêm `sim-kit · MÔ PHỎNG V2-21`), chọn dòng trụ và ống sleeve tương ứng.
   - Chọn **`Chế độ phục hình đa trụ`**:
     - **`Cầu cố định`**: Đánh giá song song đa trụ, khoảng cách nhú lợi / cổ trụ (Papilla & Platform QC) và cầu nối cố định.
     - **`All-on-X Bar + MUA`**: Mở thêm hai ô **`Cantilever T (mm)`** (nhịp vói trái) và **`Cantilever P (mm)`** (nhịp vói phải); tự động kích hoạt bộ kiểm tra độ khít thụ động (**Passive-Fit & bù góc Multi-Unit Abutment**), hướng lắp & lỗ vít (**MUA Draw-path**) và khung sườn thanh bar (**Bar Framework QC** khi `≥ 3` trụ).
     - **`Overdenture Locator`**: Đánh giá độ phân kỳ trục và phân bố hình học cho hàm phủ trên `2–4` trụ Locator.
2. **Thêm, kéo chỉnh từng trụ & chạy đánh giá đồng bộ:**
   - Chọn mã răng `R..` thuộc cung hàm đang mở và bấm **`Thêm từ trụ chính`** để nhân bản tư thế khởi đầu sang vị trí mới.
   - Nhấp chọn một hàng trụ trong danh sách (giữ tích **`Dùng tay kéo cho trụ đang chọn`**) để kéo/xoay riêng trụ đó trực tiếp trên khung 3D và 3 lát cắt MPR, hoặc bấm **`Xóa trụ đang chọn`**.
   - Chọn **`Hướng lắp chung`** (**`Hướng lắp tự động (trục trung bình · ESTIMATED)`** hoặc **`3 mốc hướng lắp thủ công (Markups)`**), kiểm tra ngăn **`Giới hạn đánh giá (mm, °) · gợi ý ESTIMATED`** (khe trụ tối thiểu, góc phân kỳ tối đa, lệch trục tối đa, khe sleeve, khe ống thần kinh/xoang, thành xương tối thiểu), rồi nhấp **`Đánh giá các trụ`**.
3. **Xem trước cầu ảo (`Cầu ảo và kiểm va chạm`):**
   - Mở ngăn **`Cầu ảo và kiểm va chạm`**, khai báo các mốc tâm đơn vị / nướu / hàm đối / răng kề (nếu có), tích **`Xác nhận mốc và cỡ mão ảo cho bản nháp`** và bấm **`Xem trước cầu phục hình (ESTIMATED)`** (bấm **`Hủy / xóa kết quả`** để dọn bản xem thử).
   - **Giới hạn hiện tại của giao diện xuất máng đa trụ:** Trình dựng máng Bước 7 (`guide_export_panel.py`) hiện dựng và xuất máng **một ống dẫn (single-sleeve)** từ trụ chính đang chọn (`pose_provider`); mô-đun **`Đa-Implant & All-on-X`** phục vụ đánh giá QC song song/MUA/Bar/Locator và xem trước cầu ảo (`ESTIMATED`), chưa xuất máng nhiều ống dẫn trực tiếp từ UI (và cổng `CS-2` kiểm tra kế hoạch đơn trụ đã duyệt).

#### 7.3. Thiết kế Cửa sổ kiểm tra độ khít máng (`Cửa sổ kiểm tra máng · NHÁP`)
Cửa sổ kiểm tra (*inspection window*) giúp phẫu thuật viên quan sát trực tiếp bằng mắt thường xem máng phẫu thuật đã ấn sát hoàn toàn lên rìa cắn/múi răng thật chưa trước khi khoan:
1. Trong hộp **`Cửa sổ kiểm tra máng · NHÁP`**, chọn FDI **`Implant`** và **`Răng đối chứng`**.
2. Cách tạo thủ công: Bấm **`Chấm hai mốc trên răng đối chứng`** để định hướng trục rộng cửa sổ, chỉnh kích thước **`Rộng X`**, **`Cao Y`**, **`Sâu Z`** (`mm`), **`Vùng đỡ mỗi bên`**, **`Cách mép sleeve ≥`**, **`Thành tối thiểu`** rồi bấm **`Thêm cửa sổ`** (dùng **`Áp kích thước`** khi sửa cửa sổ đang chọn, hoặc **`Xóa cửa sổ`**).
3. Cách tạo tự động dọc cung: Đặt bước răng tại ô **`Tự sinh mỗi (răng)`** (mặc định mỗi 3 răng theo công thức quan sát BSR) và bấm **`Tự sinh theo FDI`**.
4. Nhấp **`Xem trước 3D`** để cắt thử cửa sổ trên thân máng nháp và kiểm tra độ dày thành máng còn lại; bấm **`Xuất và đo STL`** khi cần xuất kiểm tra hình học riêng.

#### 7.4. Thiết kế Máng phẫu thuật, Vùng lẹm Undercut & Trình tự Mũi khoan (`Máng hướng dẫn`)
1. **Đường viền máng (Tự động hoặc Vẽ tay):**
   - *Tự động (mặc định):* Để trống ô **`Đường viền máng`** và **`Model IOS đã đăng ký`** — phần mềm tự động lấy vị trí trụ Bước 7 + lưới IOS đã khớp ở Bước 4 + thông số hốc sleeve/vùng cắt IOS từ preset `ivn_default` (`ESTIMATED`).
   - *Tùy biến đường viền:* Bấm **`Chấm đường viền trên IOS`** để vẽ đường cong khép kín trực tiếp trên mẫu hàm, hoặc mở ngăn **`Nâng cao · Đường nướu và bề mặt`** → **`Chấm mốc nướu trên IOS`** (ít nhất 2 cặp mốc má–lưỡi) → **`Gợi ý đường nướu`**, kèm tùy chọn **`Giảm mặt · giữ 97,5 %`** và **`Làm khít · tầm kéo = khe + 0,005 mm`**.
2. **Kiểm tra hướng lắp máng, bản đồ màu vùng lẹm & khe hở ống sleeve:**
   - Mở ngăn **`Hướng lắp máng & vùng lẹm (Undercut · NHÁP)`**.
   - Chọn **`Hướng từ miệng vào mô`** (**`Tự động theo trục implant`**, **`Theo đường tham chiếu`**, hoặc **`Tùy chỉnh vector LPS`** `dx, dy, dz`).
   - Nhấp **`Kiểm hướng lắp & vùng lẹm`** và bật **`Hiển thị bản đồ màu góc lẹm 3D (NHÁP)`** để xem tỷ lệ diện tích lẹm cần block-out, góc lẹm cực đại (`°`) và độ sâu vùng lẹm (`mm`) trực tiếp trên lưới 3D.
   - Nhấp **`Kiểm tra sleeve offset & khe hở ống dẫn`** để chắc chắn đáy ống dẫn hướng không cấn vào mô nướu/múi răng đã ghép.
3. **Xem Bảng trình tự mũi khoan & Cữ khoan 3D (`Trình tự mũi khoan & Cữ 3D · NHÁP` / `Ctrl+D`):**
   - Nhấp nút **`Bảng khoan`** trên thanh công cụ trên cùng (hoặc nhấn `Ctrl+D`, hoặc mở ngăn **`Trình tự mũi khoan & Cữ 3D · NHÁP`**).
   - **Trên ca phòng khám hoặc chế độ Kiểm định chặt:** Ngăn **`Trình tự mũi khoan & Cữ 3D · NHÁP`** hiện **khóa cứng và không nạp bộ mô phỏng `sim-K`** (báo `"Cần ca mẫu và kit mô phỏng V2-03."`); ngăn này chưa hiển thị bảng mũi khoan của catalog hãng thật. Riêng **cổng xuất PDF `CS-2`** (`main_shell.py` / `studio_chrome.py` / `real_plan.py`) sẽ kiểm tra **bộ kit khoan hãng thật đã đối chiếu catalog** (`READY_FOR_L6`) và khóa xuất với mã `MISSING_KIT` nếu thiếu.
   - **Trên ca mẫu ở chế độ Trải nghiệm:** Có thể chọn `Mô phỏng V2-03 (sim-K)` để xem bảng thông số từng bước khoan (vai trò mũi, đường kính, chiều dài mũi, tổng tầm với, chiều cao cổ chặn) và **nhấp vào từng dòng bước khoan** để hiển thị mô hình 3D cữ chặn (`C-collar`) màu cam (`RGB 1.0, 0.65, 0.1`) trực tiếp trên cảnh 3D.
4. **Xem trước và Xuất gói STL Máng phẫu thuật:**
   - Nhấp **`Xem trước nhanh (nháp)`** để dựng nhanh lưới máng xem thử (`PREVIEW`, không dùng để in 3D) kèm kết quả **QC độ khít lỗ gắn sleeve**.
   - Nhấp **`Xuất máng (RESEARCH ONLY)`** để chạy dựng CAD độ phân giải xuất file (`guide_body.py` kiểm tự cắt iso-surface `self_intersections`; khi có cửa sổ kiểm tra, `guide_pipeline.py` kiểm lưới kín đa tạp `is_closed_manifold` và genus sau khi làm tròn float32), chạy **QC hướng đặt in 3D & chân đỡ (`guide_print_support_qc`)** và ghi cặp tệp `guide.stl` + `metadata.json` ra thư mục đích.

---

### Bước 8: So sánh phương án (I017), Chốt kế hoạch (`F12`, `F13`) & Đặc Tả QC 7 Phân Hệ (Độc Lập)

#### 8.1. Bảng so sánh phương án Pareto & Kho tri thức chuyên gia (EKB)
Tại Bước 8, phần mềm nhúng bảng ra quyết định theo đặc tả `I017`:
- **Tập phương án không bị trội (Pareto Front — Không trọng số ẩn):** Hệ thống loại bỏ mọi ứng viên vi phạm ràng buộc cứng (va chạm ống thần kinh, thủng xoang không ghép, đường kính ngoài catalog...) và trình bày các phương án khả thi kèm số đo minh bạch: khoảng cách ống thần kinh / đáy xoang / chân răng kề (trước và sau ngân sách sai số), bề dày vách xương ngoài–trong, góc lệch trục phục hình, mức độ can thiệp phẫu thuật, thể tích ghép dự kiến và chi phí ước tính (`VND`, hoặc `không tính được` nếu chưa nạp bảng giá phòng khám).
- Biểu ngữ minh bạch luôn hiển thị rõ: *"Thứ tự trình bày tạm thời không dùng trọng số; không có phương án tốt nhất tuyệt đối."*
- **Thao tác của bác sĩ:**
  - Bấm **`Xem 3D`** trên từng dòng phương án để quan sát trực quan vị trí trụ trên CBCT/IOS.
  - Bấm **`Chọn`** để chọn phương án cơ sở (nút đổi thành **`Đang chọn`**); dùng **`Khôi phục phương án gốc (Reset Edits)`** nếu muốn hủy các chỉnh sửa tay.
  - Trong trường hợp đặc biệt bác sĩ muốn chọn một phương án nằm trong nhóm bị cảnh báo bằng nút **`Chọn vượt rào (Override)`**, hoặc khi vị trí trụ bác sĩ tinh chỉnh ở Bước 7 khác với đề xuất ban đầu của AI, hệ thống yêu cầu chọn **mã lý do chuyên môn** (ví dụ: *Thiếu/thừa thể tích xương*, *Khoảng an toàn ống thần kinh / xoang / chân răng*, *Trục / vị trí phục hình*, *Mô mềm / lợi sừng hóa / thẩm mỹ*, *Tồn kho / sẵn có hãng trụ tại phòng khám*, *Kinh nghiệm / đánh giá lâm sàng của bác sĩ*...).
  - Bấm **`Duyệt (Approve)`** để chốt kế hoạch chính thức (`approved_plan`), hoặc **`Bác bỏ tất cả (Reject All)`** nếu không có phương án nào đạt yêu cầu lâm sàng.
  - *Lưu ý về Kho tri thức chuyên gia (EKB):* Biên bản ghi nhận độ dời tâm (`mm`), góc xoay trục (`°`) và lý do hiệu chỉnh của bác sĩ được lưu trữ có cấu trúc để phục vụ kiểm toán chuyên môn; **phiên bản V1 chỉ lưu biên bản, chưa tự động huấn luyện lại mô hình AI từ dữ liệu này**.

#### 8.2. Bảng kiểm tra QC 7 Phân Hệ (`case_qc_dashboard.py` — mô-đun độc lập, chưa gắn lên TopBar)
> [!NOTE]
> Mô-đun **`StudioCaseQcDashboard`** (`slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py`, lược đồ `dibix.case_qc_dashboard.v1`) đã hoàn thiện logic chỉ đọc và kiểm thử tự động cho **7 miền kiểm soát chất lượng lâm sàng** (`DIBIX Studio — Bảng kiểm tra QC 7 phân hệ`), **nhưng hiện chưa được gắn nút mở trực tiếp lên thanh `StudioTopBar` hay tab `Kiểm định / Audit`**. Khi tích hợp hoàn tất, bảng này sẽ tổng hợp 7 phân hệ sau:

| STT | Tên phân hệ trên Bảng QC | Bước điều hướng nhanh | Nội dung kiểm soát chính |
| :---: | :--- | :---: | :--- |
| 1 | **Hình ảnh DICOM – CBCT & Chuẩn F06** | **`Bước 1`** | Tính hợp lệ hình học lát cắt DICOM, cảnh báo chạm biên trường chụp (FOV) và gắn nhãn chuẩn `GV` chưa hiệu chuẩn theo F06. |
| 2 | **Giải phẫu Ống thần kinh & Xoang hàm** | **`Bước 3`** | Trạng thái xác nhận mặt nạ AI, khoảng cách an toàn tới ống thần kinh / quai trước lỗ cằm, đáy xoang & chiều cao xương RBH. |
| 3 | **Đăng ký CBCT–IOS & Cung hàm FDI** | **`Bước 4`** | Trạng thái khớp cứng IOS–CBCT, sai số TRE/RMS và tính nhất quán giữa cung hàm với mã răng FDI đã xác nhận. |
| 4 | **Đặt Implant, Xương bao quanh & Động học khoan** | **`Bước 7`** | Vách xương bao quanh trụ, độ song song & khoảng cách cổ đa trụ, động học tầm với mũi khoan và khe hở ống dẫn. |
| 5 | **Máng phẫu thuật, Vít cố định & Cửa sổ kiểm tra** | **`Bước 7`** | Độ ổn định tựa máng, cân bằng vùng lẹm hướng lắp, độ dày thành quanh cửa sổ kiểm tra và tính kín của lưới STL in 3D. |
| 6 | **Phục hình Mão – Cầu, Kênh vít & Bệ Ti-base** | **`Bước 6`** | Đường hoàn tất & góc thoát cổ phục hình, tiếp xúc bên/khớp cắn tĩnh, tiết diện cầu nối và độ dày chụp trên bệ Ti-base. |
| 7 | **Quản trị Xuất hồ sơ, X-Nav & Khóa duyệt CS-2** | **`Bước 9`** | Tiến độ bác sĩ duyệt chuỗi Bước 1–9, đối chiếu bộ kit khoan hãng thật (`MISSING_KIT` / chặn `sim-K`) và khóa bảo vệ `CS-2`. |

- Mỗi phân hệ hiển thị 1 trong 4 mức trạng thái rõ ràng: **`ĐẠT NHÁP`** (`PASS`), **`CHƯA ĐỦ DỮ LIỆU`** (`UNKNOWN`), **`KHÔNG ĐẠT`** (`FAIL`), hoặc **`ĐANG KHÓA`** (`BLOCKED`).
- Bảng QC hoạt động **100% ở chế độ chỉ đọc** (bấm **`Làm mới QC`** để cập nhật, bấm **`Bước X`** để nhảy thẳng tới bước cần xử lý mà không làm thay đổi trạng thái duyệt).

---

### Bước 9: Lưu/Mở Phiên `.ivnsess.json` (Schema v1), Xuất Báo Cáo Tiếng Việt (`F14`) & Chế Độ Tư Vấn Bệnh Nhân

#### 9.1. Lưu và Mở lại phiên làm việc (`.ivnsess.json` v1)
Trong ngăn **`Phiên ca: Lưu / Mở / Hoàn tác`** (hoặc thanh công cụ nhanh / phím tắt):
- **Lưu phiên (`Lưu phiên` / `Ctrl+S`):** Lưu trạng thái làm việc ra tệp có đuôi **`.ivnsess.json`** (hiện tại `session_state.py` dùng **schema `SESSION_VERSION = 1`**).
  - Dữ liệu được bảo toàn trong hệ `CBCT_LPS (mm)`: tư thế trụ đơn (`implant_pose`), điểm & bán kính ống thần kinh (`canal_points_lps`, `canal_radius_mm`), ma trận ghép IOS–CBCT 4×4, chỉ số lưới IOS và 4 nhóm mốc đăng ký (`registration_matrix_lps`, `registration_mesh_index`, `registration_landmarks_lps`), danh sách cửa sổ kiểm tra máng (`guide_windows`), bước hiện tại, mã FDI đã xác nhận (`site_fdi`, `real_fdi_confirmed_by`) và toàn bộ nhật ký `ReviewGraph` kèm chữ ký kiểm toàn vẹn `bundle_manifest_sha256` & `content_sha256`. *(Lưu ý: `multi_implant_drafts`, mốc xoang hàm, tùy chọn máng và chế độ `demo`/`audit` hiện **không** nằm trong lược đồ `SESSION_VERSION = 1`.)*
  - **Quy tắc bảo mật PHI cho phiên ca:** Tệp `.ivnsess.json` được thiết kế tránh lưu đường dẫn tuyệt đối của ổ đĩa máy trạm và thông tin định danh bệnh nhân, kèm sàng lọc **PHI/đường dẫn theo mẫu (best-effort)** trên các trường mã định danh và metadata (`validate_clean_identifier`, `_has_extra_phi_f06`, `_PATH_IN_TEXT` trong `session_state.py`). Cơ chế sàng lọc tự động này **không bảo đảm khử định danh đầy đủ** và không thay thế trách nhiệm của bác sĩ: vẫn bắt buộc lưu giữ tệp phiên cục bộ và rà soát thủ công trước khi lưu trữ hoặc chia sẻ. Với ca mẫu (`real_lower`, `real_upper`), `bundle_reference` lưu **đường dẫn tương đối** so với thư mục chứa tệp phiên (bắt buộc lưu tệp phiên trong thư mục bundle hoặc thư mục cha của bundle; chưa có khóa tham chiếu `sample:<mã_ca>` lưu tùy ý ra ngoài). Với ca phòng khám (`LOCAL_CLINIC_CBCT`), phần mềm ẩn nút xuất phiên di động **`Lưu phiên`** và hiển thị nút riêng **`Lưu phiên tại máy`** (`session_adapter.py`), chỉ lưu mã tham chiếu cục bộ (`clinic_lower_*` / `clinic_upper_*`) cần đúng kho ca tại máy để mở lại.
- **Mở phiên (`Mở phiên` trong ngăn `Phiên ca: Lưu / Mở / Hoàn tác`):** Xác thực chữ ký `content_sha256` và `bundle_manifest_sha256` trước khi dựng lại cảnh 3D/MPR.
  - **Chống giả mạo phê duyệt khi mở lại phiên:** Tệp phiên không lưu cứng một trường "tư thế đã duyệt" tách rời; khi mở lại, phần mềm chỉ suy dẫn lại phương án đã duyệt nếu và chỉ nếu cả `implant_candidates` và `approved_plan` đều mang trạng thái `approved` với nhãn tác nhân không giống AI/agent trong lịch sử hợp lệ *(bộ lọc nhãn này không thay thế xác thực danh tính người ngồi máy)*, không có chỉnh sửa nào phát sinh sau thời điểm duyệt, và **luôn buộc chạy lại bộ kiểm tra an toàn hình học trực tiếp** trước khi cho phép xuất hồ sơ.

#### 9.2. Xuất Báo cáo PDF Tiếng Việt & Gói Dữ liệu Nghiên cứu
Tại Bước 9 (hoặc nút **`Xuất PDF`** / `Ctrl+P` trên thanh công cụ trên cùng):
1. **Xuất PDF Nháp trong chế độ Trải nghiệm (`Xuất PDF nháp` trên TopBar / `Xuất PDF Nháp (Trải nghiệm)` tại Bước 9):**
   - Chỉ mở trên **ca mẫu ẩn danh** (`real_lower`, `real_upper`) khi đang ở chế độ `Trải nghiệm / Demo nội bộ` và đã đặt vị trí trụ ở Bước 7.
   - Bản PDF xuất ra luôn đóng dấu nổi bật: **`BẢN NHÁP TRẢI NGHIỆM — CHƯA DUYỆT — GIÁ: CHƯA ĐỊNH (UNKNOWN)`** để không thể nhầm lẫn với hồ sơ lâm sàng.
2. **Xuất Báo cáo PDF Phẫu thuật qua Cổng kiểm định `CS-2` (`Xuất báo cáo PDF (qua cổng duyệt)` / `Xuất PDF`):**
   - Áp dụng bắt buộc cho **mọi ca phòng khám** (dù đang xem ở chế độ nào) và mọi phiên trong chế độ **`Kiểm định chặt (Clinical Audit)`**.
   - Cổng `CS-2` chỉ mở khóa khi thỏa mãn **đồng thời tất cả** các điều kiện sau:
     1. Chuỗi tác nhân (`actor`) không rỗng, hợp lệ và không giống danh tính AI/agent (sàng lọc qua `is_ai_actor` trong `real_plan.py` / `workflow_gate.py` — lưu ý đây chỉ là bộ lọc nhãn tác nhân, **không xác thực danh tính người dùng thực tế đang thao tác tại máy trạm** và bước `_require_export` không tra cứu `config/reviewers.json`; riêng một số bước như xác nhận FDI, ngưỡng mở khóa và quyết định Bước 8 có đối chiếu thêm allowlist `config/reviewers.json`, mặc định giao diện gắn `BAC-SI-TAI-MAY`).
     2. Hồ sơ không bị khóa QC đầu vào và **đã được duyệt đủ chuỗi Bước 1 → Bước 9** (`Duyệt 9/9`).
     3. Vị trí trụ hiện tại khớp chính xác với phương án đã chốt duyệt ở Bước 8 và không có bất kỳ vi phạm an toàn giải phẫu nào.
     4. Đã gắn **bộ kit khoan hãng thật hợp lệ** khớp mã trụ và catalog tại máy (`READY_FOR_L6`; cấm dùng bộ kit mô phỏng `sim-K`, thiếu kit sẽ chặn với mã `MISSING_KIT`).
   - **Phân biệt các lớp kiểm tra khi xuất PDF (không phải toàn bộ văn bản đều đi qua `ivn.report_guard`):**
     - *Đường tài liệu/dev (`generate_report_pdf` / `_guard_narrative` trong `ivn/report_pdf.py:672`):* Riêng phần **văn bản tường thuật (`narrative_text`)** mới đi qua `ivn.report_guard.guard` (đối chiếu số với case JSON, kèm kiểm tra chống tuyên bố `HU`/`D1–D4`, khẳng định duyệt giả và quét mẫu PHI).
     - *Đường sản xuất ca thật trong Slicer (`real_plan.py:547–590` → `render_sections_pdf` trong `ivn/report_pdf.py:3559`):* Các mục báo cáo (`sections`) được dựng từ dữ liệu phiên đã duyệt và gửi thẳng tới `render_sections_pdf` — **không** đi qua `ivn.report_guard` cho từng chuỗi văn bản. Thay vào đó, `render_sections_pdf` chuẩn hóa cấu trúc `sections` và chạy sàng lọc **PHI theo mẫu** (`_reject_phi_in_sections`) cùng kiểm tra **F06 / kiểu số trên biểu đồ** (`_reject_f06_in_charts`) trước khi ghi tệp.
     - *Đường PDF nháp ca mẫu (`export_draft_report` → `_render_draft_pdf` trong `shell_logic.py:266`):* Cũng **không** đi qua `ivn.report_guard`; áp dụng `_reject_phi_in_sections` và `reject_quantitative_density` (F06) trước khi dựng bằng `QPrinter` hoặc `render_sections_pdf`.
     - *Giới hạn PHI:* Mọi phép quét PHI trong PDF chỉ là **sàng lọc theo mẫu (best-effort)** — không bảo đảm loại bỏ hoàn toàn PHI và không thay thế việc bác sĩ rà soát nội dung trước khi lưu trữ hoặc chia sẻ.
     - Hiện tại `main_shell.py` lưu mặc định tệp PDF và XNav vào **`Path.home() / "ImplantVN_demo_reports"`** *(biến môi trường `DIBIX_REPORTS_DIR` đã được tầng khởi chạy Path A `app_paths.py` / `dibix_launcher.c` thiết lập sẵn tới `<DIBIX_DATA_ROOT>\reports\`, nhưng `main_shell.py` chưa nối đọc biến này)*.
3. **Xuất gói tọa độ nghiên cứu XNav (`Xuất XNav (NGHIÊN CỨU)`):**
   - Đi qua cùng cổng kiểm định nghiêm ngặt như báo cáo PDF ở Bước 9, sinh gói tệp đóng dấu cứng **`RESEARCH ONLY`** chỉ dùng cho mục đích nghiên cứu đối chiếu kỹ thuật nội bộ — **tuyệt đối không dùng để dẫn đường phẫu thuật trên bệnh nhân**.

#### 9.3. Chế độ Tư vấn Bệnh nhân Chỉ Đọc (`Chế độ Tư vấn Bệnh nhân`)
Khi bác sĩ muốn xoay màn hình 3D tại ghế nha để giải thích kế hoạch điều trị và phương án ghép xương/nâng xoang cho bệnh nhân một cách trực quan, an toàn và không lộ các bảng thông số kỹ thuật nháp:
1. Hoàn tất duyệt kế hoạch điều trị đến hết Bước 8 (`approved_plan` đạt trạng thái **`Đã duyệt`** cùng toàn bộ các bước phụ thuộc phía trước). *(Nếu chưa duyệt xong Bước 8, khi chọn sang chế độ Tư vấn, phần mềm sẽ chặn fail-closed và tự trả hộp chọn về `Chế độ Bác sĩ`).*
2. Mở tab **`Kiểm định / Audit`**, tại dòng **`Chế độ xem:`**, chuyển từ **`Chế độ Bác sĩ`** sang **`Chế độ Tư vấn Bệnh nhân`**.
3. **Hành vi bảo vệ tự động trong Chế độ Tư vấn Bệnh nhân:**
   - Khóa hoàn toàn mọi nút kéo/sửa trụ, chọn ca, lưu/mở phiên, duyệt bước và khóa toàn bộ nút xuất PDF/STL/XNav (`PDF: Khóa`).
   - Tự động **ẩn mọi lớp giải phẫu hoặc mô phỏng chưa được bác sĩ duyệt** — trên màn hình 3D chỉ hiển thị những cấu trúc đã qua xác nhận chuyên môn.
   - Bác sĩ có thể sử dụng hộp chọn **`Mô phỏng ghép xương:`** (**`Trước ghép (Before)`** ↔ **`Sau ghép (After)`**) trong ngăn lớp hiển thị để giải thích trực quan cho bệnh nhân (luôn đi kèm dòng lưu ý rõ ràng: *"Mô phỏng hình học dự kiến để giải thích phương án — không dự đoán lành thương hay lượng vật liệu thực"*).
4. Khi tư vấn xong, chuyển ô **`Chế độ xem:`** trở lại **`Chế độ Bác sĩ`** để tiếp tục làm việc hoặc xuất báo cáo ở Bước 9.
