# Hướng Dẫn Triển Khai & Vận Hành CNTT Phòng Khám — DIBIX Studio Trên Windows 10/11 (NVIDIA RTX 3060 / 4070)

**Sản phẩm triển khai:** `DIBIX Studio — Implant` (`DITHABI` · Lõi kỹ thuật: `ImplantVN`)  
**Đối tượng sử dụng tài liệu:** Quản trị viên CNTT phòng khám, Kỹ thuật viên triển khai máy trạm & Bác sĩ phụ trách dữ liệu chuyên môn  
**Nền tảng mục tiêu:** Windows 10 / Windows 11 (64-bit, NTFS) + GPU rời NVIDIA GeForce RTX 3060 / RTX 4070 · **Runtime cố định:** **3D Slicer `5.8.1`** (Python `3.9.*`, `numpy==1.26.4`, `pydicom==2.4.4`)

---

## 1. Tuyên Bố Pháp Lý, Giới Hạn Kỹ Thuật & Chính Sách Bảo Mật Dữ Liệu (Bắt Buộc)

> [!CAUTION]
> **PHẠM VI TRIỂN KHAI NGUYÊN MẪU NGHIÊN CỨU & ĐÀO TẠO (`RESEARCH / EDUCATIONAL USE ONLY · ESTIMATED`)**
> 1. **Tình trạng pháp lý:** `DIBIX Studio — Implant` là **nguyên mẫu nghiên cứu nội bộ** (luôn gắn huy hiệu **`DITHABI · Nguyên mẫu nghiên cứu (ESTIMATED)`** và biểu ngữ **`NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT`**), **chưa đăng ký lưu hành trang thiết bị y tế**, **không bao giờ tự động duyệt kế hoạch điều trị**, và **bác sĩ lâm sàng chịu hoàn toàn trách nhiệm xác nhận chuyên môn**.
> 2. **Giới hạn vật lý hình ảnh F06:** Máy chụp CBCT nha khoa **chỉ đo giá trị xám chưa hiệu chuẩn (`GV`)**, tuyệt đối không quy đổi sang mật độ xương định lượng (`HU` hay phân loại `Misch D1–D4`), và **không đo được lực siết đặt trụ (`Ncm`) hay chỉ số ổn định `ISQ`** từ ảnh X-quang.
> 3. **Minh bạch kiểm chứng độc lập:** Không tuyên bố vượt trội hay tương đương lâm sàng với **Blue Sky Plan**. Hai mốc kiểm chứng thực địa gồm **DoD #11** (benchmark đối đầu trực tiếp với Blue Sky Plan trên cùng bộ dữ liệu) và **DoD #12** (in 3D vật lý kiểm tra độ khít máng và dung sai lỗ gắn sleeve trên mẫu hàm thực) hiện **đang chờ xác nhận thực tế**.

### 1.1. Chính sách bảo mật dữ liệu bệnh nhân (Zero-PHI) & Chữ ký số bản cài đặt
- **100% xử lý cục bộ (Offline-First):** Dữ liệu DICOM CBCT, tệp quét IOS (`.stl`, `.ply`; backend `clinic_case_import.py` chấp nhận thêm `.obj` nhưng hộp thoại Bước 1 hiện lọc `*.stl *.ply`) và kế hoạch của bệnh nhân chỉ lưu tại ổ đĩa cục bộ được phân quyền ACL trên máy trạm phòng khám. Không có bất kỳ kết nối API đám mây hay tải ngầm trọng số AI nào khi vận hành.
- **Quy định phân phối bộ cài (R-PKG2-12):**
  - Bản cài đặt nội bộ chưa ký số Authenticode (đi kèm tệp đối chiếu mã băm `.sha256`) **chỉ được phép cài đặt trên máy trạm thử nghiệm nội bộ** của nhóm nghiên cứu và bác sĩ đồng kiểm thử.
  - Mọi bản triển khai ra máy trạm phòng khám bên ngoài **bắt buộc phải được ký số Authenticode** trên cả `DIBIXStudio.exe` lẫn tệp bộ cài `Setup.exe` (xác minh đạt `signtool verify /pa`) và giữ nguyên màn hình cam kết *"Nguyên mẫu nghiên cứu — chưa đăng ký thiết bị y tế"*.

---

## 2. Yêu Cầu Phần Cứng & Hệ Điều Hành Máy Trạm

Trình kiểm tra gói triển khai `scripts\dibix_windows_package_check.py` tự động phân loại máy trạm thành 3 hạng phần cứng:

| Hạng máy trạm (`tier`) | Cấu hình Hệ điều hành, CPU, RAM & Ổ đĩa | Cấu hình GPU & Khả năng vận hành |
| :--- | :--- | :--- |
| **`GPU_ACCELERATED`** *(Khuyến nghị chuẩn phòng khám)* | Windows 10 x64 (21H2+) hoặc Windows 11 x64; CPU ≥ 6 nhân; **RAM ≥ 16 GB** (khuyến nghị **32 GB** cho CBCT trường chụp rộng); SSD NVMe trống **≥ 25 GB** (ngưỡng cứng tối thiểu `10.0 GiB`). | GPU rời **NVIDIA GeForce RTX 3060 (`12 GB VRAM`, `sm_86`)** hoặc **RTX 4070 (`12 GB VRAM`, `sm_89`)** (tối thiểu `≥ 6.0 GiB VRAM`), cài NVIDIA Studio/Game Ready Driver mới hỗ trợ CUDA `12.1` / `12.4` (`nvidia-smi` hoạt động). Chạy mượt cả phân đoạn AI cục bộ lẫn dựng máng CAD 3D. |
| **`CPU_CHAIRSIDE`** *(Máy tư vấn / lập kế hoạch không GPU rời)* | Windows 10/11 x64; **RAM khả dụng ≥ 15.0 GiB** (thanh RAM 16 GB); SSD trống **≥ 10.0 GiB** *(riêng `clinic_preflight.py` dùng ngưỡng tối thiểu `5.0 GiB`)*. | Không có GPU CUDA (hoặc VRAM `< 6.0 GiB`). Vận hành bình thường giao diện 3D/MPR, ghép IOS–CBCT, đặt trụ và dựng máng; riêng bước phân đoạn AI trên CPU sẽ chậm nên khuyến nghị nạp sẵn thư mục phân đoạn IVN (`seg.npz` + `seg_meta.json`) chạy từ máy RTX nội bộ. |
| **`UNDER_SPEC`** *(Không đạt chuẩn)* | RAM khả dụng `< 15.0 GiB` hoặc ổ đĩa trống `< 10.0 GiB`. | Từ chối nghiệm thu triển khai do thể tích CBCT thực tế (`~10⁸ voxel`) có nguy cơ tràn bộ nhớ. |

> [!IMPORTANT]
> **Yêu cầu đường dẫn ổ đĩa thật (Không Symlink / Không OneDrive):** Thư mục cài đặt ứng dụng, thư mục dữ liệu ca và thư mục môi trường AI (`IVN_SEG_HOME`) **bắt buộc là thư mục vật lý thông thường trên phân vùng NTFS cục bộ**. Hệ thống chủ động từ chối (fail-closed) mọi đường dẫn có chứa `Symlink`, `Junction` hoặc `Reparse Point` (bao gồm thư mục đồng bộ ảo của OneDrive / Google Drive) để ngăn tấn công tráo đường dẫn và bảo vệ dữ liệu bệnh nhân.

---

## 3. Cài Đặt Ứng Dụng Độc Lập (Kiến Trúc Path A) & Bảo Mật ACL Cho Tài Khoản Tiếng Việt Có Dấu

### 3.1. Kiến trúc bộ cài độc lập Path A (`Inno Setup 6`)
Bộ cài **`DIBIX-Studio-Setup-<version>-win64.exe`** đóng gói khép kín toàn bộ thành phần vận hành mà không yêu cầu máy phòng khám phải cài đặt sẵn 3D Slicer hay Python rời cho giao diện chính:
- `DIBIXStudio.exe`: Trình khởi chạy giao diện Win32 Unicode gốc (`SUBSYSTEM:WINDOWS`, khóa `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)`, danh sách handle tường minh qua `STARTUPINFOEXW`, cờ `CREATE_NO_WINDOW` không bao giờ nháy cửa sổ đen console). Chỉ chấp nhận tham số cố định **`--mode demo|clinic`** (mặc định `clinic`) và **`--headless-smoke`**.
- `slicer-runtime\`: Bản **3D Slicer `5.8.1`** (Python `3.9.*`) chạy độc lập (portable), đã tích hợp sẵn gói **`matplotlib<3.10`** cài đặt offline (`--no-index --no-deps -c constraints.txt`) với ràng buộc giữ nguyên tuyệt đối `numpy==1.26.4` và `pydicom==2.4.4`.
- `ivn\`, `slicer\ImplantVN\`, `scripts\`, `config\`, `licenses\`, `THIRD_PARTY.md`, `BUILD_MANIFEST.json`. *(Quy trình đóng gói tự động lọc bỏ 100% các tệp `*.local.json`, `config\catalogs\pdfs\`, `config\catalogs\local\`, `config\catalogs\staging\`, `pdfs\`, `cases\`, `outputs\`, `seg_tmp\`, `*.dcm`, `*.stl`, `*.npz`, đồng thời mặc định lược bỏ `SYNTHETIC-REVIEWER-1` khỏi `config\reviewers.json` đóng gói).*
- Khi khởi chạy, `DIBIXStudio.exe` tự động xóa sạch các biến môi trường Python ngoại lai (`PYTHONHOME`, `PYTHONPATH`, `PYTHONNOUSERSITE`, `VIRTUAL_ENV`, `PYTHONOPTIMIZE`, `PYTHONSTARTUP`, `PYTHONUSERBASE`, `PYTHONCASEOK`), ép `PYTHONUTF8=1`, `IMPLANTVN_NO_AUTOLOAD=1`, `DIBIX_DATA_ROOT`, truyền cờ cô lập **`--no-splash --no-main-window --ignore-slicerrc --disable-settings`** (ngăn tệp `.slicerrc.py` hoặc extension lạ bên ngoài xâm nhập tiến trình) và kích hoạt khóa mạng/pip offline (`PIP_NO_INDEX=1`, `PIP_DISABLE_PIP_VERSION_CHECK=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `NO_ALBUMENTATIONS_UPDATE=1`). Trong nhánh tài khoản non-ASCII, trình khởi chạy **ghi đè vô điều kiện** toàn bộ biến đường dẫn dữ liệu/PHI (`DIBIX_LOG_DIR`, `DIBIX_REPORTS_DIR`, `IVN_CLINIC_CASE_DIR`, `IVN_REAL_CATALOG_FILE`, `IVN_REAL_UNLOCK_FILE`, `IVN_REAL_PRICE_FILE`, `IVN_SEG_HOME`) để không thể chuyển hướng dữ liệu ra ngoài `C:\DIBIXData\u_<12hex>`.

### 3.2. LƯU Ý BẮT BUỘC: Xử lý Tài khoản Windows Tiếng Việt Có Dấu & Quyền Truy Cập ACL

> [!WARNING]
> **CẢNH BÁO LỖ HỔNG BẢO MẬT NẾU TỰ TẠO THƯ MỤC Ở GỐC Ổ `C:\` BẰNG TÀI KHOẢN THƯỜNG**
> Trên nhiều máy tính phòng khám tại Việt Nam, tên thư mục người dùng Windows chứa dấu tiếng Việt hoặc ký tự ngoài bảng mã ASCII (ví dụ `%LOCALAPPDATA%` nằm dưới hồ sơ người dùng có dấu). Các thư viện xử lý ảnh y tế C++ (ITK / SimpleITK / DCMTK) và `nnU-Net` sẽ gặp lỗi đọc/ghi tệp trên đường dẫn có dấu.  
> **Tuyệt đối KHÔNG xử lý bằng cách dùng tài khoản người dùng thường tự tạo thư mục `C:\DIBIXStudio` để chứa cả phần mềm lẫn dữ liệu ca**, vì thư mục tạo mới dưới gốc `C:\` mặc định kế thừa quyền `Authenticated Users: Modify` của Windows — khiến bất kỳ tài khoản phụ nào khác trên cùng máy tính đều có thể sửa đổi tệp thực thi hoặc đọc dữ liệu CBCT của bệnh nhân!

**Bộ cài Path A và `DIBIXStudio.exe` giải quyết triệt để vấn đề này theo chính sách bảo mật 2 nhánh tự động:**

1. **Trường hợp A — Đường dẫn `%LOCALAPPDATA%` và `%TEMP%` thuần ký tự ASCII (không dấu):**
   - Chạy trực tiếp `DIBIX-Studio-Setup-<version>-win64.exe` bằng tài khoản người dùng thường (không cần quyền Admin).
   - **Thư mục cài đặt ứng dụng:** `%LOCALAPPDATA%\Programs\DIBIXStudio` (viết liền không khoảng trắng).
   - **Thư mục dữ liệu riêng của người dùng (`DIBIX_DATA_ROOT`):** `%LOCALAPPDATA%\DIBIXStudio` (gồm các thư mục con `cases\`, `config\`, `logs\`, `reports\`, `seg\`, `tmp\`, `cache\`).

2. **Trường hợp B — Tài khoản Windows có dấu tiếng Việt (Non-ASCII `%LOCALAPPDATA%` hoặc `%TEMP%`):**
   - Bộ cài tự động quét kiểm tra mã ASCII của `%LOCALAPPDATA%` và `%TEMP%`. Khi phát hiện ký tự có dấu, nếu đang chạy quyền thường, bộ cài sẽ dừng và nhắc chạy ở chế độ quản trị cấp máy (**Per-Machine**).
   - **Cách cài đặt đúng:** Nhấp chuột phải vào `DIBIX-Studio-Setup-<version>-win64.exe` → chọn **Run as administrator** (hoặc chạy dòng lệnh kèm cờ `/ALLUSERS`).
   - **Thư mục cài đặt ứng dụng:** `%ProgramFiles%\DIBIXStudio` (thuần ASCII và được hệ điều hành khóa quyền ghi chống chỉnh sửa trái phép).
   - **Thư mục gốc dữ liệu dùng chung (`C:\DIBIXData`) được khóa DACL bảo vệ:** Bộ cài cấp quyền Admin và `DIBIXStudio.exe` khởi tạo `C:\DIBIXData` với quyền `SYSTEM:(OI)(CI)F`, `BUILTIN\Administrators:(OI)(CI)F`, và `BUILTIN\Users:(RX,AD)` **chỉ áp tại thư mục cha** (không kế thừa xuống dưới, loại bỏ hoàn toàn `Authenticated Users: Modify`).
   - **Thư mục dữ liệu cô lập theo từng người dùng (`DIBIX_DATA_ROOT`):** Ngay lần đầu người dùng mở `DIBIXStudio.exe`, trình khởi chạy tự động tính mã băm SHA-256 từ mã định danh bảo mật Windows (`User SID`) của tài khoản đó và tạo nguyên tử thư mục thuần ASCII bằng SDDL (`ConvertStringSecurityDescriptorToSecurityDescriptorW`):
     ```text
     C:\DIBIXData\u_<12_ky_tu_hex_dau_SHA256_cua_User_SID>
     ```
   - **Khóa cứng quyền NTFS ACL tự động trên thư mục người dùng VÀ từng thư mục con (`cases\`, `config\`, `logs\`, `reports\`, `seg\`, `tmp\`, `cache\`):** `DIBIXStudio.exe` kết hợp SDDL nguyên tử và lệnh khóa quyền kế thừa (`icacls <path> /inheritance:r`) **chỉ cấp quyền Full Control `(OI)(CI)F` cho đúng 3 chủ thể**:
     1. Chính tài khoản người dùng đang đăng nhập (`*<User_SID>`),
     2. Hệ thống `NT AUTHORITY\SYSTEM` (`*S-1-5-18`),
     3. Nhóm Quản trị viên `BUILTIN\Administrators` (`*S-1-5-32-544`).
   - Mỗi lần khởi động sau đó, `DIBIXStudio.exe` đều thẩm tra lại chủ sở hữu (owner) và cờ bảo vệ `SE_DACL_PROTECTED` bằng hàm Win32 `GetNamedSecurityInfoW` trên cả `u_<12hex>` lẫn từng thư mục con — **nếu quyền bảo mật ACL bị nới lỏng hoặc sai lệch, ứng dụng tự động từ chối khởi chạy (fail-closed)** kèm hộp thoại cảnh báo tiếng Việt.
   - **Cô lập thư mục tạm theo từng phiên chạy (`TMP` / `TEMP` / `TMPDIR`):** Mỗi tiến trình chuyển hướng biến tạm vào thư mục riêng **`<DIBIX_DATA_ROOT>\tmp\p_<pid>_<ticks>`** (thuần ASCII, nằm trong cùng vùng khóa ACL), chỉ dọn các thư mục của PID đã kết thúc khi mở mới và tự xóa đúng thư mục tạm của chính nó khi đóng ứng dụng — tránh xung đột khi mở nhiều cửa sổ và không để lọt tệp tạm ra `%TEMP%` ngoài.

### 3.3. Quy trình các bước cài đặt & Nâng cấp an toàn
1. **Kiểm tra mã băm SHA-256 của bộ cài trong PowerShell:**
   ```powershell
   Get-FileHash -Algorithm SHA256 .\DIBIX-Studio-Setup-0.1.0-beta-win64.exe
   ```
   Đối chiếu chuỗi 64 ký tự hex trùng khớp 100% với tệp `.sha256` đi kèm trước khi chạy.
2. **Chạy trình cài đặt:** Thực hiện theo Trường hợp A hoặc Trường hợp B ở mục 3.2.
3. **Hai lối tắt (Shortcut) trong Start Menu sau khi cài đặt:**
   - **`DIBIX Studio`**: Mở chế độ vận hành phòng khám mặc định (`--mode clinic`, ánh xạ nội bộ sang **`Kiểm định chặt (audit)` ở trạng thái trống** — không nạp sẵn ca mẫu, hiển thị màn hình chào mừng và biểu ngữ **`NGHIÊN CỨU NỘI BỘ — KHÔNG DÙNG ĐIỀU TRỊ THẬT`** / Research & Educational Use).
   - **`DIBIX Studio (Demo)`**: Truyền tham số `--mode demo` để phục vụ đào tạo nội bộ / trải nghiệm trên bộ ca mẫu ẩn danh (`real_lower`, `real_upper`).
4. **Hành vi khi Nâng cấp (Upgrade) & Gỡ cài đặt (Uninstall):**
   - Khi cài đè bản mới, trình cài đặt tự động xóa sạch `{app}\ivn`, `{app}\slicer\ImplantVN`, `{app}\scripts` và `{app}\config` cũ trước khi giải nén tệp mới để loại bỏ hoàn toàn mã `.pyc` hoặc preset cũ tồn đọng.
   - Khi gỡ cài đặt (`Uninstall DIBIX Studio`), hệ thống **chỉ xóa thư mục chương trình `{app}`**, tuyệt đối không xóa thư mục dữ liệu ca và cấu hình cục bộ tại `%LOCALAPPDATA%\DIBIXStudio` hay `C:\DIBIXData\...`.

---

## 4. Cài Đặt Gói AI Phân Đoạn CBCT Offline (`CUDA` + `nnU-Net v2` / `DentalSegmentator`)

Phân đoạn giải phẫu CBCT 3D chạy trong một môi trường ảo Python 3.10–3.12 x64 hoàn toàn độc lập (`IVN_SEG_HOME`) để không xung đột với môi trường Python 3.9 bên trong 3D Slicer 5.8.1.

### 4.1. Chuẩn bị trước khi cài gói AI
1. Cài đặt **Python 3.11 (64-bit)** chính thức cho Windows (tích chọn `py` launcher; không dùng bản Python từ Microsoft Store vì giới hạn sandbox đường dẫn).
2. Kiểm tra trình điều khiển card đồ họa NVIDIA RTX 3060 / RTX 4070 trong PowerShell:
   ```powershell
   nvidia-smi
   ```
   Đảm bảo hiển thị rõ tên GPU, tổng VRAM (ví dụ `12288 MiB`) và phiên bản CUDA hỗ trợ `>= 12.1`.
3. **Chọn đường dẫn `IVN_SEG_HOME` thuần ASCII, không Symlink:**
   - Nếu tên tài khoản Windows thuần ASCII: dùng mặc định `%USERPROFILE%\ImplantVN_seg` hoặc `%LOCALAPPDATA%\DIBIXStudio\seg`.
   - Nếu tên tài khoản Windows có dấu tiếng Việt: đặt tại `<DIBIX_DATA_ROOT>\seg` (nằm trong thư mục `C:\DIBIXData\u_<12hex>` đã được khóa ACL ở Mục 3.2) và thiết lập biến môi trường người dùng `IVN_SEG_HOME` trỏ tới đường dẫn đó.

### 4.2. Khởi tạo môi trường PyTorch CUDA + `nnunetv2` bằng `setup_windows_nnunet_gpu.ps1`

Mở **Windows PowerShell** tại thư mục gốc ứng dụng (`<ThuMucCaiDat>`) và thực hiện:

1. **Kiểm tra trạng thái hiện tại (chế độ chỉ đọc `-CheckOnly`, không ghi đĩa):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CheckOnly
   ```

2. **Phương án 1 — Cài đặt trên máy trạm có kết nối Internet tạm thời lúc triển khai:**
   Sử dụng gói wheel `cu124` (mặc định, hỗ trợ đầy đủ cả RTX 3060 `sm_86` lẫn RTX 4070 `sm_89`; có thể đổi thành `-CudaTag cu121` nếu driver cũ hơn):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CudaTag cu124
   ```

3. **Trạng thái nhánh AI Offline (`-WheelDir` / `fp16` / ghim `nnunetv2`):**
   - Trên nhánh **`main` (`b65d31dd`)**, `scripts\setup_windows_nnunet_gpu.ps1` hiện hỗ trợ `-SegHome`, `-CudaTag` (`cu124` mặc định / `cu121`), `-CheckOnly` và `-PrintCommandsOnly`; lệnh cài tự động chạy `pip install torch torchvision --index-url ...` và `pip install nnunetv2` (chưa có cờ `-WheelDir`, chưa ghim `nnunetv2==2.8.1`, chưa chạy phép thử `fp16`).
   - Hỗ trợ cài đặt offline 100% qua **`-WheelDir`**, nâng cấp `pip` từ wheel nội bộ và phép thử `CUDA fp16 matmul smoke test` đang nằm trên nhánh chờ hợp nhất **`team/S3-AI-1-SEG-WEIGHTS-OFFLINE`** (chưa có trên `main`).
   - Kịch bản trên `main` kiểm tra tệp thực thi gốc `venv\Scripts\nnUNetv2_predict.exe` (từ chối `.cmd`/`.bat` để phòng chống lỗ hổng `CVE-2024-24576 / BatBadBut`), `torch.cuda.is_available() == True` và kiến trúc GPU `sm_86` / `sm_89`.

### 4.3. Chép Gói Trọng Số `Dataset112_DentalSegmentator_v100` Offline & Kiểm Tra Mã Băm
Theo chính sách bảo mật phòng khám, phần mềm **không bao giờ tự động tải trọng số mô hình từ mạng**. Quản trị viên chép thủ công bộ trọng số **DentalSegmentator v1.0.0** (nguồn Zenodo record `10829675` / concept `10829674`, giấy phép **CC BY 4.0**) vào đúng cấu trúc thư mục sau dưới `<IVN_SEG_HOME>`:

```text
<IVN_SEG_HOME>\
└── nnUNet_results\
    └── Dataset112_DentalSegmentator_v100\
        └── nnUNetTrainer__nnUNetPlans__3d_fullres\
            ├── dataset.json
            ├── plans.json
            └── fold_0\
                └── checkpoint_final.pth
```

> [!NOTE]
> **Lưu ý đúng cấu trúc thư mục `nnUNetv2`:** Hai tệp cấu hình `dataset.json` và `plans.json` nằm trực tiếp trong thư mục `nnUNetTrainer__nnUNetPlans__3d_fullres\`, còn tệp trọng số `checkpoint_final.pth` nằm bên trong thư mục con `fold_0\` *(tệp `dataset_fingerprint.json` là metadata huấn luyện, không bắt buộc cho suy luận)*.
> Sau khi chép xong, chạy lại lệnh `-CheckOnly` ở mục 4.2: trên **`main` (`b65d31dd`)**, bảng tóm tắt in **8 dòng** (gồm **7 hạng mục bắt buộc** `[PASS]/[FAIL]` và dòng `nvidia-smi` `[PASS]/[WARN]`) và kết luận **`OVERALL: PASS`** *(phép thử `CUDA fp16 matmul smoke test` sẽ bổ sung khi hợp nhất nhánh `team/S3-AI-1-SEG-WEIGHTS-OFFLINE`)*.
> Trên **`main` (`b65d31dd`)**, tệp `config\models\dentalsegmentator_v100.json` **chưa tồn tại** nên `verify_win_rtx_ai_seg.py` báo trạng thái **`UNPINNED`** (`WEIGHTS_UNPINNED`). Bản nháp manifest ghi nhận **`MEASURED_LOCAL_COPY_UNVERIFIED_AGAINST_ZENODO`** (các trường `files.*.sha256` còn là `null`, `checkpoint_final.pth` ~247 MB) hiện nằm trên nhánh chờ hợp nhất **`team/S3-AI-1-SEG-WEIGHTS-OFFLINE`**. Để đạt nghiệm thu chính thức (DoD #2), các mã băm SHA-256 đối chiếu từ bản lưu trữ gốc Zenodo phải được xác minh và ghim vào `files.*.sha256`.

### 4.4. Cơ chế xử lý bộ nhớ VRAM trên RTX 3060 / 4070
- Trình chạy phân đoạn `ivn/seg_runner.py` luôn giữ cố định bước trượt cửa sổ **`-step_size 0.5`** (tuyệt đối không tự động nới bước trượt hay hạ độ phân giải đầu vào làm nhòe ranh giới ống thần kinh hàm dưới).
- Trên **`main` (`b65d31dd`)**, khi gặp lỗi thiếu bộ nhớ (OOM), `ivn/seg_runner.py` phân loại `SegmentationOutOfMemory` và dừng an toàn fail-closed. **Thang thử lại OOM 3 nấc có `--not_on_device` / `retry_not_on_device` → `retry_cpu`** (cũng như chặn thử lại CPU khi gặp `Host Out Of Memory` / `MemoryError`) hiện nằm trên nhánh chờ hợp nhất **`team/S3-AI-2-OOM-LADDER-PROGRESS`**, chưa có trên `main`.

---

## 5. Nhập & Xác Thực Catalog Implant / Kit Khoan Hãng Thật Từ PDF Chính Hãng (`import_vendor_catalog.py`)

Để đảm bảo an toàn tuyệt đối, `DIBIX Studio` **không đi kèm bất kỳ thông số thương mại đoán mò nào**; mọi tệp mẫu trong kho đều bị gắn khóa `is_template: true`, `not_real_clinical_products: true`, `human_verified: false`. Trên ca phòng khám, cổng `CS-2` sẽ khóa xuất báo cáo chính thức và máng phẫu thuật (`MISSING_KIT`) cho đến khi phòng khám nạp tệp catalog hãng đã được bác sĩ kiểm chứng từ tài liệu PDF/IFU gốc của nhà sản xuất.

Thực hiện quy trình chuẩn 4 bước sau bằng `PythonSlicer.exe` đi kèm trong bộ cài:

### Bước 1: Sinh bộ biểu mẫu CSV/JSON trống tại thư mục làm việc cục bộ
```powershell
& '<ThuMucCaiDat>\slicer-runtime\bin\PythonSlicer.exe' -X utf8 scripts\import_vendor_catalog.py init-templates --out config\catalogs\staging
```
*(Hoặc chạy trực tiếp tại `<ThuMucCaiDat>`):*
```powershell
.\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\import_vendor_catalog.py init-templates --out config\catalogs\staging
```
Lệnh này sao chép 4 biểu mẫu chuẩn từ `config\catalogs\templates\` (`*_TEMPLATE.*`) sang 4 tệp làm việc trong `config\catalogs\staging\` (từ chối ghi đè nếu không truyền `--overwrite`; thư mục này cùng `config\catalogs\pdfs\` và `config\catalogs\local\` đã được `.gitignore` loại trừ để không bao giờ lọt lên kho mã nguồn):
- `vendor_bundle.json`
- `vendor_implants.csv`
- `vendor_sleeves.csv`
- `vendor_drill_steps.csv`

### Bước 2: Trích lục thông số từ tài liệu PDF/IFU chính hãng vào CSV & JSON
Mở 4 tệp vừa tạo (`vendor_bundle.json`, `vendor_implants.csv`, `vendor_sleeves.csv`, `vendor_drill_steps.csv`), đặt tệp PDF hướng dẫn phẫu thuật chính hãng vào `config\catalogs\pdfs\vendor_ifu.pdf` và nhập số liệu với các quy tắc kiểm tra nghiêm ngặt sau:
1. **Quy tắc định dạng dữ liệu CSV (Fail-Closed):**
   - Dùng mã hóa UTF-8 (chấp nhận UTF-8-SIG), dấu chấm thập phân chuẩn quốc tế (`4.0`, `10.5` — **từ chối dấu phẩy `4,0`**).
   - **Không bỏ trống bất kỳ ô bắt buộc nào** (công cụ tuyệt đối không tự điền `0.0`).
   - Không bắt đầu các ô văn bản bằng ký tự công thức bảng tính (`=`, `+`, `-`, `@`, `\t`, `\r`, dấu trừ Unicode `−` hoặc ký tự toàn độ rộng tương đương).
   - Mọi dòng trụ, ống sleeve và mũi khoan phải ghi rõ số trang tài liệu gốc `pdf_page` (số nguyên `>= 1`).
2. **Quy tắc hình học trình tự mũi khoan & ống dẫn hướng (trên `main` `b65d31dd`):**
   - Trong `ivn/catalog.py`, mỗi `drill_protocol` yêu cầu **tối thiểu `≥ 2` bước** (cảnh báo `SHORT_DRILL_PROTOCOL` nếu `< 3`; khuyến nghị `≥ 3` bước), còn trình tạo trình tự khoan `ivn/drill_protocol.py` bắt buộc nghiêm ngặt **`≥ 3` bước** (`pilot`, `twist`, và `shaping`/`final`). Đường kính tăng nghiêm ngặt (`diameter_mm <= implant_diameter` và `< min(sleeve_inner_diameter, drill_stop_inner_diameter)`).
   - **Kiểm tra chiều dài mũi khoan & bệ phẳng (flush shoulder):** Trong `ivn/catalog.py` trên `main`, chiều dài làm việc ngắn hơn tổng chiều sâu (`working_length_mm < exact_total_reach`) bị từ chối với mã `DRILL_WORKING_LENGTH_INSUFFICIENT`; **tuy nhiên tại `ivn/drill_protocol.py`**, điều kiện bắt buộc là **`working_length_mm > exact_total_reach`** (so sánh phân số chính xác `Fraction`), từ chối mũi bằng mặt (`collar = 0`) bằng `GuideError("Chiều dài mũi ngoài kit hoặc không đủ cho chóp và cữ")`. *(Mã lỗi riêng `DRILL_FLUSH_SHOULDER_NO_COLLAR` đang nằm trên nhánh chờ hợp nhất `team/S3-CAT-1-PROVENANCE-DRILL-ALIGN`.)*
   - **Vai trò mũi khoan (`role`):** `ivn/catalog.py` trên `main` hiện chấp nhận 9 vai trò (`initial`, `lance`, `pilot`, `twist`, `cortical`, `countersink`, `shaping`, `tap`, `final`), còn `ivn/drill_protocol.py` chỉ chấp nhận chuỗi `pilot` → `twist` → `shaping`/`final`. *(Chặn sớm vai trò khoan nửa chiều sâu `cortical`/`countersink` với mã `DRILL_PARTIAL_DEPTH_ROLE_UNMODELLED` hiện nằm trên nhánh chờ hợp nhất `team/S3-CAT-1-PROVENANCE-DRILL-ALIGN`.)*
   - Nếu hãng công bố chiều dài chóp mũi nhọn (`drill_tip_length_mm`) khác nhau giữa các mũi trong cùng một bộ kit, phải nhập **giá trị lớn nhất** cho cấp bộ kit nhằm bảo đảm điểm sâu nhất của mũi khoan luôn nằm trong biên an toàn trên ống thần kinh.
3. **Điền khối nguồn gốc tài liệu (`provenance`) trong `vendor_bundle.json`:**
   - `manufacturer_pdf_url`: **Bắt buộc là URL `https://` không rỗng**, thuần ASCII (`<= 512` ký tự), không khoảng trắng/dấu `\`, không dùng địa chỉ IP hay tên miền nội bộ/dự phòng, không chứa thông tin đăng nhập/`@`, chuỗi truy vấn `?token=...` hay mảnh `#...` *(ngoài ra, bộ kiểm `phi_f06_guard` quét chặn chuỗi `≥ 9` chữ số trong các trường văn bản của catalog để phòng lọt số định danh; nếu đường dẫn hãng chứa mã số dài hoặc query string, hãy ghi URL trang danh mục chính thức `https://...` và định danh bản tài liệu qua `document_code` + `revision` + `pdf_sha256`)*.
   - `document_code`, `revision`, `publication_date` (`YYYY-MM-DD`), `transcribed_by` (mã định danh người nhập liệu, cấm các tên AI/agent).

### Bước 3: Biên dịch gói catalog kết hợp & Băm đối chiếu tệp PDF (`build`)
```powershell
.\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\import_vendor_catalog.py build `
    --meta config\catalogs\staging\vendor_bundle.json `
    --implants config\catalogs\staging\vendor_implants.csv `
    --sleeves config\catalogs\staging\vendor_sleeves.csv `
    --drills config\catalogs\staging\vendor_drill_steps.csv `
    --pdf config\catalogs\pdfs\vendor_ifu.pdf `
    --out config\catalogs\local\real_catalog.local.json `
    --report logs\catalog_build_report.json
```
- Công cụ tự động xác minh chữ ký tệp `%PDF-`, tính chính xác `pdf_sha256` (64 ký tự hex thường) và `pdf_byte_size`, chạy toàn bộ kiểm định hình học phân số chính xác (`Fraction`) và quét khử PHI/F06.
- **Lưu ý quản trị:** Đúng luật cấm công cụ tự duyệt, tệp `real_catalog.local.json` sau lệnh `build` luôn có `human_verified: false`.

### Bước 4: Bác sĩ đối chiếu trang-đối-trang, ký xác nhận & Kiểm định mở khóa (`verify --strict-provenance`)
1. **Bác sĩ phụ trách chuyên môn** đối chiếu độc lập từng dòng thông số trong `real_catalog.local.json` với trang PDF gốc của hãng, sau đó trực tiếp cập nhật trong khối `provenance`:
   - `"human_verified": true`
   - `"not_real_clinical_products": false` và `"is_template": false`
   - `"verified_by"`: mã định danh bác sĩ hợp lệ trong `config\reviewers.json` (mặc định bản cài phòng khám giữ `BAC-SI-TAI-MAY` và đã lược bỏ `SYNTHETIC-REVIEWER-1`; tuyệt đối chặn `SYNTHETIC*` và mọi tên AI/bot).
   - `"verified_at"`: mốc thời gian chuẩn ISO-8601 có múi giờ (ví dụ `"2026-12-19T15:00:00+07:00"`, không nằm trong tương lai và `>= publication_date`).
2. **Chạy lệnh xác thực nghiêm ngặt:**
   ```powershell
   .\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\import_vendor_catalog.py verify `
       --catalog config\catalogs\local\real_catalog.local.json `
       --pdf config\catalogs\pdfs\vendor_ifu.pdf `
       --strict-provenance `
       --report logs\catalog_verify_report.json
   ```
   Kết quả bắt buộc phải in ra: **`OK [VERIFY:strict-provenance] status=READY_FOR_L6`** (báo cáo JSON chỉ lưu `pdf_sha256`, `document_code`, `revision`, không bao giờ in lộ đường dẫn máy chủ).
3. **Kích hoạt tệp cho ứng dụng & Đối chiếu nhập kép T24:**
   - Trên bản cài độc lập **Path A** (`DIBIX_DATA_ROOT` được `DIBIXStudio.exe` tự thiết lập), sao chép tệp `real_catalog.local.json` đã đạt `READY_FOR_L6` vào **`<DIBIX_DATA_ROOT>\config\real_catalog.local.json`** (trỏ qua `IVN_REAL_CATALOG_FILE`). *(Ghi chú: khi chạy trực tiếp từ kho mã nguồn không đặt `DIBIX_DATA_ROOT`, đường dẫn mặc định của `ivn/real_setup.py` là `config\catalogs\real_catalog.local.json`.)*
   - Mở hộp thoại **`Kit và ngưỡng…`** (trong ngăn `Phiên ca: Lưu / Mở / Hoàn tác` trên giao diện) để bác sĩ cấu hình tệp ngưỡng mở khóa **`real_case_unlock.local.json`** (đặt tại `<DIBIX_DATA_ROOT>\config\real_case_unlock.local.json` hoặc trỏ qua `IVN_REAL_UNLOCK_FILE`), bao gồm **nhập kép độc lập chiều dài chóp mũi khoan (`safety.drill_tip_length_mm`) gắn theo từng mã `kit_ref`** (hệ thống bắt buộc con số bác sĩ nhập độc lập trong tệp mở khóa phải khớp chính xác 100% với thông số của bộ kit trong catalog, tuyệt đối không tự sao chép ngầm).

---

## 6. Quy Trình Kiểm Tra Nghiệm Thu Máy Trạm Sau Triển Khai

Sau khi hoàn tất cài đặt ứng dụng và gói AI, quản trị viên CNTT chạy lần lượt 3 lệnh nghiệm thu dưới đây tại thư mục `<ThuMucCaiDat>`:

### 6.1. Kiểm tra cấu hình phần cứng máy trạm (`workstation_check.py`)
```powershell
.\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\workstation_check.py --out "$env:LOCALAPPDATA\DIBIXStudio\logs\workstation_report.json"
```
*(Nếu dùng chế độ cài Per-Machine cho tài khoản có dấu tiếng Việt, trỏ `--out` vào `<DIBIX_DATA_ROOT>\logs\workstation_report.json`).*
- Công cụ **chỉ đọc thông số phần cứng & phần mềm** (OS, số nhân CPU, dung lượng RAM GB, dung lượng đĩa trống GB, danh sách GPU từ `nvidia-smi`, phiên bản Slicer), tuyệt đối không quét thư mục dữ liệu bệnh nhân.

### 6.2. Kiểm tra tính toàn vẹn gói triển khai & Preflight (`dibix_windows_package_check.py` & `clinic_preflight.py`)
```powershell
.\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\dibix_windows_package_check.py --json
.\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\clinic_preflight.py
```
- `dibix_windows_package_check.py --json` xác nhận các entrypoint bắt buộc, chế độ mã hóa và phân hạng phần cứng đạt `GPU_ACCELERATED` (trên máy RTX 3060 / 4070); còn `clinic_preflight.py` kiểm tra `utf8_ok: true`, `local_predictor: true` và ngưỡng tổng quát Slicer `>= 5.8` *(bộ cài độc lập Path A cố định nghiêm ngặt bản **3D Slicer `5.8.1`**)*.

### 6.3. Kiểm định 1-Lệnh Toàn Trình AI Phân Đoạn CBCT Trên GPU RTX (`verify_win_rtx_ai_seg.py` — Nghiệm thu DoD #2)

Đây là bài kiểm tra chuẩn hóa quan trọng nhất để xác nhận card đồ họa NVIDIA RTX 3060 / 4070 vận hành thực sự từ đầu đến cuối với `nnU-Net v2`:

1. **Chạy kiểm định với thể tích CBCT tổng hợp nội bộ + kiểm tra hủy tiến trình an toàn (`synthetic_cbct`):**
   ```powershell
   .\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\verify_win_rtx_ai_seg.py `
       --case synthetic_cbct `
       --device cuda `
       --require-gpu `
       --no-cache `
       --check-cancel `
       --out logs\rtx_ai_seg_synthetic.json
   ```

2. **Chạy kiểm định tốc độ & đỉnh VRAM thực tế trên 2 bộ ca mẫu chuẩn (`real_lower` & `real_upper`, khi có thư mục `demo_bundles` nội bộ):**
   ```powershell
   .\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\verify_win_rtx_ai_seg.py `
       --case real_lower `
       --device cuda `
       --require-gpu `
       --no-cache `
       --out logs\rtx_ai_seg_real_lower.json

   .\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\verify_win_rtx_ai_seg.py `
       --case real_upper `
       --device cuda `
       --require-gpu `
       --no-cache `
       --out logs\rtx_ai_seg_real_upper.json
   ```

**Tiêu chí đọc báo cáo JSON (`schema: "implantvn.win_rtx_ai_seg_report/1"`):**
- `overall_status` phải đạt **`"PASS"`** với mã thoát `0` (mã `1` khi `FAIL`, mã `2` khi lỗi tham số hoặc bị cổng tẩy PHI/đường dẫn chặn; trên máy không phải Windows sẽ luôn gắn cờ `"NON_WINDOWS_DEV"`, không bao giờ báo PASS giả; nếu bị tụt về CPU khi có `--require-gpu` sẽ báo `"FAIL"` ngay lập tức).
- Xác nhận đầy đủ 8 pha kiểm định: (1) Windows UTF-8 & không Symlink, (2) CUDA + phép toán `fp16_matmul_ok: true` + `nnUNetv2_predict.exe` gốc, (3) Toàn vẹn trọng số offline, (4) Chuẩn bị thể tích `CBCT_LPS`, (5) Thời gian suy luận thực không dùng cache (`--no-cache`) và đỉnh bộ nhớ VRAM đo qua `nvidia-smi` (`0.5s`), (6) Xuất & đọc ngược hợp đồng `seg.npz` + đúng 15 khóa `seg_meta.json` (`review_status == "draft_ai"`, khóa `sinus` ghi rõ `"KHÔNG có (DentalSegmentator không phân đoạn xoang) — RBH chứng nhận = UNKNOWN"`, đồng thời `SegmentationResult.metadata["sinus_segmented"] == false`), (7) Hủy tác vụ sạch `0` tiến trình mồ côi (`--check-cancel`), và (8) Quét xác nhận **0% PHI / 0% đường dẫn máy trạm** trong tệp JSON xuất ra.

---

## 7. Thu Thập Nhật Ký Gỡ Lỗi Không Chứa PHI (`collect_logs.py`) & Xử Lý Sự Cố

Khi cần gửi thông tin kỹ thuật từ máy trạm phòng khám về nhóm phát triển để hỗ trợ chẩn đoán lỗi, **tuyệt đối không sao chép thủ công thư mục dữ liệu hay tệp log thô của Slicer**. Luôn sử dụng công cụ chuẩn `scripts\collect_logs.py`:

### 7.1. Quy trình đóng gói log an toàn 2 bước
1. **Xem trước danh sách tệp sẽ thu thập (`--dry-run`):**
   ```powershell
   .\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\collect_logs.py `
       --workstation-report logs\workstation_report.json `
       --extra logs\rtx_ai_seg_synthetic.json `
       --out logs\ `
       --dry-run
   ```
2. **Tạo gói nén `.zip` đã khử PHI:**
   ```powershell
   .\slicer-runtime\bin\PythonSlicer.exe -X utf8 scripts\collect_logs.py `
       --workstation-report logs\workstation_report.json `
       --extra logs\rtx_ai_seg_synthetic.json `
       --out logs\
   ```
   Lệnh sinh ra tệp nén `logs\<yyyymmdd-hhmm>-<commit>.zip`.

**Các lớp bảo vệ chống rò rỉ PHI tự động của `collect_logs.py`:**
- Chỉ chấp nhận danh sách trắng tệp văn bản cấu hình/nhật ký (`.txt`, `.log`, `.json`, `.md`, `.yaml`, `.yml`, `.toml`, `.ini`, `.cfg`, `.csv`, giới hạn đọc an toàn tối đa `2 MiB` mỗi tệp).
- **Loại trừ bắt buộc hiện có trên `main`:** toàn bộ thư mục **`cases\`** và mọi tệp hình ảnh/lưới 3D (`.dcm`, `.dicom`, `.stl`, `.ply`, `.obj`, `.nii`, `.nii.gz`, `.nrrd`, `.nhdr`, `.mha`, `.mhd`, `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`). *(**Lưu ý quan trọng:** `scripts\collect_logs.py` trên `main` `b65d31dd` **CHƯA** có quy tắc loại trừ tự động theo tên đối với thư mục `seg_tmp\` hay tệp **`Slicer_*.log` / `SlicerQT*.log`** — vì hai loại tệp `.log` đó khớp đuôi văn bản `TEXT_EXTENSIONS`, quản trị viên **tuyệt đối KHÔNG truyền** thư mục `seg_tmp\` hoặc tệp `Slicer_*.log` / `SlicerQT*.log` vào `--extra`.)*
- Mở kiểm tra từng tệp để chặn mọi tệp có chứa 4 byte định danh **`DICM`** tại vị trí byte `128..131` (phòng trường hợp tệp DICOM bị đổi đuôi thành `.txt`/`.log`).
- Chạy bộ chuẩn hóa chống giả dạng ký tự Unicode (Cyrillic/Greek/Fullwidth) và tự động tẩy sạch mọi đường dẫn thư mục người dùng, thẻ DICOM PS3.15, số điện thoại, số định danh cá nhân, email và chuỗi vi phạm F06 trước khi ghi vào tệp `.zip`.

### 7.2. Bảng chẩn đoán nhanh các tình huống thường gặp tại phòng khám

| Hiện tượng gặp phải | Nguyên nhân gốc | Cách khắc phục chuẩn |
| :--- | :--- | :--- |
| Bộ cài báo lỗi yêu cầu quyền quản trị (*Per-machine installation required*) | Đường dẫn `%LOCALAPPDATA%` hoặc `%TEMP%` của tài khoản Windows có dấu tiếng Việt / ký tự ngoài ASCII. | Đóng bộ cài, nhấp chuột phải vào tệp `Setup.exe` → chọn **Run as administrator** để cài vào `%ProgramFiles%\DIBIXStudio` kèm vùng dữ liệu khóa ACL `C:\DIBIXData\u_<12hex>`. |
| `setup_windows_nnunet_gpu.ps1` hoặc `verify_win_rtx_ai_seg.py` báo lỗi `reparse point / symlink` | Thư mục `IVN_SEG_HOME` đặt trong vùng đồng bộ OneDrive hoặc đi qua ổ đĩa gắn Junction/Symlink. | Chuyển `IVN_SEG_HOME` sang thư mục vật lý thuần ASCII trên ổ NTFS cục bộ (ví dụ `<DIBIX_DATA_ROOT>\seg`) và chạy lại. |
| Đã chép trọng số AI nhưng vẫn báo `MISSING` tại pha kiểm tra trọng số | Đặt nhầm `plans.json` và `dataset.json` vào trong `fold_0\` (hoặc giải nén thừa một cấp thư mục). | Đặt `plans.json` & `dataset.json` ở cấp `...\nnUNetTrainer__nnUNetPlans__3d_fullres\`, chỉ để `checkpoint_final.pth` bên trong `...\fold_0\`. |
| Nút **`Xuất PDF`** trên TopBar bị mờ kèm chú thích `Khóa xuất PDF (CS-2 · MISSING_KIT)` | Đang mở ca phòng khám hoặc chế độ `Kiểm định chặt` nhưng chưa nạp catalog hãng thật khớp mã trụ, hoặc mới chỉ có kit mô phỏng `sim-K`. | Thực hiện Mục 5 với `import_vendor_catalog.py` để biên dịch và bác sĩ ký duyệt `real_catalog.local.json` đạt `READY_FOR_L6`, đặt tại `<DIBIX_DATA_ROOT>\config\real_catalog.local.json`, đồng thời đối chiếu nhập kép T24 (`real_case_unlock.local.json`) trong hộp **`Kit và ngưỡng…`**. |
