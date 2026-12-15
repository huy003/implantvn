# ImplantVN Chairside · Mở ca mẫu tại máy

**Chỉ dùng để kiểm thử nội bộ dưới giám sát chuyên gia. Không dùng để điều trị.** Giữ dữ liệu, ảnh và nhật ký tại máy. Không đặt dữ liệu bệnh nhân trong thư mục mẫu.

## Chuẩn bị một lần

1. Cài 3D Slicer 5.8 trở lên. Giữ nguyên các thư mục `ivn`, `slicer`, `scripts` và `config` trong cùng bản ImplantVN. Không chép môi trường Python giữa hai hệ điều hành.
2. Đặt hai thư mục mẫu nội bộ `real_lower` và `real_upper` trong `outputs/demo_bundles`. Nếu lưu nơi khác, đặt biến môi trường **`IMPLANTVN_DEMO_BUNDLE_DIR`** trỏ đến **thư mục cha** của cả hai. Mỗi ca cần `manifest.json`, `arrays.npz`, `meta.json`, `seg.npz` và `seg_meta.json` để mở có sẵn phân đoạn khi ngắt mạng.
3. Từ thư mục ImplantVN, chạy kiểm tra trước buổi demo. Lệnh mở Slicer chạy nền, không cài thêm gói và không in đường dẫn hay thông tin ca. Thêm `--json` để lấy kết quả máy đọc được.

| Hệ điều hành | Kiểm tra | Nhấp đúp để mở |
|---|---|---|
| macOS | `python3 scripts/clinic_preflight.py` | `scripts/Launch_ImplantVN.command` |
| Windows | `py -3 scripts\clinic_preflight.py` | `scripts\Launch_ImplantVN.bat` |

Có thể thay lệnh Python bằng `PythonSlicer` hoặc `PythonSlicer.exe` trong thư mục `bin` của Slicer. Cả hai nút mở đều bật `PYTHONUTF8=1`. Trên macOS, launcher còn đặt `LANG` và `LC_ALL` thành `en_US.UTF-8`.

## Đọc kết quả và mở ca

- **OK** cho biết Slicer, Python, UTF-8 và ổ đĩa đáp ứng kiểm tra khởi động. **Offline demos OK** yêu cầu đủ cả hai bộ mẫu và tệp khớp SHA-256. Nếu báo `missing`, `no_masks` hoặc `invalid`, kiểm tra lại thư mục cha hoặc chép lại trọn bộ mẫu nội bộ.
- **DentalSegmentator** là extension trong Slicer. **Local predictor** cho biết tìm thấy bộ chạy và trọng số tại máy. **GPU/CPU** là thiết bị mà Python của Slicer phát hiện. Xem mẫu có mask sẵn không cần chạy lại AI.
- Nhấp đúp tệp theo bảng. Trong **ImplantVN Chairside**, chọn hàm dưới hoặc hàm trên ở trang 1 và bấm nạp. Bốn trang dùng chung ca và các khung ảnh. Chọn **Nâng cao / Kiểm định** để xem quy trình chi tiết. Đóng cửa sổ để kết thúc phiên.
- Nếu báo thiếu Slicer, đặt `IMPLANTVN_SLICER_EXE` hoặc `SLICER_EXE` trỏ tới tệp chạy `Slicer.app/Contents/MacOS/Slicer` hay `Slicer.exe`. Với Finder, ưu tiên cài Slicer trong Applications và dùng vị trí mẫu mặc định.

Để thử mở rồi tự đóng, chạy tệp mở trong Terminal hoặc Command Prompt kèm `--headless-smoke --case real_lower`, sau đó đổi thành `real_upper`. Dùng `--bundle-dir "thư mục cha"` để chọn nơi lưu cho một lần mở. Chế độ mặc định là `--mode demo`. Dùng `--mode audit` để kiểm tra khóa duyệt từng bước.
