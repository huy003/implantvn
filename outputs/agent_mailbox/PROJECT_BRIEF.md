> **LỖI THỜI (05/12/2026):** Thay bằng `PROJECT_CONTEXT.md`. Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# PROJECT_BRIEF — ImplantVN (1 trang, agent đọc trước mỗi việc)

**Đích:** Demo V1 nội bộ, đủ F01–F14, hỗ trợ lập kế hoạch implant **một răng** theo phục hình. Dùng dưới giám sát chuyên gia implant, **không dùng điều trị thật**. Hướng dài hạn: hệ thống AI hỗ trợ ra quyết định điều trị cá thể hóa — sinh và so sánh nhiều phương án (giải phẫu, phục hình, mức can thiệp, chi phí), lưu hiệu chỉnh của chuyên gia làm dữ liệu cải tiến AI.

**Luồng:** CBCT DICOM + IOS hai hàm + bite (+ pano) → phân đoạn xương/răng/ống thần kinh/xoang → đo xương → ghép IOS–CBCT → mão theo khớp cắn tĩnh → implant từ catalog thật → thiếu xương → mô phỏng ghép/nâng xoang 3D khi bác sĩ chỉ định → so sánh phương án + chi phí → PDF/JSON/ảnh.

**Đang ở đâu (04/12/2026):** repo `implantvn/`, nhánh `main`. Đã có lõi hình học `ivn/geom`; nháp Decision Engine `ivn/decision` + Expert Knowledge Base `ivn/knowledge` (Lead viết, chờ kiểm I014R/I014N, xem `docs/ARCHITECTURE.md`) (ingest DICOM fail-closed, clearance, width, deficit, thể tích ghép), `ivn/frames`, `ivn/review`, `ivn/report_guard`; 23 test pass, 12 xfail là contract chờ implement. **Mọi kết quả đều synthetic. Chưa chạy ca thật nào.**

**Kiến trúc đã chốt:** một extension 3D Slicer (desktop, một UI). Logic trong package Python thuần `ivn/` test được ngoài Slicer. Frame chuẩn `CBCT_LPS` (mm). Đọc `docs/reference/` khi cần bối cảnh y khoa.

**Ai sở hữu:**
| Phần | Chủ |
|---|---|
| Đích, luật cứng, duyệt việc tốn tiền/tải file | Owner (Huy) |
| Kiến trúc, giao việc, kiểm khác hãng mọi việc code, commit `main` | Lead (Claude, phiên chat chính) |
| Nghiên cứu; implement module (theo contract) | Gemini Neon |
| Contract test + phantom, SPEC, kiểm sơ bộ, chạy/đo | Gemini Carbon |
| Kiểm chứng ca thật trên máy trạm, đo tay | Bác sĩ (người) |

**Luật cứng (không agent nào được đổi):**
1. **Không dữ liệu bệnh nhân** trong repo, prompt, log, Colab, cloud. Ca thật chỉ ở máy trạm phòng khám.
2. Không commit/push, không merge `main` (chỉ Lead). Không đụng secrets. Không xóa dữ liệu.
3. Không ngưỡng lâm sàng mặc định trong code: thiếu nguồn → ghi `THAM_SO_MO`, chỉ là tham số đo, không thành điều kiện chặn.
4. Fail closed: không tính được → raise / `null`, không bao giờ 0 hay "an toàn".
5. Không sửa `tests/contracts/` của việc mình đang làm. Không review code của chính mình.
6. Không tuyên bố "đã chạy trên ca thật" khi chưa có biên bản từ máy trạm.
