# PROJECT_CONTEXT.md — nguồn sự thật chính thức của ImplantVN

> Mọi agent (Claude, Gemini/Antigravity, sub-agent) đọc file này TRƯỚC TIÊN. Khi tài liệu khác mâu thuẫn với file này, file này thắng; báo Lead để sửa tài liệu kia.
> Cập nhật: 05/12/2026 (Lead). Thứ tự đọc tiếp: `AGENTS.md` → `ENVIRONMENT.md` → `docs/ARCHITECTURE.md` → `TASK_BOARD.md` → `CURRENT_STATE.md` → thư việc của mình.

## 1. ImplantVN là gì

**ImplantVN — AI Implant Treatment Decision Support System.** Hệ thống hỗ trợ ra quyết định điều trị implant cá thể hóa: sinh nhiều phương án, loại phương án vi phạm ràng buộc chuyên môn, so sánh minh bạch (giải phẫu, phục hình, mức can thiệp, chi phí), để chuyên gia chọn và hiệu chỉnh, rồi lưu lại hiệu chỉnh đó làm tài sản tri thức.
Không phải CAD giá rẻ, không phải công cụ chốt sale. Phần mềm 3D là công cụ để "bộ não" (Decision Engine + Expert Knowledge Base) phân tích, mô phỏng và trình bày cho bác sĩ.

**Quy trình đích:** CBCT DICOM + Pano + IOS hai hàm + Bite → phân đoạn giải phẫu (AI) → đo xương → registration → mão ảo + khớp cắn → đề xuất implant → phân tích thiếu xương → mô phỏng ghép xương / nâng xoang 3D → tạo và so sánh phương án → chuyên gia hiệu chỉnh → tư vấn + báo cáo tiếng Việt.

## 2. Phạm vi không đổi

- **Một Demo V1 tích hợp đủ F01–F14** (bảng F trong `docs/reference/ImplantVN_Ke_Hoach_Tong_The_Demo_V1.md` §2). Không chia V0.x. Mốc nội bộ được phép, demo chỉ có một.
- Implant **một răng**. Hai ca đại diện: **R46** (ống thần kinh) và **R16** (xoang) hoặc ca tương đương. Thiếu ca phù hợp → không nói đã nghiệm thu đường đó.
- Decision Engine: ràng buộc cứng → tập Pareto → bác sĩ chọn. Không trọng số ẩn, không "phương án tốt nhất tuyệt đối".
- Expert Knowledge Base: lưu đề xuất AI, hiệu chỉnh (sửa gì, bao nhiêu, vì sao), kết quả theo dõi. **V1 chưa huấn luyện model từ dữ liệu này**; lưu ≠ đã học.
- Bác sĩ hiệu chỉnh được mọi bước quan trọng, và giao diện phải cho thấy bước nào có người sửa.
- Tận dụng tối đa mã nguồn mở, pretrained model, thuật toán GitHub (ghi license vào `THIRD_PARTY.md`).
- **Phát triển dựa trên đối chiếu song song kho BlueSkyResearch (`/Users/dinhphuhuy/Desktop/blue`) và kho mã nguồn mở (`~/Desktop/implant/opensource/`, 13 repo, Owner 08–11/12/2026):** BSR (211.352 hàm của 7 binary chuyên môn + database 14.2 GB + Anatomy + cấu hình `wizard.xml`/`models.xml`/13 `catalog_*.bsc`) là sàn chuẩn gốc; **đồng thời ngay cả khi BSR đã có lời giải, vẫn bắt buộc đọc mã nguồn thực tế trong `opensource/`** (`CrownBench`, `dentistry-implant-planner`, `Dental-CBCT-Viewer`, `DentCraft`, `ToothSeg`, `SlicerDentalSegmentator`, `SlicerAutomatedDentalTools`, `mouthtwin`...) để so tốc độ/độ ổn định/edge case hoặc tái dùng code đúng license. Có phương án VTK C++/OSS tối ưu hơn chứng minh bằng benchmark thì dùng bản tối ưu; không hơn hẳn thì viết sát BSR luôn và **chuyển giao trực tiếp vào đường chạy chính (`pipeline` + `Slicer UI`)**, không tự chế cách khác và không để `opt-in` rời rạc. Quy trình chuẩn tại `docs/knowledge/README.md`.
- Mục tiêu trước mắt: **kiểm thử nội bộ dưới giám sát chuyên gia implant**. Không làm thương mại hóa, gọi vốn, pháp lý ở giai đoạn này.
- **Không dùng prototype chưa kiểm chứng để quyết định phẫu thuật thật.**
- Chỉ số đánh giá engine: Top-1/Top-3 agreement, tỷ lệ vi phạm ràng buộc, tỷ lệ chấp nhận, mức hiệu chỉnh, thời gian lập kế hoạch. Đồng thuận giữa chuyên gia là mốc tham chiếu, không phải trần.
- Chưa tuyên bố tính mới trước khi khảo sát đối thủ xong (việc A7 nghiên cứu).

## 3. Con người và AI

| Ai | Vai | Quyền / giới hạn |
|---|---|---|
| **Huy** | AI Lead / Product Owner, điều phối Claude ↔ Gemini ↔ phòng khám | **Quyền quyết định tối cao** về mục tiêu, kiến trúc, lựa chọn thuật toán BSR/OSS, ưu tiên WP và xử lý bất đồng với Technical Lead |
| **Claude Opus (phiên chính)** | Chief Architect / Technical Lead | Kiến trúc, chia việc, interface + tiêu chí nghiệm thu, đánh giá nghiên cứu, review/audit thuật toán, kiểm thử độc lập, kiểm soát git và merge `main`. Không tự implement (ngoại lệ ghi `DECISIONS.md`) và **không được bác bỏ quyết định áp dụng BSR của Owner**. Xem `CLAUDE.md` |
| **Claude sub-agent & `Claude Pro` (`ivn_team`)** | Nghiên cứu BSR + implementation + audit | Haiku khảo sát diện rộng; Sonnet Research + `Claude Pro` (`team/R-*`) phân tích sâu BSR tới L3; Sonnet Dev + Reviewer code/audit trên worktree riêng. Theo `AGENTS.md` + `docs/knowledge/README.md` |
| **Codex (`codex2` qua `ivn_team`)** | Nối pipeline & audit khác hãng | Nối các WP Đợt 2 không trùng file (`wp/A11-01`, `team/A11-04`...) và chạy audit độc lập khác hãng trên bản clone sau các đợt merge an toàn/BSR lớn |
| **Gemini Ultra / Google Antigravity** (Neon, Carbon, Hydrogen, Orchestrator, sub-agent) | Implementation Team | Nghiên cứu/clone repo GitHub, implement, chạy song song, build/debug/test, tích hợp theo contract, bàn giao commit + test log. Xem `AGENTS.md`, `HANDOFF.md` |
| Bạn của Huy (nha sĩ) | Chuyên môn nha khoa, dữ liệu, kiểm thử ở phòng khám | Thời gian chưa cam kết |
| Chú của bạn (≈20 năm implant) | Đánh giá khi demo đạt | **Chưa cam kết, chưa nghiệm thu gì** |

Nhánh dispatcher cũ (Sol, Astra, cc, Fable) đã dừng từ 05/12; từ 10–11/12 dùng lại **`Claude Pro` (`pro`)** và **`Codex` (`codex2`)** qua `~/Desktop/implant/orchestrator-poc/ivn_team/` (mỗi acc 1 vai, không tự xoay tài khoản cùng hãng).

## 4. Máy và tài nguyên (chi tiết: `ENVIRONMENT.md`)

- **MacBook Pro M1 16 GB = máy phát triển:** Claude, Antigravity, code, git, unit test nhẹ, phantom synthetic. Không phải máy inference GPU chính; không tối ưu sản phẩm cho Apple Silicon.
- **Máy trạm Windows ở phòng khám = máy vận hành và kiểm thử chính:** Slicer, DentalSegmentator, CUDA nếu có, CBCT thật, registration, chuyên gia kiểm tra. **Cấu hình GPU/VRAM/RAM chưa xác nhận.**
- **Google Colab = GPU bổ sung** cho thử model/benchmark với dữ liệu public/synthetic. Hệ thống không được phụ thuộc Colab.
- Dữ liệu bệnh nhân thật chỉ ở máy phòng khám; không lên cloud, git, prompt, log.

## 5. Chiến lược dùng AI

Quyền Gemini Ultra có thể không lâu dài → **tối đa hóa khối lượng implementation ĐÃ KIỂM THỬ trong lúc còn Gemini**, không ưu tiên tiết kiệm quota Gemini. Làm trước phần khó, giá trị lâu dài (hình học, registration, Decision Engine, kho tri thức) để nếu mất Gemini thì Claude vẫn tiếp quản được từ repo. Không tạo code thừa, không làm lại việc đã xong, không để hai agent sửa cùng file, không đánh đổi tính đúng của hình học và số đo lấy tốc độ. Mọi thứ (code, test, tiến độ, kiến trúc, hướng dẫn tiếp quản) phải nằm trong repo, không chỉ trong chat.

## 6. Bản đồ tài liệu (file nào là chính thức)

| Chủ đề | File chính thức | Ghi chú |
|---|---|---|
| Ngữ cảnh, phạm vi, nguồn lực | `PROJECT_CONTEXT.md` | file này |
| Luật cho Technical Lead | `CLAUDE.md` | |
| Luật cho mọi coding agent | `AGENTS.md` | |
| Kiến trúc + hợp đồng module + đồ thị phụ thuộc | `docs/ARCHITECTURE.md` | |
| Quyết định đã chốt | `outputs/agent_mailbox/DECISIONS.md` | append-only |
| Trạng thái work package | `TASK_BOARD.md` | thay `docs/BOARD.md`, `docs/WORK_PACKAGES.md` |
| Quy trình Claude ↔ Gemini ↔ Windows | `HANDOFF.md` | |
| Prompt cho Antigravity | `ANTIGRAVITY_PROMPTS.md` | |
| Môi trường Mac / Windows / Colab | `ENVIRONMENT.md` | |
| Tiến độ thật, test, lỗi | `CURRENT_STATE.md` | |
| Thư việc chi tiết từng task | `outputs/agent_mailbox/to_neon/`, `to_carbon/` | mã I0xx, ánh xạ trong `TASK_BOARD.md` |
| Kế hoạch gốc, nghiên cứu, lịch sử | `docs/reference/` | nền, không phải chỉ thị |

Tài liệu lỗi thời (giữ để tra cứu, có dòng cảnh báo ở đầu): `GEMINI_START.md`, `docs/BOARD.md`, `docs/WORK_PACKAGES.md`, `docs/PLAN_60D.md` (bảng trạng thái), `outputs/agent_mailbox/PROJECT_BRIEF.md`, `LEAD_HANDOFF.md`, `QUEUE_SEED.md`. File `../NEON_ANTIGRAVITY_48H_COMPANY.md` ở thư mục cha là **dự án khác**, không áp dụng cho ImplantVN.
