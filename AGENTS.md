# AGENTS.md — Luật cho mọi AI agent làm việc trong repo ImplantVN

> Đọc theo thứ tự TRƯỚC khi viết dòng code đầu tiên: `PROJECT_CONTEXT.md` → file này → `ENVIRONMENT.md` → `docs/PARITY_BACKLOG.md` → `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json` → `scripts/check_wp_gate.py` → nguồn đối chiếu BSR (`/Users/dinhphuhuy/Desktop/blue`) + mã nguồn thật trong `~/Desktop/implant/opensource/` (`INDEX.md`) → `docs/ARCHITECTURE.md` / `CURRENT_STATE.md` → thư việc của mình. Vi phạm mục "Luật cứng" hoặc rớt `check_wp_gate.py` → Technical Lead từ chối/revert, không thương lượng.
> Dự án: prototype nội bộ hỗ trợ lập kế hoạch implant một răng, dùng dưới giám sát của chuyên gia. **Không dùng điều trị thật.**

## 1. Vai trò

| Vai | Ai | Quyền | Không được |
|---|---|---|---|
| **Technical Lead** | Claude (`CLAUDE.md`) | Kiến trúc, chia việc, tiêu chí nghiệm thu, kiểm khác hãng, merge vào `main`, sở hữu `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, `tests/contracts/` | Tự duyệt artifact lâm sàng |
| **Implementation** | Claude sub-agent Sonnet (Dev) từ 08/12/2026; **Codex (`codex2` qua `ivn_team`, nối pipeline Đợt 2)**; Gemini / Antigravity khi Owner mở | Làm đúng WP được giao trong worktree riêng (`wp/<ID>` hoặc `team/<ID>`), commit trên nhánh riêng | Merge vào `main`; push; sửa contract của việc mình đang làm |
| **Research / Review** | Claude sub-agent Haiku, Sonnet Research, **`Claude Pro` (`ivn_team`, đào L3 BSR)**, Sonnet Reviewer, **`Codex` (audit khác hãng trên clone)** | Đọc trực tiếp dữ liệu gốc BSR; xuất dossier L3; audit + probe giải tích + kiểm khác hãng | Commit binary/raw pseudocode hoặc asset thô của BlueSky vào git repo (xem `docs/knowledge/README.md` mục B) |
| **Agent (dispatcher, tùy chọn)** | Neon, Carbon chạy headless qua `agy -p` (chưa từng chạy) | Làm đúng 1 việc trong hàng đợi, chỉ sửa file trong phạm vi | Chạy lệnh git ghi (dispatcher dùng thư mục chung); đụng file ngoài phạm vi |
| **Product / điều phối** | Huy | Quyết mục tiêu, kiến trúc, lựa chọn thuật toán BSR/OSS, ưu tiên WP, smoke test trên máy trạm; **quyết định của Huy thắng tuyệt đối khi bất đồng với Technical Lead** | — |
| **Clinical tester** | Bác sĩ (bạn của Huy) | Chạy ca trên máy trạm, đo tay đối chiếu, duyệt mask/kế hoạch | — |
| **Clinical validator** | Chuyên gia implant | Kiểm định khi demo đạt yêu cầu, ký ngưỡng lâm sàng | — |

## 2. Luật cứng

1. **Không dữ liệu bệnh nhân (PHI) trong agent, Colab, cloud, chat; NHƯNG 2 ca mẫu BlueSky (`real_lower`, `real_upper`) là kiểm thử BẮT BUỘC tại chỗ.** Dữ liệu bệnh nhân thật của phòng khám tuyệt đối không đưa vào repo, cloud, chat hay test. Riêng **2 bộ ca mẫu BlueSky tại chỗ (`real_lower`, `real_upper`, nạp qua `IMPLANTVN_DEMO_BUNDLE_DIR`)** là tài liệu kiểm chứng kỹ thuật nội bộ bắt buộc cho mọi WP thuộc UI, Slicer, pipeline, đăng ký, CAD và xuất máng — **CẤM viện cớ luật "public/synthetic" để né chạy 2 ca này hoặc thay bằng khối vuông / bán cầu giải tích** rồi báo xong. Vẫn cấm commit binary, dữ liệu gốc hay ảnh chụp ca mẫu vào git PR hoặc gửi lên cloud/chat.
2. **Một frame chuẩn: `CBCT_LPS`, đơn vị mm.** Đổi LPS↔RAS chỉ qua `ivn.frames`. Cấm `* -1` lên tọa độ ở bất kỳ chỗ nào khác. Mọi transform phải qua `frames.assert_rigid`.
3. **Không merge nếu `pytest` có test fail.** Mọi module có hình học phải có test phantom với **đáp án giải tích**, không chỉ test "chạy không lỗi".
4. **Agent viết code không viết acceptance test cho chính nó.** Contract test do Technical Lead viết (hoặc do một agent khác model viết và Technical Lead duyệt). Sub-agent được thêm unit test riêng, nhưng không được sửa hay xóa contract test.
5. **Fail closed ở cổng quyết định, chạy được ở lớp CAD/Slicer.** Không tính được ở cổng an toàn / `ReviewGraph` thì raise hoặc trả `null`, **không bao giờ trả 0 hay "an toàn"**. Tuy nhiên ở lớp xử lý CAD/hiển thị trên ca thật, phải bổ sung tiền xử lý hợp lệ (ví dụ cắt ROI & đóng lưới IOS hở trước khi dựng máng) và cho phép hiển thị giá trị ước lượng (`ESTIMATED`) có nhãn cảnh báo rõ ràng, tránh khóa chết toàn bộ quy trình.
6. **Minh bạch ngưỡng & preset quan sát BSR.** Không giấu ngưỡng lâm sàng cứng không rõ nguồn trong logic code; các tham số thực nghiệm/quan sát từ BSR (`offset`, `lip`, `wall`, `cement_spacer`, validation...) được phép cấu hình tập trung tại `config/presets/` (gắn nhãn `preset_source="bsr_observed"` và yêu cầu bác sĩ xác nhận trước khi `approved`) để hệ thống chạy thông suốt thay vì bắt nhập tay mọi trường.
7. **AI/agent không bao giờ chuyển artifact sang `approved`.** Code `ivn.review` đã chặn việc này.
8. **Chữ do LLM sinh vào báo cáo phải qua `ivn.report_guard`.** Số không có trong case JSON → dùng văn mẫu.
9. **Không thêm dependency lạ; tận dụng VTK C++ sẵn có của Slicer.** Mọi thư viện bên ngoài phải ghi vào `THIRD_PARTY.md` (tên, version/commit, license code, license weights/data). Riêng **VTK C++ và các thành phần sẵn có bên trong runtime 3D Slicer 5.8** được phép gọi trực tiếp từ `slicer/` hoặc lớp tăng tốc CAD (`R-01`) mà không phải viết lại thuật toán chậm bằng Python thuần.
10. **Chạy được trên Windows** (máy trạm) và macOS (dev): dùng `pathlib`, không hardcode `/`, không shell-only script.
11. **WP dùng song song BlueSkyResearch (`/Users/dinhphuhuy/Desktop/blue`) & OSS (`/Users/dinhphuhuy/Desktop/implant/opensource/`):** Khai thác triệt để cả hai kho: BSR (`x/kb/`, `x/tech/functions.sqlite`, `x/tools/output/`, `01_Original_Archive-004.7z` configs/wizard/models) **VÀ mã nguồn thực tế trong 13 repo ở `~/Desktop/implant/opensource/`** (không chỉ đọc tóm tắt `INDEX.md`). **Ngay cả khi BSR đã có lời giải**, vẫn bắt buộc đối chiếu code OSS tương ứng (thuật toán, edge case, tốc độ, kiểm định). **Lấy sát logic & công thức BSR làm sàn tối thiểu**: dừng 1 nhịp kiểm xem có cách tối ưu hơn rõ rệt bằng VTK C++/OSS đo được (hoặc tránh bug BSR đã xác minh) không; nếu không chứng minh được hơn hẳn thì viết sát logic BSR luôn và nối thẳng vào **đường chạy chính (`pipeline` + `Slicer UI`)** thay vì để `opt-in`/tự chế lại. Không commit binary gốc hay raw pseudocode vào git; chi tiết ở `docs/knowledge/README.md` và `~/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv`.

## 3. Quy trình một việc (worktree, Owner 05/12)

1. Lấy WP trạng thái `ready` trong `TASK_BOARD.md`. Tạo worktree riêng: `git worktree add ../implantvn-wt/<ID> -b wp/<ID> main`.
2. Chỉ sửa file trong cột "File" của WP. Commit trên nhánh `wp/<ID>` (được phép). **Không merge/rebase `main`, không push, không đụng nhánh agent khác.**
3. `python -m pytest -q` toàn bộ pass. Gỡ dòng xfail contract của chính WP nếu thư cho phép.
4. Ghi `outputs/agent_mailbox/to_claude/<ID>_DONE.md` (≤25 dòng) kèm đủ các trường bắt buộc tương ứng loại file sửa (`BSR_READ:`, `OSS_READ:`, `BSR_VS_OSS:`, `GENERALIZATION:` cho thuật toán/CAD, `REAL_CASES:` cho UI/Slicer/CAD, `TRACKER_IDS:` + cập nhật `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json` nếu là `R-*`, và `CXM_EXHAUSTED:` nếu còn `[CXM]`) rồi chạy `python scripts/check_wp_gate.py --wp <ID>` PASS trước khi commit; báo Huy. (Các file thuần hạ tầng như `cost.py`, `review.py`, `report_guard.py`, `case_store.py`, `schema/` được miễn `BSR_READ`/`REAL_CASES`.)
5. Module không lõi: Carbon kiểm sơ bộ. Code lõi (`geom`, `frames`, `reg`, `decision`, `knowledge`, planner, sinus): Lead kiểm từng dòng. Lead merge. Đụng `geom`/`reg`/`frames` → còn phải xác nhận trên máy trạm trước khi coi là xong ca thật.
6. Cross-platform: tuân `ENVIRONMENT.md` §2 (code viết trên Mac, chạy thật trên Windows).

## 4. Đầu ra WP phải có
- Code + test pass (dán output `pytest -q`; nếu chạy trong worktree dùng `.venv` chung phải kèm bằng chứng `import ivn` trỏ đúng worktree hiện tại).
- Số liệu quy trình: Lead lấy từ `outputs/agent_mailbox/tools/metrics.py` + ghi `docs/metrics.csv` (agent không sửa file này).
- Nếu đụng hình học / thuật toán / dung sai: bảng "đáp án giải tích vs đo được", chứng minh không nới điều kiện biên (`G1–G3`), và bắt buộc điền `BSR_READ:`, `OSS_READ:`, `BSR_VS_OSS:` (kèm `GENERALIZATION:` với test biên/đa pose ngoài 2 ca mẫu để chống overfit), liệt kê **địa chỉ BSR + đường dẫn file thật** trong `/Users/dinhphuhuy/Desktop/blue` (đủ 3 tầng `x/tech/functions.sqlite`, `x/tools/output/`, `01_Original_Archive-004.7z`) và `~/Desktop/implant/opensource/` (.rs/.py/.ts, không chỉ `INDEX.md`). Nếu còn `[CXM]`, bắt buộc có `CXM_EXHAUSTED:` chứng minh đã truy đủ 3 tầng BSR + OSS (cấm viết "không đọc thêm được").
- Nếu đụng UI / Slicer / pose / state / CAD: bắt buộc điền `REAL_CASES:` với kết quả chạy bằng **`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` + `PythonSlicer`** (luồng liên hoàn UI nếu sửa UI/state, hoặc bench/module check của phân hệ đó nếu chỉ sửa CAD backend) trên cả **`real_lower` và `real_upper`** (không chấp nhận chỉ pass Qt/MRML mock hoặc bán cầu giải tích). Chạy `python scripts/check_wp_gate.py --wp <ID>` phải đạt `OK`.
- Ghi rõ mức kiểm chứng: **synthetic** vs **chạy trên 2 ca mẫu `real_lower`/`real_upper` trong Slicer thật** vs **đã nghiệm thu lâm sàng (máy trạm, ngày, bác sĩ xác nhận)**. Không đánh đồng các mức này.
