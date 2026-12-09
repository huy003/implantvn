# Knowledge base kỹ thuật (tích lũy theo work package)

Mỗi WP dùng kho BlueSkyResearch (BSR) ghi một file `docs/knowledge/<WP-ID>.md`. Đây là "Technical Encyclopedia" mọc ra từ quá trình phát triển, không phải dự án riêng.

## Mục tiêu nghiên cứu (Owner, 09/12/2026 — thay quy tắc cũ cùng mục)
BSR được xây để học **lời giải kỹ thuật BlueSky Plan đã dùng** cho từng bài toán implant: công thức, thuật toán, heuristic, hàm mục tiêu và phương pháp tối ưu, cấu trúc dữ liệu, luồng xử lý, tiền/hậu xử lý, điều kiện biên, tương tác module. **Không phải bản đồ tính năng.**
Trình tự mỗi bài toán: (1) lần theo logic BSR (pseudocode, hàm con, call graph, xrefs, hằng số, assembly/P-code khi cần) tới mức công thức/hằng số (thang L0–L4 ở `~/Desktop/blue/x/kb/RESEARCH_STANDARD.md`); (2) đối chiếu tài liệu khoa học/OSS để xác minh và cải tiến; (3) triển khai độc lập trong ImplantVN. Phương pháp BSR tốt thì dùng phương pháp đó (không phát minh lại); có điểm yếu thì cải tiến có bằng chứng; chỉ thiết kế khác khi có lý do kỹ thuật ghi rõ; chưa hiểu thì ghi "chưa xác minh" và tiếp tục nghiên cứu. Không bỏ thuật toán quan trọng vì khó phân tích; gặp trở ngại thì báo Owner.

## Quy trình Integrated R&D (Owner, 10/12/2026 — một quy trình liên tục, không tách dự án)
Với từng cụm thuật toán implant: (1) Haiku truy xuất dữ liệu BSR; (2) Sonnet Research phân tích tới L3–L4; (3) đối chiếu ngay với code, kiến trúc, tiến độ ImplantVN; (4) ImplantVN đã giải tốt → giữ nguyên; (5) kiến thức mới có lợi → cải tiến ngay; (6) ImplantVN thiếu → triển khai độc lập ngay khi đủ bằng chứng kỹ thuật và cơ sở sử dụng hợp lệ; (7) audit, test, benchmark, merge, cập nhật knowledge base.
Không đợi nghiên cứu xong toàn bộ mới code; WP thông thường không cần Owner duyệt từng cái. **Không viết lại code chỉ vì vừa phát hiện thuật toán mới**: phải đối chiếu với implementation hiện tại và nêu lợi ích (số đo/benchmark) trước khi sửa. Không tự thiết kế lại từ đầu khi chưa nghiên cứu đủ sâu phương pháp hiện hữu.

**Kho mã nguồn mở (Owner 10/12/2026):** `~/Desktop/implant/opensource/` (13 repo, index `~/Desktop/implant/opensource/INDEX.md`). Với mỗi chức năng: (1) lời giải BSR; (2) đọc **mã nguồn thực tế** của repo OSS tương ứng (không chỉ INDEX.md); (3) đối chiếu ImplantVN; (4) chọn giải pháp tốt nhất theo bằng chứng, khả năng tích hợp, benchmark; (5) tái sử dụng code/thư viện khi giấy phép cho phép thay vì viết lại không cần thiết; (6) implementation, test, audit, merge như trên. Trọng tâm: Slicer-FSP và Dental-CBCT-Viewer (DenCT: `guideBuilder.ts`, `guideValidate.ts`) cho surgical guide; SlicerAutomatedDentalTools/AREG_IOSCBCT cho registration; SlicerDentalSegmentator, ToothSeg cho segmentation; DentCraft, CrownBench cho phục hình. Không bỏ BSR để chuyển hẳn sang GitHub.
Giấy phép: MIT/Apache-2.0/BSD (vd. DenCT, DentCraft, ToothSeg, SlicerDentalSegmentator, dentistry-implant-planner code, SlicerAutomatedDentalTools) → được tái dùng code, ghi tên, commit, license vào `THIRD_PARTY.md` và giữ header/NOTICE. Repo **không có file LICENSE** (Slicer-FSP chỉ ghi Apache-2.0 trong README; CrownBench, mouthtwin UNSPECIFIED; Dental-Segment, DENTEX) hoặc weights/dataset **NC/SA** → chỉ tham khảo thuật toán bằng lời/toán học, không chép code/weights; muốn dùng code phải báo Owner quyết. Dependency mới phải tương thích Python 3.9/Slicer, Windows, không cần GPU bắt buộc.

## Giới hạn thực sự áp dụng (phân loại)
**A. Giới hạn nghiên cứu:** không có giới hạn về độ sâu hay loại dữ liệu trong phạm vi implant (+ module phụ thuộc). Mọi agent (Haiku, Sonnet Research, Sonnet Development, Sonnet Reviewer, Opus) được đọc trực tiếp dữ liệu gốc BSR. Ortho/máng nhai: backlog theo quyết định Owner, giữ nguyên dữ liệu. Không loại thuật toán vì tên class/hàm không khớp từ khóa: phải rà symbols, call graph, xrefs, dependency (kể cả thư viện bên thứ ba được gọi từ luồng implant và các binary chuyên ngành như BSP_CAD.dll). Cập nhật coverage sau mỗi WP. Phạm vi binary: BlueSkyPlan.exe, BSP_CAD.dll, Splint.exe, BSPWorker.exe, XNavExport.exe, NavidentExport.exe, MininavidentExport.exe, BlueSkyLauncher.exe và file cấu hình/tài nguyên trong Original Archive (chỉ mô tả, không đưa vào sản phẩm). Kỹ thuật: pseudocode, assembly/P-code, PE exports, RTTI/vtable, datatype/struct layout/field offset, call graph/xrefs, cấu hình. Chỉ dùng kết luận đã kiểm chứng làm căn cứ đổi code; probe L4 khi khả thi; benchmark ImplantVN trước/sau khác với benchmark trực tiếp hành vi BlueSky, ghi rõ loại.
**B. Giới hạn triển khai (sở hữu trí tuệ, bắt buộc):**
1. Không chép pseudocode/assembly/chuỗi/tên biến nội bộ của BSR vào repo hay vào code; tài liệu mô tả thuật toán bằng lời và ký hiệu toán học, trích dẫn bằng `module!địa_chỉ`/tên class. Code ImplantVN viết độc lập từ mô tả đó.
2. Không đưa vào sản phẩm tài sản của BlueSky: model weights, dữ liệu, mesh, catalog, tài nguyên. Không commit dữ liệu BSR vào repo.
3. Pseudocode Ghidra ≠ mã nguồn gốc: ghi rõ mức xác minh, đối chiếu assembly/P-code khi nghi Ghidra rút gọn.
4. Hằng số thuật toán (không lâm sàng) học từ BSR được dùng khi đã giải mã ý nghĩa + đơn vị + địa chỉ nguồn; hằng số chưa giải thích được ghi là chưa xác minh, không dùng.
**C. Giới hạn an toàn lâm sàng của dự án (không phải giới hạn nghiên cứu):** ngưỡng lâm sàng (khoảng cách tới ống/xoang, ngưỡng góc…) không được làm mặc định trong code (`AGENTS.md` luật 6) — kể cả khi lấy từ BSR; giá trị BSR được ghi vào tài liệu như "giá trị quan sát" để người duyệt tham khảo. Không tuyên bố an toàn lâm sàng; không tuyên bố ImplantVN tốt/an toàn hơn BlueSky khi chưa có benchmark đối chiếu.
**D. Pháp lý (Owner quyết):** EULA BlueSky Plan có thể cấm dịch ngược; Owner đã chấp nhận rủi ro cho nghiên cứu nội bộ (PROJECT_CONTEXT: giai đoạn kiểm thử nội bộ, chưa thương mại hóa). Phân phối/thương mại hóa sau này cần Owner đánh giá lại; agent báo, không tự quyết.

## Quy tắc nguồn gốc (để chứng minh triển khai độc lập)
1. Mỗi quyết định thiết kế ghi: phương pháp BSR đã xác minh (`module!địa_chỉ`, mức L), nguồn khoa học/OSS đối chiếu (DOI/link đã kiểm), chọn/cải tiến/không chọn và vì sao.
2. Dossier nghiên cứu nằm ngoài repo (`~/Desktop/blue/x/kb/`); repo chỉ giữ tóm tắt bằng lời trong `docs/knowledge/<WP>.md`.

## Khoảng trống K1–K14 (làm theo quy tắc cũ; giữ nguyên các WP, rà lại khi có căn cứ kỹ thuật)
Các file K1–K14 được viết khi quy tắc còn là "căn cứ chính là tài liệu khoa học; BSR chỉ là bằng chứng hướng X". Câu như "chỉ để học nguyên lý; không lấy giá trị/mã" (`K10.md:9`), "không truy vấn thêm" (`K1.md:9`), "không dùng ngưỡng nào từ BSR" (`K2.md:31`, đúng với luật ngưỡng lâm sàng mục C, nhưng không cấm học hằng số thuật toán) phản ánh quy tắc cũ, không còn là chỉ thị. Phương pháp BSR chưa tới L3 ở: auto-placement/VNS (K6), spline + tube + khoảng cách ống (K2, K10), kiểm vi phạm `0x1405eb930` (K4), registration RANSAC/refine/ICP (K13), segmentation tiền/hậu xử lý (K8), mesh (K9), guide (K3), DICOM (K1), báo cáo (K14). Nghiên cứu sâu R-A (auto-placement), R-B (registration + khoảng cách ống) đang chạy; mỗi kết quả L3 sẽ được đối chiếu với implementation đã merge và mở WP cải tiến nếu có lý do.

## Khuôn mỗi file WP (trả lời 7 câu nghiệm thu)
1. ImplantVN trước đây giải quyết thế nào?
2. BSR giải bài toán thế nào? (địa chỉ, mức L0–L4, công thức/thuật toán/hằng số đã xác minh, phần còn giả thuyết — mô tả bằng lời/toán học)
3. Phương pháp áp dụng (của BSR, cải tiến hay khác — lý do) + đối chiếu khoa học/OSS
4. Implementation đã đổi/bổ sung (file, hàm)
5. Trước/sau (số đo, test; benchmark đối chiếu với hành vi BSR khi có)
6. Bằng chứng (lệnh pytest, đáp án giải tích, benchmark)
7. Giới hạn/rủi ro; phát hiện BSR không áp dụng + lý do

Kho BSR trên Mac: `~/Desktop/blue/x/tech/functions.sqlite` (giải nén từ `05_Technical_Database.7z`), công cụ `~/Desktop/blue/x/tools/scripts/research_query.py`. Không commit dữ liệu BSR vào repo.
