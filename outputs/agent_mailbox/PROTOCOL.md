# PROTOCOL — cách làm việc của đội agent ImplantVN

Kế thừa quy trình đội agent GXT (04/12/2026). Đọc cùng `PROJECT_BRIEF.md`, `DECISIONS.md`, `ARCHITECT_TASK.md`, `/AGENTS.md`.

## Định tuyến model (04/12: dồn tối đa cho Gemini Neon/Carbon)

Nguyên tắc: **Gemini viết code, cc ra đề.** Contract test + phantom có đáp án giải tích do cc (Claude Code) viết; Gemini implement cho tới khi pass. Người ra đề khác hãng người làm bài.

| Loại việc | Làm | Kiểm |
|---|---|---|
| Module khối lượng có contract (cost, mesh_qc, case_store, schema, report, export, form) | **Neon** (nhiều phiên song song) | **Carbon 100%**; Astra/cc lấy mẫu ~1/3 việc, **100% nếu đụng tiền hoặc đơn vị đo** |
| UI Slicer extension | **Neon** | Carbon + bác sĩ thao tác thử |
| Code lõi: registration, planner, mở rộng geom (implement theo contract của cc) | **Carbon** | **cc + Astra, cả hai, 100%** trước khi merge |
| Contract test + phantom có đáp án; sửa `ivn/frames.py` | **cc** | Carbon |
| SPEC, luật chấm, đọc nguồn kỹ thuật/y khoa | **Carbon** | Sol |
| Nghiên cứu repo/API (đọc code GitHub, viết ghi chú port) | **Neon** | Carbon lấy mẫu |
| Chạy script, đo, benchmark | **Carbon** | phiên Carbon khác hoặc Sol |
| Phân xử, review cuối | Lead; khi cần mời Astra/Fable làm độc lập | — |
| Dự phòng khi tài khoản Gemini bị chặn | cc (code), Sol (spec), Sonnet (việc nhẹ) — luôn đặt cuối `prefer` | — |

Bài học GXT vẫn áp dụng: Gemini kiểm Gemini dễ trượt cùng kiểu → Carbon review Neon là lớp 1, không thay được lớp khác hãng ở code lõi và chỗ đụng tiền/đơn vị. Sonnet không làm code lõi.

## Luật chất lượng
1. Người làm ≠ người kiểm, **khác hãng**.
2. Không bịa số. Ngưỡng không nguồn → `THAM_SO_MO`, chỉ đo, không chặn. Trích dẫn y khoa/kỹ thuật phải có `file:dòng` hoặc URL.
3. Khóa trước khi nhìn: contract test, đáp án phantom, ngưỡng đạt/trượt băm sha256 và ghi `DECISIONS.md` **trước** khi chạy lên dữ liệu ca thật.
4. Nhìn rồi sửa = một trial mới, ghi `trials.jsonl`, in cả số cũ và mới.
5. Ca thật dùng để báo cáo, không dùng để chỉnh tham số rồi báo cáo lại trên chính ca đó.
6. Thiếu → ghi `KHÔNG ĐỦ`; không nới luật để ra kết quả; không kết luận vượt bằng chứng. Synthetic ≠ lâm sàng.
7. Phạm vi đóng băng: chỉ ghi vào file mà dòng của việc trong `ARCHITECT_TASK.md` cho phép. Thiếu dòng → dừng, ghi ASK.
8. Thư DONE ≤ 15 dòng, có lệnh kiểm lại được (`pytest ...`), kết thúc bằng `TIẾP: <ai> làm <gì>`.

## Hỏi nhau
- Kẹt → ghi `to_claude/<VIỆC>_ASK.md` (hoặc `to_<agent>/` nếu hỏi đích danh), nêu câu hỏi đóng, phương án mặc định nếu không ai trả lời.
- Không chờ Owner chuyển tin. Owner chỉ được hỏi về: tải file, tốn tiền, dữ liệu ca thật, đổi luật cứng.

## Đầu ra mỗi việc code
Không branch, không lệnh git ghi (dùng chung thư mục làm việc với các agent khác). Chỉ sửa file trong phạm vi. Thư DONE có output `pytest -q`, danh sách file đã sửa, dependency cần thêm (Lead thêm). Đụng hình học → bảng "đáp án giải tích vs đo được". Lead commit sau khi việc kiểm PASS; số liệu quy trình lấy từ `tools/metrics.py`.

## Vận hành
- **Không chạy hai dispatcher cùng lúc** (GXT và ImplantVN dùng chung tài khoản Gemini/Codex/Claude → giành quota, Gemini dễ bị khoá tốc độ). Chạy xen kẽ, hoặc giảm số phiên Gemini (neon2/3, carbon2/3 → `enabled:false`) ở một bên. `run_team.sh` tự chặn nếu đã có dispatcher khác.
- Lệnh agent trong `tools/agents.json` giữ đúng bản đã chạy được ở GXT: Sol/Astra qua codex trong ChatGPT.app (bản npm không có model 6.2); Gemini qua `script -q /dev/null agy -p ...` (Gemini CLI đã bị cắt cho tài khoản cá nhân). Không sửa theo tài liệu.
