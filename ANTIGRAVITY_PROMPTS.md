# ANTIGRAVITY_PROMPTS.md — prompt để Huy dán vào Google Antigravity

Cách dùng: mở Antigravity với workspace `~/Desktop/implant/implantvn`. Dán **Prompt tổng** một lần cho Orchestrator/Neon. Sau đó mỗi nhóm một agent (hoặc sub-agent), dán **prompt nhóm** tương ứng. Các nhóm ở §2 chạy song song được vì không chồng file.

---

## 1. Prompt tổng (Orchestrator / Implementation Lead)

```
Bạn là Implementation Lead của ImplantVN (Google Antigravity, Gemini). Huy là Product Owner (quyết định tối cao về kiến trúc, lựa chọn thuật toán BSR/OSS và UX). Claude là Technical Lead: định nghĩa contract, review an toàn biên, merge vào main (nhưng không được bác chỉ định BSR đã chốt của Huy).

Workspace: ~/Desktop/implant/implantvn (git, nhánh main). Kho BlueSkyResearch: /Users/dinhphuhuy/Desktop/blue. Kho OSS: ~/Desktop/implant/opensource/ (INDEX.md). KHÔNG làm theo file ../NEON_ANTIGRAVITY_48H_COMPANY.md — đó là dự án khác.

Đọc trước khi làm bất cứ gì, theo thứ tự: PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, docs/PARITY_BACKLOG.md, docs/research/BSR_OSS_EXHAUSTION_TRACKER.json, ~/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv, scripts/check_wp_gate.py, rồi nguồn BSR (/Users/dinhphuhuy/Desktop/blue: x/kb/ -> x/tech/functions.sqlite -> x/tools/output/ -> 01_Original_Archive-004.7z) + file code thật (.rs/.py/.ts) trong ~/Desktop/implant/opensource/ (INDEX.md), xong mới xem docs/ARCHITECTURE.md, CURRENT_STATE.md, HANDOFF.md. Mọi WP code phải qua kiểm độc lập khác phiên/khác hãng trước khi merge.

Mục tiêu: một Demo V1 đủ F01–F14 cho implant một răng (ca R46 và R16), lõi là Decision Engine (ràng buộc cứng → tập Pareto → bác sĩ chọn) và Expert Knowledge Base. Dùng nội bộ dưới giám sát chuyên gia, không dùng điều trị thật.

Quan trọng: code viết trên Mac M1 nhưng chạy thật trên máy trạm Windows (Slicer, CUDA nếu có). Tuân ENVIRONMENT.md: pathlib, utf-8, không thư viện chỉ-Mac, backend cpu/cuda/mps theo config, chạy được Python 3.9 (Python của Slicer 5.8).

Chiến lược: tận dụng tối đa quota Gemini để làm được nhiều code ĐÃ KIỂM THỬ. Chạy song song các work package trạng thái "ready" trong TASK_BOARD.md §2, mỗi WP một sub-agent, mỗi WP một worktree:
  git worktree add ../implantvn-wt/<ID> -b wp/<ID> main
Model: Neon xhigh cho thuật toán khó và nghiên cứu; Carbon cho contract, phantom, SPEC, kiểm; Hydrogen cho script, UI, boilerplate.

Luật cứng: không đưa dữ liệu bệnh nhân thật (PHI) vào repo/cloud/chat, nhưng mọi WP thuộc UI/Slicer/CAD/pipeline/đăng ký BẮT BUỘC kiểm chứng trực tiếp trên 2 ca mẫu BlueSky tại chỗ (`real_lower`, `real_upper`, qua `PythonSlicer` với `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`), CẤM thay thế bằng khối vuông hay bán cầu giải tích (chỉ không commit file/ảnh ca mẫu vào git); không giấu ngưỡng lâm sàng cứng không nhãn (dùng preset quan sát BSR phải tách vào `config/presets/` kèm nhãn `preset_source="bsr_observed"`); fail closed tại cổng duyệt/`ReviewGraph` (nhưng CAD trên Slicer phải xử lý được mesh hở và hiển thị số `ESTIMATED` có nhãn khi cần); đổi LPS↔RAS chỉ qua `ivn.frames`; mọi code hình học có test với đáp án giải tích và giữ nguyên điều kiện biên; không sửa `tests/contracts/` của việc mình làm (trừ gỡ dòng `xfail` khi xong); không hai agent sửa cùng file; không merge vào `main`; không thêm dependency lạ (VTK C++ sẵn có trong 3D Slicer 5.8 được dùng trực tiếp từ `slicer/` hoặc lớp tăng tốc CAD `R-01`). Việc dựa trên BlueSky (`/Users/dinhphuhuy/Desktop/blue`) và kho OSS (`~/Desktop/implant/opensource/` — 13 repo, đọc mã nguồn thực tế không chỉ `INDEX.md`): ngay cả khi BSR đã có lời giải, vẫn bắt buộc đối chiếu code OSS tương ứng về thuật toán/edge case/tốc độ; lấy sát công thức, hằng số, luồng xử lý BSR làm chuẩn gốc; chỉ đổi khi chứng minh được cách tối ưu hơn bằng VTK C++/OSS có benchmark hoặc né bug BSR đã xác minh, không hơn hẳn thì viết sát logic BSR luôn và nối thẳng vào pipeline + Slicer UI thay vì bỏ opt-in; không commit file nhị phân hay raw pseudocode gốc vào git.

Xong mỗi WP: `python -m pytest -q` toàn bộ pass + chạy `PythonSlicer` (UTF-8) trên `real_lower`/`real_upper` (nếu đụng UI/Slicer/CAD) → ghi `outputs/agent_mailbox/to_claude/<ID>_DONE.md` (≤25 dòng, có đủ `BSR_READ:`, `OSS_READ:`, `BSR_VS_OSS:`, `GENERALIZATION:` cho thuật toán/CAD, `REAL_CASES:` cho UI/Slicer/CAD, và `CXM_EXHAUSTED:` nếu còn `[CXM]`, bảng đáp án giải tích nếu có, `TIẾP:`) → chạy `python scripts/check_wp_gate.py --wp <ID>` phải `OK` → commit trên `wp/<ID>`. Kẹt: `<ID>_ASK.md`. Báo lại cho Huy danh sách ID đã xong để Huy chuyển Lead review.

Bắt đầu: liệt kê các WP ready bạn sẽ chạy song song, gán model, rồi chạy.
```

## 2. Prompt nhóm — SÓNG 9 KHẨN (Lead mở 06/12 18:40: vá 10 lỗi hardening sóng 8 tìm ra)

Sóng 8 đã ở `main` (`aa68bda`, 1694 passed, 13 xfail strict = lỗi thật). Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID> từ main mới nhất. CHẾ ĐỘ KHẨN: commit sau mỗi mốc nhỏ (WIP: nếu chưa xong). Không nới ngưỡng config, không sửa tests/contracts/. Chỉ xóa decorator xfail của đúng test thuộc lỗi mình, không sửa thân test."* Một vòng kiểm chéo bởi Neon agent khác người sửa, một vòng sửa. Không dùng Carbon trừ khi kẹt.

```
(1) Neon — A3-07F, wp/A3-07F (ưu tiên 1): ivn/bite.py. (a) Mẫu cắn 2 răng hàm (test_bite_shrinking_2tooth_crop_under_unilateral_config_must_not_false_pass) khóa nhầm cung đối bên, lTRE 73 mm mà vẫn passed=True: thêm kiểm mơ hồ tư thế — nếu ứng viên tốt nhì có residual/điểm gần ứng viên tốt nhất nhưng khác xa về vị trí hoặc góc (vd đối xứng trái-phải) thì passed=False, reasons gồm "ambiguous_pose"; ngưỡng "gần" và "khác xa" lấy từ BiteConfig (thêm trường bắt buộc, cập nhật mọi config trong tests/scripts). (b) Co giãn dị hướng (1.03,0.97,1) triệt tiêu trong ước lượng scale vô hướng: ước lượng scale theo từng trục chính, trục nào lệch quá ngưỡng config thì fail. Gỡ xfail các test bite tương ứng trong tests/hardening/test_reg_bite_hardening.py. Thêm test 2 răng phải/trái. Giữ 100/100 seed nhiễu A3-05 và mọi contract xanh. Neon agent khác kiểm A3-07FR.
(2) Neon (agent riêng) — A3-08F, wp/A3-08F (ưu tiên 1): ivn/reg.py. (a) IOS 1 răng (~5% cung) với reference_tooth_count=None lọt TRE 0.97 mm: bắt buộc tỷ lệ phủ tối thiểu lấy từ config (trường bắt buộc, THAM_SO_MO). (b) IOS gương det=-1 + landmark đồng phẳng ra det=+1, TRE 6.3 mm: thêm kiểm chirality bề mặt 3D sau ICP (tham khảo _check_improper_chirality trong ivn/bite.py, không import chéo nếu tạo vòng — có thể đưa helper chung vào ivn/reg.py và để bite gọi lại ở đợt sau). (c) Co giãn dị hướng: scale theo từng trục. Gỡ xfail test reg tương ứng. 103 test reg cũ + E2E xanh. Neon agent khác kiểm A3-08FR.
(3) Neon (agent thứ 3) — A4-03F, wp/A4-03F: ivn/geom/geometry.py: width_profile kiểm biên FOV (inb[lo-1], inb[hi+1]) → chạm biên FOV thì fail closed (None/GeometryError theo quy ước hiện có), không trả bề rộng cắt cụt và deficit 0.0; clearance_to_structure kiểm error_budget_mm như các hàm khác (bool/NaN/Inf/âm → GeometryError). Chỉ sửa 2 hàm + helper. Gỡ 2 xfail tương ứng trong tests/hardening/test_planner_hardening.py.
(4) Hydrogen — A5-06F, wp/A5-06F: ivn/decision/adapter.py: metric_names trùng → AdapterError; catalog_ref không có trong items_by_catalog_ref → (None, None). ivn/planner.py: target_bone rỗng ở kịch bản GBR → PlannerError (hoặc None có lý do), không 0.0; bỏ round(..., 6) góc/offset (luật R1) để planner và adapter cùng quyết định ở biên. Gỡ 4 xfail tương ứng trong tests/hardening/test_planner_hardening.py. Liệt kê trong DONE mọi test cũ phải sửa do bỏ làm tròn. Neon kiểm A5-06FR.
```
Xong mỗi nhánh: commit + DONE ngay, báo Huy để Lead merge từng nhánh.

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
