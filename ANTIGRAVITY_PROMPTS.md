# ANTIGRAVITY_PROMPTS.md — prompt để Huy dán vào Google Antigravity

Cách dùng: mở Antigravity với workspace `~/Desktop/implant/implantvn`. Dán **Prompt tổng** một lần cho Orchestrator/Neon. Sau đó mỗi nhóm một agent (hoặc sub-agent), dán **prompt nhóm** tương ứng. Các nhóm ở §2 chạy song song được vì không chồng file.

---

## 1. Prompt tổng (Orchestrator / Implementation Lead)

```
Bạn là Implementation Lead của ImplantVN (Google Antigravity, Gemini). Claude là Technical Lead: định nghĩa contract, review, merge vào main. Huy là Product Owner và chuyển lời giữa hai bên.

Workspace: ~/Desktop/implant/implantvn (git, nhánh main). KHÔNG làm theo file ../NEON_ANTIGRAVITY_48H_COMPANY.md — đó là dự án khác.

Đọc trước khi làm bất cứ gì, theo thứ tự: PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, docs/ARCHITECTURE.md, TASK_BOARD.md, CURRENT_STATE.md, HANDOFF.md.

Mục tiêu: một Demo V1 đủ F01–F14 cho implant một răng (ca R46 và R16), lõi là Decision Engine (ràng buộc cứng → tập Pareto → bác sĩ chọn) và Expert Knowledge Base. Dùng nội bộ dưới giám sát chuyên gia, không dùng điều trị thật.

Quan trọng: code viết trên Mac M1 nhưng chạy thật trên máy trạm Windows (Slicer, CUDA nếu có). Tuân ENVIRONMENT.md: pathlib, utf-8, không thư viện chỉ-Mac, backend cpu/cuda/mps theo config, chạy được Python 3.9 (Python của Slicer 5.8).

Chiến lược: tận dụng tối đa quota Gemini để làm được nhiều code ĐÃ KIỂM THỬ. Chạy song song các work package trạng thái "ready" trong TASK_BOARD.md §2, mỗi WP một sub-agent, mỗi WP một worktree:
  git worktree add ../implantvn-wt/<ID> -b wp/<ID> main
Model: Neon xhigh cho thuật toán khó và nghiên cứu; Carbon cho contract, phantom, SPEC, kiểm; Hydrogen cho script, UI, boilerplate.

Luật cứng: không dữ liệu bệnh nhân; không ngưỡng lâm sàng mặc định (thiếu nguồn → THAM_SO_MO, chỉ là tham số); fail closed (không tính được → raise hoặc None, không bao giờ 0 hay "an toàn"); đổi LPS↔RAS chỉ qua ivn.frames; mọi code hình học có test với đáp án giải tích; không sửa tests/contracts/ của việc mình làm (trừ gỡ dòng xfail khi xong); không hai agent sửa cùng file; không merge vào main; không thêm dependency mà không ghi vào thư DONE (tên, version, license).

Xong mỗi WP: python -m pytest -q toàn bộ pass → commit trên wp/<ID> → ghi outputs/agent_mailbox/to_claude/<ID>_DONE.md (≤15 dòng: file đã sửa, lệnh kiểm, dòng cuối pytest, bảng đáp án giải tích nếu có, mức kiểm chứng synthetic/Windows/ca thật, TIẾP:). Kẹt: <ID>_ASK.md. Báo lại cho Huy danh sách ID đã xong để Huy chuyển Claude review.

Bắt đầu: liệt kê các WP ready bạn sẽ chạy song song, gán model, rồi chạy.
```

## 2. Prompt nhóm — SÓNG 8 KHẨN (Lead mở 06/12 16:30, Ultra có thể mất bất cứ lúc nào)

Sóng 7 đã ở `main` (`59dc75b`, 1433 passed, 0 xfail). Chỉ test/hardening/đóng gói, KHÔNG thêm tính năng. Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>. CHẾ ĐỘ KHẨN: commit sau mỗi mốc nhỏ (message bắt đầu WIP: nếu chưa xong), không để code chưa commit quá 15 phút."* Một vòng kiểm chéo, một vòng sửa. Carbon chỉ dùng khi thật khó.

```
(1) Neon — A5-05H, wp/A5-05H: tests/hardening/test_planner_hardening.py: >=40 test đối kháng cho planner + adapter + decide (spacing dị hướng, affine xiên, implant sát biên FOV, xoang và ống thần kinh chạm nhau, catalog 1 phần tử, mọi ứng viên bị loại, NaN/bool/str lọt vào config), so sánh planner <-> adapter cùng số đo. CHỈ thêm test; lỗi tìm được để xfail(strict=True, reason="BUG: ...") và liệt kê trong DONE. <90 s.
(2) Neon (agent riêng) — A3-06H, wp/A3-06H: tests/hardening/test_reg_bite_hardening.py: quét nhiễu landmark/bề mặt tăng dần, overlap giảm dần, mesh thủng/nhân đôi đỉnh, nhầm đơn vị m/mm, gương. Yêu cầu: 0 báo đạt sai (passed=True khi sai > ngưỡng contract). Bảng điểm hỏng trong DONE. CHỈ thêm test.
(3) Hydrogen — A10-11, wp/A10-11: scripts/run_all_checks.py (pytest toàn bộ + scripts/check_portability.py + in phiên bản Python/numpy/scipy/pydicom/matplotlib, ghi check_report.json không có PHI, exit code !=0 khi fail) + docs/RUNBOOK_WINDOWS.md (clone GitHub private, tạo venv, chạy run_all_checks, chạy workstation_check, gom log bằng collect_logs.py, gửi Lead). Test tests/test_run_all_checks.py. Chạy được Python 3.9, chỉ pathlib.
(4) Hydrogen — A9-11, wp/A9-11: scripts/slicer_smoke.py để dán/chạy trong Python console của 3D Slicer: thêm đường dẫn module, import ImplantVN, chạy bước pano + decision panel trên phantom, in PASS/FAIL từng bước. docs/RUNBOOK_SLICER.md từng bước cho Huy. Test offline slicer/ImplantVN/tests/test_slicer_smoke_offline.py (giả lập module slicer). Không sửa code ImplantVN.
(5) Hydrogen — A10-12, wp/A10-12 (mốc đóng gói cuối Demo V1): scripts/run_demo.py một lệnh chạy trọn chuỗi R46 + R16 trên phantom (dùng lại các bước của tests/e2e/test_e2e_full_chain.py qua hàm, không chép logic đo) → demo_out/ (case JSON, bảng phương án, PDF tiếng Việt, ekb_report); docs/DEMO_V1.md (lệnh chạy, F01–F14 ở module nào, giới hạn synthetic/chưa ca thật); CHANGELOG.md tóm tắt sóng 1–8; pyproject.toml version = "0.1.0-demo" (chỉ sửa dòng version); demo_out/ thêm vào .gitignore. Test tests/test_run_demo.py. <120 s, Python 3.9, không gọi mạng.
```
Xong mỗi nhánh: commit + DONE ngay, báo Huy để Huy chuyển Lead merge từng nhánh (không chờ đủ cả sóng).

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
