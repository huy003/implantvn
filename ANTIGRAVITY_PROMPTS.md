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

## 2. Prompt nhóm — SÓNG 4 (Lead mở 05/12 sau khi merge 13 nhánh sóng 3)

Sóng 1–3 đã ở `main`. Worktree mới tạo từ `main` mới nhất. Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>."* Quy tắc Lead: mỗi số đo lâm sàng chỉ có MỘT cài đặt (ivn/geom hoặc ivn/sinus); module khác gọi lại, không tự đo.

**Ưu tiên 1 — A10-07 (Hydrogen)**
```
wp/A10-07: tạo ivn/geom/dicom_write.py với hàm write_dicom(path, ds) gọi pydicom.dcmwrite đúng đối số cho cả pydicom 2.4 (Python 3.9, Slicer 5.8) và pydicom ≥3.0; thay 3 chỗ gọi dcmwrite trong ivn/geom/phantom.py, phantom_sinus.py, phantom_ios.py. Chạy python scripts/test_py39.py (phải 0 failed, 0 error) và pytest venv chính. Ghi vào DONE phiên bản pydicom và matplotlib đi kèm Slicer 5.8 và 5.10 (có URL nguồn).
```

**Lõi (Neon implement, Carbon kiểm)**
```
(1) A6-01b, wp/A6-01b: implement ivn/sinus_lift.py cho pass tests/contracts/test_wp11b_sinus_lift.py (đã duyệt), gỡ xfail; dùng ivn.sinus và ivn.geom, không tự đo lại. Carbon kiểm A6-01bR.
(2) A7-03b, wp/A7-03b: implement ivn/decision/adapter.py cho pass tests/contracts/test_de03_adapter.py (đã duyệt), gỡ xfail; metric lấy từ cùng hàm với planner. Carbon kiểm I019bR.
(3) A2-04c, wp/A2-04c: bước 1 Carbon viết tests/test_rbh_equivalence.py (≥30 trục/điểm ngẫu nhiên, có/không niêm mạc: residual_bone_height == axial_height_to_structure ±1e-6); bước 2 Neon cho ivn/sinus.py gọi lại hàm lõi trong ivn/geom (hoặc ngược lại nếu Lead đồng ý qua ASK), không sửa geometry.py trừ khi viết ASK.
(4) A5-04c, wp/A5-04c: planner dùng bone_wall_profile (A4-03); xóa directional_buccolingual_half_widths khỏi ivn/geom/batch.py; test tương đương vẫn 0 lệch.
```

**Tích hợp + hợp đồng mới**
```
(1) Carbon — A10-03, wp/A10-03: tests/e2e/test_e2e_r46_r16.py: phantom R46 + R16 → plan_candidates → decide (config duyệt bởi SYNTHETIC-REVIEWER-1) → options → KnowledgeBase.for_case (review giả lập) → ekb_report → report_pdf. Chạy < 5 phút.
(2) Carbon — A3-04, wp/A3-04: ivn/geom/phantom_bite.py (mới) + ivn/bite.py (stub) + tests/contracts/test_wp07c_bite.py (xfail strict) cho ghép hàm trên–dưới theo bite scan. KHÔNG sửa phantom_ios.py. Neon kiểm chéo. Không implement.
(3) Hydrogen — A9-08b, wp/A9-08b: decision_panel.py gọi ivn.decision.model._validate_reviewer, bỏ bộ đọc reviewers.json riêng; danh sách hỏng → từ chối.
```

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
