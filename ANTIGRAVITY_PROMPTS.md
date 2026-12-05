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

## 2. Prompt nhóm — SÓNG 3 (Lead mở 05/12 sau khi merge 12 nhánh sóng 2)

Sóng 1–2 đã ở `main` (xem `TASK_BOARD.md` §1). Worktree mới tạo từ `main` mới nhất; nhánh trả về sửa thì `git merge main` trước. Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>."*

**Ưu tiên 1 — A5-04 FIX (Carbon rồi Neon, nhánh cũ wp/A5-04)**
```
git merge main. Làm outputs/agent_mailbox/to_neon/A5-04_FIX.md: bước 1 Carbon viết tests/test_planner_equivalence.py (commit riêng); bước 2 Neon cho planner gọi thẳng ivn.geom.geometry và ivn.sinus, xóa các hàm đo trùng; tăng tốc theo lô chỉ đặt trong ivn/geom/batch.py (mới). Không sửa ivn/geom/geometry.py.
```

**A3 — độ bền registration (Carbon rồi Neon, wp/A3-03b)**
```
Làm outputs/agent_mailbox/to_carbon/A3-03b.md. Cần đổi ý nghĩa cổng hoặc thêm trường RegistrationConfig thì viết A3-03b_ASK.md trước. Code lõi: Claude review từng dòng.
```

**A5/A4/A6 — hình học**
```
(1) Neon — A5-03b, wp/A5-03b: implement ivn/crown.py cho pass tests/contracts/test_wp08_crown.py (đã duyệt), gỡ xfail, thêm tests/test_crown_extra.py. Carbon kiểm chéo (A5-03bR).
(2) A4-03, wp/A4-03: bước 1 Carbon viết tests/geom/test_f05_ext.py (đáp án giải tích: thành xương ngoài/trong theo độ sâu, clearance chân răng kế cận, chiều cao tới ống/đáy xoang theo trục implant); bước 2 Neon implement trong ivn/geom/geometry.py bằng LabelMap. Không ngưỡng mặc định.
(3) Carbon — A6-01, wp/A6-01: ivn/sinus_lift.py (stub) + tests/contracts/test_wp11b_sinus_lift.py (xfail strict) dùng phantom xoang A2-03 và occupancy A4-02. Neon kiểm chéo. KHÔNG implement.
(4) A6-02, wp/A6-02: Carbon viết tests/test_graft_region.py trước; Neon implement ivn/graft_region.py (mesh kín do bác sĩ vẽ → occupancy trên lưới Volume, thể tích khớp giải tích ±3%).
(5) A2-04b, wp/A2-04b: Carbon sửa tests/contracts/test_wp04b_sinus.py để gọi thiếu affine phải lỗi; Neon sửa ivn/sinus.py: ndarray trần không affine → SinusError.
```

**A7/A8 — Decision Engine quanh lõi**
```
(1) Carbon — A7-03 = outputs/agent_mailbox/to_carbon/I019.md (contract adapter planner → Candidate; adapter dùng cùng hàm đo với planner). Neon kiểm chéo.
(2) Neon — A7-04, wp/A7-04: ivn/options.py + tests/test_options.py: DecisionResult → phương án trình bày qua ivn.review; không trọng số, không nhãn "tốt nhất", giữ ordering_rule.
(3) Neon — A8-01 = outputs/agent_mailbox/to_neon/I015.md (scripts/ekb_report.py).
(4) Neon — A8-02, wp/A8-02: kho tri thức nằm cases/<id>/plan/; thêm salt bí mật theo ca (không ghi vào manifest) cho original_name_sha256; tests/test_case_kb_link.py.
```

**A9/A10 — Slicer, môi trường**
```
(1) Hydrogen — A9-08, wp/A9-08: slicer/ImplantVN/decision_panel.py theo docs/specs/WP16b_decision_panel_SPEC.md + slicer/ImplantVN/tests/test_decision_panel.py.
(2) Hydrogen — A10-06, wp/A10-06: scripts/test_py39.py tạo venv Python 3.9 + numpy 1.26.4 + scipy/pydicom tương thích, chạy pytest tests và slicer/ImplantVN/tests; dán kết quả (kể cả test lỗi) vào DONE. Không sửa code ivn/.
```

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
