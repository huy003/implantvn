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

## 2. Prompt nhóm — SÓNG 7 (Lead mở 06/12 sau khi merge 5 nhánh sóng 6)

Sóng 6 đã ở `main` (A3-05, A7-03c, A2-06b, A10-09, A9-08d): 0 xfail. Worktree mới tạo từ `main` mới nhất. Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>."* Mỗi số đo lâm sàng chỉ có MỘT cài đặt. Trước khi báo xong: `python scripts/test_py39.py` 0 failed 0 error. Test nào ghi file nên dùng `tmp_path` (Lead chạy trên máy ảo có fsync chậm).

**Ưu tiên 1 — A4-02 (Neon sửa, Carbon kiểm)**
```
wp/A4-02: CBCT thật ~10^8 voxel, máy 16 GB. Bỏ mọi mảng float toàn volume còn lại trong ivn/geom: rasterize_occupancy, planned_augmentation (tgt/frac/occ), EDT trong clearance_to_structure (chỉ tính trong bbox cấu trúc + lề đủ cho khoảng cách cần đo, chứng minh trong docstring vì sao lề đủ). ndarray trần không affine: chuyển sang fail closed nếu không phá contract, nếu phá thì viết A4-02_ASK.md. Kết quả phải trùng bản cũ <=1e-9 trên mọi test hiện có. Test mới tests/geom/test_memory_budget.py dùng tracemalloc trên volume 400x400x400: đỉnh bộ nhớ mỗi hàm < 1/4 kích thước float32 toàn volume. Carbon kiểm A4-02R (dò: cấu trúc sát biên FOV, bbox rỗng, spacing dị hướng, affine xiên).
```

**Song song**
```
(1) Carbon — A10-10, wp/A10-10: tests/e2e/test_e2e_full_chain.py: E2E R46 + R16 đi qua F02 (ivn.pano tìm răng mất) và F07 (ivn.reg + ivn.bite) rồi planner → decide → options → KB → PDF. Mã răng mất trong PDF khớp FDI của ivn.pano. Thêm 1 kịch bản bite gương (det=-1) phải dừng fail closed, không sinh PDF "đạt". Chỉ thêm hàm ghép phantom mới nếu cần, không sửa hàm cũ. Chạy <120 s. Neon kiểm A10-10R.
(2) Hydrogen — A9-10, wp/A9-10: slicer/ImplantVN/logic/pano_step.py: bước F02 trong vỏ Slicer (nhận điểm cung hàm → ivn.pano.fit_arch_curve → render_panoramic → assign_fdi_numbers → bảng FDI, chọn răng mất). Đăng ký bước trong ImplantVN.py. needs_manual_selection phải hiện cảnh báo và bắt bác sĩ chọn. Test ngoài Slicer ở slicer/ImplantVN/tests/test_pano_step.py. Carbon kiểm A9-10R.
(3) Hydrogen — A9-08e, wp/A9-08e: ivn/knowledge/store.py _allowlist_audit_metadata: khi không tương đối được với cwd/thư mục KB thì chỉ ghi tên file (không lộ thư mục người dùng). Chỉ sửa hàm đó + test trong tests/test_decision_hardening.py. Không đổi API KB/Decision Engine.
```

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
