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

## 2. Prompt nhóm — SÓNG 5 (Lead mở 06/12 sau khi merge 7 nhánh sóng 4)

Sóng 1–4 đã ở `main` (trừ `wp/A2-04c`, làm tiếp trên nhánh cũ). Worktree mới tạo từ `main` mới nhất. Mỗi prompt bắt đầu bằng: *"Đọc PROJECT_CONTEXT.md, AGENTS.md, ENVIRONMENT.md, TASK_BOARD.md (dòng của bạn) trước. Làm trong worktree ../implantvn-wt/<ID>, nhánh wp/<ID>."* Quy tắc Lead: mỗi số đo lâm sàng chỉ có MỘT cài đặt (ivn/geom hoặc ivn/sinus); module khác gọi lại, không tự đo. Mọi code ivn/ chạy được Python 3.9 + numpy 1.26 + pydicom 2.4: chạy `python scripts/test_py39.py` trước khi báo xong (A10-08 merge rồi thì bắt buộc 0 failed).

**Ưu tiên 1 — A2-04c tiếp (Neon sửa, Carbon kiểm)**
```
wp/A2-04c (nhánh đã có, git merge main trước): đọc outputs/agent_mailbox/to_neon/A2-04c_ANSWER.md trên main. Lead duyệt Phương án A + làm tròn R1. Sửa ivn/geom/geometry.py và ivn/sinus.py: một lõi _trace_axial_bone_height(walk_back_to_crest, stop_at_struct_entry), sửa nhấp nháy struct_near, bỏ round ở height/rbh/after_budget/discretization, thêm ivn.sinus.implant_sinus_protrusion_mm. Test hồi quy cho tia 0.290 mm. Liệt kê trong DONE mọi test cũ đã sửa. Carbon kiểm A2-04cR.
```

**Song song**
```
(1) Hydrogen — A10-08, wp/A10-08: tests/geom/test_roi_crop.py:380,481 dùng .sum(dtype=np.float64); requirements.txt + pyproject.toml khớp ENVIRONMENT.md (Python >=3.9, numpy >=1.26, pydicom >=2.4); ivn/report_pdf.py chỉ import matplotlib khi tạo PDF, thiếu thì raise lỗi tiếng Việt rõ ràng (cách cài trong Slicer: slicer.util.pip_install("matplotlib")); thêm test giả lập thiếu matplotlib; bảng PDF không được cắt đôi mã phương án hay số (đang cắt SYNTH-4.0x3.5__p0000__no thành 'SYNTH-4.0x3.' + '5__p0000__no' → tests/e2e R16 đỏ trên Python 3.9): bỏ break_long_words cho ô chứa mã/số, test mọi mã phương án nằm nguyên vẹn trong text PDF. python scripts/test_py39.py phải 0 failed 0 error (hiện 3 failed).
(2) Neon — A3-05, wp/A3-05: implement ivn/bite.py cho pass tests/contracts/test_wp07c_bite.py (Lead đã duyệt), gỡ xfail. Dùng ivn.reg, ivn.frames, ivn.mesh_qc; không tự viết lại thứ đã có. Mọi ngưỡng từ BiteConfig, không giá trị mặc định. Carbon kiểm A3-05R (dò: chỉ quét một hàm, scale 1.15x, gương det=-1, vùng chồng nhỏ).
(3) Hydrogen — A9-08c, wp/A9-08c: ivn/decision/model.py: _validate_reviewer nhận reviewers_path=None (keyword); slicer/ImplantVN/decision_panel.py truyền tham số này, bỏ việc gán _decision_model._REVIEWERS_PATH và lock. Chỉ sửa hàm đọc reviewers + _validate_reviewer trong model.py.
(4) Carbon — A2-06, wp/A2-06: contract + phantom cho F02 pano + đánh số FDI (đọc docs/research/A2-05_pano_fdi.md): ivn/pano.py (stub raise NotImplementedError), ivn/geom/phantom_arch.py, tests/contracts/test_wp02_pano.py (xfail strict). Đáp án giải tích: độ dài cung, vị trí răng theo FDI, trái/phải đúng LPS. Neon kiểm chéo A2-06R. Không implement.
```

## 3. Khi Lead trả về CHANGES-REQUESTED
```
Đọc outputs/agent_mailbox/to_<agent>/<ID>_FIX.md trên main. Sửa trên đúng nhánh wp/<ID> (git merge main nếu cần), chạy lại pytest, cập nhật <ID>_DONE.md, báo Huy.
```
